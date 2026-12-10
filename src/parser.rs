use crate::ast::*;
use crate::lexer::{Token, TokenKind};

pub fn parse(tokens: Vec<Token>) -> Result<Program, Diagnostic> {
    Parser { tokens, pos: 0 }.parse_program()
}

struct Parser { tokens: Vec<Token>, pos: usize }

impl Parser {
    fn peek(&self) -> &Token { &self.tokens[self.pos] }
    fn peek_at(&self, off: usize) -> Option<&Token> { self.tokens.get(self.pos + off) }
    fn advance(&mut self) -> Token {
        let t = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() { self.pos += 1; }
        t
    }
    fn expect(&mut self, exp: &TokenKind, label: &str) -> Result<Token, Diagnostic> {
        if &self.peek().kind == exp { Ok(self.advance()) }
        else { Err(Diagnostic::new(format!("expected {}, found {:?}", label, self.peek().kind), self.peek().span)) }
    }
    fn expect_ident(&mut self, label: &str) -> Result<(String, Span), Diagnostic> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(s) = tok.kind { self.advance(); Ok((s, tok.span)) }
        else { Err(Diagnostic::new(format!("expected {}, found {:?}", label, tok.kind), tok.span)) }
    }

    fn parse_program(&mut self) -> Result<Program, Diagnostic> {
        let (mut structs, mut models, mut pipelines) = (Vec::new(), Vec::new(), Vec::new());
        while self.peek().kind != TokenKind::Eof {
            match self.peek().kind {
                TokenKind::Newline => { self.advance(); }
                TokenKind::KwStruct => structs.push(self.parse_struct()?),
                TokenKind::KwModel => models.push(self.parse_model()?),
                TokenKind::KwPipeline => pipelines.push(self.parse_pipeline()?),
                _ => return Err(Diagnostic::new(format!("expected top-level definition, found {:?}", self.peek().kind), self.peek().span)),
            }
        }
        Ok(Program { structs, models, pipelines })
    }

    fn parse_struct(&mut self) -> Result<StructDef, Diagnostic> {
        let kw = self.expect(&TokenKind::KwStruct, "'struct'")?;
        let (name, _) = self.expect_ident("struct name")?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented struct body")?;
        let mut fields = Vec::new();
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            let (fname, fspan) = self.expect_ident("field name")?;
            self.expect(&TokenKind::Colon, "':'")?;
            let ftype = self.parse_type()?;
            self.expect(&TokenKind::Newline, "newline")?;
            fields.push((fname, ftype, fspan));
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        Ok(StructDef { name, fields, span: kw.span })
    }

    fn parse_model(&mut self) -> Result<ModelDef, Diagnostic> {
        let kw = self.expect(&TokenKind::KwModel, "'model'")?;
        let (name, _) = self.expect_ident("model name")?;
        self.expect(&TokenKind::Eq, "'='")?;
        let (okw, ospan) = self.expect_ident("'onnx'")?;
        if okw != "onnx" { return Err(Diagnostic::new(format!("expected 'onnx', found '{}'", okw), ospan)); }
        self.expect(&TokenKind::LParen, "'('")?;
        let ptok = self.advance();
        let path = match ptok.kind { TokenKind::Str(s) => s, _ => return Err(Diagnostic::new("expected ONNX path string", ptok.span)) };
        self.expect(&TokenKind::RParen, "')'")?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented model contract")?;

        let (mut input, mut output) = (None, None);
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            let (key, kspan) = self.expect_ident("'input' or 'output'")?;
            self.expect(&TokenKind::Colon, "':'")?;
            let tspan = self.peek().span;
            let ty = self.parse_type()?;
            self.expect(&TokenKind::Newline, "newline")?;
            let tt = match ty { Type::Tensor(t) => t, _ => return Err(Diagnostic::new("model contract must be Tensor or Image", tspan)) };
            match key.as_str() {
                "input" => input = Some((tt, tspan)),
                "output" => output = Some((tt, tspan)),
                _ => return Err(Diagnostic::new(format!("unknown model field '{}'", key), kspan)),
            }
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        let input = input.ok_or_else(|| Diagnostic::new(format!("model '{}' missing 'input'", name), kw.span))?;
        let output = output.ok_or_else(|| Diagnostic::new(format!("model '{}' missing 'output'", name), kw.span))?;
        Ok(ModelDef { name, path, input, output, span: kw.span })
    }

    fn parse_pipeline(&mut self) -> Result<PipelineDef, Diagnostic> {
        let kw = self.expect(&TokenKind::KwPipeline, "'pipeline'")?;
        let (name, _) = self.expect_ident("pipeline name")?;
        self.expect(&TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            let (pname, pspan) = self.expect_ident("parameter name")?;
            self.expect(&TokenKind::Colon, "':'")?;
            params.push((pname, self.parse_type()?, pspan));
            if self.peek().kind == TokenKind::Comma { self.advance(); } else { break; }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        self.expect(&TokenKind::Arrow, "'->'")?;
        let rspan = self.peek().span;
        let ret_type = self.parse_type()?;
        self.expect(&TokenKind::Colon, "':'")?;
        self.expect(&TokenKind::Newline, "newline")?;
        self.expect(&TokenKind::Indent, "indented pipeline body")?;

        let mut bindings = Vec::new();
        let mut ret_expr = None;
        while !matches!(self.peek().kind, TokenKind::Dedent | TokenKind::Eof) {
            if ret_expr.is_some() {
                return Err(Diagnostic::new("statements after 'return' are not allowed", self.peek().span)
                    .with_help("a pipeline must have exactly one terminal 'return' statement"));
            }
            if self.peek().kind == TokenKind::KwReturn {
                let rt = self.advance();
                let ex = self.parse_expr()?;
                self.expect(&TokenKind::Newline, "newline")?;
                ret_expr = Some((ex, rt.span));
            } else {
                let (bname, bspan) = self.expect_ident("binding name")?;
                let annotation = if self.peek().kind == TokenKind::Colon {
                    self.advance();
                    let asp = self.peek().span;
                    Some((self.parse_type()?, asp))
                } else { None };
                self.expect(&TokenKind::Eq, "'='")?;
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Newline, "newline")?;
                bindings.push(Binding { name: bname, annotation, expr, span: bspan });
            }
        }
        self.expect(&TokenKind::Dedent, "dedent")?;
        let ret_expr = ret_expr.ok_or_else(|| Diagnostic::new(format!("pipeline '{}' must end with 'return'", name), kw.span))?;
        Ok(PipelineDef { name, params, ret_type: (ret_type, rspan), bindings, ret_expr, span: kw.span })
    }

    fn parse_f32(&mut self) -> Result<(CanonicalF32, Span), Diagnostic> {
        let sp = self.peek().span;
        let neg = if self.peek().kind == TokenKind::Minus { self.advance(); true } else { false };
        let tok = self.advance();
        let raw = match tok.kind {
            TokenKind::Int(v) => v as f32,
            TokenKind::Float(v) => v as f32,
            _ => return Err(Diagnostic::new(format!("expected number, found {:?}", tok.kind), tok.span)),
        };
        let v = if neg { -raw } else { raw };
        CanonicalF32::new(v).map(|c| (c, sp)).ok_or_else(|| Diagnostic::new("non-finite float", sp))
    }

    fn parse_f32_tuple(&mut self) -> Result<Vec<CanonicalF32>, Diagnostic> {
        self.expect(&TokenKind::LParen, "'('")?;
        let mut vals = Vec::new();
        while self.peek().kind != TokenKind::RParen {
            vals.push(self.parse_f32()?.0);
            if self.peek().kind == TokenKind::Comma { self.advance(); } else { break; }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        Ok(vals)
    }

    fn parse_domain(&mut self) -> Result<Domain, Diagnostic> {
        let (name, span) = self.expect_ident("domain")?;
        match name.as_str() {
            "Range" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let (lo, _) = self.parse_f32()?;
                self.expect(&TokenKind::Comma, "','")?;
                let (hi, _) = self.parse_f32()?;
                self.expect(&TokenKind::RParen, "')'")?;
                if lo.get() >= hi.get() { return Err(Diagnostic::new(format!("Range lo ({}) must be < hi ({})", lo, hi), span)); }
                Ok(Domain::Range(lo, hi))
            }
            "Unit" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let (lo, _) = self.parse_f32()?;
                self.expect(&TokenKind::Comma, "','")?;
                let (hi, _) = self.parse_f32()?;
                self.expect(&TokenKind::RParen, "')'")?;
                if lo.get() != 0.0 || hi.get() != 1.0 { return Err(Diagnostic::new("Unit domain must be Unit(0, 1)", span)); }
                Ok(Domain::Unit)
            }
            "Normalized" => {
                self.expect(&TokenKind::LParen, "'('")?;
                let mean = self.parse_f32_tuple()?;
                self.expect(&TokenKind::Comma, "','")?;
                let std = self.parse_f32_tuple()?;
                self.expect(&TokenKind::RParen, "')'")?;
                validate_norm_params(&mean, &std, None, span)?;
                Ok(Domain::Normalized { mean, std })
            }
            "Logits" => Ok(Domain::Logits),
            "Probs" => Ok(Domain::Probs),
            _ => Err(Diagnostic::new(format!("unknown domain '{}'", name), span)),
        }
    }

    fn parse_type(&mut self) -> Result<Type, Diagnostic> {
        let (name, span) = self.expect_ident("type")?;
        match name.as_str() {
            "u8" => Ok(Type::Scalar(DType::U8)), "u32" => Ok(Type::Scalar(DType::U32)),
            "f32" => Ok(Type::Scalar(DType::F32)), "f64" => Ok(Type::Scalar(DType::F64)),
            "List" => {
                self.expect(&TokenKind::LBracket, "'['")?;
                let elem = self.parse_type()?;
                self.expect(&TokenKind::Comma, "','")?;
                let lt = self.advance();
                let len = match lt.kind { TokenKind::Int(n) if n > 0 => n as usize, _ => return Err(Diagnostic::new("List length must be > 0", lt.span)) };
                self.expect(&TokenKind::RBracket, "']'")?;
                Ok(Type::List { elem: Box::new(elem), len })
            }
            "Tensor" | "Image" => {
                let is_img = name == "Image";
                self.expect(&TokenKind::LBracket, "'['")?;
                let (dt, dtsp) = self.expect_ident("dtype")?;
                let dtype = match dt.as_str() {
                    "u8" => DType::U8, "u32" => DType::U32, "f32" => DType::F32, "f64" => DType::F64,
                    _ => return Err(Diagnostic::new(format!("invalid dtype '{}'", dt), dtsp)),
                };
                self.expect(&TokenKind::Comma, "','")?;
                self.expect(&TokenKind::LBracket, "'['")?;
                let mut shape = Vec::new();
                while self.peek().kind != TokenKind::RBracket {
                    let t = self.advance();
                    match t.kind {
                        TokenKind::Int(n) if n > 0 => shape.push(Dim::Fixed(n as usize)),
                        TokenKind::Ident(s) => shape.push(Dim::Sym(s)),
                        _ => return Err(Diagnostic::new("invalid shape dimension", t.span)),
                    }
                    if self.peek().kind == TokenKind::Comma { self.advance(); } else { break; }
                }
                self.expect(&TokenKind::RBracket, "']'")?;
                let (mut layout, mut color, mut domain) = (Layout::None, Color::None, None);
                while self.peek().kind == TokenKind::Comma {
                    self.advance();
                    if self.peek().kind == TokenKind::RBracket { break; }
                    let (k, ksp) = self.expect_ident("tensor param")?;
                    self.expect(&TokenKind::Eq, "'='")?;
                    match k.as_str() {
                        "layout" => {
                            let (v, vsp) = self.expect_ident("layout")?;
                            layout = Layout::parse_str(&v).ok_or_else(|| Diagnostic::new(format!("unknown layout '{}'", v), vsp))?;
                        }
                        "color" => {
                            let (v, vsp) = self.expect_ident("color")?;
                            color = Color::parse_str(&v).ok_or_else(|| Diagnostic::new(format!("unknown color '{}'", v), vsp))?;
                        }
                        "domain" => domain = Some(self.parse_domain()?),
                        _ => return Err(Diagnostic::new(format!("unknown tensor param '{}'", k), ksp)),
                    }
                }
                self.expect(&TokenKind::RBracket, "']'")?;
                let domain = domain.ok_or_else(|| Diagnostic::new("Tensor/Image requires domain=...", span))?;
                let tt = TensorType { dtype, shape, layout, color, domain };
                validate_tensor_type(&tt, is_img, span)?;
                Ok(Type::Tensor(tt))
            }
            _ => Ok(Type::Struct(name)),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, Diagnostic> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Minus => {
                self.advance();
                let n = self.advance();
                match n.kind {
                    TokenKind::Int(v) => Ok(Expr { kind: ExprKind::Int(-v), span: tok.span }),
                    TokenKind::Float(v) => Ok(Expr { kind: ExprKind::Float(-v), span: tok.span }),
                    _ => Err(Diagnostic::new("expected number after '-'", n.span)),
                }
            }
            TokenKind::Int(v) => { self.advance(); Ok(Expr { kind: ExprKind::Int(v), span: tok.span }) }
            TokenKind::Float(v) => { self.advance(); Ok(Expr { kind: ExprKind::Float(v), span: tok.span }) }
            TokenKind::Str(s) => { self.advance(); Ok(Expr { kind: ExprKind::Str(s), span: tok.span }) }
            TokenKind::LParen => {
                self.advance();
                let mut items = Vec::new();
                while self.peek().kind != TokenKind::RParen {
                    items.push(self.parse_expr()?);
                    if self.peek().kind == TokenKind::Comma { self.advance(); } else { break; }
                }
                self.expect(&TokenKind::RParen, "')'")?;
                Ok(Expr { kind: ExprKind::Tuple(items), span: tok.span })
            }
            TokenKind::Ident(name) => {
                self.advance();
                if self.peek().kind == TokenKind::LParen {
                    self.advance();
                    let mut args = Vec::new();
                    while self.peek().kind != TokenKind::RParen {
                        let asp = self.peek().span;
                        let named = matches!(self.peek().kind, TokenKind::Ident(_))
                            && matches!(self.peek_at(1).map(|t| &t.kind), Some(TokenKind::Eq));
                        if named {
                            let (aname, _) = self.expect_ident("arg name")?;
                            self.expect(&TokenKind::Eq, "'='")?;
                            args.push(Arg { name: Some(aname), value: self.parse_expr()?, span: asp });
                        } else {
                            args.push(Arg { name: None, value: self.parse_expr()?, span: asp });
                        }
                        if self.peek().kind == TokenKind::Comma { self.advance(); } else { break; }
                    }
                    self.expect(&TokenKind::RParen, "')'")?;
                    Ok(Expr { kind: ExprKind::Call { callee: name, args }, span: tok.span })
                } else if self.peek().kind == TokenKind::Arrow {
                    self.advance();
                    let (to_s, to_sp) = self.expect_ident("target layout")?;
                    let from = Layout::parse_str(&name).ok_or_else(|| Diagnostic::new(format!("invalid layout '{}'", name), tok.span))?;
                    let to = Layout::parse_str(&to_s).ok_or_else(|| Diagnostic::new(format!("invalid layout '{}'", to_s), to_sp))?;
                    Ok(Expr { kind: ExprKind::LayoutTransition { from, to }, span: tok.span })
                } else {
                    Ok(Expr { kind: ExprKind::Ident(name), span: tok.span })
                }
            }
            _ => Err(Diagnostic::new(format!("unexpected token {:?} in expression", tok.kind), tok.span)),
        }
    }
}
