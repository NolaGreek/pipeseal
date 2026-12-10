use crate::ast::{Diagnostic, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    KwStruct, KwModel, KwPipeline, KwReturn,
    Ident(String), Int(i64), Float(f64), Str(String),
    Colon, Eq, Arrow, Minus, Comma, LParen, RParen, LBracket, RBracket,
    Newline, Indent, Dedent, Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn lex(src: &str) -> Result<Vec<Token>, Diagnostic> {
    let b = src.as_bytes();
    let (mut i, mut line, mut col) = (0usize, 1usize, 1usize);
    let (mut at_line_start, mut paren_depth) = (true, 0usize);
    let mut indents: Vec<usize> = vec![0];
    let mut out: Vec<Token> = Vec::new();

    while i < b.len() {
        if at_line_start && paren_depth == 0 {
            let start = i;
            let mut spaces = 0usize;
            while i < b.len() && b[i] == b' ' { spaces += 1; i += 1; col += 1; }
            if i < b.len() && b[i] == b'\t' {
                return Err(Diagnostic::new("tabs are not allowed for indentation; use spaces", Span { line, col, len: 1 }));
            }
            if i >= b.len() || matches!(b[i], b'\n' | b'\r' | b'#') {
                while i < b.len() && b[i] != b'\n' { i += 1; }
                if i < b.len() && b[i] == b'\n' { i += 1; line += 1; col = 1; }
                continue;
            }
            let top = *indents.last().unwrap();
            if spaces > top {
                indents.push(spaces);
                out.push(Token { kind: TokenKind::Indent, span: Span { line, col: 1, len: spaces.max(1) } });
            } else if spaces < top {
                while indents.last().copied().unwrap_or(0) > spaces {
                    indents.pop();
                    out.push(Token { kind: TokenKind::Dedent, span: Span { line, col: 1, len: 1 } });
                }
                if *indents.last().unwrap() != spaces {
                    return Err(Diagnostic::new("inconsistent dedent level", Span { line, col: 1, len: (i - start).max(1) }));
                }
            }
            at_line_start = false;
        }
        if i >= b.len() { break; }

        let sp = Span { line, col, len: 1 };
        match b[i] {
            b' ' | b'\r' => { i += 1; col += 1; }
            b'\t' => return Err(Diagnostic::new("tabs are not allowed; use spaces", sp)),
            b'#' => { while i < b.len() && b[i] != b'\n' { i += 1; col += 1; } }
            b'\n' => {
                if paren_depth == 0 {
                    if !matches!(out.last().map(|t| &t.kind), None | Some(TokenKind::Newline | TokenKind::Indent | TokenKind::Dedent)) {
                        out.push(Token { kind: TokenKind::Newline, span: sp });
                    }
                    at_line_start = true;
                }
                i += 1; line += 1; col = 1;
            }
            b':' => { out.push(Token { kind: TokenKind::Colon, span: sp }); i += 1; col += 1; }
            b'=' => { out.push(Token { kind: TokenKind::Eq, span: sp }); i += 1; col += 1; }
            b',' => { out.push(Token { kind: TokenKind::Comma, span: sp }); i += 1; col += 1; }
            b'(' => { paren_depth += 1; out.push(Token { kind: TokenKind::LParen, span: sp }); i += 1; col += 1; }
            b')' => { paren_depth = paren_depth.saturating_sub(1); out.push(Token { kind: TokenKind::RParen, span: sp }); i += 1; col += 1; }
            b'[' => { paren_depth += 1; out.push(Token { kind: TokenKind::LBracket, span: sp }); i += 1; col += 1; }
            b']' => { paren_depth = paren_depth.saturating_sub(1); out.push(Token { kind: TokenKind::RBracket, span: sp }); i += 1; col += 1; }
            b'-' => {
                if i + 1 < b.len() && b[i + 1] == b'>' {
                    out.push(Token { kind: TokenKind::Arrow, span: Span { line, col, len: 2 } });
                    i += 2; col += 2;
                } else {
                    out.push(Token { kind: TokenKind::Minus, span: sp });
                    i += 1; col += 1;
                }
            }
            b'"' => {
                let start_col = col;
                i += 1; col += 1;
                let mut val = String::new();
                let mut closed = false;
                while i < b.len() && b[i] != b'\n' {
                    if b[i] == b'"' { i += 1; col += 1; closed = true; break; }
                    if b[i] == b'\\' && i + 1 < b.len() { val.push(b[i + 1] as char); i += 2; col += 2; }
                    else { val.push(b[i] as char); i += 1; col += 1; }
                }
                if !closed { return Err(Diagnostic::new("unterminated string literal", Span { line, col: start_col, len: 1 })); }
                out.push(Token { kind: TokenKind::Str(val), span: Span { line, col: start_col, len: col - start_col } });
            }
            b'0'..=b'9' => {
                let (start_i, start_col) = (i, col);
                let mut is_float = false;
                while i < b.len() && b[i].is_ascii_digit() { i += 1; col += 1; }
                if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                    is_float = true; i += 1; col += 1;
                    while i < b.len() && b[i].is_ascii_digit() { i += 1; col += 1; }
                }
                let text = &src[start_i..i];
                let span = Span { line, col: start_col, len: i - start_i };
                let kind = if is_float {
                    TokenKind::Float(text.parse().map_err(|_| Diagnostic::new("invalid float literal", span))?)
                } else {
                    TokenKind::Int(text.parse().map_err(|_| Diagnostic::new("invalid integer literal", span))?)
                };
                out.push(Token { kind, span });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let (start_i, start_col) = (i, col);
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; col += 1; }
                let text = &src[start_i..i];
                let kind = match text {
                    "struct" => TokenKind::KwStruct, "model" => TokenKind::KwModel,
                    "pipeline" => TokenKind::KwPipeline, "return" => TokenKind::KwReturn,
                    _ => TokenKind::Ident(text.to_string()),
                };
                out.push(Token { kind, span: Span { line, col: start_col, len: i - start_i } });
            }
            _ => return Err(Diagnostic::new(format!("unexpected character '{}'", b[i] as char), sp)),
        }
    }

    if !matches!(out.last().map(|t| &t.kind), None | Some(TokenKind::Newline | TokenKind::Dedent)) {
        out.push(Token { kind: TokenKind::Newline, span: Span { line, col, len: 1 } });
    }
    while indents.len() > 1 {
        indents.pop();
        out.push(Token { kind: TokenKind::Dedent, span: Span { line, col, len: 1 } });
    }
    out.push(Token { kind: TokenKind::Eof, span: Span { line, col, len: 1 } });
    Ok(out)
}
