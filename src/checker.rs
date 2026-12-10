use std::collections::HashMap;
use crate::ast::*;

#[derive(Debug, Clone)]
pub struct OnnxIoMeta {
    pub input_shape: Vec<usize>,
    pub input_dtype: DType,
    pub output_shape: Vec<usize>,
    pub output_dtype: DType,
}

pub trait OnnxMetadataProvider {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsePlan { Unused, Move, Clone }

#[derive(Debug, Clone)]
pub struct CheckedPipeline {
    pub name: String,
    pub stage_order: Vec<String>,
    pub binding_types: HashMap<String, Type>,
    pub use_plans: HashMap<String, UsePlan>,
    pub return_type: Type,
}

pub fn check_program(prog: &Program, onnx: &dyn OnnxMetadataProvider) -> Result<Vec<CheckedPipeline>, Vec<Diagnostic>> {
    let mut errors = Vec::new();
    let structs: HashMap<String, &StructDef> = prog.structs.iter().map(|s| (s.name.clone(), s)).collect();
    let mut models: HashMap<String, &ModelDef> = HashMap::new();

    for m in &prog.models {
        models.insert(m.name.clone(), m);
        match onnx.inspect(&m.path) {
            Err(e) => errors.push(Diagnostic::new(format!("failed to inspect ONNX '{}': {}", m.path, e), m.span)),
            Ok(meta) => {
                let ein: Vec<Dim> = meta.input_shape.into_iter().map(Dim::Fixed).collect();
                let eout: Vec<Dim> = meta.output_shape.into_iter().map(Dim::Fixed).collect();
                if m.input.0.dtype != meta.input_dtype || m.input.0.shape != ein {
                    errors.push(Diagnostic::new(format!("ONNX input contract mismatch for '{}'", m.name), m.input.1)
                        .with_note(format!("ONNX expects ({}, {:?}), declared ({}, {:?})", meta.input_dtype, ein, m.input.0.dtype, m.input.0.shape)));
                }
                if m.output.0.dtype != meta.output_dtype || m.output.0.shape != eout {
                    errors.push(Diagnostic::new(format!("ONNX output contract mismatch for '{}'", m.name), m.output.1)
                        .with_note(format!("ONNX outputs ({}, {:?}), declared ({}, {:?})", meta.output_dtype, eout, m.output.0.dtype, m.output.0.shape)));
                }
            }
        }
    }

    let mut checked = Vec::new();
    for p in &prog.pipelines {
        match check_pipeline(p, &structs, &models) {
            Ok(cp) => checked.push(cp),
            Err(mut e) => errors.append(&mut e),
        }
    }
    if errors.is_empty() { Ok(checked) } else { Err(errors) }
}

fn check_pipeline(p: &PipelineDef, structs: &HashMap<String, &StructDef>, models: &HashMap<String, &ModelDef>) -> Result<CheckedPipeline, Vec<Diagnostic>> {
    let mut env = HashMap::new();
    let mut uses = HashMap::new();
    let mut stage_order = Vec::new();
    let mut errors = Vec::new();

    for (n, ty, sp) in &p.params {
        if env.insert(n.clone(), ty.clone()).is_some() {
            errors.push(Diagnostic::new(format!("duplicate parameter '{}'", n), *sp));
        }
        uses.insert(n.clone(), 0usize);
        stage_order.push(n.clone());
    }
    for b in &p.bindings {
        if env.contains_key(&b.name) {
            errors.push(Diagnostic::new(format!("SSA violation: '{}' already defined", b.name), b.span));
            continue;
        }
        match infer_expr(&b.expr, &env, structs, models, &mut uses) {
            Ok(ty) => {
                if let Some((ann, asp)) = &b.annotation {
                    if ann != &ty {
                        errors.push(Diagnostic::new(format!("annotation mismatch on '{}'", b.name), *asp)
                            .with_note(format!("expected {}, inferred {}", ann, ty)));
                    }
                }
                env.insert(b.name.clone(), ty);
                uses.insert(b.name.clone(), 0);
                stage_order.push(b.name.clone());
            }
            Err(d) => errors.push(d),
        }
    }

    let ret_ty = match infer_expr(&p.ret_expr.0, &env, structs, models, &mut uses) {
        Ok(t) => {
            if t != p.ret_type.0 {
                errors.push(Diagnostic::new(format!("return type mismatch in '{}'", p.name), p.ret_expr.1)
                    .with_note(format!("declared {}, found {}", p.ret_type.0, t)));
            }
            t
        }
        Err(d) => { errors.push(d); p.ret_type.0.clone() }
    };
    if !errors.is_empty() { return Err(errors); }

    let use_plans = uses.into_iter().map(|(k, c)| (k, match c { 0 => UsePlan::Unused, 1 => UsePlan::Move, _ => UsePlan::Clone })).collect();
    Ok(CheckedPipeline { name: p.name.clone(), stage_order, binding_types: env, use_plans, return_type: ret_ty })
}

fn req_tensor(ty: Type, sp: Span, op: &str) -> Result<TensorType, Diagnostic> {
    match ty { Type::Tensor(t) => Ok(t), o => Err(Diagnostic::new(format!("{}() expects Tensor/Image, found {}", op, o), sp)) }
}
fn named<'a>(args: &'a [Arg], key: &str, sp: Span, op: &str) -> Result<&'a Arg, Diagnostic> {
    args.iter().find(|a| a.name.as_deref() == Some(key))
        .ok_or_else(|| Diagnostic::new(format!("{}() missing required argument '{}=...'", op, key), sp))
}
fn pos_usize(e: &Expr, lbl: &str) -> Result<usize, Diagnostic> {
    match e.kind { ExprKind::Int(v) if v > 0 => Ok(v as usize), _ => Err(Diagnostic::new(format!("'{}' must be positive int", lbl), e.span)) }
}
fn nonneg_usize(e: &Expr, lbl: &str) -> Result<usize, Diagnostic> {
    match e.kind { ExprKind::Int(v) if v >= 0 => Ok(v as usize), _ => Err(Diagnostic::new(format!("'{}' must be non-negative int", lbl), e.span)) }
}
fn f32_tuple(e: &Expr, lbl: &str) -> Result<Vec<CanonicalF32>, Diagnostic> {
    let items = match &e.kind { ExprKind::Tuple(v) => v, _ => return Err(Diagnostic::new(format!("'{}' must be a tuple", lbl), e.span)) };
    items.iter().map(|it| {
        let r = match it.kind { ExprKind::Int(v) => v as f32, ExprKind::Float(v) => v as f32, _ => return Err(Diagnostic::new("expected number", it.span)) };
        CanonicalF32::new(r).ok_or_else(|| Diagnostic::new("non-finite float", it.span))
    }).collect()
}

fn infer_expr(e: &Expr, env: &HashMap<String, Type>, structs: &HashMap<String, &StructDef>, models: &HashMap<String, &ModelDef>, uses: &mut HashMap<String, usize>) -> Result<Type, Diagnostic> {
    match &e.kind {
        ExprKind::Ident(n) => env.get(n).cloned().map(|t| { *uses.entry(n.clone()).or_insert(0) += 1; t })
            .ok_or_else(|| Diagnostic::new(format!("undefined identifier '{}'", n), e.span)),
        ExprKind::Call { callee, args } => {
            if let Some(m) = models.get(callee) {
                if args.len() != 1 || args[0].name.is_some() {
                    return Err(Diagnostic::new(format!("model '{}' expects 1 positional tensor", callee), e.span));
                }
                let got = req_tensor(infer_expr(&args[0].value, env, structs, models, uses)?, args[0].span, callee)?;
                let exp = &m.input.0;
                if &got != exp {
                    let mut d = Diagnostic::new(format!("contract mismatch on model call '{}'", callee), e.span)
                        .with_note(format!("expected {}\n           found    {}", exp, got));
                    if got.layout == Layout::Hwc && exp.layout == Layout::Nchw {
                        d = d.with_help("insert permute(..., HWC -> CHW) and unsqueeze(..., axis=0)");
                    }
                    return Err(d);
                }
                return Ok(Type::Tensor(m.output.0.clone()));
            }
            let p0 = args.first().filter(|a| a.name.is_none())
                .ok_or_else(|| Diagnostic::new(format!("{}() requires a positional tensor argument", callee), e.span))?;
            let mut t = req_tensor(infer_expr(&p0.value, env, structs, models, uses)?, p0.span, callee)?;
            let range255 = Domain::Range(CanonicalF32::new(0.0).unwrap(), CanonicalF32::new(255.0).unwrap());

            match callee.as_str() {
                "resize" => {
                    let h = pos_usize(&named(args, "height", e.span, "resize")?.value, "height")?;
                    let w = pos_usize(&named(args, "width", e.span, "resize")?.value, "width")?;
                    let p = named(args, "profile", e.span, "resize")?;
                    if !matches!(&p.value.kind, ExprKind::Ident(s) if s == "Pillow12Bilinear") {
                        return Err(Diagnostic::new("unsupported resize profile", p.span).with_help("v0.1 supports profile=Pillow12Bilinear"));
                    }
                    if t.dtype != DType::U8 || t.layout != Layout::Hwc || t.domain != range255 || t.color == Color::None {
                        return Err(Diagnostic::new("resize(Pillow12Bilinear) input violation", e.span).with_note(format!("found {}", t)));
                    }
                    t.shape[0] = Dim::Fixed(h); t.shape[1] = Dim::Fixed(w);
                    Ok(Type::Tensor(t))
                }
                "scale_unit" => {
                    if t.dtype != DType::U8 || t.domain != range255 {
                        return Err(Diagnostic::new(format!("scale_unit() expects (u8, Range(0, 255)), found ({}, {})", t.dtype, t.domain), e.span));
                    }
                    t.dtype = DType::F32; t.domain = Domain::Unit;
                    Ok(Type::Tensor(t))
                }
                "normalize" => {
                    let mean = f32_tuple(&named(args, "mean", e.span, "normalize")?.value, "mean")?;
                    let std = f32_tuple(&named(args, "std", e.span, "normalize")?.value, "std")?;
                    if t.dtype != DType::F32 || t.domain != Domain::Unit {
                        return Err(Diagnostic::new(format!("domain mismatch in normalize(): expected (f32, Unit(0, 1)), found ({}, {})", t.dtype, t.domain), e.span)
                            .with_help("insert an explicit scale_unit() before normalize()"));
                    }
                    let ax = t.layout.channel_axis().ok_or_else(|| Diagnostic::new("normalize() requires channel layout", e.span))?;
                    let c = match t.shape[ax] { Dim::Fixed(c) => c, _ => return Err(Diagnostic::new("normalize() requires static channel count", e.span)) };
                    validate_norm_params(&mean, &std, Some(c), e.span)?;
                    t.domain = Domain::Normalized { mean, std };
                    Ok(Type::Tensor(t))
                }
                "permute" => {
                    let a1 = args.get(1).ok_or_else(|| Diagnostic::new("permute() expects layout transition", e.span))?;
                    let (from, to) = match a1.value.kind {
                        ExprKind::LayoutTransition { from, to } => (from, to),
                        _ => return Err(Diagnostic::new("expected layout transition like HWC -> CHW", a1.span)),
                    };
                    if t.layout != from { return Err(Diagnostic::new(format!("permute() expected {}, found {}", from, t.layout), e.span)); }
                    t.shape = match (from, to) {
                        (Layout::Hwc, Layout::Chw) => vec![t.shape[2].clone(), t.shape[0].clone(), t.shape[1].clone()],
                        (Layout::Chw, Layout::Hwc) => vec![t.shape[1].clone(), t.shape[2].clone(), t.shape[0].clone()],
                        (Layout::Nhwc, Layout::Nchw) => vec![t.shape[0].clone(), t.shape[3].clone(), t.shape[1].clone(), t.shape[2].clone()],
                        (Layout::Nchw, Layout::Nhwc) => vec![t.shape[0].clone(), t.shape[2].clone(), t.shape[3].clone(), t.shape[1].clone()],
                        _ => return Err(Diagnostic::new(format!("unsupported permute {} -> {}", from, to), a1.span)),
                    };
                    t.layout = to;
                    Ok(Type::Tensor(t))
                }
                "unsqueeze" => {
                    let ax = nonneg_usize(&named(args, "axis", e.span, "unsqueeze")?.value, "axis")?;
                    if ax > t.shape.len() { return Err(Diagnostic::new("unsqueeze axis out of bounds", e.span)); }
                    t.shape.insert(ax, Dim::Fixed(1));
                    t.layout = match (t.layout, ax) {
                        (Layout::Chw, 0) => Layout::Nchw,
                        (Layout::Hwc, 0) => Layout::Nhwc,
                        (Layout::C, 0) => Layout::Nc,
                        _ => Layout::None,
                    };
                    Ok(Type::Tensor(t))
                }
                "squeeze" => {
                    let ax = nonneg_usize(&named(args, "axis", e.span, "squeeze")?.value, "axis")?;
                    if ax >= t.shape.len() || t.shape[ax] != Dim::Fixed(1) { return Err(Diagnostic::new("squeeze axis must have dim 1", e.span)); }
                    t.shape.remove(ax);
                    t.layout = match (t.layout, ax) {
                        (Layout::Nchw, 0) => Layout::Chw,
                        (Layout::Nhwc, 0) => Layout::Hwc,
                        (Layout::Nc, 0) => Layout::C,
                        _ => Layout::None,
                    };
                    Ok(Type::Tensor(t))
                }
                "softmax" => {
                    let ax = nonneg_usize(&named(args, "axis", e.span, "softmax")?.value, "axis")?;
                    if t.dtype != DType::F32 || t.domain != Domain::Logits || ax >= t.shape.len() {
                        return Err(Diagnostic::new("softmax() requires (f32, Logits) and valid axis", e.span));
                    }
                    t.domain = Domain::Probs;
                    Ok(Type::Tensor(t))
                }
                "topk" => {
                    let k = pos_usize(&named(args, "k", e.span, "topk")?.value, "k")?;
                    let into = named(args, "into", e.span, "topk")?;
                    let sname = match &into.value.kind { ExprKind::Ident(s) => s.clone(), _ => return Err(Diagnostic::new("into= must be struct name", into.span)) };
                    let sdef = structs.get(&sname).ok_or_else(|| Diagnostic::new(format!("unknown struct '{}'", sname), into.span))?;
                    let ok = sdef.fields.len() == 2 && sdef.fields[0].0 == "class_id" && sdef.fields[0].1 == Type::Scalar(DType::U32)
                        && sdef.fields[1].0 == "score" && sdef.fields[1].1 == Type::Scalar(DType::F32);
                    if !ok { return Err(Diagnostic::new("topk struct must be (class_id: u32, score: f32)", into.span)); }
                    if t.dtype != DType::F32 || t.domain != Domain::Probs || t.shape.len() != 1 {
                        return Err(Diagnostic::new("topk() requires rank-1 (f32, Probs)", e.span));
                    }
                    match t.shape[0] {
                        Dim::Fixed(c) if k <= c => Ok(Type::List { elem: Box::new(Type::Struct(sname)), len: k }),
                        _ => Err(Diagnostic::new(format!("topk k={} out of bounds", k), e.span)),
                    }
                }
                _ => Err(Diagnostic::new(format!("unknown primitive or model '{}'", callee), e.span)),
            }
        }
        _ => Err(Diagnostic::new("expected variable or stage call", e.span)),
    }
}
