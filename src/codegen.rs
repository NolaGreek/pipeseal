use crate::ast::*;
use crate::checker::{CheckedPipeline, UsePlan};
use crate::codegen_bindings::*;
use std::collections::HashMap;

pub struct Workspace {
    pub files: HashMap<String, String>,
}

pub fn emit_workspace(
    prog: &Program,
    checked: &CheckedPipeline,
    model_stems: &HashMap<String, String>,
) -> Result<Workspace, String> {
    let pipe = prog
        .pipelines
        .iter()
        .find(|p| p.name == checked.name)
        .ok_or_else(|| format!("pipeline '{}' not found", checked.name))?;

    let mut files = HashMap::new();
    files.insert("Cargo.toml".into(), emit_workspace_cargo());
    files.insert("core/Cargo.toml".into(), emit_core_cargo());
    files.insert("core/src/resize.rs".into(), emit_core_resize());
    files.insert("core/src/runtime.rs".into(), emit_core_runtime());
    files.insert("core/src/lib.rs".into(), emit_core_lib(prog, pipe, checked, model_stems)?);
    files.insert("bindings/python/Cargo.toml".into(), emit_python_cargo());
    files.insert("bindings/python/src/lib.rs".into(), emit_python_binding(pipe));
    files.insert("bindings/wasm/Cargo.toml".into(), emit_wasm_cargo());
    files.insert("bindings/wasm/src/lib.rs".into(), emit_wasm_binding(pipe));
    files.insert("bindings/c/Cargo.toml".into(), emit_c_cargo());
    files.insert("bindings/c/src/lib.rs".into(), emit_c_binding(pipe));
    Ok(Workspace { files })
}

pub fn to_pascal(s: &str) -> String {
    s.split('_')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let mut c = p.chars();
            match c.next() {
                None => String::new(),
                Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            }
        })
        .collect()
}

fn count_expr_uses(e: &Expr, counts: &mut HashMap<String, usize>) {
    match &e.kind {
        ExprKind::Ident(n) => *counts.entry(n.clone()).or_insert(0) += 1,
        ExprKind::Tuple(items) => items.iter().for_each(|x| count_expr_uses(x, counts)),
        ExprKind::Call { args, .. } => args.iter().for_each(|a| count_expr_uses(&a.value, counts)),
        _ => {}
    }
}

fn consume_ident(name: &str, rem: &mut HashMap<String, usize>, by_ref: bool) -> String {
    let left = rem
        .get_mut(name)
        .map(|c| {
            let prev = *c;
            *c = c.saturating_sub(1);
            prev
        })
        .unwrap_or(1);
    if by_ref {
        format!("&{}", name)
    } else if left > 1 {
        format!("{}.clone()", name)
    } else {
        name.to_string()
    }
}

fn arg_by_name<'a>(args: &'a [Arg], key: &str) -> Result<&'a Expr, String> {
    args.iter()
        .find(|a| a.name.as_deref() == Some(key))
        .map(|a| &a.value)
        .ok_or_else(|| format!("missing named argument '{}'", key))
}

fn f32_slice_literal(e: &Expr) -> Result<String, String> {
    let items = match &e.kind {
        ExprKind::Tuple(v) => v,
        _ => return Err("expected numeric tuple".into()),
    };
    let parts: Result<Vec<String>, String> = items
        .iter()
        .map(|it| match it.kind {
            ExprKind::Int(v) => Ok(format!("{:?}_f32", v as f32)),
            ExprKind::Float(v) => Ok(format!("{:?}_f32", v as f32)),
            _ => Err("expected numeric literal in tuple".into()),
        })
        .collect();
    Ok(format!("&[{}]", parts?.join(", ")))
}

fn tensor_of<'a>(e: &Expr, checked: &'a CheckedPipeline) -> Result<&'a TensorType, String> {
    if let ExprKind::Ident(n) = &e.kind {
        if let Some(Type::Tensor(t)) = checked.binding_types.get(n) {
            return Ok(t);
        }
    }
    Err("expected typed tensor identifier".into())
}

fn emit_call(
    callee: &str,
    args: &[Arg],
    prog: &Program,
    checked: &CheckedPipeline,
    rem: &mut HashMap<String, usize>,
) -> Result<String, String> {
    if let Some(m) = prog.models.iter().find(|m| m.name == callee) {
        let inp = match &args[0].value.kind {
            ExprKind::Ident(n) => consume_ident(n, rem, false),
            _ => return Err("model argument must be identifier".into()),
        };
        let in_rank = m.input.0.shape.len();
        let out_dims: Vec<String> = m.output.0.shape.iter().map(|d| d.to_string()).collect();
        return Ok(format!(
            "rt::from_burn_tensor(self.{}.forward(rt::to_burn_tensor::<{}>({}, &self.device)), &[{}])?",
            m.name,
            in_rank,
            inp,
            out_dims.join(", ")
        ));
    }

    let p0_name = match &args[0].value.kind {
        ExprKind::Ident(n) => n.as_str(),
        _ => return Err(format!("{}() first argument must be identifier", callee)),
    };
    let p0_ty = tensor_of(&args[0].value, checked)?;

    match callee {
        "resize" => {
            let h = match arg_by_name(args, "height")?.kind { ExprKind::Int(v) => v, _ => return Err("bad height".into()) };
            let w = match arg_by_name(args, "width")?.kind { ExprKind::Int(v) => v, _ => return Err("bad width".into()) };
            let ch = match p0_ty.shape[2] { Dim::Fixed(c) => c, _ => 3 };
            let src = consume_ident(p0_name, rem, true);
            Ok(format!("rt::resize_pillow12_bilinear({}, height, width, {}, {}, {})?", src, ch, h, w))
        }
        "scale_unit" => {
            let src = consume_ident(p0_name, rem, true);
            let dims: Vec<String> = p0_ty
                .shape
                .iter()
                .enumerate()
                .map(|(idx, d)| match d {
                    Dim::Fixed(n) => n.to_string(),
                    Dim::Sym(_) => if idx == 0 { "height".into() } else { "width".into() },
                })
                .collect();
            Ok(format!("rt::scale_unit({}, &[{}])", src, dims.join(", ")))
        }
        "normalize" => {
            let mean = f32_slice_literal(arg_by_name(args, "mean")?)?;
            let std = f32_slice_literal(arg_by_name(args, "std")?)?;
            let ax = p0_ty.layout.channel_axis().ok_or("normalize missing channel axis")?;
            let src = consume_ident(p0_name, rem, false);
            Ok(format!("rt::normalize({}, {}, {}, {})?", src, mean, std, ax))
        }
        "permute" => {
            let perm = match args[1].value.kind {
                ExprKind::LayoutTransition { from: Layout::Hwc, to: Layout::Chw } => "&[2, 0, 1]",
                ExprKind::LayoutTransition { from: Layout::Chw, to: Layout::Hwc } => "&[1, 2, 0]",
                ExprKind::LayoutTransition { from: Layout::Nhwc, to: Layout::Nchw } => "&[0, 3, 1, 2]",
                ExprKind::LayoutTransition { from: Layout::Nchw, to: Layout::Nhwc } => "&[0, 2, 3, 1]",
                _ => return Err("unsupported permute".into()),
            };
            let src = consume_ident(p0_name, rem, false);
            Ok(format!("rt::permute({}, {})?", src, perm))
        }
        "unsqueeze" => {
            let ax = match arg_by_name(args, "axis")?.kind { ExprKind::Int(v) => v, _ => return Err("bad axis".into()) };
            let src = consume_ident(p0_name, rem, false);
            Ok(format!("rt::unsqueeze({}, {})?", src, ax))
        }
        "squeeze" => {
            let ax = match arg_by_name(args, "axis")?.kind { ExprKind::Int(v) => v, _ => return Err("bad axis".into()) };
            let src = consume_ident(p0_name, rem, false);
            Ok(format!("rt::squeeze({}, {})?", src, ax))
        }
        "softmax" => {
            let ax = match arg_by_name(args, "axis")?.kind { ExprKind::Int(v) => v, _ => return Err("bad axis".into()) };
            let src = consume_ident(p0_name, rem, false);
            Ok(format!("rt::softmax({}, {})?", src, ax))
        }
        "topk" => {
            let k = match arg_by_name(args, "k")?.kind { ExprKind::Int(v) => v, _ => return Err("bad k".into()) };
            let sname = match &arg_by_name(args, "into")?.kind { ExprKind::Ident(s) => s, _ => return Err("bad into".into()) };
            let src = consume_ident(p0_name, rem, true);
            Ok(format!("rt::topk({}, {}, |class_id, score| {} {{ class_id, score }})?", src, k, sname))
        }
        _ => Err(format!("unknown primitive '{}'", callee)),
    }
}

fn emit_core_lib(
    prog: &Program,
    pipe: &PipelineDef,
    checked: &CheckedPipeline,
    model_stems: &HashMap<String, String>,
) -> Result<String, String> {
    let mut rem: HashMap<String, usize> = HashMap::new();
    for b in &pipe.bindings { count_expr_uses(&b.expr, &mut rem); }
    count_expr_uses(&pipe.ret_expr.0, &mut rem);

    let mut out = String::from(
        "#![no_std]\n#![forbid(unsafe_code)]\nextern crate alloc;\n\npub mod resize;\npub mod runtime;\n"
    );
    if !model_stems.is_empty() {
        out.push_str("pub mod models;\n");
    }
    out.push_str("\nuse alloc::vec::Vec;\nuse burn::tensor::Device;\nuse runtime as rt;\npub use runtime::PipelineError;\n\n");

    for s in &prog.structs {
        out.push_str(&format!("#[repr(C)]\n#[derive(Debug, Clone, Copy, PartialEq)]\npub struct {} {{\n", s.name));
        for (fname, fty, _) in &s.fields {
            out.push_str(&format!("    pub {}: {},\n", fname, fty));
        }
        out.push_str("}\n\n");
    }

    for m in &prog.models {
        if !model_stems.contains_key(&m.name) {
            let ty = to_pascal(&m.name);
            let in_rank = m.input.0.shape.len();
            let out_rank = m.output.0.shape.len();
            let out_dims: Vec<String> = m.output.0.shape.iter().map(|d| d.to_string()).collect();
            out.push_str(&format!(
                "pub struct {ty}Model;\nimpl {ty}Model {{\n    pub fn from_bytes(_b: burn::tensor::Bytes, _d: &Device) -> Self {{ Self }}\n    pub fn forward(&self, x: burn::tensor::Tensor<{in_rank}>) -> burn::tensor::Tensor<{out_rank}> {{\n        burn::tensor::Tensor::zeros([{dims}], &x.device())\n    }}\n}}\n\n",
                dims = out_dims.join(", ")
            ));
        }
    }

    let session_name = format!("{}Session", to_pascal(&pipe.name));
    let ret_rs = match &pipe.ret_type.0 {
        Type::List { elem, .. } => format!("Result<Vec<{}>, PipelineError>", elem),
        other => format!("Result<{}, PipelineError>", other),
    };
    let p0 = &pipe.params[0].0;

    // Reusable session struct holding loaded weights + Device once
    out.push_str(&format!("pub struct {} {{\n", session_name));
    out.push_str("    device: Device,\n");
    for m in &prog.models {
        if let Some(stem) = model_stems.get(&m.name) {
            out.push_str(&format!("    {}: models::{}::Model,\n", m.name, stem));
        } else {
            let ty = to_pascal(&m.name);
            out.push_str(&format!("    {}: {}Model,\n", m.name, ty));
        }
    }
    out.push_str("}\n\n");

    out.push_str(&format!("impl {} {{\n", session_name));
    out.push_str("    pub fn from_bytes(model_bytes: &[u8]) -> Self {\n");
    out.push_str("        let device = Device::flex();\n");
    if prog.models.is_empty() {
        out.push_str("        let _ = model_bytes;\n");
        out.push_str("        Self { device }\n");
    } else {
        for m in &prog.models {
            out.push_str("        let bytes = burn::tensor::Bytes::from_bytes_vec(model_bytes.to_vec());\n");
            if let Some(stem) = model_stems.get(&m.name) {
                out.push_str(&format!("        let {} = models::{}::Model::from_bytes(bytes, &device);\n", m.name, stem));
            } else {
                let ty = to_pascal(&m.name);
                out.push_str(&format!("        let {} = {}Model::from_bytes(bytes, &device);\n", m.name, ty));
            }
        }
        let fields: Vec<String> = prog.models.iter().map(|m| m.name.clone()).collect();
        out.push_str(&format!("        Self {{ device, {} }}\n", fields.join(", ")));
    }
    out.push_str("    }\n\n");

    out.push_str(&format!(
        "    pub fn run(&self, {}: &[u8], height: usize, width: usize) -> {} {{\n",
        p0, ret_rs
    ));
    if prog.models.is_empty() {
        out.push_str("        let _ = &self.device;\n");
    }
    for b in &pipe.bindings {
        let rhs = match &b.expr.kind {
            ExprKind::Call { callee, args } => emit_call(callee, args, prog, checked, &mut rem)?,
            ExprKind::Ident(n) => consume_ident(n, &mut rem, false),
            _ => return Err("unsupported binding expression".into()),
        };
        let prefix = if checked.use_plans.get(&b.name) == Some(&UsePlan::Unused) { "_" } else { "" };
        out.push_str(&format!("        let {}{} = {};\n", prefix, b.name, rhs));
    }

    let ret_rhs = match &pipe.ret_expr.0.kind {
        ExprKind::Call { callee, args } => emit_call(callee, args, prog, checked, &mut rem)?,
        ExprKind::Ident(n) => consume_ident(n, &mut rem, false),
        _ => return Err("unsupported return expression".into()),
    };
    out.push_str(&format!("        Ok({})\n    }}\n}}\n\n", ret_rhs));

    // Backwards-compatible one-shot entrypoint
    out.push_str(&format!(
        "pub fn {}({}: &[u8], height: usize, width: usize, model_bytes: &[u8]) -> {} {{\n    {}::from_bytes(model_bytes).run({}, height, width)\n}}\n",
        pipe.name, p0, ret_rs, session_name, p0
    ));
    Ok(out)
}
