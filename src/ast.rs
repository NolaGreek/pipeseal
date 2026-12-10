use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
    pub len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub message: String,
    pub span: Span,
    pub note: Option<String>,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(message: impl Into<String>, span: Span) -> Self {
        Self { message: message.into(), span, note: None, help: None }
    }
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }
    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }
    pub fn render(&self, file: &str, src: &str) -> String {
        let line_text = src.lines().nth(self.span.line.saturating_sub(1)).unwrap_or("");
        let lnum = self.span.line.to_string();
        let pad = " ".repeat(lnum.len());
        let caret_pad = " ".repeat(self.span.col.saturating_sub(1));
        let carets = "^".repeat(self.span.len.max(1));
        let mut out = format!(
            "error: {}\n{} --> {}:{}:{}\n{} |\n{} | {}\n{} | {}{}",
            self.message, pad, file, self.span.line, self.span.col, pad, lnum, line_text, pad, caret_pad, carets
        );
        if let Some(n) = &self.note { out.push_str(&format!("\n{} = note: {}", pad, n)); }
        if let Some(h) = &self.help { out.push_str(&format!("\n{} = help: {}", pad, h)); }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalF32(u32);

impl CanonicalF32 {
    pub fn new(v: f32) -> Option<Self> {
        if !v.is_finite() { return None; }
        let bits = if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() };
        Some(Self(bits))
    }
    pub fn get(self) -> f32 { f32::from_bits(self.0) }
}
impl fmt::Display for CanonicalF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.get()) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType { U8, U32, F32, F64 }
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", match self { Self::U8 => "u8", Self::U32 => "u32", Self::F32 => "f32", Self::F64 => "f64" })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim { Fixed(usize), Sym(String) }
impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self { Self::Fixed(n) => write!(f, "{}", n), Self::Sym(s) => write!(f, "{}", s) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout { Hwc, Chw, Nchw, Nhwc, Nc, C, None }
impl Layout {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "HWC" => Some(Self::Hwc), "CHW" => Some(Self::Chw),
            "NCHW" => Some(Self::Nchw), "NHWC" => Some(Self::Nhwc),
            "NC" => Some(Self::Nc), "C" => Some(Self::C), "None" => Some(Self::None),
            _ => None,
        }
    }
    pub fn expected_rank(self) -> Option<usize> {
        match self {
            Self::Hwc | Self::Chw => Some(3),
            Self::Nchw | Self::Nhwc => Some(4),
            Self::Nc => Some(2),
            Self::C => Some(1),
            Self::None => None,
        }
    }
    pub fn channel_axis(self) -> Option<usize> {
        match self {
            Self::Hwc => Some(2),
            Self::Chw => Some(0),
            Self::Nchw => Some(1),
            Self::Nhwc => Some(3),
            _ => None,
        }
    }
}
impl fmt::Display for Layout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", match self {
            Self::Hwc => "HWC", Self::Chw => "CHW", Self::Nchw => "NCHW",
            Self::Nhwc => "NHWC", Self::Nc => "NC", Self::C => "C", Self::None => "None"
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color { Rgb, Bgr, Gray, None }
impl Color {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "RGB" => Some(Self::Rgb), "BGR" => Some(Self::Bgr),
            "Gray" => Some(Self::Gray), "None" => Some(Self::None),
            _ => None,
        }
    }
}
impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", match self { Self::Rgb => "RGB", Self::Bgr => "BGR", Self::Gray => "Gray", Self::None => "None" })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Domain {
    Range(CanonicalF32, CanonicalF32),
    Unit,
    Normalized { mean: Vec<CanonicalF32>, std: Vec<CanonicalF32> },
    Logits,
    Probs,
}
impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Range(lo, hi) => write!(f, "Range({}, {})", lo, hi),
            Self::Unit => write!(f, "Unit(0, 1)"),
            Self::Normalized { mean, std } => {
                let m: Vec<String> = mean.iter().map(|v| v.to_string()).collect();
                let s: Vec<String> = std.iter().map(|v| v.to_string()).collect();
                write!(f, "Normalized(({}), ({}))", m.join(", "), s.join(", "))
            }
            Self::Logits => write!(f, "Logits"),
            Self::Probs => write!(f, "Probs"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<Dim>,
    pub layout: Layout,
    pub color: Color,
    pub domain: Domain,
}
impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims: Vec<String> = self.shape.iter().map(|d| d.to_string()).collect();
        write!(f, "Tensor[{}, [{}], layout={}, color={}, domain={}]", self.dtype, dims.join(", "), self.layout, self.color, self.domain)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Scalar(DType),
    Struct(String),
    List { elem: Box<Type>, len: usize },
    Tensor(TensorType),
}
impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(d) => write!(f, "{}", d),
            Self::Struct(s) => write!(f, "{}", s),
            Self::List { elem, len } => write!(f, "List[{}, {}]", elem, len),
            Self::Tensor(t) => write!(f, "{}", t),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Program { pub structs: Vec<StructDef>, pub models: Vec<ModelDef>, pub pipelines: Vec<PipelineDef> }
#[derive(Debug, Clone)]
pub struct StructDef { pub name: String, pub fields: Vec<(String, Type, Span)>, pub span: Span }
#[derive(Debug, Clone)]
pub struct ModelDef { pub name: String, pub path: String, pub input: (TensorType, Span), pub output: (TensorType, Span), pub span: Span }
#[derive(Debug, Clone)]
pub struct PipelineDef { pub name: String, pub params: Vec<(String, Type, Span)>, pub ret_type: (Type, Span), pub bindings: Vec<Binding>, pub ret_expr: (Expr, Span), pub span: Span }
#[derive(Debug, Clone)]
pub struct Binding { pub name: String, pub annotation: Option<(Type, Span)>, pub expr: Expr, pub span: Span }
#[derive(Debug, Clone)]
pub struct Expr { pub kind: ExprKind, pub span: Span }
#[derive(Debug, Clone)]
pub enum ExprKind {
    Ident(String), Int(i64), Float(f64), Str(String),
    Tuple(Vec<Expr>),
    LayoutTransition { from: Layout, to: Layout },
    Call { callee: String, args: Vec<Arg> },
}
#[derive(Debug, Clone)]
pub struct Arg { pub name: Option<String>, pub value: Expr, pub span: Span }

pub fn validate_norm_params(mean: &[CanonicalF32], std: &[CanonicalF32], channels: Option<usize>, span: Span) -> Result<(), Diagnostic> {
    if mean.is_empty() || mean.len() != std.len() {
        return Err(Diagnostic::new(format!("mean length ({}) and std length ({}) must be non-empty and equal", mean.len(), std.len()), span));
    }
    if let Some(c) = channels {
        if mean.len() != c {
            return Err(Diagnostic::new(format!("normalize channel count mismatch: tensor has {} channels, got {}", c, mean.len()), span));
        }
    }
    for (idx, s) in std.iter().enumerate() {
        if s.get() <= 0.0 {
            return Err(Diagnostic::new(format!("invalid std[{}] = {}: standard deviation must be strictly greater than 0.0", idx, s), span));
        }
    }
    Ok(())
}

pub fn validate_tensor_type(tt: &TensorType, is_image: bool, span: Span) -> Result<(), Diagnostic> {
    if is_image {
        if !matches!(tt.layout, Layout::Hwc | Layout::Chw) {
            return Err(Diagnostic::new(format!("Image type requires layout HWC or CHW, found {}", tt.layout), span));
        }
        if tt.color == Color::None {
            return Err(Diagnostic::new("Image type requires a concrete color (RGB, BGR, or Gray)", span));
        }
    }
    if let Some(rank) = tt.layout.expected_rank() {
        if tt.shape.len() != rank {
            return Err(Diagnostic::new(format!("layout {} requires rank {}, found rank {}", tt.layout, rank, tt.shape.len()), span));
        }
    }
    if let Some(axis) = tt.layout.channel_axis() {
        if let Dim::Fixed(c) = tt.shape[axis] {
            match tt.color {
                Color::Rgb | Color::Bgr if c != 3 => return Err(Diagnostic::new(format!("color {} requires 3 channels, found {}", tt.color, c), span)),
                Color::Gray if c != 1 => return Err(Diagnostic::new(format!("color Gray requires 1 channel, found {}", c), span)),
                _ => {}
            }
            if let Domain::Normalized { mean, std } = &tt.domain {
                validate_norm_params(mean, std, Some(c), span)?;
            }
        }
    }
    Ok(())
}
