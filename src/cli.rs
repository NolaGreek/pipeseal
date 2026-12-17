use crate::onnx_bridge::{MockOnnxProvider, OnnxIrProvider, OnnxMetadataProvider};
use crate::{build_workspace_files, lower_and_check, verify_and_check_onnx};
use std::env;
use std::fs;
use std::path::Path;
use std::process;

#[cfg(feature = "onnx")]
use crate::onnx_bridge::emit_burn_onnx_model;

struct CliArgs {
    cmd: String,
    input_path: String,
    manifest_path: String,
    out_path: Option<String>,
    pipeline_name: Option<String>,
    use_mock: bool,
}

fn usage() {
    eprintln!("Usage:");
    eprintln!("  pipeseal check   <file.pipe|file.zir> --manifest <host.toml> [--mock]");
    eprintln!("  pipeseal inspect <file.pipe|file.zir> --manifest <host.toml> [--mock]");
    eprintln!("  pipeseal lower   <file.pipe>          --manifest <host.toml> [--out <out.zir>] [--mock]");
    eprintln!("  pipeseal build   <file.pipe|file.zir> --manifest <host.toml> [--out <dir>] [--pipeline-name <name>] [--mock]");
}

fn parse_args(args: &[String]) -> Result<CliArgs, String> {
    if args.len() < 2 {
        return Err("missing subcommand (expected 'check', 'inspect', 'lower', or 'build')".into());
    }
    let cmd = args[1].clone();
    if !matches!(cmd.as_str(), "check" | "inspect" | "lower" | "build") {
        return Err(format!("unknown subcommand '{}'", cmd));
    }

    let mut input_path: Option<String> = None;
    let mut manifest_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut pipeline_name: Option<String> = None;
    let mut use_mock = false;

    let mut i = 2;
    while i < args.len() {
        let a = &args[i];
        if a == "--manifest" {
            i += 1;
            if i >= args.len() {
                return Err("expected file path after --manifest".into());
            }
            manifest_path = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--manifest=") {
            manifest_path = Some(val.to_string());
        } else if a == "--out" {
            i += 1;
            if i >= args.len() {
                return Err("expected path after --out".into());
            }
            out_path = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--out=") {
            out_path = Some(val.to_string());
        } else if a == "--pipeline-name" {
            i += 1;
            if i >= args.len() {
                return Err("expected identifier after --pipeline-name".into());
            }
            pipeline_name = Some(args[i].clone());
        } else if let Some(val) = a.strip_prefix("--pipeline-name=") {
            pipeline_name = Some(val.to_string());
        } else if a == "--mock" {
            use_mock = true;
        } else if a.starts_with('-') {
            return Err(format!("unknown flag '{}'", a));
        } else if input_path.is_none() {
            input_path = Some(a.clone());
        } else {
            return Err(format!("unexpected positional argument '{}'", a));
        }
        i += 1;
    }

    let input = input_path.ok_or_else(|| "missing <file.pipe|file.zir> path".to_string())?;
    let manifest = manifest_path.ok_or_else(|| {
        "missing required --manifest <host.toml> (default-deny: host capability manifest is mandatory)"
            .to_string()
    })?;
    if out_path.is_some() && !matches!(cmd.as_str(), "lower" | "build") {
        return Err("--out is only valid with 'lower' or 'build'".into());
    }
    if pipeline_name.is_some() && cmd != "build" {
        return Err("--pipeline-name is only valid with 'build'".into());
    }

    Ok(CliArgs {
        cmd,
        input_path: input,
        manifest_path: manifest,
        out_path,
        pipeline_name,
        use_mock,
    })
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    let cli = match parse_args(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {}", e);
            usage();
            process::exit(1);
        }
    };

    let src = fs::read_to_string(&cli.input_path).unwrap_or_else(|e| {
        eprintln!("error: failed to read '{}': {}", cli.input_path, e);
        process::exit(1);
    });
    let manifest_src = fs::read_to_string(&cli.manifest_path).unwrap_or_else(|e| {
        eprintln!(
            "error: failed to read manifest '{}': {}",
            cli.manifest_path, e
        );
        process::exit(1);
    });
    let is_pipe = cli.input_path.ends_with(".pipe");

    let provider: &dyn OnnxMetadataProvider = if cli.use_mock {
        &MockOnnxProvider
    } else if cfg!(feature = "onnx") {
        &OnnxIrProvider
    } else {
        &MockOnnxProvider
    };

    match cli.cmd.as_str() {
        "check" | "inspect" => {
            let report = match verify_and_check_onnx(&src, &manifest_src, is_pipe, provider) {
                Ok(r) => r,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };
            if cli.cmd == "check" {
                let total_uses: usize = report.checked.cap_usage.iter().map(|c| c.used).sum();
                println!(
                    "OK: {} verified against {} ({} instructions, {} capability uses, {} ONNX contract(s) checked, 0 taint leaks)",
                    cli.input_path,
                    cli.manifest_path,
                    report.checked.steps.len(),
                    total_uses,
                    report.onnx_paths.len()
                );
            } else {
                println!("=== Capabilities ({}) ===", cli.manifest_path);
                for c in &report.checked.cap_usage {
                    println!(
                        "  {:<5} -> {:<24} kind={:<5} uses={}/{}",
                        c.cap_id,
                        c.manifest_name,
                        c.kind.as_str(),
                        c.used,
                        c.max_uses
                    );
                }
                println!("=== Verified SSA Trace ({}) ===", cli.input_path);
                for s in &report.checked.steps {
                    println!(
                        "  L{:02} | {:<42} | {:<7} | {}",
                        s.line, s.label, s.taint, s.ty
                    );
                }
            }
        }
        "lower" => {
            if !is_pipe {
                eprintln!("error: 'lower' expects a '.pipe' source file");
                process::exit(1);
            }
            let zir = match lower_and_check(&src, &manifest_src, provider) {
                Ok(t) => t,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };
            if let Some(out_file) = &cli.out_path {
                if let Err(e) = fs::write(out_file, &zir) {
                    eprintln!("error: failed to write '{}': {}", out_file, e);
                    process::exit(1);
                }
                println!(
                    "OK: lowered and verified {} to {} ({} bytes)",
                    cli.input_path,
                    out_file,
                    zir.len()
                );
            } else {
                print!("{}", zir);
            }
        }
        "build" => {
            let out_dir = cli.out_path.as_deref().unwrap_or("out");
            let report = match verify_and_check_onnx(&src, &manifest_src, is_pipe, provider) {
                Ok(r) => r,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };

            #[cfg(feature = "onnx")]
            let model_stem: Option<String> = if !cli.use_mock && !report.onnx_paths.is_empty() {
                if report.onnx_paths.len() != 1 {
                    eprintln!(
                        "error: v0.4.0 build currently supports single-ONNX workspaces, got {}",
                        report.onnx_paths.len()
                    );
                    process::exit(1);
                }
                let models_dir = Path::new(out_dir).join("core/src/models");
                let weights_dir = Path::new(out_dir).join("weights");
                let stem = emit_burn_onnx_model(&report.onnx_paths[0], &models_dir, &weights_dir)
                    .unwrap_or_else(|e| {
                        eprintln!("error: burn-onnx failed for '{}': {}", report.onnx_paths[0], e);
                        process::exit(1);
                    });
                fs::create_dir_all(&models_dir).unwrap_or_else(|e| {
                    eprintln!("error: mkdir failed: {}", e);
                    process::exit(1);
                });
                fs::write(models_dir.join("mod.rs"), format!("pub mod {};\n", stem))
                    .unwrap_or_else(|e| {
                        eprintln!("error: failed to write models/mod.rs: {}", e);
                        process::exit(1);
                    });
                Some(stem)
            } else {
                None
            };
            #[cfg(not(feature = "onnx"))]
            let model_stem: Option<String> = {
                let _ = &report;
                None
            };

            let ws = match build_workspace_files(
                &src,
                &manifest_src,
                is_pipe,
                cli.pipeline_name.as_deref(),
                model_stem.as_deref(),
                provider,
            ) {
                Ok(w) => w,
                Err(diag) => {
                    eprintln!("{}", diag);
                    process::exit(1);
                }
            };

            for (rel_path, content) in &ws.files {
                let full = Path::new(out_dir).join(rel_path);
                if let Some(parent) = full.parent() {
                    if let Err(e) = fs::create_dir_all(parent) {
                        eprintln!(
                            "error: failed to create directory '{}': {}",
                            parent.display(),
                            e
                        );
                        process::exit(1);
                    }
                }
                if let Err(e) = fs::write(&full, content) {
                    eprintln!("error: failed to write '{}': {}", full.display(), e);
                    process::exit(1);
                }
            }
            println!(
                "OK: wrote verified 4-target workspace ({} files, model_stem={}) to {}",
                ws.files.len(),
                model_stem.as_deref().unwrap_or("mock"),
                out_dir
            );
        }
        _ => unreachable!(),
    }
}
