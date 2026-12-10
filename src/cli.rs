use crate::ast::DType;
use crate::{codegen, compile_check, OnnxIoMeta, OnnxMetadataProvider};
use std::collections::HashMap;
use std::{env, fs, path::Path, process};

#[cfg(feature = "onnx")]
use crate::onnx_bridge::{emit_burn_onnx_model, OnnxIrProvider};
#[cfg(feature = "onnx")]
use std::collections::BTreeSet;

struct MockMobileNet;
impl OnnxMetadataProvider for MockMobileNet {
    fn inspect(&self, path: &str) -> Result<OnnxIoMeta, String> {
        if path.ends_with("mobilenetv3_small.onnx") {
            Ok(OnnxIoMeta {
                input_shape: vec![1, 3, 224, 224],
                input_dtype: DType::F32,
                output_shape: vec![1, 1000],
                output_dtype: DType::F32,
            })
        } else {
            Err(format!("mock provider only knows mobilenetv3_small.onnx, got '{}'", path))
        }
    }
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: pipeseal [check|inspect|build] FILE [--out DIR] [--mock]");
        process::exit(1);
    }
    let (cmd, file) = (args[1].as_str(), args[2].as_str());
    let use_mock = args.iter().any(|a| a == "--mock");

    let src = fs::read_to_string(file).unwrap_or_else(|e| {
        eprintln!("failed to read '{}': {}", file, e);
        process::exit(1);
    });

    #[cfg(feature = "onnx")]
    let provider: &dyn OnnxMetadataProvider = if use_mock { &MockMobileNet } else { &OnnxIrProvider };
    #[cfg(not(feature = "onnx"))]
    let provider: &dyn OnnxMetadataProvider = {
        let _ = use_mock;
        &MockMobileNet
    };

    let (prog, checked) = match compile_check(&src, provider) {
        Ok(res) => res,
        Err(errs) => {
            for e in errs {
                eprintln!("{}", e.render(file, &src));
            }
            process::exit(1);
        }
    };

    match cmd {
        "check" => println!("ok: {} ({} pipeline(s) verified)", file, checked.len()),
        "inspect" => {
            for p in &checked {
                println!("pipeline {} -> {}", p.name, p.return_type);
                for stage in &p.stage_order {
                    let ty = &p.binding_types[stage];
                    let plan = p.use_plans[stage];
                    println!("  {:<12} [{:<6?}] {}", stage, plan, ty);
                }
            }
        }
        "build" => {
            let out_dir = args
                .iter()
                .position(|a| a == "--out")
                .and_then(|i| args.get(i + 1))
                .map(String::as_str)
                .unwrap_or("out");

            let mut model_stems: HashMap<String, String> = HashMap::new();

            #[cfg(feature = "onnx")]
            if !use_mock {
                let models_dir = Path::new(out_dir).join("core/src/models");
                let weights_dir = Path::new(out_dir).join("weights");
                let mut unique_stems: BTreeSet<String> = BTreeSet::new();

                for m in &prog.models {
                    let stem = emit_burn_onnx_model(&m.path, &models_dir, &weights_dir)
                        .unwrap_or_else(|e| {
                            eprintln!("burn-onnx failed for '{}': {}", m.name, e);
                            process::exit(1);
                        });
                    unique_stems.insert(stem.clone());
                    model_stems.insert(m.name.clone(), stem);
                }

                let mod_rs: String = unique_stems
                    .into_iter()
                    .map(|s| format!("pub mod {};\n", s))
                    .collect();
                fs::create_dir_all(&models_dir).unwrap_or_else(|e| {
                    eprintln!("mkdir failed: {}", e);
                    process::exit(1);
                });
                fs::write(models_dir.join("mod.rs"), mod_rs).unwrap_or_else(|e| {
                    eprintln!("failed to write models/mod.rs: {}", e);
                    process::exit(1);
                });
            }

            let ws = codegen::emit_workspace(&prog, &checked[0], &model_stems).unwrap_or_else(|e| {
                eprintln!("codegen error: {}", e);
                process::exit(1);
            });
            for (rel_path, content) in ws.files {
                let full = Path::new(out_dir).join(rel_path);
                if let Some(parent) = full.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                fs::write(&full, content).unwrap_or_else(|e| {
                    eprintln!("write failed ({}): {}", full.display(), e);
                    process::exit(1);
                });
            }
            println!("wrote generated workspace to {}", out_dir);
        }
        other => {
            eprintln!("unknown command '{}'; expected 'check', 'inspect', or 'build'", other);
            process::exit(1);
        }
    }
}
