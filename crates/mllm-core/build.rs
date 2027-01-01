use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADER_MODULES: &[&str] = &[
    "norm_rope",
    "gemv",
    "quant",
    "gemm_m4",
    "attention",
    "sampling",
    "deltanet",
    "moe_m4",
    "vision_gemma4",
    "qwen4",
    "kv_quant",
    "gguf_quant",
];

fn compile_air(std_flag: &str, shader_src: &Path, air_path: &Path) -> bool {
    let status = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            std_flag,
            "-O3",
            "-ffast-math",
            "-I",
            "shaders",
            "-c",
            shader_src.to_str().unwrap(),
            "-o",
            air_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke `xcrun -sdk macosx metal`");
    status.success()
}

fn main() {
    println!("cargo:rerun-if-changed=shaders/common.h");
    for module in SHADER_MODULES {
        println!("cargo:rerun-if-changed=shaders/{module}.metal");
    }
    println!("cargo:rustc-check-cfg=cfg(mllm_metal4)");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let metallib_path = out_dir.join("mllm.metallib");

    // Probe Metal 4.0 support once on the smallest module (enables M5 GPU Neural
    // Accelerators via mpp::tensor_ops), falling back cleanly to Metal 3.2 on older SDKs.
    let probe_src = PathBuf::from("shaders/sampling.metal");
    let probe_air = out_dir.join("sampling.air");
    let std_flag = if compile_air("-std=metal4.0", &probe_src, &probe_air) {
        println!("cargo:rustc-cfg=mllm_metal4");
        "-std=metal4.0"
    } else {
        assert!(
            compile_air("-std=metal3.2", &probe_src, &probe_air),
            "Metal shader compilation failed for sampling.metal under metal3.2 fallback"
        );
        "-std=metal3.2"
    };

    // Compile all remaining shader modules in parallel into individual .air objects.
    let remaining: Vec<&str> = SHADER_MODULES
        .iter()
        .copied()
        .filter(|&m| m != "sampling")
        .collect();

    std::thread::scope(|scope| {
        let handles: Vec<_> = remaining
            .iter()
            .map(|&module| {
                let src = PathBuf::from(format!("shaders/{module}.metal"));
                let air = out_dir.join(format!("{module}.air"));
                scope.spawn(move || {
                    assert!(
                        compile_air(std_flag, &src, &air),
                        "Metal shader compilation failed for {module}.metal ({std_flag})"
                    );
                })
            })
            .collect();

        for handle in handles {
            handle.join().expect("shader compiler thread panicked");
        }
    });

    // Link all .air objects into a single embedded mllm.metallib.
    let mut metallib_cmd = Command::new("xcrun");
    metallib_cmd.args(["-sdk", "macosx", "metallib"]);
    for module in SHADER_MODULES {
        metallib_cmd.arg(out_dir.join(format!("{module}.air")));
    }
    metallib_cmd.args(["-o", metallib_path.to_str().unwrap()]);

    let status = metallib_cmd
        .status()
        .expect("failed to invoke `xcrun -sdk macosx metallib`");

    assert!(
        status.success(),
        "metallib linking failed (exit code: {status})"
    );
}
