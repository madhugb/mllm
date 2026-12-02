use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders/mllm.metal");
    println!("cargo:rustc-check-cfg=cfg(mllm_metal4)");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let shader_src = PathBuf::from("shaders/mllm.metal");
    let air_path = out_dir.join("mllm.air");
    let metallib_path = out_dir.join("mllm.metallib");

    // Prefer Metal 4.0 (enables M5 GPU Neural Accelerators via mpp::tensor_ops),
    // falling back cleanly to Metal 3.2 on older macOS SDKs.
    let status_m4 = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal4.0",
            "-O3",
            "-ffast-math",
            "-c",
            shader_src.to_str().unwrap(),
            "-o",
            air_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke `xcrun -sdk macosx metal`");

    let status = if status_m4.success() {
        println!("cargo:rustc-cfg=mllm_metal4");
        status_m4
    } else {
        Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.2",
                "-O3",
                "-ffast-math",
                "-c",
                shader_src.to_str().unwrap(),
                "-o",
                air_path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke `xcrun -sdk macosx metal` (metal3.2 fallback)")
    };

    assert!(
        status.success(),
        "Metal shader compilation failed (exit code: {status})"
    );

    let status = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metallib",
            air_path.to_str().unwrap(),
            "-o",
            metallib_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke `xcrun -sdk macosx metallib`");

    assert!(
        status.success(),
        "metallib linking failed (exit code: {status})"
    );
}
