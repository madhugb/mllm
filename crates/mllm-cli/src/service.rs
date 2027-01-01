//! Native macOS `launchd` user agent management (`mllm service install|uninstall|status`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

const SERVICE_LABEL: &str = "com.mllm.server";

pub fn plist_path() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let home = std::env::var("HOME")?;
    Ok(PathBuf::from(home)
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{SERVICE_LABEL}.plist")))
}

pub fn render_launchd_plist(
    binary_path: &str,
    model: &str,
    host: &str,
    port: u16,
    kv_cache: &str,
    api_key: Option<&str>,
    log_path: &str,
) -> String {
    let mut args = vec![
        binary_path.to_string(),
        "serve".to_string(),
        model.to_string(),
        "--host".to_string(),
        host.to_string(),
        "--port".to_string(),
        port.to_string(),
        "--kv-cache".to_string(),
        kv_cache.to_string(),
    ];
    if let Some(key) = api_key
        && !key.is_empty()
    {
        args.push("--api-key".to_string());
        args.push(key.to_string());
    }
    let args_xml: String = args
        .iter()
        .map(|a| format!("        <string>{}</string>", xml_escape(a)))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{SERVICE_LABEL}</string>
    <key>ProgramArguments</key>
    <array>
{args_xml}
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>{log}</string>
    <key>StandardErrorPath</key>
    <string>{log}</string>
</dict>
</plist>
"#,
        log = xml_escape(log_path)
    )
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

pub fn install_service(
    model: &str,
    host: &str,
    port: u16,
    kv_cache: &str,
    api_key: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let exe = std::env::current_exe()?;
    let plist = plist_path()?;
    if let Some(parent) = plist.parent() {
        fs::create_dir_all(parent)?;
    }
    let home = std::env::var("HOME")?;
    let log_dir = PathBuf::from(home).join("Library").join("Logs");
    fs::create_dir_all(&log_dir)?;
    let log_path = log_dir.join("mllm-server.log");

    let xml = render_launchd_plist(
        &exe.to_string_lossy(),
        model,
        host,
        port,
        kv_cache,
        api_key,
        &log_path.to_string_lossy(),
    );
    fs::write(&plist, xml)?;

    let _ = Command::new("launchctl")
        .args(["unload", &plist.to_string_lossy()])
        .status();
    let status = Command::new("launchctl")
        .args(["load", "-w", &plist.to_string_lossy()])
        .status()?;
    if !status.success() {
        return Err(format!("launchctl load failed with status {status}").into());
    }
    println!(
        "Installed and started {SERVICE_LABEL}\n  plist : {}\n  logs  : {}\n  url   : http://{host}:{port}",
        plist.display(),
        log_path.display()
    );
    Ok(())
}

pub fn uninstall_service() -> Result<(), Box<dyn std::error::Error>> {
    let plist = plist_path()?;
    if plist.exists() {
        let _ = Command::new("launchctl")
            .args(["unload", "-w", &plist.to_string_lossy()])
            .status();
        fs::remove_file(&plist)?;
        println!("Stopped and removed {SERVICE_LABEL} ({})", plist.display());
    } else {
        println!("{SERVICE_LABEL} is not installed ({}).", plist.display());
    }
    Ok(())
}

pub fn service_status() -> Result<(), Box<dyn std::error::Error>> {
    let plist = plist_path()?;
    if !plist.exists() {
        println!("{SERVICE_LABEL}: not installed");
        return Ok(());
    }
    let out = Command::new("launchctl")
        .args(["list", SERVICE_LABEL])
        .output()?;
    if out.status.success() {
        println!("{SERVICE_LABEL}: running\n  plist: {}", plist.display());
    } else {
        println!("{SERVICE_LABEL}: installed (stopped)\n  plist: {}", plist.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_launchd_plist_contains_args_and_escapes_xml() {
        let xml = render_launchd_plist(
            "/usr/local/bin/mllm",
            "qwen3:8b",
            "127.0.0.1",
            8080,
            "q8",
            Some("sk-test&key"),
            "/tmp/mllm.log",
        );
        assert!(xml.contains("<string>com.mllm.server</string>"));
        assert!(xml.contains("<string>--kv-cache</string>"));
        assert!(xml.contains("<string>q8</string>"));
        assert!(xml.contains("<string>sk-test&amp;key</string>"));
        assert!(xml.contains("<key>KeepAlive</key>"));
    }
}
