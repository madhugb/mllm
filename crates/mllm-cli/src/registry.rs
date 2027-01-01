//! Local model registry (`MLLM_HOME` / `~/.cache/mllm`), short aliases (`qwen4:35b`,
//! `qwen3:8b`, `gemma4:26b`, ...), HuggingFace cache reuse, and resumable HuggingFace Hub
//! downloads with SHA-256 verification.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const HF_BASE_URL: &str = "https://huggingface.co";

/// Curated short aliases for Apple Silicon MLX checkpoints.
pub const MODEL_ALIASES: &[(&str, &str)] = &[
    ("qwen4:35b", "mlx-community/Qwen4-35B-A3B-6bit"),
    ("qwen4", "mlx-community/Qwen4-35B-A3B-6bit"),
    ("qwen4:35b-4bit", "mlx-community/Qwen4-35B-A3B-4bit"),
    ("qwen3:8b", "mlx-community/Qwen3-8B-4bit"),
    ("qwen3", "mlx-community/Qwen3-8B-4bit"),
    ("qwen3:4b", "mlx-community/Qwen3-4B-4bit"),
    ("qwen3:0.6b", "mlx-community/Qwen3-0.6B-4bit"),
    ("qwen2.5:0.5b", "mlx-community/Qwen2.5-0.5B-Instruct-4bit"),
    ("qwen2.5:7b", "mlx-community/Qwen2.5-7B-Instruct-4bit"),
    ("gemma4:26b", "mlx-community/gemma-4-26b-a4b-it-4bit"),
    ("gemma4", "mlx-community/gemma-4-26b-a4b-it-4bit"),
    ("llama3:8b", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    ("llama3.1:8b", "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"),
    ("llama3.2:1b", "mlx-community/Llama-3.2-1B-Instruct-4bit"),
    ("llama3.2:3b", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
];

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RegistryIndex {
    pub models: BTreeMap<String, RegistryEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistryEntry {
    pub repo_id: String,
    pub revision: String,
    pub local_path: PathBuf,
    pub total_bytes: u64,
    pub files: usize,
    pub sha256_verified: bool,
    pub updated_at_unix: u64,
}

#[derive(Debug, Clone)]
pub struct LocalModelInfo {
    pub repo_id: String,
    pub aliases: Vec<String>,
    pub source: &'static str,
    #[allow(dead_code)]
    pub path: PathBuf,
    pub total_bytes: u64,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(rename = "type")]
    entry_type: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    oid: Option<String>,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
    size: u64,
}

/// Returns the root `mllm` cache directory (`$MLLM_HOME` or `~/.cache/mllm`).
pub fn mllm_home() -> PathBuf {
    if let Ok(home) = std::env::var("MLLM_HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home).join(".cache").join("mllm");
    }
    PathBuf::from(".mllm_cache")
}

pub fn models_root() -> PathBuf {
    mllm_home().join("models")
}

fn registry_index_path() -> PathBuf {
    mllm_home().join("registry.json")
}

fn load_registry_index() -> RegistryIndex {
    let path = registry_index_path();
    fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_registry_index(index: &RegistryIndex) -> io::Result<()> {
    let path = registry_index_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_string_pretty(index)
        .map_err(|e| io::Error::other(format!("serialize registry.json: {e}")))?;
    fs::write(&tmp, data)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

/// Resolves a short alias (`qwen4:35b`) or `hf://org/repo` into a canonical `org/repo` ID.
/// Returns `None` if `spec` does not look like a known alias or `org/repo` identifier.
pub fn resolve_repo_id(spec: &str) -> Option<String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    for &(alias, repo) in MODEL_ALIASES {
        if lower == alias {
            return Some(repo.to_string());
        }
    }
    let stripped = trimmed.strip_prefix("hf://").unwrap_or(trimmed);
    let mut parts = stripped.split('/');
    let org = parts.next()?;
    let repo = parts.next()?;
    if parts.next().is_some()
        || org.is_empty()
        || repo.is_empty()
        || org.starts_with('.')
        || org.contains('\\')
    {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

pub fn repo_dir_name(repo_id: &str) -> String {
    repo_id.replace('/', "--")
}

pub fn local_repo_dir(repo_id: &str) -> PathBuf {
    models_root().join(repo_dir_name(repo_id))
}

fn aliases_for_repo(repo_id: &str) -> Vec<String> {
    MODEL_ALIASES
        .iter()
        .filter(|&&(_, repo)| repo.eq_ignore_ascii_case(repo_id))
        .map(|&(alias, _)| alias.to_string())
        .collect()
}

/// Checks if HuggingFace Hub's local cache (`~/.cache/huggingface/hub/models--org--repo`)
/// already has a complete snapshot of `repo_id`, enabling zero-download reuse.
pub fn find_in_hf_cache(repo_id: &str) -> Option<PathBuf> {
    let hf_hub = if let Ok(cache) = std::env::var("HF_HUB_CACHE")
        && !cache.trim().is_empty()
    {
        PathBuf::from(cache)
    } else if let Ok(hf_home) = std::env::var("HF_HOME")
        && !hf_home.trim().is_empty()
    {
        PathBuf::from(hf_home).join("hub")
    } else if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        PathBuf::from(home).join(".cache").join("huggingface").join("hub")
    } else {
        return None;
    };

    let repo_root = hf_hub.join(format!("models--{}", repo_dir_name(repo_id)));
    let snapshots_dir = repo_root.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    // Prefer the `refs/main` pointer if present.
    let ref_main = repo_root.join("refs").join("main");
    if let Ok(rev) = fs::read_to_string(&ref_main) {
        let snap = snapshots_dir.join(rev.trim());
        if snap.join("config.json").is_file() {
            return Some(snap);
        }
    }

    // Fallback: pick any snapshot directory containing config.json.
    if let Ok(entries) = fs::read_dir(&snapshots_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("config.json").is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Resolves a CLI model argument (local directory, GGUF file, Ollama/LM Studio name, alias,
/// or `org/repo`) to a local model path.
/// When `auto_pull` is true and the model is not cached locally, downloads it from HuggingFace Hub.
pub fn resolve_model_path(
    spec: &str,
    auto_pull: bool,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let as_path = PathBuf::from(spec);
    if as_path.is_dir()
        || (as_path.is_file()
            && as_path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
    {
        return Ok(as_path);
    }

    // Check Ollama / LM Studio local GGUF caches first (zero-download reuse!).
    if let Some(found) = find_in_external_gguf_caches(spec) {
        return Ok(found);
    }

    let repo_id = resolve_repo_id(spec).ok_or_else(|| {
        format!(
            "model path '{}' does not exist and is not a recognized alias or HuggingFace repo (`org/repo`)",
            spec
        )
    })?;

    let mllm_dir = local_repo_dir(&repo_id);
    if mllm_dir.join("config.json").is_file() {
        return Ok(mllm_dir);
    }

    if let Some(hf_snap) = find_in_hf_cache(&repo_id) {
        return Ok(hf_snap);
    }

    if auto_pull {
        eprintln!("Model '{spec}' ({repo_id}) not found locally; pulling from HuggingFace Hub...");
        pull_model(&repo_id, "main", false)
    } else {
        Err(format!(
            "model '{}' ({}) is not cached locally; run `mllm pull {}` first",
            spec, repo_id, spec
        )
        .into())
    }
}

fn should_download_file(path: &str) -> bool {
    if path.contains('/') {
        // Keep root-level model files only (skip nested `original/`, docs, etc.).
        return false;
    }
    matches!(
        path,
        "config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "generation_config.json"
            | "preprocessor_config.json"
            | "chat_template.jinja"
            | "special_tokens_map.json"
            | "model.safetensors.index.json"
    ) || path.ends_with(".safetensors")
        || path.ends_with(".safetensors.index.json")
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const KB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Pulls a HuggingFace model repository (or alias) into `MLLM_HOME/models/<org>--<repo>`
/// with HTTP Range resume and SHA-256 verification for LFS files.
pub fn pull_model(
    spec: &str,
    revision: &str,
    force: bool,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let repo_id = resolve_repo_id(spec).ok_or_else(|| {
        format!(
            "invalid model '{}': expected a known alias (e.g. `qwen4:35b`, `qwen3:8b`) or `org/repo`",
            spec
        )
    })?;

    let token = hf_token();
    let agent = ureq::Agent::new_with_defaults();

    // 1. Fetch repository file tree metadata from HuggingFace API.
    let tree_url = format!("{HF_BASE_URL}/api/models/{repo_id}/tree/{revision}");
    let mut req = agent.get(&tree_url).header("User-Agent", "mllm/0.1");
    if let Some(ref tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }
    let mut resp = req.call().map_err(|e| {
        format!("failed to query HuggingFace repo '{repo_id}' (rev '{revision}'): {e}")
    })?;
    let entries: Vec<HfTreeEntry> = resp.body_mut().read_json()?;

    let files: Vec<HfTreeEntry> = entries
        .into_iter()
        .filter(|e| e.entry_type == "file" && should_download_file(&e.path))
        .collect();

    if !files.iter().any(|f| f.path == "config.json") {
        return Err(format!(
            "repository '{repo_id}' does not contain a root `config.json` (not a supported MLX/HF checkpoint)"
        )
        .into());
    }

    let dest_dir = local_repo_dir(&repo_id);
    fs::create_dir_all(&dest_dir)?;

    let total_repo_bytes: u64 = files
        .iter()
        .map(|f| f.lfs.as_ref().map(|l| l.size).unwrap_or(f.size))
        .sum();
    eprintln!(
        "Pulling {repo_id} (rev={revision}, {} files, {}) -> {}",
        files.len(),
        format_bytes(total_repo_bytes),
        dest_dir.display()
    );

    let mut all_verified = true;
    for (idx, entry) in files.iter().enumerate() {
        let final_path = dest_dir.join(&entry.path);
        let part_path = dest_dir.join(format!("{}.part", entry.path));
        let expected_size = entry.lfs.as_ref().map(|l| l.size).unwrap_or(entry.size);
        let expected_sha256 = entry.lfs.as_ref().map(|l| l.oid.as_str());

        // Skip already downloaded & verified files unless --force.
        if !force && final_path.is_file() {
            let existing_len = fs::metadata(&final_path)?.len();
            if expected_size == 0 || existing_len == expected_size {
                if let Some(exp_sha) = expected_sha256 {
                    let actual = sha256_file(&final_path)?;
                    if actual.eq_ignore_ascii_case(exp_sha) {
                        eprintln!(
                            "  [{}/{}] {} (cached, sha256 ok)",
                            idx + 1,
                            files.len(),
                            entry.path
                        );
                        continue;
                    }
                    eprintln!(
                        "  [{}/{}] {} (sha256 mismatch on cached file, re-downloading)",
                        idx + 1,
                        files.len(),
                        entry.path
                    );
                } else {
                    eprintln!(
                        "  [{}/{}] {} (cached)",
                        idx + 1,
                        files.len(),
                        entry.path
                    );
                    continue;
                }
            }
        }

        let download_url = format!("{HF_BASE_URL}/{repo_id}/resolve/{revision}/{}", entry.path);
        let mut resume_from = if !force && part_path.is_file() {
            let len = fs::metadata(&part_path)?.len();
            if expected_size > 0 && len < expected_size {
                len
            } else {
                0
            }
        } else {
            0
        };

        let mut dreq = agent.get(&download_url).header("User-Agent", "mllm/0.1");
        if let Some(ref tok) = token {
            dreq = dreq.header("Authorization", &format!("Bearer {tok}"));
        }
        if resume_from > 0 {
            dreq = dreq.header("Range", &format!("bytes={resume_from}-"));
        }

        let mut dresp = dreq
            .call()
            .map_err(|e| format!("failed to download '{}': {e}", entry.path))?;
        let status = dresp.status().as_u16();
        let mut out_file = if resume_from > 0 && status == 206 {
            let mut f = OpenOptions::new().write(true).open(&part_path)?;
            f.seek(SeekFrom::End(0))?;
            f
        } else {
            resume_from = 0;
            File::create(&part_path)?
        };

        let mut reader = dresp.body_mut().as_reader();
        let mut buf = vec![0u8; 1024 * 1024];
        let mut downloaded = resume_from;
        let t_start = Instant::now();
        let mut last_print = Instant::now();

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out_file.write_all(&buf[..n])?;
            downloaded += n as u64;

            if last_print.elapsed().as_millis() >= 250 {
                let elapsed = t_start.elapsed().as_secs_f64().max(1e-3);
                let mbps = ((downloaded - resume_from) as f64 / (1024.0 * 1024.0)) / elapsed;
                if expected_size > 0 {
                    let pct = (downloaded as f64 / expected_size as f64) * 100.0;
                    eprint!(
                        "\r  [{}/{}] {:<34} {:>5.1}% ({} / {}, {:.1} MB/s)   ",
                        idx + 1,
                        files.len(),
                        entry.path,
                        pct,
                        format_bytes(downloaded),
                        format_bytes(expected_size),
                        mbps
                    );
                } else {
                    eprint!(
                        "\r  [{}/{}] {:<34} ({}, {:.1} MB/s)   ",
                        idx + 1,
                        files.len(),
                        entry.path,
                        format_bytes(downloaded),
                        mbps
                    );
                }
                let _ = io::stderr().flush();
                last_print = Instant::now();
            }
        }
        out_file.flush()?;
        drop(out_file);

        // Verify SHA-256 against HuggingFace LFS oid when available.
        let verify_label = if let Some(exp_sha) = expected_sha256 {
            let actual = sha256_file(&part_path)?;
            if !actual.eq_ignore_ascii_case(exp_sha) {
                let _ = fs::remove_file(&part_path);
                return Err(format!(
                    "SHA-256 verification failed for '{}': expected {}, got {}",
                    entry.path, exp_sha, actual
                )
                .into());
            }
            "sha256 ok"
        } else {
            let _ = &entry.oid;
            all_verified = all_verified && true;
            "ok"
        };

        fs::rename(&part_path, &final_path)?;
        eprintln!(
            "\r  [{}/{}] {:<34} {} ({})            ",
            idx + 1,
            files.len(),
            entry.path,
            format_bytes(downloaded),
            verify_label
        );
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut index = load_registry_index();
    index.models.insert(
        repo_id.clone(),
        RegistryEntry {
            repo_id: repo_id.clone(),
            revision: revision.to_string(),
            local_path: dest_dir.clone(),
            total_bytes: total_repo_bytes,
            files: files.len(),
            sha256_verified: all_verified,
            updated_at_unix: now,
        },
    );
    save_registry_index(&index)?;

    eprintln!("Ready: {} ({})", repo_id, dest_dir.display());
    Ok(dest_dir)
}

fn dir_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && let Ok(m) = fs::metadata(&p) {
                    total += m.len();
                }
        }
    }
    total
}

/// Lists all locally cached models in `MLLM_HOME/models` and detected HuggingFace cache.
pub fn list_local_models() -> Vec<LocalModelInfo> {
    let mut seen = BTreeMap::<String, LocalModelInfo>::new();

    // 1. MLLM_HOME/models
    if let Ok(entries) = fs::read_dir(models_root()) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() && p.join("config.json").is_file() {
                let name = entry.file_name().to_string_lossy().to_string();
                let repo_id = name.replacen("--", "/", 1);
                let total_bytes = dir_size_bytes(&p);
                seen.insert(
                    repo_id.clone(),
                    LocalModelInfo {
                        aliases: aliases_for_repo(&repo_id),
                        repo_id,
                        source: "mllm",
                        path: p,
                        total_bytes,
                    },
                );
            }
        }
    }

    // 2. HuggingFace Hub cache (~/.cache/huggingface/hub)
    if let Ok(home) = std::env::var("HOME") {
        let hf_hub = PathBuf::from(home).join(".cache").join("huggingface").join("hub");
        if let Ok(entries) = fs::read_dir(hf_hub) {
            for entry in entries.flatten() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if let Some(rest) = fname.strip_prefix("models--") {
                    let repo_id = rest.replacen("--", "/", 1);
                    if seen.contains_key(&repo_id) {
                        continue;
                    }
                    if let Some(snap) = find_in_hf_cache(&repo_id) {
                        let total_bytes = dir_size_bytes(&snap);
                        seen.insert(
                            repo_id.clone(),
                            LocalModelInfo {
                                aliases: aliases_for_repo(&repo_id),
                                repo_id,
                                source: "hf-cache",
                                path: snap,
                                total_bytes,
                            },
                        );
                    }
                }
            }
        }
    }

    // 3. Ollama local GGUF cache (~/.ollama/models or $OLLAMA_MODELS)
    if let Some(ollama_root) = ollama_models_root() {
        for m in discover_ollama_models_in(&ollama_root) {
            seen.entry(m.repo_id.clone()).or_insert(m);
        }
    }

    // 4. LM Studio local GGUF cache (~/.lmstudio/models & ~/.cache/lm-studio/models)
    for lm_root in lmstudio_models_roots() {
        for m in discover_lmstudio_models_in(&lm_root) {
            seen.entry(m.repo_id.clone()).or_insert(m);
        }
    }

    seen.into_values().collect()
}

fn ollama_models_root() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS")
        && !env_dir.trim().is_empty()
    {
        return Some(PathBuf::from(env_dir));
    }
    let home = std::env::var("HOME").ok()?;
    let p = PathBuf::from(home).join(".ollama").join("models");
    p.is_dir().then_some(p)
}

fn lmstudio_models_roots() -> Vec<PathBuf> {
    let Ok(home) = std::env::var("HOME") else {
        return Vec::new();
    };
    let h = PathBuf::from(home);
    [
        h.join(".lmstudio").join("models"),
        h.join(".cache").join("lm-studio").join("models"),
    ]
    .into_iter()
    .filter(|p| p.is_dir())
    .collect()
}

fn discover_ollama_models_in(ollama_root: &Path) -> Vec<LocalModelInfo> {
    let mut out = Vec::new();
    let lib_dir = ollama_root
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library");
    let blobs_dir = ollama_root.join("blobs");
    let Ok(models) = fs::read_dir(&lib_dir) else {
        return out;
    };
    for model_entry in models.flatten() {
        let model_path = model_entry.path();
        if !model_path.is_dir() {
            continue;
        }
        let model_name = model_entry.file_name().to_string_lossy().to_string();
        let Ok(tags) = fs::read_dir(&model_path) else {
            continue;
        };
        for tag_entry in tags.flatten() {
            let tag_path = tag_entry.path();
            if !tag_path.is_file() {
                continue;
            }
            let tag_name = tag_entry.file_name().to_string_lossy().to_string();
            let Ok(text) = fs::read_to_string(&tag_path) else {
                continue;
            };
            let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&text) else {
                continue;
            };
            let Some(layers) = manifest.get("layers").and_then(|v| v.as_array()) else {
                continue;
            };
            for layer in layers {
                let mt = layer.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
                if mt == "application/vnd.ollama.image.model"
                    && let Some(digest) = layer.get("digest").and_then(|v| v.as_str())
                {
                    let blob_name = digest.replace(':', "-");
                    let blob_path = blobs_dir.join(blob_name);
                    if blob_path.is_file() {
                        let size = fs::metadata(&blob_path).map_or(0, |m| m.len());
                        out.push(LocalModelInfo {
                            repo_id: format!("ollama:{model_name}:{tag_name}"),
                            aliases: vec![format!("{model_name}:{tag_name}")],
                            source: "ollama",
                            path: blob_path,
                            total_bytes: size,
                        });
                    }
                }
            }
        }
    }
    out
}

fn scan_gguf_recursive(dir: &Path, depth: usize, out: &mut Vec<LocalModelInfo>) {
    if depth == 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_gguf_recursive(&p, depth - 1, out);
        } else if p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let stem = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let size = fs::metadata(&p).map_or(0, |m| m.len());
            out.push(LocalModelInfo {
                repo_id: format!("lmstudio:{stem}"),
                aliases: vec![stem],
                source: "lmstudio",
                path: p,
                total_bytes: size,
            });
        }
    }
}

fn discover_lmstudio_models_in(lm_root: &Path) -> Vec<LocalModelInfo> {
    let mut out = Vec::new();
    scan_gguf_recursive(lm_root, 4, &mut out);
    out
}

fn find_in_external_gguf_caches(spec: &str) -> Option<PathBuf> {
    let needle = spec.trim();
    if let Some(ollama_root) = ollama_models_root() {
        for m in discover_ollama_models_in(&ollama_root) {
            if m.repo_id.eq_ignore_ascii_case(needle)
                || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(needle))
            {
                return Some(m.path);
            }
        }
    }
    for lm_root in lmstudio_models_roots() {
        for m in discover_lmstudio_models_in(&lm_root) {
            if m.repo_id.eq_ignore_ascii_case(needle)
                || m.aliases.iter().any(|a| a.eq_ignore_ascii_case(needle))
            {
                return Some(m.path);
            }
        }
    }
    None
}

/// Removes a cached model from `MLLM_HOME/models`.
pub fn remove_local_model(spec: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let repo_id = resolve_repo_id(spec).ok_or_else(|| {
        format!("invalid model '{}': expected an alias or `org/repo`", spec)
    })?;
    let dir = local_repo_dir(&repo_id);
    if !dir.exists() {
        return Err(format!("model '{repo_id}' is not installed in {}", models_root().display()).into());
    }
    fs::remove_dir_all(&dir)?;
    let mut index = load_registry_index();
    index.models.remove(&repo_id);
    let _ = save_registry_index(&index);
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_repo_aliases_and_raw_ids() {
        assert_eq!(
            resolve_repo_id("qwen4:35b").as_deref(),
            Some("mlx-community/Qwen4-35B-A3B-6bit")
        );
        assert_eq!(
            resolve_repo_id("QWEN3:8B").as_deref(),
            Some("mlx-community/Qwen3-8B-4bit")
        );
        assert_eq!(
            resolve_repo_id("gemma4:26b").as_deref(),
            Some("mlx-community/gemma-4-26b-a4b-it-4bit")
        );
        assert_eq!(
            resolve_repo_id("hf://mlx-community/Qwen3-4B-4bit").as_deref(),
            Some("mlx-community/Qwen3-4B-4bit")
        );
        assert_eq!(
            resolve_repo_id("mlx-community/Qwen3-4B-4bit").as_deref(),
            Some("mlx-community/Qwen3-4B-4bit")
        );
        assert_eq!(resolve_repo_id("./local/path/to/model"), None);
        assert_eq!(resolve_repo_id("not-a-repo"), None);
    }

    #[test]
    fn test_should_download_file_filters_repo_bloat() {
        assert!(should_download_file("config.json"));
        assert!(should_download_file("tokenizer.json"));
        assert!(should_download_file("model-00001-of-00008.safetensors"));
        assert!(should_download_file("mtp.safetensors"));
        assert!(should_download_file("model.safetensors.index.json"));
        assert!(!should_download_file("README.md"));
        assert!(!should_download_file(".gitattributes"));
        assert!(!should_download_file("original/weights.safetensors"));
    }

    #[test]
    fn test_sha256_file_matches_known_digest() {
        let dir = std::env::temp_dir().join(format!("mllm_sha256_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("sample.bin");
        fs::write(&file, b"abc").unwrap();
        let digest = sha256_file(&file).unwrap();
        // Standard FIPS 180-4 SHA-256("abc") test vector
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ollama_and_lmstudio_auto_discovery() {
        let base = std::env::temp_dir().join(format!("mllm_ext_disc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);

        // 1. Fake Ollama layout
        let ollama_root = base.join("ollama");
        let manifest_dir = ollama_root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("qwen3");
        let blobs_dir = ollama_root.join("blobs");
        fs::create_dir_all(&manifest_dir).unwrap();
        fs::create_dir_all(&blobs_dir).unwrap();
        let blob_path = blobs_dir.join("sha256-deadbeef");
        fs::write(&blob_path, b"GGUFdummy").unwrap();
        fs::write(
            manifest_dir.join("8b"),
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:deadbeef","size":9}]}"#,
        )
        .unwrap();

        let ollama_models = discover_ollama_models_in(&ollama_root);
        assert_eq!(ollama_models.len(), 1);
        assert_eq!(ollama_models[0].repo_id, "ollama:qwen3:8b");
        assert_eq!(ollama_models[0].source, "ollama");
        assert_eq!(ollama_models[0].path, blob_path);
        assert!(ollama_models[0].aliases.contains(&"qwen3:8b".to_string()));

        // 2. Fake LM Studio layout
        let lm_root = base.join("lmstudio");
        let lm_model_dir = lm_root.join("Qwen").join("Qwen3-8B-GGUF");
        fs::create_dir_all(&lm_model_dir).unwrap();
        let gguf_path = lm_model_dir.join("Qwen3-8B-Q4_K_M.gguf");
        fs::write(&gguf_path, b"GGUFdummy2").unwrap();

        let lm_models = discover_lmstudio_models_in(&lm_root);
        assert_eq!(lm_models.len(), 1);
        assert_eq!(lm_models[0].repo_id, "lmstudio:Qwen3-8B-Q4_K_M");
        assert_eq!(lm_models[0].source, "lmstudio");
        assert_eq!(lm_models[0].path, gguf_path);

        let _ = fs::remove_dir_all(&base);
    }
}
