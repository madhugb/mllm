#[cfg(target_os = "macos")]
mod anthropic;
#[cfg(target_os = "macos")]
mod cluster;
#[cfg(target_os = "macos")]
mod embeddings;
mod registry;
#[cfg(target_os = "macos")]
mod responses;
#[cfg(target_os = "macos")]
mod scheduler;
#[cfg(target_os = "macos")]
mod server;
#[cfg(target_os = "macos")]
mod service;

use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
#[cfg(target_os = "macos")]
use mllm_model::{
    Gemma4MetalModel, Gemma4PreprocessedImage, MetalTransformerModel, PreprocessedImage,
    Qwen35MetalModel, SpeculativeStrategy, generate_speculative, preprocess_gemma4_image_path,
    preprocess_image_path,
};
use mllm_model::{BpeTokenizer, ModelConfig, SafetensorsStore, StreamDecoder, TimeInfo, TransformerModel};

#[cfg(target_os = "macos")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum MetalBackend {
    Dense,
    Qwen,
    Gemma,
}

#[cfg(target_os = "macos")]
impl MetalBackend {
    fn for_config(config: &ModelConfig) -> Self {
        if config.is_gemma4() {
            Self::Gemma
        } else if config.is_qwen3_5() || config.is_qwen4() {
            Self::Qwen
        } else {
            Self::Dense
        }
    }
}

#[cfg(target_os = "macos")]
enum MetalModel {
    Dense(MetalTransformerModel),
    Qwen(Qwen35MetalModel),
    Gemma(Gemma4MetalModel),
}

#[cfg(target_os = "macos")]
impl MetalBackend {
    fn load(self, path: &std::path::Path) -> mllm_model::Result<MetalModel> {
        match self {
            Self::Dense => MetalTransformerModel::load_from_dir(path).map(MetalModel::Dense),
            Self::Qwen => Qwen35MetalModel::load_from_dir(path).map(MetalModel::Qwen),
            Self::Gemma => Gemma4MetalModel::load_from_dir(path).map(MetalModel::Gemma),
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliDevice {
    Cpu,
    Metal,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum CliKvQuant {
    F16,
    Q8,
    Q4,
}

#[cfg(target_os = "macos")]
impl From<CliKvQuant> for mllm_core::metal::KvQuantMode {
    fn from(v: CliKvQuant) -> Self {
        match v {
            CliKvQuant::F16 => Self::F16,
            CliKvQuant::Q8 => Self::Q8,
            CliKvQuant::Q4 => Self::Q4,
        }
    }
}

fn default_device() -> CliDevice {
    #[cfg(target_os = "macos")]
    {
        CliDevice::Metal
    }
    #[cfg(not(target_os = "macos"))]
    {
        CliDevice::Cpu
    }
}

#[derive(Parser, Debug)]
#[command(name = "mllm", version, about = "Minimal blazing-fast local LLM engine in Rust")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum ServiceAction {
    /// Install & start `mllm serve` as a macOS launchd user agent (`~/Library/LaunchAgents/com.mllm.server.plist`)
    Install {
        /// Local model directory, alias, or HuggingFace `org/repo`
        model: String,

        /// Bind host address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port
        #[arg(short, long, default_value_t = 8000)]
        port: u16,

        /// KV cache precision (`f16`, `q8`, `q4`)
        #[arg(long, value_enum, default_value_t = CliKvQuant::F16)]
        kv_cache: CliKvQuant,

        /// Optional API key for bearer / x-api-key authentication
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Stop and remove the macOS launchd user agent
    Uninstall,
    /// Show whether the macOS launchd user agent is installed and running
    Status,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Download a model from HuggingFace Hub (resumable, SHA-256 verified)
    Pull {
        /// Model alias (e.g. `qwen4:35b`, `qwen3:8b`, `gemma4:26b`) or HuggingFace `org/repo`
        model: String,

        /// Git revision / branch / tag on HuggingFace Hub
        #[arg(long, default_value = "main")]
        revision: String,

        /// Force re-download even if already cached and verified
        #[arg(long, default_value_t = false)]
        force: bool,
    },

    /// List locally cached models (`MLLM_HOME` and detected HuggingFace cache)
    #[command(alias = "ls")]
    List,

    /// Remove a cached model from `MLLM_HOME`
    Rm {
        /// Model alias or HuggingFace `org/repo` to remove
        model: String,
    },

    /// Run streaming text generation from a local directory, alias, or HuggingFace repo
    Run {
        /// Local model directory, alias (e.g. `qwen4:35b`, `qwen3:8b`), or HuggingFace `org/repo`
        model: String,

        /// User prompt text (reads from stdin if omitted)
        #[arg(short, long)]
        prompt: Option<String>,

        /// Optional image file path(s) for multimodal VLM prompts (e.g. Qwen 3.5)
        #[arg(short = 'i', long = "image")]
        images: Vec<PathBuf>,

        /// Enable reasoning `<think>` trace on models that support it (e.g. Qwen 3.5)
        #[arg(long, default_value_t = false)]
        think: bool,

        /// Optional system prompt
        #[arg(short, long)]
        system: Option<String>,

        /// Maximum number of new tokens to generate
        #[arg(short = 'n', long, default_value_t = 128)]
        max_tokens: usize,

        /// Sampling temperature (0.0 = greedy deterministic decoding)
        #[arg(short, long, default_value_t = 0.0)]
        temperature: f32,

        /// Top-P nucleus sampling threshold
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,

        /// Random seed for sampling
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Pass prompt raw without chat template wrapping
        #[arg(long, default_value_t = false)]
        raw: bool,

        /// Optional smaller draft model (path, alias, or `org/repo`) for speculative decoding (Metal)
        #[arg(long)]
        draft: Option<String>,

        /// Enable zero-VRAM N-gram prompt-lookup speculative decoding (Metal)
        #[arg(long, default_value_t = false)]
        ngram: bool,

        /// Number of speculative draft tokens proposed per verification step
        #[arg(long, default_value_t = 5)]
        draft_k: usize,

        /// Enable multi-Mac pipeline-parallel cluster inference (auto-discovers peers via Bonjour/LAN)
        #[arg(long, default_value_t = false)]
        cluster: bool,

        /// Explicit cluster worker addresses (e.g. `192.168.1.20:9001,192.168.1.21:9001`)
        #[arg(long, value_delimiter = ',')]
        peers: Vec<String>,

        /// KV cache precision (`f16`, `q8` ~1.88x smaller, `q4` ~3.20x smaller)
        #[arg(long, value_enum, default_value_t = CliKvQuant::F16)]
        kv_cache: CliKvQuant,

        /// Execution device (defaults to metal on macOS)
        #[arg(long, value_enum, default_value_t = default_device())]
        device: CliDevice,
    },

    /// Interactive multi-turn terminal chat with live prefix caching (Metal)
    Chat {
        /// Local model directory, GGUF file, Ollama/LM Studio name, alias, or HuggingFace `org/repo`
        model: String,

        /// Optional system prompt
        #[arg(short, long)]
        system: Option<String>,

        /// Maximum new tokens per assistant reply
        #[arg(short = 'n', long, default_value_t = 512)]
        max_tokens: usize,

        /// Sampling temperature (0.0 = greedy deterministic decoding)
        #[arg(short, long, default_value_t = 0.7)]
        temperature: f32,

        /// Top-P nucleus sampling threshold
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,

        /// KV cache precision (`f16`, `q8` ~1.88x smaller, `q4` ~3.20x smaller)
        #[arg(long, value_enum, default_value_t = CliKvQuant::F16)]
        kv_cache: CliKvQuant,

        /// Maximum conversation context length in tokens
        #[arg(long, default_value_t = 8192)]
        max_context: usize,
    },

    /// Start a secondary Mac cluster worker node (Bonjour `_mllm-worker._tcp` + TCP pipeline)
    Worker {
        /// TCP port to listen on for coordinator shard connections
        #[arg(short, long, default_value_t = 9001)]
        port: u16,
    },

    /// Start minimal OpenAI & Cerebras-compatible HTTP/SSE server (Metal)
    Serve {
        /// Local model directory, alias (e.g. `qwen4:35b`), or HuggingFace `org/repo`
        model: String,

        /// Optional smaller draft model (path, alias, or `org/repo`) for speculative decoding
        #[arg(long)]
        draft: Option<String>,

        /// Enable zero-VRAM N-gram prompt-lookup speculative decoding
        #[arg(long, default_value_t = false)]
        ngram: bool,

        /// Number of speculative draft tokens proposed per step
        #[arg(long, default_value_t = 5)]
        draft_k: usize,

        /// Bind host address
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port
        #[arg(short, long, default_value_t = 8000)]
        port: u16,

        /// Automatic Prefix Cache memory budget in MB (0 disables prefix caching)
        #[arg(long, default_value_t = 2048)]
        prefix_cache_mb: usize,

        /// Optional SSD directory to persist prefix cache snapshots across restarts (mmap reload)
        #[arg(long)]
        prefix_cache_dir: Option<PathBuf>,

        /// KV cache precision (`f16`, `q8`, `q4`)
        #[arg(long, value_enum, default_value_t = CliKvQuant::F16)]
        kv_cache: CliKvQuant,

        /// Serve over a multi-Mac pipeline-parallel cluster (auto-discovers LAN `mllm worker` nodes or uses `--peers`)
        #[arg(long, default_value_t = false)]
        cluster: bool,

        /// Comma-separated worker addresses (e.g. `192.168.1.20:9001,192.168.1.21:9001`)
        #[arg(long, value_delimiter = ',')]
        peers: Vec<String>,

        /// Optional API key required via `Authorization: Bearer <key>` or `x-api-key` (also reads `$MLLM_API_KEY`)
        #[arg(long)]
        api_key: Option<String>,

        /// Per-request inference timeout in seconds (0 = unlimited)
        #[arg(long, default_value_t = 300)]
        timeout: u64,
    },

    /// Manage `mllm serve` as an always-on macOS launchd background daemon
    Service {
        #[command(subcommand)]
        action: ServiceAction,
    },

    /// Zero-socket offline JSON-lines stdin/stdout chat engine (Metal)
    Stdio {
        /// Local model directory, alias, or HuggingFace `org/repo`
        model: String,

        /// Automatic Prefix Cache memory budget in MB (0 disables prefix caching)
        #[arg(long, default_value_t = 1024)]
        prefix_cache_mb: usize,

        /// Optional SSD directory to persist prefix cache snapshots across restarts (mmap reload)
        #[arg(long)]
        prefix_cache_dir: Option<PathBuf>,
    },

    /// Benchmark prefill & decode tok/s and achieved memory bandwidth (GB/s)
    Bench {
        /// Local model directory, alias, or HuggingFace `org/repo`
        model: String,

        /// Number of prompt tokens to prefill
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,

        /// Number of tokens to decode
        #[arg(long, default_value_t = 128)]
        gen_len: usize,

        /// Optional smaller draft model (path, alias, or `org/repo`) for speculative decoding benchmark
        #[arg(long)]
        draft: Option<String>,

        /// Enable N-gram prompt-lookup speculative decoding in benchmark
        #[arg(long, default_value_t = false)]
        ngram: bool,

        /// Number of speculative draft tokens per step
        #[arg(long, default_value_t = 5)]
        draft_k: usize,

        /// KV cache precision (`f16`, `q8` ~1.88x smaller, `q4` ~3.20x smaller)
        #[arg(long, value_enum, default_value_t = CliKvQuant::F16)]
        kv_cache: CliKvQuant,

        /// Execution device (defaults to metal on macOS)
        #[arg(long, value_enum, default_value_t = default_device())]
        device: CliDevice,
    },

    /// Inspect model config, quantization, and zero-copy Safetensors layout
    Inspect {
        /// Local model directory, alias, or HuggingFace `org/repo`
        model: String,
    },
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn collect_eos_ids(cfg: &ModelConfig, tokenizer: &BpeTokenizer) -> Vec<u32> {
    let mut eos_ids = cfg.eos_token_ids();
    for stop_lit in ["<|im_end|>", "<|eot_id|>", "<|endoftext|>", "</s>", "<turn|>", "<eos>"] {
        if let Some(id) = tokenizer.token_to_id(stop_lit)
            && !eos_ids.contains(&id)
        {
            eos_ids.push(id);
        }
    }
    eos_ids
}

fn format_spec_suffix(info: &TimeInfo) -> String {
    if let Some(rate) = info.speculative_acceptance_rate {
        format!(
            " | spec_accept: {:.1}% ({}/{})",
            rate * 100.0,
            info.speculative_accepted,
            info.speculative_proposed
        )
    } else {
        String::new()
    }
}

fn run_cli() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Pull {
            model,
            revision,
            force,
        } => {
            let path = registry::pull_model(&model, &revision, force)?;
            println!("{}", path.display());
        }

        Commands::List => {
            let models = registry::list_local_models();
            println!("MLLM_HOME: {}", registry::mllm_home().display());
            if models.is_empty() {
                println!("No local models cached yet. Try: mllm pull qwen3:8b");
            } else {
                println!(
                    "{:<44} {:<16} {:<10} {:>10}",
                    "MODEL", "ALIASES", "SOURCE", "SIZE"
                );
                for m in &models {
                    let aliases = if m.aliases.is_empty() {
                        "-".to_string()
                    } else {
                        m.aliases.join(",")
                    };
                    let size_gb = m.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                    println!(
                        "{:<44} {:<16} {:<10} {:>7.2} GB",
                        m.repo_id, aliases, m.source, size_gb
                    );
                }
            }
        }

        Commands::Rm { model } => {
            let removed = registry::remove_local_model(&model)?;
            println!("Removed {}", removed.display());
        }

        Commands::Run {
            model,
            prompt,
            images,
            think,
            system,
            max_tokens,
            temperature,
            top_p,
            seed,
            raw,
            draft,
            ngram,
            draft_k,
            cluster: use_cluster,
            peers,
            kv_cache,
            device,
        } => {
            let model_dir = registry::resolve_model_path(&model, true)?;
            let draft = draft
                .as_deref()
                .map(|d| registry::resolve_model_path(d, true))
                .transpose()?;
            let prompt = match prompt {
                Some(p) => p,
                None => {
                    let mut buf = String::new();
                    eprint!("> ");
                    let _ = io::stderr().flush();
                    let _ = io::stdin().read_line(&mut buf);
                    let trimmed = buf.trim().to_string();
                    if trimmed.is_empty() {
                        "Hello! Introduce yourself in one sentence.".to_string()
                    } else {
                        trimmed
                    }
                }
            };
            let t0 = Instant::now();
            let tokenizer = BpeTokenizer::from_dir(&model_dir)?;

            match device {
                CliDevice::Metal => {
                    #[cfg(not(target_os = "macos"))]
                    return Err("Metal backend is only available on macOS".into());

                    #[cfg(target_os = "macos")]
                    if use_cluster || !peers.is_empty() {
                        let resolved_peers = if peers.is_empty() {
                            eprintln!("[mllm-cluster] scanning LAN / Thunderbolt for `_mllm-worker._tcp` peers...");
                            cluster::discover_peers(1500)
                        } else {
                            peers
                        };
                        let cfg = ModelConfig::from_dir(&model_dir)?;
                        let prompt_str = if raw {
                            prompt.clone()
                        } else {
                            let mut msgs = Vec::new();
                            if let Some(sys) = system.as_deref() {
                                msgs.push(("system", sys));
                            }
                            msgs.push(("user", prompt.as_str()));
                            tokenizer.format_messages(&cfg.model_type, &msgs)
                        };
                        let prompt_tokens = tokenizer.encode(&prompt_str);
                        if prompt_tokens.is_empty() {
                            return Err("encoded prompt is empty".into());
                        }
                        let eos_ids = collect_eos_ids(&cfg, &tokenizer);
                        let max_seq = (prompt_tokens.len() + max_tokens + 64).max(512);
                        let mut pipe = cluster::ClusterPipeline::connect(
                            &model_dir,
                            &resolved_peers,
                            max_seq,
                        )?;
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[mllm-cluster] loaded {} ({}) in {:.1} ms | prompt: {} tokens",
                            cfg.model_type,
                            pipe.summary(),
                            load_ms,
                            prompt_tokens.len()
                        );
                        let mut stdout = io::stdout().lock();
                        let mut decoder = StreamDecoder::new(&tokenizer, true);
                        let time_info = pipe.generate(
                            &prompt_tokens,
                            max_tokens,
                            temperature,
                            top_p,
                            seed,
                            &eos_ids,
                            |tok| {
                                let piece = decoder.push(tok);
                                if !piece.is_empty() {
                                    let _ = write!(stdout, "{piece}");
                                    let _ = stdout.flush();
                                }
                                true
                            },
                        )?;
                        let tail = decoder.flush();
                        if !tail.is_empty() {
                            let _ = write!(stdout, "{tail}");
                        }
                        let _ = writeln!(stdout);
                        let _ = stdout.flush();
                        eprintln!(
                            "[mllm-cluster] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s)",
                            time_info.prompt_tokens,
                            time_info.prompt_ms,
                            time_info.prefill_tok_per_sec,
                            time_info.completion_tokens,
                            time_info.decode_ms,
                            time_info.decode_tok_per_sec,
                        );
                        return Ok(());
                    }

                    #[cfg(target_os = "macos")]
                    let loaded = {
                        let backend = MetalBackend::for_config(&ModelConfig::from_dir(&model_dir)?);
                        if backend == MetalBackend::Dense && !images.is_empty() {
                            return Err("--image prompts require a multimodal model (e.g. Qwen 3.5)".into());
                        }
                        backend.load(&model_dir)?
                    };
                    #[cfg(target_os = "macos")]
                    if let MetalModel::Gemma(mut model) = loaded {
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                        let mut pre_imgs: Vec<Gemma4PreprocessedImage> =
                            Vec::with_capacity(images.len());
                        if !images.is_empty() {
                            let vcfg = model.config.gemma4_vision_config.as_ref().ok_or(
                                "model config has no gemma4 vision_config for --image prompts",
                            )?;
                            for img_path in &images {
                                pre_imgs.push(preprocess_gemma4_image_path(img_path, vcfg)?);
                            }
                        }

                        let prompt_tokens = if raw && pre_imgs.is_empty() {
                            tokenizer.encode(&prompt)
                        } else {
                            model.build_prompt_tokens(
                                &tokenizer,
                                system.as_deref(),
                                &prompt,
                                &pre_imgs,
                                think,
                            )?
                        };
                        if prompt_tokens.is_empty() {
                            return Err("encoded prompt is empty".into());
                        }
                        let eos_ids = collect_eos_ids(&model.config, &tokenizer);

                        eprintln!(
                            "[mllm] loaded {} on {} ({:.1} MB active / {:.1} GB total weights, {:.1} GB GPU budget) in {:.1} ms | prompt: {} tokens{}",
                            model.config.model_type,
                            model.device_name(),
                            model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                            model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                            model.recommended_max_working_set_gb(),
                            load_ms,
                            prompt_tokens.len(),
                            if pre_imgs.is_empty() {
                                String::new()
                            } else {
                                format!(" ({} image(s))", pre_imgs.len())
                            }
                        );

                        let mut stdout = io::stdout().lock();
                        let mut decoder = StreamDecoder::new(&tokenizer, true);
                        let mut on_tok = |tok: u32| {
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                let _ = write!(stdout, "{piece}");
                                let _ = stdout.flush();
                            }
                        };

                        let (time_info, vision_ms) = model.generate_multimodal(
                            &prompt_tokens,
                            &pre_imgs,
                            max_tokens,
                            temperature,
                            top_p,
                            seed,
                            &eos_ids,
                            &mut on_tok,
                        )?;

                        let tail = decoder.flush();
                        if !tail.is_empty() {
                            let _ = write!(stdout, "{tail}");
                        }
                        let _ = writeln!(stdout);
                        let _ = stdout.flush();

                        if !pre_imgs.is_empty() {
                            eprintln!(
                                "[mllm] vision: {:.1} ms | prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s) | bw: {:.1} GB/s",
                                vision_ms,
                                time_info.prompt_tokens,
                                time_info.prompt_ms,
                                time_info.prefill_tok_per_sec,
                                time_info.completion_tokens,
                                time_info.decode_ms,
                                time_info.decode_tok_per_sec,
                                time_info.effective_bandwidth_gbps,
                            );
                        } else {
                            eprintln!(
                                "[mllm] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s) | bw: {:.1} GB/s",
                                time_info.prompt_tokens,
                                time_info.prompt_ms,
                                time_info.prefill_tok_per_sec,
                                time_info.completion_tokens,
                                time_info.decode_ms,
                                time_info.decode_tok_per_sec,
                                time_info.effective_bandwidth_gbps,
                            );
                        }
                    } else if let MetalModel::Qwen(mut model) = loaded {
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                        let mut pre_imgs: Vec<PreprocessedImage> = Vec::with_capacity(images.len());
                        if !images.is_empty() {
                            let vcfg = model.config.vision_config.as_ref().ok_or(
                                "model config has no vision_config for --image prompts",
                            )?;
                            let pp = model.config.preprocessor.clone().unwrap_or_default();
                            for img_path in &images {
                                pre_imgs.push(preprocess_image_path(img_path, vcfg, &pp)?);
                            }
                        }

                        let prompt_tokens = if raw && pre_imgs.is_empty() {
                            tokenizer.encode(&prompt)
                        } else {
                            let (toks, _) = model.build_prompt_tokens(
                                &tokenizer,
                                system.as_deref(),
                                &prompt,
                                &pre_imgs,
                                think,
                            )?;
                            toks
                        };
                        if prompt_tokens.is_empty() {
                            return Err("encoded prompt is empty".into());
                        }
                        let eos_ids = collect_eos_ids(&model.config, &tokenizer);

                        eprintln!(
                            "[mllm] loaded {} on {} ({:.1} MB active / {:.1} GB total weights, {:.1} GB GPU budget) in {:.1} ms | prompt: {} tokens{}",
                            model.config.model_type,
                            model.device_name(),
                            model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                            model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                            model.recommended_max_working_set_gb(),
                            load_ms,
                            prompt_tokens.len(),
                            if pre_imgs.is_empty() {
                                String::new()
                            } else {
                                format!(" ({} image(s))", pre_imgs.len())
                            }
                        );

                        let mut stdout = io::stdout().lock();
                        let mut decoder = StreamDecoder::new(&tokenizer, true);
                        let mut on_tok = |tok: u32| {
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                let _ = write!(stdout, "{piece}");
                                let _ = stdout.flush();
                            }
                        };

                        let (time_info, vision_ms) = model.generate_multimodal(
                            &prompt_tokens,
                            &pre_imgs,
                            max_tokens,
                            temperature,
                            top_p,
                            seed,
                            &eos_ids,
                            &mut on_tok,
                        )?;

                        let tail = decoder.flush();
                        if !tail.is_empty() {
                            let _ = write!(stdout, "{tail}");
                        }
                        let _ = writeln!(stdout);
                        let _ = stdout.flush();

                        if !pre_imgs.is_empty() {
                            eprintln!(
                                "[mllm] vision: {:.1} ms | prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s) | bw: {:.1} GB/s",
                                vision_ms,
                                time_info.prompt_tokens,
                                time_info.prompt_ms,
                                time_info.prefill_tok_per_sec,
                                time_info.completion_tokens,
                                time_info.decode_ms,
                                time_info.decode_tok_per_sec,
                                time_info.effective_bandwidth_gbps,
                            );
                        } else {
                            eprintln!(
                                "[mllm] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s) | bw: {:.1} GB/s",
                                time_info.prompt_tokens,
                                time_info.prompt_ms,
                                time_info.prefill_tok_per_sec,
                                time_info.completion_tokens,
                                time_info.decode_ms,
                                time_info.decode_tok_per_sec,
                                time_info.effective_bandwidth_gbps,
                            );
                        }
                    } else if let MetalModel::Dense(mut model) = loaded {
                        model.set_kv_quant(kv_cache.into());
                        let mut draft_model = if let Some(dd) = &draft {
                            Some(MetalTransformerModel::load_from_dir(dd)?)
                        } else {
                            None
                        };
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                        let formatted = if raw {
                            prompt
                        } else {
                            tokenizer.format_chat(&model.config.model_type, system.as_deref(), &prompt)
                        };
                        let prompt_tokens = tokenizer.encode(&formatted);
                        if prompt_tokens.is_empty() {
                            return Err("encoded prompt is empty".into());
                        }
                        let eos_ids = collect_eos_ids(&model.config, &tokenizer);

                        eprintln!(
                            "[mllm] loaded {} on {} ({:.1} MB active weights, {:.1} GB GPU budget) in {:.1} ms | prompt: {} tokens",
                            model.config.model_type,
                            model.device_name(),
                            model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                            model.recommended_max_working_set_gb(),
                            load_ms,
                            prompt_tokens.len()
                        );

                        let mut stdout = io::stdout().lock();
                        let mut decoder = StreamDecoder::new(&tokenizer, true);
                        let mut on_tok = |tok: u32| {
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                let _ = write!(stdout, "{piece}");
                                let _ = stdout.flush();
                            }
                        };

                        let time_info = if let Some(dm) = draft_model.as_mut() {
                            generate_speculative(
                                &mut model,
                                SpeculativeStrategy::DraftModel { draft: dm, draft_k },
                                &prompt_tokens,
                                max_tokens,
                                temperature,
                                top_p,
                                seed,
                                &eos_ids,
                                &mut on_tok,
                            )?
                        } else if ngram {
                            generate_speculative(
                                &mut model,
                                SpeculativeStrategy::NGram { draft_k },
                                &prompt_tokens,
                                max_tokens,
                                temperature,
                                top_p,
                                seed,
                                &eos_ids,
                                &mut on_tok,
                            )?
                        } else {
                            model.generate(
                                &prompt_tokens,
                                max_tokens,
                                temperature,
                                top_p,
                                seed,
                                &eos_ids,
                                &mut on_tok,
                            )?
                        };

                        let tail = decoder.flush();
                        if !tail.is_empty() {
                            write!(stdout, "{tail}")?;
                        }
                        writeln!(stdout)?;
                        stdout.flush()?;

                        eprintln!(
                            "[mllm] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.1} tok/s) | bw: {:.1} GB/s{}",
                            time_info.prompt_tokens,
                            time_info.prompt_ms,
                            time_info.prefill_tok_per_sec,
                            time_info.completion_tokens,
                            time_info.decode_ms,
                            time_info.decode_tok_per_sec,
                            time_info.effective_bandwidth_gbps,
                            format_spec_suffix(&time_info)
                        );
                    }
                }
                CliDevice::Cpu => {
                    if draft.is_some() || ngram {
                        return Err("Speculative decoding requires --device metal".into());
                    }
                    let mut model = TransformerModel::load_from_dir(&model_dir)?;
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                    let formatted = if raw {
                        prompt
                    } else {
                        tokenizer.format_chat(&model.config.model_type, system.as_deref(), &prompt)
                    };
                    let prompt_tokens = tokenizer.encode(&formatted);
                    if prompt_tokens.is_empty() {
                        return Err("encoded prompt is empty".into());
                    }
                    let eos_ids = collect_eos_ids(&model.config, &tokenizer);

                    eprintln!(
                        "[mllm] loaded {} on CPU ({:.1} MB active weights) in {:.1} ms | prompt: {} tokens",
                        model.config.model_type,
                        model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                        load_ms,
                        prompt_tokens.len()
                    );

                    let mut stdout = io::stdout().lock();
                    let mut decoder = StreamDecoder::new(&tokenizer, true);
                    let time_info = model.generate(
                        &prompt_tokens,
                        max_tokens,
                        temperature,
                        top_p,
                        seed,
                        &eos_ids,
                        |tok| {
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                let _ = write!(stdout, "{piece}");
                                let _ = stdout.flush();
                            }
                        },
                    )?;
                    let tail = decoder.flush();
                    if !tail.is_empty() {
                        write!(stdout, "{tail}")?;
                    }
                    writeln!(stdout)?;
                    stdout.flush()?;

                    eprintln!(
                        "[mllm] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.2} tok/s) | bw: {:.2} GB/s",
                        time_info.prompt_tokens,
                        time_info.prompt_ms,
                        time_info.prefill_tok_per_sec,
                        time_info.completion_tokens,
                        time_info.decode_ms,
                        time_info.decode_tok_per_sec,
                        time_info.effective_bandwidth_gbps
                    );
                }
            }
        }

        Commands::Chat {
            model,
            system,
            max_tokens,
            temperature,
            top_p,
            kv_cache,
            max_context,
        } => {
            #[cfg(not(target_os = "macos"))]
            {
                let _ = (model, system, max_tokens, temperature, top_p, kv_cache, max_context);
                return Err("`mllm chat` requires macOS Metal".into());
            }
            #[cfg(target_os = "macos")]
            {
                use std::io::BufRead;
                let model_dir = registry::resolve_model_path(&model, true)?;
                let t0 = Instant::now();
                let tokenizer = BpeTokenizer::from_dir(&model_dir)?;
                let mut m = MetalTransformerModel::load_from_dir(&model_dir)?;
                m.set_kv_quant(kv_cache.into());
                let eos_ids = collect_eos_ids(&m.config, &tokenizer);
                let mut kv = m.create_kv_cache(max_context)?;
                let mut history: Vec<(String, String)> = Vec::new();
                if let Some(sys) = system {
                    history.push(("system".to_owned(), sys));
                }
                let mut cached_tokens: Vec<u32> = Vec::new();

                eprintln!(
                    "[mllm chat] loaded {} on {} ({:.1} MB weights | KV: {:?} {:.1} MB for {} ctx) in {:.1} ms",
                    m.config.model_type,
                    m.device_name(),
                    m.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                    kv.kv_quant(),
                    kv.total_bytes() as f64 / (1024.0 * 1024.0),
                    max_context,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                eprintln!("[mllm chat] commands: /clear, /stats, /quit");

                let stdin = io::stdin();
                let mut lines = stdin.lock().lines();
                let mut turn = 0u64;
                loop {
                    eprint!("\n> ");
                    let _ = io::stderr().flush();
                    let Some(line) = lines.next() else { break };
                    let input = line?.trim().to_owned();
                    if input.is_empty() {
                        continue;
                    }
                    match input.as_str() {
                        "/quit" | "/exit" => break,
                        "/clear" => {
                            history.retain(|(r, _)| r == "system");
                            kv.reset();
                            cached_tokens.clear();
                            eprintln!("[mllm chat] conversation cleared.");
                            continue;
                        }
                        "/stats" => {
                            eprintln!(
                                "[mllm chat] kv_len={}/{} | kv_mode={:?} ({:.1} MB) | turns={}",
                                kv.seq_len(),
                                kv.max_seq_len(),
                                kv.kv_quant(),
                                kv.total_bytes() as f64 / (1024.0 * 1024.0),
                                turn
                            );
                            continue;
                        }
                        _ => {}
                    }

                    history.push(("user".to_owned(), input));
                    let msg_refs: Vec<(&str, &str)> = history
                        .iter()
                        .map(|(r, c)| (r.as_str(), c.as_str()))
                        .collect();
                    let prompt_str = tokenizer.format_messages(&m.config.model_type, &msg_refs);
                    let prompt_tokens = tokenizer.encode(&prompt_str);
                    if prompt_tokens.len() + 4 >= max_context {
                        eprintln!("[mllm chat] context limit reached ({max_context}); run /clear.");
                        history.pop();
                        continue;
                    }

                    let mut stdout = io::stdout().lock();
                    let mut decoder = StreamDecoder::new(&tokenizer, true);
                    let mut reply_text = String::new();
                    let (info, new_state_tokens) = m.generate_tokens_with_kv_state(
                        &prompt_tokens,
                        max_tokens,
                        temperature,
                        top_p,
                        42 + turn,
                        &eos_ids,
                        &mut kv,
                        &cached_tokens,
                        None,
                        |tok| {
                            let piece = decoder.push(tok);
                            if !piece.is_empty() {
                                reply_text.push_str(&piece);
                                let _ = write!(stdout, "{piece}");
                                let _ = stdout.flush();
                            }
                            true
                        },
                    )?;
                    let tail = decoder.flush();
                    if !tail.is_empty() {
                        reply_text.push_str(&tail);
                        let _ = write!(stdout, "{tail}");
                    }
                    let _ = writeln!(stdout);
                    let _ = stdout.flush();

                    cached_tokens = new_state_tokens;
                    history.push(("assistant".to_owned(), reply_text));
                    turn += 1;
                    let hit_pct = if info.prompt_tokens > 0 {
                        100.0 * (info.cached_tokens as f64) / (info.prompt_tokens as f64)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[turn {turn}] prompt={} (cached {} [{:.1}%]) | gen={} in {:.2}s ({:.1} tok/s)",
                        info.prompt_tokens,
                        info.cached_tokens,
                        hit_pct,
                        info.completion_tokens,
                        info.decode_ms / 1000.0,
                        info.decode_tok_per_sec,
                    );
                }
            }
        }
        Commands::Worker { port } => {
            #[cfg(not(target_os = "macos"))]
            {
                let _ = port;
                return Err("`mllm worker` requires macOS Metal".into());
            }
            #[cfg(target_os = "macos")]
            {
                cluster::run_worker(port)?;
            }
        }
        Commands::Serve {
            model,
            draft,
            ngram,
            draft_k,
            host,
            port,
            prefix_cache_mb,
            prefix_cache_dir,
            kv_cache,
            cluster,
            peers,
            api_key,
            timeout,
        } => {
            #[cfg(not(target_os = "macos"))]
            return Err("mllm serve requires macOS Metal in v0.1".into());

            #[cfg(target_os = "macos")]
            {
                let model_dir = registry::resolve_model_path(&model, true)?;
                let draft_dir = draft
                    .as_deref()
                    .map(|d| registry::resolve_model_path(d, true))
                    .transpose()?;
                let cluster_peers = if cluster || !peers.is_empty() {
                    if !peers.is_empty() {
                        peers
                    } else {
                        let found = cluster::discover_peers(1500);
                        if found.is_empty() {
                            return Err("no `mllm worker` peers discovered on LAN; pass --peers host:port".into());
                        }
                        found
                    }
                } else {
                    Vec::new()
                };
                server::run_server(server::ServerConfig {
                    model_dir,
                    draft_dir,
                    ngram,
                    draft_k,
                    host,
                    port,
                    prefix_cache_mb,
                    prefix_cache_dir,
                    kv_quant: kv_cache.into(),
                    cluster_peers,
                    api_key: api_key
                        .or_else(|| std::env::var("MLLM_API_KEY").ok())
                        .filter(|k| !k.trim().is_empty()),
                    request_timeout_secs: timeout,
                })?;
            }
        }

        Commands::Service { action } => {
            #[cfg(not(target_os = "macos"))]
            {
                let _ = action;
                return Err("`mllm service` requires macOS launchd".into());
            }
            #[cfg(target_os = "macos")]
            match action {
                ServiceAction::Install {
                    model,
                    host,
                    port,
                    kv_cache,
                    api_key,
                } => {
                    let kv_str = match kv_cache {
                        CliKvQuant::F16 => "f16",
                        CliKvQuant::Q8 => "q8",
                        CliKvQuant::Q4 => "q4",
                    };
                    service::install_service(
                        &model,
                        &host,
                        port,
                        kv_str,
                        api_key.as_deref(),
                    )?;
                }
                ServiceAction::Uninstall => service::uninstall_service()?,
                ServiceAction::Status => service::service_status()?,
            }
        }

        Commands::Stdio {
            model,
            prefix_cache_mb,
            prefix_cache_dir,
        } => {
            #[cfg(not(target_os = "macos"))]
            return Err("mllm stdio requires macOS Metal in v0.1".into());

            #[cfg(target_os = "macos")]
            {
                let model_dir = registry::resolve_model_path(&model, true)?;
                server::run_stdio(server::ServerConfig {
                    model_dir,
                    draft_dir: None,
                    ngram: false,
                    draft_k: 5,
                    host: String::new(),
                    port: 0,
                    prefix_cache_mb,
                    prefix_cache_dir,
                    kv_quant: mllm_core::metal::KvQuantMode::F16,
                    cluster_peers: Vec::new(),
                    api_key: None,
                    request_timeout_secs: 0,
                })?;
            }
        }

        Commands::Bench {
            model,
            prompt_len,
            gen_len,
            draft,
            ngram,
            draft_k,
            kv_cache,
            device,
        } => {
            let model_dir = registry::resolve_model_path(&model, true)?;
            let draft = draft
                .as_deref()
                .map(|d| registry::resolve_model_path(d, true))
                .transpose()?;
            let t0 = Instant::now();
            match device {
                CliDevice::Metal => {
                    #[cfg(not(target_os = "macos"))]
                    return Err("Metal backend is only available on macOS".into());

                    #[cfg(target_os = "macos")]
                    {
                        let backend = MetalBackend::for_config(&ModelConfig::from_dir(&model_dir)?);
                        let loaded = backend.load(&model_dir)?;
                        if let MetalModel::Gemma(mut model) = loaded {
                            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                            let prompt_tokens: Vec<u32> = (0..prompt_len)
                                .map(|i| ((i * 13 + 7) % model.config.vocab_size.max(1)) as u32)
                                .collect();

                            let _ = model.generate_multimodal(&prompt_tokens, &[], 4, 0.0, 1.0, 0, &[], |_| {})?;
                            let (info, _) =
                                model.generate_multimodal(&prompt_tokens, &[], gen_len, 0.0, 1.0, 0, &[], |_| {})?;

                            println!("=== mllm bench (Metal: {}) ===", model.device_name());
                            println!("model_type     : {}", model.config.model_type);
                            println!(
                                "active_weights : {:.2} MB (total {:.2} GB)",
                                model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                                model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                            println!("load_time      : {:.1} ms", load_ms);
                            println!(
                                "prefill        : {} tok in {:.1} ms ({:.1} tok/s)",
                                info.prompt_tokens, info.prompt_ms, info.prefill_tok_per_sec
                            );
                            println!(
                                "decode         : {} tok in {:.1} ms ({:.1} tok/s)",
                                info.completion_tokens, info.decode_ms, info.decode_tok_per_sec
                            );
                            println!(
                                "effective_bw   : {:.1} GB/s",
                                info.effective_bandwidth_gbps
                            );
                        } else if let MetalModel::Qwen(mut model) = loaded {
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                        let prompt_tokens: Vec<u32> = (0..prompt_len)
                            .map(|i| ((i * 13 + 7) % model.config.vocab_size.max(1)) as u32)
                            .collect();

                        let _ = model.generate_multimodal(&prompt_tokens, &[], 4, 0.0, 1.0, 0, &[], |_| {})?;
                        let (info, _) =
                            model.generate_multimodal(&prompt_tokens, &[], gen_len, 0.0, 1.0, 0, &[], |_| {})?;

                        println!("=== mllm bench (Metal: {}) ===", model.device_name());
                        println!("model_type     : {}", model.config.model_type);
                        println!(
                            "active_weights : {:.2} MB (total {:.2} GB)",
                            model.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                            model.total_weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                        );
                        println!("load_time      : {:.1} ms", load_ms);
                        println!(
                            "prefill        : {} tok in {:.1} ms ({:.1} tok/s)",
                            info.prompt_tokens, info.prompt_ms, info.prefill_tok_per_sec
                        );
                        println!(
                            "decode         : {} tok in {:.1} ms ({:.1} tok/s)",
                            info.completion_tokens, info.decode_ms, info.decode_tok_per_sec
                        );
                        println!(
                            "effective_bw   : {:.1} GB/s",
                            info.effective_bandwidth_gbps
                        );
                    } else if let MetalModel::Dense(mut model) = loaded {
                        model.set_kv_quant(kv_cache.into());
                        let mut draft_model = if let Some(dd) = &draft {
                            Some(MetalTransformerModel::load_from_dir(dd)?)
                        } else {
                            None
                        };
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                        let prompt_tokens: Vec<u32> = (0..prompt_len)
                            .map(|i| ((i * 13 + 7) % model.config.vocab_size.max(1)) as u32)
                            .collect();

                        // Warmup pass (full prompt_len so scratchpads & Metal 4 prefill pipelines are warm)
                        let _ = model.generate(
                            &prompt_tokens,
                            4,
                            0.0,
                            1.0,
                            0,
                            &[],
                            |_| {},
                        )?;

                        let info = if let Some(dm) = draft_model.as_mut() {
                            generate_speculative(
                                &mut model,
                                SpeculativeStrategy::DraftModel { draft: dm, draft_k },
                                &prompt_tokens,
                                gen_len,
                                0.0,
                                1.0,
                                0,
                                &[],
                                |_| {},
                            )?
                        } else if ngram {
                            generate_speculative(
                                &mut model,
                                SpeculativeStrategy::NGram { draft_k },
                                &prompt_tokens,
                                gen_len,
                                0.0,
                                1.0,
                                0,
                                &[],
                                |_| {},
                            )?
                        } else {
                            model.generate(&prompt_tokens, gen_len, 0.0, 1.0, 0, &[], |_| {})?
                        };

                        println!("=== mllm bench (Metal: {}) ===", model.device_name());
                        println!("model_type     : {}", model.config.model_type);
                        println!(
                            "active_weights : {:.2} MB",
                            model.active_weight_bytes() as f64 / (1024.0 * 1024.0)
                        );
                        println!("load_time      : {:.1} ms", load_ms);
                        println!(
                            "prefill        : {} tok in {:.1} ms ({:.1} tok/s)",
                            info.prompt_tokens, info.prompt_ms, info.prefill_tok_per_sec
                        );
                        println!(
                            "decode         : {} tok in {:.1} ms ({:.1} tok/s)",
                            info.completion_tokens, info.decode_ms, info.decode_tok_per_sec
                        );
                        println!(
                            "effective_bw   : {:.1} GB/s",
                            info.effective_bandwidth_gbps
                        );
                        if let Some(rate) = info.speculative_acceptance_rate {
                            println!(
                                "spec_accept    : {:.1}% ({}/{})",
                                rate * 100.0,
                                info.speculative_accepted,
                                info.speculative_proposed
                            );
                        }
                    }
                    }
                }
                CliDevice::Cpu => {
                    let mut model = TransformerModel::load_from_dir(&model_dir)?;
                    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

                    let prompt_tokens: Vec<u32> = (0..prompt_len)
                        .map(|i| ((i * 13 + 7) % model.config.vocab_size.max(1)) as u32)
                        .collect();

                    let info = model.generate(&prompt_tokens, gen_len, 0.0, 1.0, 0, &[], |_| {})?;

                    println!("=== mllm bench (CPU) ===");
                    println!("model_type     : {}", model.config.model_type);
                    println!(
                        "active_weights : {:.2} MB",
                        model.active_weight_bytes() as f64 / (1024.0 * 1024.0)
                    );
                    println!("load_time      : {:.1} ms", load_ms);
                    println!(
                        "prefill        : {} tok in {:.1} ms ({:.2} tok/s)",
                        info.prompt_tokens, info.prompt_ms, info.prefill_tok_per_sec
                    );
                    println!(
                        "decode         : {} tok in {:.1} ms ({:.2} tok/s)",
                        info.completion_tokens, info.decode_ms, info.decode_tok_per_sec
                    );
                    println!(
                        "effective_bw   : {:.2} GB/s",
                        info.effective_bandwidth_gbps
                    );
                }
            }
        }

        Commands::Inspect { model } => {
            let model_dir = registry::resolve_model_path(&model, true)?;
            let t0 = Instant::now();
            if model_dir.is_file()
                && model_dir
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
                let gguf = mllm_model::GgufStore::open(&model_dir)?;
                let cfg = gguf.to_model_config()?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!("=== mllm inspect (GGUF v{}) ===", gguf.version);
                println!("path           : {}", model_dir.display());
                println!("architecture   : {}", gguf.architecture());
                println!("layers         : {}", cfg.num_hidden_layers);
                println!("hidden_size    : {}", cfg.hidden_size);
                println!("intermediate   : {}", cfg.intermediate_size);
                println!(
                    "heads (Q / KV) : {} / {} (head_dim={})",
                    cfg.num_attention_heads,
                    cfg.num_kv_heads(),
                    cfg.head_dim()
                );
                println!("vocab_size     : {}", cfg.vocab_size);
                println!("tie_embeddings : {}", cfg.tie_word_embeddings);
                println!(
                    "gguf tensors   : {} tensors, {:.2} MB (zero-copy mmap in {:.1} ms)",
                    gguf.tensors.len(),
                    gguf.total_tensor_bytes() as f64 / (1024.0 * 1024.0),
                    elapsed_ms
                );
                println!("sample tensors :");
                let mut names: Vec<&str> = gguf.tensors.keys().map(String::as_str).collect();
                names.sort();
                for name in names.into_iter().take(12) {
                    let info = &gguf.tensors[name];
                    println!(
                        "  - {name:<52} {:?} {:?} ({} B)",
                        info.gguf_type, info.shape, info.byte_len
                    );
                }
                return Ok(());
            }
            let cfg = ModelConfig::from_dir(&model_dir)?;
            let store = SafetensorsStore::open_dir(&model_dir)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!("=== mllm inspect ===");
            println!("path           : {}", model_dir.display());
            println!("model_type     : {}", cfg.model_type);
            println!("layers         : {}", cfg.num_hidden_layers);
            println!("hidden_size    : {}", cfg.hidden_size);
            println!("intermediate   : {}", cfg.intermediate_size);
            println!(
                "heads (Q / KV) : {} / {} (head_dim={})",
                cfg.num_attention_heads,
                cfg.num_kv_heads(),
                cfg.head_dim()
            );
            println!("vocab_size     : {}", cfg.vocab_size);
            println!("tie_embeddings : {}", cfg.tie_word_embeddings);
            if let Some(q) = &cfg.quantization {
                println!("quantization   : {}-bit (group_size={})", q.bits, q.group_size);
            } else {
                println!("quantization   : dense");
            }
            println!(
                "safetensors    : {} tensors, {:.2} MB (mmap open in {:.1} ms)",
                store.tensor_names().len(),
                store.total_bytes() as f64 / (1024.0 * 1024.0),
                elapsed_ms
            );
            println!("sample tensors :");
            for name in store.tensor_names().into_iter().take(12) {
                if let Some((dtype, shape, bytes)) = store.tensor_info(name) {
                    println!("  - {name:<52} {dtype:?} {shape:?} ({bytes} B)");
                }
            }
        }
    }

    Ok(())
}
