#[cfg(target_os = "macos")]
mod server;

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
#[command(name = "mllm", about = "Minimal blazing-fast local LLM engine in Rust")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Run streaming text generation from a local MLX Safetensors model directory
    Run {
        /// Path to model directory (containing config.json, tokenizer.json, *.safetensors)
        model_dir: PathBuf,

        /// User prompt text
        #[arg(short, long)]
        prompt: String,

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

        /// Optional smaller draft model directory for speculative decoding (Metal)
        #[arg(long)]
        draft: Option<PathBuf>,

        /// Enable zero-VRAM N-gram prompt-lookup speculative decoding (Metal)
        #[arg(long, default_value_t = false)]
        ngram: bool,

        /// Number of speculative draft tokens proposed per verification step
        #[arg(long, default_value_t = 5)]
        draft_k: usize,

        /// Execution device (defaults to metal on macOS)
        #[arg(long, value_enum, default_value_t = default_device())]
        device: CliDevice,
    },

    /// Start minimal OpenAI & Cerebras-compatible HTTP/SSE server (Metal)
    Serve {
        /// Path to model directory
        model_dir: PathBuf,

        /// Optional smaller draft model directory for speculative decoding
        #[arg(long)]
        draft: Option<PathBuf>,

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
    },

    /// Zero-socket offline JSON-lines stdin/stdout chat engine (Metal)
    Stdio {
        /// Path to model directory
        model_dir: PathBuf,

        /// Automatic Prefix Cache memory budget in MB (0 disables prefix caching)
        #[arg(long, default_value_t = 1024)]
        prefix_cache_mb: usize,
    },

    /// Benchmark prefill & decode tok/s and achieved memory bandwidth (GB/s)
    Bench {
        /// Path to model directory
        model_dir: PathBuf,

        /// Number of prompt tokens to prefill
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,

        /// Number of tokens to decode
        #[arg(long, default_value_t = 128)]
        gen_len: usize,

        /// Optional smaller draft model directory for speculative decoding benchmark
        #[arg(long)]
        draft: Option<PathBuf>,

        /// Enable N-gram prompt-lookup speculative decoding in benchmark
        #[arg(long, default_value_t = false)]
        ngram: bool,

        /// Number of speculative draft tokens per step
        #[arg(long, default_value_t = 5)]
        draft_k: usize,

        /// Execution device (defaults to metal on macOS)
        #[arg(long, value_enum, default_value_t = default_device())]
        device: CliDevice,
    },

    /// Inspect model config, quantization, and zero-copy Safetensors layout
    Inspect {
        /// Path to model directory
        model_dir: PathBuf,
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
        Commands::Run {
            model_dir,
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
            device,
        } => {
            let t0 = Instant::now();
            let tokenizer = BpeTokenizer::from_dir(&model_dir)?;

            match device {
                CliDevice::Metal => {
                    #[cfg(not(target_os = "macos"))]
                    return Err("Metal backend is only available on macOS".into());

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

        Commands::Serve {
            model_dir,
            draft,
            ngram,
            draft_k,
            host,
            port,
            prefix_cache_mb,
        } => {
            #[cfg(not(target_os = "macos"))]
            return Err("mllm serve requires macOS Metal in v0.1".into());

            #[cfg(target_os = "macos")]
            server::run_server(server::ServerConfig {
                model_dir,
                draft_dir: draft,
                ngram,
                draft_k,
                host,
                port,
                prefix_cache_mb,
            })?;
        }

        Commands::Stdio {
            model_dir,
            prefix_cache_mb,
        } => {
            #[cfg(not(target_os = "macos"))]
            return Err("mllm stdio requires macOS Metal in v0.1".into());

            #[cfg(target_os = "macos")]
            server::run_stdio(server::ServerConfig {
                model_dir,
                draft_dir: None,
                ngram: false,
                draft_k: 5,
                host: String::new(),
                port: 0,
                prefix_cache_mb,
            })?;
        }

        Commands::Bench {
            model_dir,
            prompt_len,
            gen_len,
            draft,
            ngram,
            draft_k,
            device,
        } => {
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

        Commands::Inspect { model_dir } => {
            let t0 = Instant::now();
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
