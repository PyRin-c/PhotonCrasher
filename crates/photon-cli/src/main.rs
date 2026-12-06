//! Native Rust CLI adapter for PhotonCrasher.
//!
//! Invokes the exact same `photon-application` use cases as `photon-python` and `photon-ffi`,
//! ensuring identical verification across Rust, Python, and C-ABI boundaries.

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use photon_application::{
    BenchmarkTpmUseCase, CheckpointUseCase, EvalLossUseCase, EvaluatePerplexityUseCase,
    GenerateHierarchicalUseCase, GenerateUseCase, InspectArchitectureUseCase, TrainStepUseCase,
};
use photon_domain::{
    AdamWConfig, BenchmarkRegime, BlockTransformerConfig, DTypeSpec, DeviceSpec, EvaluationReport,
    GenerationMode, PhotonConfig, SamplingConfig, TokenizerPort, TpmBenchmarkConfig,
    TrainingDecodeMode, VanillaConfig,
};
use photon_infrastructure::{
    ByteTokenizer, CandleBackend, CandleBlockTransformerModel, CandlePhotonModel,
    CandleVanillaModel, ChunkedTokenDataset, HfTokenizer,
};
use serde::Serialize;

#[derive(Debug, Parser)]
#[command(name = "photon-cli", version, about = "PhotonCrasher Rust CLI")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspects a PHOTON preset configuration and prints its JSON architecture report.
    Inspect {
        #[arg(long, default_value = "600m")]
        preset: String,
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,
        #[arg(long, default_value = "cpu")]
        device: String,
    },
    /// Runs a deterministic Vanilla Transformer train + eval + generate run and prints JSON metrics.
    VanillaRun {
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        steps: usize,
        #[arg(long, default_value_t = 3e-3)]
        lr: f64,
        #[arg(long, default_value = "1,2,3,4,1,2,3,4")]
        train_tokens: String,
        #[arg(long, default_value = "1,2,3,4")]
        prompt_tokens: String,
        #[arg(long, default_value_t = 6)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        sampling_seed: Option<u64>,
        #[arg(long)]
        save_checkpoint: Option<PathBuf>,
        #[arg(long)]
        load_checkpoint: Option<PathBuf>,
    },
    /// Runs a deterministic Block Transformer train + eval + generate run and prints JSON metrics.
    BlockRun {
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        steps: usize,
        #[arg(long, default_value_t = 3e-3)]
        lr: f64,
        #[arg(long, default_value = "1,2,3,4,5,6,7,8")]
        train_tokens: String,
        #[arg(long, default_value = "1,2,3,4,5")]
        prompt_tokens: String,
        #[arg(long, default_value_t = 6)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        sampling_seed: Option<u64>,
        #[arg(long)]
        save_checkpoint: Option<PathBuf>,
        #[arg(long)]
        load_checkpoint: Option<PathBuf>,
    },
    /// Runs a deterministic PHOTON train + eval + generate run (`hiergen` or `recgen`) and prints JSON metrics.
    PhotonRun {
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value = "recgen")]
        mode: String,
        /// Optional override for training decode mode (`teacher_forced` or `rollout`). Rejected if `--load-checkpoint` is also set.
        #[arg(long)]
        train_mode: Option<String>,
        /// Optional override for recursive loss weight alpha. Defaults to preset alpha (0.0 for paper main presets, 0.3 for `600m-ablation`). Rejected if `--load-checkpoint` is also set.
        #[arg(long)]
        alpha: Option<f64>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 5)]
        steps: usize,
        #[arg(long, default_value_t = 3e-3)]
        lr: f64,
        /// Default 32 tokens = 2 * B on paper presets (B=16) and 8 * B on `tiny` (B=4), ensuring
        /// M_L >= 2 so the top-level encoder participates in L_token gradients even when alpha = 0.0.
        #[arg(
            long,
            default_value = "1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8,1,2,3,4,5,6,7,8"
        )]
        train_tokens: String,
        #[arg(long, default_value = "1,2,3,4,5,6,7,8")]
        prompt_tokens: String,
        #[arg(long, default_value_t = 6)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long)]
        top_k: Option<usize>,
        #[arg(long)]
        sampling_seed: Option<u64>,
        #[arg(long)]
        save_checkpoint: Option<PathBuf>,
        #[arg(long)]
        load_checkpoint: Option<PathBuf>,
    },
    /// Encodes and roundtrip-decodes text using ByteTokenizer (default) or a HuggingFace tokenizer.json.
    Tokenize {
        #[arg(long)]
        text: String,
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
    },
    /// Evaluates Perplexity (`exp(token_weighted_mean_loss)`) on raw text for Vanilla, Block, or PHOTON.
    EvalPpl {
        #[arg(long, default_value = "photon")]
        arch: String,
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        text: String,
        #[arg(long, default_value_t = 16)]
        seq_len: usize,
        #[arg(long, default_value_t = 1)]
        batch_size: usize,
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
        #[arg(long)]
        load_checkpoint: Option<PathBuf>,
    },
    /// Benchmarks inference Throughput-per-Memory (TPM) under Paper PF / DE / custom regimes.
    BenchmarkTpm {
        #[arg(long, default_value = "photon")]
        arch: String,
        #[arg(long, default_value = "tiny")]
        preset: String,
        #[arg(long, default_value = "recgen")]
        mode: String,
        #[arg(long, default_value = "custom")]
        regime: String,
        #[arg(long, default_value_t = 16)]
        prompt_len: usize,
        #[arg(long, default_value_t = 8)]
        gen_len: usize,
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        #[arg(long, default_value_t = 1)]
        iters: usize,
        #[arg(long, default_value = "f32")]
        dtype: String,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        load_checkpoint: Option<PathBuf>,
    },
}

#[derive(Debug, Serialize)]
struct TokenizeReport {
    vocab_size: usize,
    token_ids: Vec<u32>,
    decoded: String,
}

#[derive(Debug, Serialize)]
struct EvalPplOutput {
    #[serde(flatten)]
    report: EvaluationReport,
    dataset_total_source_tokens: usize,
    dataset_dropped_tokens: usize,
    dataset_dropped_sequences: usize,
}

#[derive(Debug, Serialize)]
struct ModelRunReport {
    parameter_count: usize,
    initial_loss: f64,
    final_loss: f64,
    final_recursive_loss: Option<f64>,
    recursive_loss_levels: Vec<usize>,
    effective_alpha: Option<f64>,
    effective_train_mode: Option<TrainingDecodeMode>,
    effective_sampling: SamplingConfig,
    generated_tokens: Vec<u32>,
    state_memory_bytes: usize,
    prefill_peak_state_bytes: usize,
    resident_model_bytes: usize,
    decode_required_model_bytes: usize,
    decode_steps: usize,
}

fn parse_device(spec: &str) -> Result<DeviceSpec, String> {
    if spec.eq_ignore_ascii_case("cpu") {
        return Ok(DeviceSpec::Cpu);
    }
    if let Some(rest) = spec.strip_prefix("cuda:") {
        let ordinal: usize = rest
            .parse()
            .map_err(|_| format!("invalid CUDA device ordinal in '{spec}'"))?;
        return Ok(DeviceSpec::Cuda(ordinal));
    }
    if spec.eq_ignore_ascii_case("cuda") {
        return Ok(DeviceSpec::Cuda(0));
    }
    Err(format!(
        "unknown device '{spec}', expected 'cpu', 'cuda', or 'cuda:<ordinal>'"
    ))
}

fn parse_dtype(spec: &str) -> Result<DTypeSpec, String> {
    match spec.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(DTypeSpec::F32),
        "bf16" | "bfloat16" => Ok(DTypeSpec::Bf16),
        "f16" | "float16" => Ok(DTypeSpec::F16),
        other => Err(format!(
            "unknown dtype '{other}', expected f32, bf16, or f16"
        )),
    }
}

fn parse_generation_mode(spec: &str) -> Result<GenerationMode, String> {
    match spec.to_ascii_lowercase().as_str() {
        "hiergen" | "hier_gen" => Ok(GenerationMode::HierGen),
        "recgen" | "rec_gen" => Ok(GenerationMode::RecGen),
        other => Err(format!(
            "unknown generation mode '{other}', expected hiergen or recgen"
        )),
    }
}

fn parse_train_decode_mode(spec: &str) -> Result<TrainingDecodeMode, String> {
    match spec.to_ascii_lowercase().as_str() {
        "teacher_forced" | "teacherforced" => Ok(TrainingDecodeMode::TeacherForced),
        "rollout" | "autoregressive_rollout" => Ok(TrainingDecodeMode::AutoregressiveRollout),
        other => Err(format!(
            "unknown train_mode '{other}', expected teacher_forced or rollout"
        )),
    }
}

fn parse_regime(spec: &str) -> Result<BenchmarkRegime, String> {
    match spec.to_ascii_lowercase().as_str() {
        "pf" | "prefill_heavy" => Ok(BenchmarkRegime::PrefillHeavy),
        "de" | "decode_heavy" => Ok(BenchmarkRegime::DecodeHeavy),
        "custom" => Ok(BenchmarkRegime::Custom),
        other => Err(format!(
            "unknown regime '{other}', expected one of: pf, prefill_heavy, de, decode_heavy, custom"
        )),
    }
}

fn build_tpm_benchmark_config(
    regime_spec: &str,
    prompt_len: usize,
    gen_len: usize,
    warmup: usize,
    iters: usize,
    seed: u64,
) -> Result<TpmBenchmarkConfig, String> {
    let regime = parse_regime(regime_spec)?;
    let mut cfg = match regime {
        BenchmarkRegime::PrefillHeavy => TpmBenchmarkConfig::prefill_heavy(),
        BenchmarkRegime::DecodeHeavy => TpmBenchmarkConfig::decode_heavy(),
        BenchmarkRegime::Custom => {
            TpmBenchmarkConfig::custom(prompt_len, gen_len, warmup, iters, seed)
        }
    };
    // Apply uniform overrides for both PF and DE aliases (L2).
    if matches!(
        regime,
        BenchmarkRegime::PrefillHeavy | BenchmarkRegime::DecodeHeavy
    ) {
        cfg.warmup_iters = warmup;
        cfg.measure_iters = iters;
        cfg.seed = seed;
    }
    Ok(cfg)
}

fn parse_token_csv(csv: &str) -> Result<Vec<u32>, String> {
    csv.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .map_err(|e| format!("invalid token '{s}': {e}"))
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect {
            preset,
            seq_len,
            device,
        } => {
            let cfg = photon_preset(&preset)?;
            let backend = CandleBackend::new(parse_device(&device)?)?;
            let report = InspectArchitectureUseCase::new(&backend).execute(&cfg, seq_len)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::VanillaRun {
            preset,
            dtype,
            device,
            seed,
            steps,
            lr,
            train_tokens,
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_k,
            sampling_seed,
            save_checkpoint,
            load_checkpoint,
        } => {
            let dtype_spec = parse_dtype(&dtype)?;
            let device_spec = parse_device(&device)?;
            let mut model = if let Some(dir) = load_checkpoint {
                CandleVanillaModel::from_checkpoint(&dir, dtype_spec, device_spec)?
            } else {
                let cfg = vanilla_preset(&preset)?;
                CandleVanillaModel::new(cfg, dtype_spec, device_spec, seed)?
            };

            let batch = vec![parse_token_csv(&train_tokens)?];
            let prompt = parse_token_csv(&prompt_tokens)?;
            let initial_loss = EvalLossUseCase::execute(&model, &batch)?.total_loss;

            let opt_cfg = AdamWConfig {
                learning_rate: lr,
                ..AdamWConfig::default()
            };
            for _ in 0..steps {
                TrainStepUseCase::execute(&mut model, &batch, &opt_cfg)?;
            }
            let final_eval = EvalLossUseCase::execute(&model, &batch)?;

            if let Some(dir) = save_checkpoint {
                CheckpointUseCase::save(&model, &dir)?;
            }

            let sampling = SamplingConfig {
                temperature,
                top_k,
                seed: sampling_seed.unwrap_or(seed),
            };
            let gen_result = GenerateUseCase::execute(&model, &prompt, max_new_tokens, &sampling)?;

            let report = ModelRunReport {
                parameter_count: model.parameter_count(),
                initial_loss,
                final_loss: final_eval.total_loss,
                final_recursive_loss: final_eval.recursive_loss,
                recursive_loss_levels: final_eval.recursive_loss_levels,
                effective_alpha: None,
                effective_train_mode: None,
                effective_sampling: sampling,
                generated_tokens: gen_result.generated_tokens,
                state_memory_bytes: gen_result.state_memory_bytes,
                prefill_peak_state_bytes: gen_result.prefill_peak_state_bytes,
                resident_model_bytes: gen_result.resident_model_bytes,
                decode_required_model_bytes: gen_result.decode_required_model_bytes,
                decode_steps: gen_result.decode_steps,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::BlockRun {
            preset,
            dtype,
            device,
            seed,
            steps,
            lr,
            train_tokens,
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_k,
            sampling_seed,
            save_checkpoint,
            load_checkpoint,
        } => {
            let dtype_spec = parse_dtype(&dtype)?;
            let device_spec = parse_device(&device)?;
            let mut model = if let Some(dir) = load_checkpoint {
                CandleBlockTransformerModel::from_checkpoint(&dir, dtype_spec, device_spec)?
            } else {
                let cfg = block_preset(&preset)?;
                CandleBlockTransformerModel::new(cfg, dtype_spec, device_spec, seed)?
            };

            let batch = vec![parse_token_csv(&train_tokens)?];
            let prompt = parse_token_csv(&prompt_tokens)?;
            let initial_loss = EvalLossUseCase::execute(&model, &batch)?.total_loss;

            let opt_cfg = AdamWConfig {
                learning_rate: lr,
                ..AdamWConfig::default()
            };
            for _ in 0..steps {
                TrainStepUseCase::execute(&mut model, &batch, &opt_cfg)?;
            }
            let final_eval = EvalLossUseCase::execute(&model, &batch)?;

            if let Some(dir) = save_checkpoint {
                CheckpointUseCase::save(&model, &dir)?;
            }

            let sampling = SamplingConfig {
                temperature,
                top_k,
                seed: sampling_seed.unwrap_or(seed),
            };
            let gen_result = GenerateUseCase::execute(&model, &prompt, max_new_tokens, &sampling)?;

            let report = ModelRunReport {
                parameter_count: model.parameter_count(),
                initial_loss,
                final_loss: final_eval.total_loss,
                final_recursive_loss: final_eval.recursive_loss,
                recursive_loss_levels: final_eval.recursive_loss_levels,
                effective_alpha: None,
                effective_train_mode: None,
                effective_sampling: sampling,
                generated_tokens: gen_result.generated_tokens,
                state_memory_bytes: gen_result.state_memory_bytes,
                prefill_peak_state_bytes: gen_result.prefill_peak_state_bytes,
                resident_model_bytes: gen_result.resident_model_bytes,
                decode_required_model_bytes: gen_result.decode_required_model_bytes,
                decode_steps: gen_result.decode_steps,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::PhotonRun {
            preset,
            dtype,
            device,
            mode,
            train_mode,
            alpha,
            seed,
            steps,
            lr,
            train_tokens,
            prompt_tokens,
            max_new_tokens,
            temperature,
            top_k,
            sampling_seed,
            save_checkpoint,
            load_checkpoint,
        } => {
            let dtype_spec = parse_dtype(&dtype)?;
            let device_spec = parse_device(&device)?;
            let gen_mode = parse_generation_mode(&mode)?;

            let mut model = if let Some(dir) = load_checkpoint {
                if alpha.is_some() || train_mode.is_some() {
                    return Err(
                        "conflicting arguments: --alpha and --train-mode cannot be combined with --load-checkpoint (checkpoint config.json defines the model's training hyperparameters)"
                            .into(),
                    );
                }
                CandlePhotonModel::from_checkpoint(&dir, dtype_spec, device_spec)?
            } else {
                let mut cfg = photon_preset(&preset)?;
                if let Some(a) = alpha {
                    cfg.recursive_loss_weight = a;
                }
                if let Some(tm) = &train_mode {
                    cfg.training_decode_mode = parse_train_decode_mode(tm)?;
                }
                CandlePhotonModel::new(cfg, dtype_spec, device_spec, seed)?
            };
            model.set_default_generation_mode(gen_mode);

            let batch = vec![parse_token_csv(&train_tokens)?];
            let prompt = parse_token_csv(&prompt_tokens)?;
            let initial_loss = EvalLossUseCase::execute(&model, &batch)?.total_loss;

            let opt_cfg = AdamWConfig {
                learning_rate: lr,
                ..AdamWConfig::default()
            };
            for _ in 0..steps {
                TrainStepUseCase::execute(&mut model, &batch, &opt_cfg)?;
            }
            let final_eval = EvalLossUseCase::execute(&model, &batch)?;

            if let Some(dir) = save_checkpoint {
                CheckpointUseCase::save(&model, &dir)?;
            }

            let sampling = SamplingConfig {
                temperature,
                top_k,
                seed: sampling_seed.unwrap_or(seed),
            };
            let gen_result = GenerateHierarchicalUseCase::execute(
                &model,
                &prompt,
                max_new_tokens,
                &sampling,
                gen_mode,
            )?;

            let report = ModelRunReport {
                parameter_count: model.parameter_count(),
                initial_loss,
                final_loss: final_eval.total_loss,
                final_recursive_loss: final_eval.recursive_loss,
                recursive_loss_levels: final_eval.recursive_loss_levels,
                effective_alpha: Some(model.config().recursive_loss_weight),
                effective_train_mode: Some(model.config().training_decode_mode),
                effective_sampling: sampling,
                generated_tokens: gen_result.generated_tokens,
                state_memory_bytes: gen_result.state_memory_bytes,
                prefill_peak_state_bytes: gen_result.prefill_peak_state_bytes,
                resident_model_bytes: gen_result.resident_model_bytes,
                decode_required_model_bytes: gen_result.decode_required_model_bytes,
                decode_steps: gen_result.decode_steps,
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Tokenize {
            text,
            tokenizer_json,
        } => {
            let report = if let Some(path) = tokenizer_json {
                let tok = HfTokenizer::from_file(&path)?;
                let ids = tok.encode(&text)?;
                let decoded = tok.decode(&ids)?;
                TokenizeReport {
                    vocab_size: tok.vocab_size(),
                    token_ids: ids,
                    decoded,
                }
            } else {
                let tok = ByteTokenizer::new();
                let ids = tok.encode(&text)?;
                let decoded = tok.decode(&ids)?;
                TokenizeReport {
                    vocab_size: tok.vocab_size(),
                    token_ids: ids,
                    decoded,
                }
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::EvalPpl {
            arch,
            preset,
            dtype,
            device,
            seed,
            text,
            seq_len,
            batch_size,
            tokenizer_json,
            load_checkpoint,
        } => {
            let dtype_spec = parse_dtype(&dtype)?;
            let device_spec = parse_device(&device)?;
            let mut dataset = if let Some(path) = tokenizer_json {
                let tok = HfTokenizer::from_file(&path)?;
                ChunkedTokenDataset::from_text(&tok, &text, seq_len, batch_size)?
            } else {
                let tok = ByteTokenizer::new();
                ChunkedTokenDataset::from_text(&tok, &text, seq_len, batch_size)?
            };
            let total_source_tokens = dataset.total_source_tokens();
            let dropped_tokens = dataset.dropped_tokens();
            let dropped_sequences = dataset.dropped_sequences();

            let report = match arch.to_ascii_lowercase().as_str() {
                "vanilla" => {
                    let model = if let Some(dir) = load_checkpoint {
                        CandleVanillaModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = vanilla_preset(&preset)?;
                        CandleVanillaModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    EvaluatePerplexityUseCase::execute_dataset(&model, &mut dataset, None)?
                }
                "block" => {
                    let model = if let Some(dir) = load_checkpoint {
                        CandleBlockTransformerModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = block_preset(&preset)?;
                        CandleBlockTransformerModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    EvaluatePerplexityUseCase::execute_dataset(&model, &mut dataset, None)?
                }
                "photon" => {
                    let model = if let Some(dir) = load_checkpoint {
                        CandlePhotonModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = photon_preset(&preset)?;
                        CandlePhotonModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    EvaluatePerplexityUseCase::execute_dataset(&model, &mut dataset, None)?
                }
                other => {
                    return Err(format!(
                        "unknown arch '{other}', expected one of: vanilla, block, photon"
                    )
                    .into());
                }
            };
            let output = EvalPplOutput {
                report,
                dataset_total_source_tokens: total_source_tokens,
                dataset_dropped_tokens: dropped_tokens,
                dataset_dropped_sequences: dropped_sequences,
            };
            println!("{}", serde_json::to_string_pretty(&output)?);
        }
        Commands::BenchmarkTpm {
            arch,
            preset,
            mode,
            regime,
            prompt_len,
            gen_len,
            warmup,
            iters,
            dtype,
            device,
            seed,
            load_checkpoint,
        } => {
            let dtype_spec = parse_dtype(&dtype)?;
            let device_spec = parse_device(&device)?;
            let bench_cfg =
                build_tpm_benchmark_config(&regime, prompt_len, gen_len, warmup, iters, seed)?;

            let report = match arch.to_ascii_lowercase().as_str() {
                "vanilla" => {
                    let model = if let Some(dir) = load_checkpoint {
                        CandleVanillaModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = vanilla_preset(&preset)?;
                        CandleVanillaModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    BenchmarkTpmUseCase::execute(&model, &bench_cfg)?
                }
                "block" => {
                    let model = if let Some(dir) = load_checkpoint {
                        CandleBlockTransformerModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = block_preset(&preset)?;
                        CandleBlockTransformerModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    BenchmarkTpmUseCase::execute(&model, &bench_cfg)?
                }
                "photon" => {
                    let gen_mode = parse_generation_mode(&mode)?;
                    let model = if let Some(dir) = load_checkpoint {
                        CandlePhotonModel::from_checkpoint(&dir, dtype_spec, device_spec)?
                    } else {
                        let cfg = photon_preset(&preset)?;
                        CandlePhotonModel::new(cfg, dtype_spec, device_spec, seed)?
                    };
                    BenchmarkTpmUseCase::execute_hierarchical(&model, &bench_cfg, gen_mode)?
                }
                other => {
                    return Err(format!(
                        "unknown arch '{other}', expected one of: vanilla, block, photon"
                    )
                    .into());
                }
            };
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }
    Ok(())
}

fn vanilla_preset(preset: &str) -> Result<VanillaConfig, String> {
    match preset {
        "tiny" => Ok(VanillaConfig::tiny()),
        "600m" => Ok(VanillaConfig::vanilla_600m()),
        "900m" => Ok(VanillaConfig::vanilla_900m()),
        "1.2b" => Ok(VanillaConfig::vanilla_1_2b()),
        other => Err(format!(
            "unknown vanilla preset '{other}', expected one of: tiny, 600m, 900m, 1.2b"
        )),
    }
}

fn block_preset(preset: &str) -> Result<BlockTransformerConfig, String> {
    match preset {
        "tiny" => Ok(BlockTransformerConfig::tiny()),
        "600m" => Ok(BlockTransformerConfig::block_600m()),
        "900m" => Ok(BlockTransformerConfig::block_900m()),
        "1.2b" => Ok(BlockTransformerConfig::block_1_2b()),
        other => Err(format!(
            "unknown block preset '{other}', expected one of: tiny, 600m, 900m, 1.2b"
        )),
    }
}

fn photon_preset(preset: &str) -> Result<PhotonConfig, String> {
    match preset {
        "tiny" => Ok(PhotonConfig::tiny()),
        "600m" => Ok(PhotonConfig::photon_600m()),
        "600m-ablation" | "600m_ablation" => Ok(PhotonConfig::photon_600m_ablation()),
        "900m" => Ok(PhotonConfig::photon_900m()),
        "1.2b" => Ok(PhotonConfig::photon_1_2b()),
        other => Err(format!(
            "unknown photon preset '{other}', expected one of: tiny, 600m, 600m-ablation, 900m, 1.2b"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_regime_aliases_produce_identical_benchmark_configs() {
        let pf_short = build_tpm_benchmark_config("pf", 16, 8, 2, 5, 99).unwrap();
        let pf_long = build_tpm_benchmark_config("prefill_heavy", 16, 8, 2, 5, 99).unwrap();
        assert_eq!(pf_short, pf_long);
        assert_eq!(pf_short.prompt_len, 2048);
        assert_eq!(pf_short.gen_len, 128);
        assert_eq!(pf_short.warmup_iters, 2);
        assert_eq!(pf_short.measure_iters, 5);
        assert_eq!(pf_short.seed, 99);

        let de_short = build_tpm_benchmark_config("de", 16, 8, 3, 7, 123).unwrap();
        let de_long = build_tpm_benchmark_config("decode_heavy", 16, 8, 3, 7, 123).unwrap();
        assert_eq!(de_short, de_long);
        assert_eq!(de_short.prompt_len, 128);
        assert_eq!(de_short.gen_len, 2048);
        assert_eq!(de_short.warmup_iters, 3);
        assert_eq!(de_short.measure_iters, 7);
        assert_eq!(de_short.seed, 123);
    }

    #[test]
    fn m7_main_paper_presets_use_alpha_zero_and_ablation_uses_zero_point_three() {
        assert_eq!(photon_preset("600m").unwrap().recursive_loss_weight, 0.0);
        assert_eq!(photon_preset("900m").unwrap().recursive_loss_weight, 0.0);
        assert_eq!(photon_preset("1.2b").unwrap().recursive_loss_weight, 0.0);
        assert!(
            (photon_preset("600m-ablation")
                .unwrap()
                .recursive_loss_weight
                - 0.3)
                .abs()
                < 1e-12
        );
    }
}
