use std::time::Instant;

use photon_domain::{
    CausalLmPort, DomainResult, GenerationMode, HierarchicalLmPort, SamplingConfig,
    TpmBenchmarkConfig, TpmBenchmarkReport,
};

use crate::usecases::language_model::{GenerateHierarchicalUseCase, GenerateUseCase};

const BYTES_PER_GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Use case: measures inference Throughput-per-Memory (TPM) under Paper Section 3 PF/DE/Custom regimes.
pub struct BenchmarkTpmUseCase;

impl BenchmarkTpmUseCase {
    /// Benchmarks any `CausalLmPort` (Vanilla, Block Transformer, or PHOTON using default mode).
    pub fn execute<M: CausalLmPort + ?Sized>(
        model: &M,
        cfg: &TpmBenchmarkConfig,
    ) -> DomainResult<TpmBenchmarkReport> {
        cfg.validate()?;
        let prompt = build_deterministic_prompt(cfg.prompt_len, model.vocab_size(), cfg.seed);
        let sampling = SamplingConfig {
            temperature: 0.0,
            top_k: None,
            seed: cfg.seed,
        };

        for _ in 0..cfg.warmup_iters {
            let _ = GenerateUseCase::execute(model, &prompt, cfg.gen_len, &sampling)?;
        }

        let mut total_elapsed = 0.0_f64;
        let mut last_kv_bytes = 0usize;
        let mut last_prefill_peak = 0usize;
        let mut last_resident_model = 0usize;
        let mut last_decode_required_model = 0usize;
        for _ in 0..cfg.measure_iters {
            let start = Instant::now();
            let res = GenerateUseCase::execute(model, &prompt, cfg.gen_len, &sampling)?;
            total_elapsed += start.elapsed().as_secs_f64();
            last_kv_bytes = res.state_memory_bytes;
            last_prefill_peak = res.prefill_peak_state_bytes;
            last_resident_model = res.resident_model_bytes;
            last_decode_required_model = res.decode_required_model_bytes;
        }

        Ok(finalize_report(
            model.architecture_kind(),
            None,
            cfg,
            total_elapsed,
            last_kv_bytes,
            last_prefill_peak,
            last_resident_model,
            last_decode_required_model,
        ))
    }

    /// Benchmarks a `HierarchicalLmPort` (PHOTON) under an explicit `HierGen` or `RecGen` schedule.
    pub fn execute_hierarchical<M: HierarchicalLmPort + ?Sized>(
        model: &M,
        cfg: &TpmBenchmarkConfig,
        mode: GenerationMode,
    ) -> DomainResult<TpmBenchmarkReport> {
        cfg.validate()?;
        let prompt = build_deterministic_prompt(cfg.prompt_len, model.vocab_size(), cfg.seed);
        let sampling = SamplingConfig {
            temperature: 0.0,
            top_k: None,
            seed: cfg.seed,
        };

        for _ in 0..cfg.warmup_iters {
            let _ =
                GenerateHierarchicalUseCase::execute(model, &prompt, cfg.gen_len, &sampling, mode)?;
        }

        let mut total_elapsed = 0.0_f64;
        let mut last_kv_bytes = 0usize;
        let mut last_prefill_peak = 0usize;
        let mut last_resident_model = 0usize;
        let mut last_decode_required_model = 0usize;
        for _ in 0..cfg.measure_iters {
            let start = Instant::now();
            let res =
                GenerateHierarchicalUseCase::execute(model, &prompt, cfg.gen_len, &sampling, mode)?;
            total_elapsed += start.elapsed().as_secs_f64();
            last_kv_bytes = res.state_memory_bytes;
            last_prefill_peak = res.prefill_peak_state_bytes;
            last_resident_model = res.resident_model_bytes;
            last_decode_required_model = res.decode_required_model_bytes;
        }

        Ok(finalize_report(
            model.architecture_kind(),
            Some(mode),
            cfg,
            total_elapsed,
            last_kv_bytes,
            last_prefill_peak,
            last_resident_model,
            last_decode_required_model,
        ))
    }
}

fn build_deterministic_prompt(prompt_len: usize, vocab_size: usize, seed: u64) -> Vec<u32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut tokens = Vec::with_capacity(prompt_len);
    for _ in 0..prompt_len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        tokens.push(((state >> 33) as usize % vocab_size) as u32);
    }
    tokens
}

#[allow(clippy::too_many_arguments)]
fn finalize_report(
    architecture: photon_domain::ModelArchitectureKind,
    generation_mode: Option<GenerationMode>,
    cfg: &TpmBenchmarkConfig,
    total_elapsed: f64,
    kv_memory_bytes: usize,
    prefill_peak_kv_bytes: usize,
    resident_model_bytes: usize,
    decode_required_model_bytes: usize,
) -> TpmBenchmarkReport {
    let elapsed_seconds = (total_elapsed / (cfg.measure_iters as f64)).max(1e-9);
    let tokens_per_second = (cfg.gen_len as f64) / elapsed_seconds;
    let k_tokens_per_second = tokens_per_second / 1000.0;
    let kv_memory_gib = (kv_memory_bytes as f64) / BYTES_PER_GIB;
    let tpm_k_tok_per_s_per_gib = if kv_memory_gib > 0.0 {
        k_tokens_per_second / kv_memory_gib
    } else {
        0.0
    };

    TpmBenchmarkReport {
        architecture,
        generation_mode,
        regime: cfg.regime,
        batch_size: 1,
        prompt_len: cfg.prompt_len,
        gen_len: cfg.gen_len,
        measure_iters: cfg.measure_iters,
        elapsed_seconds,
        tokens_per_second,
        k_tokens_per_second,
        kv_memory_bytes,
        prefill_peak_kv_bytes,
        resident_model_bytes,
        decode_required_model_bytes,
        kv_memory_gib,
        tpm_k_tok_per_s_per_gib,
    }
}
