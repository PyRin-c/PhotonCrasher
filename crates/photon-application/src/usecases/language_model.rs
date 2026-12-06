use std::path::Path;

use photon_domain::{
    AdamWConfig, CausalLmPort, DomainError, DomainResult, GenerationMode, GenerationResult,
    HierarchicalLmPort, LossBreakdown, SamplingConfig, TextGenerationResult, TokenizerPort,
    TrainableLmPort,
};

pub(crate) fn validate_batch(batch_token_ids: &[Vec<u32>], vocab_size: usize) -> DomainResult<()> {
    if batch_token_ids.is_empty() {
        return Err(DomainError::InvalidInput(
            "batch_token_ids must not be empty".into(),
        ));
    }
    let seq_len = batch_token_ids[0].len();
    if seq_len < 2 {
        return Err(DomainError::InvalidInput(
            "each training/eval sequence must have length >= 2 for next-token prediction".into(),
        ));
    }
    for (b, seq) in batch_token_ids.iter().enumerate() {
        if seq.len() != seq_len {
            return Err(DomainError::InvalidInput(format!(
                "batch item {b} has length {}, expected uniform length {seq_len}",
                seq.len()
            )));
        }
        if let Some(&bad) = seq.iter().find(|&&id| (id as usize) >= vocab_size) {
            return Err(DomainError::InvalidInput(format!(
                "token id {bad} exceeds vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}

fn validate_prompt(
    prompt_tokens: &[u32],
    vocab_size: usize,
    sampling: &SamplingConfig,
) -> DomainResult<()> {
    sampling.validate()?;
    if prompt_tokens.is_empty() {
        return Err(DomainError::InvalidInput(
            "prompt_tokens must not be empty".into(),
        ));
    }
    if let Some(&bad) = prompt_tokens
        .iter()
        .find(|&&id| (id as usize) >= vocab_size)
    {
        return Err(DomainError::InvalidInput(format!(
            "prompt token id {bad} exceeds vocab_size {vocab_size}"
        )));
    }
    Ok(())
}

/// Use case: evaluates next-token (+ optional recursive) loss on a token batch.
pub struct EvalLossUseCase;

impl EvalLossUseCase {
    pub fn execute<M: CausalLmPort + ?Sized>(
        model: &M,
        batch_token_ids: &[Vec<u32>],
    ) -> DomainResult<LossBreakdown> {
        validate_batch(batch_token_ids, model.vocab_size())?;
        model.eval_loss(batch_token_ids)
    }
}

/// Use case: executes a single forward + backward + optimizer update step.
pub struct TrainStepUseCase;

impl TrainStepUseCase {
    pub fn execute<M: TrainableLmPort + ?Sized>(
        model: &mut M,
        batch_token_ids: &[Vec<u32>],
        optimizer_cfg: &AdamWConfig,
    ) -> DomainResult<LossBreakdown> {
        optimizer_cfg.validate()?;
        validate_batch(batch_token_ids, model.vocab_size())?;
        model.train_step(batch_token_ids, optimizer_cfg)
    }
}

/// Use case: runs autoregressive generation with validated prompt and sampling config.
pub struct GenerateUseCase;

impl GenerateUseCase {
    pub fn execute<M: CausalLmPort + ?Sized>(
        model: &M,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
    ) -> DomainResult<GenerationResult> {
        validate_prompt(prompt_tokens, model.vocab_size(), sampling)?;
        model.generate(prompt_tokens, max_new_tokens, sampling)
    }
}

/// Use case: runs hierarchical generation (`HierGen` / `RecGen`) with identical validation across all adapters.
pub struct GenerateHierarchicalUseCase;

impl GenerateHierarchicalUseCase {
    pub fn execute<M: HierarchicalLmPort + ?Sized>(
        model: &M,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mode: GenerationMode,
    ) -> DomainResult<GenerationResult> {
        validate_prompt(prompt_tokens, model.vocab_size(), sampling)?;
        model.generate_with_mode(prompt_tokens, max_new_tokens, sampling, mode)
    }
}

/// Use case: end-to-end text generation combining `TokenizerPort` and `CausalLmPort`.
pub struct GenerateTextUseCase;

impl GenerateTextUseCase {
    pub fn execute<M: CausalLmPort + ?Sized, T: TokenizerPort + ?Sized>(
        model: &M,
        tokenizer: &T,
        prompt_text: &str,
        max_new_tokens: usize,
        sampling: &SamplingConfig,
    ) -> DomainResult<TextGenerationResult> {
        let prompt_tokens = tokenizer.encode(prompt_text)?;
        let gen_out = GenerateUseCase::execute(model, &prompt_tokens, max_new_tokens, sampling)?;
        let generated_text = tokenizer.decode(&gen_out.generated_tokens)?;
        Ok(TextGenerationResult {
            prompt_text: prompt_text.to_string(),
            generated_text,
            prompt_tokens: gen_out.prompt_tokens,
            generated_tokens: gen_out.generated_tokens,
            state_memory_bytes: gen_out.state_memory_bytes,
            prefill_peak_state_bytes: gen_out.prefill_peak_state_bytes,
            resident_model_bytes: gen_out.resident_model_bytes,
            decode_required_model_bytes: gen_out.decode_required_model_bytes,
            decode_steps: gen_out.decode_steps,
        })
    }
}

/// Use case: persists and reloads portable checkpoints (`config.json` + `model.safetensors`).
pub struct CheckpointUseCase;

impl CheckpointUseCase {
    pub fn save<M: CausalLmPort + ?Sized>(model: &M, dir: &Path) -> DomainResult<()> {
        model.save_checkpoint(dir)
    }

    pub fn load<M: CausalLmPort + ?Sized>(model: &mut M, dir: &Path) -> DomainResult<()> {
        model.load_checkpoint(dir)
    }
}
