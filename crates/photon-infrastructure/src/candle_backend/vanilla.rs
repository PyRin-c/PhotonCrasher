use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Embedding, Linear, Module, Optimizer, ParamsAdamW, VarMap};
use photon_domain::{
    AdamWConfig, CausalLmPort, DTypeSpec, DeviceSpec, DomainError, DomainResult, GenerationResult,
    LossBreakdown, ModelArchitectureKind, SamplingConfig, SequenceBackbonePort, TrainableLmPort,
    VanillaConfig,
};

use crate::candle_backend::device::{
    linear_forward, load_checkpoint_generation, load_varmap_atomic_cast, map_candle_err,
    resolve_checkpoint_paths, save_checkpoint_atomic, to_candle_device, to_candle_dtype,
    validate_model_batch, validate_model_prompt, validate_training_dtype, varmap_bytes,
};
use crate::candle_backend::init::{DeterministicRng, normal_var};
use crate::candle_backend::llama::{LlamaBlockConfig, LlamaStack, RmsNorm};
use crate::candle_backend::sampling::{
    causal_cross_entropy, last_position_logits, sample_next_token,
};

/// Candle-backed Vanilla Transformer (LLaMA) baseline implementing `CausalLmPort` + `TrainableLmPort`.
pub struct CandleVanillaModel {
    config: VanillaConfig,
    dtype_spec: DTypeSpec,
    device_spec: DeviceSpec,
    device: Device,
    varmap: VarMap,
    embed_tokens: Embedding,
    stack: LlamaStack,
    final_norm: RmsNorm,
    lm_head: Linear,
    optimizer: Option<(AdamWConfig, AdamW)>,
}

impl CandleVanillaModel {
    /// Creates a newly initialized Vanilla Transformer with deterministic weights derived from `seed`.
    pub fn new(
        config: VanillaConfig,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
        seed: u64,
    ) -> DomainResult<Self> {
        config.validate()?;
        let device = to_candle_device(device_spec)?;
        let dtype = to_candle_dtype(dtype_spec);
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(seed);

        let embed_w = normal_var(
            &varmap,
            "model.embed_tokens.weight",
            (config.vocab_size, config.hidden_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let embed_tokens = Embedding::new(embed_w.clone(), config.hidden_dim);

        let block_cfg = LlamaBlockConfig::from_vanilla(&config);
        let stack = LlamaStack::new(&varmap, "model", &block_cfg, dtype, &device, &mut rng)?;
        let final_norm = RmsNorm::new(
            &varmap,
            "model.norm.weight",
            config.hidden_dim,
            config.rms_norm_eps,
            dtype,
            &device,
        )?;

        let lm_head_w = if config.tie_word_embeddings {
            embed_w
        } else {
            normal_var(
                &varmap,
                "lm_head.weight",
                (config.vocab_size, config.hidden_dim),
                0.02_f32,
                dtype,
                &device,
                &mut rng,
            )?
        };
        let lm_head = Linear::new(lm_head_w, None);

        Ok(Self {
            config,
            dtype_spec,
            device_spec,
            device,
            varmap,
            embed_tokens,
            stack,
            final_norm,
            lm_head,
            optimizer: None,
        })
    }

    /// Loads a model from a portable checkpoint directory (single-generation `manifest.json` or
    /// legacy `config.json` + `model.safetensors`), resolving the generation ONCE to prevent
    /// config/weights mixing and casting weights to `dtype_spec` (e.g. F32 -> BF16).
    pub fn from_checkpoint(
        dir: &Path,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
    ) -> DomainResult<Self> {
        let (config, weights_path): (VanillaConfig, _) = load_checkpoint_generation(dir)?;
        let mut model = Self::new(config, dtype_spec, device_spec, 0)?;
        let target_dtype = to_candle_dtype(model.dtype_spec);
        load_varmap_atomic_cast(&model.varmap, &weights_path, target_dtype, &model.device)?;
        model.optimizer = None;
        Ok(model)
    }

    pub fn config(&self) -> &VanillaConfig {
        &self.config
    }

    pub fn dtype_spec(&self) -> DTypeSpec {
        self.dtype_spec
    }

    pub fn device_spec(&self) -> DeviceSpec {
        self.device_spec
    }

    /// Returns the total number of trainable scalar parameters.
    pub fn parameter_count(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum()
    }

    pub fn resident_model_bytes(&self) -> usize {
        varmap_bytes(&self.varmap)
    }

    /// Exposes the final hidden states `[seq_len * hidden_dim]` for cross-language latent inspection.
    pub fn inspect_hidden_states(&self, token_ids: &[u32]) -> DomainResult<Vec<f32>> {
        validate_model_prompt(
            token_ids,
            self.config.vocab_size,
            self.config.max_seq_len,
            0,
        )?;
        let ids = Tensor::from_slice(token_ids, (1, token_ids.len()), &self.device)
            .map_err(map_candle_err)?;
        let emb = self.embed_tokens.forward(&ids).map_err(map_candle_err)?;
        let hidden = self.stack.forward_full(&emb)?;
        let normed = self.final_norm.forward(&hidden)?;
        normed
            .detach()
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(map_candle_err)
    }

    fn forward_logits(&self, input_ids: &Tensor) -> DomainResult<Tensor> {
        let emb = self
            .embed_tokens
            .forward(input_ids)
            .map_err(map_candle_err)?;
        let hidden = self.stack.forward_full(&emb)?;
        let normed = self.final_norm.forward(&hidden)?;
        linear_forward(&self.lm_head, &normed)
    }

    fn build_input_target_tensors(
        &self,
        batch_token_ids: &[Vec<u32>],
    ) -> DomainResult<(Tensor, Tensor)> {
        validate_model_batch(batch_token_ids, self.config.vocab_size)?;
        let batch_size = batch_token_ids.len();
        let seq_len = batch_token_ids[0].len();
        if seq_len > self.config.max_seq_len {
            return Err(DomainError::InvalidInput(format!(
                "sequence length {seq_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let shift_len = seq_len - 1;

        let mut inputs = Vec::with_capacity(batch_size * shift_len);
        let mut targets = Vec::with_capacity(batch_size * shift_len);
        for seq in batch_token_ids {
            inputs.extend_from_slice(&seq[..shift_len]);
            targets.extend_from_slice(&seq[1..]);
        }

        let input_tensor = Tensor::from_vec(inputs, (batch_size, shift_len), &self.device)
            .map_err(map_candle_err)?;
        let target_tensor = Tensor::from_vec(targets, (batch_size, shift_len), &self.device)
            .map_err(map_candle_err)?;
        Ok((input_tensor, target_tensor))
    }

    fn compute_loss_tensor(&self, batch_token_ids: &[Vec<u32>]) -> DomainResult<Tensor> {
        let (inputs, targets) = self.build_input_target_tensors(batch_token_ids)?;
        let logits = self.forward_logits(&inputs)?;
        causal_cross_entropy(&logits, &targets)
    }
}

impl CausalLmPort for CandleVanillaModel {
    fn architecture_kind(&self) -> ModelArchitectureKind {
        ModelArchitectureKind::Vanilla
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn eval_loss(&self, batch_token_ids: &[Vec<u32>]) -> DomainResult<LossBreakdown> {
        let loss = self.compute_loss_tensor(batch_token_ids)?;
        let val = loss
            .detach()
            .to_dtype(DType::F32)
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(map_candle_err)? as f64;
        Ok(LossBreakdown {
            total_loss: val,
            token_loss: val,
            recursive_loss: None,
            recursive_loss_levels: Vec::new(),
        })
    }

    fn generate(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
    ) -> DomainResult<GenerationResult> {
        sampling.validate()?;
        validate_model_prompt(
            prompt_tokens,
            self.config.vocab_size,
            self.config.max_seq_len,
            max_new_tokens,
        )?;
        let mut kv_cache = self.stack.new_state(true);
        let mut rng = DeterministicRng::new(sampling.seed);

        let prompt_tensor =
            Tensor::from_slice(prompt_tokens, (1, prompt_tokens.len()), &self.device)
                .map_err(map_candle_err)?;
        let prompt_emb = self
            .embed_tokens
            .forward(&prompt_tensor)
            .map_err(map_candle_err)?
            .detach();
        let prefill_hidden = self.stack.prefill(&prompt_emb, kv_cache.as_mut())?.detach();
        let prefill_normed = self.final_norm.forward(&prefill_hidden)?.detach();
        let prefill_logits = linear_forward(&self.lm_head, &prefill_normed)?.detach();
        let mut next_logits = last_position_logits(&prefill_logits)?.detach();
        let prefill_peak_state_bytes = kv_cache.memory_bytes();

        let mut generated = Vec::with_capacity(max_new_tokens);
        for step_idx in 0..max_new_tokens {
            let next_token = sample_next_token(&next_logits, sampling, &mut rng)?;
            generated.push(next_token);

            if step_idx + 1 < max_new_tokens {
                let step_tensor = Tensor::from_slice(&[next_token], (1, 1), &self.device)
                    .map_err(map_candle_err)?;
                let step_emb = self
                    .embed_tokens
                    .forward(&step_tensor)
                    .map_err(map_candle_err)?
                    .detach();
                let step_hidden = self.stack.step(&step_emb, kv_cache.as_mut())?.detach();
                let step_normed = self.final_norm.forward(&step_hidden)?.detach();
                let step_logits = linear_forward(&self.lm_head, &step_normed)?.detach();
                next_logits = last_position_logits(&step_logits)?.detach();
            }
        }

        let state_memory_bytes = kv_cache.memory_bytes();
        let resident = self.resident_model_bytes();
        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            state_memory_bytes,
            prefill_peak_state_bytes,
            resident_model_bytes: resident,
            decode_required_model_bytes: resident,
            decode_steps: max_new_tokens,
        })
    }

    fn save_checkpoint(&self, dir: &Path) -> DomainResult<()> {
        save_checkpoint_atomic(&self.varmap, &self.config, dir)
    }

    fn load_checkpoint(&mut self, dir: &Path) -> DomainResult<()> {
        let (_, weights_path) = resolve_checkpoint_paths(dir)?;
        let target_dtype = to_candle_dtype(self.dtype_spec);
        load_varmap_atomic_cast(&self.varmap, &weights_path, target_dtype, &self.device)?;
        // Only reset optimizer after atomic load succeeded.
        self.optimizer = None;
        Ok(())
    }
}

impl TrainableLmPort for CandleVanillaModel {
    fn train_step(
        &mut self,
        batch_token_ids: &[Vec<u32>],
        optimizer_cfg: &AdamWConfig,
    ) -> DomainResult<LossBreakdown> {
        optimizer_cfg.validate()?;
        validate_training_dtype(self.dtype_spec)?;
        let loss = self.compute_loss_tensor(batch_token_ids)?;
        let loss_val = loss
            .to_dtype(DType::F32)
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(map_candle_err)? as f64;

        match &mut self.optimizer {
            Some((existing_cfg, opt)) if existing_cfg.same_structure_except_lr(optimizer_cfg) => {
                if (existing_cfg.learning_rate - optimizer_cfg.learning_rate).abs() > 0.0 {
                    opt.set_learning_rate(optimizer_cfg.learning_rate);
                    existing_cfg.learning_rate = optimizer_cfg.learning_rate;
                }
            }
            _ => {
                let params = ParamsAdamW {
                    lr: optimizer_cfg.learning_rate,
                    beta1: optimizer_cfg.beta1,
                    beta2: optimizer_cfg.beta2,
                    eps: optimizer_cfg.eps,
                    weight_decay: optimizer_cfg.weight_decay,
                };
                let opt = AdamW::new(self.varmap.all_vars(), params).map_err(map_candle_err)?;
                self.optimizer = Some((*optimizer_cfg, opt));
            }
        }

        if let Some((_, opt)) = &mut self.optimizer {
            opt.backward_step(&loss).map_err(map_candle_err)?;
        }

        Ok(LossBreakdown {
            total_loss: loss_val,
            token_loss: loss_val,
            recursive_loss: None,
            recursive_loss_levels: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_reduces_loss_on_repeating_pattern() {
        let cfg = VanillaConfig::tiny();
        let mut model = CandleVanillaModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();

        let batch = vec![vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]];
        let opt = AdamWConfig {
            learning_rate: 3e-3,
            ..AdamWConfig::default()
        };

        let first = model.train_step(&batch, &opt).unwrap();
        let mut last = first.clone();
        for step in 0..19 {
            // Also exercises in-place LR schedule change without dropping AdamW moments (M4).
            let mut step_opt = opt;
            if step >= 10 {
                step_opt.learning_rate = 2e-3;
            }
            last = model.train_step(&batch, &step_opt).unwrap();
        }

        assert!(
            last.total_loss < first.total_loss * 0.5,
            "expected training loss to decrease substantially: first={}, last={}",
            first.total_loss,
            last.total_loss
        );
    }

    #[test]
    fn f32_checkpoint_loads_into_bf16_and_corrupted_load_preserves_state() {
        let cfg = VanillaConfig::tiny();
        let mut m_f32 =
            CandleVanillaModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 777).unwrap();
        let batch = vec![vec![5, 10, 15, 20, 25, 30]];
        let opt = AdamWConfig {
            learning_rate: 1e-3,
            ..AdamWConfig::default()
        };
        m_f32.train_step(&batch, &opt).unwrap();

        let prompt = vec![5, 10, 15];
        let g_f32 = m_f32
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();

        let tmp_dir = std::env::temp_dir().join("photon_crasher_vanilla_ckpt_cast_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        m_f32.save_checkpoint(&tmp_dir).unwrap();

        // H7: F32 checkpoint loads cleanly into BF16 inference model with halved KV bytes!
        let m_bf16 =
            CandleVanillaModel::from_checkpoint(&tmp_dir, DTypeSpec::Bf16, DeviceSpec::Cpu)
                .unwrap();
        let g_bf16 = m_bf16
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(g_bf16.generated_tokens.len(), 5);
        assert_eq!(g_f32.state_memory_bytes, g_bf16.state_memory_bytes * 2);
        // Low-precision training must be explicitly rejected (H7)
        let mut m_bf16_mut = m_bf16;
        assert!(m_bf16_mut.train_step(&batch, &opt).is_err());

        // M4: Failing load_checkpoint (corrupted / mismatched safetensors) leaves existing weights
        // AND existing optimizer state bit-for-bit identical to an untouched control model!
        let mut control =
            CandleVanillaModel::new(VanillaConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 777)
                .unwrap();
        control.train_step(&batch, &opt).unwrap();

        let loss_before = m_f32.eval_loss(&batch).unwrap().total_loss;
        assert!(m_f32.optimizer.is_some());
        let bad_dir = tmp_dir.join("corrupted_ckpt");
        std::fs::create_dir_all(&bad_dir).unwrap();
        let bad_vm = VarMap::new();
        {
            let mut g = bad_vm.data().lock().unwrap();
            g.insert(
                "embed_tokens.weight".into(),
                candle_core::Var::from_tensor(
                    &Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
                )
                .unwrap(),
            );
        }
        bad_vm.save(bad_dir.join("model.safetensors")).unwrap();
        assert!(m_f32.load_checkpoint(&bad_dir).is_err());

        // Stage-2 mid-apply failure test on a real model with an active AdamW optimizer:
        // save a DIFFERENT valid checkpoint (seed 999), mutate variable 0 and inject failure at
        // variable 1 so deep-copy rollback MUST restore variable 0 and leave ALL weights AND
        // the next AdamW optimizer update bit-for-bit identical to untouched `control`!
        let alt_model =
            CandleVanillaModel::new(VanillaConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 999)
                .unwrap();
        let alt_dir = tmp_dir.join("alt_valid_ckpt");
        alt_model.save_checkpoint(&alt_dir).unwrap();
        let (_, alt_weights) = resolve_checkpoint_paths(&alt_dir).unwrap();
        let stage2_err =
            crate::candle_backend::device::load_varmap_atomic_cast_with_fail_injection(
                &m_f32.varmap,
                &alt_weights,
                DType::F32,
                &m_f32.device,
                Some(1),
            )
            .unwrap_err();
        assert!(
            !stage2_err
                .to_string()
                .contains("rollback also encountered errors"),
            "Stage-2 rollback must succeed cleanly without same-storage errors: {stage2_err}"
        );
        {
            let gm = m_f32.varmap.data().lock().unwrap();
            let gc = control.varmap.data().lock().unwrap();
            assert_eq!(gm.len(), gc.len());
            for (k, vm) in gm.iter() {
                let vc = gc.get(k).unwrap();
                let a = vm
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let b = vc
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(a, b, "Stage-2 rollback failed to restore var '{k}'");
            }
        }

        let loss_after = m_f32.eval_loss(&batch).unwrap().total_loss;
        assert_eq!(loss_before, loss_after);
        assert!(
            m_f32.optimizer.is_some(),
            "failed load_checkpoint must preserve existing optimizer state"
        );
        // Next optimizer step on `m_f32` must match untouched `control` bit-for-bit!
        let next_m = m_f32.train_step(&batch, &opt).unwrap();
        let next_c = control.train_step(&batch, &opt).unwrap();
        assert_eq!(next_m.total_loss, next_c.total_loss);
        assert_eq!(
            m_f32.eval_loss(&batch).unwrap().total_loss,
            control.eval_loss(&batch).unwrap().total_loss
        );
        {
            let gm = m_f32.varmap.data().lock().unwrap();
            let gc = control.varmap.data().lock().unwrap();
            for (k, vm) in gm.iter() {
                let vc = gc.get(k).unwrap();
                assert_eq!(
                    vm.as_tensor()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    vc.as_tensor()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap(),
                    "post-step weight diverged for '{k}' after Stage-2 rollback"
                );
            }
        }

        // H4: prefill_peak_state_bytes must remain strictly invariant to max_new_tokens!
        let g_short = m_f32
            .generate(&prompt, 2, &SamplingConfig::greedy())
            .unwrap();
        let g_long = m_f32
            .generate(&prompt, 8, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(
            g_short.prefill_peak_state_bytes,
            g_long.prefill_peak_state_bytes
        );
        assert!(g_long.state_memory_bytes > g_short.state_memory_bytes);

        // M2: max_new_tokens == 0 runs prefill and returns empty generated_tokens with KV bytes
        let g_zero = m_f32
            .generate(&prompt, 0, &SamplingConfig::greedy())
            .unwrap();
        assert!(g_zero.generated_tokens.is_empty());
        assert_eq!(g_zero.state_memory_bytes, g_short.prefill_peak_state_bytes);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn bf16_inference_halves_kv_cache_footprint() {
        let cfg = VanillaConfig::tiny();
        let m_f32 =
            CandleVanillaModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 9).unwrap();
        let m_bf16 = CandleVanillaModel::new(cfg, DTypeSpec::Bf16, DeviceSpec::Cpu, 9).unwrap();

        let prompt = vec![1, 2, 3, 4];
        let g_f32 = m_f32
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();
        let g_bf16 = m_bf16
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();

        assert_eq!(g_f32.generated_tokens.len(), 5);
        assert_eq!(g_bf16.generated_tokens.len(), 5);
        assert_eq!(g_f32.state_memory_bytes, g_bf16.state_memory_bytes * 2);
    }
}
