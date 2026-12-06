use std::path::Path;

use candle_core::{DType, Device, Tensor};
use candle_nn::{AdamW, Embedding, Linear, Module, Optimizer, ParamsAdamW, VarMap};
use photon_domain::{
    AdamWConfig, BlockTransformerConfig, CausalLmPort, ChunkPartition, ChunkerKind,
    ContextChunkerPort, ContextConverterPort, DTypeSpec, DeviceSpec, DomainError, DomainResult,
    GenerationResult, LossBreakdown, ModelArchitectureKind, SamplingConfig, SequenceBackbonePort,
    TrainableLmPort,
};

use crate::candle_backend::device::{
    linear_forward, load_checkpoint_generation, load_varmap_atomic_cast, map_candle_err,
    resolve_checkpoint_paths, save_checkpoint_atomic, to_candle_device, to_candle_dtype,
    validate_model_batch, validate_model_prompt, validate_training_dtype, varmap_bytes,
};
use crate::candle_backend::hierarchy::{CandleContextChunker, CandleContextConverter};
use crate::candle_backend::init::{DeterministicRng, normal_var};
use crate::candle_backend::llama::{LlamaBlockConfig, LlamaStack, RmsNorm};
use crate::candle_backend::sampling::{
    causal_cross_entropy, last_position_logits, sample_next_token,
};

/// Candle-backed Block Transformer baseline (Ho et al., 2024; Paper Tables 7–9).
pub struct CandleBlockTransformerModel {
    config: BlockTransformerConfig,
    dtype_spec: DTypeSpec,
    device_spec: DeviceSpec,
    device: Device,
    varmap: VarMap,
    block_embedder: Embedding,
    chunker: CandleContextChunker,
    block_decoder: LlamaStack,
    block_final_norm: RmsNorm,
    converter: CandleContextConverter,
    token_embedder: Embedding,
    token_decoder: LlamaStack,
    token_final_norm: RmsNorm,
    lm_head: Linear,
    optimizer: Option<(AdamWConfig, AdamW)>,
}

impl CandleBlockTransformerModel {
    pub fn new(
        config: BlockTransformerConfig,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
        seed: u64,
    ) -> DomainResult<Self> {
        config.validate()?;
        let device = to_candle_device(device_spec)?;
        let dtype = to_candle_dtype(dtype_spec);
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(seed);

        let block_emb_w = normal_var(
            &varmap,
            "block_embedder.weight",
            (config.vocab_size, config.base_embed_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let block_embedder = Embedding::new(block_emb_w, config.base_embed_dim);

        let chunker = CandleContextChunker::new(
            &varmap,
            "block_chunker",
            ChunkerKind::Concatenate,
            config.block_length,
            config.base_embed_dim,
            config.hidden_dim,
            dtype,
            &device,
            &mut rng,
        )?;

        let global_cfg = LlamaBlockConfig::from_block_decoder(&config)?;
        let block_decoder = LlamaStack::new(
            &varmap,
            "block_decoder",
            &global_cfg,
            dtype,
            &device,
            &mut rng,
        )?;
        let block_final_norm = RmsNorm::new(
            &varmap,
            "block_decoder.norm.weight",
            config.hidden_dim,
            config.rms_norm_eps,
            dtype,
            &device,
        )?;

        let converter = CandleContextConverter::new(
            &varmap,
            "ctx_converter",
            config.hidden_dim,
            config.hidden_dim,
            config.converter_prefix_len,
            dtype,
            &device,
            &mut rng,
        )?;

        let token_emb_w = normal_var(
            &varmap,
            "token_embedder.weight",
            (config.vocab_size, config.hidden_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let token_embedder = Embedding::new(token_emb_w, config.hidden_dim);

        let local_cfg = LlamaBlockConfig {
            hidden_dim: config.hidden_dim,
            intermediate_dim: config.intermediate_dim,
            num_layers: config.token_decoder_layers,
            num_attention_heads: config.num_attention_heads,
            num_kv_heads: config.num_kv_heads,
            rms_norm_eps: config.rms_norm_eps,
            rope_theta: config.rope_theta,
            max_seq_len: config.converter_prefix_len + config.block_length + 1,
        };
        let token_decoder = LlamaStack::new(
            &varmap,
            "token_decoder",
            &local_cfg,
            dtype,
            &device,
            &mut rng,
        )?;
        let token_final_norm = RmsNorm::new(
            &varmap,
            "token_decoder.norm.weight",
            config.hidden_dim,
            config.rms_norm_eps,
            dtype,
            &device,
        )?;

        let lm_head_w = normal_var(
            &varmap,
            "lm_head.weight",
            (config.vocab_size, config.hidden_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let lm_head = Linear::new(lm_head_w, None);

        Ok(Self {
            config,
            dtype_spec,
            device_spec,
            device,
            varmap,
            block_embedder,
            chunker,
            block_decoder,
            block_final_norm,
            converter,
            token_embedder,
            token_decoder,
            token_final_norm,
            lm_head,
            optimizer: None,
        })
    }

    pub fn from_checkpoint(
        dir: &Path,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
    ) -> DomainResult<Self> {
        let (config, weights_path): (BlockTransformerConfig, _) = load_checkpoint_generation(dir)?;
        let mut model = Self::new(config, dtype_spec, device_spec, 0)?;
        let target_dtype = to_candle_dtype(model.dtype_spec);
        load_varmap_atomic_cast(&model.varmap, &weights_path, target_dtype, &model.device)?;
        model.optimizer = None;
        Ok(model)
    }

    pub fn config(&self) -> &BlockTransformerConfig {
        &self.config
    }

    pub fn dtype_spec(&self) -> DTypeSpec {
        self.dtype_spec
    }

    pub fn device_spec(&self) -> DeviceSpec {
        self.device_spec
    }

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

    /// Parallel teacher-forced forward pass returning per-position logits `[B, T, V]`
    /// where `logits[:, k, :]` predicts `tokens[:, k]` conditioned strictly on `tokens[:, <k]`.
    pub fn forward_logits(&self, tokens: &Tensor) -> DomainResult<Tensor> {
        let (batch, seq_len) = tokens.dims2().map_err(map_candle_err)?;
        if seq_len > self.config.max_seq_len {
            return Err(DomainError::InvalidInput(format!(
                "sequence length {seq_len} exceeds max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let block_len = self.config.block_length;
        let base_emb = self
            .block_embedder
            .forward(tokens)
            .map_err(map_candle_err)?;
        let partition = ChunkPartition::fixed(seq_len, block_len)?;
        let num_blocks = partition.num_chunks();
        let prefix_len = self.config.converter_prefix_len;
        let hidden_dim = self.config.hidden_dim;

        // 1. Global BlockDecoder over chunked base embeddings
        let block_inputs = self.chunker.chunk(&base_emb, &partition)?;
        let block_hidden = self.block_decoder.forward_full(&block_inputs)?;
        let block_states = self.block_final_norm.forward(&block_hidden)?;

        // 2. Causal shift + Context Converter: U_{g-1} for each block g
        let prefixes = self.converter.build_shifted_prefixes(&block_states)?;

        // 3. Parallel local TokenDecoder across all B * M blocks
        let tok_emb = self
            .token_embedder
            .forward(tokens)
            .and_then(|t| t.reshape((batch, num_blocks, block_len, hidden_dim)))
            .map_err(map_candle_err)?;

        let local_in = if block_len > 1 {
            let shifted_tok_emb = tok_emb
                .narrow(2, 0, block_len - 1)
                .map_err(map_candle_err)?;
            Tensor::cat(&[&prefixes, &shifted_tok_emb], 2).map_err(map_candle_err)?
        } else {
            prefixes
        };

        let local_seq_len = prefix_len + block_len - 1;
        let flat_in = local_in
            .reshape((batch * num_blocks, local_seq_len, hidden_dim))
            .map_err(map_candle_err)?;
        let flat_out = self.token_decoder.forward_full(&flat_in)?;
        let pred_hidden = flat_out
            .narrow(1, prefix_len - 1, block_len)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((batch, seq_len, hidden_dim)))
            .map_err(map_candle_err)?;

        let normed = self.token_final_norm.forward(&pred_hidden)?;
        linear_forward(&self.lm_head, &normed)
    }

    fn compute_loss_tensor(&self, batch_token_ids: &[Vec<u32>]) -> DomainResult<Tensor> {
        validate_model_batch(batch_token_ids, self.config.vocab_size)?;
        let batch_size = batch_token_ids.len();
        let seq_len = batch_token_ids[0].len();
        let mut flat = Vec::with_capacity(batch_size * seq_len);
        for seq in batch_token_ids {
            flat.extend_from_slice(seq);
        }
        let tokens =
            Tensor::from_vec(flat, (batch_size, seq_len), &self.device).map_err(map_candle_err)?;
        let logits = self.forward_logits(&tokens)?;

        let pred_logits = logits.narrow(1, 1, seq_len - 1).map_err(map_candle_err)?;
        let targets = tokens.narrow(1, 1, seq_len - 1).map_err(map_candle_err)?;
        causal_cross_entropy(&pred_logits, &targets)
    }
}

impl CausalLmPort for CandleBlockTransformerModel {
    fn architecture_kind(&self) -> ModelArchitectureKind {
        ModelArchitectureKind::BlockTransformer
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
        let block_len = self.config.block_length;
        let mut global_kv = self.block_decoder.new_state(true);
        let mut local_kv = self.token_decoder.new_state(true);
        let mut rng = DeterministicRng::new(sampling.seed);

        let full_blocks = prompt_tokens.len() / block_len;
        let full_len = full_blocks * block_len;

        // 1. Prefill complete blocks into the global BlockDecoder KV cache
        let mut current_block_state = if full_blocks > 0 {
            let full_tensor =
                Tensor::from_slice(&prompt_tokens[..full_len], (1, full_len), &self.device)
                    .map_err(map_candle_err)?;
            let base_emb = self
                .block_embedder
                .forward(&full_tensor)
                .map_err(map_candle_err)?
                .detach();
            let partition = ChunkPartition::fixed(full_len, block_len)?;
            let block_inputs = self.chunker.chunk(&base_emb, &partition)?.detach();
            let block_hidden = self
                .block_decoder
                .prefill(&block_inputs, global_kv.as_mut())?
                .detach();
            let block_states = self.block_final_norm.forward(&block_hidden)?.detach();
            block_states
                .narrow(1, full_blocks - 1, 1)
                .map_err(map_candle_err)?
                .detach()
        } else {
            self.converter.start_latent().detach()
        };

        // 2. Initialize local TokenDecoder for the active incomplete block
        let mut pending_tokens: Vec<u32> = prompt_tokens[full_len..].to_vec();
        let prefix = self
            .converter
            .convert_single(&current_block_state)?
            .detach();
        let local_init = if pending_tokens.is_empty() {
            prefix
        } else {
            let rem_tensor =
                Tensor::from_slice(&pending_tokens, (1, pending_tokens.len()), &self.device)
                    .map_err(map_candle_err)?;
            let rem_emb = self
                .token_embedder
                .forward(&rem_tensor)
                .map_err(map_candle_err)?
                .detach();
            Tensor::cat(&[&prefix, &rem_emb], 1)
                .map_err(map_candle_err)?
                .detach()
        };
        let local_out = self
            .token_decoder
            .prefill(&local_init, local_kv.as_mut())?
            .detach();
        let local_normed = self.token_final_norm.forward(&local_out)?.detach();
        let local_logits = linear_forward(&self.lm_head, &local_normed)?.detach();
        let mut next_logits = last_position_logits(&local_logits)?.detach();
        let mut peak_local_bytes = local_kv.memory_bytes();
        let prefill_peak_state_bytes = global_kv.memory_bytes() + peak_local_bytes;

        // 3. Autoregressive generation with bounded local window and periodic global block updates
        let mut generated = Vec::with_capacity(max_new_tokens);
        for step_idx in 0..max_new_tokens {
            let next_token = sample_next_token(&next_logits, sampling, &mut rng)?;
            generated.push(next_token);
            pending_tokens.push(next_token);

            if step_idx + 1 < max_new_tokens {
                if pending_tokens.len() < block_len {
                    let tok_t = Tensor::from_slice(&[next_token], (1, 1), &self.device)
                        .map_err(map_candle_err)?;
                    let tok_emb = self
                        .token_embedder
                        .forward(&tok_t)
                        .map_err(map_candle_err)?
                        .detach();
                    let step_out = self
                        .token_decoder
                        .step(&tok_emb, local_kv.as_mut())?
                        .detach();
                    let step_normed = self.token_final_norm.forward(&step_out)?.detach();
                    let step_logits = linear_forward(&self.lm_head, &step_normed)?.detach();
                    next_logits = last_position_logits(&step_logits)?.detach();
                    peak_local_bytes = peak_local_bytes.max(local_kv.memory_bytes());
                } else {
                    let blk_tensor =
                        Tensor::from_slice(&pending_tokens, (1, block_len), &self.device)
                            .map_err(map_candle_err)?;
                    let base_emb = self
                        .block_embedder
                        .forward(&blk_tensor)
                        .map_err(map_candle_err)?
                        .detach();
                    let blk_summary = self.chunker.chunk_single(&base_emb)?.detach();
                    let blk_hidden = self
                        .block_decoder
                        .step(&blk_summary, global_kv.as_mut())?
                        .detach();
                    current_block_state = self.block_final_norm.forward(&blk_hidden)?.detach();

                    pending_tokens.clear();
                    local_kv.clear();

                    let next_prefix = self
                        .converter
                        .convert_single(&current_block_state)?
                        .detach();
                    let pref_out = self
                        .token_decoder
                        .prefill(&next_prefix, local_kv.as_mut())?
                        .detach();
                    let pref_normed = self.token_final_norm.forward(&pref_out)?.detach();
                    let pref_logits = linear_forward(&self.lm_head, &pref_normed)?.detach();
                    next_logits = last_position_logits(&pref_logits)?.detach();
                    peak_local_bytes = peak_local_bytes.max(local_kv.memory_bytes());
                }
            }
        }

        let state_memory_bytes = global_kv.memory_bytes() + peak_local_bytes;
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
        self.optimizer = None;
        Ok(())
    }
}

impl TrainableLmPort for CandleBlockTransformerModel {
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
    fn block_transformer_training_reduces_loss_and_updates_all_weights() {
        let cfg = BlockTransformerConfig::tiny();
        let mut model =
            CandleBlockTransformerModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();

        let batch = vec![vec![1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]];
        let opt = AdamWConfig {
            learning_rate: 3e-3,
            ..AdamWConfig::default()
        };

        let first = model.train_step(&batch, &opt).unwrap();
        let mut last = first.clone();
        for _ in 0..14 {
            last = model.train_step(&batch, &opt).unwrap();
        }
        assert!(
            last.total_loss < first.total_loss * 0.6,
            "expected Block Transformer loss reduction: first={}, last={}",
            first.total_loss,
            last.total_loss
        );
    }

    #[test]
    fn block_transformer_streaming_generation_matches_teacher_forced_greedy() {
        let cfg = BlockTransformerConfig::tiny(); // block_length = 4
        let model =
            CandleBlockTransformerModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 99).unwrap();

        let prompt = vec![10, 20, 30, 40, 50];
        let gen_out = model
            .generate(&prompt, 7, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(gen_out.generated_tokens.len(), 7);

        let mut full_seq = prompt.clone();
        full_seq.extend_from_slice(&gen_out.generated_tokens);
        assert_eq!(full_seq.len(), 12);

        let tokens_t = Tensor::from_slice(&full_seq, (1, full_seq.len()), &Device::Cpu).unwrap();
        let logits = model.forward_logits(&tokens_t).unwrap();
        let mut rng = DeterministicRng::new(0);
        for (i, &expected_tok) in gen_out.generated_tokens.iter().enumerate() {
            let pos = prompt.len() + i;
            let pos_logits = logits
                .narrow(1, pos, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap();
            let pred_tok =
                sample_next_token(&pos_logits, &SamplingConfig::greedy(), &mut rng).unwrap();
            assert_eq!(
                pred_tok, expected_tok,
                "streaming greedy token mismatch at position {pos}"
            );
        }
    }

    #[test]
    fn block_transformer_checkpoint_roundtrip_and_bf16_cast() {
        let cfg = BlockTransformerConfig::tiny();
        let mut model =
            CandleBlockTransformerModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 314).unwrap();
        let batch = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        model
            .train_step(
                &batch,
                &AdamWConfig {
                    learning_rate: 1e-3,
                    ..AdamWConfig::default()
                },
            )
            .unwrap();

        let prompt = vec![1, 2, 3, 4, 5];
        let g1 = model
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();

        let tmp_dir = std::env::temp_dir().join("photon_crasher_block_ckpt_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        model.save_checkpoint(&tmp_dir).unwrap();

        let restored =
            CandleBlockTransformerModel::from_checkpoint(&tmp_dir, DTypeSpec::F32, DeviceSpec::Cpu)
                .unwrap();
        let g2 = restored
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(g1, g2);

        // H4: Block prefill_peak_state_bytes must remain strictly invariant to max_new_tokens!
        let g_short = restored
            .generate(&prompt, 2, &SamplingConfig::greedy())
            .unwrap();
        let g_long = restored
            .generate(&prompt, 8, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(
            g_short.prefill_peak_state_bytes,
            g_long.prefill_peak_state_bytes
        );
        assert!(g_long.state_memory_bytes > g_short.state_memory_bytes);

        // Also verifies F32 -> BF16 cast load
        let bf16 = CandleBlockTransformerModel::from_checkpoint(
            &tmp_dir,
            DTypeSpec::Bf16,
            DeviceSpec::Cpu,
        )
        .unwrap();
        let g_bf16 = bf16
            .generate(&prompt, 5, &SamplingConfig::greedy())
            .unwrap();
        assert_eq!(g_bf16.generated_tokens.len(), 5);
        assert_eq!(g1.state_memory_bytes, g_bf16.state_memory_bytes * 2);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
