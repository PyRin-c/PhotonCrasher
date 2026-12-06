use std::collections::HashSet;
use std::path::Path;

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{AdamW, Embedding, Linear, Module, Optimizer, ParamsAdamW, VarMap};
use photon_domain::{
    AdamWConfig, BoundaryPolicyDescriptor, BoundaryPolicyPort, CausalLmPort, ChunkPartition,
    ChunkRange, ContextChunkerPort, ContextConverterPort, DTypeSpec, DeviceSpec, DomainError,
    DomainResult, FixedChunkPolicy, GenerationMode, GenerationResult, HierarchicalLmPort,
    HierarchyLevelConfig, LatentUpdateContext, LatentUpdaterPort, LossBreakdown,
    ModelArchitectureKind, PhotonConfig, RecursiveLossPort, SamplingConfig, SequenceBackbonePort,
    StreamState, TrainableLmPort, TrainingDecodeMode,
};
use serde::{Deserialize, Serialize};

use crate::candle_backend::device::{
    linear_forward, load_checkpoint_generation, load_varmap_atomic_cast, map_candle_err,
    save_checkpoint_atomic, tensor_bytes, to_candle_device, to_candle_dtype, validate_model_batch,
    validate_model_prompt, validate_training_dtype, varmap_bytes,
};
use crate::candle_backend::hierarchy::{
    CandleContextChunker, CandleContextConverter, CandleRecursiveLoss, StandardLatentUpdater,
};
use crate::candle_backend::init::{DeterministicRng, normal_var};
use crate::candle_backend::llama::{LlamaBlockConfig, LlamaStack, RmsNorm};
use crate::candle_backend::sampling::{
    causal_cross_entropy, last_position_logits, sample_next_token,
};

/// Hybrid latent inspection summary exposing per-level bottom-up / top-down consistency.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentConsistencySummary {
    /// Per-level `(level_index, recursive_loss_value)` comparing `X_hat^(l-1)` vs `X^(l-1)`.
    pub per_level_dissimilarity: Vec<(usize, f64)>,
    /// Total recursive dissimilarity across all matched levels.
    pub total_recursive_loss: f64,
    /// 1-based hierarchy levels included in the recursive objective.
    pub recursive_loss_levels: Vec<usize>,
    /// Flattened bottleneck encoder states `X^(L-1)` (or `X^(0)` if `L == 1`).
    pub bottleneck_encoder_states: Vec<f32>,
    /// Flattened bottleneck decoder reconstruction `X_hat^(L-1)`.
    pub bottleneck_decoder_states: Vec<f32>,
}

/// Immutable boundary semantics frozen at construction / `set_boundary_policy*` binding time
/// and persisted in checkpoint metadata so training, streaming inference, and checkpoint reload
/// always agree on every level's exact boundary rule (including dynamic policy rule ID, version,
/// and split-affecting configuration fingerprint).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum BoundBoundaryMode {
    FixedUniform {
        chunk_length: usize,
    },
    DynamicCausal {
        descriptor: BoundaryPolicyDescriptor,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PhotonCheckpointConfig {
    #[serde(flatten)]
    config: PhotonConfig,
    /// Per-level bound boundary rules frozen at construction / DI binding time.
    /// Required by default `from_checkpoint` / `load_checkpoint`; missing metadata (legacy
    /// checkpoints of unverified provenance) requires explicit `from_legacy_fixed_checkpoint` /
    /// `load_legacy_fixed_checkpoint`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boundary_modes: Option<Vec<BoundBoundaryMode>>,
}

impl PhotonCheckpointConfig {
    fn validate_modes(&self, modes: &[BoundBoundaryMode]) -> DomainResult<Vec<BoundBoundaryMode>> {
        if modes.len() != self.config.levels.len() {
            return Err(DomainError::Checkpoint(format!(
                "checkpoint boundary_modes length ({}) does not match hierarchy levels ({})",
                modes.len(),
                self.config.levels.len()
            )));
        }
        for (idx, mode) in modes.iter().enumerate() {
            match mode {
                BoundBoundaryMode::FixedUniform { chunk_length: 0 } => {
                    return Err(DomainError::Checkpoint(format!(
                        "checkpoint boundary_modes[{idx}] has invalid chunk_length=0"
                    )));
                }
                BoundBoundaryMode::FixedUniform { .. } => {}
                BoundBoundaryMode::DynamicCausal { descriptor } => {
                    descriptor.validate().map_err(|e| {
                        DomainError::Checkpoint(format!(
                            "checkpoint boundary_modes[{idx}] has invalid dynamic policy descriptor: {e}"
                        ))
                    })?;
                }
            }
        }
        Ok(modes.to_vec())
    }

    fn expected_boundary_modes_strict(&self) -> DomainResult<Vec<BoundBoundaryMode>> {
        match &self.boundary_modes {
            Some(modes) => self.validate_modes(modes),
            None => Err(DomainError::Checkpoint(
                "checkpoint config.json is missing required boundary_modes metadata (legacy format with unverified boundary provenance); if verified to use standard fixed chunking, load explicitly via from_legacy_fixed_checkpoint / load_legacy_fixed_checkpoint and re-save via save_checkpoint to migrate".into(),
            )),
        }
    }

    fn expected_boundary_modes_allow_legacy_fixed(&self) -> DomainResult<Vec<BoundBoundaryMode>> {
        match &self.boundary_modes {
            Some(modes) => self.validate_modes(modes),
            None => Ok(self
                .config
                .levels
                .iter()
                .map(|lvl| BoundBoundaryMode::FixedUniform {
                    chunk_length: lvl.chunk_length,
                })
                .collect()),
        }
    }
}

struct PhotonEncoderLevel {
    level_cfg: HierarchyLevelConfig,
    boundary_mode: BoundBoundaryMode,
    boundary_policy: Box<dyn BoundaryPolicyPort<Tensor>>,
    chunker: Box<dyn ContextChunkerPort<Tensor>>,
    encoder: Box<dyn SequenceBackbonePort<Tensor>>,
    final_norm: RmsNorm,
}

struct PhotonDecoderLevel {
    level_cfg: HierarchyLevelConfig,
    out_dim: usize,
    max_local_seq_len: usize,
    converter: Box<dyn ContextConverterPort<Tensor>>,
    decoder: Box<dyn SequenceBackbonePort<Tensor>>,
    final_norm: RmsNorm,
}

struct ForwardPassOutput {
    logits: Tensor,
    recursive_loss: Option<Tensor>,
    per_level_rec_losses: Vec<(usize, f64)>,
    recursive_loss_levels: Vec<usize>,
    enc_states: Vec<Tensor>,
    bottleneck_hat: Option<Tensor>,
}

struct MetaContextDecodeOutput {
    newly_generated: Vec<u32>,
    meta_tokens: Vec<u32>,
    /// Bottleneck reconstruction `X_hat^(L-1)` (for `L >= 2`) or `X_hat^(0)` (for `L == 1`).
    bottleneck_hat: Option<Tensor>,
    /// Peak local decoder KV bytes observed across the entire meta-context (prefill + decode).
    peak_local_bytes: usize,
    /// Peak local decoder KV bytes required strictly to prefill `forced_tokens` (`0` when empty).
    prefill_local_bytes: usize,
    /// Per-position logits `[total_steps_processed, vocab_size]` when requested for verification.
    position_logits: Vec<Tensor>,
}

/// Candle-backed PHOTON hierarchical autoregressive language model (arXiv:2512.20687v2).
///
/// Key architectural guarantees:
/// - **Exact causal shift parity (C1)**: training (`build_shifted_prefixes`) and generation
///   (`carry_latents[0..L]`) follow the identical per-level shift rule across chunk and
///   meta-context boundaries for arbitrary `L >= 1`.
/// - **Arbitrary prompt remainder support (H1)**: one-time hierarchical prefill encodes every
///   completed lower-level chunk in `prompt_tokens` and preserves observed encoder latents into
///   both the active meta-context and the RecGen bottleneck summary.
/// - **Paper Eq. 1 recursive loss (H2)**: chunk-level position-averaged cosine distance summed
///   over chunks `g = 1..M_l` and levels `l`, preserving `M_l` relative weighting.
/// - **Autograd-free inference & separated memory accounting (H4)**: all inference states and
///   carry latents are detached; decode KV, prefill peak KV, and resident model bytes are tracked.
/// - **Real DI across all 5 Phase 2 extension axes (H5)**: boundary policy, chunker/converter,
///   sequence backbone/state, recursive loss, and latent updater are stored as trait objects.
pub struct CandlePhotonModel {
    config: PhotonConfig,
    dtype_spec: DTypeSpec,
    device_spec: DeviceSpec,
    device: Device,
    varmap: VarMap,
    enc_embedder: Embedding,
    encoder_levels: Vec<PhotonEncoderLevel>,
    decoder_levels: Vec<PhotonDecoderLevel>,
    dec_token_embedder: Embedding,
    lm_head: Linear,
    dec_to_base_rec_proj: Option<Linear>,
    recursive_loss_fn: Box<dyn RecursiveLossPort<Tensor>>,
    latent_updater: Box<dyn LatentUpdaterPort<Tensor>>,
    default_generation_mode: GenerationMode,
    optimizer: Option<(AdamWConfig, AdamW)>,
}

impl CandlePhotonModel {
    pub fn new(
        config: PhotonConfig,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
        seed: u64,
    ) -> DomainResult<Self> {
        config.validate()?;
        let device = to_candle_device(device_spec)?;
        let dtype = to_candle_dtype(dtype_spec);
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(seed);

        let enc_emb_w = normal_var(
            &varmap,
            "enc_embedder.weight",
            (config.vocab_size, config.base_embed_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let enc_embedder = Embedding::new(enc_emb_w, config.base_embed_dim);

        let num_levels = config.levels.len();
        let mut encoder_levels = Vec::with_capacity(num_levels);
        let mut decoder_levels = Vec::with_capacity(num_levels);

        let enc_max_seq = config.encoder_max_seq_len()?;
        for (idx, level_cfg) in config.levels.iter().enumerate() {
            let level_no = idx + 1;
            let in_dim = if idx == 0 {
                config.base_embed_dim
            } else {
                config.levels[idx - 1].hidden_dim
            };

            let boundary_policy: Box<dyn BoundaryPolicyPort<Tensor>> = Box::new(FixedChunkPolicy {
                chunk_length: level_cfg.chunk_length,
            });
            let chunker: Box<dyn ContextChunkerPort<Tensor>> = Box::new(CandleContextChunker::new(
                &varmap,
                &format!("encoder.level_{level_no}.chunker"),
                level_cfg.chunker_kind,
                level_cfg.chunk_length,
                in_dim,
                level_cfg.hidden_dim,
                dtype,
                &device,
                &mut rng,
            )?);

            let enc_block_cfg = LlamaBlockConfig::from_photon_level(
                level_cfg,
                level_cfg.encoder_num_layers,
                config.rms_norm_eps,
                config.rope_theta,
                enc_max_seq,
            );
            let encoder: Box<dyn SequenceBackbonePort<Tensor>> = Box::new(LlamaStack::new(
                &varmap,
                &format!("encoder.level_{level_no}.context_encoder"),
                &enc_block_cfg,
                dtype,
                &device,
                &mut rng,
            )?);
            let enc_norm = RmsNorm::new(
                &varmap,
                &format!("encoder.level_{level_no}.norm.weight"),
                level_cfg.hidden_dim,
                config.rms_norm_eps,
                dtype,
                &device,
            )?;

            encoder_levels.push(PhotonEncoderLevel {
                level_cfg: level_cfg.clone(),
                boundary_mode: BoundBoundaryMode::FixedUniform {
                    chunk_length: level_cfg.chunk_length,
                },
                boundary_policy,
                chunker,
                encoder,
                final_norm: enc_norm,
            });

            // Resolve decoder dimensions from validated domain config (supports independent Phase 2 decoders).
            let dec_geom = config.resolve_decoder_geometry(idx)?;
            let converter: Box<dyn ContextConverterPort<Tensor>> =
                Box::new(CandleContextConverter::new(
                    &varmap,
                    &format!("decoder.level_{level_no}.converter"),
                    level_cfg.hidden_dim,
                    dec_geom.out_dim,
                    level_cfg.converter_prefix_len,
                    dtype,
                    &device,
                    &mut rng,
                )?);

            let dec_max_seq = level_cfg.local_attention_span() + 1;
            let dec_block_cfg = LlamaBlockConfig {
                hidden_dim: dec_geom.out_dim,
                intermediate_dim: dec_geom.intermediate_dim,
                num_layers: dec_geom.num_layers,
                num_attention_heads: dec_geom.num_attention_heads,
                num_kv_heads: dec_geom.num_kv_heads,
                rms_norm_eps: config.rms_norm_eps,
                rope_theta: config.rope_theta,
                max_seq_len: dec_max_seq,
            };
            let decoder: Box<dyn SequenceBackbonePort<Tensor>> = Box::new(LlamaStack::new(
                &varmap,
                &format!("decoder.level_{level_no}.context_decoder"),
                &dec_block_cfg,
                dtype,
                &device,
                &mut rng,
            )?);
            let dec_norm = RmsNorm::new(
                &varmap,
                &format!("decoder.level_{level_no}.norm.weight"),
                dec_geom.out_dim,
                config.rms_norm_eps,
                dtype,
                &device,
            )?;

            decoder_levels.push(PhotonDecoderLevel {
                level_cfg: level_cfg.clone(),
                out_dim: dec_geom.out_dim,
                max_local_seq_len: dec_max_seq,
                converter,
                decoder,
                final_norm: dec_norm,
            });
        }

        let dec_emb_w = normal_var(
            &varmap,
            "dec_token_embedder.weight",
            (config.vocab_size, config.decoder_token_embed_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let dec_token_embedder = Embedding::new(dec_emb_w, config.decoder_token_embed_dim);

        let lm_head_w = normal_var(
            &varmap,
            "lm_head.weight",
            (config.vocab_size, config.decoder_token_embed_dim),
            0.02_f32,
            dtype,
            &device,
            &mut rng,
        )?;
        let lm_head = Linear::new(lm_head_w, None);

        let dec_to_base_rec_proj = if config.include_token_level_recursive_loss
            && config.decoder_token_embed_dim != config.base_embed_dim
        {
            let w = normal_var(
                &varmap,
                "dec_to_base_rec_proj.weight",
                (config.base_embed_dim, config.decoder_token_embed_dim),
                0.02_f32,
                dtype,
                &device,
                &mut rng,
            )?;
            Some(Linear::new(w, None))
        } else {
            None
        };

        let recursive_loss_fn: Box<dyn RecursiveLossPort<Tensor>> =
            Box::new(CandleRecursiveLoss::new(config.recursive_loss_kind));
        let latent_updater: Box<dyn LatentUpdaterPort<Tensor>> = Box::new(StandardLatentUpdater);

        Ok(Self {
            config,
            dtype_spec,
            device_spec,
            device,
            varmap,
            enc_embedder,
            encoder_levels,
            decoder_levels,
            dec_token_embedder,
            lm_head,
            dec_to_base_rec_proj,
            recursive_loss_fn,
            latent_updater,
            default_generation_mode: GenerationMode::RecGen,
            optimizer: None,
        })
    }

    fn bound_boundary_modes(&self) -> Vec<BoundBoundaryMode> {
        self.encoder_levels
            .iter()
            .map(|lvl| lvl.boundary_mode.clone())
            .collect()
    }

    fn validate_checkpoint_boundary_modes(
        &self,
        ckpt_cfg: &PhotonCheckpointConfig,
        allow_legacy_fixed: bool,
    ) -> DomainResult<()> {
        let saved_modes = if allow_legacy_fixed {
            ckpt_cfg.expected_boundary_modes_allow_legacy_fixed()?
        } else {
            ckpt_cfg.expected_boundary_modes_strict()?
        };
        let active_modes = self.bound_boundary_modes();
        if saved_modes != active_modes {
            return Err(DomainError::Checkpoint(format!(
                "checkpoint boundary rules ({saved_modes:?}) do not match active model boundary rules ({active_modes:?}); construct the model, inject matching BoundaryPolicyPort(s), and call load_checkpoint"
            )));
        }
        Ok(())
    }

    /// Loads a model from a portable checkpoint directory (single-generation `manifest.json` or
    /// legacy flat files with explicit `boundary_modes`), resolving the generation ONCE so config,
    /// boundary-rule metadata, and weights always come from the same published generation.
    ///
    /// Fails closed if `boundary_modes` metadata is absent; for verified pre-metadata standard
    /// fixed-chunking checkpoints, use `from_legacy_fixed_checkpoint` and re-save to migrate.
    pub fn from_checkpoint(
        dir: &Path,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
    ) -> DomainResult<Self> {
        let (ckpt_cfg, weights_path): (PhotonCheckpointConfig, _) =
            load_checkpoint_generation(dir)?;
        let mut model = Self::new(ckpt_cfg.config.clone(), dtype_spec, device_spec, 0)?;
        model.validate_checkpoint_boundary_modes(&ckpt_cfg, false)?;
        let target_dtype = to_candle_dtype(dtype_spec);
        load_varmap_atomic_cast(&model.varmap, &weights_path, target_dtype, &model.device)?;
        model.optimizer = None;
        Ok(model)
    }

    /// Explicit opt-in loader for legacy pre-metadata checkpoints verified by the caller to have
    /// been trained with standard fixed chunking (`FixedChunkPolicy { chunk_length: level.chunk_length }`).
    /// If the checkpoint already contains `boundary_modes`, they are still validated strictly.
    pub fn from_legacy_fixed_checkpoint(
        dir: &Path,
        dtype_spec: DTypeSpec,
        device_spec: DeviceSpec,
    ) -> DomainResult<Self> {
        let (ckpt_cfg, weights_path): (PhotonCheckpointConfig, _) =
            load_checkpoint_generation(dir)?;
        let mut model = Self::new(ckpt_cfg.config.clone(), dtype_spec, device_spec, 0)?;
        model.validate_checkpoint_boundary_modes(&ckpt_cfg, true)?;
        let target_dtype = to_candle_dtype(dtype_spec);
        load_varmap_atomic_cast(&model.varmap, &weights_path, target_dtype, &model.device)?;
        model.optimizer = None;
        Ok(model)
    }

    /// Explicit opt-in in-place weight loader for verified legacy pre-metadata standard fixed-chunking
    /// checkpoints. Call `save_checkpoint` afterward to migrate the checkpoint to the self-describing format.
    pub fn load_legacy_fixed_checkpoint(&mut self, dir: &Path) -> DomainResult<()> {
        let (ckpt_cfg, weights_path): (PhotonCheckpointConfig, _) =
            load_checkpoint_generation(dir)?;
        self.validate_checkpoint_boundary_modes(&ckpt_cfg, true)?;
        let target_dtype = to_candle_dtype(self.dtype_spec);
        load_varmap_atomic_cast(&self.varmap, &weights_path, target_dtype, &self.device)?;
        self.optimizer = None;
        Ok(())
    }

    // ------------------------------------------------------------------------
    // Phase 2 Dependency Injection Hooks (H5) with Atomic VarMap + Optimizer Sync
    // ------------------------------------------------------------------------

    fn replace_varmap_namespace(
        &mut self,
        prefix: &str,
        new_vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        let mut guard = self
            .varmap
            .data()
            .lock()
            .map_err(|e| DomainError::Backend(format!("failed to lock VarMap mutex: {e}")))?;

        // Validate ALL new variable names BEFORE mutating `guard` or resetting `self.optimizer`
        // so any registration error leaves the active model, VarMap, and optimizer bit-for-bit intact.
        let mut staged: Vec<(String, Var)> = Vec::with_capacity(new_vars.len());
        let mut seen: HashSet<String> = HashSet::with_capacity(new_vars.len());
        for (name, var) in new_vars {
            if name.is_empty() {
                return Err(DomainError::InvalidInput(
                    "injected component parameter name must not be empty".into(),
                ));
            }
            let full_name = if name.starts_with(prefix) {
                name
            } else {
                format!("{prefix}{name}")
            };
            if full_name == prefix {
                return Err(DomainError::InvalidInput(format!(
                    "injected component parameter name '{full_name}' must have a non-empty suffix after '{prefix}'"
                )));
            }
            if !seen.insert(full_name.clone()) {
                return Err(DomainError::InvalidInput(format!(
                    "duplicate parameter name '{full_name}' when registering injected component"
                )));
            }
            staged.push((full_name, var));
        }

        // All validation passed -> commit atomically without any fallible step left.
        guard.retain(|k, _| !k.starts_with(prefix));
        for (full_name, var) in staged {
            guard.insert(full_name, var);
        }
        drop(guard);
        // Reset optimizer so subsequent `train_step` binds exactly to the active VarMap variables.
        self.optimizer = None;
        Ok(())
    }

    /// Swaps the `BoundaryPolicyPort` for 0-based level `level_idx` (pruning old custom boundary vars).
    pub fn set_boundary_policy(
        &mut self,
        level_idx: usize,
        policy: Box<dyn BoundaryPolicyPort<Tensor>>,
    ) -> DomainResult<()> {
        self.set_boundary_policy_with_vars(level_idx, policy, Vec::new())
    }

    /// Swaps a parameterized `BoundaryPolicyPort` and registers its `Var`s into `VarMap` / checkpoint.
    ///
    /// Note: discrete `bool` boundary outputs from `should_close_chunk_causal` do not carry autograd
    /// gradients during Phase 1 `train_step`; `vars` are persisted in checkpoints and accounted for
    /// in `actual_resident_model_bytes()` (and excluded from lower-level `RecGen` decode bytes).
    pub fn set_boundary_policy_with_vars(
        &mut self,
        level_idx: usize,
        policy: Box<dyn BoundaryPolicyPort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        if level_idx >= self.encoder_levels.len() {
            return Err(DomainError::InvalidInput(format!(
                "invalid level_idx {level_idx}"
            )));
        }
        // Freeze fixed-vs-dynamic semantics and fixed chunk_length ONCE at binding time so
        // interior mutability inside `policy` can never change boundary rules between training,
        // streaming inference, and checkpoint persistence.
        let bound_mode = if policy.is_fixed_uniform() {
            let chunk_length = policy.nominal_chunk_length();
            if chunk_length == 0 {
                return Err(DomainError::InvalidChunkPartition(format!(
                    "fixed uniform boundary policy at level {} must have nominal_chunk_length >= 1",
                    level_idx + 1
                )));
            }
            BoundBoundaryMode::FixedUniform { chunk_length }
        } else {
            let descriptor = policy.policy_descriptor();
            descriptor.validate()?;
            BoundBoundaryMode::DynamicCausal { descriptor }
        };
        let prefix = format!("encoder.level_{}.boundary.", level_idx + 1);
        self.replace_varmap_namespace(&prefix, vars)?;
        self.encoder_levels[level_idx].boundary_mode = bound_mode;
        self.encoder_levels[level_idx].boundary_policy = policy;
        Ok(())
    }

    /// Swaps the encoder `SequenceBackbonePort` for 0-based level `level_idx` (e.g., MLA / SSM).
    pub fn set_encoder_backbone(
        &mut self,
        level_idx: usize,
        backbone: Box<dyn SequenceBackbonePort<Tensor>>,
    ) -> DomainResult<()> {
        self.set_encoder_backbone_with_vars(level_idx, backbone, Vec::new())
    }

    /// Swaps a trainable encoder `SequenceBackbonePort`, removing replaced backbone vars from `VarMap`
    /// and registering `vars` so `train_step`, `parameter_count`, and checkpoints stay in sync.
    pub fn set_encoder_backbone_with_vars(
        &mut self,
        level_idx: usize,
        backbone: Box<dyn SequenceBackbonePort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        if level_idx >= self.encoder_levels.len() {
            return Err(DomainError::InvalidInput(format!(
                "invalid level_idx {level_idx}"
            )));
        }
        let prefix = format!("encoder.level_{}.context_encoder.", level_idx + 1);
        self.replace_varmap_namespace(&prefix, vars)?;
        self.encoder_levels[level_idx].encoder = backbone;
        Ok(())
    }

    /// Swaps the decoder `SequenceBackbonePort` for 0-based level `level_idx`.
    pub fn set_decoder_backbone(
        &mut self,
        level_idx: usize,
        backbone: Box<dyn SequenceBackbonePort<Tensor>>,
    ) -> DomainResult<()> {
        self.set_decoder_backbone_with_vars(level_idx, backbone, Vec::new())
    }

    /// Swaps a trainable decoder `SequenceBackbonePort` with full `VarMap` / optimizer / checkpoint sync.
    pub fn set_decoder_backbone_with_vars(
        &mut self,
        level_idx: usize,
        backbone: Box<dyn SequenceBackbonePort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        if level_idx >= self.decoder_levels.len() {
            return Err(DomainError::InvalidInput(format!(
                "invalid level_idx {level_idx}"
            )));
        }
        let prefix = format!("decoder.level_{}.context_decoder.", level_idx + 1);
        self.replace_varmap_namespace(&prefix, vars)?;
        self.decoder_levels[level_idx].decoder = backbone;
        Ok(())
    }

    /// Swaps the `ContextChunkerPort` for 0-based level `level_idx`.
    pub fn set_chunker(
        &mut self,
        level_idx: usize,
        chunker: Box<dyn ContextChunkerPort<Tensor>>,
    ) -> DomainResult<()> {
        self.set_chunker_with_vars(level_idx, chunker, Vec::new())
    }

    /// Swaps a trainable `ContextChunkerPort` with full `VarMap` / optimizer / checkpoint sync.
    pub fn set_chunker_with_vars(
        &mut self,
        level_idx: usize,
        chunker: Box<dyn ContextChunkerPort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        if level_idx >= self.encoder_levels.len() {
            return Err(DomainError::InvalidInput(format!(
                "invalid level_idx {level_idx}"
            )));
        }
        let prefix = format!("encoder.level_{}.chunker.", level_idx + 1);
        self.replace_varmap_namespace(&prefix, vars)?;
        self.encoder_levels[level_idx].chunker = chunker;
        Ok(())
    }

    /// Swaps the `ContextConverterPort` for 0-based level `level_idx`.
    pub fn set_converter(
        &mut self,
        level_idx: usize,
        converter: Box<dyn ContextConverterPort<Tensor>>,
    ) -> DomainResult<()> {
        self.set_converter_with_vars(level_idx, converter, Vec::new())
    }

    /// Swaps a trainable `ContextConverterPort` with full `VarMap` / optimizer / checkpoint sync.
    pub fn set_converter_with_vars(
        &mut self,
        level_idx: usize,
        converter: Box<dyn ContextConverterPort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        if level_idx >= self.decoder_levels.len() {
            return Err(DomainError::InvalidInput(format!(
                "invalid level_idx {level_idx}"
            )));
        }
        let prefix = format!("decoder.level_{}.converter.", level_idx + 1);
        self.replace_varmap_namespace(&prefix, vars)?;
        self.decoder_levels[level_idx].converter = converter;
        Ok(())
    }

    /// Swaps the inference-time `LatentUpdaterPort` (e.g., stochastic/residual RecGen updater).
    ///
    /// Note: `LatentUpdaterPort` runs strictly on detached streaming inference states inside
    /// `advance_top_level` and has no autograd gradient path in `train_step`, so it does not
    /// register trainable variables into `VarMap` / `AdamW`.
    pub fn set_latent_updater(&mut self, updater: Box<dyn LatentUpdaterPort<Tensor>>) {
        self.latent_updater = updater;
    }

    /// Swaps the `RecursiveLossPort` (e.g., InfoNCE / KL / custom metric).
    pub fn set_recursive_loss(&mut self, loss_fn: Box<dyn RecursiveLossPort<Tensor>>) {
        let _ = self.set_recursive_loss_with_vars(loss_fn, Vec::new());
    }

    /// Swaps a trainable `RecursiveLossPort` with full `VarMap` / optimizer / checkpoint sync.
    pub fn set_recursive_loss_with_vars(
        &mut self,
        loss_fn: Box<dyn RecursiveLossPort<Tensor>>,
        vars: Vec<(String, Var)>,
    ) -> DomainResult<()> {
        self.replace_varmap_namespace("custom.recursive_loss.", vars)?;
        self.recursive_loss_fn = loss_fn;
        Ok(())
    }

    pub fn config(&self) -> &PhotonConfig {
        &self.config
    }

    pub fn dtype_spec(&self) -> DTypeSpec {
        self.dtype_spec
    }

    pub fn device_spec(&self) -> DeviceSpec {
        self.device_spec
    }

    pub fn set_default_generation_mode(&mut self, mode: GenerationMode) {
        self.default_generation_mode = mode;
    }

    pub fn default_generation_mode(&self) -> GenerationMode {
        self.default_generation_mode
    }

    pub fn parameter_count(&self) -> usize {
        self.varmap
            .all_vars()
            .iter()
            .map(|v| v.as_tensor().elem_count())
            .sum()
    }

    /// Returns the actual parameter bytes currently owned/allocated in this model's `VarMap`.
    pub fn actual_resident_model_bytes(&self) -> usize {
        varmap_bytes(&self.varmap)
    }

    /// Returns the parameter bytes required during decoding under `mode` (H4).
    ///
    /// Computed directly from `self.varmap` so training-only parameters (`dec_to_base_rec_proj.*`,
    /// `custom.recursive_loss.*`) and, under `RecGen`, prefill-only encoder parameters
    /// (`enc_embedder.*` and all `encoder.level_{k}.*` for lower levels `1 <= k < L`, including
    /// any DI boundary/chunker/backbone variables) are excluded from decode requirements while
    /// `actual_resident_model_bytes()` continues to report all allocations held in `self.varmap`.
    pub fn decode_required_model_bytes(&self, mode: GenerationMode) -> usize {
        let num_levels = self.encoder_levels.len();
        let Ok(guard) = self.varmap.data().lock() else {
            return 0;
        };
        guard
            .iter()
            .filter(|(name, _)| {
                if name.starts_with("dec_to_base_rec_proj.")
                    || name.starts_with("custom.recursive_loss.")
                {
                    return false;
                }
                if mode == GenerationMode::RecGen {
                    if name.starts_with("enc_embedder.") {
                        return false;
                    }
                    for lower_level_no in 1..num_levels {
                        let prefix = format!("encoder.level_{lower_level_no}.");
                        if name.starts_with(&prefix) {
                            return false;
                        }
                    }
                }
                true
            })
            .map(|(_, var)| tensor_bytes(var.as_tensor()))
            .sum()
    }

    /// Hybrid latent observation API: runs a forward pass and returns per-level recursive
    /// dissimilarity plus flattened bottleneck encoder/decoder latent states.
    pub fn inspect_latent_consistency(
        &self,
        token_ids: &[u32],
    ) -> DomainResult<LatentConsistencySummary> {
        validate_model_prompt(
            token_ids,
            self.config.vocab_size,
            self.config.max_seq_len,
            0,
        )?;
        let tokens = Tensor::from_slice(token_ids, (1, token_ids.len()), &self.device)
            .map_err(map_candle_err)?;
        let out = self.forward_pass(&tokens)?;
        let total_recursive_loss = match &out.recursive_loss {
            Some(t) => t
                .detach()
                .to_dtype(DType::F32)
                .and_then(|x| x.to_scalar::<f32>())
                .map_err(map_candle_err)? as f64,
            None => 0.0,
        };
        let num_levels = self.config.num_levels();
        let bottleneck_idx = num_levels.saturating_sub(1);
        let bottleneck_enc = out.enc_states[bottleneck_idx]
            .detach()
            .to_dtype(DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(map_candle_err)?;
        let bottleneck_dec = match out.bottleneck_hat {
            Some(hat) => hat
                .detach()
                .to_dtype(DType::F32)
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(map_candle_err)?,
            None => Vec::new(),
        };

        Ok(LatentConsistencySummary {
            per_level_dissimilarity: out.per_level_rec_losses,
            total_recursive_loss,
            recursive_loss_levels: out.recursive_loss_levels,
            bottleneck_encoder_states: bottleneck_enc,
            bottleneck_decoder_states: bottleneck_dec,
        })
    }

    /// Public helper exposing full teacher-forced / rollout logits `[B, T, V]` for exact verification.
    pub fn forward_logits(&self, tokens: &Tensor) -> DomainResult<Tensor> {
        Ok(self.forward_pass(tokens)?.logits)
    }

    /// Partitions `states` (`[B, T, D]`) using the level's binding-time frozen `boundary_mode`
    /// while enforcing BOTH canonical ordering and strict prefix-causality by construction:
    /// - Under `BoundBoundaryMode::FixedUniform { chunk_length }`, the model ITSELF generates
    ///   canonical `ChunkPartition::fixed(total_len, chunk_length)` without re-querying `policy`
    ///   (so interior mutability inside `on_fixed_partition` cannot shift fixed chunk lengths).
    /// - Under `BoundBoundaryMode::DynamicCausal`, at each candidate split `pos` (`1 <= pos < T`),
    ///   the model materializes a freshly allocated, detached, contiguous prefix buffer
    ///   (`states.detach().narrow(1, 0, pos).force_contiguous()`) containing ONLY `states[:, 0..pos, :]`
    ///   — zero shared backing storage with future positions `pos..`.
    fn partition_level_states(
        boundary_mode: &BoundBoundaryMode,
        policy: &dyn BoundaryPolicyPort<Tensor>,
        states: &Tensor,
    ) -> DomainResult<ChunkPartition> {
        let total_len = states.dim(1).map_err(map_candle_err)?;
        if total_len == 0 {
            return Err(DomainError::InvalidChunkPartition(
                "cannot partition empty sequence".into(),
            ));
        }
        if let BoundBoundaryMode::FixedUniform { chunk_length } = *boundary_mode {
            policy.on_fixed_partition(total_len, chunk_length);
            return ChunkPartition::fixed(total_len, chunk_length);
        }
        let detached = states.detach();
        let mut chunks = Vec::new();
        let mut chunk_start = 0usize;
        for pos in 1..total_len {
            // `force_contiguous()` allocates a fresh exact-sized storage of `B * pos * D` elements
            // with `start_offset = 0` and no autograd `op` link, so even `storage_and_layout()`
            // cannot observe any value at positions `>= pos`.
            let prefix = detached
                .narrow(1, 0, pos)
                .and_then(|t| t.force_contiguous())
                .map_err(map_candle_err)?;
            if policy.should_close_chunk_causal(&prefix, chunk_start, pos)? {
                chunks.push(ChunkRange {
                    start: chunk_start,
                    end: pos,
                });
                chunk_start = pos;
            }
        }
        chunks.push(ChunkRange {
            start: chunk_start,
            end: total_len,
        });
        ChunkPartition::new(total_len, chunks)
    }

    /// Full hierarchical forward pass supporting both `TeacherForced` and `AutoregressiveRollout`,
    /// preserving strict causal boundaries for both uniform fixed chunks and arbitrary variable-length
    /// prefix-causal `ChunkPartition`s (Phase 2 dynamic chunking).
    fn forward_pass(&self, tokens: &Tensor) -> DomainResult<ForwardPassOutput> {
        let (batch, seq_len) = tokens.dims2().map_err(map_candle_err)?;
        if seq_len == 0 {
            return Err(DomainError::InvalidInput(
                "sequence length must be >= 1".into(),
            ));
        }
        if seq_len > self.config.max_seq_len {
            return Err(DomainError::InvalidParameter {
                name: "seq_len",
                reason: format!(
                    "seq_len ({seq_len}) exceeds configured max_seq_len ({})",
                    self.config.max_seq_len
                ),
            });
        }
        let num_levels = self.config.num_levels();

        // 1. Bottom-up Hierarchical Encoder: X^(0) -> X^(1) -> ... -> X^(L)
        //    Store the exact `ChunkPartition` produced at every level so the top-down decoder
        //    and Eq. 1 recursive loss strictly respect variable-length chunk boundaries (no leakage).
        let x0 = self.enc_embedder.forward(tokens).map_err(map_candle_err)?;
        let mut enc_states = Vec::with_capacity(num_levels + 1);
        let mut partitions = Vec::with_capacity(num_levels);
        enc_states.push(x0);

        for enc_level in &self.encoder_levels {
            let prev = enc_states.last().expect("enc_states is non-empty");
            let partition = Self::partition_level_states(
                &enc_level.boundary_mode,
                enc_level.boundary_policy.as_ref(),
                prev,
            )?;
            let chunked = enc_level.chunker.chunk(prev, &partition)?;
            let contextualized = enc_level.encoder.forward_full(&chunked)?;
            let normed = enc_level.final_norm.forward(&contextualized)?;
            partitions.push(partition);
            enc_states.push(normed);
        }

        // 2. Top-down Hierarchical Decoder: X_hat^(L) -> ... -> X_hat^(0)
        let mut upper = enc_states[num_levels].clone();
        let mut rec_loss_terms: Vec<Tensor> = Vec::new();
        let mut per_level_rec_losses: Vec<(usize, f64)> = Vec::new();
        let mut recursive_loss_levels: Vec<usize> = Vec::new();
        let mut bottleneck_hat: Option<Tensor> = None;
        let mut final_hat_x0: Option<Tensor> = None;

        for idx in (0..num_levels).rev() {
            let level_no = idx + 1;
            let dec = &self.decoder_levels[idx];
            let part = &partitions[idx];
            let c_l = dec.level_cfg.chunk_length;
            let r_l = dec.converter.prefix_len();
            let out_dim = dec.out_dim;

            let prefixes = dec.converter.build_shifted_prefixes(&upper)?; // [B, M_l, R_l, out_dim]
            let m_l = prefixes.dim(1).map_err(map_candle_err)?;
            if m_l != part.num_chunks() {
                return Err(DomainError::InvalidChunkPartition(format!(
                    "level {level_no} prefix chunk count ({m_l}) != encoder partition chunk count ({})",
                    part.num_chunks()
                )));
            }

            if idx >= 1 {
                // Intermediate latent level l >= 2 reconstructing X_hat^(l-1)
                let hat_lower = if part.is_uniform_with(c_l) {
                    match self.config.training_decode_mode {
                        TrainingDecodeMode::TeacherForced => {
                            let target_chunks = enc_states[idx]
                                .reshape((batch, m_l, c_l, out_dim))
                                .map_err(map_candle_err)?;
                            let local_in = if c_l > 1 {
                                let teacher_prefix = target_chunks
                                    .narrow(2, 0, c_l - 1)
                                    .map_err(map_candle_err)?;
                                Tensor::cat(&[&prefixes, &teacher_prefix], 2)
                                    .map_err(map_candle_err)?
                            } else {
                                prefixes
                            };
                            let flat_in = local_in
                                .reshape((batch * m_l, r_l + c_l - 1, out_dim))
                                .map_err(map_candle_err)?;
                            let flat_out = dec.decoder.forward_full(&flat_in)?;
                            let pred = flat_out
                                .narrow(1, r_l - 1, c_l)
                                .and_then(|t| t.contiguous())
                                .map_err(map_candle_err)?;
                            dec.final_norm
                                .forward(&pred)?
                                .reshape((batch, m_l * c_l, out_dim))
                                .map_err(map_candle_err)?
                        }
                        TrainingDecodeMode::AutoregressiveRollout => {
                            // Differentiable within-chunk rollout (`detach_on_update = false`).
                            let mut local_state = dec.decoder.new_state(false);
                            let flat_pref = prefixes
                                .reshape((batch * m_l, r_l, out_dim))
                                .map_err(map_candle_err)?;
                            let pref_out = dec.decoder.prefill(&flat_pref, local_state.as_mut())?;
                            let mut step_vec = dec.final_norm.forward(
                                &pref_out.narrow(1, r_l - 1, 1).map_err(map_candle_err)?,
                            )?;
                            let mut steps = Vec::with_capacity(c_l);
                            steps.push(step_vec.clone());
                            for _ in 1..c_l {
                                let next_raw = dec.decoder.step(&step_vec, local_state.as_mut())?;
                                step_vec = dec.final_norm.forward(&next_raw)?;
                                steps.push(step_vec.clone());
                            }
                            let step_refs: Vec<&Tensor> = steps.iter().collect();
                            Tensor::cat(&step_refs, 1)
                                .and_then(|t| t.reshape((batch, m_l * c_l, out_dim)))
                                .map_err(map_candle_err)?
                        }
                    }
                } else {
                    // Variable-length partition path: decode each chunk strictly within its own range
                    // `[range.start, range.end)` so no position ever sees an encoder latent that pooled it.
                    let mut decoded_chunks = Vec::with_capacity(m_l);
                    for (g, range) in part.chunks.iter().enumerate() {
                        let len_g = range.len();
                        let required_span = r_l + len_g - 1;
                        if required_span > dec.max_local_seq_len {
                            return Err(DomainError::InvalidChunkPartition(format!(
                                "level {level_no} chunk {g} local span ({required_span}) exceeds decoder max_local_seq_len ({})",
                                dec.max_local_seq_len
                            )));
                        }
                        let chunk_pref = prefixes
                            .narrow(1, g, 1)
                            .and_then(|t| t.squeeze(1))
                            .map_err(map_candle_err)?; // [B, R_l, out_dim]
                        let chunk_hat = match self.config.training_decode_mode {
                            TrainingDecodeMode::TeacherForced => {
                                let local_in = if len_g > 1 {
                                    let teacher = enc_states[idx]
                                        .narrow(1, range.start, len_g - 1)
                                        .map_err(map_candle_err)?;
                                    Tensor::cat(&[&chunk_pref, &teacher], 1)
                                        .map_err(map_candle_err)?
                                } else {
                                    chunk_pref
                                };
                                let raw_out = dec.decoder.forward_full(&local_in)?;
                                let pred = raw_out
                                    .narrow(1, r_l - 1, len_g)
                                    .and_then(|t| t.contiguous())
                                    .map_err(map_candle_err)?;
                                dec.final_norm.forward(&pred)?
                            }
                            TrainingDecodeMode::AutoregressiveRollout => {
                                let mut local_state = dec.decoder.new_state(false);
                                let pref_out =
                                    dec.decoder.prefill(&chunk_pref, local_state.as_mut())?;
                                let mut step_vec = dec.final_norm.forward(
                                    &pref_out.narrow(1, r_l - 1, 1).map_err(map_candle_err)?,
                                )?;
                                let mut steps = Vec::with_capacity(len_g);
                                steps.push(step_vec.clone());
                                for _ in 1..len_g {
                                    let next_raw =
                                        dec.decoder.step(&step_vec, local_state.as_mut())?;
                                    step_vec = dec.final_norm.forward(&next_raw)?;
                                    steps.push(step_vec.clone());
                                }
                                let step_refs: Vec<&Tensor> = steps.iter().collect();
                                Tensor::cat(&step_refs, 1).map_err(map_candle_err)?
                            }
                        };
                        decoded_chunks.push(chunk_hat);
                    }
                    let refs: Vec<&Tensor> = decoded_chunks.iter().collect();
                    Tensor::cat(&refs, 1).map_err(map_candle_err)?
                };

                let r_loss = self.recursive_loss_fn.compute_partitioned(
                    &hat_lower,
                    &enc_states[idx],
                    part,
                    self.config.recursive_loss_stop_grad_encoder,
                    self.config.recursive_loss_reduction,
                    seq_len,
                )?;
                let r_val = r_loss
                    .detach()
                    .to_dtype(DType::F32)
                    .and_then(|t| t.to_scalar::<f32>())
                    .map_err(map_candle_err)? as f64;
                per_level_rec_losses.push((level_no, r_val));
                recursive_loss_levels.push(level_no);
                rec_loss_terms.push(r_loss);

                if idx == num_levels - 1 {
                    bottleneck_hat = Some(hat_lower.clone());
                }
                upper = hat_lower;
            } else {
                // Bottom token-level decoder l = 1 producing X_hat^(0)
                let tok_emb_all = self
                    .dec_token_embedder
                    .forward(tokens)
                    .map_err(map_candle_err)?;
                let hat_x0 = if part.is_uniform_with(c_l) {
                    let tok_emb = tok_emb_all
                        .reshape((batch, m_l, c_l, out_dim))
                        .map_err(map_candle_err)?;
                    let local_in = if c_l > 1 {
                        let teacher_tok = tok_emb.narrow(2, 0, c_l - 1).map_err(map_candle_err)?;
                        Tensor::cat(&[&prefixes, &teacher_tok], 2).map_err(map_candle_err)?
                    } else {
                        prefixes
                    };
                    let flat_in = local_in
                        .reshape((batch * m_l, r_l + c_l - 1, out_dim))
                        .map_err(map_candle_err)?;
                    let flat_out = dec.decoder.forward_full(&flat_in)?;
                    let pred = flat_out
                        .narrow(1, r_l - 1, c_l)
                        .and_then(|t| t.contiguous())
                        .map_err(map_candle_err)?;
                    dec.final_norm
                        .forward(&pred)?
                        .reshape((batch, seq_len, out_dim))
                        .map_err(map_candle_err)?
                } else {
                    // Variable-length token partition: each chunk `[range.start, range.end)` uses
                    // ONLY the shifted prefix from chunk `g - 1` (strictly `< range.start`) and
                    // preceding tokens within `[range.start, pos)` — guaranteeing strict causality!
                    let mut decoded_chunks = Vec::with_capacity(m_l);
                    for (g, range) in part.chunks.iter().enumerate() {
                        let len_g = range.len();
                        let required_span = r_l + len_g - 1;
                        if required_span > dec.max_local_seq_len {
                            return Err(DomainError::InvalidChunkPartition(format!(
                                "level 1 chunk {g} local span ({required_span}) exceeds decoder max_local_seq_len ({})",
                                dec.max_local_seq_len
                            )));
                        }
                        let chunk_pref = prefixes
                            .narrow(1, g, 1)
                            .and_then(|t| t.squeeze(1))
                            .map_err(map_candle_err)?;
                        let local_in = if len_g > 1 {
                            let teacher_tok = tok_emb_all
                                .narrow(1, range.start, len_g - 1)
                                .map_err(map_candle_err)?;
                            Tensor::cat(&[&chunk_pref, &teacher_tok], 1).map_err(map_candle_err)?
                        } else {
                            chunk_pref
                        };
                        let raw_out = dec.decoder.forward_full(&local_in)?;
                        let pred = raw_out
                            .narrow(1, r_l - 1, len_g)
                            .and_then(|t| t.contiguous())
                            .map_err(map_candle_err)?;
                        decoded_chunks.push(dec.final_norm.forward(&pred)?);
                    }
                    let refs: Vec<&Tensor> = decoded_chunks.iter().collect();
                    Tensor::cat(&refs, 1).map_err(map_candle_err)?
                };

                // H2: `include_token_level_recursive_loss` strictly controls level-1 inclusion
                // regardless of whether `out_dim == base_embed_dim` or projected.
                if self.config.include_token_level_recursive_loss {
                    let hat_for_rec = match &self.dec_to_base_rec_proj {
                        Some(proj) => linear_forward(proj, &hat_x0)?,
                        None => hat_x0.clone(),
                    };
                    let r_loss = self.recursive_loss_fn.compute_partitioned(
                        &hat_for_rec,
                        &enc_states[0],
                        part,
                        self.config.recursive_loss_stop_grad_encoder,
                        self.config.recursive_loss_reduction,
                        seq_len,
                    )?;
                    let r_val = r_loss
                        .detach()
                        .to_dtype(DType::F32)
                        .and_then(|t| t.to_scalar::<f32>())
                        .map_err(map_candle_err)? as f64;
                    per_level_rec_losses.push((1, r_val));
                    recursive_loss_levels.push(1);
                    rec_loss_terms.push(r_loss);
                }
                if num_levels == 1 {
                    bottleneck_hat = Some(hat_x0.clone());
                }
                final_hat_x0 = Some(hat_x0);
            }
        }

        let hat_x0 = final_hat_x0.expect("hierarchy has at least one level");
        let logits = linear_forward(&self.lm_head, &hat_x0)?;

        let recursive_loss = if rec_loss_terms.is_empty() {
            None
        } else {
            let mut acc = rec_loss_terms[0].clone();
            for term in rec_loss_terms.iter().skip(1) {
                acc = (&acc + term).map_err(map_candle_err)?;
            }
            Some(acc)
        };

        Ok(ForwardPassOutput {
            logits,
            recursive_loss,
            per_level_rec_losses,
            recursive_loss_levels,
            enc_states,
            bottleneck_hat,
        })
    }

    fn compute_loss_tensors(
        &self,
        batch_token_ids: &[Vec<u32>],
    ) -> DomainResult<(Tensor, LossBreakdown)> {
        validate_model_batch(batch_token_ids, self.config.vocab_size)?;
        let batch_size = batch_token_ids.len();
        let seq_len = batch_token_ids[0].len();
        let mut flat = Vec::with_capacity(batch_size * seq_len);
        for seq in batch_token_ids {
            flat.extend_from_slice(seq);
        }
        let tokens =
            Tensor::from_vec(flat, (batch_size, seq_len), &self.device).map_err(map_candle_err)?;
        let pass = self.forward_pass(&tokens)?;

        let pred_logits = pass
            .logits
            .narrow(1, 1, seq_len - 1)
            .map_err(map_candle_err)?;
        let targets = tokens.narrow(1, 1, seq_len - 1).map_err(map_candle_err)?;
        let token_loss = causal_cross_entropy(&pred_logits, &targets)?;
        let token_loss_val = token_loss
            .detach()
            .to_dtype(DType::F32)
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(map_candle_err)? as f64;

        let alpha = self.config.recursive_loss_weight;
        let (total_loss, rec_loss_val) = match &pass.recursive_loss {
            Some(r_loss) => {
                let r_val = r_loss
                    .detach()
                    .to_dtype(DType::F32)
                    .and_then(|t| t.to_scalar::<f32>())
                    .map_err(map_candle_err)? as f64;
                if alpha > 0.0 {
                    let scaled = (r_loss * alpha).map_err(map_candle_err)?;
                    (
                        (&token_loss + &scaled).map_err(map_candle_err)?,
                        Some(r_val),
                    )
                } else {
                    (token_loss.clone(), Some(r_val))
                }
            }
            None => (token_loss.clone(), None),
        };

        let total_loss_val = total_loss
            .detach()
            .to_dtype(DType::F32)
            .and_then(|t| t.to_scalar::<f32>())
            .map_err(map_candle_err)? as f64;

        Ok((
            total_loss,
            LossBreakdown {
                total_loss: total_loss_val,
                token_loss: token_loss_val,
                recursive_loss: rec_loss_val,
                recursive_loss_levels: pass.recursive_loss_levels,
            },
        ))
    }

    fn validate_generation_mode(&self, mode: GenerationMode) -> DomainResult<()> {
        // H3: Reject unsupported L=1 RecGen when decoder_token_embed_dim != base_embed_dim
        // consistently across `generate_with_mode`, `next_token_logits`, and `stream_eval_logits_from_start`.
        if mode == GenerationMode::RecGen
            && self.config.num_levels() == 1
            && self.config.decoder_token_embed_dim != self.config.base_embed_dim
        {
            return Err(DomainError::InvalidParameter {
                name: "generation_mode",
                reason: format!(
                    "RecGen with L=1 requires decoder_token_embed_dim ({}) == base_embed_dim ({}) so X_hat^(0) can feed C^(1); use HierGen or match dimensions",
                    self.config.decoder_token_embed_dim, self.config.base_embed_dim
                ),
            });
        }
        Ok(())
    }

    /// Validates that EVERY hierarchy level `0..L` (including the top level `L - 1`, even when
    /// `prompt_tokens.len() < C_1`) has a binding-time frozen `BoundBoundaryMode::FixedUniform`
    /// matching its configured `chunk_length` before running Phase 1 fixed-meta-context streaming.
    ///
    /// Because fixed uniform partitions are constructed canonically by the model itself from the
    /// frozen `boundary_mode` (never re-querying `policy`), training and streaming are guaranteed
    /// to use identical chunk partitions across all sequence lengths and calls.
    fn validate_streaming_boundary_policies(&self) -> DomainResult<()> {
        for (idx, enc_level) in self.encoder_levels.iter().enumerate() {
            let c_l = enc_level.level_cfg.chunk_length;
            let expected = BoundBoundaryMode::FixedUniform { chunk_length: c_l };
            if enc_level.boundary_mode != expected {
                return Err(DomainError::InvalidChunkPartition(format!(
                    "streaming inference requires bound FixedUniform {{ chunk_length: {c_l} }} at level {} (found {:?}); dynamic/mismatched policies are supported in forward_pass/train_step/eval_loss",
                    idx + 1,
                    enc_level.boundary_mode,
                )));
            }
        }
        Ok(())
    }

    /// Derives a deterministic per-position RNG strictly from `(base_seed, logical_token_pos)`
    /// so parallel bottom-level chunk decoding and sequential chunk-by-chunk decoding draw
    /// bit-for-bit identical stochastic samples (M1).
    fn position_rng(base_seed: u64, logical_token_pos: usize) -> DeterministicRng {
        let mut z =
            base_seed.wrapping_add((logical_token_pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        DeterministicRng::new(z ^ (z >> 31))
    }

    /// Decodes one meta-context (`B = C_<=L` tokens) top-down using the exact per-level causal shift
    /// `carry_latents[0..L]` (C1), honoring any already-encoded observed lower-level chunks from a
    /// partial prompt (`observed_lower_chunks`, H1), and batching independent bottom-level chunks
    /// in parallel once past any forced prompt prefix (M1).
    #[allow(clippy::too_many_arguments)]
    fn decode_meta_context(
        &self,
        carry_latents: &mut [Tensor],
        observed_lower_chunks: &[Option<Tensor>],
        forced_tokens: &[u32],
        remaining_new_tokens: usize,
        sampling: &SamplingConfig,
        meta_start_pos: usize,
        collect_logits: bool,
    ) -> DomainResult<MetaContextDecodeOutput> {
        let num_levels = self.config.num_levels();
        let mut peak_local_bytes = 0usize;
        let mut prefill_local_bytes = 0usize;
        let has_forced = !forced_tokens.is_empty();
        let mut bottleneck_hat: Option<Tensor> = None;

        // Top-level conditioning state for this meta-context is carry_latents[L - 1] (shape [1, 1, D_L]).
        let mut upper_stream = carry_latents[num_levels - 1].detach();

        // 1. Expand intermediate latent levels l = L down to l = 2 in parallel across chunks.
        //    At level idx (l = idx + 1 >= 2), `upper_stream` has shape [1, K, D_l] representing
        //    the conditioning latents ALREADY aligned to chunks 0..K of level l.
        for idx in (1..num_levels).rev() {
            let dec = &self.decoder_levels[idx];
            let c_l = dec.level_cfg.chunk_length;
            let r_l = dec.converter.prefix_len();
            let out_dim = dec.out_dim;

            let k_chunks = upper_stream.dim(1).map_err(map_candle_err)?;
            let prefixes = dec
                .converter
                .convert(&upper_stream)?
                .reshape((k_chunks, r_l, out_dim))
                .map_err(map_candle_err)?
                .detach();

            let obs_for_level = observed_lower_chunks.get(idx - 1).and_then(|o| o.as_ref());
            let obs_len = match obs_for_level {
                Some(obs) => obs.dim(1).map_err(map_candle_err)?,
                None => 0,
            };

            let mut local_state = dec.decoder.new_state(true);
            let init_bytes = local_state.memory_bytes();
            peak_local_bytes = peak_local_bytes.max(init_bytes);
            if has_forced {
                prefill_local_bytes = prefill_local_bytes.max(init_bytes);
            }
            let pref_out = dec
                .decoder
                .prefill(&prefixes, local_state.as_mut())?
                .detach();
            // Sample immediately after prefill so compressing / non-monotonic DI decoders never
            // miss a pre-compression local state peak!
            let pref_bytes = local_state.memory_bytes();
            peak_local_bytes = peak_local_bytes.max(pref_bytes);
            if has_forced {
                prefill_local_bytes = prefill_local_bytes.max(pref_bytes);
            }
            let mut step_vec = dec
                .final_norm
                .forward(&pref_out.narrow(1, r_l - 1, 1).map_err(map_candle_err)?)?
                .detach();

            // H1: Helper that substitutes observed prompt encoder states X^(idx) for any completed
            // lower-level chunks in this active partial meta-context BEFORE both emission and the
            // next autoregressive local-decoder step.
            let apply_observed = |vec_k1d: Tensor, step_idx: usize| -> DomainResult<Tensor> {
                let Some(obs) = obs_for_level else {
                    return Ok(vec_k1d);
                };
                if obs_len == 0 {
                    return Ok(vec_k1d);
                }
                let mut rows = Vec::with_capacity(k_chunks);
                let mut replaced_any = false;
                for k in 0..k_chunks {
                    let slot = k * c_l + step_idx;
                    if slot < obs_len {
                        // obs is [1, obs_len, out_dim] -> slice [1, 1, out_dim]
                        rows.push(obs.narrow(1, slot, 1).map_err(map_candle_err)?.detach());
                        replaced_any = true;
                    } else {
                        rows.push(vec_k1d.narrow(0, k, 1).map_err(map_candle_err)?.detach());
                    }
                }
                if !replaced_any {
                    return Ok(vec_k1d);
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::cat(&refs, 0).map_err(map_candle_err)
            };

            step_vec = apply_observed(step_vec, 0)?;
            let mut steps = Vec::with_capacity(c_l);
            steps.push(step_vec.clone());
            for step_idx in 1..c_l {
                let next_raw = dec.decoder.step(&step_vec, local_state.as_mut())?.detach();
                let step_bytes = local_state.memory_bytes();
                peak_local_bytes = peak_local_bytes.max(step_bytes);
                if has_forced {
                    prefill_local_bytes = prefill_local_bytes.max(step_bytes);
                }
                step_vec = dec.final_norm.forward(&next_raw)?.detach();
                step_vec = apply_observed(step_vec, step_idx)?;
                steps.push(step_vec.clone());
            }

            let step_refs: Vec<&Tensor> = steps.iter().collect();
            let expanded = Tensor::cat(&step_refs, 1)
                .and_then(|t| t.reshape((1, k_chunks * c_l, out_dim)))
                .map_err(map_candle_err)?
                .detach();

            if idx == num_levels - 1 {
                bottleneck_hat = Some(expanded.detach());
            }

            // C1: Apply the exact right-shift rule for lower level (idx - 1):
            //   cond[0] = carry_latents[idx - 1]
            //   cond[j] = expanded[j - 1]  for j = 1..M
            //   carry_latents[idx - 1] := expanded[M - 1]
            let lower_count = expanded.dim(1).map_err(map_candle_err)?;
            let prev_carry = carry_latents[idx - 1].detach();
            let shifted_for_lower = if lower_count == 1 {
                prev_carry
            } else {
                let head = expanded
                    .narrow(1, 0, lower_count - 1)
                    .map_err(map_candle_err)?;
                Tensor::cat(&[&prev_carry, &head], 1)
                    .map_err(map_candle_err)?
                    .detach()
            };
            carry_latents[idx - 1] = expanded
                .narrow(1, lower_count - 1, 1)
                .map_err(map_candle_err)?
                .detach();
            upper_stream = shifted_for_lower;
        }

        // 2. Decode token-level chunks at l = 1 (`upper_stream` has shape [1, num_l1_chunks, D_1]).
        //    Chunks overlapping `forced_tokens` execute sequentially to preserve prompt forcing;
        //    all remaining free-generation chunks execute in parallel across chunks (M1).
        let dec0 = &self.decoder_levels[0];
        let c_1 = dec0.level_cfg.chunk_length;
        let r_1 = dec0.converter.prefix_len();
        let num_l1_chunks = upper_stream.dim(1).map_err(map_candle_err)?;
        let meta_len = num_l1_chunks * c_1;
        let need_full_meta = forced_tokens.len() + remaining_new_tokens > meta_len;

        let mut meta_tokens = Vec::with_capacity(meta_len);
        let mut newly_generated = Vec::new();
        let mut position_logits = Vec::new();
        let mut l1_hat_chunks: Vec<Tensor> = Vec::with_capacity(num_l1_chunks);

        // Chunks strictly covered or partially covered by forced_tokens
        let forced_chunks = if forced_tokens.is_empty() {
            0
        } else {
            forced_tokens.len().div_ceil(c_1).min(num_l1_chunks)
        };

        // 2a. Process chunks overlapping forced_tokens
        for chunk_idx in 0..forced_chunks {
            let chunk_latent = upper_stream
                .narrow(1, chunk_idx, 1)
                .map_err(map_candle_err)?;
            let prefix = dec0.converter.convert_single(&chunk_latent)?.detach();
            let mut local_state = dec0.decoder.new_state(true);
            let init_bytes = local_state.memory_bytes();
            peak_local_bytes = peak_local_bytes.max(init_bytes);
            if has_forced {
                prefill_local_bytes = prefill_local_bytes.max(init_bytes);
            }

            let pref_out = dec0
                .decoder
                .prefill(&prefix, local_state.as_mut())?
                .detach();
            let pref_normed = dec0.final_norm.forward(&pref_out)?.detach();
            let mut cur_hat = pref_normed
                .narrow(1, r_1 - 1, 1)
                .map_err(map_candle_err)?
                .detach();
            let pref_logits = linear_forward(&self.lm_head, &pref_normed)?.detach();
            let mut next_logits = last_position_logits(&pref_logits)?.detach();
            let local_bytes = local_state.memory_bytes();
            peak_local_bytes = peak_local_bytes.max(local_bytes);
            if has_forced {
                prefill_local_bytes = prefill_local_bytes.max(local_bytes);
            }

            let mut chunk_hats = Vec::with_capacity(c_1);
            for pos_in_chunk in 0..c_1 {
                let meta_pos = chunk_idx * c_1 + pos_in_chunk;
                let is_forced = meta_pos < forced_tokens.len();
                if !is_forced && newly_generated.len() >= remaining_new_tokens {
                    break;
                }
                if collect_logits {
                    position_logits.push(next_logits.clone());
                }
                chunk_hats.push(cur_hat.clone());

                let tok = if is_forced {
                    forced_tokens[meta_pos]
                } else {
                    let mut pos_rng = Self::position_rng(sampling.seed, meta_start_pos + meta_pos);
                    let sampled = sample_next_token(&next_logits, sampling, &mut pos_rng)?;
                    newly_generated.push(sampled);
                    sampled
                };
                meta_tokens.push(tok);

                if !is_forced && !need_full_meta && newly_generated.len() >= remaining_new_tokens {
                    break;
                }

                if pos_in_chunk + 1 < c_1 {
                    let tok_t =
                        Tensor::from_slice(&[tok], (1, 1), &self.device).map_err(map_candle_err)?;
                    let tok_emb = self
                        .dec_token_embedder
                        .forward(&tok_t)
                        .map_err(map_candle_err)?
                        .detach();
                    let step_out = dec0.decoder.step(&tok_emb, local_state.as_mut())?.detach();
                    cur_hat = dec0.final_norm.forward(&step_out)?.detach();
                    let step_logits = linear_forward(&self.lm_head, &cur_hat)?.detach();
                    next_logits = last_position_logits(&step_logits)?.detach();
                    let local_bytes = local_state.memory_bytes();
                    peak_local_bytes = peak_local_bytes.max(local_bytes);
                    if is_forced {
                        prefill_local_bytes = prefill_local_bytes.max(local_bytes);
                    }
                }
            }
            if num_levels == 1 && chunk_hats.len() == c_1 {
                let refs: Vec<&Tensor> = chunk_hats.iter().collect();
                l1_hat_chunks.push(Tensor::cat(&refs, 1).map_err(map_candle_err)?.detach());
            }
        }

        // 2b. Decode all remaining free-generation l=1 chunks IN PARALLEL across chunks (M1)!
        let remaining_after_forced = remaining_new_tokens.saturating_sub(newly_generated.len());
        let free_chunks_avail = num_l1_chunks.saturating_sub(forced_chunks);
        let par_chunks = if remaining_after_forced == 0 || free_chunks_avail == 0 {
            0
        } else if need_full_meta {
            free_chunks_avail
        } else {
            remaining_after_forced.div_ceil(c_1).min(free_chunks_avail)
        };

        if par_chunks > 0 {
            let par_upper = upper_stream
                .narrow(1, forced_chunks, par_chunks)
                .map_err(map_candle_err)?;
            let par_prefixes = dec0
                .converter
                .convert(&par_upper)?
                .reshape((par_chunks, r_1, dec0.out_dim))
                .map_err(map_candle_err)?
                .detach();

            let mut par_local_state = dec0.decoder.new_state(true);
            peak_local_bytes = peak_local_bytes.max(par_local_state.memory_bytes());
            let pref_out = dec0
                .decoder
                .prefill(&par_prefixes, par_local_state.as_mut())?
                .detach();
            let mut cur_hat = dec0
                .final_norm
                .forward(&pref_out.narrow(1, r_1 - 1, 1).map_err(map_candle_err)?)?
                .detach(); // [par_chunks, 1, D_dec]
            let mut cur_logits = linear_forward(&self.lm_head, &cur_hat)?
                .squeeze(1)
                .map_err(map_candle_err)?
                .detach(); // [par_chunks, V]
            peak_local_bytes = peak_local_bytes.max(par_local_state.memory_bytes());

            // Pre-allocate per-chunk token buffers; each sampled position derives its RNG strictly
            // from `(sampling.seed, logical_token_pos)` so parallel and sequential decode match identically.
            let mut chunk_tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(c_1); par_chunks];
            let mut chunk_logits_buf: Vec<Vec<Tensor>> = vec![Vec::new(); par_chunks];
            let mut chunk_hat_steps: Vec<Tensor> = Vec::with_capacity(c_1);
            let stop_meta_pos = if need_full_meta {
                meta_len
            } else {
                forced_tokens.len() + remaining_new_tokens
            };

            for pos_in_chunk in 0..c_1 {
                if num_levels == 1 {
                    chunk_hat_steps.push(cur_hat.clone());
                }
                let mut step_sampled_ids = Vec::with_capacity(par_chunks);
                let mut any_needs_next_step = false;
                for c in 0..par_chunks {
                    let meta_pos = (forced_chunks + c) * c_1 + pos_in_chunk;
                    if meta_pos < stop_meta_pos {
                        let row_logits = cur_logits
                            .narrow(0, c, 1)
                            .and_then(|t| t.squeeze(0))
                            .map_err(map_candle_err)?;
                        if collect_logits {
                            chunk_logits_buf[c].push(row_logits.clone());
                        }
                        let mut pos_rng =
                            Self::position_rng(sampling.seed, meta_start_pos + meta_pos);
                        let tok = sample_next_token(&row_logits, sampling, &mut pos_rng)?;
                        chunk_tokens[c].push(tok);
                        step_sampled_ids.push(tok);
                        if meta_pos + 1 < stop_meta_pos {
                            any_needs_next_step = true;
                        }
                    } else {
                        // Position beyond required output in final partial meta-context: no sampling needed.
                        step_sampled_ids.push(0);
                    }
                }

                if pos_in_chunk + 1 < c_1 && any_needs_next_step {
                    let tok_t = Tensor::from_vec(step_sampled_ids, (par_chunks, 1), &self.device)
                        .map_err(map_candle_err)?;
                    let tok_emb = self
                        .dec_token_embedder
                        .forward(&tok_t)
                        .map_err(map_candle_err)?
                        .detach();
                    let step_out = dec0
                        .decoder
                        .step(&tok_emb, par_local_state.as_mut())?
                        .detach();
                    cur_hat = dec0.final_norm.forward(&step_out)?.detach();
                    cur_logits = linear_forward(&self.lm_head, &cur_hat)?
                        .squeeze(1)
                        .map_err(map_candle_err)?
                        .detach();
                    peak_local_bytes = peak_local_bytes.max(par_local_state.memory_bytes());
                }
            }

            // Collect tokens in exact logical chunk-major order up to remaining_new_tokens.
            for c in 0..par_chunks {
                for (pos, &tok) in chunk_tokens[c].iter().enumerate() {
                    if collect_logits {
                        position_logits.push(chunk_logits_buf[c][pos].clone());
                    }
                    meta_tokens.push(tok);
                    if newly_generated.len() < remaining_new_tokens {
                        newly_generated.push(tok);
                    }
                }
            }

            if num_levels == 1 && chunk_hat_steps.len() == c_1 {
                let refs: Vec<&Tensor> = chunk_hat_steps.iter().collect();
                let stacked = Tensor::cat(&refs, 1)
                    .and_then(|t| t.reshape((1, par_chunks * c_1, dec0.out_dim)))
                    .map_err(map_candle_err)?
                    .detach();
                l1_hat_chunks.push(stacked);
            }
        }

        if num_levels == 1 && !l1_hat_chunks.is_empty() {
            let refs: Vec<&Tensor> = l1_hat_chunks.iter().collect();
            bottleneck_hat = Some(Tensor::cat(&refs, 1).map_err(map_candle_err)?.detach());
        }

        Ok(MetaContextDecodeOutput {
            newly_generated,
            meta_tokens,
            bottleneck_hat,
            peak_local_bytes,
            prefill_local_bytes,
            position_logits,
        })
    }

    /// Runs a SINGLE-PASS zero-duplicate hierarchical prompt prefill across ALL levels for arbitrary
    /// prompt length `P` (H1, H4), returning:
    /// `(enc_states, carry_latents, observed_lower_chunks, enc_prefill_peak_bytes, remainder_tokens)`.
    ///
    /// Conditioning contract (C1 / H1):
    /// - Only tokens belonging to completed level-1 chunks (`(P / C_1) * C_1`) are passed through
    ///   `enc_embedder` and the encoder hierarchy during prefill; trailing incomplete-chunk prompt
    ///   tokens (`P % C_1`) are embedded once later if/when that chunk completes under `HierGen`.
    /// - Every completed prompt chunk at level `idx` is encoded once into `enc_states[idx]`,
    ///   recording the exact prefill peak encoder KV bytes BEFORE `RecGen` drops lower caches.
    ///   - `carry_latents[idx]` holds the last observed encoder state at the completed meta boundary
    ///     `full_meta_blocks * units_per_meta` (or learned `start_latent` if `full_meta_blocks == 0`).
    ///   - `observed_lower_chunks[idx]` holds any additional completed prompt chunks inside the active
    ///     partial meta-context (`total_completed - completed_before_active_meta`).
    /// - Under `HierGen`, `advance_top_level` consumes `observed_lower_chunks` and ONLY steps the
    ///   unencoded tail chunks of the active partial meta-context — zero duplicate embedding or encode!
    #[allow(clippy::type_complexity)]
    fn prefill_prompt(
        &self,
        prompt_tokens: &[u32],
        mode: GenerationMode,
    ) -> DomainResult<(
        Vec<Box<dyn StreamState>>,
        Vec<Tensor>,
        Vec<Option<Tensor>>,
        usize,
        Vec<u32>,
    )> {
        self.validate_streaming_boundary_policies()?;
        let num_levels = self.config.num_levels();
        let meta_len = self.config.meta_context_length()?;

        let mut enc_states: Vec<Box<dyn StreamState>> = self
            .encoder_levels
            .iter()
            .map(|lvl| lvl.encoder.new_state(true))
            .collect();
        let mut enc_prefill_peak_bytes: usize = enc_states.iter().map(|s| s.memory_bytes()).sum();

        let mut carry_latents: Vec<Tensor> = self
            .decoder_levels
            .iter()
            .map(|dec| dec.converter.start_latent().detach())
            .collect();

        let full_meta_blocks = prompt_tokens.len() / meta_len;
        let full_meta_len = full_meta_blocks * meta_len;
        let remainder_tokens = prompt_tokens[full_meta_len..].to_vec();

        let mut observed_lower_chunks: Vec<Option<Tensor>> = vec![None; num_levels];
        let c_1 = self.encoder_levels[0].level_cfg.chunk_length;
        let complete_l1_tokens = (prompt_tokens.len() / c_1) * c_1;

        // Single bottom-up pass embedding & encoding ONLY completed chunks across all levels ONCE.
        if complete_l1_tokens > 0 {
            let completed_tensor = Tensor::from_slice(
                &prompt_tokens[..complete_l1_tokens],
                (1, complete_l1_tokens),
                &self.device,
            )
            .map_err(map_candle_err)?;
            let mut stream = self
                .enc_embedder
                .forward(&completed_tensor)
                .map_err(map_candle_err)?
                .detach();

            let mut cum = 1usize;
            for (idx, enc_level) in self.encoder_levels.iter().enumerate() {
                let c_l = enc_level.level_cfg.chunk_length;
                cum *= c_l;
                let units_per_meta = meta_len / cum;
                let completed_before_active_meta = full_meta_blocks * units_per_meta;

                let avail = stream.dim(1).map_err(map_candle_err)?;
                let complete_chunks = avail / c_l;
                if complete_chunks == 0 {
                    break;
                }
                let used_len = complete_chunks * c_l;
                let slice = stream.narrow(1, 0, used_len).map_err(map_candle_err)?;
                enc_level.boundary_policy.on_fixed_partition(used_len, c_l);
                let partition = ChunkPartition::fixed(used_len, c_l)?;
                let chunked = enc_level.chunker.chunk(&slice, &partition)?.detach();
                let hidden = enc_level
                    .encoder
                    .prefill(&chunked, enc_states[idx].as_mut())?
                    .detach();
                enc_prefill_peak_bytes =
                    enc_prefill_peak_bytes.max(enc_states.iter().map(|s| s.memory_bytes()).sum());
                let normed = enc_level.final_norm.forward(&hidden)?.detach();

                if completed_before_active_meta > 0 {
                    carry_latents[idx] = normed
                        .narrow(1, completed_before_active_meta - 1, 1)
                        .map_err(map_candle_err)?
                        .detach();
                }
                if complete_chunks > completed_before_active_meta {
                    let rem_chunks = complete_chunks - completed_before_active_meta;
                    observed_lower_chunks[idx] = Some(
                        normed
                            .narrow(1, completed_before_active_meta, rem_chunks)
                            .map_err(map_candle_err)?
                            .detach(),
                    );
                }
                stream = normed;
            }
        }

        // Exact prefill-phase peak encoder KV bytes (measured across init + every prefill step before RecGen drops lower caches).
        enc_prefill_peak_bytes =
            enc_prefill_peak_bytes.max(enc_states.iter().map(|s| s.memory_bytes()).sum());

        // RecGen (Definition A.3): discard encoder caches at levels 1..L-1 immediately after prefill.
        if mode == GenerationMode::RecGen && num_levels > 1 {
            for state in &mut enc_states[..num_levels - 1] {
                state.clear();
            }
        }

        Ok((
            enc_states,
            carry_latents,
            observed_lower_chunks,
            enc_prefill_peak_bytes,
            remainder_tokens,
        ))
    }

    /// Computes the exact next-token logits immediately following an arbitrary-length prompt
    /// `prompt_tokens` under `mode` (used by H1 batch-vs-incremental verification tests).
    pub fn next_token_logits(
        &self,
        prompt_tokens: &[u32],
        mode: GenerationMode,
    ) -> DomainResult<Tensor> {
        self.validate_generation_mode(mode)?;
        self.validate_streaming_boundary_policies()?;
        validate_model_prompt(
            prompt_tokens,
            self.config.vocab_size,
            self.config.max_seq_len,
            1,
        )?;
        let meta_len = self.config.meta_context_length()?;
        let meta_start_pos = (prompt_tokens.len() / meta_len) * meta_len;
        let (_enc_states, mut carry_latents, observed_lower_chunks, _peak, forced_remainder) =
            self.prefill_prompt(prompt_tokens, mode)?;
        let sampling = SamplingConfig::greedy();
        let target_idx = forced_remainder.len();
        let decoded = self.decode_meta_context(
            &mut carry_latents,
            &observed_lower_chunks,
            &forced_remainder,
            1,
            &sampling,
            meta_start_pos,
            true,
        )?;
        decoded
            .position_logits
            .get(target_idx)
            .cloned()
            .ok_or_else(|| {
                DomainError::InvalidInput(format!(
                    "failed to collect next-token logits at offset {target_idx}"
                ))
            })
    }

    /// Evaluates per-position logits across an arbitrary sequence `tokens` via the streaming
    /// inference path (used by C1 / H1 / Theorem A.6 reference verification tests).
    pub fn stream_eval_logits_from_start(
        &self,
        tokens: &[u32],
        mode: GenerationMode,
    ) -> DomainResult<Vec<Tensor>> {
        self.validate_generation_mode(mode)?;
        self.validate_streaming_boundary_policies()?;
        validate_model_prompt(tokens, self.config.vocab_size, self.config.max_seq_len, 0)?;
        let num_levels = self.config.num_levels();
        let meta_len = self.config.meta_context_length()?;
        if !tokens.len().is_multiple_of(meta_len) {
            return Err(DomainError::SequenceLengthNotDivisible {
                seq_len: tokens.len(),
                meta_context_len: meta_len,
            });
        }
        let mut enc_states: Vec<Box<dyn StreamState>> = self
            .encoder_levels
            .iter()
            .map(|lvl| lvl.encoder.new_state(true))
            .collect();
        let mut carry_latents: Vec<Tensor> = self
            .decoder_levels
            .iter()
            .map(|dec| dec.converter.start_latent().detach())
            .collect();
        let mut empty_obs: Vec<Option<Tensor>> = vec![None; num_levels];
        let sampling = SamplingConfig::greedy();
        let mut all_logits = Vec::with_capacity(tokens.len());

        let num_metas = tokens.len() / meta_len;
        for m in 0..num_metas {
            let chunk = &tokens[m * meta_len..(m + 1) * meta_len];
            let decoded = self.decode_meta_context(
                &mut carry_latents,
                &empty_obs,
                chunk,
                0,
                &sampling,
                m * meta_len,
                true,
            )?;
            all_logits.extend(decoded.position_logits);

            if m + 1 < num_metas {
                self.advance_top_level(
                    &mut enc_states,
                    &mut carry_latents,
                    &mut empty_obs,
                    &decoded.meta_tokens,
                    decoded.bottleneck_hat.as_ref(),
                    mode,
                    0,
                )?;
            }
        }
        Ok(all_logits)
    }

    /// Advances the top-level encoder state upon completing a full meta-context (HierGen vs RecGen).
    ///
    /// Under `HierGen`, if `prefill_observed[idx]` already holds leading chunks encoded during
    /// single-pass prompt prefill, only the unencoded tail chunks are stepped into `enc_states[idx]`
    /// and concatenated with the prefill outputs — guaranteeing zero duplicate work and exact RoPE offsets.
    #[allow(clippy::too_many_arguments)]
    fn advance_top_level(
        &self,
        enc_states: &mut [Box<dyn StreamState>],
        carry_latents: &mut [Tensor],
        prefill_observed: &mut [Option<Tensor>],
        meta_tokens: &[u32],
        bottleneck_hat: Option<&Tensor>,
        mode: GenerationMode,
        seed: u64,
    ) -> DomainResult<()> {
        self.validate_streaming_boundary_policies()?;
        let num_levels = self.config.num_levels();
        let meta_len = meta_tokens.len();

        let encoder_bottleneck = match mode {
            GenerationMode::HierGen => {
                // Re-encode only the unencoded portion of the newly completed meta-context bottom-up.
                let mut stream: Option<Tensor> = None;
                for (idx, enc_level) in self.encoder_levels[..num_levels - 1].iter().enumerate() {
                    let c_l = enc_level.level_cfg.chunk_length;
                    let pre_obs = prefill_observed[idx].take();
                    let already_encoded = match &pre_obs {
                        Some(obs) => obs.dim(1).map_err(map_candle_err)?,
                        None => 0,
                    };

                    let level_in = if idx == 0 {
                        let skip_tokens = already_encoded * c_l;
                        let tail_tokens = &meta_tokens[skip_tokens..meta_len];
                        let tail_tensor =
                            Tensor::from_slice(tail_tokens, (1, tail_tokens.len()), &self.device)
                                .map_err(map_candle_err)?;
                        self.enc_embedder
                            .forward(&tail_tensor)
                            .map_err(map_candle_err)?
                            .detach()
                    } else {
                        let prev = stream.expect("previous encoder level produced stream");
                        let prev_len = prev.dim(1).map_err(map_candle_err)?;
                        let skip_units = already_encoded * c_l;
                        prev.narrow(1, skip_units, prev_len - skip_units)
                            .map_err(map_candle_err)?
                    };

                    let tail_len = level_in.dim(1).map_err(map_candle_err)?;
                    enc_level.boundary_policy.on_fixed_partition(tail_len, c_l);
                    let partition = ChunkPartition::fixed(tail_len, c_l)?;
                    let chunked = enc_level.chunker.chunk(&level_in, &partition)?.detach();
                    let hidden = enc_level
                        .encoder
                        .step(&chunked, enc_states[idx].as_mut())?
                        .detach();
                    let normed_tail = enc_level.final_norm.forward(&hidden)?.detach();

                    let full_level_out = match pre_obs {
                        Some(obs) => Tensor::cat(&[&obs, &normed_tail], 1)
                            .map_err(map_candle_err)?
                            .detach(),
                        None => normed_tail,
                    };
                    stream = Some(full_level_out);
                }

                // For L == 1, the bottleneck input to top chunker C^(1) is X^(0) directly.
                match stream {
                    Some(s) => Some(s),
                    None => {
                        let meta_tensor =
                            Tensor::from_slice(meta_tokens, (1, meta_len), &self.device)
                                .map_err(map_candle_err)?;
                        Some(
                            self.enc_embedder
                                .forward(&meta_tensor)
                                .map_err(map_candle_err)?
                                .detach(),
                        )
                    }
                }
            }
            GenerationMode::RecGen => {
                for slot in prefill_observed.iter_mut() {
                    *slot = None;
                }
                None
            }
        };

        let top_idx = num_levels - 1;
        let top_enc = &self.encoder_levels[top_idx];
        let ctx = LatentUpdateContext {
            mode,
            previous_top_state: &carry_latents[top_idx],
            bottleneck_reconstruction: bottleneck_hat,
            encoder_bottleneck: encoder_bottleneck.as_ref(),
            meta_tokens,
            seed,
        };
        let summary = self
            .latent_updater
            .build_top_level_summary(&ctx, top_enc.chunker.as_ref())?
            .detach();
        let next_hidden = top_enc
            .encoder
            .step(&summary, enc_states[top_idx].as_mut())?
            .detach();
        carry_latents[top_idx] = top_enc.final_norm.forward(&next_hidden)?.detach();
        Ok(())
    }

    /// Runs generation with an explicit decoding schedule (`HierGen` or `RecGen`, Section 2.3).
    pub fn generate_with_mode(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mode: GenerationMode,
    ) -> DomainResult<GenerationResult> {
        sampling.validate()?;
        self.validate_generation_mode(mode)?;
        self.validate_streaming_boundary_policies()?;
        validate_model_prompt(
            prompt_tokens,
            self.config.vocab_size,
            self.config.max_seq_len,
            max_new_tokens,
        )?;

        let meta_len = self.config.meta_context_length()?;
        let mut meta_start_pos = (prompt_tokens.len() / meta_len) * meta_len;

        let (
            mut enc_states,
            mut carry_latents,
            mut observed_lower_chunks,
            enc_prefill_peak_bytes,
            mut forced_remainder,
        ) = self.prefill_prompt(prompt_tokens, mode)?;
        let enc_post_prefill_bytes: usize = enc_states.iter().map(|s| s.memory_bytes()).sum();
        let mut peak_global_kv_bytes = enc_post_prefill_bytes;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut peak_local_bytes = 0usize;
        let mut prefill_local_bytes = 0usize;

        // M2 / H4: Even when max_new_tokens == 0, process any partial prompt remainder through the
        // active local decoder so prefill & state accounting include the real partial-prompt local KV.
        if max_new_tokens == 0 && !forced_remainder.is_empty() {
            let decoded = self.decode_meta_context(
                &mut carry_latents,
                &observed_lower_chunks,
                &forced_remainder,
                0,
                sampling,
                meta_start_pos,
                false,
            )?;
            peak_local_bytes = peak_local_bytes.max(decoded.peak_local_bytes);
            prefill_local_bytes = decoded.prefill_local_bytes;
        }

        // Meta-context generation loop (g -> g + 1)
        let mut step_counter = 0u64;
        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let had_forced = !forced_remainder.is_empty();
            let decoded = self.decode_meta_context(
                &mut carry_latents,
                &observed_lower_chunks,
                &forced_remainder,
                remaining,
                sampling,
                meta_start_pos,
                false,
            )?;
            if had_forced {
                prefill_local_bytes = decoded.prefill_local_bytes;
            }
            forced_remainder.clear();
            peak_local_bytes = peak_local_bytes.max(decoded.peak_local_bytes);
            generated.extend_from_slice(&decoded.newly_generated);

            if generated.len() >= max_new_tokens {
                break;
            }

            debug_assert_eq!(decoded.meta_tokens.len(), meta_len);
            step_counter = step_counter.wrapping_add(1);
            meta_start_pos += meta_len;
            self.advance_top_level(
                &mut enc_states,
                &mut carry_latents,
                &mut observed_lower_chunks,
                &decoded.meta_tokens,
                decoded.bottleneck_hat.as_ref(),
                mode,
                sampling.seed.wrapping_add(step_counter),
            )?;
            let cur_global_kv: usize = enc_states.iter().map(|s| s.memory_bytes()).sum();
            peak_global_kv_bytes = peak_global_kv_bytes.max(cur_global_kv);
        }

        let prefill_peak_bytes =
            enc_prefill_peak_bytes.max(enc_post_prefill_bytes + prefill_local_bytes);
        let decode_state_bytes = peak_global_kv_bytes + peak_local_bytes;
        Ok(GenerationResult {
            prompt_tokens: prompt_tokens.to_vec(),
            generated_tokens: generated,
            state_memory_bytes: decode_state_bytes,
            prefill_peak_state_bytes: prefill_peak_bytes,
            resident_model_bytes: self.actual_resident_model_bytes(),
            decode_required_model_bytes: self.decode_required_model_bytes(mode),
            decode_steps: max_new_tokens,
        })
    }
}

impl CausalLmPort for CandlePhotonModel {
    fn architecture_kind(&self) -> ModelArchitectureKind {
        ModelArchitectureKind::Photon
    }

    fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    fn eval_loss(&self, batch_token_ids: &[Vec<u32>]) -> DomainResult<LossBreakdown> {
        let (_, breakdown) = self.compute_loss_tensors(batch_token_ids)?;
        Ok(breakdown)
    }

    fn generate(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
    ) -> DomainResult<GenerationResult> {
        self.generate_with_mode(
            prompt_tokens,
            max_new_tokens,
            sampling,
            self.default_generation_mode,
        )
    }

    fn save_checkpoint(&self, dir: &Path) -> DomainResult<()> {
        let ckpt_cfg = PhotonCheckpointConfig {
            config: self.config.clone(),
            boundary_modes: Some(self.bound_boundary_modes()),
        };
        save_checkpoint_atomic(&self.varmap, &ckpt_cfg, dir)
    }

    fn load_checkpoint(&mut self, dir: &Path) -> DomainResult<()> {
        let (ckpt_cfg, weights_path): (PhotonCheckpointConfig, _) =
            load_checkpoint_generation(dir)?;
        self.validate_checkpoint_boundary_modes(&ckpt_cfg, false)?;
        let target_dtype = to_candle_dtype(self.dtype_spec);
        load_varmap_atomic_cast(&self.varmap, &weights_path, target_dtype, &self.device)?;
        self.optimizer = None;
        Ok(())
    }
}

impl HierarchicalLmPort for CandlePhotonModel {
    fn generate_with_mode(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mode: GenerationMode,
    ) -> DomainResult<GenerationResult> {
        CandlePhotonModel::generate_with_mode(self, prompt_tokens, max_new_tokens, sampling, mode)
    }
}

impl TrainableLmPort for CandlePhotonModel {
    fn train_step(
        &mut self,
        batch_token_ids: &[Vec<u32>],
        optimizer_cfg: &AdamWConfig,
    ) -> DomainResult<LossBreakdown> {
        optimizer_cfg.validate()?;
        validate_training_dtype(self.dtype_spec)?;
        let (loss, breakdown) = self.compute_loss_tensors(batch_token_ids)?;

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

        Ok(breakdown)
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use photon_domain::{ChunkPartition, ChunkerKind};

    use super::*;

    #[test]
    fn c1_streaming_logits_match_training_rollout_at_every_position_for_l1_l2_l3() {
        // Verifies C1 across L=1, L=2 (single-block T=B, multi-block, and C_l=1), and L=3 asymmetric!
        let mut cfg_l1 = PhotonConfig::tiny();
        cfg_l1.levels.truncate(1);
        cfg_l1.training_decode_mode = TrainingDecodeMode::AutoregressiveRollout;

        let mut cfg_l2_single = PhotonConfig::tiny();
        cfg_l2_single.training_decode_mode = TrainingDecodeMode::AutoregressiveRollout;

        let mut cfg_l2 = PhotonConfig::tiny();
        cfg_l2.training_decode_mode = TrainingDecodeMode::AutoregressiveRollout;

        let mut cfg_l2_c1 = PhotonConfig::tiny();
        cfg_l2_c1.base_embed_dim = 64;
        cfg_l2_c1.levels[0].chunk_length = 1;
        cfg_l2_c1.levels[1].chunk_length = 2;
        cfg_l2_c1.training_decode_mode = TrainingDecodeMode::AutoregressiveRollout;

        let mut cfg_l3 = PhotonConfig::tiny();
        cfg_l3.base_embed_dim = 16;
        cfg_l3.decoder_token_embed_dim = 32;
        cfg_l3.training_decode_mode = TrainingDecodeMode::AutoregressiveRollout;
        cfg_l3.levels = vec![
            HierarchyLevelConfig {
                chunk_length: 2,
                hidden_dim: 32,
                intermediate_dim: 64,
                encoder_num_layers: 1,
                decoder_num_layers: 1,
                num_attention_heads: 4,
                num_kv_heads: 4,
                decoder_intermediate_dim: None,
                decoder_num_attention_heads: None,
                decoder_num_kv_heads: None,
                converter_prefix_len: 2,
                chunker_kind: ChunkerKind::Concatenate,
            },
            HierarchyLevelConfig {
                chunk_length: 2,
                hidden_dim: 48,
                intermediate_dim: 96,
                encoder_num_layers: 1,
                decoder_num_layers: 1,
                num_attention_heads: 4,
                num_kv_heads: 2,
                decoder_intermediate_dim: Some(80),
                decoder_num_attention_heads: Some(4),
                decoder_num_kv_heads: Some(4),
                converter_prefix_len: 2,
                chunker_kind: ChunkerKind::Linear,
            },
            HierarchyLevelConfig {
                chunk_length: 2,
                hidden_dim: 64,
                intermediate_dim: 128,
                encoder_num_layers: 1,
                decoder_num_layers: 1,
                num_attention_heads: 4,
                num_kv_heads: 4,
                decoder_intermediate_dim: None,
                decoder_num_attention_heads: None,
                decoder_num_kv_heads: None,
                converter_prefix_len: 2,
                chunker_kind: ChunkerKind::Linear,
            },
        ];

        for (label, cfg, seq) in [
            ("L=1 multi-block", cfg_l1, vec![2u32, 4, 6, 8, 10, 12]),
            ("L=2 single-block T=B", cfg_l2_single, vec![1u32, 2, 3, 4]),
            (
                "L=2 C=(2,2)",
                cfg_l2,
                vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            ),
            ("L=2 C=(1,2)", cfg_l2_c1, vec![3u32, 7, 11, 15, 19, 23]),
            ("L=3 asymmetric", cfg_l3, (1u32..=16).collect::<Vec<u32>>()),
        ] {
            let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 123).unwrap();
            let tokens_t = Tensor::from_slice(&seq, (1, seq.len()), &Device::Cpu).unwrap();
            let train_logits = model.forward_logits(&tokens_t).unwrap();
            let stream_logits = model
                .stream_eval_logits_from_start(&seq, GenerationMode::HierGen)
                .unwrap();

            assert_eq!(
                stream_logits.len(),
                seq.len(),
                "{label}: logits count mismatch"
            );
            for (pos, stream_logit) in stream_logits.iter().enumerate() {
                let ref_vec = train_logits
                    .narrow(1, pos, 1)
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
                    .squeeze(0)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let stream_vec = stream_logit.to_vec1::<f32>().unwrap();
                let max_diff = ref_vec
                    .iter()
                    .zip(stream_vec.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "{label}: C1 shift mismatch at pos={pos}, max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn causality_future_token_mutations_do_not_affect_past_logits() {
        let mut cfg = PhotonConfig::tiny();
        cfg.training_decode_mode = TrainingDecodeMode::TeacherForced;
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 55).unwrap();

        let seq_a = vec![1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let mut seq_b = seq_a.clone();
        // Mutate only tokens after position 5 (indices 6..12)
        for slot in &mut seq_b[6..] {
            *slot = (*slot + 50) % 256;
        }
        let logits_a = model
            .forward_logits(&Tensor::from_slice(&seq_a, (1, 12), &Device::Cpu).unwrap())
            .unwrap();
        let logits_b = model
            .forward_logits(&Tensor::from_slice(&seq_b, (1, 12), &Device::Cpu).unwrap())
            .unwrap();

        // Positions 0..=6 predict tokens 0..=6 conditioned strictly on tokens < pos (<= 5).
        let diff = (&logits_a.narrow(1, 0, 7).unwrap() - &logits_b.narrow(1, 0, 7).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "causality leak detected: max_diff={diff}");
    }

    #[test]
    fn h1_partial_prompt_completed_lower_chunks_influence_recgen_and_hiergen() {
        let cfg = PhotonConfig::tiny(); // C_1 = 2, C_2 = 2, B = 4
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 77).unwrap();

        // Incremental causal reference for next-token logits given prompt_tokens[0..p]:
        // feeds every completed C_1 chunk into encoder level 0 incrementally via `.step(...)`
        // and runs token decoder level 0 conditioned on the latest shifted level-1 state.
        let incremental_next_logits = |prompt: &[u32]| -> Vec<f32> {
            let c_1 = model.encoder_levels[0].level_cfg.chunk_length;
            let mut enc0_state = model.encoder_levels[0].encoder.new_state(true);
            let mut last_l1 = model.decoder_levels[0].converter.start_latent().detach();

            let completed_l1 = prompt.len() / c_1;
            for ch in 0..completed_l1 {
                let slice = &prompt[ch * c_1..(ch + 1) * c_1];
                let t = Tensor::from_slice(slice, (1, c_1), &Device::Cpu).unwrap();
                let emb = model.enc_embedder.forward(&t).unwrap().detach();
                let part = ChunkPartition::fixed(c_1, c_1).unwrap();
                let chunked = model.encoder_levels[0].chunker.chunk(&emb, &part).unwrap();
                let h = model.encoder_levels[0]
                    .encoder
                    .step(&chunked, enc0_state.as_mut())
                    .unwrap()
                    .detach();
                last_l1 = model.encoder_levels[0]
                    .final_norm
                    .forward(&h)
                    .unwrap()
                    .detach();
            }

            let dec0 = &model.decoder_levels[0];
            let r_1 = dec0.converter.prefix_len();
            let prefix = dec0.converter.convert_single(&last_l1).unwrap().detach();
            let mut dec_state = dec0.decoder.new_state(true);
            let pref_out = dec0
                .decoder
                .prefill(&prefix, dec_state.as_mut())
                .unwrap()
                .detach();
            let pref_normed = dec0.final_norm.forward(&pref_out).unwrap().detach();
            let mut next_logits =
                last_position_logits(&linear_forward(&model.lm_head, &pref_normed).unwrap())
                    .unwrap();
            let _ = r_1;

            let rem_in_chunk = &prompt[completed_l1 * c_1..];
            for &tok in rem_in_chunk {
                let tok_t = Tensor::from_slice(&[tok], (1, 1), &Device::Cpu).unwrap();
                let tok_emb = model.dec_token_embedder.forward(&tok_t).unwrap().detach();
                let step_out = dec0
                    .decoder
                    .step(&tok_emb, dec_state.as_mut())
                    .unwrap()
                    .detach();
                let normed = dec0.final_norm.forward(&step_out).unwrap().detach();
                next_logits =
                    last_position_logits(&linear_forward(&model.lm_head, &normed).unwrap())
                        .unwrap();
            }
            next_logits.to_vec1::<f32>().unwrap()
        };

        // Test prompt lengths: 1, C_1 (2), B-1 (3), B (4), B+1 (5), B+C_1 (6)
        for prompt_len in [1usize, 2, 3, 4, 5, 6] {
            let prompt_a: Vec<u32> = (1..=prompt_len).map(|i| i as u32).collect();
            let prompt_b: Vec<u32> = (1..=prompt_len).map(|i| (i as u32) + 100).collect();
            let ref_next = incremental_next_logits(&prompt_a);

            for mode in [GenerationMode::RecGen, GenerationMode::HierGen] {
                // 1. Batch prefill next-token logits must match incremental step-by-step reference!
                let batch_next = model
                    .next_token_logits(&prompt_a, mode)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let max_diff = ref_next
                    .iter()
                    .zip(batch_next.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "H1 batch vs incremental next-token logits mismatch at prompt_len={prompt_len}, mode={mode:?}: max_diff={max_diff}"
                );

                // 2. Public generate_with_mode first greedy token must match argmax(next_token_logits)!
                let expected_tok = batch_next
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                let gen_one = model
                    .generate_with_mode(&prompt_a, 1, &SamplingConfig::greedy(), mode)
                    .unwrap();
                assert_eq!(gen_one.generated_tokens, vec![expected_tok]);

                // 3. Changing prompt tokens must influence subsequent generation across meta boundaries!
                let gen_a = model
                    .generate_with_mode(&prompt_a, 8, &SamplingConfig::greedy(), mode)
                    .unwrap();
                let gen_b = model
                    .generate_with_mode(&prompt_b, 8, &SamplingConfig::greedy(), mode)
                    .unwrap();
                assert_eq!(gen_a.generated_tokens.len(), 8);
                assert_eq!(gen_b.generated_tokens.len(), 8);
                assert_ne!(
                    gen_a.generated_tokens, gen_b.generated_tokens,
                    "prompt_len={prompt_len}, mode={mode:?}: prompt tokens had zero effect on generation!"
                );
            }
        }

        // 4. Verify zero-duplicate single-pass prefill + tail-only HierGen update for P = B + C_1 (6):
        let prompt_6 = vec![1u32, 2, 3, 4, 5, 6];
        let (mut enc_states, mut carry_latents, mut obs, _peak, forced) = model
            .prefill_prompt(&prompt_6, GenerationMode::HierGen)
            .unwrap();
        assert_eq!(
            enc_states[0].seq_len(),
            3,
            "level-1 prefill encodes 3 chunks once"
        );
        assert_eq!(
            enc_states[1].seq_len(),
            1,
            "level-2 prefill encodes 1 meta once"
        );
        let decoded = model
            .decode_meta_context(
                &mut carry_latents,
                &obs,
                &forced,
                2,
                &SamplingConfig::greedy(),
                4,
                false,
            )
            .unwrap();
        model
            .advance_top_level(
                &mut enc_states,
                &mut carry_latents,
                &mut obs,
                &decoded.meta_tokens,
                decoded.bottleneck_hat.as_ref(),
                GenerationMode::HierGen,
                1,
            )
            .unwrap();
        assert_eq!(
            enc_states[0].seq_len(),
            4,
            "HierGen tail-only update must advance level-1 KV from 3 to 4 (no duplicate chunk 2)"
        );
        assert_eq!(enc_states[1].seq_len(), 2);
    }

    #[test]
    fn h3_theorem_a6_inductive_step_equivalence_across_multiple_meta_updates() {
        use crate::candle_backend::llama::LlamaKvCache;

        // Theorem A.6 inductive fixture using the REAL unmodified `StandardLatentUpdater`:
        // - HierGen executes `StandardLatentUpdater` taking `ctx.encoder_bottleneck` (from enc_level 0)
        // - RecGen executes `StandardLatentUpdater` taking `ctx.bottleneck_reconstruction` (from dec_level 1)
        // Both `enc_level 0` and `dec_level 1` satisfy Definition A.4 (X^(L-1) == X_hat^(L-1))
        // identically for every meta-context, while the REAL top chunker, REAL top LlamaStack +
        // LlamaKvCache, and REAL bottom token decoder run unchanged!
        struct ConstantBottleneckBackbone {
            dim: usize,
        }
        struct CountState(usize);
        impl StreamState for CountState {
            fn memory_bytes(&self) -> usize {
                self.0 * 4
            }
            fn seq_len(&self) -> usize {
                self.0
            }
            fn clear(&mut self) {
                self.0 = 0;
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        impl SequenceBackbonePort<Tensor> for ConstantBottleneckBackbone {
            fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
                let (b, t, _) = inputs.dims3().map_err(map_candle_err)?;
                let vals: Vec<f32> = (0..self.dim).map(|i| ((i as f32) + 1.0) * 0.05).collect();
                Tensor::from_vec(vals, (1, 1, self.dim), inputs.device())
                    .and_then(|v| v.broadcast_as((b, t, self.dim)))
                    .and_then(|v| v.contiguous())
                    .map_err(map_candle_err)
            }
            fn new_state(&self, _detach: bool) -> Box<dyn StreamState> {
                Box::new(CountState(0))
            }
            fn prefill(
                &self,
                inputs: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state.as_any_mut().downcast_mut::<CountState>().unwrap();
                s.0 += inputs.dim(1).map_err(map_candle_err)?;
                self.forward_full(inputs)
            }
            fn step(
                &self,
                next_input: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state.as_any_mut().downcast_mut::<CountState>().unwrap();
                s.0 += next_input.dim(1).map_err(map_candle_err)?;
                self.forward_full(next_input)
            }
            fn parameter_bytes(&self) -> usize {
                0
            }
        }

        let cfg = PhotonConfig::tiny(); // L=2, B=4, D_1=64
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8]; // 2 full meta-contexts
        let sampling = SamplingConfig {
            temperature: 0.8,
            top_k: Some(16),
            seed: 2026,
        };

        let run_trace = |mode: GenerationMode| {
            let mut model =
                CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 88).unwrap();
            // Keep `StandardLatentUpdater` intact; enforce Definition A.4 (X^(1) == X_hat^(1))
            // by matching enc_level[0] and dec_level[1] outputs (note: final_norm weights start at 1.0).
            model
                .set_encoder_backbone(0, Box::new(ConstantBottleneckBackbone { dim: 64 }))
                .unwrap();
            model
                .set_decoder_backbone(1, Box::new(ConstantBottleneckBackbone { dim: 64 }))
                .unwrap();

            let (mut enc_states, mut carry_latents, mut obs, _peak, mut forced) =
                model.prefill_prompt(&prompt, mode).unwrap();
            let mut all_tokens = Vec::new();
            let mut all_logits: Vec<Vec<f32>> = Vec::new();
            let mut top_hiddens: Vec<Vec<f32>> = Vec::new();
            // Per-update, per-layer (K_flat, V_flat) element-wise snapshots of top LlamaKvCache!
            let mut top_kv_snapshots: Vec<Vec<(Vec<f32>, Vec<f32>)>> = Vec::new();

            // Run 3 generated meta-contexts (= 12 tokens, 2 real top-level streaming updates)
            for step in 0..3u64 {
                let meta_start_pos = prompt.len() + (step as usize) * 4;
                let decoded = model
                    .decode_meta_context(
                        &mut carry_latents,
                        &obs,
                        &forced,
                        4,
                        &sampling,
                        meta_start_pos,
                        true,
                    )
                    .unwrap();
                forced.clear();
                all_tokens.extend_from_slice(&decoded.newly_generated);
                for l in &decoded.position_logits {
                    all_logits.push(l.to_vec1::<f32>().unwrap());
                }
                if step < 2 {
                    model
                        .advance_top_level(
                            &mut enc_states,
                            &mut carry_latents,
                            &mut obs,
                            &decoded.meta_tokens,
                            decoded.bottleneck_hat.as_ref(),
                            mode,
                            sampling.seed.wrapping_add(step + 1),
                        )
                        .unwrap();
                    let top_idx = cfg.num_levels() - 1;
                    top_hiddens.push(
                        carry_latents[top_idx]
                            .flatten_all()
                            .unwrap()
                            .to_vec1::<f32>()
                            .unwrap(),
                    );
                    let kv = enc_states[top_idx]
                        .as_any_mut()
                        .downcast_mut::<LlamaKvCache>()
                        .expect("top encoder uses real LlamaKvCache");
                    let layer_snaps: Vec<(Vec<f32>, Vec<f32>)> = kv
                        .layer_kv_tensors()
                        .into_iter()
                        .map(|opt| {
                            let (k, v) = opt.expect("layer KV populated");
                            (
                                k.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                                v.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                            )
                        })
                        .collect();
                    top_kv_snapshots.push(layer_snaps);
                }
            }
            let total_global_kv: usize = enc_states.iter().map(|s| s.memory_bytes()).sum();
            let decode_req = model.decode_required_model_bytes(mode);
            (
                all_tokens,
                all_logits,
                top_hiddens,
                top_kv_snapshots,
                total_global_kv,
                decode_req,
            )
        };

        let (hier_toks, hier_logits, hier_top_h, hier_kv, hier_total_kv, hier_req) =
            run_trace(GenerationMode::HierGen);
        let (rec_toks, rec_logits, rec_top_h, rec_kv, rec_total_kv, rec_req) =
            run_trace(GenerationMode::RecGen);

        assert_eq!(hier_top_h.len(), 2, "must exercise 2 top-level updates");
        assert_eq!(rec_top_h.len(), 2);
        assert_eq!(
            hier_toks, rec_toks,
            "Theorem A.6 coupled stochastic samples must match across 3 meta-contexts"
        );
        for (upd, (a, b)) in hier_top_h.iter().zip(rec_top_h.iter()).enumerate() {
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(d < 1e-5, "top hidden update {upd} mismatch: max_diff={d}");
        }
        // Element-wise comparison of EVERY layer's K and V tensors in top LlamaKvCache!
        for (upd, (layers_h, layers_r)) in hier_kv.iter().zip(rec_kv.iter()).enumerate() {
            assert_eq!(layers_h.len(), cfg.levels[1].encoder_num_layers);
            assert_eq!(layers_h.len(), layers_r.len());
            for (l_idx, ((kh, vh), (kr, vr))) in layers_h.iter().zip(layers_r.iter()).enumerate() {
                assert_eq!(kh.len(), kr.len());
                assert_eq!(vh.len(), vr.len());
                let dk = kh
                    .iter()
                    .zip(kr)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                let dv = vh
                    .iter()
                    .zip(vr)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    dk < 1e-5 && dv < 1e-5,
                    "Theorem A.6 top KV mismatch at update {upd} layer {l_idx}: dk={dk}, dv={dv}"
                );
            }
        }
        for (pos, (a, b)) in hier_logits.iter().zip(rec_logits.iter()).enumerate() {
            let d = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(d < 1e-5, "logits pos {pos} mismatch: max_diff={d}");
        }
        assert!(rec_total_kv < hier_total_kv);
        assert!(rec_req < hier_req);

        // C1 + H1 joint alignment under Definition A.4 (X^(1) == X_hat^(1)):
        // Training `forward_logits`, `stream_eval_logits_from_start`, and public `next_token_logits`
        // MUST agree element-wise at P = C_1 (2), B (4), and B + C_1 (6)!
        let mut aligned =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 88).unwrap();
        aligned
            .set_encoder_backbone(0, Box::new(ConstantBottleneckBackbone { dim: 64 }))
            .unwrap();
        aligned
            .set_decoder_backbone(1, Box::new(ConstantBottleneckBackbone { dim: 64 }))
            .unwrap();
        let full_seq = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
        let train_logits = aligned
            .forward_logits(&Tensor::from_slice(&full_seq, (1, 8), &Device::Cpu).unwrap())
            .unwrap();
        let stream_logits = aligned
            .stream_eval_logits_from_start(&full_seq, GenerationMode::HierGen)
            .unwrap();
        for p in [2usize, 4, 6] {
            let train_p = train_logits
                .narrow(1, p, 1)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .squeeze(0)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let stream_p = stream_logits[p].to_vec1::<f32>().unwrap();
            for mode in [GenerationMode::HierGen, GenerationMode::RecGen] {
                let pub_p = aligned
                    .next_token_logits(&full_seq[..p], mode)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let d_train = train_p
                    .iter()
                    .zip(pub_p.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let d_stream = stream_p
                    .iter()
                    .zip(pub_p.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    d_train < 1e-4 && d_stream < 1e-4,
                    "C1/H1 alignment mismatch at P={p}, mode={mode:?}: d_train={d_train}, d_stream={d_stream}"
                );
            }
        }
    }

    #[test]
    fn h3_l1_recgen_contract_works_when_dims_match_and_rejects_mismatch() {
        // Mismatched L=1 (base=32, dec=64) must explicitly reject RecGen on ALL public inference APIs
        let mut cfg_mismatch = PhotonConfig::tiny();
        cfg_mismatch.levels.truncate(1);
        let m_bad =
            CandlePhotonModel::new(cfg_mismatch, DTypeSpec::F32, DeviceSpec::Cpu, 1).unwrap();
        assert!(
            m_bad
                .generate_with_mode(
                    &[1, 2],
                    4,
                    &SamplingConfig::greedy(),
                    GenerationMode::RecGen
                )
                .is_err()
        );
        assert!(
            m_bad
                .next_token_logits(&[1, 2], GenerationMode::RecGen)
                .is_err()
        );
        assert!(
            m_bad
                .stream_eval_logits_from_start(&[1, 2, 3, 4], GenerationMode::RecGen)
                .is_err()
        );

        // Matched L=1 (base=64, dec=64, Linear chunker) executes true L=1 RecGen cleanly
        let mut cfg_ok = PhotonConfig::tiny();
        cfg_ok.base_embed_dim = 64;
        cfg_ok.decoder_token_embed_dim = 64;
        cfg_ok.levels.truncate(1);
        cfg_ok.levels[0].chunker_kind = ChunkerKind::Linear;
        let m_ok = CandlePhotonModel::new(cfg_ok, DTypeSpec::F32, DeviceSpec::Cpu, 1).unwrap();
        let out = m_ok
            .generate_with_mode(
                &[1, 2],
                6,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        assert_eq!(out.generated_tokens.len(), 6);
    }

    #[test]
    fn h2_include_token_level_recursive_loss_flag_controls_level1_even_when_dims_match() {
        let mut cfg_off = PhotonConfig::tiny();
        cfg_off.base_embed_dim = 64;
        cfg_off.decoder_token_embed_dim = 64;
        cfg_off.levels[0].chunker_kind = ChunkerKind::Linear;
        cfg_off.include_token_level_recursive_loss = false;

        let mut cfg_on = cfg_off.clone();
        cfg_on.include_token_level_recursive_loss = true;

        let m_off = CandlePhotonModel::new(cfg_off, DTypeSpec::F32, DeviceSpec::Cpu, 10).unwrap();
        let m_on = CandlePhotonModel::new(cfg_on, DTypeSpec::F32, DeviceSpec::Cpu, 10).unwrap();
        let batch = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];

        let loss_off = m_off.eval_loss(&batch).unwrap();
        let loss_on = m_on.eval_loss(&batch).unwrap();
        assert_eq!(loss_off.recursive_loss_levels, vec![2]);
        assert_eq!(loss_on.recursive_loss_levels, vec![2, 1]);
    }

    #[test]
    fn h5_variable_length_partition_3_1_preserves_strict_causality() {
        // Counterexample from GPT-6.2-Astra v2: L=1, T=4, nominal C_1=2, actual partition [3, 1].
        // Token 2 belongs to chunk 0 ([0..3]), so mutating token 2 MUST NOT change logits at pos 0, 1, or 2!
        struct Var31Policy;
        impl BoundaryPolicyPort<Tensor> for Var31Policy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.var31".into(),
                    version: "1".into(),
                    config_fingerprint: "span=3".into(),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                2
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start == 3)
            }
        }

        let mut cfg = PhotonConfig::tiny();
        cfg.levels.truncate(1);
        cfg.levels[0].chunker_kind = ChunkerKind::MeanPoolLinear;
        cfg.include_token_level_recursive_loss = true;

        let mut model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 77).unwrap();
        model.set_boundary_policy(0, Box::new(Var31Policy)).unwrap();

        let seq_a = vec![1u32, 2, 3, 4];
        let seq_b = vec![1u32, 2, 99, 4]; // Mutate ONLY token 2!
        let logits_a = model
            .forward_logits(&Tensor::from_slice(&seq_a, (1, 4), &Device::Cpu).unwrap())
            .unwrap();
        let logits_b = model
            .forward_logits(&Tensor::from_slice(&seq_b, (1, 4), &Device::Cpu).unwrap())
            .unwrap();

        // Positions 0, 1, AND 2 predict tokens 0, 1, 2 strictly from tokens < pos -> diff MUST be 0.0!
        let diff_0_to_2 = (&logits_a.narrow(1, 0, 3).unwrap() - &logits_b.narrow(1, 0, 3).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            diff_0_to_2, 0.0,
            "variable-length [3,1] partition leaked token 2 into positions 0..=2: max_diff={diff_0_to_2}"
        );

        // Position 3 (chunk 1 = [3..4]) IS conditioned on chunk 0 ([0..3]), so mutating token 2 MUST affect pos 3!
        let diff_pos_3 = (&logits_a.narrow(1, 3, 1).unwrap() - &logits_b.narrow(1, 3, 1).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff_pos_3 > 1e-5,
            "chunk 1 (pos 3) should attend to chunk 0 summary containing token 2"
        );

        // Also confirm eval_loss (with variable-length Eq. 1 recursive loss) succeeds cleanly!
        let loss = model.eval_loss(&[seq_a]).unwrap();
        assert!(loss.total_loss.is_finite());
        assert_eq!(loss.recursive_loss_levels, vec![1]);
    }

    #[test]
    fn h5_trainable_di_component_trains_saves_reloads_and_prunes_replaced_vars() {
        struct TrainableProjBackbone {
            proj: Linear,
            weight_var: Var,
        }
        struct EmptyState(usize);
        impl StreamState for EmptyState {
            fn memory_bytes(&self) -> usize {
                self.0 * 4
            }
            fn seq_len(&self) -> usize {
                self.0
            }
            fn clear(&mut self) {
                self.0 = 0;
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        impl SequenceBackbonePort<Tensor> for TrainableProjBackbone {
            fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
                linear_forward(&self.proj, inputs)
            }
            fn new_state(&self, _detach: bool) -> Box<dyn StreamState> {
                Box::new(EmptyState(0))
            }
            fn prefill(
                &self,
                inputs: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state.as_any_mut().downcast_mut::<EmptyState>().unwrap();
                s.0 += inputs.dim(1).map_err(map_candle_err)?;
                Ok(linear_forward(&self.proj, inputs)?.detach())
            }
            fn step(
                &self,
                next_input: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state.as_any_mut().downcast_mut::<EmptyState>().unwrap();
                s.0 += next_input.dim(1).map_err(map_candle_err)?;
                Ok(linear_forward(&self.proj, next_input)?.detach())
            }
            fn parameter_bytes(&self) -> usize {
                tensor_bytes(self.weight_var.as_tensor())
            }
        }

        type CustomBackboneBundle = (
            Box<dyn SequenceBackbonePort<Tensor>>,
            Var,
            Vec<(String, Var)>,
        );
        let make_custom = |seed: u64| -> CustomBackboneBundle {
            let mut rng = DeterministicRng::new(seed);
            let tmp_vm = VarMap::new();
            let w = normal_var(
                &tmp_vm,
                "custom_proj.weight",
                (64, 64),
                0.05,
                DType::F32,
                &Device::Cpu,
                &mut rng,
            )
            .unwrap();
            let w_var = tmp_vm
                .data()
                .lock()
                .unwrap()
                .get("custom_proj.weight")
                .unwrap()
                .clone();
            let proj = Linear::new(w, None);
            (
                Box::new(TrainableProjBackbone {
                    proj,
                    weight_var: w_var.clone(),
                }),
                w_var.clone(),
                vec![("custom_proj.weight".into(), w_var)],
            )
        };

        let mut model =
            CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 42)
                .unwrap();
        let orig_params = model.parameter_count();
        let (backbone, w_var, vars) = make_custom(101);
        model
            .set_encoder_backbone_with_vars(1, backbone, vars)
            .unwrap();

        // 1. Replaced standard backbone vars must be pruned from VarMap and parameter_count updated!
        assert!(model.parameter_count() < orig_params);
        {
            let guard = model.varmap.data().lock().unwrap();
            assert!(guard.contains_key("encoder.level_2.context_encoder.custom_proj.weight"));
            assert!(
                !guard
                    .keys()
                    .any(|k| k.starts_with("encoder.level_2.context_encoder.layers.")),
                "replaced standard encoder layers must be removed from VarMap"
            );
        }

        // 2. Normal `train_step` must update the injected trainable Var!
        let before_w = w_var
            .as_tensor()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let batch = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let opt = AdamWConfig {
            learning_rate: 1e-2,
            ..AdamWConfig::default()
        };
        for _ in 0..3 {
            model.train_step(&batch, &opt).unwrap();
        }
        let after_w = w_var
            .as_tensor()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let weight_delta = before_w
            .iter()
            .zip(after_w.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            weight_delta > 1e-4,
            "injected DI component weights were not updated by train_step: delta={weight_delta}"
        );

        // 3. Save checkpoint, reload into a fresh model with the same DI structure, and assert identical output!
        let tmp_dir = std::env::temp_dir().join("photon_crasher_di_trainable_ckpt_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        model.save_checkpoint(&tmp_dir).unwrap();

        let mut restored =
            CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 999)
                .unwrap();
        let (backbone2, _, vars2) = make_custom(202);
        restored
            .set_encoder_backbone_with_vars(1, backbone2, vars2)
            .unwrap();
        restored.load_checkpoint(&tmp_dir).unwrap();

        // Verify exact weight parity across EVERY VarMap entry (including the injected DI weight)!
        {
            let orig_data = model.varmap.data().lock().unwrap();
            let rest_data = restored.varmap.data().lock().unwrap();
            assert_eq!(orig_data.len(), rest_data.len());
            for (k, orig_v) in orig_data.iter() {
                let rest_v = rest_data
                    .get(k)
                    .unwrap_or_else(|| panic!("missing restored var '{k}'"));
                let a = orig_v
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let b = rest_v
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let diff = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0_f32, f32::max);
                assert_eq!(diff, 0.0, "restored weight mismatch for '{k}': diff={diff}");
            }
        }

        // Verify full forward_logits parity as well as greedy generation parity!
        let probe = Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6, 7, 8], (1, 8), &Device::Cpu).unwrap();
        let l1 = model.forward_logits(&probe).unwrap();
        let l2 = restored.forward_logits(&probe).unwrap();
        let logit_diff = (&l1 - &l2)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            logit_diff < 1e-6,
            "restored DI model forward_logits mismatch: max_diff={logit_diff}"
        );

        let g1 = model
            .generate_with_mode(
                &[1, 2, 3, 4],
                6,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        let g2 = restored
            .generate_with_mode(
                &[1, 2, 3, 4],
                6,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        assert_eq!(g1.generated_tokens, g2.generated_tokens);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn m1_parallel_bottom_level_decoding_matches_sequential_stochastic_sampling() {
        let cfg = PhotonConfig::tiny(); // C_1=2, C_2=2, B=4
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 314).unwrap();
        let prompt = vec![1, 2, 3, 4]; // Full meta 0 -> Meta 1 decodes 2 free chunks IN PARALLEL
        let sampling = SamplingConfig {
            temperature: 0.8,
            top_k: Some(16),
            seed: 42,
        };

        let (_, mut carry_par, obs_par, _, _) = model
            .prefill_prompt(&prompt, GenerationMode::RecGen)
            .unwrap();
        let par_out = model
            .decode_meta_context(&mut carry_par, &obs_par, &[], 4, &sampling, 4, false)
            .unwrap();

        // Sequential chunk-by-chunk reference using the exact same shifted upper_stream and position_rng
        let dec1 = &model.decoder_levels[1];
        let dec0 = &model.decoder_levels[0];
        let (_, carry_seq, _, _, _) = model
            .prefill_prompt(&prompt, GenerationMode::RecGen)
            .unwrap();
        let pref1 = dec1
            .converter
            .convert_single(&carry_seq[1])
            .unwrap()
            .detach();
        let mut s1 = dec1.decoder.new_state(true);
        let p1 = dec1.decoder.prefill(&pref1, s1.as_mut()).unwrap().detach();
        let v0 = dec1
            .final_norm
            .forward(&p1.narrow(1, dec1.converter.prefix_len() - 1, 1).unwrap())
            .unwrap()
            .detach();
        let upper_chunks = [carry_seq[0].detach(), v0];

        let mut seq_tokens = Vec::new();
        for (chunk_idx, chunk_latent) in upper_chunks.iter().enumerate() {
            let prefix = dec0
                .converter
                .convert_single(chunk_latent)
                .unwrap()
                .detach();
            let mut s0 = dec0.decoder.new_state(true);
            let p0 = dec0.decoder.prefill(&prefix, s0.as_mut()).unwrap().detach();
            let n0 = dec0.final_norm.forward(&p0).unwrap().detach();
            let mut next_logits =
                last_position_logits(&linear_forward(&model.lm_head, &n0).unwrap()).unwrap();
            for pos_in_chunk in 0..2 {
                let global_pos = 4 + chunk_idx * 2 + pos_in_chunk;
                let mut prng = CandlePhotonModel::position_rng(sampling.seed, global_pos);
                let tok = sample_next_token(&next_logits, &sampling, &mut prng).unwrap();
                seq_tokens.push(tok);
                if pos_in_chunk + 1 < 2 {
                    let t = Tensor::from_slice(&[tok], (1, 1), &Device::Cpu).unwrap();
                    let emb = model.dec_token_embedder.forward(&t).unwrap().detach();
                    let st = dec0.decoder.step(&emb, s0.as_mut()).unwrap().detach();
                    let ns = dec0.final_norm.forward(&st).unwrap().detach();
                    next_logits =
                        last_position_logits(&linear_forward(&model.lm_head, &ns).unwrap())
                            .unwrap();
                }
            }
        }
        assert_eq!(
            par_out.newly_generated, seq_tokens,
            "M1 parallel chunk decode must match sequential chunk-by-chunk stochastic sampling bit-for-bit"
        );
    }

    #[test]
    fn h5_custom_boundary_policy_and_backbone_plug_in_without_model_changes() {
        struct CountingBoundaryPolicy {
            chunk_len: usize,
            calls: Arc<AtomicUsize>,
        }
        impl BoundaryPolicyPort<Tensor> for CountingBoundaryPolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.counting_fixed".into(),
                    version: "1".into(),
                    config_fingerprint: format!("chunk_length={}", self.chunk_len),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                self.chunk_len
            }
            fn is_fixed_uniform(&self) -> bool {
                true
            }
            fn on_fixed_partition(&self, _total_len: usize, _chunk_len: usize) {
                self.calls.fetch_add(1, Ordering::SeqCst);
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(pos.saturating_sub(chunk_start) >= self.chunk_len)
            }
        }

        struct DummyState(usize);
        impl StreamState for DummyState {
            fn memory_bytes(&self) -> usize {
                self.0 * 4
            }
            fn seq_len(&self) -> usize {
                self.0
            }
            fn clear(&mut self) {
                self.0 = 0;
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        struct IdentityBackbone {
            calls: Arc<AtomicUsize>,
        }
        impl SequenceBackbonePort<Tensor> for IdentityBackbone {
            fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(inputs.clone())
            }
            fn new_state(&self, _detach: bool) -> Box<dyn StreamState> {
                Box::new(DummyState(0))
            }
            fn prefill(
                &self,
                inputs: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let s = state.as_any_mut().downcast_mut::<DummyState>().unwrap();
                s.0 += inputs.dim(1).unwrap();
                Ok(inputs.detach())
            }
            fn step(
                &self,
                next_input: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let s = state.as_any_mut().downcast_mut::<DummyState>().unwrap();
                s.0 += next_input.dim(1).unwrap();
                Ok(next_input.detach())
            }
            fn parameter_bytes(&self) -> usize {
                0
            }
        }

        let boundary_calls = Arc::new(AtomicUsize::new(0));
        let backbone_calls = Arc::new(AtomicUsize::new(0));

        let mut model =
            CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 42)
                .unwrap();
        model
            .set_boundary_policy(
                0,
                Box::new(CountingBoundaryPolicy {
                    chunk_len: 2,
                    calls: Arc::clone(&boundary_calls),
                }),
            )
            .unwrap();
        model
            .set_encoder_backbone(
                1,
                Box::new(IdentityBackbone {
                    calls: Arc::clone(&backbone_calls),
                }),
            )
            .unwrap();

        let _ = model.eval_loss(&[vec![1, 2, 3, 4, 5, 6, 7, 8]]).unwrap();
        let _ = model
            .generate_with_mode(
                &[1, 2, 3, 4],
                6,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        assert!(boundary_calls.load(Ordering::SeqCst) >= 2);
        assert!(backbone_calls.load(Ordering::SeqCst) >= 3);
    }

    #[test]
    fn photon_teacher_forced_and_rollout_training_reduce_losses() {
        for mode in [
            TrainingDecodeMode::TeacherForced,
            TrainingDecodeMode::AutoregressiveRollout,
        ] {
            let mut cfg = PhotonConfig::tiny();
            cfg.recursive_loss_weight = 0.3;
            cfg.training_decode_mode = mode;

            let mut model =
                CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();
            let batch = vec![vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]];
            let opt = AdamWConfig {
                learning_rate: 3e-3,
                ..AdamWConfig::default()
            };

            let first = model.train_step(&batch, &opt).unwrap();
            assert_eq!(first.recursive_loss_levels, vec![2]);
            let mut last = first.clone();
            for _ in 0..14 {
                last = model.train_step(&batch, &opt).unwrap();
            }
            assert!(
                last.total_loss < first.total_loss * 0.7,
                "mode={mode:?}: expected loss drop: first={first:?}, last={last:?}"
            );
        }
    }

    #[test]
    fn h4_recgen_inference_states_detach_autograd_graph_and_report_memory_breakdown() {
        let cfg = PhotonConfig::tiny();
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 99).unwrap();

        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let (mut enc_states, mut carry_latents, mut obs, prefill_peak, mut forced) = model
            .prefill_prompt(&prompt, GenerationMode::RecGen)
            .unwrap();
        let sampling = SamplingConfig::greedy();

        // Advance across 2 RecGen meta-contexts
        for step in 0..2u64 {
            let decoded = model
                .decode_meta_context(
                    &mut carry_latents,
                    &obs,
                    &forced,
                    4,
                    &sampling,
                    prompt.len() + (step as usize) * 4,
                    false,
                )
                .unwrap();
            forced.clear();
            model
                .advance_top_level(
                    &mut enc_states,
                    &mut carry_latents,
                    &mut obs,
                    &decoded.meta_tokens,
                    decoded.bottleneck_hat.as_ref(),
                    GenerationMode::RecGen,
                    step,
                )
                .unwrap();
        }

        // Every cross-block carry latent must be fully detached from the model's autograd graph!
        for (lvl_idx, latent) in carry_latents.iter().enumerate() {
            let scalar = latent.sum_all().unwrap();
            let grads = scalar.backward().unwrap();
            for var in model.varmap.all_vars() {
                assert!(
                    grads.get(var.as_tensor()).is_none(),
                    "H4 autograd leak: carry_latents[{lvl_idx}] still retains backward graph to a model Var"
                );
            }
        }

        // Memory breakdown checks:
        // 1. prefill_peak_state_bytes is STRICTLY invariant to max_new_tokens!
        let gen_rec_short = model
            .generate_with_mode(&prompt, 4, &sampling, GenerationMode::RecGen)
            .unwrap();
        let gen_rec_long = model
            .generate_with_mode(&prompt, 12, &sampling, GenerationMode::RecGen)
            .unwrap();
        let gen_hier = model
            .generate_with_mode(&prompt, 12, &sampling, GenerationMode::HierGen)
            .unwrap();
        assert!(prefill_peak > 0);
        assert_eq!(gen_rec_short.prefill_peak_state_bytes, prefill_peak);
        assert_eq!(
            gen_rec_short.prefill_peak_state_bytes,
            gen_rec_long.prefill_peak_state_bytes
        );
        assert_eq!(
            gen_rec_long.prefill_peak_state_bytes,
            gen_hier.prefill_peak_state_bytes
        );

        // 2. RecGen sheds lower encoder KV and separates actual resident bytes vs decode-required bytes!
        assert!(gen_rec_long.state_memory_bytes < gen_hier.state_memory_bytes);
        assert_eq!(
            gen_rec_long.resident_model_bytes,
            model.actual_resident_model_bytes()
        );
        assert_eq!(
            gen_hier.resident_model_bytes,
            model.actual_resident_model_bytes()
        );
        assert!(gen_rec_long.decode_required_model_bytes < gen_hier.decode_required_model_bytes);
        assert_eq!(
            gen_hier.decode_required_model_bytes,
            gen_hier.resident_model_bytes
        );
    }

    #[test]
    fn photon_checkpoint_f32_to_bf16_and_zero_generation() {
        let cfg = PhotonConfig::tiny();
        let mut model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 555).unwrap();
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

        let g_zero = model
            .generate_with_mode(
                &[1, 2, 3],
                0,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        assert!(g_zero.generated_tokens.is_empty());
        assert!(g_zero.state_memory_bytes > 0);

        let tmp_dir = std::env::temp_dir().join("photon_crasher_photon_bf16_ckpt_test");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        model.save_checkpoint(&tmp_dir).unwrap();

        let bf16 =
            CandlePhotonModel::from_checkpoint(&tmp_dir, DTypeSpec::Bf16, DeviceSpec::Cpu).unwrap();
        let g_bf16 = bf16
            .generate_with_mode(
                &[1, 2, 3, 4, 5, 6, 7, 8],
                6,
                &SamplingConfig::greedy(),
                GenerationMode::RecGen,
            )
            .unwrap();
        assert_eq!(g_bf16.generated_tokens.len(), 6);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn h5_causal_content_dependent_boundary_policy_preserves_prefix_boundaries_and_past_logits() {
        // Content-dependent boundary policy reading `prefix_states` strictly causally:
        // decides whether to close `[chunk_start, pos)` using ONLY the L2 norm of `prefix_states[:, pos-1, :]`.
        struct NormThresholdCausalPolicy {
            threshold: f32,
            max_chunk: usize,
        }
        impl BoundaryPolicyPort<Tensor> for NormThresholdCausalPolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.norm_threshold_causal".into(),
                    version: "1".into(),
                    config_fingerprint: format!(
                        "threshold_bits={:08x};max_chunk={}",
                        self.threshold.to_bits(),
                        self.max_chunk
                    ),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                2
            }
            fn should_close_chunk_causal(
                &self,
                prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                // Structural guarantee: future positions `>= pos` are NEVER present in `prefix_states`,
                // neither in logical shape NOR in its underlying Candle backing `Storage`!
                let (b, t, d) = prefix_states.dims3().map_err(map_candle_err)?;
                assert_eq!(t, pos);
                {
                    let (storage, layout) = prefix_states.storage_and_layout();
                    assert_eq!(layout.start_offset(), 0);
                    let storage_elems = match &*storage {
                        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(v)) => v.len(),
                        other => panic!("unexpected storage variant: {other:?}"),
                    };
                    assert_eq!(
                        storage_elems,
                        b * pos * d,
                        "prefix_states backing storage must contain ONLY 0..pos (zero shared future storage)"
                    );
                }
                if pos - chunk_start >= self.max_chunk {
                    return Ok(true);
                }
                let last = prefix_states
                    .narrow(1, pos - 1, 1)
                    .map_err(map_candle_err)?
                    .detach()
                    .to_dtype(DType::F32)
                    .map_err(map_candle_err)?;
                let l2_sq = last
                    .sqr()
                    .and_then(|t| t.sum_all())
                    .and_then(|t| t.to_scalar::<f32>())
                    .map_err(map_candle_err)?;
                Ok(l2_sq.sqrt() > self.threshold)
            }
        }

        let mut cfg = PhotonConfig::tiny();
        cfg.levels.truncate(1);
        cfg.levels[0].chunker_kind = ChunkerKind::MeanPoolLinear;
        cfg.levels[0].chunk_length = 4; // local_attention_span supports chunks up to len 4

        let mut model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 1337).unwrap();

        // Find two token IDs with distinct embedding L2 norms so `threshold` lies strictly between them.
        let tok_norm = |id: u32| -> f32 {
            let t = Tensor::from_slice(&[id], (1, 1), &Device::Cpu).unwrap();
            let emb = model.enc_embedder.forward(&t).unwrap().detach();
            emb.sqr()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                .sqrt()
        };
        let mut min_tok = (0u32, f32::INFINITY);
        let mut max_tok = (0u32, f32::NEG_INFINITY);
        for id in 0u32..64 {
            let n = tok_norm(id);
            if n < min_tok.1 {
                min_tok = (id, n);
            }
            if n > max_tok.1 {
                max_tok = (id, n);
            }
        }
        assert!(max_tok.1 > min_tok.1 + 1e-4);
        let threshold = 0.5 * (min_tok.1 + max_tok.1);

        model
            .set_boundary_policy(
                0,
                Box::new(NormThresholdCausalPolicy {
                    threshold,
                    max_chunk: 3,
                }),
            )
            .unwrap();

        // Sequences agree on prefix `0..3` and differ ONLY at index `t = 3` (min_tok vs max_tok).
        let seq_a = vec![1u32, 2, 3, min_tok.0, 5, 6];
        let seq_b = vec![1u32, 2, 3, max_tok.0, 5, 6];
        let t_a = Tensor::from_slice(&seq_a, (1, seq_a.len()), &Device::Cpu).unwrap();
        let t_b = Tensor::from_slice(&seq_b, (1, seq_b.len()), &Device::Cpu).unwrap();

        let x0_a = model.enc_embedder.forward(&t_a).unwrap();
        let x0_b = model.enc_embedder.forward(&t_b).unwrap();
        let part_a = CandlePhotonModel::partition_level_states(
            &model.encoder_levels[0].boundary_mode,
            model.encoder_levels[0].boundary_policy.as_ref(),
            &x0_a,
        )
        .unwrap();
        let part_b = CandlePhotonModel::partition_level_states(
            &model.encoder_levels[0].boundary_mode,
            model.encoder_levels[0].boundary_policy.as_ref(),
            &x0_b,
        )
        .unwrap();

        // 1. Content-dependent partitions MUST actually diverge after `t = 3` (at split `pos = 4`).
        assert_ne!(
            part_a, part_b,
            "content-dependent boundary policy should produce distinct partitions when token 3 crosses threshold"
        );
        // 2. Every committed boundary `<= 3` MUST remain identical between `part_a` and `part_b`.
        let boundaries_le_3 = |p: &ChunkPartition| -> Vec<usize> {
            p.chunks
                .iter()
                .map(|r| r.end)
                .filter(|&end| end <= 3)
                .collect()
        };
        assert_eq!(
            boundaries_le_3(&part_a),
            boundaries_le_3(&part_b),
            "future token 3 mutated a committed boundary <= 3"
        );

        // 3. Past logits at positions `0..=3` MUST remain invariant (within f32 GEMM rounding <= 1e-6,
        //    since changing a downstream boundary changes matmul row counts `M_l` / `len_g` by 1 row).
        let logits_a = model.forward_logits(&t_a).unwrap();
        let logits_b = model.forward_logits(&t_b).unwrap();
        let past_diff = (&logits_a.narrow(1, 0, 4).unwrap() - &logits_b.narrow(1, 0, 4).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            past_diff < 1e-6,
            "content-dependent boundary leaked token 3 into past logits 0..=3: diff={past_diff}"
        );

        // 4. Future logits `4..6` MUST reflect the different token/boundary at index 3.
        let future_diff = (&logits_a.narrow(1, 4, 2).unwrap() - &logits_b.narrow(1, 4, 2).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(future_diff > 1e-5);
    }

    #[test]
    fn h5_streaming_rejects_non_uniform_policy_at_all_levels_including_top_level_l1_p1() {
        // Reproduces GPT-6.2-Astra v3 counterexample: L=1, C_1=2, P=1 with a [1, 1] policy + MeanPoolLinear,
        // plus a lying policy claiming `is_fixed_uniform() == true`, plus L=2 top-level non-uniform policy.
        struct SplitEveryOnePolicy;
        impl BoundaryPolicyPort<Tensor> for SplitEveryOnePolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.split_every_one".into(),
                    version: "1".into(),
                    config_fingerprint: "span=1".into(),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                2
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start >= 1)
            }
        }

        struct MismatchedUniformChunkLenPolicy;
        impl BoundaryPolicyPort<Tensor> for MismatchedUniformChunkLenPolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.mismatched_fixed".into(),
                    version: "1".into(),
                    config_fingerprint: "chunk_length=1".into(),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                1 // mismatches level_cfg.chunk_length == 2
            }
            fn is_fixed_uniform(&self) -> bool {
                true
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start >= 1)
            }
        }

        // Case A & B: L=1, C_1=2, P=1 (matched dims so RecGen reaches policy validation too)
        for (label, policy) in [
            (
                "L=1 non-uniform",
                Box::new(SplitEveryOnePolicy) as Box<dyn BoundaryPolicyPort<Tensor>>,
            ),
            (
                "L=1 mismatched uniform chunk_length",
                Box::new(MismatchedUniformChunkLenPolicy) as Box<dyn BoundaryPolicyPort<Tensor>>,
            ),
        ] {
            let mut cfg = PhotonConfig::tiny();
            cfg.base_embed_dim = 64;
            cfg.decoder_token_embed_dim = 64;
            cfg.levels.truncate(1);
            cfg.levels[0].chunker_kind = ChunkerKind::MeanPoolLinear;

            let mut model =
                CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 7).unwrap();
            model.set_boundary_policy(0, policy).unwrap();

            for mode in [GenerationMode::HierGen, GenerationMode::RecGen] {
                assert!(
                    matches!(
                        model.generate_with_mode(&[1], 4, &SamplingConfig::greedy(), mode),
                        Err(DomainError::InvalidChunkPartition(_))
                    ),
                    "{label} ({mode:?}): generate_with_mode must reject non-uniform policy even at P=1"
                );
                assert!(
                    matches!(
                        model.next_token_logits(&[1], mode),
                        Err(DomainError::InvalidChunkPartition(_))
                    ),
                    "{label} ({mode:?}): next_token_logits must reject non-uniform policy"
                );
                assert!(
                    matches!(
                        model.stream_eval_logits_from_start(&[1, 2, 3, 4], mode),
                        Err(DomainError::InvalidChunkPartition(_))
                    ),
                    "{label} ({mode:?}): stream_eval_logits_from_start must reject non-uniform policy"
                );
            }
        }

        // Case C: L=2, P=1 with non-uniform policy ONLY on top level (level_idx = 1)
        let mut cfg_l2 = PhotonConfig::tiny();
        cfg_l2.levels[1].chunker_kind = ChunkerKind::MeanPoolLinear;
        let mut model_l2 =
            CandlePhotonModel::new(cfg_l2, DTypeSpec::F32, DeviceSpec::Cpu, 9).unwrap();
        model_l2
            .set_boundary_policy(1, Box::new(SplitEveryOnePolicy))
            .unwrap();
        for mode in [GenerationMode::HierGen, GenerationMode::RecGen] {
            assert!(matches!(
                model_l2.generate_with_mode(&[1], 6, &SamplingConfig::greedy(), mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
            assert!(matches!(
                model_l2.next_token_logits(&[1], mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
            assert!(matches!(
                model_l2.stream_eval_logits_from_start(&[1, 2, 3, 4], mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
        }
    }

    #[test]
    fn h5_failed_di_setter_leaves_model_varmap_logits_and_optimizer_identical_to_control() {
        struct NoopState;
        impl StreamState for NoopState {
            fn memory_bytes(&self) -> usize {
                0
            }
            fn seq_len(&self) -> usize {
                0
            }
            fn clear(&mut self) {}
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        struct NoopBackbone;
        impl SequenceBackbonePort<Tensor> for NoopBackbone {
            fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
                Ok(inputs.clone())
            }
            fn new_state(&self, _detach: bool) -> Box<dyn StreamState> {
                Box::new(NoopState)
            }
            fn prefill(
                &self,
                inputs: &Tensor,
                _state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                Ok(inputs.detach())
            }
            fn step(
                &self,
                next_input: &Tensor,
                _state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                Ok(next_input.detach())
            }
            fn parameter_bytes(&self) -> usize {
                0
            }
        }

        let cfg = PhotonConfig::tiny();
        let mut model =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();
        let mut control = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();

        let batch = vec![vec![1, 2, 3, 4, 5, 6, 7, 8]];
        let opt = AdamWConfig {
            learning_rate: 1e-2,
            ..AdamWConfig::default()
        };
        // Populate active AdamW optimizer moments on both models.
        model.train_step(&batch, &opt).unwrap();
        control.train_step(&batch, &opt).unwrap();

        let dummy_var = || Var::zeros((4, 4), DType::F32, &Device::Cpu).unwrap();

        // 1. Valid first var followed by empty second var name -> Err
        assert!(
            model
                .set_encoder_backbone_with_vars(
                    1,
                    Box::new(NoopBackbone),
                    vec![("ok_first".into(), dummy_var()), ("".into(), dummy_var())],
                )
                .is_err()
        );
        // 2. Duplicate var name within new_vars -> Err
        assert!(
            model
                .set_encoder_backbone_with_vars(
                    1,
                    Box::new(NoopBackbone),
                    vec![("dup".into(), dummy_var()), ("dup".into(), dummy_var())],
                )
                .is_err()
        );
        // 3. Exact prefix with empty suffix -> Err
        assert!(
            model
                .set_encoder_backbone_with_vars(
                    1,
                    Box::new(NoopBackbone),
                    vec![("encoder.level_2.context_encoder.".into(), dummy_var())],
                )
                .is_err()
        );

        let assert_varmaps_identical = |a: &VarMap, b: &VarMap, phase: &str| {
            let ga = a.data().lock().unwrap();
            let gb = b.data().lock().unwrap();
            assert_eq!(ga.len(), gb.len(), "{phase}: VarMap length diverged");
            for (k, va) in ga.iter() {
                let vb = gb
                    .get(k)
                    .unwrap_or_else(|| panic!("{phase}: missing var '{k}' in control"));
                let xa = va
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let xb = vb
                    .as_tensor()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                let diff = xa
                    .iter()
                    .zip(xb.iter())
                    .map(|(u, v)| (u - v).abs())
                    .fold(0.0_f32, f32::max);
                assert_eq!(diff, 0.0, "{phase}: weight mismatch for '{k}': diff={diff}");
            }
        };

        assert_varmaps_identical(&model.varmap, &control.varmap, "after failed DI setters");

        // Forward logits must remain bit-for-bit identical to control.
        let probe = Tensor::from_slice(&[1u32, 2, 3, 4, 5, 6, 7, 8], (1, 8), &Device::Cpu).unwrap();
        let lm = model.forward_logits(&probe).unwrap();
        let lc = control.forward_logits(&probe).unwrap();
        let logit_diff = (&lm - &lc)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(logit_diff, 0.0, "failed DI setter altered forward_logits");

        // Next train_step must match control bit-for-bit (proving AdamW moments were NOT reset).
        let step_m = model.train_step(&batch, &opt).unwrap();
        let step_c = control.train_step(&batch, &opt).unwrap();
        assert_eq!(step_m.total_loss, step_c.total_loss);
        assert_varmaps_identical(&model.varmap, &control.varmap, "after next train_step");
    }

    #[test]
    fn h4_partial_prompt_prefill_peak_includes_local_kv_and_excludes_training_only_weights() {
        let cfg = PhotonConfig::tiny(); // L=2, C_1=2, C_2=2, B=4
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 1234).unwrap();
        let sampling = SamplingConfig::greedy();

        // 1. Counterexample P=1, max_new_tokens=0 MUST report non-zero prefill_peak_state_bytes!
        for mode in [GenerationMode::RecGen, GenerationMode::HierGen] {
            let g0 = model.generate_with_mode(&[1], 0, &sampling, mode).unwrap();
            assert!(
                g0.prefill_peak_state_bytes > 0,
                "P=1, max_new_tokens=0 ({mode:?}) must include local decoder KV in prefill_peak_state_bytes"
            );
            assert_eq!(g0.prefill_peak_state_bytes, g0.state_memory_bytes);
        }

        // 2. Across ALL partial and full prompt lengths P=1..=6, prefill_peak_state_bytes is
        //    STRICTLY invariant to max_new_tokens in {0, 1, 2, 8}!
        for p_len in 1usize..=6 {
            let prompt: Vec<u32> = (1..=p_len).map(|i| i as u32).collect();
            for mode in [GenerationMode::RecGen, GenerationMode::HierGen] {
                let base_peak = model
                    .generate_with_mode(&prompt, 0, &sampling, mode)
                    .unwrap()
                    .prefill_peak_state_bytes;
                assert!(
                    base_peak > 0,
                    "P={p_len}, {mode:?}: prefill peak must be > 0"
                );
                for max_new in [1usize, 2, 8] {
                    let peak = model
                        .generate_with_mode(&prompt, max_new, &sampling, mode)
                        .unwrap()
                        .prefill_peak_state_bytes;
                    assert_eq!(
                        peak, base_peak,
                        "P={p_len}, {mode:?}, max_new={max_new}: prefill_peak_state_bytes drifted from max_new=0 ({base_peak} vs {peak})"
                    );
                }
            }
        }

        // 3. decode_required_model_bytes excludes training-only `dec_to_base_rec_proj`,
        //    `custom.recursive_loss.*`, and DI lower boundary vars under RecGen!
        let mut cfg_rec = PhotonConfig::tiny(); // base=32 != dec=64
        cfg_rec.include_token_level_recursive_loss = true; // creates dec_to_base_rec_proj [32, 64]
        let mut m_rec =
            CandlePhotonModel::new(cfg_rec, DTypeSpec::F32, DeviceSpec::Cpu, 55).unwrap();
        let proj_bytes = 32 * 64 * 4;
        assert_eq!(
            m_rec.actual_resident_model_bytes()
                - m_rec.decode_required_model_bytes(GenerationMode::HierGen),
            proj_bytes,
            "HierGen decode_required_model_bytes must exclude training-only dec_to_base_rec_proj"
        );

        let rec_before_di = m_rec.decode_required_model_bytes(GenerationMode::RecGen);
        let hier_before_di = m_rec.decode_required_model_bytes(GenerationMode::HierGen);
        let resident_before_di = m_rec.actual_resident_model_bytes();

        // Register a lower-level DI boundary var (`encoder.level_1.boundary.router.weight`, 16x16 F32 = 1024B)
        let boundary_var = Var::zeros((16, 16), DType::F32, &Device::Cpu).unwrap();
        let boundary_bytes = tensor_bytes(boundary_var.as_tensor());
        m_rec
            .set_boundary_policy_with_vars(
                0,
                Box::new(FixedChunkPolicy { chunk_length: 2 }),
                vec![("router.weight".into(), boundary_var)],
            )
            .unwrap();

        // Register a custom recursive loss var (`custom.recursive_loss.metric.weight`, 8x8 F32 = 256B)
        let loss_var = Var::zeros((8, 8), DType::F32, &Device::Cpu).unwrap();
        let loss_bytes = tensor_bytes(loss_var.as_tensor());
        m_rec
            .set_recursive_loss_with_vars(
                Box::new(CandleRecursiveLoss::new(m_rec.config.recursive_loss_kind)),
                vec![("metric.weight".into(), loss_var)],
            )
            .unwrap();

        assert_eq!(
            m_rec.actual_resident_model_bytes(),
            resident_before_di + boundary_bytes + loss_bytes
        );
        // Under HierGen: boundary var on level 1 IS retained, training-only recursive loss var is EXCLUDED.
        assert_eq!(
            m_rec.decode_required_model_bytes(GenerationMode::HierGen),
            hier_before_di + boundary_bytes
        );
        // Under RecGen: BOTH lower-level boundary var AND training-only recursive loss var are EXCLUDED!
        assert_eq!(
            m_rec.decode_required_model_bytes(GenerationMode::RecGen),
            rec_before_di
        );
    }

    #[test]
    fn stream_eval_logits_from_start_rejects_out_of_vocab_and_overlong_inputs() {
        let cfg = PhotonConfig::tiny(); // vocab_size=256, max_seq_len=64, meta_len=4
        let model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 11).unwrap();

        // Out-of-vocab token at the FINAL position of a valid meta-multiple sequence MUST fail!
        let err_oov = model
            .stream_eval_logits_from_start(&[1, 2, 3, 999], GenerationMode::HierGen)
            .unwrap_err();
        assert!(
            matches!(&err_oov, DomainError::InvalidInput(msg) if msg.contains("vocab_size")),
            "expected InvalidInput for out-of-vocab token id, got: {err_oov:?}"
        );
        // Sequence longer than configured max_seq_len MUST fail!
        let overlong_len =
            model.config().max_seq_len + model.config().meta_context_length().unwrap();
        let too_long = vec![1u32; overlong_len];
        let err_len = model
            .stream_eval_logits_from_start(&too_long, GenerationMode::HierGen)
            .unwrap_err();
        assert!(
            matches!(&err_len, DomainError::InvalidInput(msg) if msg.contains("max_seq_len")),
            "expected InvalidInput for overlong sequence, got: {err_len:?}"
        );
    }

    #[test]
    fn h5_dynamic_single_token_partition_runs_at_full_max_seq_len_and_rejects_out_of_order_chunks()
    {
        struct AlwaysSplitOnePolicy;
        impl BoundaryPolicyPort<Tensor> for AlwaysSplitOnePolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.always_split_one".into(),
                    version: "1".into(),
                    config_fingerprint: "span=1".into(),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                2
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start >= 1)
            }
        }

        // 1. Dynamic 1-token chunking over a FULL `max_seq_len` sequence (`max_seq_len = 256`, `C_1 = 2`,
        //    producing 256 chunks > old `256 / 2 + 4 = 132`) must succeed cleanly within encoder RoPE!
        let mut cfg = PhotonConfig::tiny();
        cfg.levels.truncate(1);
        cfg.levels[0].chunker_kind = ChunkerKind::MeanPoolLinear;
        let full_len = cfg.max_seq_len;
        let vocab = cfg.vocab_size;

        let mut model = CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 21).unwrap();
        model
            .set_boundary_policy(0, Box::new(AlwaysSplitOnePolicy))
            .unwrap();

        let full_seq: Vec<u32> = (0..full_len).map(|i| (i % 16) as u32 + 1).collect();
        let tokens_t = Tensor::from_slice(&full_seq, (1, full_len), &Device::Cpu).unwrap();
        let logits = model.forward_logits(&tokens_t).unwrap();
        assert_eq!(logits.dims(), &[1, full_len, vocab]);

        // 2. Forged out-of-order `ChunkPartition` `[2..4), [0..2)` MUST fail `is_uniform_with`,
        //    `is_uniform`, `validate`, `ContextChunkerPort::chunk`, and `RecursiveLossPort`!
        let forged = ChunkPartition {
            total_len: 4,
            chunks: vec![
                ChunkRange { start: 2, end: 4 },
                ChunkRange { start: 0, end: 2 },
            ],
        };
        assert!(!forged.is_uniform_with(2));
        assert!(!forged.is_uniform());
        assert!(forged.validate().is_err());

        let states = Tensor::zeros((1, 4, 32), DType::F32, &Device::Cpu).unwrap();
        assert!(
            model.encoder_levels[0]
                .chunker
                .chunk(&states, &forged)
                .is_err()
        );
        assert!(
            model
                .recursive_loss_fn
                .compute_partitioned(
                    &states,
                    &states,
                    &forged,
                    false,
                    model.config.recursive_loss_reduction,
                    4,
                )
                .is_err()
        );
    }

    #[test]
    fn h5_frozen_boundary_mode_rejects_mutating_policy_and_checkpoint_mismatch() {
        // 1. Reproduces GPT-6.2-Astra v5 Counterexample 1:
        //    A fixed policy whose `nominal_chunk_length()` starts at 1 and flips its internal
        //    `AtomicUsize` to 2 inside `on_fixed_partition` MUST remain frozen at chunk_length=1
        //    across repeated forward passes AND MUST be rejected by all streaming entrypoints!
        struct MutatingFixedPolicy {
            len: Arc<AtomicUsize>,
        }
        impl BoundaryPolicyPort<Tensor> for MutatingFixedPolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: "test.mutating_fixed".into(),
                    version: "1".into(),
                    config_fingerprint: format!("chunk_length={}", self.len.load(Ordering::SeqCst)),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                self.len.load(Ordering::SeqCst)
            }
            fn is_fixed_uniform(&self) -> bool {
                true
            }
            fn on_fixed_partition(&self, _total_len: usize, _chunk_len: usize) {
                // Attempt to mutate chunk_length from 1 -> 2 after the first forward pass!
                self.len.store(2, Ordering::SeqCst);
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start >= self.len.load(Ordering::SeqCst))
            }
        }

        let mut cfg = PhotonConfig::tiny();
        cfg.base_embed_dim = 64;
        cfg.decoder_token_embed_dim = 64;
        cfg.levels.truncate(1);
        cfg.levels[0].chunker_kind = ChunkerKind::MeanPoolLinear; // C_1 = 2

        let atomic_len = Arc::new(AtomicUsize::new(1));
        let mut model =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 31).unwrap();
        model
            .set_boundary_policy(
                0,
                Box::new(MutatingFixedPolicy {
                    len: Arc::clone(&atomic_len),
                }),
            )
            .unwrap();

        let seq = Tensor::from_slice(&[1u32, 2, 3, 4], (1, 4), &Device::Cpu).unwrap();
        let logits_first = model.forward_logits(&seq).unwrap();
        // Confirm the policy's interior mutability actually flipped to 2 during the first forward pass.
        assert_eq!(atomic_len.load(Ordering::SeqCst), 2);
        // Second forward pass MUST still use the frozen chunk_length=1 (bit-for-bit identical logits!).
        let logits_second = model.forward_logits(&seq).unwrap();
        let drift = (&logits_first - &logits_second)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            drift, 0.0,
            "interior-mutating policy altered fixed chunk length between forward calls"
        );
        // Even though `atomic_len` now reads 2 == level_cfg.chunk_length, streaming MUST reject
        // because the binding-time frozen rule is FixedUniform { chunk_length: 1 } != 2!
        for mode in [GenerationMode::HierGen, GenerationMode::RecGen] {
            assert!(matches!(
                model.generate_with_mode(&[1, 2], 4, &SamplingConfig::greedy(), mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
            assert!(matches!(
                model.next_token_logits(&[1, 2], mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
            assert!(matches!(
                model.stream_eval_logits_from_start(&[1, 2, 3, 4], mode),
                Err(DomainError::InvalidChunkPartition(_))
            ));
        }

        // 2. Reproduces GPT-6.2-Astra v5 Counterexample 2:
        //    Inject built-in zero-weight `FixedChunkPolicy { chunk_length: 1 }` on a `C_1 = 2` model,
        //    train and save checkpoint -> `from_checkpoint` and default `load_checkpoint` MUST reject
        //    silent boundary-rule drift, while a model with matching `FixedChunkPolicy { chunk_length: 1 }`
        //    restores cleanly with bit-for-bit identical forward_logits!
        let mut m_fixed1 =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 41).unwrap();
        m_fixed1
            .set_boundary_policy(0, Box::new(FixedChunkPolicy { chunk_length: 1 }))
            .unwrap();
        m_fixed1
            .train_step(
                &[vec![1, 2, 3, 4]],
                &AdamWConfig {
                    learning_rate: 1e-3,
                    ..AdamWConfig::default()
                },
            )
            .unwrap();

        let ckpt_dir = std::env::temp_dir().join("photon_crasher_boundary_mode_ckpt_test");
        let _ = std::fs::remove_dir_all(&ckpt_dir);
        m_fixed1.save_checkpoint(&ckpt_dir).unwrap();

        // Standard `from_checkpoint` binds default C_1=2 -> MUST reject!
        assert!(matches!(
            CandlePhotonModel::from_checkpoint(&ckpt_dir, DTypeSpec::F32, DeviceSpec::Cpu),
            Err(DomainError::Checkpoint(_))
        ));

        // Default model (C_1=2) calling `load_checkpoint` -> MUST reject without mutating weights!
        let mut m_default =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 99).unwrap();
        let before_default = m_default.forward_logits(&seq).unwrap();
        assert!(matches!(
            m_default.load_checkpoint(&ckpt_dir),
            Err(DomainError::Checkpoint(_))
        ));
        let after_default = m_default.forward_logits(&seq).unwrap();
        let default_diff = (&before_default - &after_default)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(default_diff, 0.0);

        // Model with matching `FixedChunkPolicy { chunk_length: 1 }` restores cleanly & identically!
        let mut m_restored =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 777).unwrap();
        m_restored
            .set_boundary_policy(0, Box::new(FixedChunkPolicy { chunk_length: 1 }))
            .unwrap();
        m_restored.load_checkpoint(&ckpt_dir).unwrap();
        let ref_logits = m_fixed1.forward_logits(&seq).unwrap();
        let rest_logits = m_restored.forward_logits(&seq).unwrap();
        let restore_diff = (&ref_logits - &rest_logits)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(restore_diff, 0.0);

        // 3. Same checkpoint boundary-rule protection for zero-weight `DynamicCausal` policies,
        //    INCLUDING rejecting reloads between TWO DISTINCT dynamic policies (Astra v6 counterexample)!
        struct DynSpanPolicy {
            rule_id: &'static str,
            span: usize,
        }
        impl BoundaryPolicyPort<Tensor> for DynSpanPolicy {
            fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
                BoundaryPolicyDescriptor {
                    rule_id: self.rule_id.into(),
                    version: "1".into(),
                    config_fingerprint: format!("span={}", self.span),
                }
            }
            fn nominal_chunk_length(&self) -> usize {
                2
            }
            fn should_close_chunk_causal(
                &self,
                _prefix_states: &Tensor,
                chunk_start: usize,
                pos: usize,
            ) -> DomainResult<bool> {
                Ok(pos - chunk_start == self.span)
            }
        }
        let mut m_dyn =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 51).unwrap();
        m_dyn
            .set_boundary_policy(
                0,
                Box::new(DynSpanPolicy {
                    rule_id: "test.dyn_span",
                    span: 3,
                }),
            )
            .unwrap();
        let dyn_dir = std::env::temp_dir().join("photon_crasher_dynamic_boundary_ckpt_test");
        let _ = std::fs::remove_dir_all(&dyn_dir);
        m_dyn.save_checkpoint(&dyn_dir).unwrap();
        assert!(matches!(
            CandlePhotonModel::from_checkpoint(&dyn_dir, DTypeSpec::F32, DeviceSpec::Cpu),
            Err(DomainError::Checkpoint(_))
        ));

        // 3a. Loading into a DIFFERENT dynamic rule (`split_every_one`, span=1 -> [1,1,1,1]) MUST fail
        //     BEFORE mutating any weights!
        let mut m_dyn_wrong_rule =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 601).unwrap();
        m_dyn_wrong_rule
            .set_boundary_policy(
                0,
                Box::new(DynSpanPolicy {
                    rule_id: "test.split_every_one",
                    span: 1,
                }),
            )
            .unwrap();
        let wrong_rule_before = m_dyn_wrong_rule.forward_logits(&seq).unwrap();
        assert!(matches!(
            m_dyn_wrong_rule.load_checkpoint(&dyn_dir),
            Err(DomainError::Checkpoint(_))
        ));
        let wrong_rule_after = m_dyn_wrong_rule.forward_logits(&seq).unwrap();
        assert_eq!(
            (&wrong_rule_before - &wrong_rule_after)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            0.0,
            "failed cross-policy load_checkpoint must not mutate target model weights"
        );

        // 3b. Loading into the SAME rule_id with a DIFFERENT config_fingerprint (`span=2` vs `span=3`)
        //     MUST ALSO fail before mutating weights!
        let mut m_dyn_wrong_cfg =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 602).unwrap();
        m_dyn_wrong_cfg
            .set_boundary_policy(
                0,
                Box::new(DynSpanPolicy {
                    rule_id: "test.dyn_span",
                    span: 2,
                }),
            )
            .unwrap();
        assert!(matches!(
            m_dyn_wrong_cfg.load_checkpoint(&dyn_dir),
            Err(DomainError::Checkpoint(_))
        ));

        // 3c. Loading into a model with the EXACT SAME dynamic descriptor (`test.dyn_span`, `span=3`) succeeds!
        let mut m_dyn_restored =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 888).unwrap();
        m_dyn_restored
            .set_boundary_policy(
                0,
                Box::new(DynSpanPolicy {
                    rule_id: "test.dyn_span",
                    span: 3,
                }),
            )
            .unwrap();
        m_dyn_restored.load_checkpoint(&dyn_dir).unwrap();
        let dyn_diff = (&m_dyn.forward_logits(&seq).unwrap()
            - &m_dyn_restored.forward_logits(&seq).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(dyn_diff, 0.0);

        // 4. Legacy pre-metadata checkpoint (no `boundary_modes` in `config.json`):
        //    default `from_checkpoint` and `load_checkpoint` MUST fail closed; explicit
        //    `from_legacy_fixed_checkpoint` / `load_legacy_fixed_checkpoint` loads & migrates cleanly!
        let m_std =
            CandlePhotonModel::new(cfg.clone(), DTypeSpec::F32, DeviceSpec::Cpu, 61).unwrap();
        let legacy_dir = std::env::temp_dir().join("photon_crasher_legacy_fixed_ckpt_test");
        let migrated_dir = std::env::temp_dir().join("photon_crasher_migrated_fixed_ckpt_test");
        let _ = std::fs::remove_dir_all(&legacy_dir);
        let _ = std::fs::remove_dir_all(&migrated_dir);
        std::fs::create_dir_all(&legacy_dir).unwrap();
        // Write legacy flat `config.json` (pure PhotonConfig without `boundary_modes`) + `model.safetensors`.
        std::fs::write(
            legacy_dir.join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();
        m_std
            .varmap
            .save(legacy_dir.join("model.safetensors"))
            .unwrap();

        assert!(matches!(
            CandlePhotonModel::from_checkpoint(&legacy_dir, DTypeSpec::F32, DeviceSpec::Cpu),
            Err(DomainError::Checkpoint(_))
        ));
        let mut m_std_inplace =
            CandlePhotonModel::new(cfg, DTypeSpec::F32, DeviceSpec::Cpu, 62).unwrap();
        assert!(matches!(
            m_std_inplace.load_checkpoint(&legacy_dir),
            Err(DomainError::Checkpoint(_))
        ));

        let m_legacy_loaded = CandlePhotonModel::from_legacy_fixed_checkpoint(
            &legacy_dir,
            DTypeSpec::F32,
            DeviceSpec::Cpu,
        )
        .unwrap();
        let legacy_diff = (&m_std.forward_logits(&seq).unwrap()
            - &m_legacy_loaded.forward_logits(&seq).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(legacy_diff, 0.0);

        // Migrate by saving with `save_checkpoint`; standard `from_checkpoint` now succeeds!
        m_legacy_loaded.save_checkpoint(&migrated_dir).unwrap();
        let m_migrated =
            CandlePhotonModel::from_checkpoint(&migrated_dir, DTypeSpec::F32, DeviceSpec::Cpu)
                .unwrap();
        let mig_diff = (&m_std.forward_logits(&seq).unwrap()
            - &m_migrated.forward_logits(&seq).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(mig_diff, 0.0);

        let _ = std::fs::remove_dir_all(&ckpt_dir);
        let _ = std::fs::remove_dir_all(&dyn_dir);
        let _ = std::fs::remove_dir_all(&legacy_dir);
        let _ = std::fs::remove_dir_all(&migrated_dir);
    }

    #[test]
    fn h4_shrinking_di_intermediate_decoder_captures_pre_compression_prefill_peak() {
        // Reproduces GPT-6.2-Astra v6 Medium finding: an intermediate DI decoder (`L=2, C_2=2`)
        // whose `StreamState::memory_bytes()` peaks at 999_999 bytes right after `prefill` and
        // compresses down to 64 bytes on `step`. Both `max_new_tokens=0` and `max_new_tokens=2`
        // at `P=1` MUST report the true pre-compression peak (999_999)!
        struct CompressingState {
            bytes: usize,
            len: usize,
        }
        impl StreamState for CompressingState {
            fn memory_bytes(&self) -> usize {
                self.bytes
            }
            fn seq_len(&self) -> usize {
                self.len
            }
            fn clear(&mut self) {
                self.bytes = 0;
                self.len = 0;
            }
            fn as_any_mut(&mut self) -> &mut dyn Any {
                self
            }
        }
        struct CompressingDecoderBackbone {
            init_bytes: usize,
            prefill_bytes: usize,
            compressed_bytes: usize,
        }
        impl SequenceBackbonePort<Tensor> for CompressingDecoderBackbone {
            fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
                Ok(inputs.clone())
            }
            fn new_state(&self, _detach: bool) -> Box<dyn StreamState> {
                Box::new(CompressingState {
                    bytes: self.init_bytes,
                    len: 0,
                })
            }
            fn prefill(
                &self,
                inputs: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state
                    .as_any_mut()
                    .downcast_mut::<CompressingState>()
                    .unwrap();
                s.len += inputs.dim(1).map_err(map_candle_err)?;
                s.bytes = self.prefill_bytes;
                Ok(inputs.detach())
            }
            fn step(
                &self,
                next_input: &Tensor,
                state: &mut dyn StreamState,
            ) -> DomainResult<Tensor> {
                let s = state
                    .as_any_mut()
                    .downcast_mut::<CompressingState>()
                    .unwrap();
                s.len += next_input.dim(1).map_err(map_candle_err)?;
                // Shrinks drastically on step()!
                s.bytes = self.compressed_bytes;
                Ok(next_input.detach())
            }
            fn parameter_bytes(&self) -> usize {
                0
            }
        }

        // Case A: pre-allocation peak at `new_state()` (`2_000_000 -> 999_999 -> 64`) on BOTH
        // intermediate decoder (`level_idx = 1`) AND bottom token decoder (`level_idx = 0`), plus
        // Case B: peak after `prefill()` (`0 -> 999_999 -> 64`) on intermediate decoder!
        const INIT_PEAK: usize = 2_000_000;
        const PREFILL_PEAK: usize = 999_999;
        let sampling = SamplingConfig::greedy();

        for (label, level_idx, init_b, prefill_b, expected_peak) in [
            (
                "intermediate new_state peak",
                1usize,
                INIT_PEAK,
                PREFILL_PEAK,
                INIT_PEAK,
            ),
            (
                "bottom new_state peak",
                0usize,
                INIT_PEAK,
                PREFILL_PEAK,
                INIT_PEAK,
            ),
            (
                "intermediate prefill peak",
                1usize,
                0usize,
                PREFILL_PEAK,
                PREFILL_PEAK,
            ),
        ] {
            let mut model =
                CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 73)
                    .unwrap();
            model
                .set_decoder_backbone(
                    level_idx,
                    Box::new(CompressingDecoderBackbone {
                        init_bytes: init_b,
                        prefill_bytes: prefill_b,
                        compressed_bytes: 64,
                    }),
                )
                .unwrap();

            for mode in [GenerationMode::RecGen, GenerationMode::HierGen] {
                let g0 = model.generate_with_mode(&[1], 0, &sampling, mode).unwrap();
                let g2 = model.generate_with_mode(&[1], 2, &sampling, mode).unwrap();
                assert_eq!(
                    g0.prefill_peak_state_bytes, expected_peak,
                    "{label} ({mode:?}, max_new=0) missed prefill state peak"
                );
                assert_eq!(
                    g2.prefill_peak_state_bytes, expected_peak,
                    "{label} ({mode:?}, max_new=2) missed prefill state peak"
                );
                assert!(g0.state_memory_bytes >= expected_peak);
            }
        }
    }
}
