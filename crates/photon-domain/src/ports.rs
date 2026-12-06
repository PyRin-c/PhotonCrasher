use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::GenerationMode;
use crate::error::{DomainError, DomainResult};
use crate::types::{
    AdamWConfig, BoundaryPolicyDescriptor, ChunkPartition, GenerationResult, LossBreakdown,
    ModelArchitectureKind, RecursiveLossReduction, SamplingConfig,
};

/// Metadata describing the active compute backend adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendDescriptor {
    pub name: String,
    pub device: String,
    pub supports_gpu: bool,
}

/// Theoretical global/local KV-cache footprint summary derived from Section 2.3.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheComplexity {
    /// Total global cached latent units under HierGen: `sum_{l=1}^L M_l`.
    pub hiergen_global_units: usize,
    /// Total global cached latent units under RecGen: `M_L` (coarsest level only).
    pub recgen_global_units: usize,
    /// Per-level bounded local decoder KV window `R_l + C_l`.
    pub local_window_spans: Vec<usize>,
}

/// Clean-architecture port for compute backend metadata & lifecycle.
pub trait ComputeBackendPort: Send + Sync {
    fn descriptor(&self) -> BackendDescriptor;
}

/// Extension Point 1: Strictly prefix-causal policy determining chunk boundaries.
///
/// # Causal, Binding, & Canonical Enforcement by Construction
/// Unlike an unrestricted whole-sequence partitioner (which could peek at future states or return
/// out-of-order ranges), `BoundaryPolicyPort` enforces three structural invariants:
/// - **Freeze-at-binding**: `is_fixed_uniform()` and `nominal_chunk_length()` are sampled **once**
///   when a policy is bound to an encoder level (`CandlePhotonModel::new` / `set_boundary_policy*`)
///   and persisted in checkpoint metadata. Interior mutability inside a policy (e.g. mutating an
///   `AtomicUsize` inside `on_fixed_partition`) cannot switch fixed vs dynamic mode or alter the
///   bound chunk length between training, streaming inference, and checkpoint restoration.
/// - **Canonical fixed uniform mode (`is_fixed_uniform() == true`)**: the model ITSELF constructs
///   canonical ordered `ChunkPartition::fixed(total_len, bound_chunk_length)` directly (never
///   trusting external chunk ranges) and invokes `on_fixed_partition` only as a read-only hook.
/// - **Isolated dynamic causal mode (`is_fixed_uniform() == false`)**: at each candidate split
///   `pos` (`1 <= pos < total_len`), the caller materializes a **freshly allocated, detached,
///   contiguous** tensor containing ONLY `states[:, 0..pos, :]` (zero shared storage with
///   `states[:, pos..]`, no `total_len` passed) and invokes `should_close_chunk_causal`.
///
/// # Pure-Function / No-Side-Channel Contract for Dynamic Policies
/// Because hierarchical encoders evaluate levels bottom-up (`level 1` completes its partition
/// before `level 2` evaluates `pos = 1`), buffer isolation guarantees strict autoregressive
/// prefix-causality for **stateless / pure** (or read-only parameterized) policies. Dynamic
/// implementations MUST NOT use shared mutable side channels (`Arc<Mutex<_>>`, `Atomic*`, globals,
/// or thread-local storage) to propagate information from later positions (`pos' > pos`) or from
/// a lower level's later positions into earlier boundary decisions or higher-level boundary policies.
pub trait BoundaryPolicyPort<Tensor = ()>: Send + Sync {
    /// Stable rule descriptor `(rule_id, version, config_fingerprint)` uniquely identifying this
    /// policy's boundary rule and all split-affecting configuration parameters.
    ///
    /// Sampled ONCE at binding time (`CandlePhotonModel::new` / `set_boundary_policy*`), saved
    /// in checkpoint metadata, and matched strictly before loading weights.
    fn policy_descriptor(&self) -> BoundaryPolicyDescriptor;

    /// Nominal chunk length `C_l` used for capacity budgeting and uniform streaming checks.
    fn nominal_chunk_length(&self) -> usize;

    /// Returns `true` ONLY for uniform fixed-length policies.
    ///
    /// When `true`, the model constructs canonical `ChunkPartition::fixed` itself; dynamic
    /// variable-length policies MUST return `false` (the default).
    fn is_fixed_uniform(&self) -> bool {
        false
    }

    /// Optional read-only observation hook invoked whenever the model constructs a canonical
    /// fixed uniform partition (`is_fixed_uniform() == true`). Cannot alter chunk ranges.
    fn on_fixed_partition(&self, _total_len: usize, _chunk_len: usize) {}

    /// Strictly prefix-causal boundary decision at candidate split `pos` (`1 <= pos < total_len`).
    ///
    /// - `prefix_states` is a freshly allocated, detached, contiguous buffer containing ONLY
    ///   `states[:, 0..pos, :]` (no shared backing storage with future positions `>= pos`).
    /// - `chunk_start` is the start index of the currently open chunk (`0 <= chunk_start < pos`).
    /// - Returns `Ok(true)` to close `[chunk_start, pos)` and open a new chunk at `pos`, or
    ///   `Ok(false)` to keep extending the current chunk.
    fn should_close_chunk_causal(
        &self,
        prefix_states: &Tensor,
        chunk_start: usize,
        pos: usize,
    ) -> DomainResult<bool>;
}

/// Phase 1 standard fixed-length chunk boundary policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedChunkPolicy {
    pub chunk_length: usize,
}

impl<Tensor> BoundaryPolicyPort<Tensor> for FixedChunkPolicy {
    fn policy_descriptor(&self) -> BoundaryPolicyDescriptor {
        BoundaryPolicyDescriptor {
            rule_id: "photon.fixed_chunk".into(),
            version: "1".into(),
            config_fingerprint: format!("chunk_length={}", self.chunk_length),
        }
    }

    fn nominal_chunk_length(&self) -> usize {
        self.chunk_length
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
        if self.chunk_length == 0 {
            return Err(DomainError::InvalidChunkPartition(
                "fixed chunk_length must be >= 1".into(),
            ));
        }
        Ok(pos.saturating_sub(chunk_start) >= self.chunk_length)
    }
}

/// Extension Point 3a: Persistent streaming state abstraction (KV-cache for Attention,
/// compressed cache for MLA, or fixed recurrent state for SSM/Mamba).
pub trait StreamState: Send {
    /// Returns the total resident memory footprint of this state in bytes.
    fn memory_bytes(&self) -> usize;
    /// Returns the number of logical sequence positions absorbed into this state.
    fn seq_len(&self) -> usize;
    /// Resets the state for a new sequence/chunk.
    fn clear(&mut self);
    /// Enables safe downcasting inside concrete `SequenceBackbonePort` implementations.
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

/// Extension Point 3b: Sequence modeling backbone (LLaMA Attention, MLA, Linear Attention, SSM).
///
/// Uses object-safe `Box<dyn StreamState>` so concrete models can hold pluggable backbones
/// without hardcoding `LlamaStack` or `LlamaKvCache`.
pub trait SequenceBackbonePort<Tensor>: Send + Sync {
    /// Full stateless causal forward pass for parallel training (`pos_offset = 0`).
    fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor>;
    /// Allocates a fresh streaming state (`detach_on_update = true` for inference, `false` for rollout training).
    fn new_state(&self, detach_on_update: bool) -> Box<dyn StreamState>;
    /// Prefills one or more positions into `state`.
    fn prefill(&self, inputs: &Tensor, state: &mut dyn StreamState) -> DomainResult<Tensor>;
    /// Advances `state` by one or more streaming steps.
    fn step(&self, next_input: &Tensor, state: &mut dyn StreamState) -> DomainResult<Tensor>;
    /// Resident parameter footprint in bytes for this backbone.
    fn parameter_bytes(&self) -> usize;
}

/// Extension Point 2a: Context Chunker `C^(l)_theta` aggregating lower-level states per chunk.
pub trait ContextChunkerPort<Tensor>: Send + Sync {
    fn chunk(&self, lower_states: &Tensor, partition: &ChunkPartition) -> DomainResult<Tensor>;
    fn chunk_single(&self, single_chunk: &Tensor) -> DomainResult<Tensor>;
    fn chunk_length(&self) -> usize;
    fn out_dim(&self) -> usize;
    fn parameter_bytes(&self) -> usize;
}

/// Alias port for the autoregressive Context Encoder `F^(l)_theta`.
pub trait ContextEncoderPort<Tensor>: SequenceBackbonePort<Tensor> {}
impl<T, Tensor> ContextEncoderPort<Tensor> for T where T: SequenceBackbonePort<Tensor> {}

/// Extension Point 2b: Context Converter `U^(l)_theta` expanding a coarse latent into prefix states.
pub trait ContextConverterPort<Tensor>: Send + Sync {
    fn prefix_len(&self) -> usize;
    fn start_latent(&self) -> &Tensor;
    fn convert(&self, coarse_latent: &Tensor) -> DomainResult<Tensor>;
    fn convert_single(&self, prev_upper: &Tensor) -> DomainResult<Tensor>;
    fn build_shifted_prefixes(&self, upper_latents: &Tensor) -> DomainResult<Tensor>;
    fn parameter_bytes(&self) -> usize;
}

/// Local bounded Context Decoder `G^(l)_theta`.
pub trait ContextDecoderPort<Tensor>: Send + Sync {
    fn decode_chunk(
        &self,
        conditioning_prefix: &Tensor,
        lower_prefix: Option<&Tensor>,
    ) -> DomainResult<Tensor>;
}

/// Extension Point 4a: Recursive consistency dissimilarity loss `D(x_hat, x)` (Paper Eq. 1).
pub trait RecursiveLossPort<Tensor>: Send + Sync {
    /// Computes Eq. 1 chunk-level recursive loss over an arbitrary (fixed or variable-length) `ChunkPartition`.
    fn compute_partitioned(
        &self,
        reconstructed: &Tensor,
        encoder_target: &Tensor,
        partition: &ChunkPartition,
        stop_grad_target: bool,
        reduction: RecursiveLossReduction,
        total_token_len: usize,
    ) -> DomainResult<Tensor>;

    /// Convenience wrapper for uniform fixed-length chunks of length `chunk_len`.
    fn compute_chunked(
        &self,
        reconstructed: &Tensor,
        encoder_target: &Tensor,
        chunk_len: usize,
        stop_grad_target: bool,
        reduction: RecursiveLossReduction,
        total_token_len: usize,
    ) -> DomainResult<Tensor>;
}

/// Context passed to `LatentUpdaterPort` when advancing the top-level stream at meta-context boundaries.
pub struct LatentUpdateContext<'a, Tensor> {
    pub mode: GenerationMode,
    pub previous_top_state: &'a Tensor,
    pub bottleneck_reconstruction: Option<&'a Tensor>,
    pub encoder_bottleneck: Option<&'a Tensor>,
    pub meta_tokens: &'a [u32],
    pub seed: u64,
}

/// Extension Point 4b: Top-level latent summary updater (HierGen bottom-up re-encoding,
/// RecGen decoder-side reconstruction summary, or Phase 2 stochastic/residual updaters).
pub trait LatentUpdaterPort<Tensor>: Send + Sync {
    fn build_top_level_summary(
        &self,
        ctx: &LatentUpdateContext<'_, Tensor>,
        top_chunker: &dyn ContextChunkerPort<Tensor>,
    ) -> DomainResult<Tensor>;
}

/// Language-agnostic tokenizer port so Rust CLI, Python, and C-ABI share identical tokenization.
pub trait TokenizerPort: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn encode(&self, text: &str) -> DomainResult<Vec<u32>>;
    fn decode(&self, token_ids: &[u32]) -> DomainResult<String>;
}

/// Port supplying fixed-shape token mini-batches for training and perplexity evaluation.
pub trait TokenDatasetPort: Send {
    fn next_batch(&mut self) -> Option<Vec<Vec<u32>>>;
    fn reset(&mut self);
}

/// Unified inference & checkpoint port implemented by Vanilla, Block Transformer, and PHOTON.
pub trait CausalLmPort: Send {
    fn architecture_kind(&self) -> ModelArchitectureKind;
    fn vocab_size(&self) -> usize;
    fn eval_loss(&self, batch_token_ids: &[Vec<u32>]) -> DomainResult<LossBreakdown>;
    fn generate(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
    ) -> DomainResult<GenerationResult>;
    fn save_checkpoint(&self, dir: &Path) -> DomainResult<()>;
    fn load_checkpoint(&mut self, dir: &Path) -> DomainResult<()>;
}

/// Extension port for hierarchical models supporting explicit `HierGen` / `RecGen` selection.
pub trait HierarchicalLmPort: CausalLmPort {
    fn generate_with_mode(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampling: &SamplingConfig,
        mode: GenerationMode,
    ) -> DomainResult<GenerationResult>;
}

/// Unified training port extending `CausalLmPort` for end-to-end Rust training & verification.
pub trait TrainableLmPort: CausalLmPort {
    fn train_step(
        &mut self,
        batch_token_ids: &[Vec<u32>],
        optimizer_cfg: &AdamWConfig,
    ) -> DomainResult<LossBreakdown>;
}
