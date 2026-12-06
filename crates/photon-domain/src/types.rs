use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};

/// Compute data type specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DTypeSpec {
    #[default]
    F32,
    Bf16,
    F16,
}

impl DTypeSpec {
    pub const fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }
}

/// Target execution device specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum DeviceSpec {
    #[default]
    Cpu,
    Cuda(usize),
}

/// Identifies the model family being constructed or evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchitectureKind {
    Vanilla,
    BlockTransformer,
    Photon,
}

/// How hierarchical decoders are unrolled during PHOTON training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainingDecodeMode {
    /// Parallel single-pass teacher forcing within each chunk (paper standard).
    #[default]
    TeacherForced,
    /// Differentiable autoregressive within-chunk rollout for intermediate latent levels (`l >= 2`).
    /// Note: bottom token level (`l = 1`) remains teacher-forced for exact next-token NLL.
    AutoregressiveRollout,
}

/// Dissimilarity metric `D(., .)` used by PHOTON's recursive consistency objective (Eq. 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RecursiveLossKind {
    /// Paper Eq. 1: `1 - CosineSimilarity`, averaged over positions within each chunk.
    #[default]
    CosineDistance,
    /// Mean squared error (Phase 2 ablation/modification option).
    Mse,
}

/// Aggregation rule for `L_rec = sum_{l} sum_{g=1}^{M_l} D(X_hat^(l-1)_{I_g}, X^(l-1)_{I_g})`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RecursiveLossReduction {
    /// Preserves exact Paper Eq. 1 relative weighting `M_1 : M_2 : ... : M_L` while normalizing
    /// by sequence length `T` so `L_rec` stays scale-invariant alongside mean `L_token`.
    #[default]
    PaperEq1TokenNormalized,
    /// Literal unnormalized Paper Eq. 1 sum over chunks `g` and levels `l` (averaged over batch).
    PaperEq1Sum,
    /// Unweighted sum of per-level mean distances (ablation option).
    PerLevelMean,
}

/// Contiguous half-open token/unit range `[start, end)` representing a single chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkRange {
    pub start: usize,
    pub end: usize,
}

impl ChunkRange {
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Stable, serializable identity descriptor for a `BoundaryPolicyPort` implementation.
///
/// Captures the policy's rule identifier, semantic version, and every configuration parameter that
/// affects boundary placement so checkpoints verify exact rule equivalence before loading weights.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryPolicyDescriptor {
    pub rule_id: String,
    pub version: String,
    pub config_fingerprint: String,
}

impl BoundaryPolicyDescriptor {
    pub fn validate(&self) -> DomainResult<()> {
        if self.rule_id.trim().is_empty() {
            return Err(DomainError::InvalidParameter {
                name: "boundary_policy_descriptor.rule_id",
                reason: "must be non-empty".into(),
            });
        }
        if self.version.trim().is_empty() {
            return Err(DomainError::InvalidParameter {
                name: "boundary_policy_descriptor.version",
                reason: "must be non-empty".into(),
            });
        }
        Ok(())
    }
}

/// Partition of a sequence of length `total_len` into contiguous, non-overlapping chunks.
///
/// Supports both fixed-length chunking (Phase 1) and dynamic/variable-length chunking (Phase 2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChunkPartition {
    pub total_len: usize,
    pub chunks: Vec<ChunkRange>,
}

impl ChunkPartition {
    /// Validates that `self.chunks` forms a non-empty, strictly contiguous, monotonic partition
    /// covering `[0, self.total_len)` with no gaps, overlaps, or out-of-order ranges.
    pub fn validate(&self) -> DomainResult<()> {
        if self.total_len == 0 || self.chunks.is_empty() {
            return Err(DomainError::InvalidChunkPartition(
                "total_len and chunks must be non-empty".into(),
            ));
        }
        let mut cursor = 0usize;
        for (idx, chunk) in self.chunks.iter().enumerate() {
            if chunk.is_empty() {
                return Err(DomainError::InvalidChunkPartition(format!(
                    "chunk {idx} has empty range [{}, {})",
                    chunk.start, chunk.end
                )));
            }
            if chunk.start != cursor {
                return Err(DomainError::InvalidChunkPartition(format!(
                    "chunk {idx} starts at {}, expected contiguous cursor {cursor}",
                    chunk.start
                )));
            }
            cursor = chunk.end;
        }
        if cursor != self.total_len {
            return Err(DomainError::InvalidChunkPartition(format!(
                "chunks cover {cursor} units, expected total_len={}",
                self.total_len
            )));
        }
        Ok(())
    }

    /// Creates and validates an arbitrary contiguous chunk partition.
    pub fn new(total_len: usize, chunks: Vec<ChunkRange>) -> DomainResult<Self> {
        let part = Self { total_len, chunks };
        part.validate()?;
        Ok(part)
    }

    /// Creates a uniform fixed-size partition where every chunk has length `chunk_len`.
    pub fn fixed(total_len: usize, chunk_len: usize) -> DomainResult<Self> {
        if chunk_len == 0 {
            return Err(DomainError::InvalidParameter {
                name: "chunk_len",
                reason: "must be >= 1".into(),
            });
        }
        if total_len == 0 || !total_len.is_multiple_of(chunk_len) {
            return Err(DomainError::SequenceLengthNotDivisible {
                seq_len: total_len,
                meta_context_len: chunk_len,
            });
        }
        let num_chunks = total_len / chunk_len;
        let chunks = (0..num_chunks)
            .map(|i| ChunkRange {
                start: i * chunk_len,
                end: (i + 1) * chunk_len,
            })
            .collect();
        Ok(Self { total_len, chunks })
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_uniform(&self) -> bool {
        self.chunks
            .first()
            .is_some_and(|first| self.is_uniform_with(first.len()))
    }

    /// Returns `true` ONLY when `self` is a canonical, strictly ordered contiguous uniform
    /// partition covering `[0, total_len)` with chunks `[0..c, c..2c, ...]`.
    pub fn is_uniform_with(&self, chunk_len: usize) -> bool {
        if chunk_len == 0 || self.chunks.is_empty() {
            return false;
        }
        let Some(expected_total) = self.chunks.len().checked_mul(chunk_len) else {
            return false;
        };
        if self.total_len != expected_total {
            return false;
        }
        self.chunks.iter().enumerate().all(|(idx, c)| {
            let expected_start = idx * chunk_len;
            c.start == expected_start && c.end == expected_start + chunk_len
        })
    }
}

/// Deterministic sampling configuration for autoregressive token generation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    /// Sampling temperature. `0.0` selects deterministic greedy argmax.
    pub temperature: f32,
    /// Optional top-k truncation when `temperature > 0.0`.
    pub top_k: Option<usize>,
    /// Deterministic PRNG seed for reproducible cross-language verification.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    pub fn greedy() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> DomainResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "temperature",
                reason: "must be finite and >= 0.0".into(),
            });
        }
        if let Some(k) = self.top_k
            && k == 0
        {
            return Err(DomainError::InvalidParameter {
                name: "top_k",
                reason: "must be >= 1 when specified".into(),
            });
        }
        Ok(())
    }
}

/// Adam / AdamW optimizer hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 3e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

impl AdamWConfig {
    /// Paper Appendix C.1 optimizer configuration: Adam (`weight_decay = 0.0`, `lr = 3e-4`).
    pub const fn paper_adam() -> Self {
        Self {
            learning_rate: 3e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        }
    }

    /// Returns true if two configs differ only in `learning_rate` (so moments can be preserved).
    pub fn same_structure_except_lr(&self, other: &Self) -> bool {
        self.beta1 == other.beta1
            && self.beta2 == other.beta2
            && self.eps == other.eps
            && self.weight_decay == other.weight_decay
    }

    pub fn validate(&self) -> DomainResult<()> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "learning_rate",
                reason: "must be finite and > 0".into(),
            });
        }
        if !(0.0..1.0).contains(&self.beta1) {
            return Err(DomainError::InvalidParameter {
                name: "beta1",
                reason: "must be in [0, 1)".into(),
            });
        }
        if !(0.0..1.0).contains(&self.beta2) {
            return Err(DomainError::InvalidParameter {
                name: "beta2",
                reason: "must be in [0, 1)".into(),
            });
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "eps",
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "weight_decay",
                reason: "must be finite and >= 0".into(),
            });
        }
        Ok(())
    }
}

/// Structured loss breakdown returned by training and evaluation steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LossBreakdown {
    pub total_loss: f64,
    pub token_loss: f64,
    pub recursive_loss: Option<f64>,
    /// 1-based hierarchy levels included in `recursive_loss` (empty for Vanilla/Block).
    #[serde(default)]
    pub recursive_loss_levels: Vec<usize>,
}

/// Output returned by autoregressive language generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerationResult {
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    /// Decode-time persistent KV/stream state memory footprint (bytes): peak global KV + peak local KV.
    pub state_memory_bytes: usize,
    /// Strictly prefill-phase peak KV/stream state memory (bytes, invariant to `max_new_tokens`).
    #[serde(default)]
    pub prefill_peak_state_bytes: usize,
    /// Actual model parameter bytes currently allocated/owned by this model instance.
    #[serde(default)]
    pub resident_model_bytes: usize,
    /// Parameter bytes required during decode under the active mode (excludes lower encoders under RecGen).
    #[serde(default)]
    pub decode_required_model_bytes: usize,
    pub decode_steps: usize,
}

/// Output returned by end-to-end text generation (`TokenizerPort` + `CausalLmPort`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextGenerationResult {
    pub prompt_text: String,
    pub generated_text: String,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub state_memory_bytes: usize,
    pub prefill_peak_state_bytes: usize,
    pub resident_model_bytes: usize,
    pub decode_required_model_bytes: usize,
    pub decode_steps: usize,
}

/// Serving regime defined in Section 3 / Table 1 of the PHOTON paper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkRegime {
    /// Prefill-heavy (PF): 2048 prompt / 128 generated tokens.
    PrefillHeavy,
    /// Decode-heavy (DE): 128 prompt / 2048 generated tokens.
    DecodeHeavy,
    /// Custom prompt/generation lengths for ablations and lightweight CPU tests.
    Custom,
}

/// Configuration for a TPM (Throughput per Memory) inference benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TpmBenchmarkConfig {
    pub regime: BenchmarkRegime,
    pub prompt_len: usize,
    pub gen_len: usize,
    pub warmup_iters: usize,
    pub measure_iters: usize,
    pub seed: u64,
}

impl TpmBenchmarkConfig {
    /// Paper Section 3 Prefill-Heavy (PF) regime: 2048 input / 128 output.
    pub const fn prefill_heavy() -> Self {
        Self {
            regime: BenchmarkRegime::PrefillHeavy,
            prompt_len: 2048,
            gen_len: 128,
            warmup_iters: 1,
            measure_iters: 3,
            seed: 42,
        }
    }

    /// Paper Section 3 Decode-Heavy (DE) regime: 128 input / 2048 output.
    pub const fn decode_heavy() -> Self {
        Self {
            regime: BenchmarkRegime::DecodeHeavy,
            prompt_len: 128,
            gen_len: 2048,
            warmup_iters: 1,
            measure_iters: 3,
            seed: 42,
        }
    }

    /// Custom regime for ablations or lightweight CPU verification.
    pub const fn custom(
        prompt_len: usize,
        gen_len: usize,
        warmup_iters: usize,
        measure_iters: usize,
        seed: u64,
    ) -> Self {
        Self {
            regime: BenchmarkRegime::Custom,
            prompt_len,
            gen_len,
            warmup_iters,
            measure_iters,
            seed,
        }
    }

    pub fn validate(&self) -> DomainResult<()> {
        if self.prompt_len == 0 {
            return Err(DomainError::InvalidParameter {
                name: "prompt_len",
                reason: "must be >= 1".into(),
            });
        }
        if self.gen_len == 0 {
            return Err(DomainError::InvalidParameter {
                name: "gen_len",
                reason: "must be >= 1".into(),
            });
        }
        if self.measure_iters == 0 {
            return Err(DomainError::InvalidParameter {
                name: "measure_iters",
                reason: "must be >= 1".into(),
            });
        }
        Ok(())
    }
}

/// Measured Throughput-per-Memory (TPM) report following Paper Section 3 / Table 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TpmBenchmarkReport {
    pub architecture: ModelArchitectureKind,
    pub generation_mode: Option<crate::config::GenerationMode>,
    pub regime: BenchmarkRegime,
    pub batch_size: usize,
    pub prompt_len: usize,
    pub gen_len: usize,
    pub measure_iters: usize,
    /// Mean wall-clock latency per generation pass including prefill + decode (seconds).
    pub elapsed_seconds: f64,
    /// Throughput in tokens/s (`gen_len / elapsed_seconds`).
    pub tokens_per_second: f64,
    /// Throughput in K tokens/s (`tokens_per_second / 1000.0`).
    pub k_tokens_per_second: f64,
    /// Decode-time resident KV/stream state memory footprint per sample in bytes.
    pub kv_memory_bytes: usize,
    /// Strictly prefill-phase peak KV/stream state memory footprint per sample in bytes.
    pub prefill_peak_kv_bytes: usize,
    /// Actual model parameter bytes currently allocated/owned by this model instance.
    pub resident_model_bytes: usize,
    /// Parameter bytes required during decode under the active mode (excludes lower encoders under RecGen).
    #[serde(default)]
    pub decode_required_model_bytes: usize,
    /// Decode-time resident KV/stream state memory footprint per sample in GiB.
    pub kv_memory_gib: f64,
    /// Paper metric `TPM = Throughput(K tok/s) / Memory(GiB)`.
    pub tpm_k_tok_per_s_per_gib: f64,
}

/// Language modeling evaluation summary (token-weighted average losses + Perplexity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub architecture: ModelArchitectureKind,
    pub num_batches: usize,
    pub num_tokens_evaluated: usize,
    pub mean_total_loss: f64,
    /// Exact corpus token-weighted mean negative log-likelihood (`sum(n_b * loss_b) / sum(n_b)`).
    pub mean_token_loss: f64,
    /// Sequence-weighted mean recursive loss across batches (if applicable).
    pub mean_recursive_loss: Option<f64>,
    /// Corpus perplexity computed as `exp(mean_token_loss)` (invariant to batch partitioning).
    pub perplexity: f64,
}

/// Summary of a multi-step training run over a `TokenDatasetPort`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingRunReport {
    pub architecture: ModelArchitectureKind,
    pub steps_executed: usize,
    pub step_losses: Vec<LossBreakdown>,
}
