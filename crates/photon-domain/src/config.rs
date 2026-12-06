use serde::{Deserialize, Serialize};

use crate::error::{DomainError, DomainResult};
use crate::types::{RecursiveLossKind, RecursiveLossReduction, TrainingDecodeMode};

/// Aggregation mechanism for the bottom-up Context Chunker `C^(l)_theta`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkerKind {
    /// Concatenates `C_l` level-(l-1) vectors (`D_l == C_l * D_{l-1}`).
    Concatenate,
    /// Concatenates `C_l` level-(l-1) vectors followed by a linear projection into `D_l`.
    Linear,
    /// Aggregates `C_l` level-(l-1) vectors using a stride-`C_l` 1D convolution.
    Conv1d,
    /// Mean-pools arbitrary (including variable-length) chunks and projects to `D_l` (Phase 2).
    MeanPoolLinear,
}

/// Decoding schedule defined in Section 2.3 and Appendix A.2 of the PHOTON paper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationMode {
    /// Hierarchical Generation (HierGen): retains encoder KV caches at all levels and
    /// re-encodes newly generated tokens bottom-up.
    HierGen,
    /// Recursive Generation (RecGen): retains only the coarsest KV^(L) cache and updates
    /// the top-level stream from decoder-side bottleneck reconstructions.
    RecGen,
}

/// Deterministic parameter count breakdown without allocating model tensors (Paper Tables 4–12).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParameterBreakdown {
    pub modules: Vec<(String, usize)>,
    pub total: usize,
}

fn checked_mul_param(a: usize, b: usize, name: &'static str) -> DomainResult<usize> {
    a.checked_mul(b).ok_or(DomainError::InvalidParameter {
        name,
        reason: "parameter count multiplication overflow".into(),
    })
}

fn checked_add_param(a: usize, b: usize, name: &'static str) -> DomainResult<usize> {
    a.checked_add(b).ok_or(DomainError::InvalidParameter {
        name,
        reason: "parameter count addition overflow".into(),
    })
}

/// Validates that a precomputed F32 RoPE table `(max_seq_len, head_dim / 2)` fits within both
/// `usize` element arithmetic AND Rust's `isize::MAX` byte-allocation limit (`Vec::with_capacity`).
pub fn validate_rope_table_capacity(
    max_seq_len: usize,
    head_dim: usize,
    label: &'static str,
) -> DomainResult<()> {
    let half_dim = head_dim / 2;
    let table_elems = max_seq_len
        .checked_mul(half_dim)
        .ok_or(DomainError::InvalidParameter {
            name: label,
            reason: "derived RoPE table element count (max_seq_len * head_dim / 2) overflow".into(),
        })?;
    let table_bytes = table_elems.checked_mul(std::mem::size_of::<f32>()).ok_or(
        DomainError::InvalidParameter {
            name: label,
            reason: "derived RoPE table byte size overflow".into(),
        },
    )?;
    if table_bytes > isize::MAX as usize {
        return Err(DomainError::InvalidParameter {
            name: label,
            reason: format!(
                "derived RoPE table byte size ({table_bytes}) exceeds Rust allocation limit (isize::MAX)"
            ),
        });
    }
    Ok(())
}

fn llama_stack_param_count(
    num_layers: usize,
    hidden_dim: usize,
    intermediate_dim: usize,
    num_attention_heads: usize,
    num_kv_heads: usize,
) -> DomainResult<usize> {
    let head_dim = hidden_dim / num_attention_heads;
    let q_dim = checked_mul_param(num_attention_heads, head_dim, "q_dim")?;
    let kv_dim = checked_mul_param(num_kv_heads, head_dim, "kv_dim")?;
    let q_proj = checked_mul_param(hidden_dim, q_dim, "q_proj")?;
    let kv_proj = checked_mul_param(hidden_dim, kv_dim, "kv_proj")?;
    let o_proj = checked_mul_param(q_dim, hidden_dim, "o_proj")?;
    let mlp_one = checked_mul_param(hidden_dim, intermediate_dim, "mlp")?;
    let mlp_all = checked_mul_param(3, mlp_one, "mlp")?;
    let norms = checked_mul_param(2, hidden_dim, "layernorm")?;
    let mut per_layer = checked_add_param(q_proj, kv_proj, "llama_layer")?;
    per_layer = checked_add_param(per_layer, kv_proj, "llama_layer")?;
    per_layer = checked_add_param(per_layer, o_proj, "llama_layer")?;
    per_layer = checked_add_param(per_layer, mlp_all, "llama_layer")?;
    per_layer = checked_add_param(per_layer, norms, "llama_layer")?;
    checked_mul_param(num_layers, per_layer, "llama_stack")
}

/// Configuration for the Vanilla Transformer (LLaMA) baseline (Paper Tables 4–6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VanillaConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub max_seq_len: usize,
    pub tie_word_embeddings: bool,
}

impl VanillaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_attention_heads
    }

    pub fn validate(&self) -> DomainResult<()> {
        if self.vocab_size == 0 {
            return Err(DomainError::InvalidParameter {
                name: "vocab_size",
                reason: "must be > 0".into(),
            });
        }
        if self.hidden_dim == 0 || self.intermediate_dim == 0 || self.num_layers == 0 {
            return Err(DomainError::InvalidParameter {
                name: "model_dimensions",
                reason: "hidden_dim, intermediate_dim, and num_layers must be > 0".into(),
            });
        }
        if self.num_attention_heads == 0
            || !self.hidden_dim.is_multiple_of(self.num_attention_heads)
        {
            return Err(DomainError::InvalidParameter {
                name: "num_attention_heads",
                reason: format!(
                    "hidden_dim ({}) must be divisible by num_attention_heads ({})",
                    self.hidden_dim, self.num_attention_heads
                ),
            });
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(DomainError::InvalidParameter {
                name: "head_dim",
                reason: format!("head_dim ({head_dim}) must be positive and even for RoPE"),
            });
        }
        if self.num_kv_heads == 0 || !self.num_attention_heads.is_multiple_of(self.num_kv_heads) {
            return Err(DomainError::InvalidParameter {
                name: "num_kv_heads",
                reason: format!(
                    "num_attention_heads ({}) must be divisible by num_kv_heads ({})",
                    self.num_attention_heads, self.num_kv_heads
                ),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rms_norm_eps",
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rope_theta",
                reason: "must be finite and > 0".into(),
            });
        }
        if self.max_seq_len < 2 {
            return Err(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: "must be >= 2".into(),
            });
        }
        validate_rope_table_capacity(self.max_seq_len, head_dim, "max_seq_len")?;
        Ok(())
    }

    /// Exact parameter breakdown matching Paper Tables 4–6.
    pub fn parameter_breakdown(&self) -> DomainResult<ParameterBreakdown> {
        self.validate()?;
        let embed = checked_mul_param(self.vocab_size, self.hidden_dim, "token_embedding")?;
        let blocks = llama_stack_param_count(
            self.num_layers,
            self.hidden_dim,
            self.intermediate_dim,
            self.num_attention_heads,
            self.num_kv_heads,
        )?;
        let norm = self.hidden_dim;
        let lm_head = if self.tie_word_embeddings { 0 } else { embed };
        let modules = vec![
            ("token_embedding".into(), embed),
            ("transformer_blocks".into(), blocks),
            ("final_norm".into(), norm),
            ("lm_head".into(), lm_head),
        ];
        let total = modules
            .iter()
            .try_fold(0usize, |acc, (_, n)| checked_add_param(acc, *n, "total"))?;
        Ok(ParameterBreakdown { modules, total })
    }

    /// Paper Table 4 preset: Vanilla Transformer 600M.
    pub fn vanilla_600m() -> Self {
        Self {
            vocab_size: 32_000,
            hidden_dim: 1_664,
            intermediate_dim: 4_096,
            num_layers: 16,
            num_attention_heads: 32,
            num_kv_heads: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
            tie_word_embeddings: false,
        }
    }

    /// Paper Table 5 preset: Vanilla Transformer 900M.
    pub fn vanilla_900m() -> Self {
        Self {
            vocab_size: 32_000,
            hidden_dim: 1_792,
            intermediate_dim: 4_608,
            num_layers: 20,
            num_attention_heads: 32,
            num_kv_heads: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
            tie_word_embeddings: false,
        }
    }

    /// Paper Table 6 preset: Vanilla Transformer 1.2B.
    pub fn vanilla_1_2b() -> Self {
        Self {
            vocab_size: 32_000,
            hidden_dim: 1_920,
            intermediate_dim: 5_120,
            num_layers: 24,
            num_attention_heads: 32,
            num_kv_heads: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
            tie_word_embeddings: false,
        }
    }

    /// Tiny preset for fast unit tests, gradient verification, and cross-language parity checks.
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            hidden_dim: 64,
            intermediate_dim: 128,
            num_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 256,
            tie_word_embeddings: false,
        }
    }
}

/// Configuration for the Block Transformer baseline (Paper Tables 7–9).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockTransformerConfig {
    pub vocab_size: usize,
    pub base_embed_dim: usize,
    pub block_length: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub block_decoder_layers: usize,
    pub token_decoder_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub converter_prefix_len: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub max_seq_len: usize,
}

impl BlockTransformerConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_attention_heads
    }

    /// Derived RoPE sequence capacity for the global `block_decoder` (`max_seq_len / block_length + 4`),
    /// shared identically between `validate()` and `LlamaBlockConfig::from_block_decoder`.
    pub fn global_block_max_seq_len(&self) -> DomainResult<usize> {
        if self.block_length == 0 {
            return Err(DomainError::InvalidParameter {
                name: "block_length",
                reason: "must be > 0".into(),
            });
        }
        (self.max_seq_len / self.block_length)
            .max(1)
            .checked_add(4)
            .ok_or(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: "derived global block decoder max_seq_len overflow".into(),
            })
    }

    pub fn validate(&self) -> DomainResult<()> {
        if self.vocab_size == 0 || self.base_embed_dim == 0 || self.block_length == 0 {
            return Err(DomainError::InvalidParameter {
                name: "block_transformer",
                reason: "vocab_size, base_embed_dim, and block_length must be > 0".into(),
            });
        }
        let expected_dim = self.base_embed_dim.checked_mul(self.block_length).ok_or(
            DomainError::InvalidParameter {
                name: "block_length",
                reason: "base_embed_dim * block_length overflow".into(),
            },
        )?;
        if self.hidden_dim != expected_dim {
            return Err(DomainError::DimensionMismatch {
                level: 1,
                expected: expected_dim,
                actual: self.hidden_dim,
            });
        }
        if self.intermediate_dim == 0 {
            return Err(DomainError::InvalidParameter {
                name: "intermediate_dim",
                reason: "must be > 0".into(),
            });
        }
        if self.block_decoder_layers == 0 || self.token_decoder_layers == 0 {
            return Err(DomainError::InvalidParameter {
                name: "num_layers",
                reason: "block_decoder_layers and token_decoder_layers must be > 0".into(),
            });
        }
        if self.num_attention_heads == 0
            || !self.hidden_dim.is_multiple_of(self.num_attention_heads)
        {
            return Err(DomainError::InvalidParameter {
                name: "num_attention_heads",
                reason: "hidden_dim must be divisible by num_attention_heads".into(),
            });
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(DomainError::InvalidParameter {
                name: "head_dim",
                reason: format!("head_dim ({head_dim}) must be positive and even for RoPE"),
            });
        }
        if self.num_kv_heads == 0 || !self.num_attention_heads.is_multiple_of(self.num_kv_heads) {
            return Err(DomainError::InvalidParameter {
                name: "num_kv_heads",
                reason: "num_attention_heads must be divisible by num_kv_heads".into(),
            });
        }
        if self.converter_prefix_len == 0 {
            return Err(DomainError::InvalidParameter {
                name: "converter_prefix_len",
                reason: "must be >= 1".into(),
            });
        }
        self.converter_prefix_len
            .checked_add(self.block_length)
            .and_then(|s| s.checked_add(1))
            .ok_or(DomainError::InvalidParameter {
                name: "converter_prefix_len",
                reason: "converter_prefix_len + block_length + 1 overflow".into(),
            })?;
        self.converter_prefix_len
            .checked_mul(self.hidden_dim)
            .ok_or(DomainError::InvalidParameter {
                name: "converter_prefix_len",
                reason: "converter_prefix_len * hidden_dim overflow".into(),
            })?;
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rms_norm_eps",
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rope_theta",
                reason: "must be finite and > 0".into(),
            });
        }
        if self.max_seq_len < self.block_length.max(2) {
            return Err(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: format!(
                    "max_seq_len ({}) must be >= max(2, block_length={})",
                    self.max_seq_len, self.block_length
                ),
            });
        }
        let global_max_seq = self.global_block_max_seq_len()?;
        let local_max_seq = self
            .converter_prefix_len
            .checked_add(self.block_length)
            .and_then(|s| s.checked_add(1))
            .ok_or(DomainError::InvalidParameter {
                name: "converter_prefix_len",
                reason: "converter_prefix_len + block_length + 1 overflow".into(),
            })?;
        validate_rope_table_capacity(global_max_seq, head_dim, "max_seq_len")?;
        validate_rope_table_capacity(local_max_seq, head_dim, "converter_prefix_len")?;
        Ok(())
    }

    /// Exact parameter breakdown (differs from Paper Tables 7–9 by `+hidden_dim` for the learned
    /// causal start latent `X_hat_0`, which is required by Section 2.1.2).
    pub fn parameter_breakdown(&self) -> DomainResult<ParameterBreakdown> {
        self.validate()?;
        let block_embed =
            checked_mul_param(self.vocab_size, self.base_embed_dim, "block_embedder")?;
        let block_dec = checked_add_param(
            llama_stack_param_count(
                self.block_decoder_layers,
                self.hidden_dim,
                self.intermediate_dim,
                self.num_attention_heads,
                self.num_kv_heads,
            )?,
            self.hidden_dim,
            "block_decoder",
        )?;
        let conv_out =
            checked_mul_param(self.converter_prefix_len, self.hidden_dim, "ctx_converter")?;
        let conv_w = checked_mul_param(self.hidden_dim, conv_out, "ctx_converter")?;
        let converter = checked_add_param(
            checked_add_param(conv_w, conv_out, "ctx_converter")?,
            self.hidden_dim,
            "ctx_converter",
        )?;
        let token_embed = checked_mul_param(self.vocab_size, self.hidden_dim, "token_embedder")?;
        let token_dec = checked_add_param(
            llama_stack_param_count(
                self.token_decoder_layers,
                self.hidden_dim,
                self.intermediate_dim,
                self.num_attention_heads,
                self.num_kv_heads,
            )?,
            self.hidden_dim,
            "token_decoder",
        )?;
        let lm_head = checked_mul_param(self.vocab_size, self.hidden_dim, "lm_head")?;
        let modules = vec![
            ("block_embedder".into(), block_embed),
            ("block_decoder".into(), block_dec),
            ("ctx_converter".into(), converter),
            ("token_embedder".into(), token_embed),
            ("token_decoder".into(), token_dec),
            ("lm_head".into(), lm_head),
        ];
        let total = modules
            .iter()
            .try_fold(0usize, |acc, (_, n)| checked_add_param(acc, *n, "total"))?;
        Ok(ParameterBreakdown { modules, total })
    }

    /// Paper Table 7 preset: Block Transformer 600M.
    pub fn block_600m() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 416,
            block_length: 4,
            hidden_dim: 1_664,
            intermediate_dim: 4_096,
            block_decoder_layers: 8,
            token_decoder_layers: 8,
            num_attention_heads: 32,
            num_kv_heads: 32,
            converter_prefix_len: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
        }
    }

    /// Paper Table 8 preset: Block Transformer 900M.
    pub fn block_900m() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 448,
            block_length: 4,
            hidden_dim: 1_792,
            intermediate_dim: 4_608,
            block_decoder_layers: 10,
            token_decoder_layers: 10,
            num_attention_heads: 32,
            num_kv_heads: 32,
            converter_prefix_len: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
        }
    }

    /// Paper Table 9 preset: Block Transformer 1.2B.
    /// Note: Table 9 prints `d=2048`/`d=1664` on two rows as apparent typos, while its reported
    /// parameter counts match `d=1920` consistently.
    pub fn block_1_2b() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 480,
            block_length: 4,
            hidden_dim: 1_920,
            intermediate_dim: 5_120,
            block_decoder_layers: 12,
            token_decoder_layers: 12,
            num_attention_heads: 32,
            num_kv_heads: 32,
            converter_prefix_len: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 4_096,
        }
    }

    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            base_embed_dim: 16,
            block_length: 4,
            hidden_dim: 64,
            intermediate_dim: 128,
            block_decoder_layers: 2,
            token_decoder_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 4,
            converter_prefix_len: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 256,
        }
    }
}

/// Configuration for a single hierarchy level `l in {1, ..., L}`.
///
/// Supports symmetric paper configurations as well as Phase 2 asymmetric hierarchies
/// (`encoder_num_layers != decoder_num_layers`, independent decoder head/FFN settings)
/// and arbitrary `L >= 1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HierarchyLevelConfig {
    /// Nominal chunk length `C_l >= 1` grouping level-(l-1) units into one level-l unit.
    pub chunk_length: usize,
    /// Hidden dimension `D_l` for the context encoder `F^(l)`.
    pub hidden_dim: usize,
    /// Feed-forward intermediate dimension for encoder `F^(l)` (and decoder unless overridden).
    pub intermediate_dim: usize,
    /// Number of backbone layers in the context encoder `F^(l)`.
    pub encoder_num_layers: usize,
    /// Number of backbone layers in the local context decoder `G^(l)`.
    pub decoder_num_layers: usize,
    /// Number of query attention heads for encoder `F^(l)`.
    pub num_attention_heads: usize,
    /// Number of key/value heads for encoder `F^(l)` (supports MHA and GQA).
    pub num_kv_heads: usize,
    /// Optional independent decoder FFN intermediate dimension (defaults to `intermediate_dim`).
    #[serde(default)]
    pub decoder_intermediate_dim: Option<usize>,
    /// Optional independent decoder attention heads (defaults to lower level's heads or level 1 heads).
    #[serde(default)]
    pub decoder_num_attention_heads: Option<usize>,
    /// Optional independent decoder KV heads (defaults to lower level's kv heads or level 1 kv heads).
    #[serde(default)]
    pub decoder_num_kv_heads: Option<usize>,
    /// Number of conditioning prefix vectors `R_l` produced by Context Converter `U^(l)`.
    pub converter_prefix_len: usize,
    /// Context Chunker `C^(l)` instantiation.
    pub chunker_kind: ChunkerKind,
}

impl HierarchyLevelConfig {
    /// Returns the per-head attention dimension (`D_l / num_attention_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_attention_heads
    }

    /// Bounded local decoder attention span `R_l + C_l` (Section 2.1.2).
    pub fn local_attention_span(&self) -> usize {
        self.converter_prefix_len + self.chunk_length
    }
}

/// Resolved local decoder dimensions for a hierarchy level (validated by `PhotonConfig::validate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedDecoderGeometry {
    pub out_dim: usize,
    pub intermediate_dim: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
}

/// Complete architectural configuration for a PHOTON model (Paper Tables 10–12 + Phase 2 extensions).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotonConfig {
    /// Vocabulary size `|V|`.
    pub vocab_size: usize,
    /// Base token embedding dimension `D_0` entering the level-1 encoder chunker.
    pub base_embed_dim: usize,
    /// Token embedding dimension used by the bottom-level (`l = 1`) local decoder.
    pub decoder_token_embed_dim: usize,
    /// Ordered hierarchy levels `l = 1, ..., L` from finest to coarsest.
    pub levels: Vec<HierarchyLevelConfig>,
    /// Auxiliary recursive reconstruction loss weight `alpha >= 0` (Eq. 1).
    /// Note: Paper main experiments (§3.1, Table 1, Appendix C.1) use `0.0`; Appendix B.1 ablation uses `0.3`.
    pub recursive_loss_weight: f64,
    /// Metric `D(., .)` used for `L_rec`.
    #[serde(default)]
    pub recursive_loss_kind: RecursiveLossKind,
    /// Aggregation rule for Eq. 1 across chunks `g` and levels `l`.
    #[serde(default)]
    pub recursive_loss_reduction: RecursiveLossReduction,
    /// Whether to include bottom token level `l = 1` in `L_rec`.
    /// When `decoder_token_embed_dim != base_embed_dim`, setting this true adds a learned projection `D_dec -> D_0`.
    #[serde(default)]
    pub include_token_level_recursive_loss: bool,
    /// Whether to detach encoder states `X^(l-1)` when computing `L_rec` (default: false per Eq. 1).
    #[serde(default)]
    pub recursive_loss_stop_grad_encoder: bool,
    /// Training unroll strategy (`TeacherForced` or `AutoregressiveRollout`).
    #[serde(default)]
    pub training_decode_mode: TrainingDecodeMode,
    /// RMSNorm epsilon for LLaMA blocks.
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    /// RoPE base frequency theta.
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Maximum supported token sequence length.
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
}

const fn default_rms_norm_eps() -> f64 {
    1e-5
}

const fn default_rope_theta() -> f32 {
    10_000.0
}

const fn default_max_seq_len() -> usize {
    4_096
}

impl PhotonConfig {
    /// Resolves the concrete decoder geometry for 0-based level index `idx`.
    pub fn resolve_decoder_geometry(&self, idx: usize) -> DomainResult<ResolvedDecoderGeometry> {
        let level = self.levels.get(idx).ok_or(DomainError::InvalidParameter {
            name: "level_index",
            reason: format!("level index {idx} out of bounds"),
        })?;
        let (out_dim, default_heads, default_kv_heads) = if idx == 0 {
            (
                self.decoder_token_embed_dim,
                level.num_attention_heads,
                level.num_kv_heads,
            )
        } else {
            let lower = &self.levels[idx - 1];
            (
                lower.hidden_dim,
                lower.num_attention_heads,
                lower.num_kv_heads,
            )
        };
        Ok(ResolvedDecoderGeometry {
            out_dim,
            intermediate_dim: level
                .decoder_intermediate_dim
                .unwrap_or(level.intermediate_dim),
            num_attention_heads: level.decoder_num_attention_heads.unwrap_or(default_heads),
            num_kv_heads: level.decoder_num_kv_heads.unwrap_or(default_kv_heads),
            num_layers: level.decoder_num_layers,
        })
    }

    /// Derived RoPE sequence capacity for context encoders (`max_seq_len + 4`), guaranteeing
    /// capacity for BOTH uniform fixed chunking AND arbitrary Phase 2 causal dynamic chunking
    /// (down to 1-unit chunks across the full `max_seq_len` sequence).
    pub fn encoder_max_seq_len(&self) -> DomainResult<usize> {
        self.max_seq_len
            .checked_add(4)
            .ok_or(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: "derived encoder max_seq_len (max_seq_len + 4) overflow".into(),
            })
    }

    /// Validates all domain invariants so any validated config is guaranteed constructible.
    pub fn validate(&self) -> DomainResult<()> {
        if self.vocab_size == 0 {
            return Err(DomainError::InvalidParameter {
                name: "vocab_size",
                reason: "must be greater than 0".into(),
            });
        }
        if self.base_embed_dim == 0 {
            return Err(DomainError::InvalidParameter {
                name: "base_embed_dim",
                reason: "must be greater than 0".into(),
            });
        }
        if self.decoder_token_embed_dim == 0 {
            return Err(DomainError::InvalidParameter {
                name: "decoder_token_embed_dim",
                reason: "must be greater than 0".into(),
            });
        }
        if self.levels.is_empty() {
            return Err(DomainError::EmptyHierarchy);
        }
        if !self.recursive_loss_weight.is_finite() || self.recursive_loss_weight < 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "recursive_loss_weight",
                reason: "must be finite and non-negative".into(),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rms_norm_eps",
                reason: "must be finite and > 0".into(),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(DomainError::InvalidParameter {
                name: "rope_theta",
                reason: "must be finite and > 0".into(),
            });
        }

        let mut prev_dim = self.base_embed_dim;
        let mut cumulative_chunk = 1usize;
        for (idx, level) in self.levels.iter().enumerate() {
            let level_no = idx + 1;
            if level.chunk_length == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "chunk_length",
                    reason: format!("level {level_no} chunk_length must be >= 1"),
                });
            }
            cumulative_chunk = cumulative_chunk.checked_mul(level.chunk_length).ok_or(
                DomainError::InvalidParameter {
                    name: "chunk_length",
                    reason: "cumulative meta-context length overflow".into(),
                },
            )?;
            if level.hidden_dim == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "hidden_dim",
                    reason: format!("level {level_no} hidden_dim must be > 0"),
                });
            }
            if level.intermediate_dim == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "intermediate_dim",
                    reason: format!("level {level_no} intermediate_dim must be > 0"),
                });
            }
            if level.encoder_num_layers == 0 || level.decoder_num_layers == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "num_layers",
                    reason: format!(
                        "level {level_no} encoder_num_layers and decoder_num_layers must be > 0"
                    ),
                });
            }
            if level.num_attention_heads == 0
                || !level.hidden_dim.is_multiple_of(level.num_attention_heads)
            {
                return Err(DomainError::InvalidParameter {
                    name: "num_attention_heads",
                    reason: format!(
                        "level {level_no} hidden_dim ({}) must be divisible by num_attention_heads ({})",
                        level.hidden_dim, level.num_attention_heads
                    ),
                });
            }
            let enc_head_dim = level.head_dim();
            if enc_head_dim == 0 || !enc_head_dim.is_multiple_of(2) {
                return Err(DomainError::InvalidParameter {
                    name: "head_dim",
                    reason: format!(
                        "level {level_no} encoder head_dim ({enc_head_dim}) must be positive and even for RoPE"
                    ),
                });
            }
            if level.num_kv_heads == 0
                || !level.num_attention_heads.is_multiple_of(level.num_kv_heads)
            {
                return Err(DomainError::InvalidParameter {
                    name: "num_kv_heads",
                    reason: format!(
                        "level {level_no} num_attention_heads ({}) must be divisible by num_kv_heads ({})",
                        level.num_attention_heads, level.num_kv_heads
                    ),
                });
            }
            if level.converter_prefix_len == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "converter_prefix_len",
                    reason: format!("level {level_no} converter_prefix_len (R_l) must be >= 1"),
                });
            }
            let dec_max_seq = level
                .converter_prefix_len
                .checked_add(level.chunk_length)
                .and_then(|s| s.checked_add(1))
                .ok_or(DomainError::InvalidParameter {
                    name: "local_attention_span",
                    reason: format!("level {level_no} R_l + C_l + 1 overflow"),
                })?;
            prev_dim
                .checked_mul(level.chunk_length)
                .ok_or(DomainError::InvalidParameter {
                    name: "chunk_length",
                    reason: format!("level {level_no} C_l * prev_dim overflow"),
                })?;
            let enc_max_seq = self.encoder_max_seq_len()?;
            validate_rope_table_capacity(enc_max_seq, enc_head_dim, "max_seq_len")?;

            if level.chunker_kind == ChunkerKind::Concatenate {
                let expected = prev_dim.checked_mul(level.chunk_length).ok_or(
                    DomainError::InvalidParameter {
                        name: "chunk_length",
                        reason: format!("level {level_no} concatenated dimension overflow"),
                    },
                )?;
                if level.hidden_dim != expected {
                    return Err(DomainError::DimensionMismatch {
                        level: level_no,
                        expected,
                        actual: level.hidden_dim,
                    });
                }
            }

            // Validate resolved local decoder geometry (supports independent Phase 2 decoders).
            let dec = self.resolve_decoder_geometry(idx)?;
            level.converter_prefix_len.checked_mul(dec.out_dim).ok_or(
                DomainError::InvalidParameter {
                    name: "converter_prefix_len",
                    reason: format!("level {level_no} R_l * decoder_out_dim overflow"),
                },
            )?;
            if dec.intermediate_dim == 0 {
                return Err(DomainError::InvalidParameter {
                    name: "decoder_intermediate_dim",
                    reason: format!("level {level_no} decoder_intermediate_dim must be > 0"),
                });
            }
            if dec.num_attention_heads == 0 || !dec.out_dim.is_multiple_of(dec.num_attention_heads)
            {
                return Err(DomainError::InvalidParameter {
                    name: "decoder_num_attention_heads",
                    reason: format!(
                        "level {level_no} decoder out_dim ({}) must be divisible by decoder_num_attention_heads ({})",
                        dec.out_dim, dec.num_attention_heads
                    ),
                });
            }
            let dec_head_dim = dec.out_dim / dec.num_attention_heads;
            if dec_head_dim == 0 || !dec_head_dim.is_multiple_of(2) {
                return Err(DomainError::InvalidParameter {
                    name: "decoder_head_dim",
                    reason: format!(
                        "level {level_no} decoder head_dim ({dec_head_dim}) must be positive and even for RoPE"
                    ),
                });
            }
            validate_rope_table_capacity(dec_max_seq, dec_head_dim, "local_attention_span")?;
            if dec.num_kv_heads == 0 || !dec.num_attention_heads.is_multiple_of(dec.num_kv_heads) {
                return Err(DomainError::InvalidParameter {
                    name: "decoder_num_kv_heads",
                    reason: format!(
                        "level {level_no} decoder_num_attention_heads ({}) must be divisible by decoder_num_kv_heads ({})",
                        dec.num_attention_heads, dec.num_kv_heads
                    ),
                });
            }

            prev_dim = level.hidden_dim;
        }

        if self.max_seq_len < cumulative_chunk.max(2) {
            return Err(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: format!(
                    "max_seq_len ({}) must be >= max(2, meta_context_len={cumulative_chunk})",
                    self.max_seq_len
                ),
            });
        }

        Ok(())
    }

    /// Number of hierarchy levels `L`.
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Cumulative meta-context length `B = C_<=L = prod_{k=1}^L C_k`.
    pub fn meta_context_length(&self) -> DomainResult<usize> {
        self.validate()?;
        self.levels
            .iter()
            .try_fold(1usize, |acc, l| acc.checked_mul(l.chunk_length))
            .ok_or(DomainError::InvalidParameter {
                name: "chunk_length",
                reason: "cumulative meta-context length overflow".into(),
            })
    }

    /// Computes unit counts `[M_0, M_1, ..., M_L]` for a token sequence of length `seq_len = T`.
    pub fn level_unit_counts(&self, seq_len: usize) -> DomainResult<Vec<usize>> {
        let meta_len = self.meta_context_length()?;
        if seq_len == 0 || !seq_len.is_multiple_of(meta_len) {
            return Err(DomainError::SequenceLengthNotDivisible {
                seq_len,
                meta_context_len: meta_len,
            });
        }
        if seq_len > self.max_seq_len {
            return Err(DomainError::InvalidParameter {
                name: "seq_len",
                reason: format!(
                    "seq_len ({seq_len}) exceeds configured max_seq_len ({})",
                    self.max_seq_len
                ),
            });
        }
        let mut counts = Vec::with_capacity(self.levels.len() + 1);
        let mut current = seq_len;
        counts.push(current);
        for level in &self.levels {
            current /= level.chunk_length;
            counts.push(current);
        }
        Ok(counts)
    }

    /// Exact parameter breakdown without allocating tensors (for Paper Tables 10–12 verification).
    ///
    /// Note on Paper Tables 10–12 differences:
    /// - Each decoder converter owns a learned causal start latent `X_hat^(l)_0` (`+D_l`, Section 2.1.2).
    /// - Level-2 `Linear` chunker has `C_2 * D_1 * D_2 + D_2` parameters (`4d^2 + d`), which is `4d` fewer
    ///   than the Table 10–12 chunker row (`4d^2 + 5d`); exact extra ops in the paper table are unspecified.
    /// - Table 12 prints `9728`/`2432` on converter rows as apparent typos while its parameter counts match `d=1920`.
    pub fn parameter_breakdown(&self) -> DomainResult<ParameterBreakdown> {
        self.validate()?;
        let mut modules = Vec::new();
        modules.push((
            "enc_embedder".into(),
            checked_mul_param(self.vocab_size, self.base_embed_dim, "enc_embedder")?,
        ));

        let mut prev_dim = self.base_embed_dim;
        for (idx, level) in self.levels.iter().enumerate() {
            let level_no = idx + 1;
            let chunker_params = match level.chunker_kind {
                ChunkerKind::Concatenate => 0,
                ChunkerKind::Linear | ChunkerKind::Conv1d => {
                    let in_cat = checked_mul_param(level.chunk_length, prev_dim, "chunker")?;
                    let w = checked_mul_param(level.hidden_dim, in_cat, "chunker")?;
                    checked_add_param(w, level.hidden_dim, "chunker")?
                }
                ChunkerKind::MeanPoolLinear => {
                    let w = checked_mul_param(level.hidden_dim, prev_dim, "chunker")?;
                    checked_add_param(w, level.hidden_dim, "chunker")?
                }
            };
            modules.push((format!("enc_l{level_no}_chunker"), chunker_params));

            let enc_params = checked_add_param(
                llama_stack_param_count(
                    level.encoder_num_layers,
                    level.hidden_dim,
                    level.intermediate_dim,
                    level.num_attention_heads,
                    level.num_kv_heads,
                )?,
                level.hidden_dim,
                "context_encoder",
            )?;
            modules.push((format!("enc_l{level_no}_context_encoder"), enc_params));
            prev_dim = level.hidden_dim;
        }

        for idx in (0..self.levels.len()).rev() {
            let level_no = idx + 1;
            let level = &self.levels[idx];
            let dec = self.resolve_decoder_geometry(idx)?;
            let conv_out = checked_mul_param(level.converter_prefix_len, dec.out_dim, "converter")?;
            let conv_w = checked_mul_param(level.hidden_dim, conv_out, "converter")?;
            let conv_params = checked_add_param(
                checked_add_param(conv_w, conv_out, "converter")?,
                level.hidden_dim,
                "converter",
            )?;
            modules.push((format!("dec_l{level_no}_converter"), conv_params));

            let dec_params = checked_add_param(
                llama_stack_param_count(
                    dec.num_layers,
                    dec.out_dim,
                    dec.intermediate_dim,
                    dec.num_attention_heads,
                    dec.num_kv_heads,
                )?,
                dec.out_dim,
                "context_decoder",
            )?;
            modules.push((format!("dec_l{level_no}_context_decoder"), dec_params));
        }

        let dec_emb = checked_mul_param(
            self.vocab_size,
            self.decoder_token_embed_dim,
            "dec_token_embedder",
        )?;
        modules.push(("dec_token_embedder".into(), dec_emb));
        modules.push(("lm_head".into(), dec_emb));

        if self.include_token_level_recursive_loss
            && self.decoder_token_embed_dim != self.base_embed_dim
        {
            modules.push((
                "dec_to_base_rec_proj".into(),
                checked_mul_param(
                    self.base_embed_dim,
                    self.decoder_token_embed_dim,
                    "dec_to_base_rec_proj",
                )?,
            ));
        }

        let total = modules
            .iter()
            .try_fold(0usize, |acc, (_, n)| checked_add_param(acc, *n, "total"))?;
        Ok(ParameterBreakdown { modules, total })
    }

    /// Returns a clone configured with an explicit recursive reconstruction weight `alpha`.
    pub fn with_recursive_loss_weight(mut self, alpha: f64) -> Self {
        self.recursive_loss_weight = alpha;
        self
    }

    /// Paper Table 10 / §3.1 main-experiment preset: PHOTON 600M (`L=2, C_1=4, C_2=4, alpha=0.0`).
    pub fn photon_600m() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 416,
            decoder_token_embed_dim: 1_664,
            levels: vec![
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_664,
                    intermediate_dim: 4_096,
                    encoder_num_layers: 4,
                    decoder_num_layers: 4,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Concatenate,
                },
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_664,
                    intermediate_dim: 4_096,
                    encoder_num_layers: 4,
                    decoder_num_layers: 4,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Linear,
                },
            ],
            recursive_loss_weight: 0.0,
            recursive_loss_kind: RecursiveLossKind::CosineDistance,
            recursive_loss_reduction: RecursiveLossReduction::PaperEq1TokenNormalized,
            include_token_level_recursive_loss: false,
            recursive_loss_stop_grad_encoder: false,
            training_decode_mode: TrainingDecodeMode::TeacherForced,
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            max_seq_len: default_max_seq_len(),
        }
    }

    /// Paper Appendix B.1 ablation preset: PHOTON 600M with `alpha = 0.3`.
    pub fn photon_600m_ablation() -> Self {
        Self::photon_600m().with_recursive_loss_weight(0.3)
    }

    /// Paper Table 11 / §3.1 main-experiment preset: PHOTON 900M (`L=2, C_1=4, C_2=4, alpha=0.0`).
    pub fn photon_900m() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 448,
            decoder_token_embed_dim: 1_792,
            levels: vec![
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_792,
                    intermediate_dim: 4_608,
                    encoder_num_layers: 5,
                    decoder_num_layers: 5,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Concatenate,
                },
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_792,
                    intermediate_dim: 4_608,
                    encoder_num_layers: 5,
                    decoder_num_layers: 5,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Linear,
                },
            ],
            recursive_loss_weight: 0.0,
            recursive_loss_kind: RecursiveLossKind::CosineDistance,
            recursive_loss_reduction: RecursiveLossReduction::PaperEq1TokenNormalized,
            include_token_level_recursive_loss: false,
            recursive_loss_stop_grad_encoder: false,
            training_decode_mode: TrainingDecodeMode::TeacherForced,
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            max_seq_len: default_max_seq_len(),
        }
    }

    /// Paper Table 12 / §3.1 main-experiment preset: PHOTON 1.2B (`L=2, C_1=4, C_2=4, alpha=0.0`).
    pub fn photon_1_2b() -> Self {
        Self {
            vocab_size: 32_000,
            base_embed_dim: 480,
            decoder_token_embed_dim: 1_920,
            levels: vec![
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_920,
                    intermediate_dim: 5_120,
                    encoder_num_layers: 6,
                    decoder_num_layers: 6,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Concatenate,
                },
                HierarchyLevelConfig {
                    chunk_length: 4,
                    hidden_dim: 1_920,
                    intermediate_dim: 5_120,
                    encoder_num_layers: 6,
                    decoder_num_layers: 6,
                    num_attention_heads: 32,
                    num_kv_heads: 32,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Linear,
                },
            ],
            recursive_loss_weight: 0.0,
            recursive_loss_kind: RecursiveLossKind::CosineDistance,
            recursive_loss_reduction: RecursiveLossReduction::PaperEq1TokenNormalized,
            include_token_level_recursive_loss: false,
            recursive_loss_stop_grad_encoder: false,
            training_decode_mode: TrainingDecodeMode::TeacherForced,
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            max_seq_len: default_max_seq_len(),
        }
    }

    /// Small preset for fast unit tests and local experimentation (`L=2, C_1=2, C_2=2, alpha=0.3`).
    pub fn tiny() -> Self {
        Self {
            vocab_size: 256,
            base_embed_dim: 32,
            decoder_token_embed_dim: 64,
            levels: vec![
                HierarchyLevelConfig {
                    chunk_length: 2,
                    hidden_dim: 64,
                    intermediate_dim: 128,
                    encoder_num_layers: 2,
                    decoder_num_layers: 2,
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
                    hidden_dim: 64,
                    intermediate_dim: 128,
                    encoder_num_layers: 2,
                    decoder_num_layers: 2,
                    num_attention_heads: 4,
                    num_kv_heads: 4,
                    decoder_intermediate_dim: None,
                    decoder_num_attention_heads: None,
                    decoder_num_kv_heads: None,
                    converter_prefix_len: 2,
                    chunker_kind: ChunkerKind::Linear,
                },
            ],
            recursive_loss_weight: 0.3,
            recursive_loss_kind: RecursiveLossKind::CosineDistance,
            recursive_loss_reduction: RecursiveLossReduction::PaperEq1TokenNormalized,
            include_token_level_recursive_loss: false,
            recursive_loss_stop_grad_encoder: false,
            training_decode_mode: TrainingDecodeMode::TeacherForced,
            rms_norm_eps: default_rms_norm_eps(),
            rope_theta: default_rope_theta(),
            max_seq_len: 256,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_paper_presets_are_valid_and_match_appendix_c2_breakdown() {
        let find_mod = |bd: &ParameterBreakdown, name: &str| -> usize {
            bd.modules
                .iter()
                .find(|(k, _)| k == name)
                .unwrap_or_else(|| panic!("missing module '{name}' in breakdown"))
                .1
        };

        // Tables 4–6: Vanilla exact per-module & total match
        let v600 = VanillaConfig::vanilla_600m().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&v600, "token_embedding"), 53_248_000);
        assert_eq!(find_mod(&v600, "transformer_blocks"), 504_418_304);
        assert_eq!(find_mod(&v600, "final_norm"), 1_664);
        assert_eq!(find_mod(&v600, "lm_head"), 53_248_000);
        assert_eq!(v600.total, 610_915_968);

        let v900 = VanillaConfig::vanilla_900m().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&v900, "token_embedding"), 57_344_000);
        assert_eq!(find_mod(&v900, "transformer_blocks"), 752_424_960);
        assert_eq!(find_mod(&v900, "final_norm"), 1_792);
        assert_eq!(find_mod(&v900, "lm_head"), 57_344_000);
        assert_eq!(v900.total, 867_114_752);

        let v12b = VanillaConfig::vanilla_1_2b().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&v12b, "token_embedding"), 61_440_000);
        assert_eq!(find_mod(&v12b, "transformer_blocks"), 1_061_775_360);
        assert_eq!(find_mod(&v12b, "final_norm"), 1_920);
        assert_eq!(find_mod(&v12b, "lm_head"), 61_440_000);
        assert_eq!(v12b.total, 1_184_657_280);

        // Tables 7–9: Block exact per-module match (+d on ctx_converter for learned start latent)
        let b600 = BlockTransformerConfig::block_600m()
            .parameter_breakdown()
            .unwrap();
        assert_eq!(find_mod(&b600, "block_embedder"), 13_312_000);
        assert_eq!(find_mod(&b600, "block_decoder"), 252_210_816);
        assert_eq!(find_mod(&b600, "ctx_converter"), 5_541_120 + 1_664);
        assert_eq!(find_mod(&b600, "token_embedder"), 53_248_000);
        assert_eq!(find_mod(&b600, "token_decoder"), 252_210_816);
        assert_eq!(find_mod(&b600, "lm_head"), 53_248_000);
        assert_eq!(b600.total, 629_770_752 + 1_664);

        let b900 = BlockTransformerConfig::block_900m()
            .parameter_breakdown()
            .unwrap();
        assert_eq!(find_mod(&b900, "block_embedder"), 14_336_000);
        assert_eq!(find_mod(&b900, "block_decoder"), 376_214_272);
        assert_eq!(find_mod(&b900, "ctx_converter"), 6_426_112 + 1_792);
        assert_eq!(find_mod(&b900, "token_embedder"), 57_344_000);
        assert_eq!(find_mod(&b900, "token_decoder"), 376_214_272);
        assert_eq!(find_mod(&b900, "lm_head"), 57_344_000);
        assert_eq!(b900.total, 887_878_656 + 1_792);

        let b12b = BlockTransformerConfig::block_1_2b()
            .parameter_breakdown()
            .unwrap();
        assert_eq!(find_mod(&b12b, "block_embedder"), 15_360_000);
        assert_eq!(find_mod(&b12b, "block_decoder"), 530_889_600);
        assert_eq!(find_mod(&b12b, "ctx_converter"), 7_376_640 + 1_920);
        assert_eq!(find_mod(&b12b, "token_embedder"), 61_440_000);
        assert_eq!(find_mod(&b12b, "token_decoder"), 530_889_600);
        assert_eq!(find_mod(&b12b, "lm_head"), 61_440_000);
        assert_eq!(b12b.total, 1_207_395_840 + 1_920);

        // Tables 10–12: PHOTON exact per-module match (-4d on l2 chunker, +d on each converter => -2d net)
        let p600 = PhotonConfig::photon_600m().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&p600, "enc_embedder"), 13_312_000);
        assert_eq!(find_mod(&p600, "enc_l1_chunker"), 0);
        assert_eq!(find_mod(&p600, "enc_l1_context_encoder"), 126_106_240);
        assert_eq!(find_mod(&p600, "enc_l2_chunker"), 11_083_904 - 4 * 1_664);
        assert_eq!(find_mod(&p600, "enc_l2_context_encoder"), 126_106_240);
        assert_eq!(find_mod(&p600, "dec_l2_converter"), 5_541_120 + 1_664);
        assert_eq!(find_mod(&p600, "dec_l2_context_decoder"), 126_106_240);
        assert_eq!(find_mod(&p600, "dec_l1_converter"), 5_541_120 + 1_664);
        assert_eq!(find_mod(&p600, "dec_l1_context_decoder"), 126_106_240);
        assert_eq!(find_mod(&p600, "dec_token_embedder"), 53_248_000);
        assert_eq!(find_mod(&p600, "lm_head"), 53_248_000);
        assert_eq!(p600.total, 646_399_104 - 2 * 1_664);

        let p900 = PhotonConfig::photon_900m().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&p900, "enc_embedder"), 14_336_000);
        assert_eq!(find_mod(&p900, "enc_l1_chunker"), 0);
        assert_eq!(find_mod(&p900, "enc_l1_context_encoder"), 188_108_032);
        assert_eq!(find_mod(&p900, "enc_l2_chunker"), 12_854_016 - 4 * 1_792);
        assert_eq!(find_mod(&p900, "enc_l2_context_encoder"), 188_108_032);
        assert_eq!(find_mod(&p900, "dec_l2_converter"), 6_426_112 + 1_792);
        assert_eq!(find_mod(&p900, "dec_l2_context_decoder"), 188_108_032);
        assert_eq!(find_mod(&p900, "dec_l1_converter"), 6_426_112 + 1_792);
        assert_eq!(find_mod(&p900, "dec_l1_context_decoder"), 188_108_032);
        assert_eq!(find_mod(&p900, "dec_token_embedder"), 57_344_000);
        assert_eq!(find_mod(&p900, "lm_head"), 57_344_000);
        assert_eq!(p900.total, 907_162_368 - 2 * 1_792);

        let p12b = PhotonConfig::photon_1_2b().parameter_breakdown().unwrap();
        assert_eq!(find_mod(&p12b, "enc_embedder"), 15_360_000);
        assert_eq!(find_mod(&p12b, "enc_l1_chunker"), 0);
        assert_eq!(find_mod(&p12b, "enc_l1_context_encoder"), 265_445_760);
        assert_eq!(find_mod(&p12b, "enc_l2_chunker"), 14_755_200 - 4 * 1_920);
        assert_eq!(find_mod(&p12b, "enc_l2_context_encoder"), 265_445_760);
        assert_eq!(find_mod(&p12b, "dec_l2_converter"), 7_376_640 + 1_920);
        assert_eq!(find_mod(&p12b, "dec_l2_context_decoder"), 265_445_760);
        assert_eq!(find_mod(&p12b, "dec_l1_converter"), 7_376_640 + 1_920);
        assert_eq!(find_mod(&p12b, "dec_l1_context_decoder"), 265_445_760);
        assert_eq!(find_mod(&p12b, "dec_token_embedder"), 61_440_000);
        assert_eq!(find_mod(&p12b, "lm_head"), 61_440_000);
        assert_eq!(p12b.total, 1_229_531_520 - 2 * 1_920);

        // Paper §3.1 main presets use alpha = 0.0; ablation preset uses 0.3
        assert_eq!(PhotonConfig::photon_600m().recursive_loss_weight, 0.0);
        assert_eq!(
            PhotonConfig::photon_600m_ablation().recursive_loss_weight,
            0.3
        );
    }

    #[test]
    fn validates_block_and_photon_constructibility_invariants() {
        let mut block = BlockTransformerConfig::tiny();
        block.rms_norm_eps = -1.0;
        assert!(block.validate().is_err());

        let mut block2 = BlockTransformerConfig::tiny();
        block2.intermediate_dim = 0;
        assert!(block2.validate().is_err());

        let mut photon = PhotonConfig::tiny();
        // Odd decoder head dim (60 / 4 = 15) must be rejected at validate() time
        photon.decoder_token_embed_dim = 60;
        assert!(photon.validate().is_err());

        // seq_len > max_seq_len must be rejected by level_unit_counts
        let tiny = PhotonConfig::tiny();
        assert!(tiny.level_unit_counts(512).is_err());

        // RoPE byte capacity > isize::MAX (fits in usize elements, overflows f32 Vec<f32> bytes)
        let mut huge_vanilla = VanillaConfig::tiny(); // head_dim = 16, half_dim = 8
        huge_vanilla.max_seq_len = (isize::MAX as usize) / (8 * std::mem::size_of::<f32>()) + 1;
        assert!(huge_vanilla.validate().is_err());

        let mut huge_block = BlockTransformerConfig::tiny();
        huge_block.max_seq_len = (isize::MAX as usize) / (8 * std::mem::size_of::<f32>())
            * huge_block.block_length
            + huge_block.block_length;
        assert!(huge_block.validate().is_err());

        let mut huge_photon = PhotonConfig::tiny();
        huge_photon.max_seq_len = (isize::MAX as usize) / (8 * std::mem::size_of::<f32>()) + 1;
        assert!(huge_photon.validate().is_err());
    }

    #[test]
    fn level_unit_counts_match_paper_definition() {
        let cfg = PhotonConfig::photon_600m();
        assert_eq!(cfg.meta_context_length().unwrap(), 16);
        assert_eq!(cfg.level_unit_counts(2048).unwrap(), vec![2048, 512, 128]);
    }

    #[test]
    fn rejects_non_divisible_sequence_length() {
        let cfg = PhotonConfig::photon_600m();
        let err = cfg.level_unit_counts(100).unwrap_err();
        assert_eq!(
            err,
            DomainError::SequenceLengthNotDivisible {
                seq_len: 100,
                meta_context_len: 16,
            }
        );
    }

    #[test]
    fn rejects_concatenate_dimension_mismatch() {
        let mut cfg = PhotonConfig::tiny();
        cfg.levels[0].hidden_dim = 128;
        let err = cfg.validate().unwrap_err();
        assert_eq!(
            err,
            DomainError::DimensionMismatch {
                level: 1,
                expected: 64,
                actual: 128,
            }
        );
    }
}
