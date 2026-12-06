use std::any::Any;

use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Linear, VarMap};
use photon_domain::{
    BlockTransformerConfig, DomainError, DomainResult, HierarchyLevelConfig, SequenceBackbonePort,
    StreamState, VanillaConfig,
};

use crate::candle_backend::device::{linear_forward, map_candle_err, tensor_bytes, typed_matmul};
use crate::candle_backend::init::{DeterministicRng, normal_var, ones_var};

/// Shared configuration for a LLaMA-style causal Transformer stack.
///
/// Reused across Vanilla Transformer, Block Transformer, and PHOTON
/// (`ContextEncoder F^(l)` and local `ContextDecoder G^(l)`).
#[derive(Debug, Clone, PartialEq)]
pub struct LlamaBlockConfig {
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub max_seq_len: usize,
}

impl LlamaBlockConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_dim / self.num_attention_heads
    }

    pub fn from_vanilla(cfg: &VanillaConfig) -> Self {
        Self {
            hidden_dim: cfg.hidden_dim,
            intermediate_dim: cfg.intermediate_dim,
            num_layers: cfg.num_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_kv_heads,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            max_seq_len: cfg.max_seq_len,
        }
    }

    pub fn from_block_decoder(cfg: &BlockTransformerConfig) -> DomainResult<Self> {
        Ok(Self {
            hidden_dim: cfg.hidden_dim,
            intermediate_dim: cfg.intermediate_dim,
            num_layers: cfg.block_decoder_layers,
            num_attention_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_kv_heads,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            max_seq_len: cfg.global_block_max_seq_len()?,
        })
    }

    pub fn from_photon_level(
        level: &HierarchyLevelConfig,
        num_layers: usize,
        rms_norm_eps: f64,
        rope_theta: f32,
        max_seq_len: usize,
    ) -> Self {
        Self {
            hidden_dim: level.hidden_dim,
            intermediate_dim: level.intermediate_dim,
            num_layers,
            num_attention_heads: level.num_attention_heads,
            num_kv_heads: level.num_kv_heads,
            rms_norm_eps,
            rope_theta,
            max_seq_len,
        }
    }
}

/// Numerically stable RMSNorm (computes variance in F32, multiplies learned scale in input dtype).
#[derive(Debug, Clone)]
pub struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    pub fn parameter_bytes(&self) -> usize {
        tensor_bytes(&self.weight)
    }

    pub fn new(
        varmap: &VarMap,
        name: &str,
        hidden_dim: usize,
        eps: f64,
        dtype: DType,
        device: &Device,
    ) -> DomainResult<Self> {
        let weight = ones_var(varmap, name, (hidden_dim,), dtype, device)?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> DomainResult<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32).map_err(map_candle_err)?;
        let variance = x_f32
            .sqr()
            .and_then(|t| t.mean_keepdim(D::Minus1))
            .map_err(map_candle_err)?;
        let denom = (variance + self.eps)
            .and_then(|t| t.sqrt())
            .map_err(map_candle_err)?;
        let normed = x_f32
            .broadcast_div(&denom)
            .and_then(|t| t.to_dtype(orig_dtype))
            .map_err(map_candle_err)?;
        normed.broadcast_mul(&self.weight).map_err(map_candle_err)
    }
}

/// Precomputed Rotary Positional Embeddings (RoPE) supporting arbitrary `pos_offset`
/// (global positions for encoders/Vanilla, or `pos_offset = 0` per chunk for local decoders).
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    half_dim: usize,
    max_seq_len: usize,
}

impl RotaryEmbedding {
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        theta: f32,
        dtype: DType,
        device: &Device,
    ) -> DomainResult<Self> {
        if !head_dim.is_multiple_of(2) || head_dim == 0 {
            return Err(DomainError::InvalidParameter {
                name: "head_dim",
                reason: format!("RoPE requires positive even head_dim, got {head_dim}"),
            });
        }
        let half_dim = head_dim / 2;
        let table_elems =
            max_seq_len
                .checked_mul(half_dim)
                .ok_or(DomainError::InvalidParameter {
                    name: "max_seq_len",
                    reason: "RoPE table size (max_seq_len * head_dim / 2) overflow".into(),
                })?;
        let table_bytes = table_elems.checked_mul(std::mem::size_of::<f32>()).ok_or(
            DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: "RoPE table byte size overflow".into(),
            },
        )?;
        if table_bytes > isize::MAX as usize {
            return Err(DomainError::InvalidParameter {
                name: "max_seq_len",
                reason: format!(
                    "RoPE table byte size ({table_bytes}) exceeds Rust allocation limit (isize::MAX)"
                ),
            });
        }
        let inv_freq: Vec<f32> = (0..half_dim)
            .map(|i| 1.0_f32 / theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        let mut cos_vals = Vec::with_capacity(table_elems);
        let mut sin_vals = Vec::with_capacity(table_elems);
        for pos in 0..max_seq_len {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
        }

        let cos = Tensor::from_vec(cos_vals, (max_seq_len, half_dim), device)
            .and_then(|t| t.to_dtype(dtype))
            .map_err(map_candle_err)?;
        let sin = Tensor::from_vec(sin_vals, (max_seq_len, half_dim), device)
            .and_then(|t| t.to_dtype(dtype))
            .map_err(map_candle_err)?;

        Ok(Self {
            cos,
            sin,
            half_dim,
            max_seq_len,
        })
    }

    /// Applies rotary embeddings to `q` (`[B, H, S, D]`) and `k` (`[B, H_kv, S, D]`).
    pub fn apply(
        &self,
        q: &Tensor,
        k: &Tensor,
        pos_offset: usize,
    ) -> DomainResult<(Tensor, Tensor)> {
        let seq_len = q.dim(2).map_err(map_candle_err)?;
        if pos_offset + seq_len > self.max_seq_len {
            return Err(DomainError::InvalidInput(format!(
                "sequence position {} exceeds RoPE max_seq_len {}",
                pos_offset + seq_len,
                self.max_seq_len
            )));
        }

        let cos = self
            .cos
            .narrow(0, pos_offset, seq_len)
            .and_then(|t| t.reshape((1, 1, seq_len, self.half_dim)))
            .map_err(map_candle_err)?;
        let sin = self
            .sin
            .narrow(0, pos_offset, seq_len)
            .and_then(|t| t.reshape((1, 1, seq_len, self.half_dim)))
            .map_err(map_candle_err)?;

        let q_rot = self.rotate_tensor(q, &cos, &sin)?;
        let k_rot = self.rotate_tensor(k, &cos, &sin)?;
        Ok((q_rot, k_rot))
    }

    fn rotate_tensor(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> DomainResult<Tensor> {
        let x1 = x
            .narrow(D::Minus1, 0, self.half_dim)
            .map_err(map_candle_err)?;
        let x2 = x
            .narrow(D::Minus1, self.half_dim, self.half_dim)
            .map_err(map_candle_err)?;
        let r1 = x1
            .broadcast_mul(cos)
            .and_then(|a| x2.broadcast_mul(sin).and_then(|b| a - b))
            .map_err(map_candle_err)?;
        let r2 = x1
            .broadcast_mul(sin)
            .and_then(|a| x2.broadcast_mul(cos).and_then(|b| a + b))
            .map_err(map_candle_err)?;
        Tensor::cat(&[&r1, &r2], D::Minus1).map_err(map_candle_err)
    }
}

/// Per-layer key/value cache entry (`[B, num_kv_heads, seq_len, head_dim]`).
#[derive(Debug, Clone, Default)]
pub struct LayerKvCache {
    pub k: Option<Tensor>,
    pub v: Option<Tensor>,
}

impl LayerKvCache {
    pub fn seq_len(&self) -> usize {
        self.k.as_ref().and_then(|t| t.dim(2).ok()).unwrap_or(0)
    }

    pub fn memory_bytes(&self) -> usize {
        let k_bytes = self
            .k
            .as_ref()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .unwrap_or(0);
        let v_bytes = self
            .v
            .as_ref()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .unwrap_or(0);
        k_bytes + v_bytes
    }

    pub fn clear(&mut self) {
        self.k = None;
        self.v = None;
    }
}

/// Multi-layer KV cache implementing the domain `StreamState` abstraction.
#[derive(Debug, Clone)]
pub struct LlamaKvCache {
    layers: Vec<LayerKvCache>,
    /// Detaches cached tensors during inference; can be disabled for differentiable rollout training.
    detach_on_update: bool,
}

impl LlamaKvCache {
    pub fn new(num_layers: usize, detach_on_update: bool) -> Self {
        Self {
            layers: vec![LayerKvCache::default(); num_layers],
            detach_on_update,
        }
    }

    /// Returns cloned per-layer `(K, V)` cached tensors for exact numerical verification (e.g. Theorem A.6).
    pub fn layer_kv_tensors(&self) -> Vec<Option<(Tensor, Tensor)>> {
        self.layers
            .iter()
            .map(|l| match (&l.k, &l.v) {
                (Some(k), Some(v)) => Some((k.clone(), v.clone())),
                _ => None,
            })
            .collect()
    }

    pub fn layer_mut(&mut self, index: usize) -> DomainResult<&mut LayerKvCache> {
        let num_layers = self.layers.len();
        self.layers.get_mut(index).ok_or_else(|| {
            DomainError::InvalidInput(format!(
                "kv cache layer index {index} out of bounds (layers={num_layers})"
            ))
        })
    }

    pub fn detach_on_update(&self) -> bool {
        self.detach_on_update
    }
}

impl StreamState for LlamaKvCache {
    fn memory_bytes(&self) -> usize {
        self.layers.iter().map(LayerKvCache::memory_bytes).sum()
    }

    fn seq_len(&self) -> usize {
        self.layers.first().map(LayerKvCache::seq_len).unwrap_or(0)
    }

    fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// LLaMA SwiGLU feed-forward network (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
#[derive(Debug, Clone)]
pub struct SwiGluMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGluMlp {
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        hidden_dim: usize,
        intermediate_dim: usize,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let std_dev = 0.02_f32;
        let gate_w = normal_var(
            varmap,
            &format!("{prefix}.gate_proj.weight"),
            (intermediate_dim, hidden_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        let up_w = normal_var(
            varmap,
            &format!("{prefix}.up_proj.weight"),
            (intermediate_dim, hidden_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        let down_w = normal_var(
            varmap,
            &format!("{prefix}.down_proj.weight"),
            (hidden_dim, intermediate_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        Ok(Self {
            gate_proj: Linear::new(gate_w, None),
            up_proj: Linear::new(up_w, None),
            down_proj: Linear::new(down_w, None),
        })
    }

    pub fn forward(&self, x: &Tensor) -> DomainResult<Tensor> {
        let gate_pre = linear_forward(&self.gate_proj, x)?;
        let gate = candle_nn::ops::silu(&gate_pre).map_err(map_candle_err)?;
        let up = linear_forward(&self.up_proj, x)?;
        let fused = gate.mul(&up).map_err(map_candle_err)?;
        linear_forward(&self.down_proj, &fused)
    }
}

/// LLaMA causal multi-head / grouped-query self-attention with RoPE and optional KV cache.
#[derive(Debug, Clone)]
pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        cfg: &LlamaBlockConfig,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let head_dim = cfg.head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_kv_heads * head_dim;
        let std_dev = 0.02_f32;

        let q_w = normal_var(
            varmap,
            &format!("{prefix}.q_proj.weight"),
            (q_dim, cfg.hidden_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        let k_w = normal_var(
            varmap,
            &format!("{prefix}.k_proj.weight"),
            (kv_dim, cfg.hidden_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        let v_w = normal_var(
            varmap,
            &format!("{prefix}.v_proj.weight"),
            (kv_dim, cfg.hidden_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;
        let o_w = normal_var(
            varmap,
            &format!("{prefix}.o_proj.weight"),
            (cfg.hidden_dim, q_dim),
            std_dev,
            dtype,
            device,
            rng,
        )?;

        Ok(Self {
            q_proj: Linear::new(q_w, None),
            k_proj: Linear::new(k_w, None),
            v_proj: Linear::new(v_w, None),
            o_proj: Linear::new(o_w, None),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        kv_cache: Option<(&mut LayerKvCache, bool)>,
    ) -> DomainResult<Tensor> {
        let (batch, q_len, hidden_dim) = x.dims3().map_err(map_candle_err)?;
        let orig_dtype = x.dtype();

        let q = linear_forward(&self.q_proj, x)?
            .reshape((batch, q_len, self.num_heads, self.head_dim))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(map_candle_err)?;
        let k = linear_forward(&self.k_proj, x)?
            .reshape((batch, q_len, self.num_kv_heads, self.head_dim))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(map_candle_err)?;
        let v = linear_forward(&self.v_proj, x)?
            .reshape((batch, q_len, self.num_kv_heads, self.head_dim))
            .and_then(|t| t.transpose(1, 2))
            .and_then(|t| t.contiguous())
            .map_err(map_candle_err)?;

        let (q, mut k) = rope.apply(&q, &k, pos_offset)?;
        let mut v = v;

        if let Some((cache, detach)) = kv_cache {
            if let (Some(prev_k), Some(prev_v)) = (&cache.k, &cache.v) {
                k = Tensor::cat(&[prev_k, &k], 2).map_err(map_candle_err)?;
                v = Tensor::cat(&[prev_v, &v], 2).map_err(map_candle_err)?;
            }
            if detach {
                cache.k = Some(k.detach());
                cache.v = Some(v.detach());
            } else {
                cache.k = Some(k.clone());
                cache.v = Some(v.clone());
            }
        }

        let k_len = k.dim(2).map_err(map_candle_err)?;
        let k_exp = self.repeat_kv(&k, batch, k_len)?;
        let v_exp = self.repeat_kv(&v, batch, k_len)?;

        let scale = 1.0_f64 / (self.head_dim as f64).sqrt();
        // Upcast Q and K^T to F32 BEFORE matmul so F16 attention scores never overflow (H7).
        let q_f32 = q.to_dtype(DType::F32).map_err(map_candle_err)?;
        let k_t_f32 = k_exp
            .transpose(2, 3)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.to_dtype(DType::F32))
            .map_err(map_candle_err)?;
        let scores =
            (q_f32.matmul(&k_t_f32).map_err(map_candle_err)? * scale).map_err(map_candle_err)?;

        let masked_scores = if q_len > 1 {
            let allowed = build_causal_allowed_mask(q_len, k_len, pos_offset, x.device())?
                .broadcast_as(scores.shape())
                .map_err(map_candle_err)?;
            let neg_inf = Tensor::new(f32::NEG_INFINITY, x.device())
                .and_then(|t| t.broadcast_as(scores.shape()))
                .map_err(map_candle_err)?;
            allowed
                .where_cond(&scores, &neg_inf)
                .map_err(map_candle_err)?
        } else {
            scores
        };

        let attn_weights = candle_nn::ops::softmax(&masked_scores, D::Minus1)
            .and_then(|t| t.to_dtype(orig_dtype))
            .map_err(map_candle_err)?;

        let v_contig = v_exp.contiguous().map_err(map_candle_err)?;
        let attn_out = typed_matmul(&attn_weights, &v_contig)?
            .transpose(1, 2)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.reshape((batch, q_len, hidden_dim)))
            .map_err(map_candle_err)?;

        linear_forward(&self.o_proj, &attn_out)
    }

    fn repeat_kv(&self, x: &Tensor, batch: usize, k_len: usize) -> DomainResult<Tensor> {
        let groups = self.num_heads / self.num_kv_heads;
        if groups == 1 {
            return Ok(x.clone());
        }
        x.unsqueeze(2)
            .and_then(|t| t.expand((batch, self.num_kv_heads, groups, k_len, self.head_dim)))
            .and_then(|t| t.reshape((batch, self.num_heads, k_len, self.head_dim)))
            .map_err(map_candle_err)
    }
}

fn build_causal_allowed_mask(
    q_len: usize,
    k_len: usize,
    pos_offset: usize,
    device: &Device,
) -> DomainResult<Tensor> {
    let mut data = vec![0u8; q_len * k_len];
    for qi in 0..q_len {
        let abs_q = pos_offset + qi;
        for kj in 0..k_len {
            if kj <= abs_q {
                data[qi * k_len + kj] = 1;
            }
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device).map_err(map_candle_err)
}

/// Single Pre-Norm LLaMA decoder block (`RMSNorm -> CausalAttention -> Residual -> RMSNorm -> SwiGLU -> Residual`).
#[derive(Debug, Clone)]
pub struct LlamaDecoderBlock {
    input_norm: RmsNorm,
    attn: CausalSelfAttention,
    post_attn_norm: RmsNorm,
    mlp: SwiGluMlp,
}

impl LlamaDecoderBlock {
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        cfg: &LlamaBlockConfig,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let input_norm = RmsNorm::new(
            varmap,
            &format!("{prefix}.input_layernorm.weight"),
            cfg.hidden_dim,
            cfg.rms_norm_eps,
            dtype,
            device,
        )?;
        let attn = CausalSelfAttention::new(
            varmap,
            &format!("{prefix}.self_attn"),
            cfg,
            dtype,
            device,
            rng,
        )?;
        let post_attn_norm = RmsNorm::new(
            varmap,
            &format!("{prefix}.post_attention_layernorm.weight"),
            cfg.hidden_dim,
            cfg.rms_norm_eps,
            dtype,
            device,
        )?;
        let mlp = SwiGluMlp::new(
            varmap,
            &format!("{prefix}.mlp"),
            cfg.hidden_dim,
            cfg.intermediate_dim,
            dtype,
            device,
            rng,
        )?;
        Ok(Self {
            input_norm,
            attn,
            post_attn_norm,
            mlp,
        })
    }

    pub fn parameter_bytes(&self) -> usize {
        tensor_bytes(&self.input_norm.weight)
            + tensor_bytes(&self.post_attn_norm.weight)
            + tensor_bytes(self.attn.q_proj.weight())
            + tensor_bytes(self.attn.k_proj.weight())
            + tensor_bytes(self.attn.v_proj.weight())
            + tensor_bytes(self.attn.o_proj.weight())
            + tensor_bytes(self.mlp.gate_proj.weight())
            + tensor_bytes(self.mlp.up_proj.weight())
            + tensor_bytes(self.mlp.down_proj.weight())
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RotaryEmbedding,
        pos_offset: usize,
        kv_cache: Option<(&mut LayerKvCache, bool)>,
    ) -> DomainResult<Tensor> {
        let normed = self.input_norm.forward(x)?;
        let attn_out = self.attn.forward(&normed, rope, pos_offset, kv_cache)?;
        let h = (x + attn_out).map_err(map_candle_err)?;
        let normed2 = self.post_attn_norm.forward(&h)?;
        let mlp_out = self.mlp.forward(&normed2)?;
        (&h + mlp_out).map_err(map_candle_err)
    }
}

/// Multi-layer LLaMA stack implementing `SequenceBackbonePort<Tensor, LlamaKvCache>`.
#[derive(Debug, Clone)]
pub struct LlamaStack {
    blocks: Vec<LlamaDecoderBlock>,
    rope: RotaryEmbedding,
}

impl LlamaStack {
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        cfg: &LlamaBlockConfig,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let rope = RotaryEmbedding::new(
            cfg.head_dim(),
            cfg.max_seq_len,
            cfg.rope_theta,
            dtype,
            device,
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for layer_idx in 0..cfg.num_layers {
            blocks.push(LlamaDecoderBlock::new(
                varmap,
                &format!("{prefix}.layers.{layer_idx}"),
                cfg,
                dtype,
                device,
                rng,
            )?);
        }
        Ok(Self { blocks, rope })
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Full stateless causal forward pass (`pos_offset = 0`, no KV caching; ideal for parallel training).
    pub fn forward_full(&self, x: &Tensor) -> DomainResult<Tensor> {
        let mut hidden = x.clone();
        for block in &self.blocks {
            hidden = block.forward(&hidden, &self.rope, 0, None)?;
        }
        Ok(hidden)
    }

    /// Stateful forward pass using `LlamaKvCache` (`pos_offset = state.seq_len()`).
    /// When `state.detach_on_update()` is true (inference), outputs are detached so no
    /// autograd graph references can accumulate across decode steps (H4).
    pub fn forward_with_state(&self, x: &Tensor, state: &mut LlamaKvCache) -> DomainResult<Tensor> {
        let pos_offset = state.seq_len();
        let detach = state.detach_on_update();
        let mut hidden = if detach { x.detach() } else { x.clone() };
        for (idx, block) in self.blocks.iter().enumerate() {
            let layer_cache = state.layer_mut(idx)?;
            hidden = block.forward(&hidden, &self.rope, pos_offset, Some((layer_cache, detach)))?;
            if detach {
                hidden = hidden.detach();
            }
        }
        Ok(hidden)
    }

    pub fn new_kv_cache(&self, detach_on_update: bool) -> LlamaKvCache {
        LlamaKvCache::new(self.blocks.len(), detach_on_update)
    }

    pub fn parameter_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(LlamaDecoderBlock::parameter_bytes)
            .sum()
    }
}

impl SequenceBackbonePort<Tensor> for LlamaStack {
    fn forward_full(&self, inputs: &Tensor) -> DomainResult<Tensor> {
        LlamaStack::forward_full(self, inputs)
    }

    fn new_state(&self, detach_on_update: bool) -> Box<dyn StreamState> {
        Box::new(LlamaKvCache::new(self.blocks.len(), detach_on_update))
    }

    fn prefill(&self, inputs: &Tensor, state: &mut dyn StreamState) -> DomainResult<Tensor> {
        let kv = state
            .as_any_mut()
            .downcast_mut::<LlamaKvCache>()
            .ok_or_else(|| {
                DomainError::Backend("LlamaStack received incompatible StreamState type".into())
            })?;
        self.forward_with_state(inputs, kv)
    }

    fn step(&self, next_input: &Tensor, state: &mut dyn StreamState) -> DomainResult<Tensor> {
        let kv = state
            .as_any_mut()
            .downcast_mut::<LlamaKvCache>()
            .ok_or_else(|| {
                DomainError::Backend("LlamaStack received incompatible StreamState type".into())
            })?;
        self.forward_with_state(next_input, kv)
    }

    fn parameter_bytes(&self) -> usize {
        LlamaStack::parameter_bytes(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_prefill_plus_step_matches_full_forward() {
        let device = Device::Cpu;
        let dtype = DType::F32;
        let cfg = LlamaBlockConfig {
            hidden_dim: 32,
            intermediate_dim: 64,
            num_layers: 2,
            num_attention_heads: 4,
            num_kv_heads: 2, // Also verifies GQA repeat_kv path!
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 64,
        };
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(12345);
        let stack = LlamaStack::new(&varmap, "stack", &cfg, dtype, &device, &mut rng).unwrap();

        let seq_len = 7usize;
        let input_vals: Vec<f32> = (0..seq_len * cfg.hidden_dim)
            .map(|_| rng.next_normal_f32(0.5))
            .collect();
        let x_full = Tensor::from_vec(input_vals, (1, seq_len, cfg.hidden_dim), &device).unwrap();

        // Full parallel causal forward
        let y_full = stack.forward_full(&x_full).unwrap();

        // Stateful prefill on [0..5] followed by two single-token steps [5] and [6]
        let mut state = stack.new_state(true);
        let x_prefill = x_full.narrow(1, 0, 5).unwrap();
        let y_prefill = stack.prefill(&x_prefill, state.as_mut()).unwrap();
        assert_eq!(state.seq_len(), 5);

        let x_step5 = x_full.narrow(1, 5, 1).unwrap();
        let y_step5 = stack.step(&x_step5, state.as_mut()).unwrap();
        assert_eq!(state.seq_len(), 6);

        let x_step6 = x_full.narrow(1, 6, 1).unwrap();
        let y_step6 = stack.step(&x_step6, state.as_mut()).unwrap();
        assert_eq!(state.seq_len(), 7);

        let y_stream = Tensor::cat(&[&y_prefill, &y_step5, &y_step6], 1).unwrap();
        let max_diff = (&y_full - &y_stream)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "KV-cached streaming output diverged from full forward: max_diff={max_diff}"
        );

        // Verify KV cache memory accounting (batch=1):
        // 2 layers * 2 (K,V) * 2 kv_heads * 7 tokens * 8 head_dim * 4 bytes (F32)
        let expected_bytes = 2 * 2 * 2 * 7 * 8 * 4;
        assert_eq!(state.memory_bytes(), expected_bytes);
    }

    #[test]
    fn backward_produces_finite_non_zero_gradients() {
        let device = Device::Cpu;
        let dtype = DType::F32;
        let cfg = LlamaBlockConfig {
            hidden_dim: 16,
            intermediate_dim: 32,
            num_layers: 1,
            num_attention_heads: 4,
            num_kv_heads: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 32,
        };
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(77);
        let stack = LlamaStack::new(&varmap, "stack", &cfg, dtype, &device, &mut rng).unwrap();

        let x = Tensor::ones((1, 4, cfg.hidden_dim), dtype, &device).unwrap();
        let y = stack.forward_full(&x).unwrap();
        let loss = y.sqr().unwrap().mean_all().unwrap();
        let grads = loss.backward().unwrap();

        let data = varmap.data().lock().unwrap();
        assert!(!data.is_empty());
        let mut any_nonzero = false;
        let mut missing = Vec::new();
        for (name, var) in data.iter() {
            let Some(g) = grads.get(var.as_tensor()) else {
                missing.push(name.clone());
                continue;
            };
            let vals = g.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "gradient for {name} must be finite"
            );
            if vals.iter().any(|v| v.abs() > 1e-9) {
                any_nonzero = true;
            }
        }
        assert!(
            missing.is_empty(),
            "missing gradients for trainable vars: {missing:?}"
        );
        assert!(
            any_nonzero,
            "expected non-zero gradients through LLaMA stack"
        );
    }

    #[test]
    fn causal_mask_enforces_exact_future_invariance_even_at_extreme_scales() {
        let device = Device::Cpu;
        let dtype = DType::F32;
        let cfg = LlamaBlockConfig {
            hidden_dim: 8,
            intermediate_dim: 16,
            num_layers: 1,
            num_attention_heads: 2,
            num_kv_heads: 2,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_seq_len: 16,
        };
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(11);
        let stack = LlamaStack::new(&varmap, "extreme", &cfg, dtype, &device, &mut rng).unwrap();

        // Scale up q_proj and k_proj weights so raw QK^T differences exceed 1e12 (far beyond 1e9).
        {
            let data = varmap.data().lock().unwrap();
            for (name, var) in data.iter() {
                if name.contains("q_proj") || name.contains("k_proj") {
                    let scaled = (var.as_tensor() * 1e6_f64).unwrap();
                    var.set(&scaled).unwrap();
                }
            }
        }

        let x_a = Tensor::from_vec(
            vec![
                1.0_f32, 0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.7, // pos 0
                -0.3, 0.8, 0.4, -0.1, 0.6, 0.2, -0.5, 0.1, // pos 1
                0.2, -0.6, 0.9, 0.5, -0.8, 0.3, 0.4, -0.2, // pos 2 (future)
            ],
            (1, 3, 8),
            &device,
        )
        .unwrap();
        let x_b = Tensor::from_vec(
            vec![
                1.0_f32, 0.5, -0.2, 0.3, 0.1, -0.4, 0.2, 0.7, // pos 0 identical
                -0.3, 0.8, 0.4, -0.1, 0.6, 0.2, -0.5, 0.1, // pos 1 identical
                99.0, 88.0, -77.0, 66.0, 55.0, -44.0, 33.0, 22.0, // pos 2 mutated wildly!
            ],
            (1, 3, 8),
            &device,
        )
        .unwrap();

        let y_a = stack.forward_full(&x_a).unwrap();
        let y_b = stack.forward_full(&x_b).unwrap();
        let diff = (&y_a.narrow(1, 0, 2).unwrap() - &y_b.narrow(1, 0, 2).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(
            diff, 0.0,
            "future token leaked through causal mask at extreme QK^T scale: diff={diff}"
        );
    }
}
