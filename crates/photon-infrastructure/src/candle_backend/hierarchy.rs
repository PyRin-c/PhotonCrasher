use candle_core::{D, DType, Device, Tensor};
use candle_nn::{Linear, VarMap};
use photon_domain::{
    ChunkPartition, ChunkerKind, ContextChunkerPort, ContextConverterPort, DomainError,
    DomainResult, GenerationMode, LatentUpdateContext, LatentUpdaterPort, RecursiveLossKind,
    RecursiveLossPort, RecursiveLossReduction,
};

use crate::candle_backend::device::{linear_forward, map_candle_err, tensor_bytes};
use crate::candle_backend::init::{DeterministicRng, normal_var, zeros_var};

/// Bottom-up Context Chunker `C^(l)_theta` implementing `ContextChunkerPort<Tensor>`.
///
/// Supports:
/// - `Concatenate`: exact concatenation (`out_dim == chunk_length * in_dim`)
/// - `Linear`: concatenation followed by a learned linear projection
/// - `Conv1d`: stride-`C_l` kernel-`C_l` 1D convolution over each chunk
/// - `MeanPoolLinear`: variable-length chunk mean pooling + linear projection (Phase 2 dynamic chunking)
#[derive(Debug, Clone)]
pub struct CandleContextChunker {
    kind: ChunkerKind,
    chunk_length: usize,
    in_dim: usize,
    out_dim: usize,
    proj: Option<Linear>,
}

impl CandleContextChunker {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        kind: ChunkerKind,
        chunk_length: usize,
        in_dim: usize,
        out_dim: usize,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let concat_dim = chunk_length * in_dim;
        let proj = match kind {
            ChunkerKind::Concatenate => {
                if out_dim != concat_dim {
                    return Err(DomainError::DimensionMismatch {
                        level: 0,
                        expected: concat_dim,
                        actual: out_dim,
                    });
                }
                None
            }
            ChunkerKind::Linear | ChunkerKind::Conv1d => {
                let w = normal_var(
                    varmap,
                    &format!("{prefix}.weight"),
                    (out_dim, concat_dim),
                    0.02_f32,
                    dtype,
                    device,
                    rng,
                )?;
                let b = zeros_var(varmap, &format!("{prefix}.bias"), (out_dim,), dtype, device)?;
                Some(Linear::new(w, Some(b)))
            }
            ChunkerKind::MeanPoolLinear => {
                let w = normal_var(
                    varmap,
                    &format!("{prefix}.weight"),
                    (out_dim, in_dim),
                    0.02_f32,
                    dtype,
                    device,
                    rng,
                )?;
                let b = zeros_var(varmap, &format!("{prefix}.bias"), (out_dim,), dtype, device)?;
                Some(Linear::new(w, Some(b)))
            }
        };

        Ok(Self {
            kind,
            chunk_length,
            in_dim,
            out_dim,
            proj,
        })
    }

    pub fn kind(&self) -> ChunkerKind {
        self.kind
    }
}

impl ContextChunkerPort<Tensor> for CandleContextChunker {
    fn chunk(&self, lower_states: &Tensor, partition: &ChunkPartition) -> DomainResult<Tensor> {
        partition.validate()?;
        let (batch, seq_len, dim) = lower_states.dims3().map_err(map_candle_err)?;
        if seq_len != partition.total_len {
            return Err(DomainError::InvalidChunkPartition(format!(
                "tensor seq_len {seq_len} does not match partition total_len {}",
                partition.total_len
            )));
        }
        if dim != self.in_dim {
            return Err(DomainError::DimensionMismatch {
                level: 0,
                expected: self.in_dim,
                actual: dim,
            });
        }

        if self.kind == ChunkerKind::MeanPoolLinear {
            // Supports arbitrary variable-length partitions for Phase 2 dynamic chunking.
            let mut pooled_chunks = Vec::with_capacity(partition.num_chunks());
            for range in &partition.chunks {
                let slice = lower_states
                    .narrow(1, range.start, range.len())
                    .map_err(map_candle_err)?;
                let mean = slice.mean_keepdim(1).map_err(map_candle_err)?;
                pooled_chunks.push(mean);
            }
            let refs: Vec<&Tensor> = pooled_chunks.iter().collect();
            let stacked = Tensor::cat(&refs, 1).map_err(map_candle_err)?;
            let linear = self.proj.as_ref().expect("MeanPoolLinear has projection");
            return linear_forward(linear, &stacked);
        }

        if !partition.is_uniform_with(self.chunk_length) {
            return Err(DomainError::InvalidChunkPartition(format!(
                "ChunkerKind::{:?} requires canonical uniform chunk_length={}, got non-uniform or mismatched partition (use MeanPoolLinear for variable-length partitions)",
                self.kind, self.chunk_length
            )));
        }

        let num_chunks = partition.num_chunks();
        let concatenated = lower_states
            .contiguous()
            .and_then(|t| t.reshape((batch, num_chunks, self.chunk_length * self.in_dim)))
            .map_err(map_candle_err)?;

        match &self.proj {
            None => Ok(concatenated),
            Some(linear) => linear_forward(linear, &concatenated),
        }
    }

    fn chunk_single(&self, single_chunk: &Tensor) -> DomainResult<Tensor> {
        let len = single_chunk.dim(1).map_err(map_candle_err)?;
        let partition = ChunkPartition::fixed(len, len)?;
        self.chunk(single_chunk, &partition)
    }

    fn chunk_length(&self) -> usize {
        self.chunk_length
    }

    fn out_dim(&self) -> usize {
        self.out_dim
    }

    fn parameter_bytes(&self) -> usize {
        self.proj.as_ref().map_or(0, |l| {
            tensor_bytes(l.weight()) + l.bias().map_or(0, tensor_bytes)
        })
    }
}

/// Top-down Context Converter `U^(l)_theta` implementing `ContextConverterPort<Tensor>`.
///
/// Expands each level-`l` latent `[..., D_in]` into `R_l` conditioning prefix vectors
/// `[..., R_l, D_out]` (equivalent to a kernel-1 1D convolution over the latent stream),
/// and owns the learned starting latent `X_hat^(l)_0` for causal shift preservation.
#[derive(Debug, Clone)]
pub struct CandleContextConverter {
    prefix_len: usize,
    in_dim: usize,
    out_dim: usize,
    proj: Linear,
    start_latent: Tensor,
}

impl CandleContextConverter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        varmap: &VarMap,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        prefix_len: usize,
        dtype: DType,
        device: &Device,
        rng: &mut DeterministicRng,
    ) -> DomainResult<Self> {
        let w = normal_var(
            varmap,
            &format!("{prefix}.weight"),
            (prefix_len * out_dim, in_dim),
            0.02_f32,
            dtype,
            device,
            rng,
        )?;
        let b = zeros_var(
            varmap,
            &format!("{prefix}.bias"),
            (prefix_len * out_dim,),
            dtype,
            device,
        )?;
        let start_latent = normal_var(
            varmap,
            &format!("{prefix}.start_latent"),
            (1, 1, in_dim),
            0.02_f32,
            dtype,
            device,
            rng,
        )?;

        Ok(Self {
            prefix_len,
            in_dim,
            out_dim,
            proj: Linear::new(w, Some(b)),
            start_latent,
        })
    }
}

impl ContextConverterPort<Tensor> for CandleContextConverter {
    fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    fn start_latent(&self) -> &Tensor {
        &self.start_latent
    }

    /// Converts `[B, M_l, D_in]` into `[B, M_l, R_l, D_out]`.
    fn convert(&self, coarse_latent: &Tensor) -> DomainResult<Tensor> {
        let (batch, num_chunks, dim) = coarse_latent.dims3().map_err(map_candle_err)?;
        if dim != self.in_dim {
            return Err(DomainError::DimensionMismatch {
                level: 0,
                expected: self.in_dim,
                actual: dim,
            });
        }
        let expanded = linear_forward(&self.proj, coarse_latent)?;
        expanded
            .reshape((batch, num_chunks, self.prefix_len, self.out_dim))
            .map_err(map_candle_err)
    }

    /// Converts a single conditioning latent `[B, 1, D_in]` into `[B, R_l, D_out]`.
    fn convert_single(&self, prev_upper: &Tensor) -> DomainResult<Tensor> {
        let converted = self.convert(prev_upper)?;
        converted.squeeze(1).map_err(map_candle_err)
    }

    /// Shifts `upper_latents` (`[B, M_l, D_in]`) right by 1 position, prepending the learned
    /// `start_latent` so chunk `g` is conditioned strictly on `X_hat^(l)_{g-1}` (Section 2.1.2),
    /// then expands each vector into `[B, M_l, R_l, D_out]`.
    fn build_shifted_prefixes(&self, upper_latents: &Tensor) -> DomainResult<Tensor> {
        let (batch, num_chunks, dim) = upper_latents.dims3().map_err(map_candle_err)?;
        if dim != self.in_dim {
            return Err(DomainError::DimensionMismatch {
                level: 0,
                expected: self.in_dim,
                actual: dim,
            });
        }
        let start = self
            .start_latent
            .expand((batch, 1, self.in_dim))
            .map_err(map_candle_err)?;
        let shifted = if num_chunks == 1 {
            start
        } else {
            let prev = upper_latents
                .narrow(1, 0, num_chunks - 1)
                .map_err(map_candle_err)?;
            Tensor::cat(&[&start, &prev], 1).map_err(map_candle_err)?
        };
        self.convert(&shifted)
    }

    fn parameter_bytes(&self) -> usize {
        tensor_bytes(self.proj.weight())
            + self.proj.bias().map_or(0, tensor_bytes)
            + tensor_bytes(&self.start_latent)
    }
}

/// Recursive consistency loss `D(x_hat, x)` faithfully implementing Paper Eq. 1 chunk-level summation
/// (`sum_{g=1}^{M_l} mean_{pos in I_g} D(pos)`), with configurable token normalization.
#[derive(Debug, Clone, Copy)]
pub struct CandleRecursiveLoss {
    kind: RecursiveLossKind,
}

impl CandleRecursiveLoss {
    pub const fn new(kind: RecursiveLossKind) -> Self {
        Self { kind }
    }
}

impl RecursiveLossPort<Tensor> for CandleRecursiveLoss {
    fn compute_partitioned(
        &self,
        reconstructed: &Tensor,
        encoder_target: &Tensor,
        partition: &ChunkPartition,
        stop_grad_target: bool,
        reduction: RecursiveLossReduction,
        total_token_len: usize,
    ) -> DomainResult<Tensor> {
        let a = reconstructed.to_dtype(DType::F32).map_err(map_candle_err)?;
        let target_raw = if stop_grad_target {
            encoder_target.detach()
        } else {
            encoder_target.clone()
        };
        let b = target_raw.to_dtype(DType::F32).map_err(map_candle_err)?;

        if a.dims() != b.dims() {
            return Err(DomainError::InvalidInput(format!(
                "recursive loss shape mismatch: reconstructed={:?}, target={:?}",
                a.dims(),
                b.dims()
            )));
        }
        let (batch, seq_len, _dim) = a.dims3().map_err(map_candle_err)?;
        partition.validate()?;
        if partition.total_len != seq_len {
            return Err(DomainError::InvalidChunkPartition(format!(
                "recursive loss partition total_len ({}) != tensor seq_len ({seq_len})",
                partition.total_len
            )));
        }

        // Per-position dissimilarity: shape [B, seq_len]
        let pos_dist = match self.kind {
            RecursiveLossKind::CosineDistance => {
                let eps = 1e-8_f64;
                let dot = (&a * &b)
                    .and_then(|t| t.sum(D::Minus1))
                    .map_err(map_candle_err)?;
                let norm_a = a
                    .sqr()
                    .and_then(|t| t.sum(D::Minus1))
                    .and_then(|t| t + eps)
                    .and_then(|t| t.sqrt())
                    .map_err(map_candle_err)?;
                let norm_b = b
                    .sqr()
                    .and_then(|t| t.sum(D::Minus1))
                    .and_then(|t| t + eps)
                    .and_then(|t| t.sqrt())
                    .map_err(map_candle_err)?;
                let denom = (&norm_a * &norm_b).map_err(map_candle_err)?;
                let cos_sim = dot.div(&denom).map_err(map_candle_err)?;
                cos_sim
                    .neg()
                    .and_then(|t| t + 1.0)
                    .map_err(map_candle_err)?
            }
            RecursiveLossKind::Mse => (&a - &b)
                .and_then(|t| t.sqr())
                .and_then(|t| t.mean(D::Minus1))
                .map_err(map_candle_err)?,
        };

        // Per-chunk average dissimilarity -> [B, M_l] (Eq. 1: D per chunk g in 1..M_l).
        let chunk_dist = if partition.is_uniform() {
            let chunk_len = partition.chunks[0].len();
            let num_chunks = partition.num_chunks();
            pos_dist
                .reshape((batch, num_chunks, chunk_len))
                .and_then(|t| t.mean(D::Minus1))
                .map_err(map_candle_err)?
        } else {
            let mut per_chunk = Vec::with_capacity(partition.num_chunks());
            for range in &partition.chunks {
                let slice_mean = pos_dist
                    .narrow(1, range.start, range.len())
                    .and_then(|t| t.mean_keepdim(1))
                    .map_err(map_candle_err)?; // [B, 1]
                per_chunk.push(slice_mean);
            }
            let refs: Vec<&Tensor> = per_chunk.iter().collect();
            Tensor::cat(&refs, 1).map_err(map_candle_err)?
        };

        match reduction {
            RecursiveLossReduction::PaperEq1Sum => {
                // Sum across chunks g = 1..M_l -> [B], then mean across batch samples.
                chunk_dist
                    .sum(D::Minus1)
                    .and_then(|t| t.mean_all())
                    .map_err(map_candle_err)
            }
            RecursiveLossReduction::PaperEq1TokenNormalized => {
                // Preserves exact M_l relative weighting across levels while scaling by 1/T
                // to match per-token averaged L_token.
                let denom = (total_token_len.max(1)) as f64;
                chunk_dist
                    .sum(D::Minus1)
                    .and_then(|t| t.mean_all())
                    .and_then(|t| t / denom)
                    .map_err(map_candle_err)
            }
            RecursiveLossReduction::PerLevelMean => chunk_dist.mean_all().map_err(map_candle_err),
        }
    }

    fn compute_chunked(
        &self,
        reconstructed: &Tensor,
        encoder_target: &Tensor,
        chunk_len: usize,
        stop_grad_target: bool,
        reduction: RecursiveLossReduction,
        total_token_len: usize,
    ) -> DomainResult<Tensor> {
        let (_, seq_len, _) = reconstructed.dims3().map_err(map_candle_err)?;
        let partition = ChunkPartition::fixed(seq_len, chunk_len)?;
        self.compute_partitioned(
            reconstructed,
            encoder_target,
            &partition,
            stop_grad_target,
            reduction,
            total_token_len,
        )
    }
}

/// Phase 1 standard deterministic top-level latent updater (HierGen & RecGen, Definitions A.2 / A.3).
#[derive(Debug, Default, Clone, Copy)]
pub struct StandardLatentUpdater;

impl LatentUpdaterPort<Tensor> for StandardLatentUpdater {
    fn build_top_level_summary(
        &self,
        ctx: &LatentUpdateContext<'_, Tensor>,
        top_chunker: &dyn ContextChunkerPort<Tensor>,
    ) -> DomainResult<Tensor> {
        let bottleneck = match ctx.mode {
            GenerationMode::RecGen => ctx.bottleneck_reconstruction.ok_or_else(|| {
                DomainError::Backend(
                    "RecGen update requires decoder-side bottleneck reconstruction".into(),
                )
            })?,
            GenerationMode::HierGen => ctx.encoder_bottleneck.ok_or_else(|| {
                DomainError::Backend(
                    "HierGen update requires bottom-up encoder bottleneck state".into(),
                )
            })?,
        };
        top_chunker.chunk_single(bottleneck)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photon_domain::ChunkRange;

    #[test]
    fn chunker_supports_variable_length_partition_with_mean_pool_linear() {
        let device = Device::Cpu;
        let dtype = DType::F32;
        let varmap = VarMap::new();
        let mut rng = DeterministicRng::new(7);

        let chunker = CandleContextChunker::new(
            &varmap,
            "dyn_chunker",
            ChunkerKind::MeanPoolLinear,
            2,
            8,
            16,
            dtype,
            &device,
            &mut rng,
        )
        .unwrap();
        let x = Tensor::ones((2, 5, 8), dtype, &device).unwrap();
        let var_part = ChunkPartition::new(
            5,
            vec![
                ChunkRange { start: 0, end: 2 },
                ChunkRange { start: 2, end: 5 },
            ],
        )
        .unwrap();
        let out = chunker.chunk(&x, &var_part).unwrap();
        assert_eq!(out.dims(), &[2, 2, 16]);
    }

    #[test]
    fn eq1_recursive_loss_preserves_chunk_count_weighting_and_stop_grad() {
        let device = Device::Cpu;
        // Orthogonal vectors have exact cosine distance = 1.0 at every position.
        // 4 chunks of length 2 (seq_len=8) vs 2 chunks of length 2 (seq_len=4)
        let a_4chunks = Tensor::from_vec([1.0_f32, 0.0].repeat(8), (1, 8, 2), &device).unwrap();
        let b_4chunks = Tensor::from_vec([0.0_f32, 1.0].repeat(8), (1, 8, 2), &device).unwrap();

        let a_2chunks = Tensor::from_vec([1.0_f32, 0.0].repeat(4), (1, 4, 2), &device).unwrap();
        let b_2chunks = Tensor::from_vec([0.0_f32, 1.0].repeat(4), (1, 4, 2), &device).unwrap();

        let loss_fn = CandleRecursiveLoss::new(RecursiveLossKind::CosineDistance);

        // Unnormalized Eq. 1 sum must equal M_l * 1.0
        let sum_4 = loss_fn
            .compute_chunked(
                &a_4chunks,
                &b_4chunks,
                2,
                false,
                RecursiveLossReduction::PaperEq1Sum,
                8,
            )
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let sum_2 = loss_fn
            .compute_chunked(
                &a_2chunks,
                &b_2chunks,
                2,
                false,
                RecursiveLossReduction::PaperEq1Sum,
                8,
            )
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((sum_4 - 4.0).abs() < 1e-5, "expected 4.0, got {sum_4}");
        assert!((sum_2 - 2.0).abs() < 1e-5, "expected 2.0, got {sum_2}");

        // Token-normalized Eq. 1 preserves exact 2:1 relative weighting (4/8 = 0.5 vs 2/8 = 0.25)
        let norm_4 = loss_fn
            .compute_chunked(
                &a_4chunks,
                &b_4chunks,
                2,
                false,
                RecursiveLossReduction::PaperEq1TokenNormalized,
                8,
            )
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let norm_2 = loss_fn
            .compute_chunked(
                &a_2chunks,
                &b_2chunks,
                2,
                false,
                RecursiveLossReduction::PaperEq1TokenNormalized,
                8,
            )
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!((norm_4 - 0.5).abs() < 1e-5);
        assert!((norm_2 - 0.25).abs() < 1e-5);

        // Verify stop_grad_target strictly blocks gradient into encoder_target while keeping grad on reconstructed!
        let rec_var = candle_core::Var::from_tensor(&a_2chunks).unwrap();
        let enc_var = candle_core::Var::from_tensor(&b_2chunks).unwrap();
        let loss_sg = loss_fn
            .compute_chunked(
                rec_var.as_tensor(),
                enc_var.as_tensor(),
                2,
                true,
                RecursiveLossReduction::PaperEq1Sum,
                8,
            )
            .unwrap();
        let grads = loss_sg.backward().unwrap();
        assert!(grads.get(rec_var.as_tensor()).is_some());
        assert!(grads.get(enc_var.as_tensor()).is_none());
    }
}
