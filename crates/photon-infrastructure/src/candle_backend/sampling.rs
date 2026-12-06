use candle_core::{D, Tensor};
use photon_domain::{DomainError, DomainResult, SamplingConfig};

use crate::candle_backend::device::map_candle_err;
use crate::candle_backend::init::DeterministicRng;

/// Deterministically selects the next token id from a 1D logits tensor `[vocab_size]`.
///
/// Uses F64 `(v - max) / temperature` after selecting top-k on raw logits so tiny positive
/// temperatures never overflow, and explicitly rejects non-finite (NaN/Inf) logits.
pub fn sample_next_token(
    logits_1d: &Tensor,
    cfg: &SamplingConfig,
    rng: &mut DeterministicRng,
) -> DomainResult<u32> {
    cfg.validate()?;
    let logits: Vec<f32> = logits_1d
        .to_dtype(candle_core::DType::F32)
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(map_candle_err)?;

    if logits.is_empty() {
        return Err(DomainError::InvalidInput("empty logits vector".into()));
    }
    if let Some((idx, &bad)) = logits.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(DomainError::Backend(format!(
            "non-finite logit {bad} at vocabulary index {idx}"
        )));
    }

    // Greedy argmax (tie-broken deterministically by lowest token index).
    if cfg.temperature == 0.0 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        return Ok(best_idx as u32);
    }

    // Select top-k on raw finite logits BEFORE scaling by 1/temperature to prevent overflow.
    let mut indexed: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, f64::from(v)))
        .collect();

    if let Some(k) = cfg.top_k
        && k < indexed.len()
    {
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(k);
    }

    let max_logit = indexed
        .iter()
        .map(|&(_, v)| v)
        .fold(f64::NEG_INFINITY, f64::max);
    let temp = f64::from(cfg.temperature);

    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(indexed.len());
    let mut sum = 0.0_f64;
    for (idx, v) in indexed {
        let scaled = (v - max_logit) / temp;
        let p = scaled.exp();
        if !p.is_finite() {
            return Err(DomainError::Backend(format!(
                "non-finite probability during softmax sampling at vocab index {idx}"
            )));
        }
        sum += p;
        probs.push((idx, p));
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(DomainError::Backend(
            "degenerate probability sum during sampling".into(),
        ));
    }

    let threshold = rng.next_f64_open01() * sum;
    let mut cumulative = 0.0_f64;
    for &(idx, p) in &probs {
        cumulative += p;
        if cumulative >= threshold {
            return Ok(idx as u32);
        }
    }
    Ok(probs.last().map(|&(idx, _)| idx as u32).unwrap_or(0))
}

/// Extracts the last sequence position `[vocab_size]` from a `[1, seq_len, vocab_size]` logits tensor.
pub fn last_position_logits(logits_3d: &Tensor) -> DomainResult<Tensor> {
    let seq_len = logits_3d.dim(1).map_err(map_candle_err)?;
    logits_3d
        .narrow(1, seq_len - 1, 1)
        .and_then(|t| t.squeeze(0))
        .and_then(|t| t.squeeze(0))
        .and_then(|t| t.contiguous())
        .map_err(map_candle_err)
}

/// Utility to compute cross-entropy loss between `[B, T, V]` logits and `[B, T]` targets (`u32`).
pub fn causal_cross_entropy(logits: &Tensor, targets: &Tensor) -> DomainResult<Tensor> {
    let (batch, seq_len, vocab) = logits.dims3().map_err(map_candle_err)?;
    let flat_logits = logits
        .reshape((batch * seq_len, vocab))
        .and_then(|t| t.to_dtype(candle_core::DType::F32))
        .map_err(map_candle_err)?;
    let flat_targets = targets.reshape(batch * seq_len).map_err(map_candle_err)?;
    let log_probs = candle_nn::ops::log_softmax(&flat_logits, D::Minus1).map_err(map_candle_err)?;
    let target_log_probs = log_probs
        .gather(
            &flat_targets.unsqueeze(1).map_err(map_candle_err)?,
            D::Minus1,
        )
        .and_then(|t| t.squeeze(D::Minus1))
        .map_err(map_candle_err)?;
    target_log_probs
        .mean_all()
        .and_then(|t| t.neg())
        .map_err(map_candle_err)
}

#[cfg(test)]
mod tests {
    use candle_core::Device;

    use super::*;

    #[test]
    fn tiny_positive_temperature_does_not_overflow_and_selects_argmax() {
        let logits =
            Tensor::from_vec(vec![-100.0_f32, 50.0, 120.0, 10.0], (4,), &Device::Cpu).unwrap();
        let cfg = SamplingConfig {
            temperature: 1e-6,
            top_k: Some(2),
            seed: 42,
        };
        let mut rng = DeterministicRng::new(cfg.seed);
        let tok = sample_next_token(&logits, &cfg, &mut rng).unwrap();
        assert_eq!(tok, 2);
    }

    #[test]
    fn rejects_nan_logits() {
        let logits = Tensor::from_vec(vec![0.0_f32, f32::NAN, 1.0], (3,), &Device::Cpu).unwrap();
        let mut rng = DeterministicRng::new(1);
        assert!(sample_next_token(&logits, &SamplingConfig::greedy(), &mut rng).is_err());
    }
}
