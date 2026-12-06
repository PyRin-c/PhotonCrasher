use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::VarMap;
use photon_domain::DomainResult;

use crate::candle_backend::device::map_candle_err;

/// Deterministic SplitMix64 PRNG used for cross-platform, cross-language identical initialization
/// and sampling (independent of OS, thread scheduling, or backend RNG differences).
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0.0, 1.0]`.
    pub fn next_f64_open01(&mut self) -> f64 {
        // 53 bits of precision mapped strictly away from 0.0 for safe Box-Muller log().
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal sample via Box-Muller transform.
    pub fn next_normal_f32(&mut self, std_dev: f32) -> f32 {
        let u1 = self.next_f64_open01();
        let u2 = self.next_f64_open01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        (r * theta.cos()) as f32 * std_dev
    }
}

/// Allocates a named trainable parameter inside `varmap` using a deterministic normal distribution.
pub fn normal_var(
    varmap: &VarMap,
    name: &str,
    shape: impl Into<Shape>,
    std_dev: f32,
    dtype: DType,
    device: &Device,
    rng: &mut DeterministicRng,
) -> DomainResult<Tensor> {
    let shape: Shape = shape.into();
    let elem_count = shape.elem_count();
    let mut values = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        values.push(rng.next_normal_f32(std_dev));
    }
    let init = Tensor::from_vec(values, shape.clone(), device)
        .and_then(|t| t.to_dtype(dtype))
        .map_err(map_candle_err)?;
    insert_var(varmap, name, init)
}

/// Allocates a named trainable parameter initialized to all ones (e.g., RMSNorm weight).
pub fn ones_var(
    varmap: &VarMap,
    name: &str,
    shape: impl Into<Shape>,
    dtype: DType,
    device: &Device,
) -> DomainResult<Tensor> {
    let shape: Shape = shape.into();
    let init = Tensor::ones(shape, dtype, device).map_err(map_candle_err)?;
    insert_var(varmap, name, init)
}

/// Allocates a named trainable parameter initialized to all zeros (e.g., bias terms).
pub fn zeros_var(
    varmap: &VarMap,
    name: &str,
    shape: impl Into<Shape>,
    dtype: DType,
    device: &Device,
) -> DomainResult<Tensor> {
    let shape: Shape = shape.into();
    let init = Tensor::zeros(shape, dtype, device).map_err(map_candle_err)?;
    insert_var(varmap, name, init)
}

fn insert_var(varmap: &VarMap, name: &str, init: Tensor) -> DomainResult<Tensor> {
    let mut data = varmap.data().lock().map_err(|e| {
        photon_domain::DomainError::Backend(format!("failed to lock VarMap mutex: {e}"))
    })?;
    let var = candle_core::Var::from_tensor(&init).map_err(map_candle_err)?;
    let tensor = var.as_tensor().clone();
    data.insert(name.to_string(), var);
    Ok(tensor)
}
