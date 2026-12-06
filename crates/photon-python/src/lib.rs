//! Python interface adapter (PyO3 + maturin) and composition root for PhotonCrasher.
//!
//! All long-running Rust compute, I/O, and model-mutex waits release Python attachment via
//! `Python::detach` (M6) so other Python threads are never blocked during training/inference.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use photon_application::{
    ArchitectureReport, BenchmarkTpmUseCase, CheckpointUseCase, EvalLossUseCase,
    EvaluatePerplexityUseCase, GenerateHierarchicalUseCase, GenerateUseCase,
    InspectArchitectureUseCase, TrainStepUseCase,
};
use photon_domain::{
    AdamWConfig, BlockTransformerConfig, DTypeSpec, DeviceSpec, DomainError, EvaluationReport,
    GenerationMode, GenerationResult, LossBreakdown, PhotonConfig, RecursiveLossReduction,
    SamplingConfig, TokenizerPort, TpmBenchmarkConfig, TpmBenchmarkReport, TrainingDecodeMode,
    VanillaConfig,
};
use photon_infrastructure::{
    ByteTokenizer, CandleBackend, CandleBlockTransformerModel, CandlePhotonModel,
    CandleVanillaModel, HfTokenizer, LatentConsistencySummary,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(err: DomainError) -> PyErr {
    match err {
        DomainError::Backend(_) | DomainError::Checkpoint(_) => {
            PyRuntimeError::new_err(err.to_string())
        }
        other => PyValueError::new_err(other.to_string()),
    }
}

fn parse_dtype(spec: &str) -> PyResult<DTypeSpec> {
    match spec.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(DTypeSpec::F32),
        "bf16" | "bfloat16" => Ok(DTypeSpec::Bf16),
        "f16" | "float16" => Ok(DTypeSpec::F16),
        other => Err(PyValueError::new_err(format!(
            "unknown dtype '{other}', expected f32, bf16, or f16"
        ))),
    }
}

fn parse_device(spec: &str) -> PyResult<DeviceSpec> {
    if spec.eq_ignore_ascii_case("cpu") {
        return Ok(DeviceSpec::Cpu);
    }
    if let Some(rest) = spec.strip_prefix("cuda:") {
        let ordinal: usize = rest
            .parse()
            .map_err(|_| PyValueError::new_err(format!("invalid CUDA ordinal in '{spec}'")))?;
        return Ok(DeviceSpec::Cuda(ordinal));
    }
    if spec.eq_ignore_ascii_case("cuda") {
        return Ok(DeviceSpec::Cuda(0));
    }
    Err(PyValueError::new_err(format!(
        "unknown device '{spec}', expected 'cpu', 'cuda', or 'cuda:<ordinal>'"
    )))
}

fn parse_generation_mode(spec: &str) -> PyResult<GenerationMode> {
    match spec.to_ascii_lowercase().as_str() {
        "hiergen" | "hier_gen" => Ok(GenerationMode::HierGen),
        "recgen" | "rec_gen" => Ok(GenerationMode::RecGen),
        other => Err(PyValueError::new_err(format!(
            "unknown generation mode '{other}', expected 'hiergen' or 'recgen'"
        ))),
    }
}

fn parse_training_decode_mode(spec: &str) -> PyResult<TrainingDecodeMode> {
    match spec.to_ascii_lowercase().as_str() {
        "teacher_forced" | "teacherforced" => Ok(TrainingDecodeMode::TeacherForced),
        "rollout" | "autoregressive_rollout" => Ok(TrainingDecodeMode::AutoregressiveRollout),
        other => Err(PyValueError::new_err(format!(
            "unknown training decode mode '{other}', expected 'teacher_forced' or 'rollout'"
        ))),
    }
}

fn parse_recursive_loss_reduction(spec: &str) -> PyResult<RecursiveLossReduction> {
    match spec.to_ascii_lowercase().as_str() {
        "paper_eq1_token_normalized" | "token_normalized" => {
            Ok(RecursiveLossReduction::PaperEq1TokenNormalized)
        }
        "paper_eq1_sum" | "sum" => Ok(RecursiveLossReduction::PaperEq1Sum),
        "per_level_mean" | "mean" => Ok(RecursiveLossReduction::PerLevelMean),
        other => Err(PyValueError::new_err(format!(
            "unknown recursive_loss_reduction '{other}', expected 'paper_eq1_token_normalized', 'paper_eq1_sum', or 'per_level_mean'"
        ))),
    }
}

/// Python-facing wrapper for `photon_domain::PhotonConfig`.
#[pyclass(name = "PhotonConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyPhotonConfig {
    inner: PhotonConfig,
}

#[pymethods]
impl PyPhotonConfig {
    #[staticmethod]
    fn photon_600m() -> Self {
        Self {
            inner: PhotonConfig::photon_600m(),
        }
    }

    #[staticmethod]
    fn photon_600m_ablation() -> Self {
        Self {
            inner: PhotonConfig::photon_600m_ablation(),
        }
    }

    #[staticmethod]
    fn photon_900m() -> Self {
        Self {
            inner: PhotonConfig::photon_900m(),
        }
    }

    #[staticmethod]
    fn photon_1_2b() -> Self {
        Self {
            inner: PhotonConfig::photon_1_2b(),
        }
    }

    #[staticmethod]
    fn tiny() -> Self {
        Self {
            inner: PhotonConfig::tiny(),
        }
    }

    #[staticmethod]
    fn from_json(payload: &str) -> PyResult<Self> {
        let cfg: PhotonConfig = serde_json::from_str(payload)
            .map_err(|e| PyValueError::new_err(format!("invalid PhotonConfig JSON: {e}")))?;
        cfg.validate().map_err(to_py_err)?;
        Ok(Self { inner: cfg })
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }

    /// Returns a modified copy with updated PHOTON training hyperparameters.
    #[pyo3(signature = (
        recursive_loss_weight=None,
        training_decode_mode=None,
        stop_grad_encoder=None,
        recursive_loss_reduction=None,
        include_token_level_recursive_loss=None
    ))]
    fn with_training_options(
        &self,
        recursive_loss_weight: Option<f64>,
        training_decode_mode: Option<&str>,
        stop_grad_encoder: Option<bool>,
        recursive_loss_reduction: Option<&str>,
        include_token_level_recursive_loss: Option<bool>,
    ) -> PyResult<Self> {
        let mut cfg = self.inner.clone();
        if let Some(alpha) = recursive_loss_weight {
            cfg.recursive_loss_weight = alpha;
        }
        if let Some(mode) = training_decode_mode {
            cfg.training_decode_mode = parse_training_decode_mode(mode)?;
        }
        if let Some(sg) = stop_grad_encoder {
            cfg.recursive_loss_stop_grad_encoder = sg;
        }
        if let Some(red) = recursive_loss_reduction {
            cfg.recursive_loss_reduction = parse_recursive_loss_reduction(red)?;
        }
        if let Some(inc) = include_token_level_recursive_loss {
            cfg.include_token_level_recursive_loss = inc;
        }
        cfg.validate().map_err(to_py_err)?;
        Ok(Self { inner: cfg })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn num_levels(&self) -> usize {
        self.inner.num_levels()
    }

    #[getter]
    fn recursive_loss_weight(&self) -> f64 {
        self.inner.recursive_loss_weight
    }

    fn meta_context_length(&self) -> PyResult<usize> {
        self.inner.meta_context_length().map_err(to_py_err)
    }

    fn level_unit_counts(&self, seq_len: usize) -> PyResult<Vec<usize>> {
        self.inner.level_unit_counts(seq_len).map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "PhotonConfig(vocab_size={}, levels={}, alpha={})",
            self.inner.vocab_size,
            self.inner.num_levels(),
            self.inner.recursive_loss_weight
        )
    }
}

/// Python-facing wrapper for `photon_domain::VanillaConfig`.
#[pyclass(name = "VanillaConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyVanillaConfig {
    inner: VanillaConfig,
}

#[pymethods]
impl PyVanillaConfig {
    #[staticmethod]
    fn vanilla_600m() -> Self {
        Self {
            inner: VanillaConfig::vanilla_600m(),
        }
    }

    #[staticmethod]
    fn vanilla_900m() -> Self {
        Self {
            inner: VanillaConfig::vanilla_900m(),
        }
    }

    #[staticmethod]
    fn vanilla_1_2b() -> Self {
        Self {
            inner: VanillaConfig::vanilla_1_2b(),
        }
    }

    #[staticmethod]
    fn tiny() -> Self {
        Self {
            inner: VanillaConfig::tiny(),
        }
    }

    #[staticmethod]
    fn from_json(payload: &str) -> PyResult<Self> {
        let cfg: VanillaConfig = serde_json::from_str(payload)
            .map_err(|e| PyValueError::new_err(format!("invalid VanillaConfig JSON: {e}")))?;
        cfg.validate().map_err(to_py_err)?;
        Ok(Self { inner: cfg })
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn hidden_dim(&self) -> usize {
        self.inner.hidden_dim
    }

    #[getter]
    fn num_layers(&self) -> usize {
        self.inner.num_layers
    }

    fn __repr__(&self) -> String {
        format!(
            "VanillaConfig(vocab_size={}, hidden_dim={}, layers={})",
            self.inner.vocab_size, self.inner.hidden_dim, self.inner.num_layers
        )
    }
}

/// Python-facing wrapper for `photon_domain::BlockTransformerConfig`.
#[pyclass(name = "BlockTransformerConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyBlockTransformerConfig {
    inner: BlockTransformerConfig,
}

#[pymethods]
impl PyBlockTransformerConfig {
    #[staticmethod]
    fn block_600m() -> Self {
        Self {
            inner: BlockTransformerConfig::block_600m(),
        }
    }

    #[staticmethod]
    fn block_900m() -> Self {
        Self {
            inner: BlockTransformerConfig::block_900m(),
        }
    }

    #[staticmethod]
    fn block_1_2b() -> Self {
        Self {
            inner: BlockTransformerConfig::block_1_2b(),
        }
    }

    #[staticmethod]
    fn tiny() -> Self {
        Self {
            inner: BlockTransformerConfig::tiny(),
        }
    }

    #[staticmethod]
    fn from_json(payload: &str) -> PyResult<Self> {
        let cfg: BlockTransformerConfig = serde_json::from_str(payload).map_err(|e| {
            PyValueError::new_err(format!("invalid BlockTransformerConfig JSON: {e}"))
        })?;
        cfg.validate().map_err(to_py_err)?;
        Ok(Self { inner: cfg })
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    #[getter]
    fn block_length(&self) -> usize {
        self.inner.block_length
    }

    #[getter]
    fn hidden_dim(&self) -> usize {
        self.inner.hidden_dim
    }

    fn __repr__(&self) -> String {
        format!(
            "BlockTransformerConfig(vocab_size={}, block_length={}, hidden_dim={})",
            self.inner.vocab_size, self.inner.block_length, self.inner.hidden_dim
        )
    }
}

/// Python-facing wrapper for `photon_domain::LossBreakdown`.
#[pyclass(name = "LossBreakdown", frozen)]
#[derive(Debug, Clone)]
pub struct PyLossBreakdown {
    inner: LossBreakdown,
}

#[pymethods]
impl PyLossBreakdown {
    #[getter]
    fn total_loss(&self) -> f64 {
        self.inner.total_loss
    }

    #[getter]
    fn token_loss(&self) -> f64 {
        self.inner.token_loss
    }

    #[getter]
    fn recursive_loss(&self) -> Option<f64> {
        self.inner.recursive_loss
    }

    #[getter]
    fn recursive_loss_levels(&self) -> Vec<usize> {
        self.inner.recursive_loss_levels.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "LossBreakdown(total={:.6}, token={:.6}, recursive={:?}, levels={:?})",
            self.inner.total_loss,
            self.inner.token_loss,
            self.inner.recursive_loss,
            self.inner.recursive_loss_levels
        )
    }
}

/// Python-facing wrapper for `photon_domain::GenerationResult`.
#[pyclass(name = "GenerationResult", frozen)]
#[derive(Debug, Clone)]
pub struct PyGenerationResult {
    inner: GenerationResult,
}

#[pymethods]
impl PyGenerationResult {
    #[getter]
    fn prompt_tokens(&self) -> Vec<u32> {
        self.inner.prompt_tokens.clone()
    }

    #[getter]
    fn generated_tokens(&self) -> Vec<u32> {
        self.inner.generated_tokens.clone()
    }

    #[getter]
    fn state_memory_bytes(&self) -> usize {
        self.inner.state_memory_bytes
    }

    #[getter]
    fn prefill_peak_state_bytes(&self) -> usize {
        self.inner.prefill_peak_state_bytes
    }

    #[getter]
    fn resident_model_bytes(&self) -> usize {
        self.inner.resident_model_bytes
    }

    #[getter]
    fn decode_required_model_bytes(&self) -> usize {
        self.inner.decode_required_model_bytes
    }

    #[getter]
    fn decode_steps(&self) -> usize {
        self.inner.decode_steps
    }

    fn __repr__(&self) -> String {
        format!(
            "GenerationResult(generated={}, state_memory_bytes={}, prefill_peak_state_bytes={}, resident_model_bytes={})",
            self.inner.generated_tokens.len(),
            self.inner.state_memory_bytes,
            self.inner.prefill_peak_state_bytes,
            self.inner.resident_model_bytes,
        )
    }
}

/// Python-facing wrapper for `photon_infrastructure::LatentConsistencySummary`.
#[pyclass(name = "LatentConsistencySummary", frozen)]
#[derive(Debug, Clone)]
pub struct PyLatentConsistencySummary {
    inner: LatentConsistencySummary,
}

#[pymethods]
impl PyLatentConsistencySummary {
    #[getter]
    fn per_level_dissimilarity(&self) -> Vec<(usize, f64)> {
        self.inner.per_level_dissimilarity.clone()
    }

    #[getter]
    fn total_recursive_loss(&self) -> f64 {
        self.inner.total_recursive_loss
    }

    #[getter]
    fn recursive_loss_levels(&self) -> Vec<usize> {
        self.inner.recursive_loss_levels.clone()
    }

    #[getter]
    fn bottleneck_encoder_states(&self) -> Vec<f32> {
        self.inner.bottleneck_encoder_states.clone()
    }

    #[getter]
    fn bottleneck_decoder_states(&self) -> Vec<f32> {
        self.inner.bottleneck_decoder_states.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }
}

/// Python-facing wrapper for `photon_application::ArchitectureReport`.
#[pyclass(name = "ArchitectureReport", frozen)]
#[derive(Debug, Clone)]
pub struct PyArchitectureReport {
    inner: ArchitectureReport,
}

#[pymethods]
impl PyArchitectureReport {
    #[getter]
    fn num_levels(&self) -> usize {
        self.inner.num_levels
    }

    #[getter]
    fn meta_context_length(&self) -> usize {
        self.inner.meta_context_length
    }

    #[getter]
    fn level_unit_counts(&self) -> Vec<usize> {
        self.inner.level_unit_counts.clone()
    }

    #[getter]
    fn hiergen_global_units(&self) -> usize {
        self.inner.kv_cache_complexity.hiergen_global_units
    }

    #[getter]
    fn recgen_global_units(&self) -> usize {
        self.inner.kv_cache_complexity.recgen_global_units
    }

    #[getter]
    fn local_window_spans(&self) -> Vec<usize> {
        self.inner.kv_cache_complexity.local_window_spans.clone()
    }

    #[getter]
    fn backend_name(&self) -> String {
        self.inner.backend.name.clone()
    }

    #[getter]
    fn backend_device(&self) -> String {
        self.inner.backend.device.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }

    fn __repr__(&self) -> String {
        format!(
            "ArchitectureReport(levels={}, meta_context_len={}, hiergen_kv={}, recgen_kv={}, backend='{}')",
            self.inner.num_levels,
            self.inner.meta_context_length,
            self.inner.kv_cache_complexity.hiergen_global_units,
            self.inner.kv_cache_complexity.recgen_global_units,
            self.inner.backend.name,
        )
    }
}

/// Trainable & inference-capable Vanilla Transformer (LLaMA) baseline exposed to Python.
#[pyclass(name = "VanillaModel", frozen)]
pub struct PyVanillaModel {
    inner: Mutex<CandleVanillaModel>,
}

#[pymethods]
impl PyVanillaModel {
    #[new]
    #[pyo3(signature = (config, dtype="f32", device="cpu", seed=42))]
    fn new(
        py: Python<'_>,
        config: &PyVanillaConfig,
        dtype: &str,
        device: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = config.inner.clone();
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandleVanillaModel::new(cfg, dtype_spec, device_spec, seed))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (checkpoint_dir, dtype="f32", device="cpu"))]
    fn from_checkpoint(
        py: Python<'_>,
        checkpoint_dir: &str,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let dir = PathBuf::from(checkpoint_dir);
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandleVanillaModel::from_checkpoint(&dir, dtype_spec, device_spec))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[getter]
    fn parameter_count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            Ok(guard.parameter_count())
        })
        .map_err(to_py_err)
    }

    fn eval_loss(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
    ) -> PyResult<PyLossBreakdown> {
        let loss = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvalLossUseCase::execute(&*guard, &batch_token_ids)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (batch_token_ids, learning_rate=3e-4, weight_decay=0.01))]
    fn train_step(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
        learning_rate: f64,
        weight_decay: f64,
    ) -> PyResult<PyLossBreakdown> {
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let loss = py
            .detach(|| {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                TrainStepUseCase::execute(&mut *guard, &batch_token_ids, &opt)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=0.0, top_k=None, seed=42))]
    fn generate(
        &self,
        py: Python<'_>,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        seed: u64,
    ) -> PyResult<PyGenerationResult> {
        let sampling = SamplingConfig {
            temperature,
            top_k,
            seed,
        };
        let result = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                GenerateUseCase::execute(&*guard, &prompt_tokens, max_new_tokens, &sampling)
            })
            .map_err(to_py_err)?;
        Ok(PyGenerationResult { inner: result })
    }

    fn inspect_hidden_states(&self, py: Python<'_>, token_ids: Vec<u32>) -> PyResult<Vec<f32>> {
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            guard.inspect_hidden_states(&token_ids)
        })
        .map_err(to_py_err)
    }

    fn evaluate_perplexity(
        &self,
        py: Python<'_>,
        batches: Vec<Vec<Vec<u32>>>,
    ) -> PyResult<PyEvaluationReport> {
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvaluatePerplexityUseCase::execute_batches(&*guard, &batches)
            })
            .map_err(to_py_err)?;
        Ok(PyEvaluationReport { inner: report })
    }

    fn benchmark_tpm(
        &self,
        py: Python<'_>,
        config: &PyTpmBenchmarkConfig,
    ) -> PyResult<PyTpmBenchmarkReport> {
        let bench_cfg = config.inner.clone();
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                BenchmarkTpmUseCase::execute(&*guard, &bench_cfg)
            })
            .map_err(to_py_err)?;
        Ok(PyTpmBenchmarkReport { inner: report })
    }

    fn save_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::save(&*guard, &dir)
        })
        .map_err(to_py_err)
    }

    fn load_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::load(&mut *guard, &dir)
        })
        .map_err(to_py_err)
    }
}

/// Trainable & inference-capable Block Transformer baseline exposed to Python.
#[pyclass(name = "BlockTransformerModel", frozen)]
pub struct PyBlockTransformerModel {
    inner: Mutex<CandleBlockTransformerModel>,
}

#[pymethods]
impl PyBlockTransformerModel {
    #[new]
    #[pyo3(signature = (config, dtype="f32", device="cpu", seed=42))]
    fn new(
        py: Python<'_>,
        config: &PyBlockTransformerConfig,
        dtype: &str,
        device: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = config.inner.clone();
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandleBlockTransformerModel::new(cfg, dtype_spec, device_spec, seed))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (checkpoint_dir, dtype="f32", device="cpu"))]
    fn from_checkpoint(
        py: Python<'_>,
        checkpoint_dir: &str,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let dir = PathBuf::from(checkpoint_dir);
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandleBlockTransformerModel::from_checkpoint(&dir, dtype_spec, device_spec))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[getter]
    fn parameter_count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            Ok(guard.parameter_count())
        })
        .map_err(to_py_err)
    }

    fn eval_loss(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
    ) -> PyResult<PyLossBreakdown> {
        let loss = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvalLossUseCase::execute(&*guard, &batch_token_ids)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (batch_token_ids, learning_rate=3e-4, weight_decay=0.01))]
    fn train_step(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
        learning_rate: f64,
        weight_decay: f64,
    ) -> PyResult<PyLossBreakdown> {
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let loss = py
            .detach(|| {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                TrainStepUseCase::execute(&mut *guard, &batch_token_ids, &opt)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=0.0, top_k=None, seed=42))]
    fn generate(
        &self,
        py: Python<'_>,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        seed: u64,
    ) -> PyResult<PyGenerationResult> {
        let sampling = SamplingConfig {
            temperature,
            top_k,
            seed,
        };
        let result = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                GenerateUseCase::execute(&*guard, &prompt_tokens, max_new_tokens, &sampling)
            })
            .map_err(to_py_err)?;
        Ok(PyGenerationResult { inner: result })
    }

    fn evaluate_perplexity(
        &self,
        py: Python<'_>,
        batches: Vec<Vec<Vec<u32>>>,
    ) -> PyResult<PyEvaluationReport> {
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvaluatePerplexityUseCase::execute_batches(&*guard, &batches)
            })
            .map_err(to_py_err)?;
        Ok(PyEvaluationReport { inner: report })
    }

    fn benchmark_tpm(
        &self,
        py: Python<'_>,
        config: &PyTpmBenchmarkConfig,
    ) -> PyResult<PyTpmBenchmarkReport> {
        let bench_cfg = config.inner.clone();
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                BenchmarkTpmUseCase::execute(&*guard, &bench_cfg)
            })
            .map_err(to_py_err)?;
        Ok(PyTpmBenchmarkReport { inner: report })
    }

    fn save_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::save(&*guard, &dir)
        })
        .map_err(to_py_err)
    }

    fn load_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::load(&mut *guard, &dir)
        })
        .map_err(to_py_err)
    }
}

/// Trainable & inference-capable PHOTON hierarchical model (HierGen & RecGen) exposed to Python.
#[pyclass(name = "PhotonModel", frozen)]
pub struct PyPhotonModel {
    inner: Mutex<CandlePhotonModel>,
}

#[pymethods]
impl PyPhotonModel {
    #[new]
    #[pyo3(signature = (config, dtype="f32", device="cpu", seed=42))]
    fn new(
        py: Python<'_>,
        config: &PyPhotonConfig,
        dtype: &str,
        device: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = config.inner.clone();
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandlePhotonModel::new(cfg, dtype_spec, device_spec, seed))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (checkpoint_dir, dtype="f32", device="cpu"))]
    fn from_checkpoint(
        py: Python<'_>,
        checkpoint_dir: &str,
        dtype: &str,
        device: &str,
    ) -> PyResult<Self> {
        let dir = PathBuf::from(checkpoint_dir);
        let dtype_spec = parse_dtype(dtype)?;
        let device_spec = parse_device(device)?;
        let model = py
            .detach(|| CandlePhotonModel::from_checkpoint(&dir, dtype_spec, device_spec))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(model),
        })
    }

    #[getter]
    fn parameter_count(&self, py: Python<'_>) -> PyResult<usize> {
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            Ok(guard.parameter_count())
        })
        .map_err(to_py_err)
    }

    fn eval_loss(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
    ) -> PyResult<PyLossBreakdown> {
        let loss = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvalLossUseCase::execute(&*guard, &batch_token_ids)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (batch_token_ids, learning_rate=3e-4, weight_decay=0.01))]
    fn train_step(
        &self,
        py: Python<'_>,
        batch_token_ids: Vec<Vec<u32>>,
        learning_rate: f64,
        weight_decay: f64,
    ) -> PyResult<PyLossBreakdown> {
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let loss = py
            .detach(|| {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                TrainStepUseCase::execute(&mut *guard, &batch_token_ids, &opt)
            })
            .map_err(to_py_err)?;
        Ok(PyLossBreakdown { inner: loss })
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens, mode="recgen", temperature=0.0, top_k=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &self,
        py: Python<'_>,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        mode: &str,
        temperature: f32,
        top_k: Option<usize>,
        seed: u64,
    ) -> PyResult<PyGenerationResult> {
        let gen_mode = parse_generation_mode(mode)?;
        let sampling = SamplingConfig {
            temperature,
            top_k,
            seed,
        };
        let result = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                GenerateHierarchicalUseCase::execute(
                    &*guard,
                    &prompt_tokens,
                    max_new_tokens,
                    &sampling,
                    gen_mode,
                )
            })
            .map_err(to_py_err)?;
        Ok(PyGenerationResult { inner: result })
    }

    fn inspect_latent_consistency(
        &self,
        py: Python<'_>,
        token_ids: Vec<u32>,
    ) -> PyResult<PyLatentConsistencySummary> {
        let summary = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                guard.inspect_latent_consistency(&token_ids)
            })
            .map_err(to_py_err)?;
        Ok(PyLatentConsistencySummary { inner: summary })
    }

    fn evaluate_perplexity(
        &self,
        py: Python<'_>,
        batches: Vec<Vec<Vec<u32>>>,
    ) -> PyResult<PyEvaluationReport> {
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                EvaluatePerplexityUseCase::execute_batches(&*guard, &batches)
            })
            .map_err(to_py_err)?;
        Ok(PyEvaluationReport { inner: report })
    }

    #[pyo3(signature = (config, mode="recgen"))]
    fn benchmark_tpm(
        &self,
        py: Python<'_>,
        config: &PyTpmBenchmarkConfig,
        mode: &str,
    ) -> PyResult<PyTpmBenchmarkReport> {
        let bench_cfg = config.inner.clone();
        let gen_mode = parse_generation_mode(mode)?;
        let report = py
            .detach(|| {
                let guard = self
                    .inner
                    .lock()
                    .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
                BenchmarkTpmUseCase::execute_hierarchical(&*guard, &bench_cfg, gen_mode)
            })
            .map_err(to_py_err)?;
        Ok(PyTpmBenchmarkReport { inner: report })
    }

    fn save_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::save(&*guard, &dir)
        })
        .map_err(to_py_err)
    }

    fn load_checkpoint(&self, py: Python<'_>, checkpoint_dir: &str) -> PyResult<()> {
        let dir = PathBuf::from(checkpoint_dir);
        py.detach(|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|e| DomainError::Backend(format!("model lock poisoned: {e}")))?;
            CheckpointUseCase::load(&mut *guard, &dir)
        })
        .map_err(to_py_err)
    }
}

/// Deterministic UTF-8 byte tokenizer (`vocab_size = 256`).
#[pyclass(name = "ByteTokenizer", frozen)]
#[derive(Debug, Default, Clone, Copy)]
pub struct PyByteTokenizer {
    inner: ByteTokenizer,
}

#[pymethods]
impl PyByteTokenizer {
    #[new]
    fn new() -> Self {
        Self {
            inner: ByteTokenizer::new(),
        }
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        self.inner.encode(text).map_err(to_py_err)
    }

    fn decode(&self, token_ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode(&token_ids).map_err(to_py_err)
    }
}

/// Pure-Rust HuggingFace `tokenizer.json` wrapper (e.g., Llama 32k tokenizer).
#[pyclass(name = "HfTokenizer", frozen)]
#[derive(Debug, Clone)]
pub struct PyHfTokenizer {
    inner: HfTokenizer,
}

#[pymethods]
impl PyHfTokenizer {
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Self> {
        let inner = HfTokenizer::from_file(Path::new(path)).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_json(payload: &str) -> PyResult<Self> {
        let inner = HfTokenizer::from_json_str(payload).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn encode(&self, text: &str) -> PyResult<Vec<u32>> {
        self.inner.encode(text).map_err(to_py_err)
    }

    fn decode(&self, token_ids: Vec<u32>) -> PyResult<String> {
        self.inner.decode(&token_ids).map_err(to_py_err)
    }
}

/// Configuration for Paper Section 3 Throughput-per-Memory (TPM) benchmarks.
#[pyclass(name = "TpmBenchmarkConfig", frozen)]
#[derive(Debug, Clone)]
pub struct PyTpmBenchmarkConfig {
    inner: TpmBenchmarkConfig,
}

#[pymethods]
impl PyTpmBenchmarkConfig {
    #[staticmethod]
    fn prefill_heavy() -> Self {
        Self {
            inner: TpmBenchmarkConfig::prefill_heavy(),
        }
    }

    #[staticmethod]
    fn decode_heavy() -> Self {
        Self {
            inner: TpmBenchmarkConfig::decode_heavy(),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (prompt_len, gen_len, warmup_iters=1, measure_iters=3, seed=42))]
    fn custom(
        prompt_len: usize,
        gen_len: usize,
        warmup_iters: usize,
        measure_iters: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg =
            TpmBenchmarkConfig::custom(prompt_len, gen_len, warmup_iters, measure_iters, seed);
        cfg.validate().map_err(to_py_err)?;
        Ok(Self { inner: cfg })
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }
}

/// Measured TPM report (`K tokens/s`, `GiB`, `TPM = K tok/s/GiB`).
#[pyclass(name = "TpmBenchmarkReport", frozen)]
#[derive(Debug, Clone)]
pub struct PyTpmBenchmarkReport {
    inner: TpmBenchmarkReport,
}

#[pymethods]
impl PyTpmBenchmarkReport {
    #[getter]
    fn batch_size(&self) -> usize {
        self.inner.batch_size
    }

    #[getter]
    fn prompt_len(&self) -> usize {
        self.inner.prompt_len
    }

    #[getter]
    fn gen_len(&self) -> usize {
        self.inner.gen_len
    }

    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.inner.elapsed_seconds
    }

    #[getter]
    fn tokens_per_second(&self) -> f64 {
        self.inner.tokens_per_second
    }

    #[getter]
    fn k_tokens_per_second(&self) -> f64 {
        self.inner.k_tokens_per_second
    }

    #[getter]
    fn kv_memory_bytes(&self) -> usize {
        self.inner.kv_memory_bytes
    }

    #[getter]
    fn prefill_peak_kv_bytes(&self) -> usize {
        self.inner.prefill_peak_kv_bytes
    }

    #[getter]
    fn resident_model_bytes(&self) -> usize {
        self.inner.resident_model_bytes
    }

    #[getter]
    fn decode_required_model_bytes(&self) -> usize {
        self.inner.decode_required_model_bytes
    }

    #[getter]
    fn kv_memory_gib(&self) -> f64 {
        self.inner.kv_memory_gib
    }

    #[getter]
    fn tpm_k_tok_per_s_per_gib(&self) -> f64 {
        self.inner.tpm_k_tok_per_s_per_gib
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }
}

/// Evaluation summary (`mean_token_loss`, `mean_recursive_loss`, `perplexity`).
#[pyclass(name = "EvaluationReport", frozen)]
#[derive(Debug, Clone)]
pub struct PyEvaluationReport {
    inner: EvaluationReport,
}

#[pymethods]
impl PyEvaluationReport {
    #[getter]
    fn num_batches(&self) -> usize {
        self.inner.num_batches
    }

    #[getter]
    fn num_tokens_evaluated(&self) -> usize {
        self.inner.num_tokens_evaluated
    }

    #[getter]
    fn mean_total_loss(&self) -> f64 {
        self.inner.mean_total_loss
    }

    #[getter]
    fn mean_token_loss(&self) -> f64 {
        self.inner.mean_token_loss
    }

    #[getter]
    fn mean_recursive_loss(&self) -> Option<f64> {
        self.inner.mean_recursive_loss
    }

    #[getter]
    fn perplexity(&self) -> f64 {
        self.inner.perplexity
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| PyValueError::new_err(format!("serialization error: {e}")))
    }
}

/// Inspects a PHOTON configuration and computes its hierarchical unit layout
/// and theoretical HierGen/RecGen KV-cache complexity.
#[pyfunction]
fn inspect_architecture(config: &PyPhotonConfig, seq_len: usize) -> PyResult<PyArchitectureReport> {
    let backend = CandleBackend::cpu();
    let usecase = InspectArchitectureUseCase::new(&backend);
    let report = usecase.execute(&config.inner, seq_len).map_err(to_py_err)?;
    Ok(PyArchitectureReport { inner: report })
}

/// Returns the crate version of the compiled Rust extension.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _photon_crasher(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPhotonConfig>()?;
    m.add_class::<PyVanillaConfig>()?;
    m.add_class::<PyBlockTransformerConfig>()?;
    m.add_class::<PyLossBreakdown>()?;
    m.add_class::<PyGenerationResult>()?;
    m.add_class::<PyLatentConsistencySummary>()?;
    m.add_class::<PyArchitectureReport>()?;
    m.add_class::<PyVanillaModel>()?;
    m.add_class::<PyBlockTransformerModel>()?;
    m.add_class::<PyPhotonModel>()?;
    m.add_class::<PyByteTokenizer>()?;
    m.add_class::<PyHfTokenizer>()?;
    m.add_class::<PyTpmBenchmarkConfig>()?;
    m.add_class::<PyTpmBenchmarkReport>()?;
    m.add_class::<PyEvaluationReport>()?;
    m.add_function(wrap_pyfunction!(inspect_architecture, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
