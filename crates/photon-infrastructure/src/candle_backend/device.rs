use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{Linear, Module, VarMap};
use photon_domain::{
    BackendDescriptor, ComputeBackendPort, DTypeSpec, DeviceSpec, DomainError, DomainResult,
};
use serde::{Deserialize, Serialize};

static CHECKPOINT_GEN_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointManifest {
    format_version: u32,
    generation: String,
    config_rel_path: String,
    weights_rel_path: String,
}

/// Maps a Candle error into the clean-architecture `DomainError::Backend`.
pub fn map_candle_err(err: candle_core::Error) -> DomainError {
    DomainError::Backend(err.to_string())
}

/// Validates that a `DTypeSpec` is safely supported for `train_step` under Candle 0.9.2.
///
/// Candle 0.9.2's `AdamW` keeps moments in parameter dtype (where F16 underflows `eps=1e-8`)
/// and lacks native CPU BF16 training kernels. Inference supports F32/BF16/F16 freely,
/// including direct F32 -> BF16/F16 conversion at checkpoint load time.
pub fn validate_training_dtype(dtype_spec: DTypeSpec) -> DomainResult<()> {
    match dtype_spec {
        DTypeSpec::F32 => Ok(()),
        other => Err(DomainError::InvalidParameter {
            name: "dtype",
            reason: format!(
                "train_step requires DTypeSpec::F32 for numerical safety under Candle 0.9.2 (got {other:?}); train in F32 and load the safetensors checkpoint in BF16/F16 for inference"
            ),
        }),
    }
}

/// Validates a token batch at the model boundary (protects direct Rust callers bypassing UseCases).
pub fn validate_model_batch(batch_token_ids: &[Vec<u32>], vocab_size: usize) -> DomainResult<()> {
    if batch_token_ids.is_empty() {
        return Err(DomainError::InvalidInput(
            "batch_token_ids must not be empty".into(),
        ));
    }
    let seq_len = batch_token_ids[0].len();
    if seq_len < 2 {
        return Err(DomainError::InvalidInput(
            "each sequence must have length >= 2 for next-token prediction".into(),
        ));
    }
    for (idx, seq) in batch_token_ids.iter().enumerate() {
        if seq.len() != seq_len {
            return Err(DomainError::InvalidInput(format!(
                "batch item {idx} has length {}, expected {seq_len}",
                seq.len()
            )));
        }
        if let Some(&bad) = seq.iter().find(|&&id| (id as usize) >= vocab_size) {
            return Err(DomainError::InvalidInput(format!(
                "token id {bad} exceeds vocab_size {vocab_size}"
            )));
        }
    }
    Ok(())
}

/// Validates a generation prompt at the model boundary.
pub fn validate_model_prompt(
    prompt_tokens: &[u32],
    vocab_size: usize,
    max_seq_len: usize,
    max_new_tokens: usize,
) -> DomainResult<()> {
    if prompt_tokens.is_empty() {
        return Err(DomainError::InvalidInput(
            "prompt_tokens must not be empty".into(),
        ));
    }
    if let Some(&bad) = prompt_tokens
        .iter()
        .find(|&&id| (id as usize) >= vocab_size)
    {
        return Err(DomainError::InvalidInput(format!(
            "prompt token id {bad} exceeds vocab_size {vocab_size}"
        )));
    }
    let total_len = prompt_tokens
        .len()
        .checked_add(max_new_tokens)
        .ok_or_else(|| DomainError::InvalidInput("prompt_len + max_new_tokens overflow".into()))?;
    if total_len > max_seq_len {
        return Err(DomainError::InvalidInput(format!(
            "prompt_len ({}) + max_new_tokens ({max_new_tokens}) = {total_len} exceeds max_seq_len ({max_seq_len})",
            prompt_tokens.len()
        )));
    }
    Ok(())
}

/// Computes the resident byte size of a single tensor.
pub fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count() * t.dtype().size_in_bytes()
}

/// Computes total resident parameter bytes stored in a `VarMap`.
pub fn varmap_bytes(varmap: &VarMap) -> usize {
    varmap
        .all_vars()
        .iter()
        .map(|v| tensor_bytes(v.as_tensor()))
        .sum()
}

/// Atomically loads safetensors weights into `varmap` with:
/// 1. Strict bijection validation: every expected tensor name exists, NO unexpected extra tensors exist,
///    and every shape matches BEFORE mutating any `Var`.
/// 2. Automatic dtype casting (e.g., loading an F32 training checkpoint into a BF16/F16 inference model).
/// 3. Full rollback from pre-captured snapshots if any `Var::set` fails partway through.
pub fn load_varmap_atomic_cast(
    varmap: &VarMap,
    weights_path: &Path,
    target_dtype: DType,
    device: &Device,
) -> DomainResult<()> {
    load_varmap_atomic_cast_impl(varmap, weights_path, target_dtype, device, None)
}

#[cfg(test)]
pub(crate) fn load_varmap_atomic_cast_with_fail_injection(
    varmap: &VarMap,
    weights_path: &Path,
    target_dtype: DType,
    device: &Device,
    inject_fail_at: Option<usize>,
) -> DomainResult<()> {
    load_varmap_atomic_cast_impl(varmap, weights_path, target_dtype, device, inject_fail_at)
}

fn load_varmap_atomic_cast_impl(
    varmap: &VarMap,
    weights_path: &Path,
    target_dtype: DType,
    device: &Device,
    inject_fail_at: Option<usize>,
) -> DomainResult<()> {
    let loaded = candle_core::safetensors::load(weights_path, device).map_err(|e| {
        DomainError::Checkpoint(format!(
            "failed to load safetensors {}: {e}",
            weights_path.display()
        ))
    })?;

    let guard = varmap
        .data()
        .lock()
        .map_err(|e| DomainError::Checkpoint(format!("failed to lock VarMap mutex: {e}")))?;

    // Stage 1: Strict key bijection & shape validation + dtype conversion BEFORE mutating any Var.
    if loaded.len() != guard.len() {
        let extra: Vec<&str> = loaded
            .keys()
            .filter(|k| !guard.contains_key(*k))
            .map(String::as_str)
            .collect();
        let missing: Vec<&str> = guard
            .keys()
            .filter(|k| !loaded.contains_key(*k))
            .map(String::as_str)
            .collect();
        return Err(DomainError::Checkpoint(format!(
            "tensor set mismatch in {} (expected {}, got {}; missing={missing:?}, unexpected={extra:?})",
            weights_path.display(),
            guard.len(),
            loaded.len()
        )));
    }

    let mut staged: Vec<(Var, Tensor)> = Vec::with_capacity(guard.len());
    let mut backup: Vec<(Var, Tensor)> = Vec::with_capacity(guard.len());
    for (name, var) in guard.iter() {
        let Some(src) = loaded.get(name) else {
            return Err(DomainError::Checkpoint(format!(
                "missing tensor '{name}' in {}",
                weights_path.display()
            )));
        };
        let expected_shape = var.as_tensor().dims();
        if src.dims() != expected_shape {
            return Err(DomainError::Checkpoint(format!(
                "shape mismatch for tensor '{name}': expected {:?}, got {:?}",
                expected_shape,
                src.dims()
            )));
        }
        let converted = if src.dtype() == target_dtype {
            src.clone()
        } else {
            src.to_dtype(target_dtype).map_err(|e| {
                DomainError::Checkpoint(format!(
                    "failed to cast tensor '{name}' to {target_dtype:?}: {e}"
                ))
            })?
        };
        // Deep-copy original tensor into independent storage so `Var::set(&orig)` during rollback
        // is guaranteed not to hit Candle 0.9.2's same-storage guard.
        let orig_copy = var.as_tensor().copy().map_err(|e| {
            DomainError::Checkpoint(format!("failed to snapshot tensor '{name}': {e}"))
        })?;
        backup.push((var.clone(), orig_copy));
        staged.push((var.clone(), converted));
    }

    // Stage 2: Apply all updates with verified deep-copy rollback on any partial failure.
    apply_staged_varmap_updates(staged, backup, inject_fail_at)
}

fn apply_staged_varmap_updates(
    staged: Vec<(Var, Tensor)>,
    backup: Vec<(Var, Tensor)>,
    inject_fail_at: Option<usize>,
) -> DomainResult<()> {
    for (idx, (var, tensor)) in staged.into_iter().enumerate() {
        let res = if inject_fail_at == Some(idx) {
            Err(candle_core::Error::Msg(format!(
                "injected Stage-2 Var::set failure at index {idx}"
            )))
        } else {
            var.set(&tensor)
        };
        if let Err(e) = res {
            let mut rollback_errs = Vec::new();
            for (b_idx, (b_var, orig)) in backup.into_iter().take(idx).enumerate() {
                if let Err(rb_err) = b_var.set(&orig) {
                    rollback_errs.push(format!("idx {b_idx}: {rb_err}"));
                }
            }
            if !rollback_errs.is_empty() {
                return Err(DomainError::Checkpoint(format!(
                    "failed to assign loaded tensor ({e}); rollback also encountered errors: {}",
                    rollback_errs.join("; ")
                )));
            }
            return Err(DomainError::Checkpoint(format!(
                "failed to assign loaded tensor (rolled back all {idx} prior updates): {e}"
            )));
        }
    }
    Ok(())
}

/// Resolves the consistent `(config_path, weights_path)` pair for a checkpoint directory.
///
/// Prefers the atomically committed `manifest.json` pointing to a single immutable generation
/// directory (`generations/gen-<pid>-<ts>-<seq>/`), and falls back cleanly to legacy top-level
/// `config.json` + `model.safetensors`.
pub fn resolve_checkpoint_paths(dir: &Path) -> DomainResult<(PathBuf, PathBuf)> {
    let manifest_path = dir.join("manifest.json");
    if manifest_path.exists() {
        let raw = std::fs::read_to_string(&manifest_path).map_err(|e| {
            DomainError::Checkpoint(format!("failed to read {}: {e}", manifest_path.display()))
        })?;
        let manifest: CheckpointManifest = serde_json::from_str(&raw).map_err(|e| {
            DomainError::Checkpoint(format!("invalid {}: {e}", manifest_path.display()))
        })?;
        let cfg_path = dir.join(&manifest.config_rel_path);
        let weights_path = dir.join(&manifest.weights_rel_path);
        return Ok((cfg_path, weights_path));
    }
    Ok((dir.join("config.json"), dir.join("model.safetensors")))
}

/// Reads a single consistent checkpoint generation by resolving `manifest.json` ONCE and returning
/// BOTH the parsed config and the pinned `weights_path` belonging to that exact generation.
///
/// Prevents TOCTOU generation mixing if a concurrent writer publishes a newer generation while
/// the model is being constructed.
pub fn load_checkpoint_generation<C: serde::de::DeserializeOwned>(
    dir: &Path,
) -> DomainResult<(C, PathBuf)> {
    let (cfg_path, weights_path) = resolve_checkpoint_paths(dir)?;
    let cfg_str = std::fs::read_to_string(&cfg_path).map_err(|e| {
        DomainError::Checkpoint(format!("failed to read {}: {e}", cfg_path.display()))
    })?;
    let cfg: C = serde_json::from_str(&cfg_str).map_err(|e| {
        DomainError::Checkpoint(format!(
            "invalid config JSON in {}: {e}",
            cfg_path.display()
        ))
    })?;
    Ok((cfg, weights_path))
}

/// Atomically publishes a single consistent checkpoint generation (`config.json` + `model.safetensors`).
///
/// Creates a strictly fresh immutable generation directory using `std::fs::create_dir` (atomic
/// exclusive creation that retries on `AlreadyExists`, guaranteeing PID reuse can never overwrite
/// or delete a published generation), writes both files, and commits the entire generation via
/// ONE atomic `std::fs::rename` onto `manifest.json`.
pub fn save_checkpoint_atomic<C: serde::Serialize>(
    varmap: &VarMap,
    config: &C,
    dir: &Path,
) -> DomainResult<()> {
    let generations_root = dir.join("generations");
    std::fs::create_dir_all(&generations_root).map_err(|e| {
        DomainError::Checkpoint(format!(
            "failed to create checkpoint generations root {}: {e}",
            generations_root.display()
        ))
    })?;

    let pid = std::process::id();
    let ts_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    let (gen_seq, gen_name, gen_abs_dir) = loop {
        let seq = CHECKPOINT_GEN_COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!("gen-{pid}-{ts_nanos}-{seq}");
        let candidate = generations_root.join(&name);
        match std::fs::create_dir(&candidate) {
            Ok(()) => break (seq, name, candidate),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(DomainError::Checkpoint(format!(
                    "failed to exclusively create checkpoint generation dir {}: {e}",
                    candidate.display()
                )));
            }
        }
    };

    let cfg_json = serde_json::to_string_pretty(config)
        .map_err(|e| DomainError::Checkpoint(format!("failed to serialize config: {e}")))?;

    let cfg_path = gen_abs_dir.join("config.json");
    let weights_path = gen_abs_dir.join("model.safetensors");
    if let Err(e) = std::fs::write(&cfg_path, &cfg_json) {
        let _ = std::fs::remove_dir_all(&gen_abs_dir);
        return Err(DomainError::Checkpoint(format!(
            "failed to write {}: {e}",
            cfg_path.display()
        )));
    }
    if let Err(e) = varmap.save(&weights_path) {
        let _ = std::fs::remove_dir_all(&gen_abs_dir);
        return Err(DomainError::Checkpoint(format!(
            "failed to save safetensors {}: {e}",
            weights_path.display()
        )));
    }

    let manifest = CheckpointManifest {
        format_version: 1,
        generation: gen_name.clone(),
        config_rel_path: format!("generations/{gen_name}/config.json"),
        weights_rel_path: format!("generations/{gen_name}/model.safetensors"),
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| DomainError::Checkpoint(format!("failed to serialize manifest: {e}")))?;
    let manifest_tmp = dir.join(format!("manifest.json.tmp-{pid}-{ts_nanos}-{gen_seq}"));
    let manifest_final = dir.join("manifest.json");

    if let Err(e) = std::fs::write(&manifest_tmp, &manifest_json) {
        let _ = std::fs::remove_dir_all(&gen_abs_dir);
        return Err(DomainError::Checkpoint(format!(
            "failed to write {}: {e}",
            manifest_tmp.display()
        )));
    }
    if let Err(e) = std::fs::rename(&manifest_tmp, &manifest_final) {
        let _ = std::fs::remove_file(&manifest_tmp);
        let _ = std::fs::remove_dir_all(&gen_abs_dir);
        return Err(DomainError::Checkpoint(format!(
            "failed to commit {}: {e}",
            manifest_final.display()
        )));
    }
    Ok(())
}

/// Performs `lhs.matmul(rhs)` while transparently emulating BF16 matmul on CPU
/// (Candle's CPU `gemm` backend supports F32/F16 but not BF16; CUDA executes BF16 natively).
pub fn typed_matmul(lhs: &Tensor, rhs: &Tensor) -> DomainResult<Tensor> {
    if matches!(lhs.device(), Device::Cpu) && lhs.dtype() == DType::BF16 {
        let l = lhs.to_dtype(DType::F32).map_err(map_candle_err)?;
        let r = rhs.to_dtype(DType::F32).map_err(map_candle_err)?;
        l.matmul(&r)
            .and_then(|t| t.to_dtype(DType::BF16))
            .map_err(map_candle_err)
    } else {
        lhs.matmul(rhs).map_err(map_candle_err)
    }
}

/// Runs a `Linear` layer while supporting CPU BF16 emulation (CUDA runs natively).
pub fn linear_forward(layer: &Linear, x: &Tensor) -> DomainResult<Tensor> {
    if matches!(x.device(), Device::Cpu) && x.dtype() == DType::BF16 {
        let x_f32 = x.to_dtype(DType::F32).map_err(map_candle_err)?;
        let w_f32 = layer
            .weight()
            .to_dtype(DType::F32)
            .map_err(map_candle_err)?;
        let b_f32 = layer
            .bias()
            .map(|b| b.to_dtype(DType::F32))
            .transpose()
            .map_err(map_candle_err)?;
        Linear::new(w_f32, b_f32)
            .forward(&x_f32)
            .and_then(|t| t.to_dtype(DType::BF16))
            .map_err(map_candle_err)
    } else {
        layer.forward(x).map_err(map_candle_err)
    }
}

/// Converts a domain `DTypeSpec` into a `candle_core::DType`.
pub fn to_candle_dtype(dtype: DTypeSpec) -> DType {
    match dtype {
        DTypeSpec::F32 => DType::F32,
        DTypeSpec::Bf16 => DType::BF16,
        DTypeSpec::F16 => DType::F16,
    }
}

/// Resolves a domain `DeviceSpec` into a concrete Candle `Device`.
pub fn to_candle_device(spec: DeviceSpec) -> DomainResult<Device> {
    match spec {
        DeviceSpec::Cpu => Ok(Device::Cpu),
        DeviceSpec::Cuda(ordinal) => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(ordinal).map_err(map_candle_err)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(DomainError::Backend(format!(
                    "CUDA device {ordinal} requested, but `photon-infrastructure` was built without the `cuda` feature"
                )))
            }
        }
    }
}

/// Candle-backed compute backend descriptor implementing `ComputeBackendPort`.
#[derive(Debug, Clone)]
pub struct CandleBackend {
    spec: DeviceSpec,
    device: Device,
}

impl CandleBackend {
    pub fn new(spec: DeviceSpec) -> DomainResult<Self> {
        let device = to_candle_device(spec)?;
        Ok(Self { spec, device })
    }

    pub fn cpu() -> Self {
        Self {
            spec: DeviceSpec::Cpu,
            device: Device::Cpu,
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn spec(&self) -> DeviceSpec {
        self.spec
    }
}

impl ComputeBackendPort for CandleBackend {
    fn descriptor(&self) -> BackendDescriptor {
        match self.spec {
            DeviceSpec::Cpu => BackendDescriptor {
                name: "candle".into(),
                device: "cpu".into(),
                supports_gpu: cfg!(feature = "cuda"),
            },
            DeviceSpec::Cuda(ordinal) => BackendDescriptor {
                name: "candle".into(),
                device: format!("cuda:{ordinal}"),
                supports_gpu: true,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m4_single_generation_atomic_publish_and_strict_bijection_load() {
        let device = Device::Cpu;
        let tmp = std::env::temp_dir().join("photon_crasher_atomic_gen_test");
        let _ = std::fs::remove_dir_all(&tmp);

        let vm1 = VarMap::new();
        {
            let mut g = vm1.data().lock().unwrap();
            g.insert(
                "w".into(),
                Var::from_tensor(&Tensor::new(&[1.0_f32, 2.0], &device).unwrap()).unwrap(),
            );
        }
        save_checkpoint_atomic(&vm1, &"gen1_cfg", &tmp).unwrap();

        // Simulate a failed 2nd generation write (uncommitted dir) — manifest must still point to gen1!
        let uncommitted = tmp.join("generations").join("gen-aborted");
        std::fs::create_dir_all(&uncommitted).unwrap();
        std::fs::write(uncommitted.join("config.json"), "\"corrupted\"").unwrap();

        let cfg_read: String = load_checkpoint_generation(&tmp).unwrap().0;
        assert_eq!(cfg_read, "gen1_cfg");

        // Pin generation 1 BEFORE publishing generation 2 (simulates concurrent generation swap
        // between config read and weight load!): pinned weights MUST still belong to gen1!
        let (pinned_cfg1, pinned_weights1): (String, PathBuf) =
            load_checkpoint_generation(&tmp).unwrap();
        assert_eq!(pinned_cfg1, "gen1_cfg");

        // Publish gen2 atomically while reader still holds pinned gen1!
        let vm2 = VarMap::new();
        {
            let mut g = vm2.data().lock().unwrap();
            g.insert(
                "w".into(),
                Var::from_tensor(&Tensor::new(&[9.0_f32, 10.0], &device).unwrap()).unwrap(),
            );
        }
        save_checkpoint_atomic(&vm2, &"gen2_cfg", &tmp).unwrap();

        // Reader loading its pinned gen1 gets gen1 weights [1.0, 2.0] matching gen1_cfg!
        let vm_reader = VarMap::new();
        {
            let mut g = vm_reader.data().lock().unwrap();
            g.insert(
                "w".into(),
                Var::from_tensor(&Tensor::new(&[0.0_f32, 0.0], &device).unwrap()).unwrap(),
            );
        }
        load_varmap_atomic_cast(&vm_reader, &pinned_weights1, DType::F32, &device).unwrap();
        let w_gen1 = vm_reader
            .data()
            .lock()
            .unwrap()
            .get("w")
            .unwrap()
            .as_tensor()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(
            w_gen1,
            vec![1.0, 2.0],
            "pinned reader must load gen1 weights matching gen1 config even after gen2 published"
        );

        // New reader observes gen2 config + gen2 weights together!
        let (cfg_read2, weights_path2): (String, PathBuf) =
            load_checkpoint_generation(&tmp).unwrap();
        assert_eq!(cfg_read2, "gen2_cfg");
        load_varmap_atomic_cast(&vm1, &weights_path2, DType::F32, &device).unwrap();
        let w_vals = vm1
            .data()
            .lock()
            .unwrap()
            .get("w")
            .unwrap()
            .as_tensor()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(w_vals, vec![9.0, 10.0]);

        // Stage-2 mid-apply failure rollback test: mutate variable 0, fail on variable 1,
        // verify independent `.copy()` backup genuinely restores variable 0 (no same-storage error)!
        let v0 = Var::from_tensor(&Tensor::new(&[1.0_f32, 2.0], &device).unwrap()).unwrap();
        let v1 = Var::from_tensor(&Tensor::new(&[3.0_f32, 4.0], &device).unwrap()).unwrap();
        let backup = vec![
            (v0.clone(), v0.as_tensor().copy().unwrap()),
            (v1.clone(), v1.as_tensor().copy().unwrap()),
        ];
        let staged = vec![
            (
                v0.clone(),
                Tensor::new(&[99.0_f32, 100.0], &device).unwrap(),
            ),
            (
                v1.clone(),
                Tensor::new(&[101.0_f32, 102.0], &device).unwrap(),
            ),
        ];
        let rb_res = apply_staged_varmap_updates(staged, backup, Some(1));
        assert!(rb_res.is_err());
        let err_msg = rb_res.unwrap_err().to_string();
        assert!(
            !err_msg.contains("rollback also encountered errors"),
            "rollback must succeed cleanly with independent storage copies: {err_msg}"
        );
        assert_eq!(v0.as_tensor().to_vec1::<f32>().unwrap(), vec![1.0, 2.0]);
        assert_eq!(v1.as_tensor().to_vec1::<f32>().unwrap(), vec![3.0, 4.0]);

        // Strict bijection: extra unexpected tensor in safetensors must be rejected with zero mutation!
        let vm_extra = VarMap::new();
        {
            let mut g = vm_extra.data().lock().unwrap();
            g.insert(
                "w".into(),
                Var::from_tensor(&Tensor::new(&[77.0_f32, 88.0], &device).unwrap()).unwrap(),
            );
            g.insert(
                "unexpected_extra".into(),
                Var::from_tensor(&Tensor::new(&[1.0_f32], &device).unwrap()).unwrap(),
            );
        }
        let extra_path = tmp.join("extra.safetensors");
        vm_extra.save(&extra_path).unwrap();
        assert!(load_varmap_atomic_cast(&vm1, &extra_path, DType::F32, &device).is_err());
        let w_after_fail = vm1
            .data()
            .lock()
            .unwrap()
            .get("w")
            .unwrap()
            .as_tensor()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(w_after_fail, vec![9.0, 10.0]);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
