//! C-ABI interface adapter for PhotonCrasher.
//!
//! Exposes a flat `extern "C"` boundary over `photon-application` use cases for
//! Vanilla Transformer, Block Transformer, and PHOTON (`HierGen` / `RecGen`) so C, C++,
//! Go, Zig, C#, Swift, and Python (`ctypes`) can run identical verifications.
//!
//! Every exported entrypoint wraps execution in `std::panic::catch_unwind` so recoverable
//! Rust panics never unwind across the FFI boundary or abort the host process.

#![allow(unsafe_code)]

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

use photon_application::{
    BenchmarkTpmUseCase, CheckpointUseCase, EvalLossUseCase, EvaluatePerplexityUseCase,
    GenerateHierarchicalUseCase, GenerateUseCase, InspectArchitectureUseCase, TrainStepUseCase,
};
use photon_domain::{
    AdamWConfig, BlockTransformerConfig, DTypeSpec, DeviceSpec, GenerationMode, PhotonConfig,
    SamplingConfig, TokenizerPort, TpmBenchmarkConfig, VanillaConfig,
};
use photon_infrastructure::{
    ByteTokenizer, CandleBackend, CandleBlockTransformerModel, CandlePhotonModel,
    CandleVanillaModel,
};

/// Opaque C-ABI handle owning a `CandleVanillaModel`.
pub struct PhotonVanillaHandle {
    model: CandleVanillaModel,
    poisoned: bool,
}

/// Opaque C-ABI handle owning a `CandleBlockTransformerModel`.
pub struct PhotonBlockHandle {
    model: CandleBlockTransformerModel,
    poisoned: bool,
}

/// Opaque C-ABI handle owning a `CandlePhotonModel`.
pub struct PhotonModelHandle {
    model: CandlePhotonModel,
    poisoned: bool,
}

/// Marks a handle as poisoned if a mutable FFI call unwinds via panic.
struct PoisonGuard<'a> {
    flag: &'a mut bool,
    armed: bool,
}

impl<'a> PoisonGuard<'a> {
    fn new(flag: &'a mut bool) -> Self {
        Self { flag, armed: true }
    }

    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for PoisonGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            *self.flag = true;
        }
    }
}

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    let cstr = CString::new(sanitized).unwrap_or_else(|_| CString::new("ffi error").unwrap());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn safe_set_last_error(msg: impl Into<String>) {
    let msg = msg.into();
    if let Err(secondary) = catch_unwind(AssertUnwindSafe(|| set_last_error(msg))) {
        // Never drop a secondary panic payload outside a catch_unwind boundary.
        std::mem::forget(secondary);
    }
}

/// Safely inspects, records, and disposes of a caught panic payload across the C-ABI boundary:
/// 1. Wraps `payload` in `ManuallyDrop` so unwinding during error formatting/TLS recording
///    NEVER drops `payload` (eliminating any double-panic abort).
/// 2. Records the message in its own `catch_unwind`, forgetting any secondary panic payload.
/// 3. Drops `payload` inside a separate `catch_unwind`, forgetting any secondary panic payload
///    produced by a panicking `Drop` impl so no unwind can ever cross C-ABI.
fn safe_record_panic(payload: Box<dyn Any + Send>) {
    let mut payload = std::mem::ManuallyDrop::new(payload);

    if let Err(secondary) = catch_unwind(AssertUnwindSafe(|| {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic caught at C-ABI boundary: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic caught at C-ABI boundary: {s}")
        } else {
            "internal panic caught at C-ABI boundary".to_string()
        };
        set_last_error(msg);
    })) {
        std::mem::forget(secondary);
    }

    if let Err(drop_secondary) = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `payload` is owned exclusively here and will not be dropped again because
        // it is held inside `ManuallyDrop`.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut payload);
        }
    })) {
        std::mem::forget(drop_secondary);
    }
}

fn ffi_guard_ptr<T, F>(f: F) -> *mut T
where
    F: FnOnce() -> Result<*mut T, String>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(ptr)) => ptr,
        Ok(Err(err)) => {
            safe_set_last_error(err);
            ptr::null_mut()
        }
        Err(payload) => {
            safe_record_panic(payload);
            ptr::null_mut()
        }
    }
}

fn ffi_guard_i32<F>(f: F) -> i32
where
    F: FnOnce() -> Result<i32, String>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(code)) => code,
        Ok(Err(err)) => {
            safe_set_last_error(err);
            -1
        }
        Err(payload) => {
            safe_record_panic(payload);
            -1
        }
    }
}

fn ffi_guard_usize<F>(f: F) -> usize
where
    F: FnOnce() -> Result<usize, String>,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(Ok(val)) => val,
        Ok(Err(err)) => {
            safe_set_last_error(err);
            0
        }
        Err(payload) => {
            safe_record_panic(payload);
            0
        }
    }
}

fn ffi_guard_void<F>(f: F)
where
    F: FnOnce(),
{
    if let Err(payload) = catch_unwind(AssertUnwindSafe(f)) {
        safe_record_panic(payload);
    }
}

unsafe fn read_c_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, String> {
    if ptr.is_null() {
        return Err(format!("{name} pointer must not be null"));
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string.
    let raw = unsafe { CStr::from_ptr(ptr) };
    raw.to_str()
        .map_err(|_| format!("{name} is not valid UTF-8"))
}

fn into_c_json<T: serde::Serialize>(val: &T) -> Result<*mut c_char, String> {
    let out = serde_json::to_string(val).map_err(|e| format!("JSON serialization error: {e}"))?;
    let cstr = CString::new(out).map_err(|e| format!("NUL byte in output JSON: {e}"))?;
    Ok(cstr.into_raw())
}

fn parse_dtype(spec: &str) -> Result<DTypeSpec, String> {
    match spec.to_ascii_lowercase().as_str() {
        "f32" | "float32" => Ok(DTypeSpec::F32),
        "bf16" | "bfloat16" => Ok(DTypeSpec::Bf16),
        "f16" | "float16" => Ok(DTypeSpec::F16),
        other => Err(format!(
            "unknown dtype '{other}', expected f32, bf16, or f16"
        )),
    }
}

fn parse_device(spec: &str) -> Result<DeviceSpec, String> {
    if spec.eq_ignore_ascii_case("cpu") {
        return Ok(DeviceSpec::Cpu);
    }
    if let Some(rest) = spec.strip_prefix("cuda:") {
        let ordinal: usize = rest
            .parse()
            .map_err(|_| format!("invalid CUDA device ordinal in '{spec}'"))?;
        return Ok(DeviceSpec::Cuda(ordinal));
    }
    if spec.eq_ignore_ascii_case("cuda") {
        return Ok(DeviceSpec::Cuda(0));
    }
    Err(format!("unknown device '{spec}'"))
}

fn parse_generation_mode(spec: &str) -> Result<GenerationMode, String> {
    match spec.to_ascii_lowercase().as_str() {
        "hiergen" | "hier_gen" => Ok(GenerationMode::HierGen),
        "recgen" | "rec_gen" => Ok(GenerationMode::RecGen),
        other => Err(format!(
            "unknown generation mode '{other}', expected hiergen or recgen"
        )),
    }
}

fn parse_sampling_json(sampling_json: *const c_char) -> Result<SamplingConfig, String> {
    let raw = unsafe { read_c_str(sampling_json, "sampling_json") }?;
    let cfg: SamplingConfig =
        serde_json::from_str(raw).map_err(|e| format!("invalid SamplingConfig JSON: {e}"))?;
    cfg.validate().map_err(|e| e.to_string())?;
    Ok(cfg)
}

unsafe fn check_handle_ref<'a, H>(
    handle: *const H,
    is_poisoned: fn(&H) -> bool,
) -> Result<&'a H, String> {
    if handle.is_null() {
        return Err("handle pointer must not be null".into());
    }
    // SAFETY: Caller guarantees non-null handle points to a live handle with no concurrent writer.
    let inner = unsafe { &*handle };
    if is_poisoned(inner) {
        return Err("handle was poisoned by a prior panic and must be freed".into());
    }
    Ok(inner)
}

unsafe fn check_handle_mut<'a, H>(
    handle: *mut H,
    is_poisoned: fn(&H) -> bool,
) -> Result<&'a mut H, String> {
    if handle.is_null() {
        return Err("handle pointer must not be null".into());
    }
    // SAFETY: Caller guarantees non-null handle provides exclusive mutable access.
    let inner = unsafe { &mut *handle };
    if is_poisoned(inner) {
        return Err("handle was poisoned by a prior panic and must be freed".into());
    }
    Ok(inner)
}

/// Returns a newly allocated UTF-8 C string containing the last FFI error on the calling thread,
/// or NULL if no error occurred. Caller must free with `photon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn photon_last_error() -> *mut c_char {
    match catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(cstr) => cstr.clone().into_raw(),
            None => ptr::null_mut(),
        })
    })) {
        Ok(p) => p,
        Err(secondary) => {
            std::mem::forget(secondary);
            ptr::null_mut()
        }
    }
}

/// Frees a C string allocated by any `photon_*` FFI function. Safe to pass NULL.
///
/// # Safety
/// `ptr` must either be NULL or have been returned by a `photon_*` function and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_string_free(ptr: *mut c_char) {
    ffi_guard_void(|| {
        if !ptr.is_null() {
            // SAFETY: `ptr` was produced by `CString::into_raw` within this library.
            unsafe {
                let _ = CString::from_raw(ptr);
            }
        }
    });
}

/// Returns a newly allocated version C string. Caller must free with `photon_string_free`.
#[unsafe(no_mangle)]
pub extern "C" fn photon_version() -> *mut c_char {
    ffi_guard_ptr(|| {
        let cstr = CString::new(env!("CARGO_PKG_VERSION"))
            .map_err(|e| format!("version string error: {e}"))?;
        Ok(cstr.into_raw())
    })
}

/// Validates a `PhotonConfig` JSON string and returns an `ArchitectureReport` JSON C string.
///
/// # Safety
/// `config_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_inspect_architecture_json(
    config_json: *const c_char,
    seq_len: usize,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let json_str = unsafe { read_c_str(config_json, "config_json") }?;
        let config: PhotonConfig = serde_json::from_str(json_str)
            .map_err(|e| format!("invalid PhotonConfig JSON: {e}"))?;
        let backend = CandleBackend::cpu();
        let report = InspectArchitectureUseCase::new(&backend)
            .execute(&config, seq_len)
            .map_err(|e| e.to_string())?;
        into_c_json(&report)
    })
}

// ============================================================================
// Vanilla Transformer (LLaMA) FFI
// ============================================================================

/// Creates a deterministically initialized Vanilla Transformer handle.
///
/// # Safety
/// `config_json`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_create(
    config_json: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
    seed: u64,
) -> *mut PhotonVanillaHandle {
    ffi_guard_ptr(|| {
        let cfg_str = unsafe { read_c_str(config_json, "config_json") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let cfg: VanillaConfig = serde_json::from_str(cfg_str)
            .map_err(|e| format!("invalid VanillaConfig JSON: {e}"))?;
        let model = CandleVanillaModel::new(
            cfg,
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
            seed,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonVanillaHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Loads a Vanilla Transformer handle from a portable checkpoint directory.
///
/// # Safety
/// `dir_path`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_from_checkpoint(
    dir_path: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
) -> *mut PhotonVanillaHandle {
    ffi_guard_ptr(|| {
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let model = CandleVanillaModel::from_checkpoint(
            Path::new(dir_str),
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonVanillaHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Frees a `PhotonVanillaHandle`. Safe to pass NULL.
///
/// # Safety
/// `handle` must either be NULL or a live handle returned by `photon_vanilla_create` / `photon_vanilla_from_checkpoint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_free(handle: *mut PhotonVanillaHandle) {
    ffi_guard_void(|| {
        if !handle.is_null() {
            unsafe {
                let _ = Box::from_raw(handle);
            }
        }
    });
}

/// Returns total scalar parameter count for a Vanilla handle.
///
/// # Safety
/// `handle` must be a valid pointer to a live `PhotonVanillaHandle` (or NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_param_count(handle: *const PhotonVanillaHandle) -> usize {
    ffi_guard_usize(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        Ok(inner.model.parameter_count())
    })
}

/// Evaluates loss on a JSON `Vec<Vec<u32>>` batch.
///
/// # Safety
/// `handle` must be valid and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_eval_loss_json(
    handle: *const PhotonVanillaHandle,
    batch_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let loss = EvalLossUseCase::execute(&inner.model, &batch).map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Runs one AdamW training step on a Vanilla handle.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_train_step_json(
    handle: *mut PhotonVanillaHandle,
    batch_json: *const c_char,
    learning_rate: f64,
    weight_decay: f64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = TrainStepUseCase::execute(&mut inner.model, &batch, &opt);
        guard.disarm();
        let loss = res.map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Generates tokens from a Vanilla handle.
///
/// # Safety
/// `handle` must be valid and `prompt_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_generate_json(
    handle: *const PhotonVanillaHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    seed: u64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let sampling = SamplingConfig {
            temperature,
            top_k: None,
            seed,
        };
        let res = GenerateUseCase::execute(&inner.model, &prompt, max_new_tokens, &sampling)
            .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Generates tokens from a Vanilla handle using a full `SamplingConfig` JSON payload (`temperature`, `top_k`, `seed`).
///
/// # Safety
/// `handle` must be valid and `prompt_json` / `sampling_json` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_generate_with_sampling_json(
    handle: *const PhotonVanillaHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    sampling_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let sampling = parse_sampling_json(sampling_json)?;
        let res = GenerateUseCase::execute(&inner.model, &prompt, max_new_tokens, &sampling)
            .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Saves a Vanilla checkpoint. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must be valid and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_save_checkpoint(
    handle: *const PhotonVanillaHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        CheckpointUseCase::save(&inner.model, Path::new(dir_str)).map_err(|e| e.to_string())?;
        Ok(0)
    })
}

/// Loads weights into an existing Vanilla handle. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_load_checkpoint(
    handle: *mut PhotonVanillaHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = CheckpointUseCase::load(&mut inner.model, Path::new(dir_str));
        guard.disarm();
        res.map_err(|e| e.to_string())?;
        Ok(0)
    })
}

// ============================================================================
// Block Transformer FFI
// ============================================================================

/// Creates a deterministically initialized Block Transformer handle.
///
/// # Safety
/// `config_json`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_create(
    config_json: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
    seed: u64,
) -> *mut PhotonBlockHandle {
    ffi_guard_ptr(|| {
        let cfg_str = unsafe { read_c_str(config_json, "config_json") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let cfg: BlockTransformerConfig = serde_json::from_str(cfg_str)
            .map_err(|e| format!("invalid BlockTransformerConfig JSON: {e}"))?;
        let model = CandleBlockTransformerModel::new(
            cfg,
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
            seed,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonBlockHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Loads a Block Transformer handle from a portable checkpoint directory.
///
/// # Safety
/// `dir_path`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_from_checkpoint(
    dir_path: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
) -> *mut PhotonBlockHandle {
    ffi_guard_ptr(|| {
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let model = CandleBlockTransformerModel::from_checkpoint(
            Path::new(dir_str),
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonBlockHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Frees a `PhotonBlockHandle`. Safe to pass NULL.
///
/// # Safety
/// `handle` must either be NULL or a live handle from `photon_block_create` / `photon_block_from_checkpoint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_free(handle: *mut PhotonBlockHandle) {
    ffi_guard_void(|| {
        if !handle.is_null() {
            unsafe {
                let _ = Box::from_raw(handle);
            }
        }
    });
}

/// Returns total scalar parameter count for a Block Transformer handle.
///
/// # Safety
/// `handle` must be a valid pointer (or NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_param_count(handle: *const PhotonBlockHandle) -> usize {
    ffi_guard_usize(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        Ok(inner.model.parameter_count())
    })
}

/// Evaluates loss on a Block Transformer handle.
///
/// # Safety
/// `handle` must be valid and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_eval_loss_json(
    handle: *const PhotonBlockHandle,
    batch_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let loss = EvalLossUseCase::execute(&inner.model, &batch).map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Runs one AdamW training step on a Block Transformer handle.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_train_step_json(
    handle: *mut PhotonBlockHandle,
    batch_json: *const c_char,
    learning_rate: f64,
    weight_decay: f64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = TrainStepUseCase::execute(&mut inner.model, &batch, &opt);
        guard.disarm();
        let loss = res.map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Generates tokens from a Block Transformer handle.
///
/// # Safety
/// `handle` must be valid and `prompt_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_generate_json(
    handle: *const PhotonBlockHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    temperature: f32,
    seed: u64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let sampling = SamplingConfig {
            temperature,
            top_k: None,
            seed,
        };
        let res = GenerateUseCase::execute(&inner.model, &prompt, max_new_tokens, &sampling)
            .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Generates tokens from a Block Transformer handle using a full `SamplingConfig` JSON payload.
///
/// # Safety
/// `handle` must be valid and `prompt_json` / `sampling_json` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_generate_with_sampling_json(
    handle: *const PhotonBlockHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    sampling_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let sampling = parse_sampling_json(sampling_json)?;
        let res = GenerateUseCase::execute(&inner.model, &prompt, max_new_tokens, &sampling)
            .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Saves a Block Transformer checkpoint. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must be valid and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_save_checkpoint(
    handle: *const PhotonBlockHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        CheckpointUseCase::save(&inner.model, Path::new(dir_str)).map_err(|e| e.to_string())?;
        Ok(0)
    })
}

/// Loads weights into an existing Block Transformer handle. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_load_checkpoint(
    handle: *mut PhotonBlockHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = CheckpointUseCase::load(&mut inner.model, Path::new(dir_str));
        guard.disarm();
        res.map_err(|e| e.to_string())?;
        Ok(0)
    })
}

// ============================================================================
// PHOTON Hierarchical Model FFI
// ============================================================================

/// Creates a deterministically initialized PHOTON model handle.
///
/// # Safety
/// `config_json`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_create(
    config_json: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
    seed: u64,
) -> *mut PhotonModelHandle {
    ffi_guard_ptr(|| {
        let cfg_str = unsafe { read_c_str(config_json, "config_json") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let cfg: PhotonConfig =
            serde_json::from_str(cfg_str).map_err(|e| format!("invalid PhotonConfig JSON: {e}"))?;
        let model = CandlePhotonModel::new(
            cfg,
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
            seed,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonModelHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Loads a PHOTON model handle from a portable checkpoint directory.
///
/// # Safety
/// `dir_path`, `dtype`, and `device` must be valid NUL-terminated UTF-8 C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_from_checkpoint(
    dir_path: *const c_char,
    dtype: *const c_char,
    device: *const c_char,
) -> *mut PhotonModelHandle {
    ffi_guard_ptr(|| {
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let dtype_str = unsafe { read_c_str(dtype, "dtype") }?;
        let device_str = unsafe { read_c_str(device, "device") }?;
        let model = CandlePhotonModel::from_checkpoint(
            Path::new(dir_str),
            parse_dtype(dtype_str)?,
            parse_device(device_str)?,
        )
        .map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PhotonModelHandle {
            model,
            poisoned: false,
        })))
    })
}

/// Frees a `PhotonModelHandle`. Safe to pass NULL.
///
/// # Safety
/// `handle` must either be NULL or a live handle from `photon_model_create` / `photon_model_from_checkpoint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_free(handle: *mut PhotonModelHandle) {
    ffi_guard_void(|| {
        if !handle.is_null() {
            unsafe {
                let _ = Box::from_raw(handle);
            }
        }
    });
}

/// Returns total scalar parameter count for a PHOTON handle.
///
/// # Safety
/// `handle` must be a valid pointer (or NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_param_count(handle: *const PhotonModelHandle) -> usize {
    ffi_guard_usize(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        Ok(inner.model.parameter_count())
    })
}

/// Evaluates `L_PHOTON = L_token + alpha * L_rec` on a JSON `Vec<Vec<u32>>` batch.
///
/// # Safety
/// `handle` must be valid and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_eval_loss_json(
    handle: *const PhotonModelHandle,
    batch_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let loss = EvalLossUseCase::execute(&inner.model, &batch).map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Runs one AdamW training step on a PHOTON handle.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `batch_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_train_step_json(
    handle: *mut PhotonModelHandle,
    batch_json: *const c_char,
    learning_rate: f64,
    weight_decay: f64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let batch_str = unsafe { read_c_str(batch_json, "batch_json") }?;
        let batch: Vec<Vec<u32>> =
            serde_json::from_str(batch_str).map_err(|e| format!("invalid batch JSON: {e}"))?;
        let opt = AdamWConfig {
            learning_rate,
            weight_decay,
            ..AdamWConfig::default()
        };
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = TrainStepUseCase::execute(&mut inner.model, &batch, &opt);
        guard.disarm();
        let loss = res.map_err(|e| e.to_string())?;
        into_c_json(&loss)
    })
}

/// Generates tokens from a PHOTON handle using explicit `mode` (`"hiergen"` or `"recgen"`).
///
/// # Safety
/// `handle` must be valid, and `prompt_json` and `mode` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_generate_json(
    handle: *const PhotonModelHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    mode: *const c_char,
    temperature: f32,
    seed: u64,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let mode_str = unsafe { read_c_str(mode, "mode") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let gen_mode = parse_generation_mode(mode_str)?;
        let sampling = SamplingConfig {
            temperature,
            top_k: None,
            seed,
        };
        let res = GenerateHierarchicalUseCase::execute(
            &inner.model,
            &prompt,
            max_new_tokens,
            &sampling,
            gen_mode,
        )
        .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Generates tokens from a PHOTON handle using explicit `mode` and a full `SamplingConfig` JSON payload.
///
/// # Safety
/// `handle` must be valid, and `prompt_json`, `mode`, and `sampling_json` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_generate_with_sampling_json(
    handle: *const PhotonModelHandle,
    prompt_json: *const c_char,
    max_new_tokens: usize,
    mode: *const c_char,
    sampling_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let prompt_str = unsafe { read_c_str(prompt_json, "prompt_json") }?;
        let mode_str = unsafe { read_c_str(mode, "mode") }?;
        let prompt: Vec<u32> =
            serde_json::from_str(prompt_str).map_err(|e| format!("invalid prompt JSON: {e}"))?;
        let gen_mode = parse_generation_mode(mode_str)?;
        let sampling = parse_sampling_json(sampling_json)?;
        let res = GenerateHierarchicalUseCase::execute(
            &inner.model,
            &prompt,
            max_new_tokens,
            &sampling,
            gen_mode,
        )
        .map_err(|e| e.to_string())?;
        into_c_json(&res)
    })
}

/// Inspects per-level latent consistency (`X^(l-1)` vs `X_hat^(l-1)`) for a JSON `Vec<u32>` sequence.
///
/// # Safety
/// `handle` must be valid and `tokens_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_inspect_latents_json(
    handle: *const PhotonModelHandle,
    tokens_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let tokens_str = unsafe { read_c_str(tokens_json, "tokens_json") }?;
        let tokens: Vec<u32> =
            serde_json::from_str(tokens_str).map_err(|e| format!("invalid tokens JSON: {e}"))?;
        let summary = inner
            .model
            .inspect_latent_consistency(&tokens)
            .map_err(|e| e.to_string())?;
        into_c_json(&summary)
    })
}

/// Saves a PHOTON checkpoint. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must be valid and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_save_checkpoint(
    handle: *const PhotonModelHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        CheckpointUseCase::save(&inner.model, Path::new(dir_str)).map_err(|e| e.to_string())?;
        Ok(0)
    })
}

/// Loads weights into an existing PHOTON handle. Returns 0 on success, -1 on error.
///
/// # Safety
/// `handle` must provide exclusive mutable access and `dir_path` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_load_checkpoint(
    handle: *mut PhotonModelHandle,
    dir_path: *const c_char,
) -> i32 {
    ffi_guard_i32(|| {
        let inner = unsafe { check_handle_mut(handle, |h| h.poisoned) }?;
        let dir_str = unsafe { read_c_str(dir_path, "dir_path") }?;
        let guard = PoisonGuard::new(&mut inner.poisoned);
        let res = CheckpointUseCase::load(&mut inner.model, Path::new(dir_str));
        guard.disarm();
        res.map_err(|e| e.to_string())?;
        Ok(0)
    })
}

// ============================================================================
// Tokenizer, Perplexity Evaluation, and TPM Benchmark FFI
// ============================================================================

/// Encodes UTF-8 text via `ByteTokenizer` and returns a JSON `Vec<u32>` array.
///
/// # Safety
/// `text` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_byte_tokenizer_encode_json(text: *const c_char) -> *mut c_char {
    ffi_guard_ptr(|| {
        let s = unsafe { read_c_str(text, "text") }?;
        let ids = ByteTokenizer::new().encode(s).map_err(|e| e.to_string())?;
        into_c_json(&ids)
    })
}

/// Decodes a JSON `Vec<u32>` array via `ByteTokenizer` into a raw NUL-terminated UTF-8 C string.
///
/// Fails cleanly with NULL and an error if the decoded text contains interior NUL (`0x00`) bytes
/// (use `photon_byte_tokenizer_decode_json` for lossless strings containing U+0000).
///
/// # Safety
/// `tokens_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_byte_tokenizer_decode(tokens_json: *const c_char) -> *mut c_char {
    ffi_guard_ptr(|| {
        let s = unsafe { read_c_str(tokens_json, "tokens_json") }?;
        let ids: Vec<u32> =
            serde_json::from_str(s).map_err(|e| format!("invalid tokens JSON: {e}"))?;
        let decoded = ByteTokenizer::new()
            .decode(&ids)
            .map_err(|e| e.to_string())?;
        let cstr = CString::new(decoded).map_err(|_| {
            "decoded string contains interior NUL byte (0x00), which cannot be represented as a raw C string; use photon_byte_tokenizer_decode_json instead".to_string()
        })?;
        Ok(cstr.into_raw())
    })
}

/// Losslessly decodes a JSON `Vec<u32>` array via `ByteTokenizer` into a JSON-encoded string literal
/// (preserving U+0000 as `\u0000`).
///
/// # Safety
/// `tokens_json` must be a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_byte_tokenizer_decode_json(
    tokens_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let s = unsafe { read_c_str(tokens_json, "tokens_json") }?;
        let ids: Vec<u32> =
            serde_json::from_str(s).map_err(|e| format!("invalid tokens JSON: {e}"))?;
        let decoded = ByteTokenizer::new()
            .decode(&ids)
            .map_err(|e| e.to_string())?;
        into_c_json(&decoded)
    })
}

/// Evaluates Perplexity (`EvaluationReport` JSON) on JSON `Vec<Vec<Vec<u32>>>` batches for Vanilla.
///
/// # Safety
/// `handle` must be valid and `batches_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_eval_ppl_json(
    handle: *const PhotonVanillaHandle,
    batches_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let raw = unsafe { read_c_str(batches_json, "batches_json") }?;
        let batches: Vec<Vec<Vec<u32>>> =
            serde_json::from_str(raw).map_err(|e| format!("invalid batches JSON: {e}"))?;
        let rep = EvaluatePerplexityUseCase::execute_batches(&inner.model, &batches)
            .map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

/// Evaluates Perplexity (`EvaluationReport` JSON) on JSON `Vec<Vec<Vec<u32>>>` batches for Block Transformer.
///
/// # Safety
/// `handle` must be valid and `batches_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_eval_ppl_json(
    handle: *const PhotonBlockHandle,
    batches_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let raw = unsafe { read_c_str(batches_json, "batches_json") }?;
        let batches: Vec<Vec<Vec<u32>>> =
            serde_json::from_str(raw).map_err(|e| format!("invalid batches JSON: {e}"))?;
        let rep = EvaluatePerplexityUseCase::execute_batches(&inner.model, &batches)
            .map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

/// Evaluates Perplexity (`EvaluationReport` JSON) on JSON `Vec<Vec<Vec<u32>>>` batches for PHOTON.
///
/// # Safety
/// `handle` must be valid and `batches_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_eval_ppl_json(
    handle: *const PhotonModelHandle,
    batches_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let raw = unsafe { read_c_str(batches_json, "batches_json") }?;
        let batches: Vec<Vec<Vec<u32>>> =
            serde_json::from_str(raw).map_err(|e| format!("invalid batches JSON: {e}"))?;
        let rep = EvaluatePerplexityUseCase::execute_batches(&inner.model, &batches)
            .map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

/// Benchmarks TPM (`TpmBenchmarkReport` JSON) for Vanilla Transformer.
///
/// # Safety
/// `handle` must be valid and `bench_cfg_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_vanilla_benchmark_tpm_json(
    handle: *const PhotonVanillaHandle,
    bench_cfg_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let raw = unsafe { read_c_str(bench_cfg_json, "bench_cfg_json") }?;
        let cfg: TpmBenchmarkConfig = serde_json::from_str(raw)
            .map_err(|e| format!("invalid TpmBenchmarkConfig JSON: {e}"))?;
        let rep = BenchmarkTpmUseCase::execute(&inner.model, &cfg).map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

/// Benchmarks TPM (`TpmBenchmarkReport` JSON) for Block Transformer.
///
/// # Safety
/// `handle` must be valid and `bench_cfg_json` must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_block_benchmark_tpm_json(
    handle: *const PhotonBlockHandle,
    bench_cfg_json: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let raw = unsafe { read_c_str(bench_cfg_json, "bench_cfg_json") }?;
        let cfg: TpmBenchmarkConfig = serde_json::from_str(raw)
            .map_err(|e| format!("invalid TpmBenchmarkConfig JSON: {e}"))?;
        let rep = BenchmarkTpmUseCase::execute(&inner.model, &cfg).map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

/// Benchmarks TPM (`TpmBenchmarkReport` JSON) for PHOTON under explicit `"hiergen"` or `"recgen"` mode.
///
/// # Safety
/// `handle` must be valid, and `bench_cfg_json` and `mode` must be valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn photon_model_benchmark_tpm_json(
    handle: *const PhotonModelHandle,
    bench_cfg_json: *const c_char,
    mode: *const c_char,
) -> *mut c_char {
    ffi_guard_ptr(|| {
        let inner = unsafe { check_handle_ref(handle, |h| h.poisoned) }?;
        let cfg_raw = unsafe { read_c_str(bench_cfg_json, "bench_cfg_json") }?;
        let mode_raw = unsafe { read_c_str(mode, "mode") }?;
        let cfg: TpmBenchmarkConfig = serde_json::from_str(cfg_raw)
            .map_err(|e| format!("invalid TpmBenchmarkConfig JSON: {e}"))?;
        let gen_mode = parse_generation_mode(mode_raw)?;
        let rep = BenchmarkTpmUseCase::execute_hierarchical(&inner.model, &cfg, gen_mode)
            .map_err(|e| e.to_string())?;
        into_c_json(&rep)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn take_last_error() -> Option<String> {
        let ptr = photon_last_error();
        if ptr.is_null() {
            return None;
        }
        unsafe {
            let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            photon_string_free(ptr);
            Some(s)
        }
    }

    #[test]
    fn h6_panic_boundary_catches_unwind_and_poisons_mutated_handle() {
        let ptr: *mut c_char = ffi_guard_ptr(|| -> Result<*mut c_char, String> {
            panic!("simulated unexpected FFI panic");
        });
        assert!(ptr.is_null());
        let err = take_last_error().expect("expected error after panic");
        assert!(err.contains("simulated unexpected FFI panic"), "got: {err}");

        let code = ffi_guard_i32(|| -> Result<i32, String> {
            panic!("simulated i32 panic");
        });
        assert_eq!(code, -1);

        // Verify a custom panic payload whose own `Drop` impl panics (producing a secondary panic
        // payload!) is completely absorbed by `safe_record_panic` without aborting the process.
        struct PanicOnDrop;
        impl Drop for PanicOnDrop {
            fn drop(&mut self) {
                panic!("secondary panic inside payload Drop");
            }
        }
        let code_drop = ffi_guard_i32(|| -> Result<i32, String> {
            std::panic::panic_any(PanicOnDrop);
        });
        assert_eq!(code_drop, -1);
        let err_drop = take_last_error().expect("expected error recorded before payload Drop");
        assert!(
            err_drop.contains("internal panic caught at C-ABI boundary"),
            "got: {err_drop}"
        );

        // End-to-end real handle poison policy: a poisoned handle rejects subsequent reads/writes
        // with a clear error while still allowing `photon_vanilla_free`.
        let cfg_json =
            CString::new(serde_json::to_string(&VanillaConfig::tiny()).unwrap()).unwrap();
        let dtype = CString::new("f32").unwrap();
        let dev = CString::new("cpu").unwrap();
        let handle =
            unsafe { photon_vanilla_create(cfg_json.as_ptr(), dtype.as_ptr(), dev.as_ptr(), 7) };
        assert!(!handle.is_null());

        // Simulate a panic during a mutable call on this real handle via `PoisonGuard`.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let inner = &mut *handle;
            let _guard = PoisonGuard::new(&mut inner.poisoned);
            panic!("simulated mutable panic on real handle");
        }));

        assert_eq!(unsafe { photon_vanilla_param_count(handle) }, 0);
        let err_read = take_last_error().expect("expected poison error on read");
        assert!(err_read.contains("poisoned"), "got: {err_read}");

        let batch = CString::new("[[1,2,3,4]]").unwrap();
        assert!(unsafe { photon_vanilla_eval_loss_json(handle, batch.as_ptr()) }.is_null());
        assert!(take_last_error().unwrap().contains("poisoned"));

        assert!(
            unsafe { photon_vanilla_train_step_json(handle, batch.as_ptr(), 1e-3, 0.01) }.is_null()
        );
        assert!(take_last_error().unwrap().contains("poisoned"));

        // Freeing a poisoned handle must still succeed cleanly without panicking.
        unsafe { photon_vanilla_free(handle) };
    }

    #[test]
    fn l1_byte_tokenizer_rejects_interior_nul_in_raw_decode_and_preserves_in_json() {
        let input = CString::new("[65, 0, 66]").unwrap();
        let raw_ptr = unsafe { photon_byte_tokenizer_decode(input.as_ptr()) };
        assert!(
            raw_ptr.is_null(),
            "raw C string decode must reject interior NUL instead of stripping it"
        );
        let err = take_last_error().expect("expected NUL decode error");
        assert!(err.contains("NUL"), "unexpected error: {err}");

        let json_ptr = unsafe { photon_byte_tokenizer_decode_json(input.as_ptr()) };
        assert!(!json_ptr.is_null());
        let json_str = unsafe {
            let s = CStr::from_ptr(json_ptr).to_string_lossy().into_owned();
            photon_string_free(json_ptr);
            s
        };
        let decoded: String = serde_json::from_str(&json_str).unwrap();
        assert_eq!(decoded, "A\0B");
    }

    #[test]
    fn l3_c_header_signatures_stay_in_exact_sync_with_rust_exports() {
        fn normalize_rust_ty(raw: &str) -> String {
            let t = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            match t.as_str() {
                "" | "()" => "void".into(),
                "*mut c_char" => "char*".into(),
                "*const c_char" => "const char*".into(),
                "usize" => "size_t".into(),
                "u64" => "uint64_t".into(),
                "i32" => "int32_t".into(),
                "f32" => "float".into(),
                "f64" => "double".into(),
                s if s.starts_with("*const ") => {
                    format!("const {}*", s.trim_start_matches("*const "))
                }
                s if s.starts_with("*mut ") => format!("{}*", s.trim_start_matches("*mut ")),
                other => other.to_string(),
            }
        }

        fn normalize_c_ty(raw: &str) -> String {
            let mut s = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            s = s.replace(" *", "*").replace("* ", "*");
            s
        }

        let src = include_str!("lib.rs");
        let header = include_str!("../include/photon_ffi.h");

        // Parse full Rust `extern "C" fn` signatures (name -> (ret_ty, Vec<param_ty>))
        let mut rust_sigs: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
        let mut cursor = 0usize;
        while let Some(rel) = src[cursor..].find("extern \"C\" fn ") {
            let start = cursor + rel + "extern \"C\" fn ".len();
            let rest = &src[start..];
            let open = rest.find('(').unwrap();
            let name = rest[..open].trim().to_string();
            let close = rest.find(')').unwrap();
            let params_str = rest[open + 1..close].trim();
            let after_close = &rest[close + 1..];
            let brace = after_close.find('{').unwrap();
            let ret_part = after_close[..brace].trim();
            let ret_ty = if let Some(r) = ret_part.strip_prefix("->") {
                normalize_rust_ty(r)
            } else {
                "void".to_string()
            };
            let params: Vec<String> = if params_str.is_empty() {
                Vec::new()
            } else {
                params_str
                    .split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        let (_, ty) = p.split_once(':').expect("param has ': type'");
                        normalize_rust_ty(ty)
                    })
                    .collect()
            };
            if name.starts_with("photon_") {
                rust_sigs.insert(name, (ret_ty, params));
            }
            cursor = start + close + 1;
        }

        // Strip C block comments and parse full C declarations from `include/photon_ffi.h`
        let mut stripped = String::new();
        let mut bytes = header.as_bytes();
        while !bytes.is_empty() {
            if bytes.starts_with(b"/*") {
                if let Some(end) = bytes.windows(2).position(|w| w == b"*/") {
                    bytes = &bytes[end + 2..];
                } else {
                    break;
                }
            } else {
                stripped.push(bytes[0] as char);
                bytes = &bytes[1..];
            }
        }
        let body: String = stripped
            .lines()
            .map(str::trim)
            .filter(|l| {
                !l.is_empty()
                    && !l.starts_with('#')
                    && !l.starts_with("typedef ")
                    && *l != "extern \"C\" {"
                    && *l != "}"
            })
            .collect::<Vec<_>>()
            .join(" ");

        let mut c_sigs: BTreeMap<String, (String, Vec<String>)> = BTreeMap::new();
        for stmt in body.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let open = stmt.find('(').unwrap();
            let close = stmt.rfind(')').unwrap();
            let before = stmt[..open].trim();
            let params_str = stmt[open + 1..close].trim();

            let fn_pos = before
                .rfind("photon_")
                .expect("C declaration starts with photon_");
            let ret_ty = normalize_c_ty(before[..fn_pos].trim());
            let name = before[fn_pos..].trim().to_string();

            let params: Vec<String> = if params_str.is_empty() || params_str == "void" {
                Vec::new()
            } else {
                params_str
                    .split(',')
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        // Drop trailing identifier name (after last space or '*')
                        let split_at = p
                            .rfind(|c: char| c.is_whitespace() || c == '*')
                            .expect("C parameter has type and name");
                        let ty_part = if p.as_bytes()[split_at] == b'*' {
                            &p[..=split_at]
                        } else {
                            &p[..split_at]
                        };
                        normalize_c_ty(ty_part)
                    })
                    .collect()
            };
            c_sigs.insert(name, (ret_ty, params));
        }

        assert_eq!(
            rust_sigs, c_sigs,
            "Mismatch in function names, return types, parameter types, or const qualifiers between Rust exports and include/photon_ffi.h!"
        );
        assert!(
            rust_sigs.len() >= 44,
            "expected >= 44 exported ABI functions, got {}",
            rust_sigs.len()
        );
    }
}
