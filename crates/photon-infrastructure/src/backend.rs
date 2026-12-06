use photon_domain::{ComputeBackendPort, ports::BackendDescriptor};

/// Pure-Rust CPU reference compute backend adapter.
///
/// Serves as the baseline deterministic reference implementation for verifying
/// mathematical equivalence against future GPU/CUDA/SIMD backends.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuReferenceBackend;

impl CpuReferenceBackend {
    pub fn new() -> Self {
        Self
    }
}

impl ComputeBackendPort for CpuReferenceBackend {
    fn descriptor(&self) -> BackendDescriptor {
        BackendDescriptor {
            name: "cpu-reference".into(),
            device: "cpu".into(),
            supports_gpu: false,
        }
    }
}
