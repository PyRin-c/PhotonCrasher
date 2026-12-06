use photon_domain::{
    ComputeBackendPort, DomainResult, KvCacheComplexity, PhotonConfig, ports::BackendDescriptor,
};
use serde::{Deserialize, Serialize};

/// Diagnostic report summarizing a PHOTON hierarchy for a target sequence length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchitectureReport {
    pub num_levels: usize,
    pub meta_context_length: usize,
    pub level_unit_counts: Vec<usize>,
    pub kv_cache_complexity: KvCacheComplexity,
    pub backend: BackendDescriptor,
}

/// Use case that validates a `PhotonConfig` and computes its hierarchical geometry
/// and theoretical HierGen/RecGen KV-cache footprints.
pub struct InspectArchitectureUseCase<'a, B: ComputeBackendPort> {
    backend: &'a B,
}

impl<'a, B: ComputeBackendPort> InspectArchitectureUseCase<'a, B> {
    pub fn new(backend: &'a B) -> Self {
        Self { backend }
    }

    pub fn execute(
        &self,
        config: &PhotonConfig,
        seq_len: usize,
    ) -> DomainResult<ArchitectureReport> {
        let meta_context_length = config.meta_context_length()?;
        let level_unit_counts = config.level_unit_counts(seq_len)?;

        // Global encoder levels are M_1 .. M_L (skipping token level M_0).
        let hiergen_global_units: usize = level_unit_counts.iter().skip(1).sum();
        let recgen_global_units = *level_unit_counts.last().unwrap_or(&0);
        let local_window_spans = config
            .levels
            .iter()
            .map(|l| l.local_attention_span())
            .collect();

        Ok(ArchitectureReport {
            num_levels: config.num_levels(),
            meta_context_length,
            level_unit_counts,
            kv_cache_complexity: KvCacheComplexity {
                hiergen_global_units,
                recgen_global_units,
                local_window_spans,
            },
            backend: self.backend.descriptor(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StubBackend;

    impl ComputeBackendPort for StubBackend {
        fn descriptor(&self) -> BackendDescriptor {
            BackendDescriptor {
                name: "stub".into(),
                device: "cpu".into(),
                supports_gpu: false,
            }
        }
    }

    #[test]
    fn computes_hiergen_and_recgen_kv_complexity() {
        let backend = StubBackend;
        let usecase = InspectArchitectureUseCase::new(&backend);
        let config = PhotonConfig::photon_600m();

        let report = usecase.execute(&config, 2048).unwrap();
        assert_eq!(report.num_levels, 2);
        assert_eq!(report.meta_context_length, 16);
        assert_eq!(report.level_unit_counts, vec![2048, 512, 128]);
        // HierGen keeps M_1 + M_2 = 512 + 128 = 640 global units.
        assert_eq!(report.kv_cache_complexity.hiergen_global_units, 640);
        // RecGen keeps only M_2 = 128 global units.
        assert_eq!(report.kv_cache_complexity.recgen_global_units, 128);
        // Each level has R_l = 2, C_l = 4 => local attention span = 6.
        assert_eq!(report.kv_cache_complexity.local_window_spans, vec![6, 6]);
    }
}
