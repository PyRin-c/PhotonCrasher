//! Domain layer for PhotonCrasher.
//!
//! Defines pure domain concepts for:
//! - PHOTON (*Parallel Hierarchical Operation for TOp-down Networks*, arXiv:2512.20687v2)
//! - Vanilla Transformer (LLaMA) and Block Transformer baselines (Paper Tables 1, 4–12)
//! - Phase 2 extension ports for dynamic chunking, alternative chunkers/converters,
//!   pluggable sequence backbones/states, custom recursive losses, and latent updaters.

pub mod config;
pub mod error;
pub mod ports;
pub mod types;

pub use config::{
    BlockTransformerConfig, ChunkerKind, GenerationMode, HierarchyLevelConfig, ParameterBreakdown,
    PhotonConfig, VanillaConfig,
};
pub use error::{DomainError, DomainResult};
pub use ports::{
    BackendDescriptor, BoundaryPolicyPort, CausalLmPort, ComputeBackendPort, ContextChunkerPort,
    ContextConverterPort, ContextDecoderPort, ContextEncoderPort, FixedChunkPolicy,
    HierarchicalLmPort, KvCacheComplexity, LatentUpdateContext, LatentUpdaterPort,
    RecursiveLossPort, SequenceBackbonePort, StreamState, TokenDatasetPort, TokenizerPort,
    TrainableLmPort,
};
pub use types::{
    AdamWConfig, BenchmarkRegime, BoundaryPolicyDescriptor, ChunkPartition, ChunkRange, DTypeSpec,
    DeviceSpec, EvaluationReport, GenerationResult, LossBreakdown, ModelArchitectureKind,
    RecursiveLossKind, RecursiveLossReduction, SamplingConfig, TextGenerationResult,
    TpmBenchmarkConfig, TpmBenchmarkReport, TrainingDecodeMode, TrainingRunReport,
};
