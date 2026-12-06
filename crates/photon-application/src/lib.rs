//! Application layer (Use Cases) for PhotonCrasher.
//!
//! Coordinates domain rules and ports without depending on concrete compute
//! backends (Candle/CUDA) or delivery adapters (CLI, PyO3, C-ABI).

pub mod usecases;

pub use usecases::benchmark::BenchmarkTpmUseCase;
pub use usecases::evaluation::{EvaluatePerplexityUseCase, TrainLoopUseCase};
pub use usecases::inspect_architecture::{ArchitectureReport, InspectArchitectureUseCase};
pub use usecases::language_model::{
    CheckpointUseCase, EvalLossUseCase, GenerateHierarchicalUseCase, GenerateTextUseCase,
    GenerateUseCase, TrainStepUseCase,
};
