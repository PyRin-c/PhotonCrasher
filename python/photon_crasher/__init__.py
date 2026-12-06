"""PhotonCrasher: Clean-architecture Rust implementation of PHOTON exposed via PyO3."""

from photon_crasher._photon_crasher import (
    ArchitectureReport,
    BlockTransformerConfig,
    BlockTransformerModel,
    ByteTokenizer,
    EvaluationReport,
    GenerationResult,
    HfTokenizer,
    LatentConsistencySummary,
    LossBreakdown,
    PhotonConfig,
    PhotonModel,
    TpmBenchmarkConfig,
    TpmBenchmarkReport,
    VanillaConfig,
    VanillaModel,
    inspect_architecture,
    version,
)

__all__ = [
    "ArchitectureReport",
    "BlockTransformerConfig",
    "BlockTransformerModel",
    "ByteTokenizer",
    "EvaluationReport",
    "GenerationResult",
    "HfTokenizer",
    "LatentConsistencySummary",
    "LossBreakdown",
    "PhotonConfig",
    "PhotonModel",
    "TpmBenchmarkConfig",
    "TpmBenchmarkReport",
    "VanillaConfig",
    "VanillaModel",
    "inspect_architecture",
    "version",
]

__version__ = version()
