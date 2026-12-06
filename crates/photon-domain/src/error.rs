use thiserror::Error;

/// Domain-level errors enforcing architectural and runtime invariants.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum DomainError {
    #[error("hierarchy must contain at least one level")]
    EmptyHierarchy,

    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter { name: &'static str, reason: String },

    #[error(
        "sequence length {seq_len} must be positive and divisible by meta-context length C_<=L={meta_context_len}"
    )]
    SequenceLengthNotDivisible {
        seq_len: usize,
        meta_context_len: usize,
    },

    #[error("dimension mismatch at level {level}: expected {expected}, got {actual}")]
    DimensionMismatch {
        level: usize,
        expected: usize,
        actual: usize,
    },

    #[error("invalid chunk partition: {0}")]
    InvalidChunkPartition(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("checkpoint error: {0}")]
    Checkpoint(String),

    #[error("backend error: {0}")]
    Backend(String),
}

pub type DomainResult<T> = Result<T, DomainError>;
