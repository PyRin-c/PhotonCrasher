//! Infrastructure layer for PhotonCrasher.
//!
//! Implements concrete compute backends (`Candle` CPU/CUDA), shared LLaMA blocks,
//! hierarchy components, Vanilla / Block / PHOTON models, deterministic sampling,
//! and `safetensors` I/O behind `photon-domain` ports.

pub mod backend;
pub mod candle_backend;
pub mod dataset;
pub mod tokenizer;

pub use backend::CpuReferenceBackend;
pub use candle_backend::block_transformer::CandleBlockTransformerModel;
pub use candle_backend::device::CandleBackend;
pub use candle_backend::hierarchy::{
    CandleContextChunker, CandleContextConverter, CandleRecursiveLoss, StandardLatentUpdater,
};
pub use candle_backend::llama::{LlamaBlockConfig, LlamaKvCache, LlamaStack};
pub use candle_backend::photon::{CandlePhotonModel, LatentConsistencySummary};
pub use candle_backend::sampling::sample_next_token;
pub use candle_backend::vanilla::CandleVanillaModel;
pub use dataset::ChunkedTokenDataset;
pub use tokenizer::{ByteTokenizer, HfTokenizer};
