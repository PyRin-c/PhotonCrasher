//! Lightweight CPU-only end-to-end integration tests combining:
//! TokenizerPort + TokenDatasetPort + TrainLoopUseCase + EvaluatePerplexityUseCase
//! + GenerateTextUseCase + BenchmarkTpmUseCase across Vanilla / Block / PHOTON.

use photon_application::{
    BenchmarkTpmUseCase, EvaluatePerplexityUseCase, GenerateTextUseCase, TrainLoopUseCase,
};
use photon_domain::{
    AdamWConfig, BlockTransformerConfig, DTypeSpec, DeviceSpec, GenerationMode, PhotonConfig,
    SamplingConfig, TokenDatasetPort, TpmBenchmarkConfig, VanillaConfig,
};
use photon_infrastructure::{
    ByteTokenizer, CandleBlockTransformerModel, CandlePhotonModel, CandleVanillaModel,
    ChunkedTokenDataset,
};

#[test]
fn end_to_end_text_train_eval_ppl_and_generate_on_photon_tiny() {
    let tok = ByteTokenizer::new();
    // 64 bytes -> 4 sequences of len 16 (divisible by meta_context_len = 4), batch_size = 2 -> 2 batches
    let corpus = "PHOTON: vertical context scanning! PHOTON: vertical context scan";
    assert_eq!(corpus.len(), 64);

    let mut train_ds = ChunkedTokenDataset::from_text(&tok, corpus, 16, 2).unwrap();
    let mut eval_ds = ChunkedTokenDataset::from_text(&tok, corpus, 16, 2).unwrap();

    let mut model =
        CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 42).unwrap();

    let before = EvaluatePerplexityUseCase::execute_dataset(&model, &mut eval_ds, None).unwrap();
    assert_eq!(before.num_batches, 2);
    assert!(before.perplexity.is_finite() && before.perplexity > 1.0);

    let opt = AdamWConfig {
        learning_rate: 3e-3,
        ..AdamWConfig::default()
    };
    let train_report = TrainLoopUseCase::execute(&mut model, &mut train_ds, &opt, 8).unwrap();
    assert_eq!(train_report.steps_executed, 8);

    eval_ds.reset();
    let after = EvaluatePerplexityUseCase::execute_dataset(&model, &mut eval_ds, None).unwrap();
    assert!(
        after.perplexity < before.perplexity * 0.75,
        "expected perplexity to drop after training: before={}, after={}",
        before.perplexity,
        after.perplexity
    );

    let text_gen =
        GenerateTextUseCase::execute(&model, &tok, "PHOTON: ", 6, &SamplingConfig::greedy())
            .unwrap();
    assert_eq!(text_gen.generated_tokens.len(), 6);
    assert_eq!(text_gen.prompt_text, "PHOTON: ");
}

#[test]
fn tpm_benchmark_reports_valid_metrics_and_recgen_kv_savings_on_cpu_tiny() {
    let bench_cfg = TpmBenchmarkConfig::custom(16, 8, 0, 1, 42);

    let vanilla =
        CandleVanillaModel::new(VanillaConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 7).unwrap();
    let block = CandleBlockTransformerModel::new(
        BlockTransformerConfig::tiny(),
        DTypeSpec::F32,
        DeviceSpec::Cpu,
        7,
    )
    .unwrap();
    let photon =
        CandlePhotonModel::new(PhotonConfig::tiny(), DTypeSpec::F32, DeviceSpec::Cpu, 7).unwrap();

    let rep_vanilla = BenchmarkTpmUseCase::execute(&vanilla, &bench_cfg).unwrap();
    let rep_block = BenchmarkTpmUseCase::execute(&block, &bench_cfg).unwrap();
    let rep_hier =
        BenchmarkTpmUseCase::execute_hierarchical(&photon, &bench_cfg, GenerationMode::HierGen)
            .unwrap();
    let rep_rec =
        BenchmarkTpmUseCase::execute_hierarchical(&photon, &bench_cfg, GenerationMode::RecGen)
            .unwrap();

    for rep in [&rep_vanilla, &rep_block, &rep_hier, &rep_rec] {
        assert!(rep.elapsed_seconds > 0.0);
        assert!(rep.k_tokens_per_second > 0.0);
        assert!(rep.kv_memory_bytes > 0);
        assert!(rep.kv_memory_gib > 0.0);
        assert!(rep.tpm_k_tok_per_s_per_gib.is_finite() && rep.tpm_k_tok_per_s_per_gib > 0.0);
    }

    assert_eq!(rep_hier.generation_mode, Some(GenerationMode::HierGen));
    assert_eq!(rep_rec.generation_mode, Some(GenerationMode::RecGen));
    assert!(
        rep_rec.kv_memory_bytes < rep_hier.kv_memory_bytes,
        "RecGen KV ({}) must be strictly smaller than HierGen KV ({})",
        rep_rec.kv_memory_bytes,
        rep_hier.kv_memory_bytes
    );
}
