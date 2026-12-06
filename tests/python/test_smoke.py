import json
from pathlib import Path

import photon_crasher
import pytest
from photon_crasher import PhotonConfig, VanillaConfig, VanillaModel, inspect_architecture


def test_version_exposed() -> None:
    assert photon_crasher.__version__ == "0.1.0"


def test_photon_600m_architecture_report() -> None:
    cfg = PhotonConfig.photon_600m()
    assert cfg.vocab_size == 32_000
    assert cfg.num_levels == 2
    assert cfg.recursive_loss_weight == 0.0
    assert cfg.meta_context_length() == 16
    assert cfg.level_unit_counts(2048) == [2048, 512, 128]

    ablation = PhotonConfig.photon_600m_ablation()
    assert abs(ablation.recursive_loss_weight - 0.3) < 1e-12

    # Factory-only configs disallow direct no-arg construction (L3).
    with pytest.raises(TypeError):
        PhotonConfig()  # type: ignore[call-arg]

    report = inspect_architecture(cfg, 2048)
    assert report.num_levels == 2
    assert report.meta_context_length == 16
    assert report.level_unit_counts == [2048, 512, 128]
    assert report.hiergen_global_units == 640
    assert report.recgen_global_units == 128
    assert report.local_window_spans == [6, 6]
    assert report.backend_name == "candle"
    assert report.backend_device == "cpu"

    parsed = json.loads(report.to_json())
    assert parsed["meta_context_length"] == 16


def test_config_json_roundtrip() -> None:
    cfg = PhotonConfig.tiny()
    restored = PhotonConfig.from_json(cfg.to_json())
    assert restored.vocab_size == cfg.vocab_size
    assert restored.meta_context_length() == 4


def test_invalid_sequence_length_raises_value_error() -> None:
    cfg = PhotonConfig.photon_600m()
    with pytest.raises(ValueError, match="divisible"):
        inspect_architecture(cfg, 100)


def test_vanilla_train_generate_inspect_and_checkpoint(tmp_path: Path) -> None:
    cfg = VanillaConfig.tiny()
    model = VanillaModel(cfg, dtype="f32", device="cpu", seed=123)
    assert model.parameter_count > 0

    batch = [[1, 2, 3, 4, 1, 2, 3, 4]]
    initial = model.eval_loss(batch)
    for _ in range(10):
        model.train_step(batch, learning_rate=3e-3)
    final = model.eval_loss(batch)
    assert final.total_loss < initial.total_loss * 0.7

    hidden = model.inspect_hidden_states([1, 2, 3, 4])
    assert len(hidden) == 4 * cfg.hidden_dim

    gen = model.generate([1, 2, 3, 4], max_new_tokens=5, temperature=0.0, seed=123)
    assert len(gen.generated_tokens) == 5
    assert gen.state_memory_bytes > 0

    ckpt_dir = tmp_path / "vanilla_ckpt"
    model.save_checkpoint(str(ckpt_dir))
    restored = VanillaModel.from_checkpoint(str(ckpt_dir), dtype="f32", device="cpu")
    gen_restored = restored.generate([1, 2, 3, 4], max_new_tokens=5, temperature=0.0, seed=123)
    gen_short = restored.generate([1, 2, 3, 4], max_new_tokens=2, temperature=0.0, seed=123)
    assert gen_restored.generated_tokens == gen.generated_tokens
    assert gen_restored.state_memory_bytes == gen.state_memory_bytes
    assert 0 < gen_restored.prefill_peak_state_bytes < gen_restored.state_memory_bytes
    assert gen_restored.prefill_peak_state_bytes == gen_short.prefill_peak_state_bytes
    assert gen_restored.resident_model_bytes > 0
    assert gen_restored.decode_required_model_bytes == gen_restored.resident_model_bytes

    # H7: F32 checkpoint loads cleanly into BF16 inference model, while BF16 train_step is rejected.
    bf16 = VanillaModel.from_checkpoint(str(ckpt_dir), dtype="bf16", device="cpu")
    gen_bf16 = bf16.generate([1, 2, 3, 4], max_new_tokens=4, temperature=0.0, seed=123)
    assert len(gen_bf16.generated_tokens) == 4
    with pytest.raises(ValueError, match="F32"):
        bf16.train_step(batch, learning_rate=1e-3)
