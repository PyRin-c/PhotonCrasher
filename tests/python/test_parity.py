"""Cross-language parity tests verifying identical results across:
1. Python (PyO3 + maturin)
2. Native Rust CLI (`photon-cli`)
3. C-ABI shared library (`photon_ffi.dll` / `libphoton_ffi.so` via `ctypes`)

Covers all three architectures (Vanilla Transformer, Block Transformer, PHOTON HierGen & RecGen)
using lightweight CPU-only tiny models.
"""

import ctypes
import json
import subprocess
import sys
from pathlib import Path

from photon_crasher import (
    BlockTransformerConfig,
    BlockTransformerModel,
    ByteTokenizer,
    HfTokenizer,
    PhotonConfig,
    PhotonModel,
    TpmBenchmarkConfig,
    VanillaConfig,
    VanillaModel,
    inspect_architecture,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_DEBUG = REPO_ROOT / "target" / "debug"


def _cli_path() -> Path:
    suffix = ".exe" if sys.platform == "win32" else ""
    path = TARGET_DEBUG / f"photon-cli{suffix}"
    assert path.exists(), f"missing built Rust CLI binary at {path}"
    return path


def _ffi_lib_path() -> Path:
    if sys.platform == "win32":
        name = "photon_ffi.dll"
    elif sys.platform == "darwin":
        name = "libphoton_ffi.dylib"
    else:
        name = "libphoton_ffi.so"
    path = TARGET_DEBUG / name
    assert path.exists(), f"missing built C-ABI shared library at {path}"
    return path


def _load_ffi() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_ffi_lib_path()))

    lib.photon_string_free.argtypes = [ctypes.c_void_p]
    lib.photon_string_free.restype = None

    lib.photon_last_error.argtypes = []
    lib.photon_last_error.restype = ctypes.c_void_p

    lib.photon_inspect_architecture_json.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.photon_inspect_architecture_json.restype = ctypes.c_void_p

    # Vanilla Transformer
    lib.photon_vanilla_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.photon_vanilla_create.restype = ctypes.c_void_p
    lib.photon_vanilla_from_checkpoint.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.photon_vanilla_from_checkpoint.restype = ctypes.c_void_p
    lib.photon_vanilla_free.argtypes = [ctypes.c_void_p]
    lib.photon_vanilla_free.restype = None
    lib.photon_vanilla_param_count.argtypes = [ctypes.c_void_p]
    lib.photon_vanilla_param_count.restype = ctypes.c_size_t
    lib.photon_vanilla_eval_loss_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.photon_vanilla_eval_loss_json.restype = ctypes.c_void_p
    lib.photon_vanilla_train_step_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.photon_vanilla_train_step_json.restype = ctypes.c_void_p
    lib.photon_vanilla_generate_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.photon_vanilla_generate_json.restype = ctypes.c_void_p

    # Block Transformer
    lib.photon_block_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.photon_block_create.restype = ctypes.c_void_p
    lib.photon_block_from_checkpoint.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.photon_block_from_checkpoint.restype = ctypes.c_void_p
    lib.photon_block_free.argtypes = [ctypes.c_void_p]
    lib.photon_block_free.restype = None
    lib.photon_block_param_count.argtypes = [ctypes.c_void_p]
    lib.photon_block_param_count.restype = ctypes.c_size_t
    lib.photon_block_eval_loss_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.photon_block_eval_loss_json.restype = ctypes.c_void_p
    lib.photon_block_train_step_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.photon_block_train_step_json.restype = ctypes.c_void_p
    lib.photon_block_generate_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.photon_block_generate_json.restype = ctypes.c_void_p

    # PHOTON Model
    lib.photon_model_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.photon_model_create.restype = ctypes.c_void_p
    lib.photon_model_from_checkpoint.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.photon_model_from_checkpoint.restype = ctypes.c_void_p
    lib.photon_model_free.argtypes = [ctypes.c_void_p]
    lib.photon_model_free.restype = None
    lib.photon_model_param_count.argtypes = [ctypes.c_void_p]
    lib.photon_model_param_count.restype = ctypes.c_size_t
    lib.photon_model_eval_loss_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.photon_model_eval_loss_json.restype = ctypes.c_void_p
    lib.photon_model_train_step_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.photon_model_train_step_json.restype = ctypes.c_void_p
    lib.photon_model_generate_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_float,
        ctypes.c_uint64,
    ]
    lib.photon_model_generate_json.restype = ctypes.c_void_p
    lib.photon_model_generate_with_sampling_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.photon_model_generate_with_sampling_json.restype = ctypes.c_void_p
    lib.photon_model_inspect_latents_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.photon_model_inspect_latents_json.restype = ctypes.c_void_p

    # Tokenizer, PPL, and TPM benchmarks
    lib.photon_byte_tokenizer_encode_json.argtypes = [ctypes.c_char_p]
    lib.photon_byte_tokenizer_encode_json.restype = ctypes.c_void_p
    lib.photon_byte_tokenizer_decode.argtypes = [ctypes.c_char_p]
    lib.photon_byte_tokenizer_decode.restype = ctypes.c_void_p
    lib.photon_byte_tokenizer_decode_json.argtypes = [ctypes.c_char_p]
    lib.photon_byte_tokenizer_decode_json.restype = ctypes.c_void_p
    lib.photon_model_eval_ppl_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.photon_model_eval_ppl_json.restype = ctypes.c_void_p
    lib.photon_model_benchmark_tpm_json.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    lib.photon_model_benchmark_tpm_json.restype = ctypes.c_void_p

    return lib


def _consume_c_json(lib: ctypes.CDLL, ptr: int) -> dict:
    assert ptr, "C-ABI returned NULL pointer"
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        assert raw is not None
        return json.loads(raw.decode("utf-8"))
    finally:
        lib.photon_string_free(ptr)


def test_inspect_architecture_three_way_parity() -> None:
    cfg = PhotonConfig.photon_600m()
    py_report = json.loads(inspect_architecture(cfg, 2048).to_json())

    cli_out = subprocess.check_output(
        [str(_cli_path()), "inspect", "--preset", "600m", "--seq-len", "2048"],
        text=True,
    )
    cli_report = json.loads(cli_out)

    lib = _load_ffi()
    ffi_ptr = lib.photon_inspect_architecture_json(cfg.to_json().encode("utf-8"), 2048)
    ffi_report = _consume_c_json(lib, ffi_ptr)

    assert py_report == cli_report == ffi_report


def test_vanilla_train_generate_and_checkpoint_three_way_parity(tmp_path: Path) -> None:
    seed = 42
    steps = 4
    lr = 3e-3
    train_seq = [1, 2, 3, 4, 1, 2, 3, 4]
    batch = [train_seq]
    prompt = [1, 2, 3, 4]
    max_new_tokens = 5

    cfg = VanillaConfig.tiny()
    py_model = VanillaModel(cfg, dtype="f32", device="cpu", seed=seed)
    py_initial = py_model.eval_loss(batch).total_loss
    for _ in range(steps):
        py_model.train_step(batch, learning_rate=lr, weight_decay=0.01)
    py_final = py_model.eval_loss(batch).total_loss
    py_gen = py_model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0, seed=seed)

    ckpt_dir = tmp_path / "vanilla_ckpt"
    py_model.save_checkpoint(str(ckpt_dir))

    cli_report = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "vanilla-run",
                "--preset",
                "tiny",
                "--seed",
                str(seed),
                "--steps",
                str(steps),
                "--lr",
                str(lr),
                "--train-tokens",
                ",".join(map(str, train_seq)),
                "--prompt-tokens",
                ",".join(map(str, prompt)),
                "--max-new-tokens",
                str(max_new_tokens),
            ],
            text=True,
        )
    )

    lib = _load_ffi()
    handle = lib.photon_vanilla_create(cfg.to_json().encode("utf-8"), b"f32", b"cpu", seed)
    assert handle
    try:
        ffi_param_count = lib.photon_vanilla_param_count(handle)
        batch_bytes = json.dumps(batch).encode("utf-8")
        prompt_bytes = json.dumps(prompt).encode("utf-8")
        ffi_initial = _consume_c_json(lib, lib.photon_vanilla_eval_loss_json(handle, batch_bytes))[
            "total_loss"
        ]
        for _ in range(steps):
            _consume_c_json(
                lib, lib.photon_vanilla_train_step_json(handle, batch_bytes, lr, 0.01)
            )
        ffi_final = _consume_c_json(lib, lib.photon_vanilla_eval_loss_json(handle, batch_bytes))[
            "total_loss"
        ]
        ffi_gen = _consume_c_json(
            lib, lib.photon_vanilla_generate_json(handle, prompt_bytes, max_new_tokens, 0.0, seed)
        )
    finally:
        lib.photon_vanilla_free(handle)

    assert py_model.parameter_count == cli_report["parameter_count"] == ffi_param_count
    assert abs(py_initial - cli_report["initial_loss"]) < 1e-6
    assert abs(py_initial - ffi_initial) < 1e-6
    assert abs(py_final - cli_report["final_loss"]) < 1e-6
    assert abs(py_final - ffi_final) < 1e-6
    assert py_gen.generated_tokens == cli_report["generated_tokens"] == ffi_gen["generated_tokens"]
    assert (
        py_gen.state_memory_bytes
        == cli_report["state_memory_bytes"]
        == ffi_gen["state_memory_bytes"]
    )

    loaded = lib.photon_vanilla_from_checkpoint(str(ckpt_dir).encode("utf-8"), b"f32", b"cpu")
    assert loaded
    try:
        loaded_gen = _consume_c_json(
            lib,
            lib.photon_vanilla_generate_json(
                loaded, json.dumps(prompt).encode("utf-8"), max_new_tokens, 0.0, seed
            ),
        )
        assert loaded_gen["generated_tokens"] == py_gen.generated_tokens
    finally:
        lib.photon_vanilla_free(loaded)


def test_block_transformer_three_way_parity(tmp_path: Path) -> None:
    seed = 77
    steps = 3
    lr = 3e-3
    train_seq = [1, 2, 3, 4, 5, 6, 7, 8]
    batch = [train_seq]
    prompt = [1, 2, 3, 4, 5]
    max_new_tokens = 5

    cfg = BlockTransformerConfig.tiny()
    py_model = BlockTransformerModel(cfg, dtype="f32", device="cpu", seed=seed)
    py_initial = py_model.eval_loss(batch).total_loss
    for _ in range(steps):
        py_model.train_step(batch, learning_rate=lr, weight_decay=0.01)
    py_final = py_model.eval_loss(batch).total_loss
    py_gen = py_model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0, seed=seed)

    ckpt_dir = tmp_path / "block_ckpt"
    py_model.save_checkpoint(str(ckpt_dir))

    cli_report = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "block-run",
                "--preset",
                "tiny",
                "--seed",
                str(seed),
                "--steps",
                str(steps),
                "--lr",
                str(lr),
                "--train-tokens",
                ",".join(map(str, train_seq)),
                "--prompt-tokens",
                ",".join(map(str, prompt)),
                "--max-new-tokens",
                str(max_new_tokens),
            ],
            text=True,
        )
    )

    lib = _load_ffi()
    handle = lib.photon_block_create(cfg.to_json().encode("utf-8"), b"f32", b"cpu", seed)
    assert handle
    try:
        ffi_param_count = lib.photon_block_param_count(handle)
        batch_bytes = json.dumps(batch).encode("utf-8")
        prompt_bytes = json.dumps(prompt).encode("utf-8")
        ffi_initial = _consume_c_json(lib, lib.photon_block_eval_loss_json(handle, batch_bytes))[
            "total_loss"
        ]
        for _ in range(steps):
            _consume_c_json(lib, lib.photon_block_train_step_json(handle, batch_bytes, lr, 0.01))
        ffi_final = _consume_c_json(lib, lib.photon_block_eval_loss_json(handle, batch_bytes))[
            "total_loss"
        ]
        ffi_gen = _consume_c_json(
            lib, lib.photon_block_generate_json(handle, prompt_bytes, max_new_tokens, 0.0, seed)
        )
    finally:
        lib.photon_block_free(handle)

    assert py_model.parameter_count == cli_report["parameter_count"] == ffi_param_count
    assert abs(py_initial - cli_report["initial_loss"]) < 1e-6
    assert abs(py_initial - ffi_initial) < 1e-6
    assert abs(py_final - cli_report["final_loss"]) < 1e-6
    assert abs(py_final - ffi_final) < 1e-6
    assert py_gen.generated_tokens == cli_report["generated_tokens"] == ffi_gen["generated_tokens"]
    assert (
        py_gen.state_memory_bytes
        == cli_report["state_memory_bytes"]
        == ffi_gen["state_memory_bytes"]
    )

    loaded = lib.photon_block_from_checkpoint(str(ckpt_dir).encode("utf-8"), b"f32", b"cpu")
    assert loaded
    try:
        loaded_gen = _consume_c_json(
            lib,
            lib.photon_block_generate_json(
                loaded, json.dumps(prompt).encode("utf-8"), max_new_tokens, 0.0, seed
            ),
        )
        assert loaded_gen["generated_tokens"] == py_gen.generated_tokens
    finally:
        lib.photon_block_free(loaded)


def test_photon_hiergen_and_recgen_three_way_parity(tmp_path: Path) -> None:
    seed = 99
    steps = 3
    lr = 3e-3
    train_seq = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]
    batch = [train_seq]
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    max_new_tokens = 6

    cfg = PhotonConfig.tiny().with_training_options(
        recursive_loss_weight=0.3,
        training_decode_mode="rollout",
    )
    py_model = PhotonModel(cfg, dtype="f32", device="cpu", seed=seed)
    py_initial = py_model.eval_loss(batch).total_loss
    for _ in range(steps):
        py_model.train_step(batch, learning_rate=lr, weight_decay=0.01)
    py_final = py_model.eval_loss(batch)
    py_rec = py_model.generate(
        prompt, max_new_tokens=max_new_tokens, mode="recgen", temperature=0.0, seed=seed
    )
    py_hier = py_model.generate(
        prompt, max_new_tokens=max_new_tokens, mode="hiergen", temperature=0.0, seed=seed
    )
    py_latents = json.loads(py_model.inspect_latent_consistency(train_seq).to_json())

    assert py_rec.state_memory_bytes < py_hier.state_memory_bytes
    assert py_rec.generated_tokens[:4] == py_hier.generated_tokens[:4]

    ckpt_dir = tmp_path / "photon_ckpt"
    py_model.save_checkpoint(str(ckpt_dir))

    cli_rec = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "photon-run",
                "--preset",
                "tiny",
                "--mode",
                "recgen",
                "--train-mode",
                "rollout",
                "--alpha",
                "0.3",
                "--seed",
                str(seed),
                "--steps",
                str(steps),
                "--lr",
                str(lr),
                "--train-tokens",
                ",".join(map(str, train_seq)),
                "--prompt-tokens",
                ",".join(map(str, prompt)),
                "--max-new-tokens",
                str(max_new_tokens),
            ],
            text=True,
        )
    )

    lib = _load_ffi()
    handle = lib.photon_model_create(cfg.to_json().encode("utf-8"), b"f32", b"cpu", seed)
    assert handle
    try:
        ffi_param_count = lib.photon_model_param_count(handle)
        batch_bytes = json.dumps(batch).encode("utf-8")
        prompt_bytes = json.dumps(prompt).encode("utf-8")
        ffi_initial = _consume_c_json(lib, lib.photon_model_eval_loss_json(handle, batch_bytes))[
            "total_loss"
        ]
        for _ in range(steps):
            _consume_c_json(lib, lib.photon_model_train_step_json(handle, batch_bytes, lr, 0.01))
        ffi_final = _consume_c_json(lib, lib.photon_model_eval_loss_json(handle, batch_bytes))
        ffi_rec = _consume_c_json(
            lib,
            lib.photon_model_generate_json(
                handle, prompt_bytes, max_new_tokens, b"recgen", 0.0, seed
            ),
        )
        ffi_hier = _consume_c_json(
            lib,
            lib.photon_model_generate_json(
                handle, prompt_bytes, max_new_tokens, b"hiergen", 0.0, seed
            ),
        )
        ffi_latents = _consume_c_json(
            lib,
            lib.photon_model_inspect_latents_json(handle, json.dumps(train_seq).encode("utf-8")),
        )
    finally:
        lib.photon_model_free(handle)

    assert py_model.parameter_count == cli_rec["parameter_count"] == ffi_param_count
    assert abs(py_initial - cli_rec["initial_loss"]) < 1e-6
    assert abs(py_initial - ffi_initial) < 1e-6
    assert abs(py_final.total_loss - cli_rec["final_loss"]) < 1e-6
    assert abs(py_final.total_loss - ffi_final["total_loss"]) < 1e-6
    assert py_rec.generated_tokens == cli_rec["generated_tokens"] == ffi_rec["generated_tokens"]
    assert py_hier.generated_tokens == ffi_hier["generated_tokens"]
    assert (
        py_rec.state_memory_bytes
        == cli_rec["state_memory_bytes"]
        == ffi_rec["state_memory_bytes"]
    )
    assert abs(py_latents["total_recursive_loss"] - ffi_latents["total_recursive_loss"]) < 1e-6

    # Cross-ABI safetensors checkpoint verification (saved by Python, loaded by C-ABI)
    loaded = lib.photon_model_from_checkpoint(str(ckpt_dir).encode("utf-8"), b"f32", b"cpu")
    assert loaded
    try:
        loaded_rec = _consume_c_json(
            lib,
            lib.photon_model_generate_json(
                loaded, json.dumps(prompt).encode("utf-8"), max_new_tokens, b"recgen", 0.0, seed
            ),
        )
        assert loaded_rec["generated_tokens"] == py_rec.generated_tokens
        assert loaded_rec["state_memory_bytes"] == py_rec.state_memory_bytes
    finally:
        lib.photon_model_free(loaded)


def test_tokenizer_ppl_and_tpm_three_way_parity() -> None:
    text = "PHOTON: vertical context scan!!" + "!"  # 32 bytes -> 2 sequences of len 16
    assert len(text) == 32

    # 1. Tokenizer parity across Python, Rust CLI, and C-ABI
    py_tok = ByteTokenizer()
    py_ids = py_tok.encode(text)
    assert py_tok.decode(py_ids) == text

    cli_tok = json.loads(
        subprocess.check_output(
            [str(_cli_path()), "tokenize", "--text", text],
            text=True,
        )
    )
    assert cli_tok["vocab_size"] == 256
    assert cli_tok["token_ids"] == py_ids
    assert cli_tok["decoded"] == text

    lib = _load_ffi()
    ffi_ids = _consume_c_json(lib, lib.photon_byte_tokenizer_encode_json(text.encode("utf-8")))
    assert ffi_ids == py_ids
    dec_ptr = lib.photon_byte_tokenizer_decode(json.dumps(ffi_ids).encode("utf-8"))
    assert dec_ptr
    try:
        dec_raw = ctypes.cast(dec_ptr, ctypes.c_char_p).value
        assert dec_raw is not None
        assert dec_raw.decode("utf-8") == text
    finally:
        lib.photon_string_free(dec_ptr)

    # Also verify pure-Rust HfTokenizer JSON loading from Python
    hf_json = json.dumps(
        {
            "version": "1.0",
            "truncation": None,
            "padding": None,
            "added_tokens": [],
            "normalizer": None,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": None,
            "decoder": None,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "photon": 1, "crasher": 2},
                "unk_token": "<unk>",
            },
        }
    )
    hf_tok = HfTokenizer.from_json(hf_json)
    assert hf_tok.vocab_size == 3
    assert hf_tok.encode("photon crasher") == [1, 2]
    assert hf_tok.decode([1, 2]) == "photon crasher"

    # 2. PPL evaluation parity across Python, Rust CLI, and C-ABI (CPU tiny)
    batches = [[py_ids[:16]], [py_ids[16:32]]]
    cfg = PhotonConfig.tiny()
    py_model = PhotonModel(cfg, dtype="f32", device="cpu", seed=42)
    py_ppl = py_model.evaluate_perplexity(batches)

    cli_ppl = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "eval-ppl",
                "--arch",
                "photon",
                "--preset",
                "tiny",
                "--seed",
                "42",
                "--text",
                text,
                "--seq-len",
                "16",
                "--batch-size",
                "1",
            ],
            text=True,
        )
    )

    handle = lib.photon_model_create(cfg.to_json().encode("utf-8"), b"f32", b"cpu", 42)
    assert handle
    try:
        ffi_ppl = _consume_c_json(
            lib, lib.photon_model_eval_ppl_json(handle, json.dumps(batches).encode("utf-8"))
        )

        # 3. TPM benchmark parity (kv_memory_bytes exact match + valid TPM across all 3 adapters)
        bench_cfg = TpmBenchmarkConfig.custom(
            prompt_len=16, gen_len=8, warmup_iters=0, measure_iters=1, seed=42
        )
        py_rec_tpm = py_model.benchmark_tpm(bench_cfg, mode="recgen")
        py_hier_tpm = py_model.benchmark_tpm(bench_cfg, mode="hiergen")
        ffi_rec_tpm = _consume_c_json(
            lib,
            lib.photon_model_benchmark_tpm_json(
                handle, bench_cfg.to_json().encode("utf-8"), b"recgen"
            ),
        )
    finally:
        lib.photon_model_free(handle)

    cli_rec_tpm = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "benchmark-tpm",
                "--arch",
                "photon",
                "--preset",
                "tiny",
                "--mode",
                "recgen",
                "--regime",
                "custom",
                "--prompt-len",
                "16",
                "--gen-len",
                "8",
                "--warmup",
                "0",
                "--iters",
                "1",
                "--seed",
                "42",
            ],
            text=True,
        )
    )

    assert abs(py_ppl.perplexity - cli_ppl["perplexity"]) < 1e-5
    assert abs(py_ppl.perplexity - ffi_ppl["perplexity"]) < 1e-5
    assert py_ppl.num_batches == cli_ppl["num_batches"] == ffi_ppl["num_batches"] == 2

    assert (
        py_rec_tpm.kv_memory_bytes
        == cli_rec_tpm["kv_memory_bytes"]
        == ffi_rec_tpm["kv_memory_bytes"]
    )
    assert py_rec_tpm.kv_memory_bytes < py_hier_tpm.kv_memory_bytes
    assert py_rec_tpm.resident_model_bytes == py_hier_tpm.resident_model_bytes
    assert py_rec_tpm.decode_required_model_bytes < py_hier_tpm.decode_required_model_bytes
    assert py_rec_tpm.prefill_peak_kv_bytes == py_hier_tpm.prefill_peak_kv_bytes
    assert py_rec_tpm.batch_size == cli_rec_tpm["batch_size"] == ffi_rec_tpm["batch_size"] == 1
    assert py_rec_tpm.tpm_k_tok_per_s_per_gib > 0.0
    assert cli_rec_tpm["tpm_k_tok_per_s_per_gib"] > 0.0
    assert ffi_rec_tpm["tpm_k_tok_per_s_per_gib"] > 0.0


def test_stochastic_sampling_checkpoint_ppl_bf16_and_nul_decode_three_way_parity(
    tmp_path: Path,
) -> None:
    """Verifies M5 (stochastic top-k/temperature parity), H8 (CLI eval-ppl --load-checkpoint),
    H7 (cross-ABI F32->BF16 checkpoint load), L1 (C-ABI NUL decode), and L2 (CLI conflict check)."""
    seed = 2026
    prompt = [1, 2, 3, 4, 5, 6]  # Partial prompt (len=6, B=4) exercising H1 + M1 + M5 together!
    max_new_tokens = 8
    temperature = 0.8
    top_k = 16
    sampling_seed = 777

    cfg = PhotonConfig.tiny().with_training_options(
        recursive_loss_weight=0.25,
        training_decode_mode="teacher_forced",
    )
    py_model = PhotonModel(cfg, dtype="f32", device="cpu", seed=seed)
    batch = [[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8]]
    for _ in range(3):
        py_model.train_step(batch, learning_rate=3e-3, weight_decay=0.01)

    ckpt_dir = tmp_path / "photon_stochastic_ckpt"
    py_model.save_checkpoint(str(ckpt_dir))

    # 1. M5: Exact stochastic top-k + temperature sampling parity across Python, CLI, and C-ABI!
    py_gen = py_model.generate(
        prompt,
        max_new_tokens=max_new_tokens,
        mode="recgen",
        temperature=temperature,
        top_k=top_k,
        seed=sampling_seed,
    )

    cli_gen = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "photon-run",
                "--load-checkpoint",
                str(ckpt_dir),
                "--mode",
                "recgen",
                "--steps",
                "0",
                "--train-tokens",
                ",".join(map(str, batch[0])),
                "--prompt-tokens",
                ",".join(map(str, prompt)),
                "--max-new-tokens",
                str(max_new_tokens),
                "--temperature",
                str(temperature),
                "--top-k",
                str(top_k),
                "--sampling-seed",
                str(sampling_seed),
            ],
            text=True,
        )
    )

    lib = _load_ffi()
    handle = lib.photon_model_from_checkpoint(str(ckpt_dir).encode("utf-8"), b"f32", b"cpu")
    assert handle
    try:
        sampling_json = json.dumps(
            {"temperature": temperature, "top_k": top_k, "seed": sampling_seed}
        ).encode("utf-8")
        ffi_gen = _consume_c_json(
            lib,
            lib.photon_model_generate_with_sampling_json(
                handle,
                json.dumps(prompt).encode("utf-8"),
                max_new_tokens,
                b"recgen",
                sampling_json,
            ),
        )

        # 2. H8: Trained checkpoint PPL parity across Python, CLI (`--load-checkpoint`), and C-ABI!
        text = "PHOTON: vertical context scan!!!"  # 32 bytes
        py_tok = ByteTokenizer()
        ids = py_tok.encode(text)
        eval_batches = [[ids[:16]], [ids[16:32]]]
        py_ppl = py_model.evaluate_perplexity(eval_batches)
        ffi_ppl = _consume_c_json(
            lib, lib.photon_model_eval_ppl_json(handle, json.dumps(eval_batches).encode("utf-8"))
        )
    finally:
        lib.photon_model_free(handle)

    cli_ppl = json.loads(
        subprocess.check_output(
            [
                str(_cli_path()),
                "eval-ppl",
                "--arch",
                "photon",
                "--load-checkpoint",
                str(ckpt_dir),
                "--text",
                text,
                "--seq-len",
                "16",
                "--batch-size",
                "1",
            ],
            text=True,
        )
    )

    assert py_gen.generated_tokens == cli_gen["generated_tokens"] == ffi_gen["generated_tokens"]
    assert abs(py_ppl.perplexity - cli_ppl["perplexity"]) < 1e-5
    assert abs(py_ppl.perplexity - ffi_ppl["perplexity"]) < 1e-5
    assert cli_ppl["dataset_dropped_tokens"] == 0

    # 3. H7: Cross-ABI F32 -> BF16 checkpoint load via C-ABI
    bf16_handle = lib.photon_model_from_checkpoint(str(ckpt_dir).encode("utf-8"), b"bf16", b"cpu")
    assert bf16_handle
    try:
        bf16_gen = _consume_c_json(
            lib,
            lib.photon_model_generate_json(
                bf16_handle,
                json.dumps(prompt).encode("utf-8"),
                4,
                b"recgen",
                0.0,
                seed,
            ),
        )
        assert len(bf16_gen["generated_tokens"]) == 4
    finally:
        lib.photon_model_free(bf16_handle)

    # 4. L1: C-ABI rejects NUL byte in raw decode and preserves it losslessly in decode_json
    nul_ids = json.dumps([65, 0, 66]).encode("utf-8")
    assert lib.photon_byte_tokenizer_decode(nul_ids) is None
    err_ptr = lib.photon_last_error()
    assert err_ptr
    try:
        err_msg = ctypes.cast(err_ptr, ctypes.c_char_p).value
        assert err_msg is not None and b"NUL" in err_msg
    finally:
        lib.photon_string_free(err_ptr)
    assert _consume_c_json(lib, lib.photon_byte_tokenizer_decode_json(nul_ids)) == "A\x00B"

    # 5. L2: CLI rejects conflicting --load-checkpoint + --alpha
    conflict = subprocess.run(
        [
            str(_cli_path()),
            "photon-run",
            "--load-checkpoint",
            str(ckpt_dir),
            "--alpha",
            "0.5",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert conflict.returncode != 0
    assert "conflicting" in (conflict.stderr + conflict.stdout).lower()
