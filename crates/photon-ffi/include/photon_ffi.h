#ifndef PHOTON_FFI_H
#define PHOTON_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * ============================================================================
 * PhotonCrasher C-ABI Safety, Ownership, Concurrency & Panic Contract
 * ============================================================================
 * 1. Input string lifetimes:
 *    All `const char *` arguments must point to valid, NUL-terminated UTF-8
 *    strings for the entire duration of the call. Pointers are never retained
 *    after the function returns. Passing NULL fails safely with an error.
 *
 * 2. Output string ownership:
 *    Every non-NULL `char *` returned by any `photon_*` function (including
 *    `photon_last_error()` and `photon_version()`) is heap-allocated by Rust
 *    and MUST be freed by the caller exactly once via `photon_string_free()`.
 *    Passing NULL to `photon_string_free()` is a safe no-op.
 *
 * 3. Handle concurrency & exclusive mutability:
 *    - Read-only functions taking `const Photon*Handle *` may be called
 *      concurrently across threads only while no mutable operation or free is
 *      in flight on the same handle.
 *    - Mutable functions taking non-const `Photon*Handle *` (`*_train_step_json`,
 *      `*_load_checkpoint`) require exclusive access to that handle (no other
 *      concurrent readers or writers on the same handle).
 *    - `photon_*_free(handle)` requires exclusive ownership with no in-flight
 *      calls on `handle`, and must be called at most once per non-NULL handle.
 *      Passing NULL to `photon_*_free()` is a safe no-op.
 *
 * 4. Panic & poisoning boundary:
 *    - Every exported entrypoint wraps Rust execution in a panic-catching
 *      boundary so recoverable Rust panics never unwind across the C-ABI or
 *      abort the host process; they return NULL / -1 / 0 and record the message
 *      in thread-local `photon_last_error()`.
 *    - If a mutable call (`train_step` or `load_checkpoint`) panics mid-update,
 *      the handle is marked poisoned: all subsequent calls on that handle
 *      immediately fail with an error, and the caller must only free it.
 *    - Note: passing invalid/dangling pointers or OS-level OOM aborts cannot
 *      be intercepted by `catch_unwind`.
 *
 * 5. Tokenizer NUL-byte semantics:
 *    - `photon_byte_tokenizer_decode()` returns a raw C string and rejects
 *      decoded text containing interior NUL bytes (`0x00`) with NULL + error.
 *    - Use `photon_byte_tokenizer_decode_json()` for lossless UTF-8 decoding
 *      as a JSON string literal (preserving `\u0000`).
 * ============================================================================
 */

/* Opaque handles for the three supported language model architectures. */
typedef struct PhotonVanillaHandle PhotonVanillaHandle;
typedef struct PhotonBlockHandle PhotonBlockHandle;
typedef struct PhotonModelHandle PhotonModelHandle;

/* Common string & error lifecycle */
char *photon_last_error(void);
void photon_string_free(char *ptr);
char *photon_version(void);

/* Architecture inspection */
char *photon_inspect_architecture_json(const char *config_json, size_t seq_len);

/* Vanilla Transformer (LLaMA) */
PhotonVanillaHandle *photon_vanilla_create(
    const char *config_json,
    const char *dtype,
    const char *device,
    uint64_t seed
);
PhotonVanillaHandle *photon_vanilla_from_checkpoint(
    const char *dir_path,
    const char *dtype,
    const char *device
);
void photon_vanilla_free(PhotonVanillaHandle *handle);
size_t photon_vanilla_param_count(const PhotonVanillaHandle *handle);
char *photon_vanilla_eval_loss_json(
    const PhotonVanillaHandle *handle,
    const char *batch_json
);
char *photon_vanilla_train_step_json(
    PhotonVanillaHandle *handle,
    const char *batch_json,
    double learning_rate,
    double weight_decay
);
char *photon_vanilla_generate_json(
    const PhotonVanillaHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    float temperature,
    uint64_t seed
);
char *photon_vanilla_generate_with_sampling_json(
    const PhotonVanillaHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    const char *sampling_json
);
int32_t photon_vanilla_save_checkpoint(
    const PhotonVanillaHandle *handle,
    const char *dir_path
);
int32_t photon_vanilla_load_checkpoint(
    PhotonVanillaHandle *handle,
    const char *dir_path
);

/* Block Transformer */
PhotonBlockHandle *photon_block_create(
    const char *config_json,
    const char *dtype,
    const char *device,
    uint64_t seed
);
PhotonBlockHandle *photon_block_from_checkpoint(
    const char *dir_path,
    const char *dtype,
    const char *device
);
void photon_block_free(PhotonBlockHandle *handle);
size_t photon_block_param_count(const PhotonBlockHandle *handle);
char *photon_block_eval_loss_json(
    const PhotonBlockHandle *handle,
    const char *batch_json
);
char *photon_block_train_step_json(
    PhotonBlockHandle *handle,
    const char *batch_json,
    double learning_rate,
    double weight_decay
);
char *photon_block_generate_json(
    const PhotonBlockHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    float temperature,
    uint64_t seed
);
char *photon_block_generate_with_sampling_json(
    const PhotonBlockHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    const char *sampling_json
);
int32_t photon_block_save_checkpoint(
    const PhotonBlockHandle *handle,
    const char *dir_path
);
int32_t photon_block_load_checkpoint(
    PhotonBlockHandle *handle,
    const char *dir_path
);

/* PHOTON Hierarchical Model (HierGen & RecGen) */
PhotonModelHandle *photon_model_create(
    const char *config_json,
    const char *dtype,
    const char *device,
    uint64_t seed
);
PhotonModelHandle *photon_model_from_checkpoint(
    const char *dir_path,
    const char *dtype,
    const char *device
);
void photon_model_free(PhotonModelHandle *handle);
size_t photon_model_param_count(const PhotonModelHandle *handle);
char *photon_model_eval_loss_json(
    const PhotonModelHandle *handle,
    const char *batch_json
);
char *photon_model_train_step_json(
    PhotonModelHandle *handle,
    const char *batch_json,
    double learning_rate,
    double weight_decay
);
char *photon_model_generate_json(
    const PhotonModelHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    const char *mode,
    float temperature,
    uint64_t seed
);
char *photon_model_generate_with_sampling_json(
    const PhotonModelHandle *handle,
    const char *prompt_json,
    size_t max_new_tokens,
    const char *mode,
    const char *sampling_json
);
char *photon_model_inspect_latents_json(
    const PhotonModelHandle *handle,
    const char *tokens_json
);
int32_t photon_model_save_checkpoint(
    const PhotonModelHandle *handle,
    const char *dir_path
);
int32_t photon_model_load_checkpoint(
    PhotonModelHandle *handle,
    const char *dir_path
);

/* Tokenizer, Perplexity Evaluation, and TPM Benchmarks */
char *photon_byte_tokenizer_encode_json(const char *text);
char *photon_byte_tokenizer_decode(const char *tokens_json);
char *photon_byte_tokenizer_decode_json(const char *tokens_json);
char *photon_vanilla_eval_ppl_json(
    const PhotonVanillaHandle *handle,
    const char *batches_json
);
char *photon_block_eval_ppl_json(
    const PhotonBlockHandle *handle,
    const char *batches_json
);
char *photon_model_eval_ppl_json(
    const PhotonModelHandle *handle,
    const char *batches_json
);
char *photon_vanilla_benchmark_tpm_json(
    const PhotonVanillaHandle *handle,
    const char *bench_cfg_json
);
char *photon_block_benchmark_tpm_json(
    const PhotonBlockHandle *handle,
    const char *bench_cfg_json
);
char *photon_model_benchmark_tpm_json(
    const PhotonModelHandle *handle,
    const char *bench_cfg_json,
    const char *mode
);

#ifdef __cplusplus
}
#endif

#endif /* PHOTON_FFI_H */
