#ifndef MLLM_FFI_H
#define MLLM_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque thread-safe handle to a loaded mllm Metal inference engine.
typedef struct MllmEngine MllmEngine;

/// Streaming token callback invoked on each decoded UTF-8 piece.
/// Return `true` to continue generation, or `false` to cancel cleanly.
typedef bool (*MllmTokenCallback)(const char *token_utf8, void *user_data);

/// Returns a static NUL-terminated version string (do NOT free).
const char *mllm_version(void);

/// Frees any heap string returned by `mllm_*` functions (including `err_out`).
void mllm_string_free(char *ptr);

/// Loads a model directory (MLX Safetensors) onto Apple Silicon Metal GPU.
/// - `prefix_cache_mb`: LRU prefix cache budget in MB (0 disables prefix caching).
/// - `prefix_cache_dir`: optional SSD directory for mmap-persisted snapshots (may be NULL).
/// - `err_out`: optional out-pointer receiving an error message on failure (free with `mllm_string_free`).
MllmEngine *mllm_engine_load(
    const char *model_dir,
    size_t prefix_cache_mb,
    const char *prefix_cache_dir,
    char **err_out
);

/// Shuts down the GPU worker thread and releases all Metal buffers.
void mllm_engine_free(MllmEngine *engine);

/// Returns a JSON string describing the loaded model (free with `mllm_string_free`).
char *mllm_engine_model_info_json(const MllmEngine *engine);

/// Returns a JSON string with live Apple memory-pressure & Metal working-set stats
/// (free with `mllm_string_free`).
char *mllm_engine_memory_info_json(const MllmEngine *engine);

/// Clears all in-RAM prefix cache snapshots immediately (useful under iOS memory warnings).
void mllm_engine_clear_prefix_cache(MllmEngine *engine);

/// Pauses new Metal GPU submissions (call when iOS/iPadOS enters `.background`).
void mllm_engine_pause_gpu(MllmEngine *engine);

/// Resumes Metal GPU submissions (call when iOS/iPadOS returns to `.active`).
void mllm_engine_resume_gpu(MllmEngine *engine);

/// Returns `true` if GPU submissions are currently paused.
bool mllm_engine_is_gpu_paused(const MllmEngine *engine);

/// Runs streaming generation from a JSON request payload:
/// `{ "prompt": "...", "system": "...", "messages": [...], "images": [...],
///    "tools": [...], "max_tokens": 256, "temperature": 0.0, "top_p": 0.9,
///    "seed": 42, "enable_thinking": false }`
/// Invokes `on_token` (if non-NULL) for each UTF-8 token piece and returns a JSON
/// completion summary (`content`, `reasoning_content`, `tool_calls`, `usage`, `time_info`).
/// Free the returned string with `mllm_string_free`.
char *mllm_engine_generate_stream(
    MllmEngine *engine,
    const char *req_json,
    MllmTokenCallback on_token,
    void *user_data,
    char **err_out
);

#ifdef __cplusplus
}
#endif

#endif /* MLLM_FFI_H */
