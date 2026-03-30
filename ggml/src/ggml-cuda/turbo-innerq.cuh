#pragma once

// TurboQuant InnerQ per-channel equalization — cross-TU shared state
// State lives in ggml-turbo-innerq-shared.cpp (ggml-base) so both ggml-cuda
// and llama can access it across DLL boundaries on Windows.
// C++ linkage throughout (matches NVCC expectations).

#include "ggml.h"

#define INNERQ_MAX_CHANNELS 128

// Host-side shared state (defined in ggml-turbo-innerq-shared.cpp)
GGML_API int   g_innerq_finalized;
GGML_API float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS];

// Called from set-rows.cu after InnerQ finalization to publish scale_inv
GGML_API void turbo_innerq_publish(const float * scale_inv, int group_size);

// Called from llama-kv-cache.cpp to check if tensor needs update
GGML_API int turbo_innerq_needs_tensor_update(void);

// Called after tensor update to clear the flag
GGML_API void turbo_innerq_mark_tensor_updated(void);
