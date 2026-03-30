/*
 * TurboQuant InnerQ shared state — lives in ggml-base so both ggml-cuda
 * and llama can access it across DLL boundaries on Windows.
 *
 * This is C++ (not C) so symbol mangling matches what NVCC/CUDA expects.
 */

#include "ggml.h"

#ifndef INNERQ_MAX_CHANNELS
#define INNERQ_MAX_CHANNELS 128
#endif

GGML_API int   g_innerq_finalized = 0;
GGML_API float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS] = {
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
};

static int g_innerq_tensor_needs_update = 0;

GGML_API void turbo_innerq_publish(const float * scale_inv, int group_size) {
    for (int i = 0; i < group_size && i < INNERQ_MAX_CHANNELS; i++) {
        g_innerq_scale_inv_host[i] = scale_inv[i];
    }
    for (int i = group_size; i < INNERQ_MAX_CHANNELS; i++) {
        g_innerq_scale_inv_host[i] = 1.0f;
    }
    g_innerq_finalized = 1;
    g_innerq_tensor_needs_update = 1;
}

GGML_API int turbo_innerq_needs_tensor_update(void) {
    return g_innerq_tensor_needs_update;
}

GGML_API void turbo_innerq_mark_tensor_updated(void) {
    g_innerq_tensor_needs_update = 0;
}
