#include "turbo-innerq.cuh"

/* State and functions have been moved to ggml-turbo-quant.c (ggml-base)
   so they are accessible across DLL boundaries on Windows.
   This file is now empty — the CUDA backend accesses the shared state
   through the extern declarations in turbo-innerq.cuh. */
