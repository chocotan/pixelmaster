#pragma once
#include <cstddef>

struct PmCudaNativeImage {
    const unsigned char *identity_zlib;
    std::size_t identity_zlib_bytes;
    int ptx_bytes;
    const unsigned char *native;
    int native_bytes;
};

// CUDA-only link: --wrap=halide_cuda_initialize_kernels and --wrap=halide_set_error_handler, plus zlib.
// Setter updates preserve their previous application callback; null safely selects the SDK default.
// Generated at build time. The original AOT PTX stays directly accessible.
extern "C" const PmCudaNativeImage *pm_cuda_native_images(std::size_t *count);
