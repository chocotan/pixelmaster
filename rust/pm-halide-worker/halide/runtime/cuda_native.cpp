#include "cuda_native.h"
#include "HalideRuntime.h"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <zlib.h>

extern "C" int __real_halide_cuda_initialize_kernels(void *, void **, const char *, int);
extern "C" halide_error_handler_t __real_halide_set_error_handler(halide_error_handler_t);

namespace {
thread_local bool native_attempt = false;
std::atomic<halide_error_handler_t> original_error{nullptr};
std::once_flag error_handler_once;

void install_error_handler();

void native_error(void *context, const char *message) {
    if (!native_attempt) {
        install_error_handler();
        const auto handler = original_error.load();
        (handler ? handler : halide_default_error)(context, message);
    }
}

void install_error_handler() {
    // The SDK setter cannot call back; other threads wait until the old handler is published.
    std::call_once(error_handler_once, [] {
        original_error.store(__real_halide_set_error_handler(native_error));
    });
}

bool identical(const PmCudaNativeImage &image, const char *ptx, int bytes) {
    if (bytes != image.ptx_bytes) return false;
    z_stream stream{};
    stream.next_in = const_cast<Bytef *>(image.identity_zlib);
    stream.avail_in = image.identity_zlib_bytes;
    if (inflateInit(&stream) != Z_OK) return false;
    unsigned char chunk[4096];
    std::size_t offset = 0;
    int status;
    bool equal = true;
    do {
        stream.next_out = chunk;
        stream.avail_out = sizeof chunk;
        status = inflate(&stream, Z_NO_FLUSH);
        const auto produced = sizeof chunk - stream.avail_out;
        if (produced > std::size_t(bytes) - offset ||
            std::memcmp(chunk, ptx + offset, produced) != 0) {
            equal = false;
            break;
        }
        offset += produced;
    } while (status == Z_OK);
    equal = equal && status == Z_STREAM_END && offset == std::size_t(bytes) && stream.avail_in == 0;
    inflateEnd(&stream);
    return equal;
}
}

extern "C" halide_error_handler_t __wrap_halide_set_error_handler(halide_error_handler_t handler) {
    install_error_handler();
    return original_error.exchange(handler);
}

extern "C" int __wrap_halide_cuda_initialize_kernels(void *context, void **state, const char *ptx, int bytes) {
    // Native images match the SDK default; its explicit register override must still use PTX.
    if (std::getenv("HL_CUDA_JIT_MAX_REGISTERS"))
        return __real_halide_cuda_initialize_kernels(context, state, ptx, bytes);
    if (state && !*state && ptx && bytes > 0) {
        std::size_t count = 0;
        const auto *images = pm_cuda_native_images(&count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto &image = images[i];
            if (!identical(image, ptx, bytes)) continue;
            // Install once; unrelated threads and subsequent PTX errors retain the original handler.
            install_error_handler();
            void *saved_state = *state;
            native_attempt = true;
            int result = __real_halide_cuda_initialize_kernels(context, state,
                reinterpret_cast<const char *>(image.native), image.native_bytes);
            native_attempt = false;
            if (result == 0) return 0;
            // Halide 21 assigns a state ID before a failed load, but caches only successful loads.
            *state = saved_state;
            break;
        }
    }
    return __real_halide_cuda_initialize_kernels(context, state, ptx, bytes);
}
