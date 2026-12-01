#ifdef PM_CUDA_NATIVE_GPU_CONTRACT
#include "HalideRuntime.h"
#include "HalideRuntimeCuda.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

extern "C" halide_error_handler_t __real_halide_set_error_handler(halide_error_handler_t);
extern "C" int __real_halide_cuda_initialize_kernels(void *, void **, const char *, int);
namespace {
std::atomic<int> old_errors{0}, new_errors{0}, ready{0}, native_failures{0}, raw_successes{0};
void old_handler(void *, const char *message) { assert(!std::strstr(message, "cuModuleLoadData")); ++old_errors; }
void new_handler(void *, const char *message) { assert(!std::strstr(message, "cuModuleLoadData")); ++new_errors; }
}
extern "C" int pm_audit_initialize(void *context, void **state, const char *ptx, int bytes) {
    const bool native = static_cast<unsigned char>(ptx[0]) == 0x50;
    if (native) {
        std::thread ordinary([] { halide_error(nullptr, "ordinary error on unrelated thread"); });
        ordinary.join();
    }
    void *before = *state;
    const int result = __real_halide_cuda_initialize_kernels(context, state, ptx, bytes);
    std::fprintf(stderr, "REAL_INIT native=%d status=%d before=%p after=%p\n", native, result, before, *state);
    if (native) { assert(result != 0 && before == nullptr && *state != nullptr); ++native_failures; }
    else { assert(result == 0 && before == nullptr && *state != nullptr); ++raw_successes; }
    return result;
}
int main(int argc, char **argv) {
    assert(argc == 3);
    // Bypass the wrapper here so the two native initializers race the first hook installation.
    assert(__real_halide_set_error_handler(old_handler) == halide_default_error);
    assert(__real_halide_set_error_handler(nullptr) == old_handler);
    assert(__real_halide_set_error_handler(old_handler) == nullptr);
    std::vector<char> ptx[2];
    void *states[2] = {};
    for (int i = 0; i < 2; ++i) {
        std::ifstream input(argv[i + 1], std::ios::binary);
        ptx[i] = {std::istreambuf_iterator<char>(input), {}};
        assert(!ptx[i].empty());
    }
    auto initialize = [&](int i) {
        ++ready;
        while (ready.load() != 2) std::this_thread::yield();
        assert(halide_cuda_initialize_kernels(nullptr, &states[i], ptx[i].data(), ptx[i].size()) == 0);
    };
    std::thread a(initialize, 0), b(initialize, 1);
    a.join(); b.join();
    assert(native_failures == 2 && raw_successes == 2 && old_errors == 2 && new_errors == 0 && states[0] != states[1]);
    halide_error(nullptr, "ordinary after real fallback");
    assert(old_errors == 3);
    assert(halide_set_error_handler(new_handler) == old_handler);
    halide_error(nullptr, "ordinary after handler replacement");
    assert(new_errors == 1 && old_errors == 3);
    ready = 0;
    states[0] = states[1] = nullptr;
    std::thread c(initialize, 0), d(initialize, 1);
    c.join(); d.join();
    assert(native_failures == 4 && raw_successes == 4 && new_errors == 3 && old_errors == 3);
    halide_error(nullptr, "ordinary after second fallback");
    assert(new_errors == 4);
    assert(halide_set_error_handler(old_handler) == new_handler);
    std::puts("PASS SDK default/null semantics, concurrent real rejection/recovery, ordinary error isolation, handler replacement");
}
#else
#include "cuda_native.h"
#include "HalideRuntime.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <zlib.h>

extern "C" int __wrap_halide_cuda_initialize_kernels(void *, void **, const char *, int);
extern "C" halide_error_handler_t __wrap_halide_set_error_handler(halide_error_handler_t);
namespace {
const char ptx[] = "original PTX bytes\0with identity";
const unsigned char native[] = {1, 2, 3};
std::vector<unsigned char> identity;
PmCudaNativeImage image;
int native_calls = 0, ptx_calls = 0, forwarded = 0, updated = 0, defaults = 0;
bool reject = false, ptx_error = false;
void error(void *, const char *) { ++forwarded; }
void updated_error(void *, const char *) { ++updated; }
halide_error_handler_t handler = error;
}
extern "C" void halide_default_error(void *, const char *) { ++defaults; }
extern "C" halide_error_handler_t __real_halide_set_error_handler(halide_error_handler_t next) {
    auto previous = handler;
    handler = next;
    return previous;
}
extern "C" const PmCudaNativeImage *pm_cuda_native_images(std::size_t *count) { *count = 1; return &image; }
extern "C" int __real_halide_cuda_initialize_kernels(void *, void **state, const char *input, int bytes) {
    if (input == reinterpret_cast<const char *>(native)) {
        ++native_calls;
        assert(*state == nullptr);
        *state = reinterpret_cast<void *>(42);
        if (reject) { handler(nullptr, "native rejected"); return -1; }
        return 0;
    }
    ++ptx_calls;
    assert(*state == nullptr || *state == reinterpret_cast<void *>(43));
    *state = reinterpret_cast<void *>(43);
    if (ptx_error) handler(nullptr, "original PTX error");
    return ptx_error ? -2 : 0;
}
int main() {
    assert(unsetenv("HL_CUDA_JIT_MAX_REGISTERS") == 0);
    uLongf size = compressBound(sizeof ptx);
    identity.resize(size);
    assert(compress2(identity.data(), &size, reinterpret_cast<const Bytef *>(ptx), sizeof ptx, 9) == Z_OK);
    identity.resize(size);
    image = {identity.data(), identity.size(), sizeof ptx, native, sizeof native};
    void *state = nullptr;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
    assert(native_calls == 1 && ptx_calls == 0);
    state = nullptr; reject = true;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
    assert(native_calls == 2 && ptx_calls == 1 && forwarded == 0);
    assert(state == reinterpret_cast<void *>(43));
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
    assert(native_calls == 2 && ptx_calls == 2);
    char changed[sizeof ptx]; std::memcpy(changed, ptx, sizeof ptx); changed[sizeof ptx - 2] ^= 1;
    state = nullptr;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, changed, sizeof changed) == 0);
    assert(native_calls == 2 && ptx_calls == 3);
    state = nullptr; identity[0] ^= 1;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
    assert(native_calls == 2 && ptx_calls == 4);
    state = nullptr; ptx_error = true;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, "unknown", 8) == -2);
    assert(forwarded == 1);
    assert(__wrap_halide_set_error_handler(updated_error) == error);
    state = nullptr;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, "unknown", 8) == -2);
    assert(updated == 1 && forwarded == 1);
    assert(__wrap_halide_set_error_handler(nullptr) == updated_error);
    state = nullptr;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, "unknown", 8) == -2);
    assert(defaults == 1);
    assert(__wrap_halide_set_error_handler(error) == nullptr);
    identity[0] ^= 1;
    reject = false; ptx_error = false;
    const int previous_native = native_calls, previous_ptx = ptx_calls;
    for (const char *limit : {"32", "64", "128", ""}) {
        assert(setenv("HL_CUDA_JIT_MAX_REGISTERS", limit, 1) == 0);
        state = nullptr;
        assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
        assert(native_calls == previous_native);
    }
    assert(ptx_calls == previous_ptx + 4);
    assert(unsetenv("HL_CUDA_JIT_MAX_REGISTERS") == 0);
    state = nullptr;
    assert(__wrap_halide_cuda_initialize_kernels(nullptr, &state, ptx, sizeof ptx) == 0);
    assert(native_calls == previous_native + 1 && ptx_calls == previous_ptx + 4);
}
#endif
