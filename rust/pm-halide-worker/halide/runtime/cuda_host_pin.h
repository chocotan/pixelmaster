#pragma once

#include <cstddef>
#include <mutex>

#if defined(PM_HALIDE_BACKEND_CUDA)
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace pixelmaster::runtime {

#if defined(PM_HALIDE_BACKEND_CUDA)
// Dynamic CUDA pinned host memory helper: turns repeated preview GPU->CPU
// readbacks into DMA-accelerated transfers without requiring CUDA SDK headers.
struct CudaHostPinApi {
  using RegisterFn = int (*)(void *, size_t, unsigned int);
  using UnregisterFn = int (*)(void *);
  RegisterFn register_fn = nullptr;
  UnregisterFn unregister_fn = nullptr;

  static const CudaHostPinApi &get() {
    static CudaHostPinApi api;
    static std::once_flag once;
    std::call_once(once, [] {
#ifdef _WIN32
      HMODULE lib = LoadLibraryA("nvcuda.dll");
      if (!lib) return;
      api.register_fn = reinterpret_cast<RegisterFn>(
          GetProcAddress(lib, "cuMemHostRegister_v2"));
      if (!api.register_fn) {
        api.register_fn = reinterpret_cast<RegisterFn>(
            GetProcAddress(lib, "cuMemHostRegister"));
      }
      api.unregister_fn = reinterpret_cast<UnregisterFn>(
          GetProcAddress(lib, "cuMemHostUnregister"));
#else
      void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
      if (!lib) return;
      api.register_fn = reinterpret_cast<RegisterFn>(
          dlsym(lib, "cuMemHostRegister_v2"));
      if (!api.register_fn) {
        api.register_fn = reinterpret_cast<RegisterFn>(
            dlsym(lib, "cuMemHostRegister"));
      }
      api.unregister_fn = reinterpret_cast<UnregisterFn>(
          dlsym(lib, "cuMemHostUnregister"));
#endif
    });
    return api;
  }
};

class CudaHostPin {
 public:
  CudaHostPin() = default;
  CudaHostPin(const CudaHostPin &) = delete;
  CudaHostPin &operator=(const CudaHostPin &) = delete;
  ~CudaHostPin() { reset(); }

  void pin(void *ptr, size_t bytes) {
    if (ptr == pinned_ptr_ && bytes == pinned_bytes_) return;
    reset();
    if (ptr == nullptr || bytes == 0) return;
    constexpr unsigned int kCuMemHostRegisterPortable = 1;
    const auto &api = CudaHostPinApi::get();
    if (api.register_fn && api.unregister_fn &&
        api.register_fn(ptr, bytes, kCuMemHostRegisterPortable) == 0) {
      pinned_ptr_ = ptr;
      pinned_bytes_ = bytes;
    }
  }

  void reset() {
    if (pinned_ptr_ != nullptr) {
      const auto &api = CudaHostPinApi::get();
      if (api.unregister_fn) api.unregister_fn(pinned_ptr_);
      pinned_ptr_ = nullptr;
      pinned_bytes_ = 0;
    }
  }

 private:
  void *pinned_ptr_ = nullptr;
  size_t pinned_bytes_ = 0;
};
#else
class CudaHostPin {
 public:
  void pin(void *, size_t) {}
  void reset() {}
};
#endif

} // namespace pixelmaster::runtime
