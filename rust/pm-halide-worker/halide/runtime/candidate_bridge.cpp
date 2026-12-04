#include "HalideBuffer.h"
#include "pm_u1_candidate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif
#endif
#include <limits>
#include <vector>

namespace {

#ifdef _WIN32
using DynLib = HMODULE;
inline DynLib pm_dlopen(const char *name) { return LoadLibraryA(name); }
inline void *pm_dlsym(DynLib lib, const char *sym) {
  return reinterpret_cast<void *>(GetProcAddress(lib, sym));
}
inline void pm_dlclose(DynLib lib) { FreeLibrary(lib); }
inline const char *pm_dlerror() { return "LoadLibraryA failed"; }
constexpr const char *CUDA_LIB_NAME = "nvcuda.dll";
constexpr const char *OPENCL_LIB_NAME = "OpenCL.dll";
#else
using DynLib = void *;
inline DynLib pm_dlopen(const char *name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
inline void *pm_dlsym(DynLib lib, const char *sym) { return dlsym(lib, sym); }
inline void pm_dlclose(DynLib lib) { dlclose(lib); }
inline const char *pm_dlerror() {
  const char *err = dlerror();
  return err ? err : "dlopen failed";
}
constexpr const char *CUDA_LIB_NAME = "libcuda.so.1";
#ifdef __APPLE__
constexpr const char *OPENCL_LIB_NAME =
    "/System/Library/Frameworks/OpenCL.framework/OpenCL";
#else
constexpr const char *OPENCL_LIB_NAME = "libOpenCL.so.1";
#endif
#endif

using Clock = std::chrono::steady_clock;
using Halide::Runtime::Buffer;

using CUdevice = int;
using CUresult = int;
using ClInt = int32_t;
using ClUint = uint32_t;
using ClUlong = uint64_t;
using ClPlatform = void *;
using ClDevice = void *;
struct CUuuid {
  char bytes[16];
};
constexpr CUresult CUDA_SUCCESS = 0;
constexpr ClInt CL_SUCCESS = 0;
constexpr ClUlong CL_DEVICE_TYPE_CPU = 1ULL << 1;
constexpr ClUlong CL_DEVICE_TYPE_GPU = 1ULL << 2;
constexpr ClUlong CL_DEVICE_TYPE_ACCELERATOR = 1ULL << 3;
constexpr ClUlong CL_DEVICE_TYPE_ALL = 0xffffffffULL;
constexpr ClUint CL_PLATFORM_NAME = 0x0902;
constexpr ClUint CL_PLATFORM_VENDOR = 0x0903;
constexpr ClUint CL_DEVICE_TYPE = 0x1000;
constexpr ClUint CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
constexpr ClUint CL_DEVICE_NAME = 0x102b;
constexpr ClUint CL_DEVICE_VENDOR = 0x102c;

struct PmU1GpuIdentity {
  int32_t device_index;
  int32_t compute_capability_major;
  int32_t compute_capability_minor;
  int32_t cuda_driver_api_version;
  char name[256];
  char uuid[64];
  char platform_name[256];
  char platform_vendor[256];
  char device_vendor[256];
  char device_type[32];
};

struct PmU1RenderMetrics {
  double submit_p95_ms;
  double submit_p99_ms;
  double device_sync_p95_ms;
  double readback_p95_ms;
  double total_p95_ms;
  double total_p99_ms;
  uint64_t checksum;
  double mean_luma;
  uint8_t min_channel;
  uint8_t max_channel;
  uint8_t padding[6];
  uint64_t non_finite_inputs;
};

static_assert(sizeof(PmU1GpuIdentity) == 1136);
static_assert(offsetof(PmU1GpuIdentity, name) == 16);
static_assert(offsetof(PmU1GpuIdentity, uuid) == 272);
static_assert(offsetof(PmU1GpuIdentity, platform_name) == 336);
static_assert(offsetof(PmU1GpuIdentity, device_type) == 1104);
static_assert(sizeof(PmU1RenderMetrics) == 80);
static_assert(offsetof(PmU1RenderMetrics, checksum) == 48);
static_assert(offsetof(PmU1RenderMetrics, non_finite_inputs) == 72);

void set_error(char *error, size_t capacity, const char *message) {
  if (error == nullptr || capacity == 0)
    return;
  std::snprintf(error, capacity, "%s", message);
}

void set_cuda_error(char *error, size_t capacity, const char *operation,
                    CUresult result) {
  if (error == nullptr || capacity == 0)
    return;
  std::snprintf(error, capacity, "%s returned CUDA error %d", operation,
                result);
}

template <typename Function>
Function load_symbol(DynLib library, const char *library_name, const char *name,
                     char *error, size_t capacity) {
  void *symbol = pm_dlsym(library, name);
  if (symbol == nullptr) {
    if (error != nullptr && capacity != 0) {
      std::snprintf(error, capacity, "%s is missing %s", library_name, name);
    }
    return nullptr;
  }
  return reinterpret_cast<Function>(symbol);
}

template <typename Function>
Function load_cuda_symbol(DynLib library, const char *name, char *error,
                          size_t capacity) {
  return load_symbol<Function>(library, CUDA_LIB_NAME, name, error, capacity);
}

double milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

double percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  const auto rank = static_cast<size_t>(
      std::ceil(static_cast<double>(values.size()) * fraction));
  const auto index = std::min(values.size() - 1, std::max<size_t>(rank, 1) - 1);
  return values[index];
}

void initialize_source(Buffer<float> &source, uint32_t candidate_case,
                       uint64_t &non_finite_inputs) {
  const int width = source.width();
  const int height = source.height();
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      float ramp = static_cast<float>((x + y) % 4096) / 4095.0f;
      if (candidate_case == 0)
        ramp = 0.18f;
      if (candidate_case == 5)
        ramp = (x < 32 || y < 32 || x >= width - 32 || y >= height - 32) ? 1.0f
                                                                         : 0.1f;
      source(x, y, 0) = ramp;
      source(x, y, 1) = candidate_case == 0 ? ramp : ramp * 0.8f;
      source(x, y, 2) = candidate_case == 0 ? ramp : ramp * 0.6f;
      if (candidate_case == 2 && ((x + y * width) % 8191 == 0)) {
        source(x, y, 0) = 100000.0f;
        source(x, y, 2) = -100000.0f;
      }
    }
  }
  if (candidate_case == 3) {
    source(width / 2, height / 2, 1) = std::numeric_limits<float>::quiet_NaN();
    non_finite_inputs = 1;
  }
}

void mark_host_dirty(Buffer<float> &buffer) { buffer.set_host_dirty(); }

} // namespace

extern "C" int pm_u1_probe(PmU1GpuIdentity *identity, char *error,
                           size_t error_capacity) {
  if (identity == nullptr) {
    set_error(error, error_capacity, "identity output is null");
    return 1;
  }
  DynLib library = pm_dlopen(CUDA_LIB_NAME);
  if (library == nullptr) {
    set_error(error, error_capacity, pm_dlerror());
    return 2;
  }

  using Init = CUresult (*)(unsigned int);
  using DeviceGet = CUresult (*)(CUdevice *, int);
  using DeviceGetName = CUresult (*)(char *, int, CUdevice);
  using DeviceComputeCapability = CUresult (*)(int *, int *, CUdevice);
  using DriverGetVersion = CUresult (*)(int *);
  using DeviceGetUuid = CUresult (*)(CUuuid *, CUdevice);
  auto init = load_cuda_symbol<Init>(library, "cuInit", error, error_capacity);
  auto device_get = load_cuda_symbol<DeviceGet>(library, "cuDeviceGet", error,
                                                error_capacity);
  auto device_get_name = load_cuda_symbol<DeviceGetName>(
      library, "cuDeviceGetName", error, error_capacity);
  auto compute_capability = load_cuda_symbol<DeviceComputeCapability>(
      library, "cuDeviceComputeCapability", error, error_capacity);
  auto driver_version = load_cuda_symbol<DriverGetVersion>(
      library, "cuDriverGetVersion", error, error_capacity);
  auto device_uuid = load_cuda_symbol<DeviceGetUuid>(
      library, "cuDeviceGetUuid_v2", error, error_capacity);
  if (device_uuid == nullptr) {
    device_uuid = load_cuda_symbol<DeviceGetUuid>(library, "cuDeviceGetUuid",
                                                  error, error_capacity);
  }
  if (!init || !device_get || !device_get_name || !compute_capability ||
      !driver_version || !device_uuid) {
    pm_dlclose(library);
    return 3;
  }

  const char *selected = std::getenv("HL_GPU_DEVICE");
  identity->device_index = selected == nullptr ? 0 : std::atoi(selected);
  CUdevice device = 0;
  CUresult result = init(0);
  if (result == CUDA_SUCCESS)
    result = device_get(&device, identity->device_index);
  if (result == CUDA_SUCCESS)
    result = device_get_name(identity->name, sizeof(identity->name), device);
  if (result == CUDA_SUCCESS) {
    result = compute_capability(&identity->compute_capability_major,
                                &identity->compute_capability_minor, device);
  }
  if (result == CUDA_SUCCESS)
    result = driver_version(&identity->cuda_driver_api_version);
  CUuuid uuid{};
  if (result == CUDA_SUCCESS)
    result = device_uuid(&uuid, device);
  if (result != CUDA_SUCCESS) {
    set_cuda_error(error, error_capacity, "CUDA device attestation", result);
    pm_dlclose(library);
    return 4;
  }
  size_t cursor = 0;
  for (unsigned char byte : uuid.bytes) {
    cursor += static_cast<size_t>(std::snprintf(identity->uuid + cursor,
                                                sizeof(identity->uuid) - cursor,
                                                "%02x", byte));
  }
  pm_dlclose(library);
  return 0;
}

extern "C" int pm_u1_probe_opencl(PmU1GpuIdentity *identity, char *error,
                                  size_t error_capacity) {
  if (identity == nullptr) {
    set_error(error, error_capacity, "identity output is null");
    return 1;
  }
  DynLib library = pm_dlopen(OPENCL_LIB_NAME);
  if (library == nullptr) {
    set_error(error, error_capacity, pm_dlerror());
    return 2;
  }
  using GetPlatformIds = ClInt (*)(ClUint, ClPlatform *, ClUint *);
  using GetPlatformInfo =
      ClInt (*)(ClPlatform, ClUint, size_t, void *, size_t *);
  using GetDeviceIds =
      ClInt (*)(ClPlatform, ClUlong, ClUint, ClDevice *, ClUint *);
  using GetDeviceInfo = ClInt (*)(ClDevice, ClUint, size_t, void *, size_t *);
  auto get_platform_ids = load_symbol<GetPlatformIds>(
      library, OPENCL_LIB_NAME, "clGetPlatformIDs", error, error_capacity);
  auto get_platform_info = load_symbol<GetPlatformInfo>(
      library, OPENCL_LIB_NAME, "clGetPlatformInfo", error, error_capacity);
  auto get_device_ids = load_symbol<GetDeviceIds>(
      library, OPENCL_LIB_NAME, "clGetDeviceIDs", error, error_capacity);
  auto get_device_info = load_symbol<GetDeviceInfo>(
      library, OPENCL_LIB_NAME, "clGetDeviceInfo", error, error_capacity);
  if (!get_platform_ids || !get_platform_info || !get_device_ids ||
      !get_device_info) {
    pm_dlclose(library);
    return 3;
  }

  ClUint platform_count = 0;
  ClInt result = get_platform_ids(0, nullptr, &platform_count);
  if (result != CL_SUCCESS || platform_count == 0 || platform_count > 4) {
    set_error(error, error_capacity,
              "OpenCL platform count exceeds the stock Halide envelope");
    pm_dlclose(library);
    return 4;
  }
  std::vector<ClPlatform> platforms(platform_count);
  result = get_platform_ids(platform_count, platforms.data(), nullptr);
  if (result != CL_SUCCESS) {
    set_error(error, error_capacity, "OpenCL platform discovery failed");
    pm_dlclose(library);
    return 4;
  }
  const char *requested_platform = std::getenv("HL_OCL_PLATFORM_NAME");
  ClPlatform platform = nullptr;
  char platform_name[256]{};
  char platform_vendor[256]{};
  for (ClUint index = 0; index < platform_count; ++index) {
    char candidate_name[256]{};
    if (get_platform_info(platforms[index], CL_PLATFORM_NAME,
                          sizeof(candidate_name), candidate_name,
                          nullptr) != CL_SUCCESS) {
      continue;
    }
    if (requested_platform == nullptr || requested_platform[0] == '\0' ||
        std::strstr(candidate_name, requested_platform) != nullptr) {
      platform = platforms[index];
      std::snprintf(platform_name, sizeof(platform_name), "%s", candidate_name);
      get_platform_info(platform, CL_PLATFORM_VENDOR, sizeof(platform_vendor),
                        platform_vendor, nullptr);
      break;
    }
  }
  if (platform == nullptr) {
    set_error(error, error_capacity, "requested OpenCL platform was not found");
    pm_dlclose(library);
    return 5;
  }

  ClUlong device_type = 0;
  const char *requested_type = std::getenv("HL_OCL_DEVICE_TYPE");
  if (requested_type != nullptr && requested_type[0] != '\0') {
    if (std::strstr(requested_type, "cpu") != nullptr)
      device_type |= CL_DEVICE_TYPE_CPU;
    if (std::strstr(requested_type, "gpu") != nullptr)
      device_type |= CL_DEVICE_TYPE_GPU;
    if (std::strstr(requested_type, "acc") != nullptr) {
      device_type |= CL_DEVICE_TYPE_ACCELERATOR;
    }
  }
  if (device_type == 0)
    device_type = CL_DEVICE_TYPE_ALL;
  ClUint device_count = 0;
  result = get_device_ids(platform, device_type, 0, nullptr, &device_count);
  if (result != CL_SUCCESS || device_count == 0 || device_count > 128) {
    set_error(error, error_capacity,
              "OpenCL device count exceeds the stock Halide envelope");
    pm_dlclose(library);
    return 6;
  }
  std::vector<ClDevice> devices(device_count);
  result = get_device_ids(platform, device_type, device_count, devices.data(),
                          nullptr);
  if (result != CL_SUCCESS) {
    set_error(error, error_capacity, "OpenCL device discovery failed");
    pm_dlclose(library);
    return 6;
  }
  const char *selected = std::getenv("HL_GPU_DEVICE");
  identity->device_index = selected == nullptr ? -1 : std::atoi(selected);
  if (identity->device_index == -1 && device_count == 1) {
    identity->device_index = 0;
  } else if (identity->device_index == -1) {
    ClUint best_compute_units = 0;
    for (ClUint index = 0; index < device_count; ++index) {
      ClUint compute_units = 0;
      if (get_device_info(devices[index], CL_DEVICE_MAX_COMPUTE_UNITS,
                          sizeof(compute_units), &compute_units,
                          nullptr) == CL_SUCCESS &&
          compute_units >= best_compute_units) {
        identity->device_index = static_cast<int32_t>(index);
        best_compute_units = compute_units;
      }
    }
  }
  if (identity->device_index < 0 ||
      static_cast<ClUint>(identity->device_index) >= device_count) {
    set_error(error, error_capacity, "OpenCL device selection failed");
    pm_dlclose(library);
    return 6;
  }
  char device_name[256]{};
  char device_vendor[256]{};
  ClUlong actual_device_type = 0;
  ClDevice device = devices[identity->device_index];
  if (get_device_info(device, CL_DEVICE_NAME, sizeof(device_name), device_name,
                      nullptr) != CL_SUCCESS ||
      get_device_info(device, CL_DEVICE_VENDOR, sizeof(device_vendor),
                      device_vendor, nullptr) != CL_SUCCESS ||
      get_device_info(device, CL_DEVICE_TYPE, sizeof(actual_device_type),
                      &actual_device_type, nullptr) != CL_SUCCESS) {
    set_error(error, error_capacity, "OpenCL device identity query failed");
    pm_dlclose(library);
    return 7;
  }
  std::snprintf(identity->name, sizeof(identity->name), "%s", device_name);
  identity->uuid[0] = '\0';
  std::snprintf(identity->platform_name, sizeof(identity->platform_name), "%s",
                platform_name);
  std::snprintf(identity->platform_vendor, sizeof(identity->platform_vendor),
                "%s", platform_vendor);
  std::snprintf(identity->device_vendor, sizeof(identity->device_vendor), "%s",
                device_vendor);
  const char *type_name =
      (actual_device_type & CL_DEVICE_TYPE_GPU) != 0           ? "gpu"
      : (actual_device_type & CL_DEVICE_TYPE_CPU) != 0         ? "cpu"
      : (actual_device_type & CL_DEVICE_TYPE_ACCELERATOR) != 0 ? "accelerator"
                                                               : "other";
  std::snprintf(identity->device_type, sizeof(identity->device_type), "%s",
                type_name);
  pm_dlclose(library);
  return 0;
}

extern "C" int pm_u1_probe_metal(PmU1GpuIdentity *identity, char *error,
                                 size_t error_capacity) {
  if (identity == nullptr) {
    set_error(error, error_capacity, "identity output is null");
    return 1;
  }
#ifndef __APPLE__
  set_error(error, error_capacity, "Metal backend is only supported on macOS");
  return 2;
#else
  DynLib metal_lib = pm_dlopen("/System/Library/Frameworks/Metal.framework/Metal");
  if (metal_lib == nullptr) {
    set_error(error, error_capacity, pm_dlerror());
    return 2;
  }
  using CreateDeviceFn = void *(*)();
  auto create_device = load_symbol<CreateDeviceFn>(
      metal_lib, "Metal.framework", "MTLCreateSystemDefaultDevice", error,
      error_capacity);
  if (create_device == nullptr) {
    pm_dlclose(metal_lib);
    return 3;
  }
  void *device = create_device();
  if (device == nullptr) {
    set_error(error, error_capacity, "MTLCreateSystemDefaultDevice returned null");
    pm_dlclose(metal_lib);
    return 4;
  }
  using IdMsgSend = void *(*)(void *, SEL);
  using Utf8MsgSend = const char *(*)(void *, SEL);
  using U64MsgSend = uint64_t (*)(void *, SEL);
  using VoidMsgSend = void (*)(void *, SEL);

  auto send_id = reinterpret_cast<IdMsgSend>(objc_msgSend);
  auto send_utf8 = reinterpret_cast<Utf8MsgSend>(objc_msgSend);
  auto send_u64 = reinterpret_cast<U64MsgSend>(objc_msgSend);
  auto send_void = reinterpret_cast<VoidMsgSend>(objc_msgSend);

  const char *device_name = "Apple Metal GPU";
  void *ns_name = send_id(device, sel_registerName("name"));
  if (ns_name != nullptr) {
    const char *utf8 = send_utf8(ns_name, sel_registerName("UTF8String"));
    if (utf8 != nullptr && utf8[0] != '\0') {
      device_name = utf8;
    }
  }
  const uint64_t registry_id = send_u64(device, sel_registerName("registryID"));

  identity->device_index = 0;
  std::snprintf(identity->name, sizeof(identity->name), "%s", device_name);
  std::snprintf(identity->uuid, sizeof(identity->uuid), "%016llx",
                static_cast<unsigned long long>(registry_id));
  std::snprintf(identity->platform_name, sizeof(identity->platform_name),
                "Metal");
  std::snprintf(identity->platform_vendor, sizeof(identity->platform_vendor),
                "Apple");
  const char *vendor = "Apple";
  if (std::strstr(device_name, "AMD") != nullptr ||
      std::strstr(device_name, "Radeon") != nullptr) {
    vendor = "AMD";
  } else if (std::strstr(device_name, "Intel") != nullptr) {
    vendor = "Intel";
  }
  std::snprintf(identity->device_vendor, sizeof(identity->device_vendor), "%s",
                vendor);
  std::snprintf(identity->device_type, sizeof(identity->device_type), "gpu");

  send_void(device, sel_registerName("release"));
  pm_dlclose(metal_lib);
  return 0;
#endif
}

int run_candidate(uint32_t width, uint32_t height, uint32_t candidate_case,
                  float exposure, uint32_t samples,
                  const float *external_source, size_t external_source_values,
                  PmU1RenderMetrics *metrics, char *error,
                  size_t error_capacity) {
  if (metrics == nullptr || width == 0 || height == 0 || samples == 0 ||
      width > 4096 || height > 8192 || candidate_case > 5) {
    set_error(error, error_capacity, "invalid render arguments");
    return 10;
  }
  const uint64_t pixels =
      static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
  if (pixels > 25165824) {
    set_error(error, error_capacity,
              "render extent exceeds the U1 preview envelope");
    return 10;
  }
  const size_t expected_source_values = static_cast<size_t>(pixels) * 3;
  if (external_source != nullptr &&
      external_source_values != expected_source_values) {
    set_error(error, error_capacity, "external RGB-f32 source size mismatch");
    return 10;
  }
  try {
    auto source = Buffer<float>::make_interleaved(static_cast<int>(width),
                                                  static_cast<int>(height), 3);
    auto masks = Buffer<float>::make_interleaved(512, 512, 2);
    Buffer<float> detail_guide(512, 512);
    Buffer<float> dehaze_guide(512, 512);
    auto warp = Buffer<float>::make_interleaved(512, 512, 2);
    Buffer<float> curves(64, 4);
    Buffer<float> hsl_lut(64, 4);
    Buffer<float> color_lut(64, 4);
    Buffer<float> grading_lut(64, 4);
    Buffer<float> grain_table(256, 256);
    auto inpaint_atlas = Buffer<uint8_t>::make_interleaved(2048, 2048, 4);
    Buffer<float> patch_mask(512, 512);
    Buffer<float> face_mask(512, 512);
    Buffer<float> metadata(16384);
    Buffer<float> params(64);
    Buffer<uint32_t> output(static_cast<int>(width), static_cast<int>(height));

    uint64_t non_finite_inputs = 0;
    if (external_source == nullptr) {
      initialize_source(source, candidate_case, non_finite_inputs);
    } else {
      std::memcpy(source.data(), external_source,
                  expected_source_values * sizeof(float));
      for (size_t index = 0; index < expected_source_values; ++index) {
        if (!std::isfinite(external_source[index]))
          ++non_finite_inputs;
      }
    }
    masks.for_each_value(
        [&](float &value) { value = candidate_case == 4 ? 0.0f : 0.5f; });
    detail_guide.for_each_value([](float &value) { value = 0.35f; });
    dehaze_guide.for_each_value([](float &value) { value = 0.2f; });
    warp.for_each_value([](float &value) { value = 0.0f; });
    curves.for_each_value([](float &value) { value = 0.0f; });
    hsl_lut.for_each_value([](float &value) { value = 0.0f; });
    color_lut.for_each_value([](float &value) { value = 0.0f; });
    grading_lut.for_each_value([](float &value) { value = 0.0f; });
    for (int y = 0; y < grain_table.height(); ++y) {
      for (int x = 0; x < grain_table.width(); ++x) {
        grain_table(x, y) =
            static_cast<float>((x * 17 + y * 29) & 255) / 255.0f;
      }
    }
    inpaint_atlas.for_each_value([](uint8_t &value) { value = 0; });
    patch_mask.for_each_value([](float &value) { value = 0.0f; });
    face_mask.for_each_value([](float &value) { value = 0.0f; });
    metadata.for_each_value([](float &value) { value = 0.0f; });
    metadata(0) = 1.0f;
    metadata(1) = 0.35f;
    metadata(2) = 0.2f;
    for (int index = 0; index < params.width(); ++index) {
      params(index) = index == 0
                          ? exposure
                          : (static_cast<float>(index % 9) - 4.0f) * 0.05f;
    }
    params(1) = candidate_case == 2 ? 1.5f : 0.0f;

    source.set_host_dirty();
    masks.set_host_dirty();
    mark_host_dirty(detail_guide);
    mark_host_dirty(dehaze_guide);
    warp.set_host_dirty();
    mark_host_dirty(curves);
    mark_host_dirty(hsl_lut);
    mark_host_dirty(color_lut);
    mark_host_dirty(grading_lut);
    mark_host_dirty(grain_table);
    inpaint_atlas.set_host_dirty();
    mark_host_dirty(patch_mask);
    mark_host_dirty(face_mask);
    mark_host_dirty(metadata);
    mark_host_dirty(params);

    auto invoke = [&]() {
      return pm_u1_candidate(
          source.raw_buffer(), masks.raw_buffer(), detail_guide.raw_buffer(),
          dehaze_guide.raw_buffer(), warp.raw_buffer(), curves.raw_buffer(),
          hsl_lut.raw_buffer(), color_lut.raw_buffer(),
          grading_lut.raw_buffer(), grain_table.raw_buffer(),
          inpaint_atlas.raw_buffer(), patch_mask.raw_buffer(),
          face_mask.raw_buffer(), metadata.raw_buffer(), params.raw_buffer(),
          output.raw_buffer());
    };

    for (int warmup = 0; warmup < 3; ++warmup) {
      if (invoke() != 0 || output.device_sync() != 0 ||
          output.copy_to_host() != 0) {
        set_error(error, error_capacity, "Halide CUDA warmup failed");
        return 11;
      }
    }

    std::vector<double> submit_times;
    std::vector<double> device_sync_times;
    std::vector<double> readback_times;
    std::vector<double> total_times;
    submit_times.reserve(samples);
    device_sync_times.reserve(samples);
    readback_times.reserve(samples);
    total_times.reserve(samples);
    for (uint32_t sample = 0; sample < samples; ++sample) {
      params(0) = exposure;
      params.set_host_dirty();
      const auto begin = Clock::now();
      const int invoke_result = invoke();
      const auto submitted = Clock::now();
      const int sync_result =
          invoke_result == 0 ? output.device_sync() : invoke_result;
      const auto synchronized = Clock::now();
      const int readback_result =
          sync_result == 0 ? output.copy_to_host() : sync_result;
      const auto ready = Clock::now();
      if (readback_result != 0) {
        set_error(error, error_capacity, "Halide CUDA measured render failed");
        return 12;
      }
      submit_times.push_back(milliseconds(begin, submitted));
      device_sync_times.push_back(milliseconds(submitted, synchronized));
      readback_times.push_back(milliseconds(synchronized, ready));
      total_times.push_back(milliseconds(begin, ready));
    }

    uint64_t checksum = 0;
    long double luma_sum = 0.0;
    uint8_t min_channel = 255;
    uint8_t max_channel = 0;
    for (int y = 0; y < output.height(); ++y) {
      for (int x = 0; x < output.width(); ++x) {
        const uint32_t pixel = output(x, y);
        checksum = checksum * 1315423911u + pixel;
        const uint8_t red = static_cast<uint8_t>(pixel & 255u);
        const uint8_t green = static_cast<uint8_t>((pixel >> 8) & 255u);
        const uint8_t blue = static_cast<uint8_t>((pixel >> 16) & 255u);
        min_channel = std::min({min_channel, red, green, blue});
        max_channel = std::max({max_channel, red, green, blue});
        luma_sum += 0.2126L * red + 0.7152L * green + 0.0722L * blue;
      }
    }

    metrics->submit_p95_ms = percentile(submit_times, 0.95);
    metrics->submit_p99_ms = percentile(submit_times, 0.99);
    metrics->device_sync_p95_ms = percentile(device_sync_times, 0.95);
    metrics->readback_p95_ms = percentile(readback_times, 0.95);
    metrics->total_p95_ms = percentile(total_times, 0.95);
    metrics->total_p99_ms = percentile(total_times, 0.99);
    metrics->checksum = checksum;
    metrics->mean_luma = static_cast<double>(
        luma_sum / (static_cast<long double>(width) * height));
    metrics->min_channel = min_channel;
    metrics->max_channel = max_channel;
    std::memset(metrics->padding, 0, sizeof(metrics->padding));
    metrics->non_finite_inputs = non_finite_inputs;
    return checksum == 0 ? 13 : 0;
  } catch (const std::exception &exception) {
    set_error(error, error_capacity, exception.what());
    return 14;
  }
}

extern "C" int pm_u1_run(uint32_t width, uint32_t height,
                         uint32_t candidate_case, float exposure,
                         uint32_t samples, PmU1RenderMetrics *metrics,
                         char *error, size_t error_capacity) {
  return run_candidate(width, height, candidate_case, exposure, samples,
                       nullptr, 0, metrics, error, error_capacity);
}

extern "C" int pm_u1_run_external(uint32_t width, uint32_t height,
                                  const float *source_rgb, size_t source_values,
                                  uint32_t samples, PmU1RenderMetrics *metrics,
                                  char *error, size_t error_capacity) {
  return run_candidate(width, height, 1, 0.0f, samples, source_rgb,
                       source_values, metrics, error, error_capacity);
}
