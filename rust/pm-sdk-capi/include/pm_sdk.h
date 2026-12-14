#ifndef PIXELMASTER_SDK_V1_H
#define PIXELMASTER_SDK_V1_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(PM_SDK_CAPI_BUILD)
#  define PM_SDK_API __declspec(dllexport)
#elif defined(_WIN32)
#  define PM_SDK_API __declspec(dllimport)
#else
#  define PM_SDK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * PixelMaster SDK C ABI generation 1.
 *
 * Runtime requirements:
 *   Link/load pm_sdk_capi (.so / .dylib / .dll), and configure the SDK runtime,
 *   models and cache explicitly. The library calls the public Rust SDK; it does
 *   not contain another image pipeline. No Electron or desktop UI is required.
 *
 * Threading:
 *   Serialize ALL calls using the same session, including last_error and
 *   destruction. A session has mutable current-photo state. Do not call destroy
 *   while any operation or borrowed last_error use is outstanding. Separate
 *   sessions may be used on separate threads subject to runtime resource limits.
 *
 * Memory:
 *   Input strings are borrowed, NUL-terminated UTF-8, valid through the call.
 *   JSON metadata/error outputs are independently allocated by this library and
 *   must be freed exactly once by pm_sdk_v1_string_free (never libc free).
 *   Frame fields/data are read-only; release the entire frame exactly once via
 *   pm_sdk_v1_frame_free. Never free frame->data separately. Returned frames
 *   remain valid after another operation or session destruction.
 *   last_error is borrowed and survives until the next session operation or
 *   destruction. last_error itself does not clear it. Copy it to retain it.
 *   All free/destroy functions accept NULL. Double free and arbitrary/stale
 *   pointers are caller errors, not supported inputs. Rust panic guards cannot
 *   recover from invalid C pointers, allocation aborts, or process signals.
 *
 * Failure:
 *   Operations return a stable status code below. Failed outputs are NULL when
 *   a valid session and writable output were provided. Obtain per-session text
 *   using last_error. session_create/default_recipe use optional owned error
 *   outputs because they may fail without a session. Free error text normally.
 *   Successfully completing a session operation clears its previous last_error.
 */

typedef struct PmSdkSession PmSdkSession;
typedef int32_t PmSdkStatus;

enum {
    PM_SDK_OK = 0,
    PM_SDK_INVALID_ARGUMENT = 1,
    PM_SDK_INVALID_JSON = 2,
    PM_SDK_UNSUPPORTED_VERSION = 3,
    PM_SDK_ERROR = 4,
    PM_SDK_PANIC = 5
};

enum { PM_SDK_ABI_V1 = 1 };
enum { PM_SDK_PIXEL_RGBA8 = 1 };
enum { PM_SDK_COLOR_SRGB = 1 };

typedef struct PmSdkFrame {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t width;
    uint32_t height;
    uint64_t stride_bytes;
    uint64_t data_len;
    uint32_t pixel_format;
    uint32_t color_space;
    uint32_t origin_x;
    uint32_t origin_y;
    uint32_t full_width;
    uint32_t full_height;
    double gpu_ms;
    const uint8_t *data;
} PmSdkFrame;

/* Frame v1: top-left origin; tightly packed 8-bit R,G,B,A; straight alpha;
 * encoded sRGB RGB (NOT linear floats, HDR, or premultiplied pixels).
 * stride_bytes == width*4, data_len == stride_bytes*height.
 * For preview, origin=(0,0), full=(width,height): this is the preview image's
 * own extent, not the original photo dimensions (returned by open metadata).
 * For render_region, origin/full describe the native full render canvas.
 * Clients should verify abi_version and struct_size before reading frame data.
 */

PM_SDK_API uint32_t pm_sdk_v1_abi_version(void);

/* config JSON uses camelCase keys. All path values are UTF-8 strings or null:
 * {"renderBackend":"wgpu", "modelsDir":"/models",
 *  "cacheDir":"/cache", "ortLibrary":"/runtime/libonnxruntime.so",
 *  "backend":"cpu"}
 * wgpu is built/selected by default; explicit halide returns a retirement error.
 * backend defaults to cpu for AI analysis/retouch/RawNIND; rendering stays wgpu.
 * Explicit auto is preserved and remains subject to provider/resource checks.
 * Legacy cuda/metal/opencl selections are rejected. Removed runtimeDir and
 * workerPath fields are rejected as unknown JSON fields, including null.
 * Session::new applies SDK configuration validation. Error output is optional.
 */
PM_SDK_API PmSdkStatus pm_sdk_v1_session_create(
    const char *config_json,
    PmSdkSession **out_session,
    char **out_error);
PM_SDK_API void pm_sdk_v1_session_destroy(PmSdkSession *session);
PM_SDK_API const char *pm_sdk_v1_last_error(const PmSdkSession *session);

/* Obtain a complete serializable v1 recipe without models/workers. The stable
 * container is {"version":1,"params":{...},"curves":[...],"localCurves":{},
 * "dcpProfilePath":null}. Use this output as the initial recipe rather than
 * reconstructing undocumented parameter defaults in each language binding.
 */
PM_SDK_API PmSdkStatus pm_sdk_v1_default_recipe(char **out_json, char **out_error);

/* capabilities starts no GPU and loads no models. It reports SDK/ABI/recipe/
 * render/AOT/analysis versions, pixel/color contracts, cache/model configuration
 * and missing models. C v1 lists jpg, png and tiff in exportFormats. Its
 * hdrExport.supportedScopes is empty and renderBackends omit HDR export.
 * probe_backend starts/probes the configured renderer and reports actual device identity.
 */
PM_SDK_API PmSdkStatus pm_sdk_v1_capabilities(PmSdkSession *session, char **out_json);
PM_SDK_API PmSdkStatus pm_sdk_v1_probe_backend(PmSdkSession *session, char **out_json);
PM_SDK_API PmSdkStatus pm_sdk_v1_open(
    PmSdkSession *session, const char *path, char **out_json);
PM_SDK_API PmSdkStatus pm_sdk_v1_analyze(
    PmSdkSession *session, int32_t force, char **out_json);

/* force and neutral_compare must be exactly 0 or 1. Output dimensions must be
 * positive, fit signed 32-bit coordinates, and not exceed 100 megapixels.
 * Recipe numbers must be finite and fit f32; the public SDK validates the
 * recipe's semantic bounds and versions. A NULL recipe is invalid: request a
 * default recipe above or pass valid explicit recipe JSON.
 */
PM_SDK_API PmSdkStatus pm_sdk_v1_render_preview(
    PmSdkSession *session, const char *recipe_json,
    uint32_t max_width, uint32_t max_height, int32_t neutral_compare,
    PmSdkFrame **out_frame);
PM_SDK_API PmSdkStatus pm_sdk_v1_render_region(
    PmSdkSession *session, const char *recipe_json,
    uint32_t origin_x, uint32_t origin_y, uint32_t width, uint32_t height,
    int32_t neutral_compare, PmSdkFrame **out_frame);

/* export options: {"path":"/result.jpg","format":"jpg","quality":95}
 * Supported format spellings: jpg/jpeg/png/tiff/tif. quality must be 1..100;
 * it affects JPEG compression. Result metadata is the SDK ExportResult JSON.
 */
PM_SDK_API PmSdkStatus pm_sdk_v1_export(
    PmSdkSession *session, const char *recipe_json, const char *options_json,
    char **out_json);

PM_SDK_API void pm_sdk_v1_string_free(char *value);
PM_SDK_API void pm_sdk_v1_frame_free(PmSdkFrame *frame);

#ifdef __cplusplus
} /* extern "C" */
#endif

/* Fixed field offsets on supported 64-bit SDK hosts. Pointer width is an ABI
 * property: a 32-bit process cannot load a 64-bit SDK library. */
#if defined(__cplusplus) && __cplusplus >= 201103L
static_assert(offsetof(PmSdkFrame, stride_bytes) == 16, "PmSdkFrame stride layout");
static_assert(offsetof(PmSdkFrame, data_len) == 24, "PmSdkFrame length layout");
static_assert(offsetof(PmSdkFrame, gpu_ms) == 56, "PmSdkFrame timing layout");
static_assert(offsetof(PmSdkFrame, data) == 64, "PmSdkFrame pointer layout");
#  if INTPTR_MAX == INT64_MAX
static_assert(sizeof(PmSdkFrame) == 72, "PmSdkFrame size");
#  endif
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(offsetof(PmSdkFrame, stride_bytes) == 16, "PmSdkFrame stride layout");
_Static_assert(offsetof(PmSdkFrame, data_len) == 24, "PmSdkFrame length layout");
_Static_assert(offsetof(PmSdkFrame, gpu_ms) == 56, "PmSdkFrame timing layout");
_Static_assert(offsetof(PmSdkFrame, data) == 64, "PmSdkFrame pointer layout");
#  if INTPTR_MAX == INT64_MAX
_Static_assert(sizeof(PmSdkFrame) == 72, "PmSdkFrame size");
#  endif
#endif

#endif /* PIXELMASTER_SDK_V1_H */
