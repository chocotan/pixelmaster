/* PixelMaster engine C ABI.
 *
 * Thread contract: calls using the same PmEngine must be serialized by the
 * caller. The Qt client enforces this in CanvasPanel's per-engine queue.
 */

#ifndef PM_ENGINE_H
#define PM_ENGINE_H

/* Fixed native ABI declaration; layout assertions are checked against Rust capi.rs. */

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>

#define LOCAL_ADJUSTMENT_MASKS 6

#define LOCAL_ADJUSTMENT_SEMANTICS 17

#define LOCAL_ADJUSTMENT_RECORDS 110

#define LOCAL_ADJUSTMENT_VALUES 12

#define LOCAL_ADJUSTMENT_BANK_LEN (LOCAL_ADJUSTMENT_RECORDS * LOCAL_ADJUSTMENT_VALUES)

#define LOCAL_HSL_BANK_LEN (LOCAL_ADJUSTMENT_RECORDS * 24)

#define LOCAL_CURVE_ACTIVE_LEN LOCAL_ADJUSTMENT_RECORDS





#define PM_LOCAL_ADJUSTMENT_SEMANTICS 17

#define PM_LOCAL_ADJUSTMENT_PERSON_SLOTS 4

#define PM_LOCAL_ADJUSTMENT_RECORDS 110

#define PM_LOCAL_ADJUSTMENT_VALUES 12

#define PM_LOCAL_ADJUSTMENT_HSL_VALUES 24

#define PM_FRAME_SIZE 32

#define PM_BYTES_SIZE 16

#define PM_ADJUSTMENTS_SIZE 16548

#define PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET 220

#define PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET 5500

#define PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET 16060

#define PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET 16256

typedef struct PmEngine {
  uint8_t _private[0];
} PmEngine;

typedef struct PmSource {
  uint8_t _private[0];
} PmSource;

typedef struct PmFrame {
  uint8_t *rgba;
  uint32_t width;
  uint32_t height;
  uint32_t mip;
  double gpu_ms;
} PmFrame;

typedef struct PmAdjustments {
  float exposure;
  float contrast;
  float highlights;
  float shadows;
  float whites;
  float blacks;
  float brightness;
  float kelvin;
  float tint;
  float saturation;
  float vibrance;
  float texture;
  float clarity;
  float dehaze;
  float sharpen;
  float sharpen_radius;
  float sharpen_detail;
  float hsl[24];
  float lt_mask;
  float lt_semantic;
  float lt_exposure;
  float lt_contrast;
  float lt_brightness;
  float lt_highlights;
  float lt_shadows;
  float lt_whites;
  float lt_blacks;
  float lt_texture;
  float lt_clarity;
  float lt_dehaze;
  float lt_vibrance;
  float lt_saturation;
  float lt_adjustment_bank[LOCAL_ADJUSTMENT_BANK_LEN];
  float lt_hsl_bank[LOCAL_HSL_BANK_LEN];
  uint8_t lt_curve_active[LOCAL_CURVE_ACTIVE_LEN];
  float skin_smooth;
  float blemish;
  float keep_texture;
  float deoil;
  float skin_texture;
  float skin_glow;
  float skin_whiten;
  float skin_ruddy;
  float face_bright;
  float face_skin_uniform;
  float face_slim;
  float face_small;
  float v_face;
  float chin_len;
  float chin_sharp;
  float eye_size;
  float eye_dist;
  float nose_size;
  float mouth_size;
  float mouth_width;
  /*
   1 = apply tone curves (default), 0 = bypass (pre-curve reference).
   */
  float apply_curve;
  /* Independent neutral-gray depth; skin_smooth keeps PortraitureCPU. */
  float neutral_gray_stereoscopic;
  float body_skin_uniform;
  float dark_circle;
  float teeth_white;
  float eye_bright;
  float eye_red;
  float teeth_brightness;
  float teeth_desaturation;
  float skin_temperature;
  float skin_tint;
  uint32_t extended_flags;
  float sharpen_masking;
  float noise_reduction;
  float noise_reduction_detail;
  float noise_reduction_contrast;
  float color_noise;
  float color_noise_detail;
  float color_noise_smoothness;
  float ai_denoise_amount;
  float vignette;
  float vignette_mid;
  float vignette_style;
  float vignette_feather;
  float vignette_roundness;
  float vignette_highlights;
  float grain_amount;
  float grain_size;
  float grain_roughness;
  float calib_rh;
  float calib_rs;
  float calib_gh;
  float calib_gs;
  float calib_bh;
  float calib_bs;
  float bw_enabled;
  float bw_mix[8];
  float color_grading[12];
  float grading_blending;
  float grading_balance;
  float parametric_regions[4];
  float distortion;
  float chromatic_aberration;
  float keystone_v;
  float keystone_h;
  float silkworm;
  float body_slim;
  float long_legs;
  float fade;
  float soft_glow;
  float portrait_blur;
  float color_dispersion;
  float radial_blur;
} PmAdjustments;

typedef struct PmBytes {
  uint8_t *data;
  uintptr_t len;
} PmBytes;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

struct PmAdjustments pm_adjustments_default(void);

/*
 Spawn the engine with automatic backend selection (CUDA → OpenCL → CPU).

 `worker_dir` must contain the three backend worker executables produced by
 `scripts/build-halide-backend-workers.sh`.

 # Safety
 `worker_dir` must be a valid UTF-8 path or NULL. Caller owns the returned
 handle and must release it with `pm_engine_free`.
 */
struct PmEngine *pm_engine_create(const char *worker_dir);

/*
 # Safety
 `handle` must originate from `pm_engine_create` and not be freed twice.
 */
void pm_engine_free(struct PmEngine *handle);

/*
 Return the last error message, or NULL.

 # Safety
 `handle` must be a live engine handle.
 */
const char *pm_engine_last_error(struct PmEngine *handle);

/*
 Replace the complete parameter JSON document (AdjustParams camelCase keys).
 Omitted known fields use defaults; unknown keys, including nested keys, survive
 reads and compatibility-struct edits. Invalid input returns -1, preserves the
 previous document, and sets pm_engine_last_error. Input is borrowed for this call.
 The caller must provide a valid NUL-terminated UTF-8 string and a live handle.
 All calls on the same engine, including JSON get/set, must be serialized.
 */
int32_t pm_engine_set_params_json(struct PmEngine *handle, const char *json);

/*
 Return the complete parameter document as owned UTF-8 bytes (not NUL-terminated).
 The snapshot is independent of future engine calls. Free it with pm_bytes_free.
 Returns NULL on error or a NULL handle. Calls on one handle must be serialized.
 */
struct PmBytes *pm_engine_get_params_json(struct PmEngine *handle);

/*
 Decode a photo (RAW or raster) into an engine source handle.

 # Safety
 `path` must be valid UTF-8. The returned handle belongs to the caller and
 must be freed with `pm_source_free` after `pm_engine_load_source` succeeds.
 */
struct PmSource *pm_source_open(struct PmEngine *handle, const char *path);

/*
 Retain a source for background native analysis.

 # Safety
 `handle` must be a live source handle. The returned handle is independently
 owned and must be released with `pm_source_free`.
 */
struct PmSource *pm_source_retain(struct PmSource *handle);

/*
 # Safety
 `handle` must be a live source handle.
 */
void pm_source_free(struct PmSource *handle);

/*
 Source pixel dimensions.

 # Safety
 `handle` must be a live source handle.
 */
void pm_source_dimensions(struct PmSource *handle, uint32_t *width, uint32_t *height);

/*
 As-shot white balance. Returns 0 and writes Kelvin/tint when the source
 carries camera white balance (RAW), otherwise returns 1.

 # Safety
 `handle` must be a live source handle; out pointers must be writable.
 */
int32_t pm_source_white_balance(struct PmSource *handle, float *kelvin, float *tint);

/*
 Attach a decoded source to the engine. Returns 0 on success.

 # Safety
 Both handles must be alive. `source` remains caller-owned after the call.
 */
int32_t pm_engine_load_source(struct PmEngine *handle, struct PmSource *source);

/*
 Restart an unavailable worker and replay the active source and sidecars.
 Returns 0 on success.

 # Safety
 `handle` must be a live engine.
 */
int32_t pm_engine_retry_renderer(struct PmEngine *handle);

/*
 Upload tone-curve control points for one channel (0=master, 1=R, 2=G,
 3=B). `xy` holds `pairs` interleaved (x, y) floats in 0..1. Fewer than 2
 points resets the channel to linear. Returns 0 on success.

 # Safety
 `handle` must be a live engine; `xy` must reference `pairs * 2` floats.
 */
int32_t pm_engine_set_curve_points(struct PmEngine *handle,
                                   uint8_t channel,
                                   const float *xy,
                                   uintptr_t pairs);

/*
 Upload one local canonical record's curve (record 0..109, channel 0=master,
 1..3=RGB). The LUT remains fixed-size in the worker sidecar.
 */
int32_t pm_engine_set_local_curve_points(struct PmEngine *handle,
                                         uint8_t record,
                                         uint8_t channel,
                                         const float *xy,
                                         uintptr_t pairs);

/*
 Upload a custom U8 source-resolution mask bank with at most eight channels.
 */
int32_t pm_engine_set_custom_mask_bank(struct PmEngine *handle,
                                       uint32_t width,
                                       uint32_t height,
                                       uint16_t channels,
                                       const uint8_t *data,
                                       uintptr_t len);

/*
 Render the current source at the given size. Caller frees with
 `pm_frame_free`. Returns NULL on failure.

 # Safety
 `handle` must be a live engine. NULL adjustments uses the JSON state;
 non-NULL adjustments overlays only PmAdjustments fields into that state.
 */
int32_t pm_engine_output_size(struct PmEngine *handle,
                              const struct PmAdjustments *adjustments,
                              uint32_t *width, uint32_t *height);

struct PmFrame *pm_engine_render(struct PmEngine *handle,
                                 uint32_t width,
                                 uint32_t height,
                                 const struct PmAdjustments *adjustments);

/*
 Export the current source as a full-resolution JPEG. Returns 0 on success.

 # Safety
 `handle` must be live, `path` must be valid UTF-8, and `adjustments` may be NULL.
 */
int32_t pm_engine_export_jpeg(struct PmEngine *handle,
                              const char *path,
                              uint8_t quality,
                              const struct PmAdjustments *adjustments);

/*
 Upload the analyzer's face RGBA sidecar to the current engine source.

 # Safety
 `data` must reference exactly `width * height * 4` bytes for this call.
 */
int32_t pm_engine_set_face_mask_rgba(struct PmEngine *handle,
                                     uint32_t width,
                                     uint32_t height,
                                     const uint8_t *data,
                                     uintptr_t len);

/*
 Upload a person-major local semantic mask bank.

 # Safety
 `data` must reference exactly `width * height * channels` bytes for this call.
 */
int32_t pm_engine_set_local_mask_bank(struct PmEngine *handle,
                                      uint32_t width,
                                      uint32_t height,
                                      uint16_t channels,
                                      const uint8_t *data,
                                      uintptr_t len);

/*
 Upload cached ModelScope repair ROIs. Large source ROIs are split into the
 existing bounded 1024px inpaint-atlas patches.

 # Safety
 `rects` contains count x [x,y,width,height]; `rgba` concatenates each RGBA8 patch.
 */
int32_t pm_engine_set_retouch_patches(struct PmEngine *handle,
                                      uint32_t count,
                                      const uint32_t *rects,
                                      uintptr_t rects_len,
                                      const uint8_t *rgba,
                                      uintptr_t rgba_len);

int32_t pm_engine_set_geometry_anchors(struct PmEngine *handle,
                                       uint32_t faces,
                                       const float *data,
                                       uintptr_t len);

int32_t pm_engine_clear_analysis_masks(struct PmEngine *handle);

/*
 Extract a bounded JPEG thumbnail without loading a render worker.

 # Safety
 `path` must be valid UTF-8. Caller frees the result with `pm_bytes_free`.
 */
struct PmBytes *pm_thumbnail_jpeg(const char *path, uint32_t max_dim);

/*
 # Safety
 `bytes` must originate from pm_thumbnail_jpeg or pm_engine_get_params_json;
 its fields must be unchanged, and it must not be freed twice.
 */
void pm_bytes_free(struct PmBytes *bytes);

/*
 # Safety
 `frame` must originate from `pm_engine_render` and not be freed twice.
 */
void pm_frame_free(struct PmFrame *frame);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  /* PM_ENGINE_H */

#ifdef __cplusplus
static_assert(sizeof(PmFrame) == PM_FRAME_SIZE);
static_assert(sizeof(PmBytes) == PM_BYTES_SIZE);
static_assert(sizeof(PmAdjustments) == PM_ADJUSTMENTS_SIZE);
static_assert(offsetof(PmAdjustments, lt_adjustment_bank) ==
              PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET);
static_assert(offsetof(PmAdjustments, lt_hsl_bank) == PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET);
static_assert(offsetof(PmAdjustments, lt_curve_active) == PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET);
static_assert(offsetof(PmAdjustments, neutral_gray_stereoscopic) == PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET);
static_assert(offsetof(PmAdjustments, eye_red) == 16276);
static_assert(offsetof(PmAdjustments, teeth_brightness) == 16280);
static_assert(offsetof(PmAdjustments, teeth_desaturation) == 16284);
static_assert(offsetof(PmAdjustments, skin_temperature) == 16288);
static_assert(offsetof(PmAdjustments, skin_tint) == 16292);
static_assert(offsetof(PmAdjustments, extended_flags) == 16296);
static_assert(offsetof(PmAdjustments, radial_blur) == 16544);
#endif
