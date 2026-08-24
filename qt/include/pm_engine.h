/* PixelMaster engine C ABI - generated from src-tauri/engine/src/capi.rs */
#ifndef PM_ENGINE_H
#define PM_ENGINE_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

typedef struct PmEngine PmEngine;
typedef struct PmSource PmSource;

typedef struct PmFrame {
    uint8_t *rgba;
    uint32_t width;
    uint32_t height;
    uint32_t mip;
    double gpu_ms;
} PmFrame;

typedef struct PmBytes {
    uint8_t *data;
    uintptr_t len;
} PmBytes;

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
    float apply_curve; /* 1=apply tone curves, 0=bypass (pre-curve render) */
} PmAdjustments;

PmEngine *pm_engine_create(const char *worker_dir);
void pm_engine_free(PmEngine *handle);
const char *pm_engine_last_error(PmEngine *handle);

PmSource *pm_source_open(PmEngine *handle, const char *path);
PmSource *pm_source_retain(PmSource *handle);
void pm_source_free(PmSource *handle);
void pm_source_dimensions(PmSource *handle, uint32_t *width, uint32_t *height);
int pm_engine_load_source(PmEngine *handle, PmSource *source);
/* Returns 0 and writes as-shot Kelvin/tint for RAW sources, 1 otherwise. */
int pm_source_white_balance(PmSource *handle, float *kelvin, float *tint);
/* Upload tone-curve control points (0=master, 1=R, 2=G, 3=B); xy = pairs of
   interleaved (x, y) floats in 0..1. Returns 0 on success. */
int pm_engine_set_curve_points(PmEngine *handle, uint8_t channel,
                               const float *xy, uintptr_t pairs);

PmFrame *pm_engine_render(PmEngine *handle, uint32_t width, uint32_t height,
                          const PmAdjustments *adjustments);
int pm_engine_export_jpeg(PmEngine *handle, const char *path, uint8_t quality,
                          const PmAdjustments *adjustments);
int pm_engine_set_face_mask_rgba(PmEngine *handle, uint32_t width,
                                 uint32_t height, const uint8_t *data,
                                 uintptr_t len);
int pm_engine_set_local_mask_bank(PmEngine *handle, uint32_t width,
                                  uint32_t height, uint16_t channels,
                                  const uint8_t *data, uintptr_t len);
int pm_engine_set_geometry_anchors(PmEngine *handle, uint32_t faces,
                                   const float *data, uintptr_t len);
int pm_engine_clear_analysis_masks(PmEngine *handle);
void pm_frame_free(PmFrame *frame);

PmBytes *pm_thumbnail_jpeg(const char *path, uint32_t max_dim);
void pm_bytes_free(PmBytes *bytes);

#ifdef __cplusplus
}
#endif

#endif /* PM_ENGINE_H */
