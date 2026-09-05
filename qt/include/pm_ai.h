#ifndef PM_AI_H
#define PM_AI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PmAnalyzer PmAnalyzer;

typedef struct PmAnalysisResult {
    uint32_t face_count;
    uint32_t person_count;
    uint32_t proxy_width;
    uint32_t proxy_height;
    double elapsed_ms;
    uint8_t *face_mask;
    uintptr_t face_mask_len;
    uint8_t *local_mask;
    uintptr_t local_mask_len;
    /* Packed source-relative ModelScope RGBA patches and count x 4 rects. */
    uint8_t *retouch_rgba;
    uintptr_t retouch_rgba_len;
    uint32_t *retouch_rects;
    uintptr_t retouch_rects_len;
    /* face_count x 4 normalized (0..1) boxes in source-image space: x0,y0,x1,y1 */
    float *face_boxes;
    uintptr_t face_boxes_len;
    /* person slot -> face index, -1 when unused */
    int32_t slot_faces[4];
} PmAnalysisResult;

typedef struct PmReshape {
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
} PmReshape;

typedef struct PmGeometry {
    float *values;
    uintptr_t len;
    uint32_t faces;
} PmGeometry;

PmAnalyzer *pm_analyzer_create(const char *models_dir);
void pm_analyzer_free(PmAnalyzer *handle);
const char *pm_analyzer_last_error(PmAnalyzer *handle);
PmAnalysisResult *pm_analyzer_analyze_path(PmAnalyzer *handle, const char *path);
PmAnalysisResult *pm_analyzer_analyze_path_refresh(PmAnalyzer *handle, const char *path);
void pm_analysis_result_free(PmAnalysisResult *result);
PmGeometry *pm_analyzer_build_geometry(PmAnalyzer *handle, int32_t active_face,
                                       const PmReshape *reshape);
void pm_geometry_free(PmGeometry *geometry);

#ifdef __cplusplus
}
#endif

#endif
