#ifndef PM_AI_H
#define PM_AI_H

#include <stdint.h>
#include <stddef.h>

/* Calls on one analyzer, including last_error and geometry, must be serialized.
 * Input UTF-8 strings and PmReshape are borrowed for the call. Results are owned
 * by the caller and released exactly once with the matching free function;
 * do not modify the returned pointer/length/extent fields. Last-error strings
 * are borrowed until the next call on that analyzer. All free functions accept NULL.
 */
#define PM_ANALYSIS_RESULT_SIZE 120
#define PM_RESHAPE_SIZE 44
#define PM_GEOMETRY_SIZE 24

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
    float body_slim;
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
static_assert(sizeof(PmAnalysisResult) == PM_ANALYSIS_RESULT_SIZE);
static_assert(offsetof(PmAnalysisResult, face_mask) == 24);
static_assert(offsetof(PmAnalysisResult, slot_faces) == 104);
static_assert(sizeof(PmReshape) == PM_RESHAPE_SIZE);
static_assert(sizeof(PmGeometry) == PM_GEOMETRY_SIZE);
#else
_Static_assert(sizeof(PmAnalysisResult) == PM_ANALYSIS_RESULT_SIZE, "PmAnalysisResult ABI");
_Static_assert(offsetof(PmAnalysisResult, face_mask) == 24, "PmAnalysisResult face_mask ABI");
_Static_assert(offsetof(PmAnalysisResult, slot_faces) == 104, "PmAnalysisResult slot_faces ABI");
_Static_assert(sizeof(PmReshape) == PM_RESHAPE_SIZE, "PmReshape ABI");
_Static_assert(sizeof(PmGeometry) == PM_GEOMETRY_SIZE, "PmGeometry ABI");
#endif

#endif
