#ifndef PM_SKIN_TEXTURE_H
#define PM_SKIN_TEXTURE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct PmEngine PmEngine;
typedef struct PmSkinTextureV1 {
    uint32_t size;     /* sizeof(PmSkinTextureV1) */
    uint32_t version;  /* 1 */
    float gloss, texture; /* -100..100 */
    float clarity;        /* 0..100 */
} PmSkinTextureV1;

/* Returns 0 on success, -1 on error. Render with NULL legacy adjustments. */
int32_t pm_engine_set_skin_texture_v1(PmEngine *handle, const PmSkinTextureV1 *input);

#ifdef __cplusplus
}
#endif
#endif
