#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Stateless geometry only. source_width/height are already EXIF-oriented.
// crop_json is a NUL-terminated UTF-8 engine CropSettings object.
// The response is NUL-terminated JSON: {crop, affine, nativeSize, handles},
// where handles are 8 [normalized source x,y] pairs ordered NW,N,NE,E,SE,S,SW,W.
// On failure response contains {error}. No engine handle or RGB data is used.
// Returns 0 on success, -1 for invalid geometry/arguments, -2 if capacity is too small.
// Output must have at least 8192 bytes; smaller buffers safely return -2.
// Drag dx/dy are cumulative normalized SOURCE deltas from immutable drag-start.
// Handles: 0=move, 1=NW, 2=N, 3=NE, 4=E, 5=SE, 6=S, 7=SW, 8=W.
enum PmCropAction {
    PM_CROP_INSPECT = 0,
    PM_CROP_CONSTRAIN = 1,
    PM_CROP_ROTATE_CW = 2,
    PM_CROP_ROTATE_CCW = 3,
    PM_CROP_DRAG = 4
};
int32_t pm_crop_geometry_json(const char *crop_json, uint32_t source_width,
                              uint32_t source_height, int32_t action,
                              int32_t handle, double dx, double dy,
                              char *response, size_t capacity);

#ifdef __cplusplus
}
#endif
