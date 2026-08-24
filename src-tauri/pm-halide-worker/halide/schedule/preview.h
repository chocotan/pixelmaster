#pragma once

namespace pixelmaster::schedule {

constexpr int kPreviewTileWidth = 16;
constexpr int kPreviewTileHeight = 16;

// AMD OpenCL (e.g. gfx1035) reports CL_DEVICE_MAX_WORK_GROUP_SIZE=256.
// U5 stages sampled into GPUShared with a +6 halo, so 16x16 becomes 22x22=484.
constexpr int kOpenClPreviewTileWidth = 8;
constexpr int kOpenClPreviewTileHeight = 8;

}  // namespace pixelmaster::schedule
