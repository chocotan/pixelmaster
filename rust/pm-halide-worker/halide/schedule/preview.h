#pragma once

namespace pixelmaster::schedule {

constexpr int kPreviewTileWidth = 16;
constexpr int kPreviewTileHeight = 16;

// The blemish detector adds a 5-pixel neighborhood around the shared source
// tile. Keep OpenCL workgroups small enough for conservative register/local
// memory limits; CUDA retains the qualified 16x16 preview schedule.
constexpr int kOpenClPreviewTileWidth = 4;
constexpr int kOpenClPreviewTileHeight = 4;

}  // namespace pixelmaster::schedule
