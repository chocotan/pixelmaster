#pragma once

namespace pixelmaster::schedule {

// U7 may choose a different tile shape, but it must schedule the same U5 expression graph.
constexpr int kExportTileWidth = 16;
constexpr int kExportTileHeight = 8;

// Match the conservative OpenCL preview workgroup now that blemish removal
// adds a 5-pixel neighborhood. CUDA retains its qualified export schedule.
constexpr int kOpenClExportTileWidth = 4;
constexpr int kOpenClExportTileHeight = 4;

}  // namespace pixelmaster::schedule
