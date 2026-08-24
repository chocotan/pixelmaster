#pragma once

namespace pixelmaster::schedule {

// U7 may choose a different tile shape, but it must schedule the same U5 expression graph.
constexpr int kExportTileWidth = 32;
constexpr int kExportTileHeight = 8;

// Same halo constraint as preview: 32x8 becomes 38x14=532 on OpenCL.
constexpr int kOpenClExportTileWidth = 8;
constexpr int kOpenClExportTileHeight = 8;

}  // namespace pixelmaster::schedule
