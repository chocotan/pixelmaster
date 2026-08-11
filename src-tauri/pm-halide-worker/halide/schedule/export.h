#pragma once

namespace pixelmaster::schedule {

// U7 may choose a different tile shape, but it must schedule the same U5 expression graph.
constexpr int kExportTileWidth = 32;
constexpr int kExportTileHeight = 8;

}  // namespace pixelmaster::schedule
