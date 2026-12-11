/** Pure helpers for visible-window + small-neighbor lazy thumbnail selection. */

export interface ThumbnailWindowRequest {
  visiblePaths: string[];
  neighborPaths: string[];
}

/** Compute ordered `[visible..., neighbors...]` paths inside a horizontal filmstrip viewport. */
export function computeHorizontalStripWindow(
  orderedPaths: readonly string[],
  scrollLeft: number,
  viewportWidth: number,
  itemPitchPx: number,
  overscanCount = 4,
): ThumbnailWindowRequest {
  if (orderedPaths.length === 0 || itemPitchPx <= 0) {
    return { visiblePaths: [], neighborPaths: [] };
  }
  const visibleStart = Math.max(0, Math.floor(scrollLeft / itemPitchPx));
  const visibleEnd = Math.min(
    orderedPaths.length - 1,
    Math.floor((scrollLeft + Math.max(viewportWidth, itemPitchPx)) / itemPitchPx),
  );
  const visiblePaths: string[] = [];
  for (let i = visibleStart; i <= visibleEnd; i++) {
    visiblePaths.push(orderedPaths[i]);
  }
  const neighborPaths: string[] = [];
  for (let offset = 1; offset <= overscanCount; offset++) {
    if (visibleEnd + offset < orderedPaths.length) {
      neighborPaths.push(orderedPaths[visibleEnd + offset]);
    }
    if (visibleStart - offset >= 0) {
      neighborPaths.push(orderedPaths[visibleStart - offset]);
    }
  }
  return { visiblePaths, neighborPaths };
}

/** Compute ordered `[visible..., neighbors...]` paths inside a vertical library grid viewport. */
export function computeGridWindow(
  orderedPaths: readonly string[],
  scrollTop: number,
  viewportHeight: number,
  viewportWidth: number,
  minCardWidthPx: number,
  rowPitchPx: number,
  gapPx = 12,
  overscanRows = 1,
): ThumbnailWindowRequest {
  if (orderedPaths.length === 0 || rowPitchPx <= 0) {
    return { visiblePaths: [], neighborPaths: [] };
  }
  const cols = Math.max(1, Math.floor((Math.max(viewportWidth, minCardWidthPx) + gapPx) / (minCardWidthPx + gapPx)));
  const totalRows = Math.ceil(orderedPaths.length / cols);
  const startRow = Math.max(0, Math.floor(scrollTop / rowPitchPx));
  const endRow = Math.min(
    totalRows - 1,
    Math.floor((scrollTop + Math.max(viewportHeight, rowPitchPx)) / rowPitchPx),
  );

  const visiblePaths: string[] = [];
  for (let row = startRow; row <= endRow; row++) {
    const begin = row * cols;
    const end = Math.min(orderedPaths.length, begin + cols);
    for (let i = begin; i < end; i++) {
      visiblePaths.push(orderedPaths[i]);
    }
  }

  const neighborPaths: string[] = [];
  for (let delta = 1; delta <= overscanRows; delta++) {
    for (const row of [endRow + delta, startRow - delta]) {
      if (row < 0 || row >= totalRows) continue;
      const begin = row * cols;
      const end = Math.min(orderedPaths.length, begin + cols);
      for (let i = begin; i < end; i++) {
        neighborPaths.push(orderedPaths[i]);
      }
    }
  }
  return { visiblePaths, neighborPaths };
}

/** Build deduplicated priority-ordered list of missing thumbnail paths. */
export function buildPrioritizedThumbnailQueue(
  sources: readonly ThumbnailWindowRequest[],
  existing: Readonly<Record<string, string>>,
  priorityPaths: readonly string[] = [],
): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  const push = (path: string | undefined) => {
    if (!path || existing[path] || seen.has(path)) return;
    seen.add(path);
    out.push(path);
  };
  for (const path of priorityPaths) push(path);
  for (const src of sources) {
    for (const path of src.visiblePaths) push(path);
  }
  for (const src of sources) {
    for (const path of src.neighborPaths) push(path);
  }
  return out;
}
