import type { AdjustParams } from "./recipe";
import type { RenderVersion } from "./renderProtocol";

export interface RenderStageTimings extends Record<string, unknown> {
  schedulerWaitMs?: number;
  lockWaitMs: number;
  prepareMs: number;
  cacheKeyMs?: number;
  cacheRestoreMs?: number;
  cachePersistMs?: number;
  l1Ms: number;
  ortMs: number;
  cpuComposeMs: number;
  backendWallMs: number;
  wgpuMs?: number | null;
  l3TransferMs: number;
  readbackMs?: number | null;
  histogramMs: number;
  totalNativeMs: number;
  cacheStatus: string;
  stageHits?: number;
  stageMisses?: number;
  draftEvictions?: number;
  gpuHits?: number | null;
  gpuDispatches?: number | null;
  gpuDirtyMask?: number | null;
  outputWidth?: number | null;
  outputHeight?: number | null;
  provider?: string | null;
  deviceName?: string | null;
}

export interface LocalOverlayFrame extends RenderVersion {
  width: number;
  height: number;
  rgba: Uint8Array;
  version?: number;
  paramsJson?: string;
  paramsGeometry?: AdjustParams;
}

export interface RenderFrame extends RenderVersion {
  timings?: RenderStageTimings;
  width: number;
  height: number;
  rgba: Uint8Array;
  gpuMs: number;
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
}

export interface RegionFrame extends RenderVersion {
  timings?: RenderStageTimings;
  originX: number;
  originY: number;
  width: number;
  height: number;
  pixelWidth?: number;
  pixelHeight?: number;
  fullWidth: number;
  fullHeight: number;
  rgba: Uint8Array;
  gpuMs: number;
}
