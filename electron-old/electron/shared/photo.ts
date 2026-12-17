import type { AdjustParams, CurveBank } from "./recipe";

export interface BackendInfo {
  backend: string;
  deviceName: string;
  workerPath: string;
  ptxTarget: string;
}

export interface LoadedPhotoInfo {
  path: string;
  width: number;
  height: number;
  format: string;
  camera: string;
  cameraMake: string;
  cameraModel: string;
  isRaw: boolean;
  lens: string;
  iso: string;
  aperture: string;
  shutter: string;
  focal: string;
  exposureBias: number;
  asShotWb: number[] | null;
  rawDenoiseReady?: boolean;
  rawDenoiseUnavailableReason?: string | null;
  /** Content digest of the opened source bytes from SDK (opaque source identity). */
  sourceSha256?: string | null;
  /** Analysis restored from the persistent cache for this photo, if any. */
  aiAnalysis?: AiAnalysisSummary | null;
}

export interface DcpProfileInfo {
  id: string;
  name: string;
  cameraModel: string;
  path: string;
  matched: boolean;
  dualIlluminant: boolean;
  hasHueSat: boolean;
  hasLookTable: boolean;
  hasToneCurve: boolean;
}

export interface AiAnalysisSummary {
  sourceWidth: number;
  sourceHeight: number;
  proxyWidth: number;
  proxyHeight: number;
  facesCount: number;
  posesCount: number;
  hasMasks: boolean;
  /** True when no model ran and the result came from the persistent cache. */
  fromCache: boolean;
  warnings: string[];
}

export interface ProjectSummary {
  path: string;
  name: string;
  photoCount: number;
  coverPath?: string | null;
}

export interface PresetItem {
  path: string;
  name: string;
  paramsJson: string;
  curvesJson: string;
}

export interface PhotoRecord {
  path: string;
  params: AdjustParams;
  curves: CurveBank;
  localCurves?: Record<string, CurveBank>;
  dcpProfilePath?: string | null;
  customMasks?: unknown;
  manualLiquify?: string | null;
  manualRepair?: string | null;
}
