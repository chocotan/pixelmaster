export type ExportFormat = 'jpg' | 'png' | 'tiff' | 'exr';

export const EXR_HDR_REQUIREMENT = 'EXR 需要启用 HDR，最大曝光范围须为 0–5 EV。请在调色面板开启 HDR，或选择 JPEG / PNG / TIFF。';

export function isExportFormat(value: unknown): value is ExportFormat {
  return value === 'jpg' || value === 'png' || value === 'tiff' || value === 'exr';
}

export function hasActiveHdr(params: { hdrEnabled?: unknown; hdrMaxEv?: unknown }): boolean {
  return params.hdrEnabled === true && typeof params.hdrMaxEv === 'number' &&
    Number.isFinite(params.hdrMaxEv) && params.hdrMaxEv >= 0 && params.hdrMaxEv <= 5;
}

export interface ExportJobInput {
  photoPath: string;
  outDir: string;
  format: ExportFormat;
  quality: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMasksDocJson: string | null;
  customMasksCropJson: string | null;
  manualLiquify: string | null;
  manualRepair: string | null;
  /** Optional known source content digest verified by the export worker right after opening the source. */
  expectedSourceSha256?: string | null;
}

export interface ExportPhotoRequest {
  outPath: string;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  format: string;
  quality: number;
  dcpProfilePath?: string | null;
}
