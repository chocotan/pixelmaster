import type { ExportFormat } from "./exportTypes";

export interface ExportTaskRecord {
  id: string;
  /** One-based position in the original submission, independent of retained history. */
  batchIndex?: number;
  batchTotal?: number;
  photoPath?: string;
  fileName: string;
  outDir?: string;
  outPath?: string;
  format?: ExportFormat;
  status: 'queued' | 'running' | 'done' | 'error' | 'canceled';
  progress?: number;
  stage?: string;
  detail: string;
  width?: number;
  height?: number;
  ms?: number;
  bytesWritten?: number;
  createdAt?: number;
}

export interface ExportQueueSnapshot {
  items: ExportTaskRecord[];
  /** All running and queued jobs, including later submissions. */
  activeCount: number;
  /** Success and error counts for the current batch, or the latest one while idle. */
  doneCount: number;
  errorCount: number;
  batchCompleted?: {
    succeeded: number;
    failed: number;
    canceled: number;
    lastOutDir: string | null;
  } | null;
}

export interface PrepProgressSnapshot {
  projectEpoch: number;
  running: boolean;
  total: number;
  completed: number;
  skipped: number;
  failed: number;
  currentPhoto: string | null;
}

export interface SyncPrebakeSnapshot {
  projectEpoch: number;
  running: boolean;
  mode: 'idle' | 'fastPalette' | 'fullPortrait';
  total: number;
  completed: number;
}

export interface EffectPyramidPreviewFrame {
  maxEdge: number;
  width: number;
  height: number;
  rgba: Uint8Array;
}

export interface SyncPrebakeTargetInput {
  photoPath: string;
  targetEpoch: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMaskDigestHex?: string | null;
  hasAuxiliaryState?: boolean;
}

export interface SyncPrebakeRequest {
  projectEpoch: number;
  sourceParamsJson: string;
  sourceCurvesJson: string | null;
  sourceLocalCurvesJson: string | null;
  sourceDcpProfilePath: string | null;
  hasCustomMasks: boolean;
  hasManualTools: boolean;
  targets: SyncPrebakeTargetInput[];
}

export interface PrepareProjectRequest {
  projectEpoch: number;
  photoPaths: string[];
  includeAnalysis: boolean;
}

export interface EffectPyramidRequest extends SyncPrebakeTargetInput {
  maxEdge: number;
}
