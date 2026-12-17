import type { PixelMasterElectronApi } from "../../shared/desktopApi";
export type * from "../../shared/recipe";
export type * from "../../shared/photo";
export type * from "../../shared/frames";
export type * from "../../shared/exportTypes";
export type * from "../../shared/tasks";
export type * from "../../shared/renderProtocol";
export type * from "../../shared/desktopApi";

export type InspectorTab =
  | 'adjust'
  | 'portrait'
  | 'clothes'
  | 'background'
  | 'crop'
  | 'aiCreative'
  | 'history';
export type AdjustSubMode = 'full' | 'local';
export type CanvasToolMode = 'none' | 'liquify' | 'remove';
export type WorkspaceMode = 'library' | 'retouch';
export type PhotoPickFlag = 'pending' | 'picked' | 'rejected';
export type CropOverlayGuide = 'thirds' | 'grid' | 'diagonal' | 'golden' | 'none';
export type AiCreativeSubMode = 'object' | 'passerby';

export interface PasserbyCandidate {
  id: number;
  bboxNorm: [number, number, number, number];
  subjectScore: number;
  isPasserby: boolean;
  depthScore: number;
  areaRatio: number;
  hasFace: boolean;
}

export interface AiCreativeRuntimeState {
  busy: boolean;
  hint: string | null;
  overlayDataUrl: string | null;
  hasMask: boolean;
  objectBox: [number, number, number, number] | null;
  objectPoints: Array<{ x: number; y: number; positive: boolean }>;
  objectIou: number | null;
  passerbyScanned: boolean;
  passerbyApplied: boolean;
  passerbyCandidates: PasserbyCandidate[];
  selectedPasserbyIds: number[];
}

export interface PhotoMetaState {
  rating: number;
  flag: PhotoPickFlag;
}

export type PhotoProgressStage =
  | 'idle'
  | 'proxy_visible'
  | 'source_ready'
  | 'analysis_ready'
  | 'exact_preview_ready';

declare global {
  interface Window {
    pixelmaster: PixelMasterElectronApi;
  }
}
