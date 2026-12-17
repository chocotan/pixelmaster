import type { ExportPhotoRequest, ExportJobInput } from "./exportTypes";
import type { AiAnalysisSummary, BackendInfo, DcpProfileInfo, LoadedPhotoInfo, PresetItem, ProjectSummary } from "./photo";
import type { LocalOverlayFrame, RegionFrame, RenderFrame } from "./frames";
import type { SyncPrebakeRequest, PrepareProjectRequest, EffectPyramidRequest, ExportQueueSnapshot, PrepProgressSnapshot, SyncPrebakeSnapshot, EffectPyramidPreviewFrame } from "./tasks";
import type { WarpGridRequest, GlobalHistogramRequest, GlobalHistogramResult, LocalOverlayRequest, RenderPreviewRequest,
  RenderRegionRequest, RenderViewportFrame, RenderViewportRequest, WarpGridOutput } from "./renderProtocol";

export interface PixelMasterElectronApi {
  getStartupPhoto(): Promise<string | null>;
  getStartupPhotos?(): Promise<string[]>;
  probeBackend(): Promise<BackendInfo>;
  defaultParamsJson(): Promise<string>;
  loadPhoto(photoPath: string): Promise<LoadedPhotoInfo>;
  /** `force` re-runs the models and overwrites the cached analysis. */
  analyzePhoto(force?: boolean): Promise<AiAnalysisSummary>;
  isViewportPortAttached?(): boolean;
  requestViewportTransfer?(requestId: number, req: RenderViewportRequest): boolean;
  renderViewport?(req: RenderViewportRequest): Promise<RenderViewportFrame>;
  computeGlobalHistogram?(req: GlobalHistogramRequest): Promise<GlobalHistogramResult>;
  renderPreview(req: RenderPreviewRequest): Promise<RenderFrame>;
  renderRegion(req: RenderRegionRequest): Promise<RegionFrame>;
  getLocalOverlay(mask: number, semantic: number, request?: LocalOverlayRequest): Promise<LocalOverlayFrame | null>;
  getCustomMaskOverlay?(docJson: string, slot: number, request: LocalOverlayRequest): Promise<LocalOverlayFrame | null>;
  applyCustomMasks(docJson: string, cropJson: string | null): Promise<boolean>;
  pickCustomMaskSample?(nx: number, ny: number, paramsJson: string): Promise<number[]>;
  applyRemove(opJson: string): Promise<number>;
  liquifyCommand(cmdJson: string): Promise<string>;
  liquifyFreezeOverlay(request: LocalOverlayRequest): Promise<LocalOverlayFrame | null>;
  liquifyWarpGrid(maxEdge?: number): Promise<{ width: number; height: number; data: Uint8Array } | null>;
  computeWarpGrid(req: WarpGridRequest): Promise<WarpGridOutput | null>;
  repairCommand(cmdJson: string): Promise<string>;
  aiRemoveCommand(cmdJson: string): Promise<string>;
  autoStraighten(paramsJson: string): Promise<number>;
  autoPerspective(
    paramsJson: string,
    mode: 'auto' | 'vertical' | 'horizontal',
  ): Promise<{ straighten: number; keystoneV: number; keystoneH: number }>;
  pickPointColor(nx: number, ny: number, paramsJson: string): Promise<number[]>;
  exportPhoto(req: ExportPhotoRequest): Promise<{ outPath: string; width: number; height: number; ms: number; bytesWritten: number }>;
  listDcpProfiles(cameraMake?: string | null, cameraModel?: string | null): Promise<DcpProfileInfo[]>;
  listDcpProfileDirs(): Promise<string[]>;
  addDcpProfileDir(dir: string): Promise<string[]>;
  removeDcpProfileDir(dir: string): Promise<string[]>;
  importDcpProfileFiles(paths: string[]): Promise<DcpProfileInfo[]>;
  setDcpProfile(dcpPath: string | null, amount: number): Promise<boolean>;
  getDcpProfileEvidence?(dcpPath: string): Promise<string | null>;
  readThumbnail(photoPath: string, maxEdge?: number): Promise<string>;
  prewarmStartupModels?(): Promise<boolean>;
  scheduleRawWindow?(libraryPaths: string[], activeIndex: number): Promise<boolean>;
  cancelRawWindow?(): Promise<boolean>;
  loadEffectPyramidPreview?(req: EffectPyramidRequest): Promise<EffectPyramidPreviewFrame | null>;
  syncPrebakeEnqueue?(req: SyncPrebakeRequest): Promise<SyncPrebakeSnapshot>;
  syncPrebakeInvalidate?(photoPaths: string[]): Promise<number>;
  syncPrebakeInvalidateProject?(): Promise<number>;
  syncPrebakeGetState?(): Promise<SyncPrebakeSnapshot>;
  prepStartProject?(req: PrepareProjectRequest): Promise<PrepProgressSnapshot>;
  prepCancelProject?(): Promise<PrepProgressSnapshot>;
  prepGetState?(): Promise<PrepProgressSnapshot>;
  onPrepEvent?(cb: (snapshot: PrepProgressSnapshot) => void): () => void;
  onSyncPrebakeEvent?(cb: (snapshot: SyncPrebakeSnapshot) => void): () => void;
  listProjects(): Promise<ProjectSummary[]>;
  createProject(name: string): Promise<string>;
  loadProject(projectPath: string): Promise<string>;
  saveProject(projectPath: string, projectJson: string): Promise<boolean>;
  appendPhotos(projectPath: string, photoPaths: string[]): Promise<string>;
  renameProject(projectPath: string, newName: string): Promise<string>;
  deleteProject(projectPath: string): Promise<boolean>;
  listPresets(): Promise<PresetItem[]>;
  savePreset(name: string, paramsJson: string, curvesJson: string | null): Promise<PresetItem>;
  applyPreset(presetPath: string, currentParamsJson: string): Promise<PresetItem>;
  deletePreset(presetPath: string): Promise<boolean>;
  openPhotosDialog(): Promise<string[]>;
  openPhotosFolderDialog(): Promise<string[]>;
  pickFolderPhotos(): Promise<{ folderName: string; filePaths: string[] } | null>;
  openDcpFilesDialog(): Promise<string[]>;
  pickFolderDialog(defaultPath?: string): Promise<string | null>;
  cancelRender(): Promise<boolean>;
  exportEnqueue(jobs: ExportJobInput[]): Promise<ExportQueueSnapshot>;
  exportCancel(id: string): Promise<ExportQueueSnapshot>;
  exportCancelAll(): Promise<ExportQueueSnapshot>;
  exportClearFinished(): Promise<ExportQueueSnapshot>;
  exportGetState(): Promise<ExportQueueSnapshot>;
  onExportEvent(cb: (snapshot: ExportQueueSnapshot) => void): () => void;
  openPath(targetPath: string): Promise<string>;
  showItemInFolder(targetPath: string): Promise<boolean>;
  logEvent?: (payload: {
    level?: 'INFO' | 'WARN' | 'ERROR';
    category: string;
    action: string;
    detail?: Record<string, unknown> | string;
    timestampMs?: number;
  }) => void;
  getLogsInfo?: () => Promise<{ logsDir: string; currentLogFile: string }>;
  openLogsDir?: () => Promise<string>;
  exportDiagnosticLogs?: () => Promise<{ path: string; bytes: number } | null>;
  onCloseRequest?: (cb: (requestId: number, reason: 'window-close' | 'app-quit') => void) => () => void;
  respondCloseRequest?: (requestId: number, result: { allowClose: boolean; error?: string }) => void;
  promptUnsavedCloseDialog?: () => Promise<'save' | 'discard' | 'cancel'>;
}
