import type {
  AdjustParams,
  AdjustSubMode,
  AiAnalysisSummary,
  BackendInfo,
  BodySupportReport,
  CanvasToolMode,
  CurveBank,
  DcpProfileInfo,
  ExportTaskRecord,
  InspectorTab,
  LocalOverlayFrame,
  LoadedPhotoInfo,
  PhotoMetaState,
  PhotoProgressStage,
  PhotoRecord,
  PrepProgressSnapshot,
  PresetItem,
  ProjectSummary,
  RegionFrame,
  RenderFrame,
  SyncPrebakeSnapshot,
  WorkspaceMode,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState, type CustomMaskUiState } from '../state/customMasks';
import type { EditorHistoryState } from '../state/history';
import { createDefaultEditorUiState, type EditorUiState } from '../state/editorUiState';
import { isSdkCancellationError } from '../state/renderHelpers';
import { DEFAULT_SYNC_GROUPS, type SyncGroups, type SyncScope } from '../utils/syncSettings';
import type { LiquifyStatus, RepairStatus } from '../hooks/useManualTools';
import type { LiveGpuWarpGrid } from '../components/canvas/webglRenderer';
import { createStore, makeFieldSetter, useStoreSelector } from './createStore';

export interface EditorStoreState {
  // 1. Session & Project Slice
  view: 'home' | 'workspace';
  workspaceMode: WorkspaceMode;
  activeProjectPath: string | null;
  projects: ProjectSummary[];
  presets: PresetItem[];
  backend: BackendInfo | null;
  defaultParams: AdjustParams | null;
  photos: PhotoRecord[];
  activeIndex: number;
  thumbnails: Record<string, string>;
  activeMeta: LoadedPhotoInfo | null;
  photoMetaMap: Record<string, PhotoMetaState>;
  selectedPhotoIndices: Set<number>;

  // 2. Editing & Color/Mask Slice
  params: AdjustParams | null;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  historyByPhoto: Record<string, EditorHistoryState>;
  desyncedPhotos: Record<string, string>;
  commitSeqByPhoto: Record<string, number>;
  sourceSha256ByPhoto: Record<string, string>;
  dcpEvidenceByPath: Record<string, string>;
  customMaskUi: CustomMaskUiState;
  adjustSubMode: AdjustSubMode;
  dcpDirs: string[];
  dcpProfiles: DcpProfileInfo[];
  dcpProfilePath: string | null;
  dcpBusy: boolean;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  autoSync: boolean;
  syncScope: SyncScope;
  syncGroups: SyncGroups;
  syncOpen: boolean;

  // 3. Viewport & Render Slice
  overlayFrame: LocalOverlayFrame | null;
  bodySupport: BodySupportReport | null;
  originalHist: { r: number[]; g: number[]; b: number[]; luma: number[] } | null;
  compareMode: 'none' | 'before' | 'split';
  rendering: boolean;
  photoLoading: boolean;
  photoStage: PhotoProgressStage;
  loadingThumbUrl: string | null;
  projectEpoch: number;
  targetEpochByPhoto: Record<string, number>;
  prepSnapshot: PrepProgressSnapshot | null;
  syncPrebakeSnapshot: SyncPrebakeSnapshot | null;
  zoom: number;
  pan: { x: number; y: number };

  // 4. Tool & UI Chrome Slice
  tab: InspectorTab;
  canvasTool: CanvasToolMode;
  pointPicking: boolean;
  editorUi: EditorUiState;
  liquifyStatus: LiquifyStatus;
  liquifyMeshGrid: LiveGpuWarpGrid | null;
  repairStatus: RepairStatus;
  exportOpen: boolean;
  exporting: boolean;
  exportProgress: string;
  tasks: ExportTaskRecord[];
  toastMsg: string | null;
  errorMsg: string | null;
}

export function createInitialEditorState(): EditorStoreState {
  return {
    view: 'home',
    workspaceMode: 'retouch',
    activeProjectPath: null,
    projects: [],
    presets: [],
    backend: null,
    defaultParams: null,
    photos: [],
    activeIndex: -1,
    thumbnails: {},
    activeMeta: null,
    photoMetaMap: {},
    selectedPhotoIndices: new Set<number>(),

    params: null,
    curves: defaultCurves(),
    localCurves: {},
    historyByPhoto: {},
    desyncedPhotos: {},
    commitSeqByPhoto: {},
    sourceSha256ByPhoto: {},
    dcpEvidenceByPath: {},
    customMaskUi: createDefaultCustomMaskUiState(),
    adjustSubMode: 'full',
    dcpDirs: [],
    dcpProfiles: [],
    dcpProfilePath: null,
    dcpBusy: false,
    aiSummary: null,
    aiBusy: false,
    faceThumbnails: {},
    autoSync: false,
    syncScope: 'all',
    syncGroups: { ...DEFAULT_SYNC_GROUPS },
    syncOpen: false,

    overlayFrame: null,
    bodySupport: null,
    originalHist: null,
    compareMode: 'none',
    rendering: false,
    photoLoading: false,
    photoStage: 'idle',
    loadingThumbUrl: null,
    projectEpoch: 1,
    targetEpochByPhoto: {},
    prepSnapshot: null,
    syncPrebakeSnapshot: null,
    zoom: 1,
    pan: { x: 0, y: 0 },

    tab: 'adjust',
    canvasTool: 'none',
    pointPicking: false,
    editorUi: createDefaultEditorUiState(),
    liquifyStatus: { active: false, hasFreeze: false, canUndo: false, canRedo: false, undoDepth: 0, redoDepth: 0 },
    liquifyMeshGrid: null,
    repairStatus: { active: false, count: 0, canUndo: false, canRedo: false, undoDepth: 0, redoDepth: 0 },
    exportOpen: false,
    exporting: false,
    exportProgress: '',
    tasks: [],
    toastMsg: null,
    errorMsg: null,
  };
}

export const editorStore = createStore(createInitialEditorState);

export function useEditorStore<T>(selector: (state: EditorStoreState) => T): T {
  return useStoreSelector(editorStore, selector);
}

/**
 * Stable, zero-allocation field actions backed by `editorStore`.
 * Hooks can import `editorActions` directly instead of taking 20+ `setX` props through `App.tsx`.
 */
export const editorActions = {
  setView: makeFieldSetter(editorStore, 'view'),
  setWorkspaceMode: makeFieldSetter(editorStore, 'workspaceMode'),
  setActiveProjectPath: makeFieldSetter(editorStore, 'activeProjectPath'),
  setProjects: makeFieldSetter(editorStore, 'projects'),
  setPresets: makeFieldSetter(editorStore, 'presets'),
  setBackend: makeFieldSetter(editorStore, 'backend'),
  setDefaultParams: makeFieldSetter(editorStore, 'defaultParams'),
  setPhotos: makeFieldSetter(editorStore, 'photos'),
  setActiveIndex: makeFieldSetter(editorStore, 'activeIndex'),
  setThumbnails: makeFieldSetter(editorStore, 'thumbnails'),
  setActiveMeta: makeFieldSetter(editorStore, 'activeMeta'),
  setPhotoMetaMap: makeFieldSetter(editorStore, 'photoMetaMap'),
  setSelectedPhotoIndices: makeFieldSetter(editorStore, 'selectedPhotoIndices'),

  setParams: makeFieldSetter(editorStore, 'params'),
  setCurves: makeFieldSetter(editorStore, 'curves'),
  setLocalCurves: makeFieldSetter(editorStore, 'localCurves'),
  setHistoryByPhoto: makeFieldSetter(editorStore, 'historyByPhoto'),
  markPhotoDesynced: (photoPath: string, reason: string) =>
    editorStore.setState((prev) => ({
      desyncedPhotos: { ...prev.desyncedPhotos, [photoPath]: reason },
    })),
  clearPhotoDesynced: (photoPath: string) =>
    editorStore.setState((prev) => {
      if (!(photoPath in prev.desyncedPhotos)) return prev;
      const next = { ...prev.desyncedPhotos };
      delete next[photoPath];
      return { desyncedPhotos: next };
    }),
  bumpCommitSeqs: (paths: string[]): Record<string, number> => {
    let nextMap: Record<string, number> = {};
    editorStore.setState((prev) => {
      const updated = { ...prev.commitSeqByPhoto };
      for (const p of paths) {
        updated[p] = (updated[p] ?? 0) + 1;
      }
      nextMap = updated;
      return { commitSeqByPhoto: updated };
    });
    return nextMap;
  },
  setPhotoSourceSha256: (photoPath: string, sha256: string | null | undefined) =>
    editorStore.setState((prev) => {
      if (!sha256) {
        if (!(photoPath in prev.sourceSha256ByPhoto)) return prev;
        const next = { ...prev.sourceSha256ByPhoto };
        delete next[photoPath];
        return { sourceSha256ByPhoto: next };
      }
      if (prev.sourceSha256ByPhoto[photoPath] === sha256) return prev;
      return { sourceSha256ByPhoto: { ...prev.sourceSha256ByPhoto, [photoPath]: sha256 } };
    }),
  setDcpEvidence: (dcpPath: string, evidence: string | null | undefined) =>
    editorStore.setState((prev) => {
      if (!evidence) {
        if (!(dcpPath in prev.dcpEvidenceByPath)) return prev;
        const next = { ...prev.dcpEvidenceByPath };
        delete next[dcpPath];
        return { dcpEvidenceByPath: next };
      }
      if (prev.dcpEvidenceByPath[dcpPath] === evidence) return prev;
      return { dcpEvidenceByPath: { ...prev.dcpEvidenceByPath, [dcpPath]: evidence } };
    }),
  setCustomMaskUi: makeFieldSetter(editorStore, 'customMaskUi'),
  setAdjustSubMode: makeFieldSetter(editorStore, 'adjustSubMode'),
  setDcpDirs: makeFieldSetter(editorStore, 'dcpDirs'),
  setDcpProfiles: makeFieldSetter(editorStore, 'dcpProfiles'),
  setDcpProfilePath: makeFieldSetter(editorStore, 'dcpProfilePath'),
  setDcpBusy: makeFieldSetter(editorStore, 'dcpBusy'),
  setAiSummary: makeFieldSetter(editorStore, 'aiSummary'),
  setAiBusy: makeFieldSetter(editorStore, 'aiBusy'),
  setFaceThumbnails: makeFieldSetter(editorStore, 'faceThumbnails'),
  setAutoSync: makeFieldSetter(editorStore, 'autoSync'),
  setSyncScope: makeFieldSetter(editorStore, 'syncScope'),
  setSyncGroups: makeFieldSetter(editorStore, 'syncGroups'),
  setSyncOpen: makeFieldSetter(editorStore, 'syncOpen'),

  setOverlayFrame: makeFieldSetter(editorStore, 'overlayFrame'),
  setBodySupport: makeFieldSetter(editorStore, 'bodySupport'),
  setOriginalHist: makeFieldSetter(editorStore, 'originalHist'),
  setCompareMode: makeFieldSetter(editorStore, 'compareMode'),
  setRendering: makeFieldSetter(editorStore, 'rendering'),
  setPhotoLoading: makeFieldSetter(editorStore, 'photoLoading'),
  setPhotoStage: makeFieldSetter(editorStore, 'photoStage'),
  setLoadingThumbUrl: makeFieldSetter(editorStore, 'loadingThumbUrl'),
  setPrepSnapshot: makeFieldSetter(editorStore, 'prepSnapshot'),
  setSyncPrebakeSnapshot: makeFieldSetter(editorStore, 'syncPrebakeSnapshot'),
  bumpTargetEpochs: (paths: string[]): Record<string, number> => {
    let nextMap: Record<string, number> = {};
    editorStore.setState((prev) => {
      const updated = { ...prev.targetEpochByPhoto };
      for (const p of paths) {
        updated[p] = (updated[p] ?? 1) + 1;
      }
      nextMap = updated;
      return { targetEpochByPhoto: updated };
    });
    return nextMap;
  },
  bumpProjectEpoch: (): number => {
    let next = 1;
    editorStore.setState((prev) => {
      next = prev.projectEpoch + 1;
      return { projectEpoch: next };
    });
    return next;
  },
  setZoom: makeFieldSetter(editorStore, 'zoom'),
  setPan: makeFieldSetter(editorStore, 'pan'),
  setCamera: (zoom: number, pan: { x: number; y: number }) => editorStore.setState({ zoom, pan }),

  setTab: makeFieldSetter(editorStore, 'tab'),
  setCanvasTool: makeFieldSetter(editorStore, 'canvasTool'),
  setPointPicking: makeFieldSetter(editorStore, 'pointPicking'),
  setEditorUi: makeFieldSetter(editorStore, 'editorUi'),
  updateEditorUi: (patch: Partial<EditorUiState>) =>
    editorStore.setState((prev) => ({ editorUi: { ...prev.editorUi, ...patch } })),
  setLiquifyStatus: makeFieldSetter(editorStore, 'liquifyStatus'),
  setLiquifyMeshGrid: makeFieldSetter(editorStore, 'liquifyMeshGrid'),
  setRepairStatus: makeFieldSetter(editorStore, 'repairStatus'),
  setExportOpen: makeFieldSetter(editorStore, 'exportOpen'),
  setExporting: makeFieldSetter(editorStore, 'exporting'),
  setExportProgress: makeFieldSetter(editorStore, 'exportProgress'),
  setTasks: makeFieldSetter(editorStore, 'tasks'),
  setToastMsg: makeFieldSetter(editorStore, 'toastMsg'),
  setErrorMsg: (value: string | null | ((prev: string | null) => string | null)) => {
    if (typeof value === 'string' && isSdkCancellationError(value)) {
      return;
    }
    editorStore.setState((prev) => {
      const next = typeof value === 'function' ? value(prev.errorMsg) : value;
      if (typeof next === 'string' && isSdkCancellationError(next)) {
        return prev;
      }
      return next === prev.errorMsg ? prev : { errorMsg: next };
    });
  },
};

/** Helper selector for the currently active PhotoRecord. */
export function selectActivePhoto(s: EditorStoreState): PhotoRecord | null {
  return s.activeIndex >= 0 ? (s.photos[s.activeIndex] ?? null) : null;
}
