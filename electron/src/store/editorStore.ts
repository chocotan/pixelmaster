import type {
  AdjustParams,
  AdjustSubMode,
  AiAnalysisSummary,
  BackendInfo,
  CanvasToolMode,
  CurveBank,
  DcpProfileInfo,
  ExportTaskRecord,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoMetaState,
  PhotoRecord,
  PresetItem,
  ProjectSummary,
  RegionFrame,
  RenderFrame,
  WorkspaceMode,
} from '../types/editor';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState, type CustomMaskUiState } from '../state/customMasks';
import type { EditorHistoryState } from '../state/history';
import { createDefaultEditorUiState, type EditorUiState } from '../state/editorUiState';
import { DEFAULT_SYNC_GROUPS, type SyncGroups, type SyncScope } from '../utils/syncSettings';
import type { LiquifyStatus, RepairStatus } from '../hooks/useManualTools';
import type { LiveGpuPreview, LiveGpuWarpGrid } from '../components/canvas/webglRenderer';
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
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  regionTiles: RegionFrame[];
  beforeRegionFrame: RegionFrame | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array; version?: number } | null;
  liveGpuPreview: LiveGpuPreview | null;
  originalHist: { r: number[]; g: number[]; b: number[]; luma: number[] } | null;
  compareMode: 'none' | 'before' | 'split';
  rendering: boolean;
  photoLoading: boolean;
  loadingThumbUrl: string | null;
  regionLoading: boolean;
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

    afterFrame: null,
    beforeFrame: null,
    regionTiles: [],
    beforeRegionFrame: null,
    overlayFrame: null,
    liveGpuPreview: null,
    originalHist: null,
    compareMode: 'none',
    rendering: false,
    photoLoading: false,
    loadingThumbUrl: null,
    regionLoading: false,
    zoom: 1,
    pan: { x: 0, y: 0 },

    tab: 'adjust',
    canvasTool: 'none',
    pointPicking: false,
    editorUi: createDefaultEditorUiState(),
    liquifyStatus: { active: false, hasFreeze: false, canUndo: false, canRedo: false },
    liquifyMeshGrid: null,
    repairStatus: { active: false, count: 0, canUndo: false, canRedo: false },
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

  setAfterFrame: makeFieldSetter(editorStore, 'afterFrame'),
  setBeforeFrame: makeFieldSetter(editorStore, 'beforeFrame'),
  setRegionTiles: makeFieldSetter(editorStore, 'regionTiles'),
  setBeforeRegionFrame: makeFieldSetter(editorStore, 'beforeRegionFrame'),
  setOverlayFrame: makeFieldSetter(editorStore, 'overlayFrame'),
  setLiveGpuPreview: makeFieldSetter(editorStore, 'liveGpuPreview'),
  setOriginalHist: makeFieldSetter(editorStore, 'originalHist'),
  setCompareMode: makeFieldSetter(editorStore, 'compareMode'),
  setRendering: makeFieldSetter(editorStore, 'rendering'),
  setPhotoLoading: makeFieldSetter(editorStore, 'photoLoading'),
  setLoadingThumbUrl: makeFieldSetter(editorStore, 'loadingThumbUrl'),
  setRegionLoading: makeFieldSetter(editorStore, 'regionLoading'),
  setZoom: makeFieldSetter(editorStore, 'zoom'),
  setPan: makeFieldSetter(editorStore, 'pan'),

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
  setErrorMsg: makeFieldSetter(editorStore, 'errorMsg'),
};

/** Helper selector for the currently active PhotoRecord. */
export function selectActivePhoto(s: EditorStoreState): PhotoRecord | null {
  return s.activeIndex >= 0 ? (s.photos[s.activeIndex] ?? null) : null;
}
