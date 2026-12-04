import React, { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AdjustParams,
  AdjustSubMode,
  AiAnalysisSummary,
  AiCreativeRuntimeState,
  AiCreativeSubMode,
  BackendInfo,
  CanvasToolMode,
  CropSettings,
  CurveBank,
  DcpProfileInfo,
  ExportTaskRecord,
  InspectorTab,
  LoadedPhotoInfo,
  PasserbyCandidate,
  PhotoMetaState,
  PhotoRecord,
  PointColorSelection,
  PresetItem,
  ProjectSummary,
  RegionFrame,
  RenderFrame,
  WorkspaceMode,
} from './types/editor';
import { constrainCrop } from './state/cropMath';
import { pathBasename, pathStem } from './utils/platform';
import { defaultCurves } from './schema/controls';
import {
  clearRecord,
  createDefaultCustomMaskUiState,
  emptySlot,
  ensureLocalCurveActive,
  LOCAL_FIELD_KEYS,
  resolveActiveLocalRecord,
  serializeCustomMaskDocumentForCrop,
  syncLegacyFieldsForRecord,
  TURING_OTHER_TARGETS,
  writeRecordValue,
  type CustomMaskDocument,
  type CustomMaskGeometry,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  type OtherMaskTarget,
} from './state/customMasks';
import {
  createInitialHistory,
  pushHistoryStep,
  stepRedo,
  stepUndo,
  type EditorHistoryState,
} from './state/history';
import { createDefaultTuringUiState, type TuringUiState } from './state/turingUiState';
import { createRenderScheduler } from './state/renderScheduler';
import { comparisonFrameKey, createComparisonFrameCache } from './state/comparisonFrame';
import {
  classifyLiveDelta,
  shouldUseLiveGpuColorShader,
} from './state/liveGpuPreview';
import type { LiveGpuPreview } from './components/CanvasViewport';
import {
  readActivePointColors,
  writeActivePointColors,
} from './components/PointColorPanel';
import { TopBar } from './components/TopBar';
import { ProjectHome } from './components/ProjectHome';
import { BottomFilmstrip } from './components/BottomFilmstrip';
import { CanvasViewport } from './components/CanvasViewport';
import { RightInspector } from './components/RightInspector';
import { BatchExportModal } from './components/BatchExportModal';
import { SyncSettingsModal } from './components/SyncSettingsModal';
import { LibraryGridOverlay } from './components/LibraryGridOverlay';
import {
  applySyncSettings,
  DEFAULT_SYNC_GROUPS,
  resolveSyncTargetIndices,
  type SyncGroups,
  type SyncScope,
} from './utils/syncSettings';

const isRawPhotoPath = (filePath: string): boolean =>
  /\.(arw|cr2|cr3|nef|nrw|dng|orf|raf|rw2|pef|srw|x3f|rwl|iiq)$/i.test(filePath);

const defaultParamsForPhoto = (base: AdjustParams, filePath: string): AdjustParams => {
  const next = structuredClone(base);
  if (isRawPhotoPath(filePath)) {
    next.colorNoise = 25;
  }
  return next;
};

const hasAiRetouchParams = (p: AdjustParams): boolean =>
  p.retouchBlemish > 0 ||
  p.retouchTextured > 0 ||
  p.retouchNeutralGray > 0 ||
  p.retouchFlw > 0 ||
  p.retouchFaceSkinUnify > 0 ||
  p.retouchBodyHLSmooth > 0 ||
  p.retouchBodyNeutralGray > 0 ||
  p.retouchEyeHxs > 0 ||
  p.retouchBodyBlemish > 0 ||
  p.retouchBodyBlemishDeep > 0 ||
  p.retouchQuzhi > 0 ||
  p.retouchTtw > 0 ||
  p.retouchYzw > 0 ||
  p.darkCircle > 0 ||
  p.retouchQyd > 0 ||
  p.retouchCw > 0 ||
  p.retouchJw > 0 ||
  p.retouchSxb > 0 ||
  p.retouchSxbCd > 0 ||
  p.retouchSxbYy > 0 ||
  p.retouchHuxu > 0 ||
  p.retouchQhq > 0 ||
  p.retouchQhz > 0 ||
  p.retouchMow > 0 ||
  p.retouchCzw > 0 ||
  p.retouchFuru > 0 ||
  p.retouchWg > 0 ||
  p.retouchLk > 0 ||
  p.retouchYcxc > 0 ||
  p.retouchYcby > 0 ||
  p.retouchQsf > 0 ||
  p.retouchHairSmooth > 0 ||
  p.retouchHairGloss > 0 ||
  p.retouchHairGray > 0 ||
  p.retouchHairPart > 0 ||
  p.retouchHairStrand > 0 ||
  p.retouchHairColorUnify !== 0 ||
  p.retouchClothesDetail > 0 ||
  p.retouchClothesCoarse > 0 ||
  p.deoil > 0 ||
  p.retouchHandVeins > 0 ||
  p.retouchHandNeutral > 0;

interface RegionViewportInfo {
  estFullW: number;
  estFullH: number;
  afterTile: { x0: number; y0: number; w: number; h: number };
  dragTile: { x0: number; y0: number; w: number; h: number };
  visibleCells: Array<{ key: string; x0: number; y0: number; w: number; h: number }>;
  beforeTileRect: { x0: number; y0: number; w: number; h: number };
  visX0: number;
  visY0: number;
  visX1: number;
  visY1: number;
}

function retouchModelSig(
  p: AdjustParams,
  dcpPath: string | null,
): string {
  return JSON.stringify([
    p.crop,
    p.rotate,
    p.zoom,
    p.activeFace,
    p.faceSlim,
    p.faceSmall,
    p.vFace,
    p.chinLen,
    p.chinSharp,
    p.eyeSize,
    p.eyeDist,
    p.noseSize,
    p.mouthSize,
    p.mouthWidth,
    p.quangu,
    p.hegu,
    p.faceWidth,
    p.temple,
    p.dianxiaba,
    p.shouxiaba,
    p.eyeWidth,
    p.eyeHeight,
    p.eyeTilt,
    p.eyeCornerIn,
    p.eyeCornerOut,
    p.eyeLidDown,
    p.noseLen,
    p.noseTip,
    p.noseWing,
    p.noseBridge,
    p.noseRoot,
    p.mouthPos,
    p.upperLip,
    p.lowerLip,
    p.browHeight,
    p.browThick,
    p.browLen,
    p.browTilt,
    p.browTail,
    p.hairline,
    p.hairCrown,
    p.symLiquify,
    p.smile,
    p.bodySlim,
    p.bodySlimInc,
    p.bodyHeight,
    p.littleHead,
    p.neckLen,
    p.slimNeck,
    p.swanNeck,
    p.rightShoulder,
    p.slimArm,
    p.slimWaist,
    p.hips,
    p.thigh,
    p.calf,
    p.pregnantProtect,
    p.longLegs,
    p.retouchBlemish,
    p.retouchTextured,
    p.retouchNeutralGray,
    p.retouchFlw,
    p.retouchFaceSkinUnify,
    p.retouchBodyHLSmooth,
    p.retouchBodyNeutralGray,
    p.retouchEyeHxs,
    p.retouchBodyBlemish,
    p.retouchBodyBlemishDeep,
    p.retouchQuzhi,
    p.makeupProtect,
    p.retouchTtw,
    p.retouchYzw,
    p.darkCircle,
    p.retouchQyd,
    p.retouchWocanKeep,
    p.retouchCw,
    p.retouchJw,
    p.retouchSxb,
    p.retouchSxbCd,
    p.retouchSxbYy,
    p.retouchHuxu,
    p.retouchQhq,
    p.retouchQhz,
    p.retouchMow,
    p.retouchCzw,
    p.retouchFuru,
    p.retouchWg,
    p.retouchLk,
    p.retouchYcxc,
    p.retouchYcby,
    p.retouchQsf,
    p.retouchHairSmooth,
    p.retouchHairGloss,
    p.retouchHairGray,
    p.retouchHairPart,
    p.retouchHairStrand,
    p.retouchHairColorUnify,
    p.retouchClothesDetail,
    p.retouchClothesCoarse,
    p.deoil,
    p.retouchHandVeins,
    p.retouchHandNeutral,
    dcpPath ?? '',
  ]);
}

function toPreviewParams(p: AdjustParams, cropEditing: boolean): AdjustParams {
  if (!cropEditing) return p;
  return {
    ...p,
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'free' },
      quarterTurns: p.crop.quarterTurns,
      straighten: 0,
      flipH: p.crop.flipH,
      flipV: p.crop.flipV,
    },
  };
}

function createEmptyAiCreativeState(): AiCreativeRuntimeState {
  return {
    busy: false,
    hint: null,
    overlayDataUrl: null,
    objectPoints: [],
    objectIou: null,
    passerbyCandidates: [],
    selectedPasserbyIds: [],
  };
}

function computePhotoExtent(
  activeMeta: LoadedPhotoInfo | null,
  params: AdjustParams | null,
): { width: number; height: number } | null {
  if (!activeMeta || !params) return null;
  const turns = ((params.crop.quarterTurns % 4) + 4) % 4;
  const rotW = turns % 2 === 1 ? activeMeta.height : activeMeta.width;
  const rotH = turns % 2 === 1 ? activeMeta.width : activeMeta.height;
  return {
    width: Math.max(1, Math.round(rotW * params.crop.rect.width)),
    height: Math.max(1, Math.round(rotH * params.crop.rect.height)),
  };
}

function computeRegionViewport(
  photoExtent: { width: number; height: number } | null,
  refFrame: RenderFrame | null,
  params: AdjustParams | null,
  viewportSize: { width: number; height: number },
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
): RegionViewportInfo | null {
  if (!photoExtent || !refFrame || !params) {
    return null;
  }
  const { width: estFullW, height: estFullH } = photoExtent;
  if (estFullW <= refFrame.width * 1.12 && estFullH <= refFrame.height * 1.12) {
    return null;
  }
  const availW = Math.max(1, viewportSize.width - 24);
  const availH = Math.max(1, viewportSize.height - 24);
  const fitScale = Math.min(availW / estFullW, availH / estFullH);
  const baseW = estFullW * fitScale;
  const baseH = estFullH * fitScale;
  const needHighRes =
    zoom > 1.05 &&
    (baseW * zoom * dpr > refFrame.width * 1.12 ||
      baseH * zoom * dpr > refFrame.height * 1.12);
  if (!needHighRes) return null;

  const u0 = Math.max(0, Math.min(1, (-viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
  const u1 = Math.max(0, Math.min(1, (viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
  const v0 = Math.max(0, Math.min(1, (-viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
  const v1 = Math.max(0, Math.min(1, (viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
  if (u1 <= u0 || v1 <= v0) return null;

  const visX0 = Math.floor(u0 * estFullW);
  const visY0 = Math.floor(v0 * estFullH);
  const visX1 = Math.ceil(u1 * estFullW);
  const visY1 = Math.ceil(v1 * estFullH);

  const computeTileRect = (maxEdge: number, maxPixels: number, margin: number, grid: number) => {
    let x0 = Math.max(0, Math.floor((visX0 - margin) / grid) * grid);
    let y0 = Math.max(0, Math.floor((visY0 - margin) / grid) * grid);
    let x1 = Math.min(estFullW, Math.ceil((visX1 + margin) / grid) * grid);
    let y1 = Math.min(estFullH, Math.ceil((visY1 + margin) / grid) * grid);
    let capW = maxEdge;
    let capH = maxEdge;
    const rwClamped = Math.min(maxEdge, Math.max(64, x1 - x0));
    const rhClamped = Math.min(maxEdge, Math.max(64, y1 - y0));
    if (rwClamped * rhClamped > maxPixels) {
      const s = Math.sqrt(maxPixels / (rwClamped * rhClamped));
      capW = Math.min(maxEdge, Math.max(grid, Math.floor((rwClamped * s) / grid) * grid));
      capH = Math.min(maxEdge, Math.max(grid, Math.floor((rhClamped * s) / grid) * grid));
    }
    if (x1 - x0 > capW) {
      const cx = Math.round(((u0 + u1) * 0.5) * estFullW);
      x0 = Math.max(0, Math.min(estFullW - capW, Math.floor((cx - capW / 2) / grid) * grid));
      x1 = Math.min(estFullW, x0 + capW);
    }
    if (y1 - y0 > capH) {
      const cy = Math.round(((v0 + v1) * 0.5) * estFullH);
      y0 = Math.max(0, Math.min(estFullH - capH, Math.floor((cy - capH / 2) / grid) * grid));
      y1 = Math.min(estFullH, y0 + capH);
    }
    return { x0, y0, w: Math.max(64, x1 - x0), h: Math.max(64, y1 - y0) };
  };

  const retouchActive = hasAiRetouchParams(params);
  const gridStep = retouchActive ? 1024 : 1536;
  const cx = ((u0 + u1) * 0.5) * estFullW;
  const cy = ((v0 + v1) * 0.5) * estFullH;
  const gx0 = Math.max(0, Math.floor(visX0 / gridStep));
  const gy0 = Math.max(0, Math.floor(visY0 / gridStep));
  const gx1 = Math.max(gx0, Math.floor(Math.max(visX0, visX1 - 1) / gridStep));
  const gy1 = Math.max(gy0, Math.floor(Math.max(visY0, visY1 - 1) / gridStep));
  const visibleCells: Array<{ key: string; x0: number; y0: number; w: number; h: number; dist: number }> = [];
  for (let gy = gy0; gy <= gy1; gy++) {
    const y0 = gy * gridStep;
    const h = Math.min(gridStep, estFullH - y0);
    if (h <= 0) continue;
    for (let gx = gx0; gx <= gx1; gx++) {
      const x0 = gx * gridStep;
      const w = Math.min(gridStep, estFullW - x0);
      if (w <= 0) continue;
      const dx = x0 + w * 0.5 - cx;
      const dy = y0 + h * 0.5 - cy;
      visibleCells.push({
        key: `${x0},${y0},${w},${h}`,
        x0,
        y0,
        w,
        h,
        dist: dx * dx + dy * dy,
      });
    }
  }
  visibleCells.sort((a, b) => a.dist - b.dist);

  const dragTile = computeTileRect(1536, 1536 * 1536, 32, 32);
  const afterTile = visibleCells[0]
    ? { x0: visibleCells[0].x0, y0: visibleCells[0].y0, w: visibleCells[0].w, h: visibleCells[0].h }
    : computeTileRect(gridStep, gridStep * gridStep, 128, 128);
  return {
    estFullW,
    estFullH,
    afterTile,
    dragTile,
    visibleCells: visibleCells.map(({ key, x0, y0, w, h }) => ({ key, x0, y0, w, h })),
    beforeTileRect: computeTileRect(retouchActive ? 1536 : 2560, retouchActive ? 1536 * 1536 : 2560 * 2560, 192, 128),
    visX0,
    visY0,
    visX1,
    visY1,
  };
}

export const App: React.FC = () => {
  const [view, setView] = useState<'home' | 'workspace'>('home');
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>('retouch');
  const [canvasTool, setCanvasTool] = useState<CanvasToolMode>('none');
  const [pointPicking, setPointPicking] = useState(false);
  const [turingUi, setTuringUi] = useState<TuringUiState>(createDefaultTuringUiState);
  const [photoMetaMap, setPhotoMetaMap] = useState<Record<string, PhotoMetaState>>({});
  const [tasks, setTasks] = useState<ExportTaskRecord[]>([]);
  const [backend, setBackend] = useState<BackendInfo | null>(null);
  const [defaultParams, setDefaultParams] = useState<AdjustParams | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProjectPath, setActiveProjectPath] = useState<string | null>(null);
  const [photos, setPhotos] = useState<PhotoRecord[]>([]);
  const [activeIndex, setActiveIndex] = useState<number>(-1);
  const [thumbnails, setThumbnails] = useState<Record<string, string>>({});
  const [activeMeta, setActiveMeta] = useState<LoadedPhotoInfo | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);

  const [historyByPhoto, setHistoryByPhoto] = useState<Record<string, EditorHistoryState>>({});
  const [params, setParams] = useState<AdjustParams | null>(null);
  const [curves, setCurves] = useState<CurveBank>(defaultCurves);
  const [localCurves, setLocalCurves] = useState<Record<string, CurveBank>>({});
  const [dcpProfilePath, setDcpProfilePathState] = useState<string | null>(null);
  const dcpProfilePathRef = useRef<string | null>(null);
  const setDcpProfilePath = useCallback((path: string | null) => {
    dcpProfilePathRef.current = path;
    beforeRegionKeyRef.current = null;
    setBeforeRegionFrame(null);
    setDcpProfilePathState(path);
  }, []);
  const [dcpProfiles, setDcpProfiles] = useState<DcpProfileInfo[]>([]);
  const [dcpDirs, setDcpDirs] = useState<string[]>([]);
  const [dcpBusy, setDcpBusy] = useState(false);

  const [afterFrame, setAfterFrame] = useState<RenderFrame | null>(null);
  const [beforeFrame, setBeforeFrame] = useState<RenderFrame | null>(null);
  const [regionTiles, setRegionTiles] = useState<RegionFrame[]>([]);
  const [beforeRegionFrame, setBeforeRegionFrame] = useState<RegionFrame | null>(null);
  const [regionLoading, setRegionLoading] = useState(false);
  const [viewportSize, setViewportSize] = useState({ width: 1280, height: 800 });
  const [overlayFrame, setOverlayFrame] = useState<{
    width: number;
    height: number;
    rgba: Uint8Array;
  } | null>(null);
  const [liveGpuPreview, setLiveGpuPreview] = useState<LiveGpuPreview | null>(null);
  const settledFrameParamsRef = useRef<AdjustParams | null>(null);
  const settledFrameCurvesRef = useRef<CurveBank | null>(null);
  const settledFrameLocalCurvesRef = useRef<Record<string, CurveBank> | null>(null);
  const warpGridBusyRef = useRef(false);
  const pendingWarpReqRef = useRef<{ epoch: number; baseJson: string; liveJson: string } | null>(null);
  const retouchBlendCacheRef = useRef<{
    key: string;
    frame0: RenderFrame;
    frame100: RenderFrame;
  } | null>(null);
  const retouchBlendWarmingKeyRef = useRef<string | null>(null);
  const retouchBlendLatestValRef = useRef(0);
  const [liquifyStatus, setLiquifyStatus] = useState({
    active: false,
    hasFreeze: false,
    canUndo: false,
    canRedo: false,
  });
  const [repairStatus, setRepairStatus] = useState({
    active: false,
    count: 0,
    canUndo: false,
    canRedo: false,
  });
  const liquifyDabQueueRef = useRef<Array<Record<string, unknown>>>([]);
  const liquifyFlushBusyRef = useRef(false);
  const liquifySettledWantedRef = useRef(false);
  const [originalHist, setOriginalHist] = useState<{
    histR: number[];
    histG: number[];
    histB: number[];
    histLuma: number[];
  } | null>(null);

  const [compareMode, setCompareModeState] = useState<'none' | 'before' | 'split'>('none');
  const compareModeRef = useRef<'none' | 'before' | 'split'>('none');
  const setCompareMode = useCallback((mode: 'none' | 'before' | 'split') => {
    compareModeRef.current = mode;
    setCompareModeState(mode);
  }, []);
  const [tab, setTab] = useState<InspectorTab>('adjust');
  const tabRef = useRef<InspectorTab>('adjust');
  tabRef.current = tab;
  const prevNonCropTabRef = useRef<InspectorTab>('adjust');
  const cropSnapshotRef = useRef<{
    crop: CropSettings;
    keystoneV: number;
    keystoneH: number;
    distortion: number;
  } | null>(null);
  const [aiCreativeState, setAiCreativeState] = useState<AiCreativeRuntimeState>(
    createEmptyAiCreativeState,
  );
  const aiCreativeStateRef = useRef<AiCreativeRuntimeState>(aiCreativeState);
  aiCreativeStateRef.current = aiCreativeState;
  const [adjustSubMode, setAdjustSubMode] = useState<AdjustSubMode>('full');
  const [customMaskUi, setCustomMaskUiState] = useState<CustomMaskUiState>(
    createDefaultCustomMaskUiState,
  );
  const customMaskUiRef = useRef<CustomMaskUiState>(customMaskUi);
  const setCustomMaskUi = useCallback(
    (updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState)) => {
      const next = typeof updater === 'function' ? updater(customMaskUiRef.current) : updater;
      customMaskUiRef.current = next;
      setCustomMaskUiState(next);
    },
    [],
  );
  const [zoom, setZoom] = useState(1);
  const zoomRef = useRef(zoom);
  zoomRef.current = zoom;
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const panRef = useRef(pan);
  panRef.current = pan;
  const backendRef = useRef(backend);
  backendRef.current = backend;
  const activeMetaRef = useRef(activeMeta);
  activeMetaRef.current = activeMeta;
  const afterFrameRef = useRef(afterFrame);
  afterFrameRef.current = afterFrame;
  const beforeFrameRef = useRef(beforeFrame);
  beforeFrameRef.current = beforeFrame;
  const [rendering, setRendering] = useState(false);
  const [photoLoading, setPhotoLoading] = useState(false);
  const [loadingThumbUrl, setLoadingThumbUrl] = useState<string | null>(null);
  const thumbnailsRef = useRef(thumbnails);
  thumbnailsRef.current = thumbnails;

  const [aiSummary, setAiSummary] = useState<AiAnalysisSummary | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [faceThumbnails, setFaceThumbnails] = useState<Record<number, string>>({});
  const hoverPreviewSeqRef = useRef(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [exportOpen, setExportOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState('');

  const [syncOpen, setSyncOpen] = useState(false);
  const [syncScope, setSyncScope] = useState<SyncScope>('all');
  const [syncGroups, setSyncGroups] = useState<SyncGroups>(DEFAULT_SYNC_GROUPS);
  const [autoSync, setAutoSync] = useState(false);
  const [selectedPhotoIndices, setSelectedPhotoIndices] = useState<Set<number>>(() => new Set());
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimerRef = useRef<number | null>(null);
  const activeIndexRef = useRef(activeIndex);
  activeIndexRef.current = activeIndex;
  const autoSyncRef = useRef(autoSync);
  autoSyncRef.current = autoSync;
  const syncScopeRef = useRef(syncScope);
  syncScopeRef.current = syncScope;
  const syncGroupsRef = useRef(syncGroups);
  syncGroupsRef.current = syncGroups;
  const selectedPhotoIndicesRef = useRef(selectedPhotoIndices);
  selectedPhotoIndicesRef.current = selectedPhotoIndices;

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastMsg(null);
      toastTimerRef.current = null;
    }, 2800);
  }, []);

  const persistManualLiquify = useCallback(async (epoch: number) => {
    try {
      const raw = await window.pixelmaster.liquifyCommand(JSON.stringify({ action: 'exportState' }));
      if (epoch !== photoEpoch.current) return;
      const st = JSON.parse(raw) as { state?: string | null };
      const saved = st.state ?? null;
      const idx = activeIndexRef.current;
      if (idx < 0) return;
      setPhotos((prev) => {
        if (!prev[idx]) return prev;
        const updatedActive: PhotoRecord = { ...prev[idx], manualLiquify: saved };
        if (!autoSyncRef.current || !syncGroupsRef.current.manual) {
          return prev.map((item, i) => (i === idx ? updatedActive : item));
        }
        const targets = new Set(
          resolveSyncTargetIndices(prev.length, idx, syncScopeRef.current, selectedPhotoIndicesRef.current),
        );
        return prev.map((item, i) =>
          i === idx
            ? updatedActive
            : targets.has(i)
              ? { ...item, manualLiquify: saved }
              : item,
        );
      });
    } catch {
      // ignore exportState error if session closed
    }
  }, []);

  const persistManualRepair = useCallback(async (epoch: number) => {
    try {
      const raw = await window.pixelmaster.repairCommand(JSON.stringify({ action: 'exportState' }));
      if (epoch !== photoEpoch.current) return;
      const st = JSON.parse(raw) as { state?: string | null };
      const saved = st.state ?? null;
      const idx = activeIndexRef.current;
      if (idx < 0) return;
      setPhotos((prev) => {
        if (!prev[idx]) return prev;
        const updatedActive: PhotoRecord = { ...prev[idx], manualRepair: saved };
        if (!autoSyncRef.current || !syncGroupsRef.current.manual) {
          return prev.map((item, i) => (i === idx ? updatedActive : item));
        }
        const targets = new Set(
          resolveSyncTargetIndices(prev.length, idx, syncScopeRef.current, selectedPhotoIndicesRef.current),
        );
        return prev.map((item, i) =>
          i === idx
            ? updatedActive
            : targets.has(i)
              ? { ...item, manualRepair: saved }
              : item,
        );
      });
    } catch {
      // ignore exportState error if session closed
    }
  }, []);

  const dcpAmountTimer = useRef<number | null>(null);
  const photoEpoch = useRef(0);
  const regionSeq = useRef(0);
  const regionRecipeSeq = useRef(0);
  const regionTilesSeqRef = useRef(0);
  const regionTileCacheRef = useRef<Map<string, RegionFrame>>(new Map());
  const regionTileSeqsRef = useRef<Map<string, number>>(new Map());
  const regionCoordKeyRef = useRef<string | null>(null);
  const lastRenderedRegionSigRef = useRef<string | null>(null);
  const lastExactRetouchSigRef = useRef<string | null>(null);
  const localCurvesRef = useRef(localCurves);
  localCurvesRef.current = localCurves;
  const [comparisonFrames] = useState(() => createComparisonFrameCache<RenderFrame>());
  const wantedBeforeKey = useRef<string | null>(null);
  const beforeRegionKeyRef = useRef<string | null>(null);
  const failedRegionKeyRef = useRef<string | null>(null);
  const effectRevision = useRef(0);
  const afterDirty = useRef(true);
  const nativeReadyEpoch = useRef(-1);
  const [renderQueue] = useState(() =>
    createRenderScheduler(() => photoEpoch.current, () => setRendering(false)),
  );
  const lastDraftMsRef = useRef(0);
  const lastRegionMsRef = useRef(0);
  const regionPumpRunningRef = useRef(false);
  const beforePrewarmTimerRef = useRef<number | null>(null);
  const clearRegionTiles = useCallback(() => {
    regionTilesSeqRef.current = 0;
    regionTileCacheRef.current.clear();
    regionTileSeqsRef.current.clear();
    regionTileSeqsRef.current.clear();
    lastRenderedRegionSigRef.current = null;
    setRegionTiles([]);
  }, []);
  const upsertRegionTiles = useCallback((incoming: RegionFrame[], seq: number, replaceExisting: boolean) => {
    if (replaceExisting) {
      regionTileCacheRef.current.clear();
      regionTileSeqsRef.current.clear();
    }
    regionTilesSeqRef.current = seq;
    for (const tile of incoming) {
      const k = `${tile.originX},${tile.originY},${tile.width},${tile.height}`;
      regionTileCacheRef.current.delete(k);
      regionTileCacheRef.current.set(k, tile);
      regionTileSeqsRef.current.set(k, seq);
    }
    while (regionTileCacheRef.current.size > 64) {
      const oldest = regionTileCacheRef.current.keys().next().value;
      if (oldest === undefined) break;
      regionTileCacheRef.current.delete(oldest);
      regionTileSeqsRef.current.delete(oldest);
    }
    setRegionTiles(Array.from(regionTileCacheRef.current.values()));
  }, []);
  const invalidatePhoto = useCallback(() => {
    const epoch = ++photoEpoch.current;
    regionSeq.current += 1;
    regionRecipeSeq.current += 1;
    regionTilesSeqRef.current = 0;
    regionTileCacheRef.current.clear();
    regionTileSeqsRef.current.clear();
    regionCoordKeyRef.current = null;
    lastRenderedRegionSigRef.current = null;
    lastExactRetouchSigRef.current = null;
    lastDraftMsRef.current = 0;
    lastRegionMsRef.current = 0;
    regionPumpRunningRef.current = false;
    if (beforePrewarmTimerRef.current !== null) {
      window.clearTimeout(beforePrewarmTimerRef.current);
      beforePrewarmTimerRef.current = null;
    }
    renderQueue.clear();
    comparisonFrames.clear();
    wantedBeforeKey.current = null;
    liquifyDabQueueRef.current = [];
    liquifyFlushBusyRef.current = false;
    liquifySettledWantedRef.current = false;
    setLiquifyStatus({ active: false, hasFreeze: false, canUndo: false, canRedo: false });
    setRepairStatus({ active: false, count: 0, canUndo: false, canRedo: false });
    setCanvasTool('none');
    beforeRegionKeyRef.current = null;
    failedRegionKeyRef.current = null;
    effectRevision.current += 1;
    afterDirty.current = true;
    nativeReadyEpoch.current = -1;
    setRegionTiles([]);
    setBeforeRegionFrame(null);
    setRegionLoading(false);
    setPhotoLoading(false);
    setOverlayFrame(null);
    setLiveGpuPreview(null);
    settledFrameParamsRef.current = null;
    settledFrameCurvesRef.current = null;
    settledFrameLocalCurvesRef.current = null;
    warpGridBusyRef.current = false;
    pendingWarpReqRef.current = null;
    retouchBlendCacheRef.current = null;
    retouchBlendWarmingKeyRef.current = null;
    setOriginalHist(null);
    if (dcpAmountTimer.current !== null) {
      window.clearTimeout(dcpAmountTimer.current);
      dcpAmountTimer.current = null;
    }
    setRendering(false);
    return epoch;
  }, [renderQueue, comparisonFrames]);

  const loadThumbnailsQueue = useCallback((items: PhotoRecord[], maxEdge = 280) => {
    if (items.length === 0) return;
    let cursor = 0;
    const workers = Array.from({ length: Math.min(3, items.length) }, async () => {
      while (cursor < items.length) {
        const item = items[cursor++];
        if (!item || thumbnailsRef.current[item.path]) continue;
        try {
          const url = await window.pixelmaster.readThumbnail(item.path, maxEdge);
          setThumbnails((prev) => (prev[item.path] ? prev : { ...prev, [item.path]: url }));
        } catch {
          // ignore thumbnail failure
        }
      }
    });
    void Promise.all(workers);
  }, []);

  useEffect(() => () => {
    invalidatePhoto();
  }, [invalidatePhoto]);
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;

  const getSettledMaxEdge = useCallback((nextParams?: AdjustParams | null, _zoomed = false) => {
    if (nextParams && hasAiRetouchParams(nextParams)) {
      return 2048;
    }
    return 2560;
  }, []);

  const getDraftMaxEdge = useCallback((nextParams?: AdjustParams | null) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const vpEdge = Math.max(viewportSizeRef.current.width, viewportSizeRef.current.height) * dpr;
    const clampedEdge = Math.min(1536, Math.max(1024, Math.ceil(vpEdge / 64) * 64));
    if (nextParams && hasAiRetouchParams(nextParams)) {
      return Math.min(1280, clampedEdge);
    }
    if (lastDraftMsRef.current > 45) {
      return Math.min(1024, clampedEdge);
    }
    return clampedEdge;
  }, []);

  const refreshDcpProfiles = useCallback(async (meta?: LoadedPhotoInfo | null) => {
    const epoch = photoEpoch.current;
    try {
      const [dirs, list] = await Promise.all([
        window.pixelmaster.listDcpProfileDirs(),
        window.pixelmaster.listDcpProfiles(meta?.cameraMake ?? null, meta?.cameraModel ?? null),
      ]);
      if (epoch !== photoEpoch.current) return;
      setDcpDirs(dirs);
      setDcpProfiles(list);
    } catch {
      // ignore DCP scan errors
    }
  }, []);

  const prepareBeforeFrame = useCallback((nextParams: AdjustParams, epoch: number, edge: number) => {
    const key = comparisonFrameKey(epoch, nextParams, edge, dcpProfilePathRef.current);
    return comparisonFrames.prepare(key, () => window.pixelmaster.renderPreview({
      paramsJson: JSON.stringify(nextParams), curvesJson: null, localCurvesJson: null,
      maxWidth: edge, maxHeight: edge, neutralCompare: true,
    })).then(frame => {
      if (epoch === photoEpoch.current && nativeReadyEpoch.current === epoch && wantedBeforeKey.current === key) {
        setBeforeFrame(frame);
      }
      if (epoch === photoEpoch.current) {
        setOriginalHist({
          histR: frame.histR,
          histG: frame.histG,
          histB: frame.histB,
          histLuma: frame.histLuma,
        });
      }
      return frame;
    });
  }, [comparisonFrames]);

  const scheduleRender = useCallback(
    (
      nextParams: AdjustParams,
      nextCurves: CurveBank,
      mode: 'none' | 'before' | 'split',
      nextLocalCurves: Record<string, CurveBank> = localCurvesRef.current,
      settled = true,
    ) => {
      const epoch = photoEpoch.current;
      if (nativeReadyEpoch.current !== epoch) return;
      const revision = ++effectRevision.current;
      afterDirty.current = true;
      const beforeEdge = 2560;
      const beforeKey = comparisonFrameKey(epoch, nextParams, beforeEdge, dcpProfilePathRef.current);
      wantedBeforeKey.current = beforeKey;
      setBeforeFrame(comparisonFrames.peek(beforeKey) ?? null);
      if (beforePrewarmTimerRef.current !== null) {
        window.clearTimeout(beforePrewarmTimerRef.current);
        beforePrewarmTimerRef.current = null;
      }
      const needsBefore = compareModeRef.current !== 'none';
      renderQueue.cancelSettled();
      regionSeq.current += 1;
      if (settled) {
        pendingWarpReqRef.current = null;
        retouchBlendWarmingKeyRef.current = null;
      }

      // WebGL2 GPU Real-Time Interactive Preview Layer (0-IPC / <1ms 120 FPS drag):
      // For basic color/tone sliders, face/body warp sliders, and single AI retouch sliders,
      // render live on GPU in CanvasViewport without 11 MB RGBA IPC round-trips, then settle
      // to exact Halide + ONNX on mouse release or pause.
      if (
        !settled &&
        afterFrameRef.current &&
        settledFrameParamsRef.current &&
        compareModeRef.current !== 'before' &&
        nextCurves === settledFrameCurvesRef.current &&
        nextLocalCurves === settledFrameLocalCurvesRef.current
      ) {
        const liveDelta = classifyLiveDelta(settledFrameParamsRef.current, nextParams);
        if (liveDelta.kind === 'none') {
          setLiveGpuPreview(null);
          return;
        }
        if (liveDelta.kind === 'color') {
          if (
            shouldUseLiveGpuColorShader(
              backendRef.current?.backend,
              activeMetaRef.current?.isRaw,
            )
          ) {
            setLiveGpuPreview({ colorDelta: liveDelta.delta });
            renderQueue.settle(epoch, () => {
              scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
            });
            return;
          }
          setLiveGpuPreview((prev) => (prev ? null : prev));
        }
        if (liveDelta.kind === 'warp') {
          const baseJson = JSON.stringify(settledFrameParamsRef.current);
          const liveJson = JSON.stringify(nextParams);
          pendingWarpReqRef.current = { epoch, baseJson, liveJson };
          if (!warpGridBusyRef.current) {
            warpGridBusyRef.current = true;
            const flushWarp = async () => {
              try {
                while (pendingWarpReqRef.current) {
                  const req = pendingWarpReqRef.current;
                  pendingWarpReqRef.current = null;
                  if (req.epoch !== photoEpoch.current || nativeReadyEpoch.current !== req.epoch) {
                    continue;
                  }
                  const grid = await window.pixelmaster.computeWarpGrid({
                    baseParamsJson: req.baseJson,
                    liveParamsJson: req.liveJson,
                    gridW: 96,
                    gridH: 96,
                  });
                  if (
                    !grid ||
                    req.epoch !== photoEpoch.current ||
                    nativeReadyEpoch.current !== req.epoch ||
                    settledFrameParamsRef.current === null
                  ) {
                    continue;
                  }
                  // Skip stale warp grid if user already settled the same params
                  if (paramsRef.current === settledFrameParamsRef.current) {
                    continue;
                  }
                  const aligned =
                    grid.data.byteOffset % 4 === 0
                      ? new Float32Array(grid.data.buffer, grid.data.byteOffset, grid.data.byteLength / 4)
                      : new Float32Array(
                          grid.data.buffer.slice(
                            grid.data.byteOffset,
                            grid.data.byteOffset + grid.data.byteLength,
                          ),
                        );
                  setLiveGpuPreview({
                    warpGrid: { width: grid.width, height: grid.height, data: aligned },
                  });
                }
              } catch {
                // Fall through cleanly to settled render on release
              } finally {
                warpGridBusyRef.current = false;
              }
            };
            void flushWarp();
          }
          renderQueue.settle(epoch, () => {
            scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
          });
          return;
        }
        if (liveDelta.kind === 'retouchSingle' && regionTilesRef.current.length === 0) {
          const field = liveDelta.field;
          const settledBase = settledFrameParamsRef.current;
          const baseZero = { ...settledBase, [field]: 0 };
          const blendKey = `${epoch}:${String(field)}:${JSON.stringify(baseZero)}`;
          retouchBlendLatestValRef.current = liveDelta.value;
          const cached = retouchBlendCacheRef.current;
          if (cached && cached.key === blendKey) {
            setLiveGpuPreview({
              blend: {
                frame0: cached.frame0,
                frame100: cached.frame100,
                t: liveDelta.value / 100,
              },
            });
            renderQueue.settle(epoch, () => {
              scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
            });
            return;
          }
          if (retouchBlendWarmingKeyRef.current !== blendKey) {
            retouchBlendWarmingKeyRef.current = blendKey;
            const cJsonWarm = JSON.stringify(nextCurves);
            const lcJsonWarm =
              Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
            const edgeWarm = getDraftMaxEdge(nextParams);
            const p0Json = JSON.stringify(baseZero);
            const p100Json = JSON.stringify({ ...settledBase, [field]: 100 });
            void (async () => {
              try {
                const f0 = await window.pixelmaster.renderPreview({
                  paramsJson: p0Json,
                  curvesJson: cJsonWarm,
                  localCurvesJson: lcJsonWarm,
                  maxWidth: edgeWarm,
                  maxHeight: edgeWarm,
                  neutralCompare: false,
                  interactive: true,
                });
                if (epoch !== photoEpoch.current || retouchBlendWarmingKeyRef.current !== blendKey) {
                  return;
                }
                const f100 = await window.pixelmaster.renderPreview({
                  paramsJson: p100Json,
                  curvesJson: cJsonWarm,
                  localCurvesJson: lcJsonWarm,
                  maxWidth: edgeWarm,
                  maxHeight: edgeWarm,
                  neutralCompare: false,
                  interactive: true,
                });
                if (epoch !== photoEpoch.current || retouchBlendWarmingKeyRef.current !== blendKey) {
                  return;
                }
                retouchBlendCacheRef.current = { key: blendKey, frame0: f0, frame100: f100 };
                setLiveGpuPreview({
                  blend: {
                    frame0: f0,
                    frame100: f100,
                    t: retouchBlendLatestValRef.current / 100,
                  },
                });
              } catch {
                // Settled render on release will still update exact frame
              } finally {
                if (retouchBlendWarmingKeyRef.current === blendKey) {
                  retouchBlendWarmingKeyRef.current = null;
                }
              }
            })();
          }
          renderQueue.settle(epoch, () => {
            scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
          });
          return;
        }
      }

      const effectiveParams = toPreviewParams(nextParams, tabRef.current === 'crop');
      const pJson = JSON.stringify(effectiveParams);
      const cJson = JSON.stringify(nextCurves);
      const lcJson =
        Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
      const recipeSig = `${epoch}:${pJson}:${cJson}:${lcJson ?? ''}`;
      const curRetouchSig = retouchModelSig(effectiveParams, dcpProfilePathRef.current);
      const colorOnlyDelta =
        hasAiRetouchParams(effectiveParams) && lastExactRetouchSigRef.current === curRetouchSig;
      const useInteractive = !settled || colorOnlyDelta;
      const skipRegionBump =
        settled &&
        regionTilesRef.current.length > 0 &&
        regionTilesSeqRef.current === regionRecipeSeq.current &&
        lastRenderedRegionSigRef.current === recipeSig;
      const recipeSeq = skipRegionBump ? regionRecipeSeq.current : ++regionRecipeSeq.current;
      failedRegionKeyRef.current = null;
      const nextRegionCoordKey = comparisonFrameKey(epoch, effectiveParams, 0, null);
      if (regionCoordKeyRef.current !== nextRegionCoordKey) {
        regionCoordKeyRef.current = nextRegionCoordKey;
        clearRegionTiles();
      }
      setRegionLoading(false);
      const nextBeforeRegionKey = comparisonFrameKey(epoch, effectiveParams, 0, dcpProfilePathRef.current);
      if (beforeRegionKeyRef.current !== nextBeforeRegionKey) {
        beforeRegionKeyRef.current = nextBeforeRegionKey;
        setBeforeRegionFrame(null);
      }

      if (!settled) {
        renderQueue.settle(epoch, () => {
          scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
        });
      }
      setRendering(compareModeRef.current !== 'before');
      renderQueue.enqueue({
        kind: 'preview',
        epoch,
        onError: (err) => setErrorMsg(String(err)),
        run: async () => {
          if (nativeReadyEpoch.current !== epoch) return;
          if (needsBefore) {
            const before = await prepareBeforeFrame(effectiveParams, epoch, beforeEdge);
            if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
            if (wantedBeforeKey.current === beforeKey) {
              setAfterFrame(previous => previous ?? before);
            }
            if (compareModeRef.current === 'before') return;
          }
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const zoomedRegion =
            tabRef.current === 'crop'
              ? null
              : computeRegionViewport(
                  computePhotoExtent(activeMetaRef.current, effectiveParams),
                  afterFrameRef.current,
                  effectiveParams,
                  viewportSizeRef.current,
                  zoomRef.current,
                  panRef.current,
                  dpr,
                );
          if (!settled) {
            const canDragTiles =
              Boolean(zoomedRegion) &&
              (!hasAiRetouchParams(nextParams) || colorOnlyDelta || lastRegionMsRef.current <= 600);
            if (zoomedRegion && canDragTiles) {
              const dragCells =
                !hasAiRetouchParams(nextParams) || colorOnlyDelta || lastRegionMsRef.current <= 120
                  ? zoomedRegion.visibleCells.slice(0, 4)
                  : [zoomedRegion.visibleCells[0] ?? zoomedRegion.dragTile];
              const tRegStart = performance.now();
              let renderedCount = 0;
              for (let idx = 0; idx < dragCells.length; idx++) {
                const cell = dragCells[idx];
                const tile = await window.pixelmaster.renderRegion({
                  paramsJson: pJson,
                  curvesJson: cJson,
                  localCurvesJson: lcJson,
                  originX: cell.x0,
                  originY: cell.y0,
                  width: cell.w,
                  height: cell.h,
                  neutralCompare: false,
                  interactive: true,
                });
                if (
                  epoch !== photoEpoch.current ||
                  nativeReadyEpoch.current !== epoch ||
                  recipeSeq !== regionRecipeSeq.current
                ) {
                  return;
                }
                renderedCount += 1;
                upsertRegionTiles([tile], recipeSeq, false);
              }
              lastRegionMsRef.current = (performance.now() - tRegStart) / Math.max(1, renderedCount);
              lastRenderedRegionSigRef.current = recipeSig;
              failedRegionKeyRef.current = null;
              return;
            }
            if (zoomedRegion && regionTilesRef.current.length > 0) {
              // Keep existing high-res tiles visible while dragging until settled tiles arrive
              // instead of clearing them and flashing low-res full-frame preview.
              return;
            }
            const edge = getDraftMaxEdge(nextParams);
            const draft = await window.pixelmaster.renderPreview({
              paramsJson: pJson,
              curvesJson: cJson,
              localCurvesJson: lcJson,
              maxWidth: edge,
              maxHeight: edge,
              neutralCompare: false,
              interactive: true,
            });
            if (epoch !== photoEpoch.current) return;
            lastDraftMsRef.current = draft.gpuMs;
            settledFrameParamsRef.current = nextParams;
            settledFrameCurvesRef.current = nextCurves;
            settledFrameLocalCurvesRef.current = nextLocalCurves;
            setAfterFrame(draft);
            setLiveGpuPreview(null);
            setPhotoLoading(false);
            if (revision === effectRevision.current) afterDirty.current = false;
            return;
          }

          if (zoomedRegion && !skipRegionBump) {
            const targetCells = zoomedRegion.visibleCells.slice(0, 12);
            const tRegStart = performance.now();
            let renderedCount = 0;
            for (let idx = 0; idx < targetCells.length; idx++) {
              const cell = targetCells[idx];
              const tile = await window.pixelmaster.renderRegion({
                paramsJson: pJson,
                curvesJson: cJson,
                localCurvesJson: lcJson,
                originX: cell.x0,
                originY: cell.y0,
                width: cell.w,
                height: cell.h,
                neutralCompare: false,
                interactive: useInteractive,
              });
              if (
                epoch !== photoEpoch.current ||
                nativeReadyEpoch.current !== epoch ||
                recipeSeq !== regionRecipeSeq.current
              ) {
                return;
              }
              renderedCount += 1;
              upsertRegionTiles([tile], recipeSeq, false);
            }
            lastRegionMsRef.current = (performance.now() - tRegStart) / Math.max(1, renderedCount);
            lastRenderedRegionSigRef.current = recipeSig;
            failedRegionKeyRef.current = null;
            if (!useInteractive && hasAiRetouchParams(nextParams)) {
              lastExactRetouchSigRef.current = curRetouchSig;
            }
          }

          const edge = getSettledMaxEdge(nextParams, zoomedRegion !== null);
          const after = await window.pixelmaster.renderPreview({
            paramsJson: pJson,
            curvesJson: cJson,
            localCurvesJson: lcJson,
            maxWidth: edge,
            maxHeight: edge,
            neutralCompare: false,
            interactive: useInteractive,
          });
          if (epoch !== photoEpoch.current) return;
          if (!useInteractive && hasAiRetouchParams(nextParams)) {
            lastExactRetouchSigRef.current = curRetouchSig;
          }
          settledFrameParamsRef.current = nextParams;
          settledFrameCurvesRef.current = nextCurves;
          settledFrameLocalCurvesRef.current = nextLocalCurves;
          pendingWarpReqRef.current = null;
          retouchBlendWarmingKeyRef.current = null;
          setAfterFrame(after);
          if (paramsRef.current === nextParams) {
            setLiveGpuPreview(null);
          }
          setPhotoLoading(false);
          if (revision === effectRevision.current) afterDirty.current = false;
          if (!comparisonFrames.peek(beforeKey)) {
            beforePrewarmTimerRef.current = window.setTimeout(() => {
              if (epoch === photoEpoch.current && revision === effectRevision.current && !comparisonFrames.peek(beforeKey)) {
                void prepareBeforeFrame(nextParams, epoch, beforeEdge).catch(() => {});
              }
            }, 800);
          }
        },
      });
    },
    [renderQueue, comparisonFrames, prepareBeforeFrame, getSettledMaxEdge, getDraftMaxEdge, clearRegionTiles, upsertRegionTiles],
  );

  const switchCompare = useCallback((mode: 'none' | 'before' | 'split') => {
    setCompareMode(mode);
    regionSeq.current += 1;
    if (!params || nativeReadyEpoch.current !== photoEpoch.current) return;
    if (mode === 'before') {
      renderQueue.clear();
      setRendering(false);
    }
    if (mode !== 'none') {
      const epoch = photoEpoch.current;
      const edge = 2560;
      const key = comparisonFrameKey(epoch, params, edge, dcpProfilePathRef.current);
      wantedBeforeKey.current = key;
      const cached = comparisonFrames.peek(key);
      setBeforeFrame(cached ?? null);
      if (!cached) {
        void prepareBeforeFrame(params, epoch, edge).catch(err => {
          if (epoch === photoEpoch.current && wantedBeforeKey.current === key) setErrorMsg(String(err));
        });
      }
    }
    if (mode !== 'before' && afterDirty.current) {
      scheduleRender(params, curves, mode, localCurvesRef.current);
    }
  }, [params, curves, renderQueue, comparisonFrames, prepareBeforeFrame, getSettledMaxEdge, scheduleRender, setCompareMode]);

  useEffect(() => {
    const epoch = photoEpoch.current;
    void (async () => {
      try {
        const [defJson, info, presetList, projectList, startupPhoto] = await Promise.all([
          window.pixelmaster.defaultParamsJson(),
          window.pixelmaster.probeBackend(),
          window.pixelmaster.listPresets(),
          window.pixelmaster.listProjects(),
          window.pixelmaster.getStartupPhoto(),
        ]);
        if (epoch !== photoEpoch.current) return;
        const parsed = JSON.parse(defJson) as AdjustParams;
        setDefaultParams(parsed);
        setParams(parsed);
        setBackend(info);
        setPresets(presetList);
        setProjects(projectList);
        void refreshDcpProfiles(null);
        for (const proj of projectList) {
          if (proj.coverPath) {
            window.pixelmaster
              .readThumbnail(proj.coverPath, 360)
              .then((url) => setThumbnails((prev) => ({ ...prev, [proj.coverPath!]: url })))
              .catch(() => {});
          }
        }

        if (startupPhoto) {
          setView('workspace');
          setPhotoLoading(true);
          const initial: PhotoRecord = {
            path: startupPhoto,
            params: defaultParamsForPhoto(parsed, startupPhoto),
            curves: defaultCurves(),
            localCurves: {},
            dcpProfilePath: null,
          };
          setPhotos([initial]);
          setActiveIndex(0);
          setDcpProfilePath(null);
          if (isRawPhotoPath(startupPhoto)) {
            void window.pixelmaster
              .readThumbnail(startupPhoto, 1600)
              .then((url) => {
                if (epoch === photoEpoch.current) setLoadingThumbUrl(url);
              })
              .catch(() => {});
          }
          const meta = await window.pixelmaster.loadPhoto(startupPhoto);
          if (epoch !== photoEpoch.current) return;
          setActiveMeta(meta);
          setAiSummary(meta.aiAnalysis ?? null);
          void refreshDcpProfiles(meta);
          setHistoryByPhoto({
            [startupPhoto]: createInitialHistory(initial.params, initial.curves),
          });
          nativeReadyEpoch.current = epoch;
          scheduleRender(initial.params, initial.curves, 'none', {});
        }
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    })();
  }, [scheduleRender, refreshDcpProfiles]);

  const selectPhoto = useCallback(
    async (idx: number, listOverride?: PhotoRecord[]) => {
      const list = listOverride ?? photos;
      const target = list[idx];
      if (!target) return;
      const epoch = invalidatePhoto();
      const nextDcp = target.dcpProfilePath ?? null;
      const restoredMaskUi: CustomMaskUiState = target.customMasks
        ? {
            ...(target.customMasks as CustomMaskUiState),
            overlay: false,
            layersViewOpen: false,
            armedTool: 'none',
          }
        : createDefaultCustomMaskUiState();
      setActiveIndex(idx);
      setActiveMeta(null);
      setAfterFrame(null);
      setPhotoLoading(true);
      setLoadingThumbUrl(null);
      void window.pixelmaster
        .readThumbnail(target.path, 1600)
        .then((url) => {
          if (epoch === photoEpoch.current) setLoadingThumbUrl(url);
        })
        .catch(() => {});
      setAiSummary(null);
      setFaceThumbnails({});
      hoverPreviewSeqRef.current += 1;
      setOverlayFrame(null);
      setBeforeFrame(null);
      clearRegionTiles();
      setBeforeRegionFrame(null);
      setRegionLoading(false);
      beforeRegionKeyRef.current = null;
      setErrorMsg(null);
      setParams(target.params);
      setCurves(target.curves);
      setLocalCurves(target.localCurves ?? {});
      setCustomMaskUi(restoredMaskUi);
      setDcpProfilePath(nextDcp);

      try {
        const meta = await window.pixelmaster.loadPhoto(target.path);
        if (epoch !== photoEpoch.current) return;
        setActiveMeta(meta);
        // The native side restores a cached analysis during loadPhoto, so a
        // previously analyzed photo comes back ready without re-running models.
        setAiSummary(meta.aiAnalysis ?? null);
        void refreshDcpProfiles(meta);
        setHistoryByPhoto((prev) =>
          prev[target.path]
            ? prev
            : { ...prev, [target.path]: createInitialHistory(target.params, target.curves) },
        );
        if (nextDcp) {
          await window.pixelmaster.setDcpProfile(nextDcp, target.params.profileAmount ?? 100);
          if (epoch !== photoEpoch.current) return;
        }
        const hasCustomMasks =
          restoredMaskUi.active.some(Boolean) ||
          restoredMaskUi.document.slots.some((s) => s.components.length > 0);
        if (hasCustomMasks) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            restoredMaskUi.document,
            target.params.crop,
          );
          await window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
        }
        // Restore per-photo manual Liquify & Clone/Repair states before initial render
        if (target.manualLiquify) {
          const rawL = await window.pixelmaster
            .liquifyCommand(JSON.stringify({ action: 'importState', state: target.manualLiquify }))
            .catch(() => null);
          if (rawL && epoch === photoEpoch.current) {
            const st = JSON.parse(rawL);
            setLiquifyStatus({
              active: Boolean(st.active),
              hasFreeze: Boolean(st.hasFreeze),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
            });
          }
        }
        if (target.manualRepair) {
          const rawR = await window.pixelmaster
            .repairCommand(JSON.stringify({ action: 'importState', state: target.manualRepair }))
            .catch(() => null);
          if (rawR && epoch === photoEpoch.current) {
            const st = JSON.parse(rawR);
            setRepairStatus({
              active: Boolean(st.active),
              count: Number(st.count ?? 0),
              canUndo: Boolean(st.canUndo),
              canRedo: Boolean(st.canRedo),
            });
          }
        }
        if (epoch !== photoEpoch.current) return;
        nativeReadyEpoch.current = epoch;
        if (compareMode !== 'none') {
          const edge = 2560;
          const key = comparisonFrameKey(epoch, target.params, edge, dcpProfilePathRef.current);
          wantedBeforeKey.current = key;
          void prepareBeforeFrame(target.params, epoch, edge).catch(err => {
            if (epoch === photoEpoch.current && wantedBeforeKey.current === key) setErrorMsg(String(err));
          });
        }
        void scheduleRender(target.params, target.curves, compareMode, target.localCurves ?? {});
      } catch (err) {
        if (epoch === photoEpoch.current) {
          setPhotoLoading(false);
          setErrorMsg(String(err));
        }
      }
    },
    [
      photos,
      compareMode,
      scheduleRender,
      prepareBeforeFrame,
      refreshDcpProfiles,
      invalidatePhoto,
      setCustomMaskUi,
      setDcpProfilePath,
    ],
  );

  const refreshProjects = useCallback(async () => {
    try {
      const list = await window.pixelmaster.listProjects();
      setProjects(list);
      for (const proj of list) {
        if (proj.coverPath) {
          window.pixelmaster
            .readThumbnail(proj.coverPath, 360)
            .then((url) => setThumbnails((prev) => ({ ...prev, [proj.coverPath!]: url })))
            .catch(() => {});
        }
      }
    } catch {
      // ignore project refresh error
    }
  }, []);

  const importPhotoPaths = async (chosen: string[], enterWorkspace = true) => {
    if (!defaultParams || !chosen.length) return;
    if (enterWorkspace) {
      setView('workspace');
    }
    const existing = new Set(photos.map((p) => p.path));
    const added: PhotoRecord[] = chosen
      .filter((p) => !existing.has(p))
      .map((p) => ({
        path: p,
        params: defaultParamsForPhoto(defaultParams, p),
        curves: defaultCurves(),
        localCurves: {},
      }));
    const nextPhotos = [...photos, ...added];
    const nextIdx = activeIndex < 0 && nextPhotos.length > 0 ? 0 : added.length > 0 ? photos.length : activeIndex;
    setPhotos(nextPhotos);

    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({ version: 2, current: nextPhotos.length > 0 ? Math.max(0, nextIdx) : -1, photos: nextPhotos }),
        )
        .catch(() => {});
      void refreshProjects();
    }

    if (activeIndex < 0 && nextPhotos.length > 0) {
      await selectPhoto(0, nextPhotos);
    } else if (added.length > 0) {
      await selectPhoto(photos.length, nextPhotos);
    }
    loadThumbnailsQueue(added, 280);
  };

  const handleOpenPhotos = async (enterWorkspace = true) => {
    const chosen = await window.pixelmaster.openPhotosDialog();
    await importPhotoPaths(chosen, enterWorkspace);
  };

  const handleOpenFolder = async (enterWorkspace = true) => {
    const chosen = await window.pixelmaster.openPhotosFolderDialog();
    await importPhotoPaths(chosen, enterWorkspace);
  };

  const handleRemovePhoto = async (idx: number) => {
    const nextPhotos = photos.filter((_, i) => i !== idx);
    let nextIdx = activeIndex;
    if (nextPhotos.length === 0) {
      nextIdx = -1;
    } else if (idx === activeIndex) {
      nextIdx = Math.min(idx, nextPhotos.length - 1);
    } else if (idx < activeIndex) {
      nextIdx = activeIndex - 1;
    }

    setPhotos(nextPhotos);
    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({ version: 2, current: nextIdx, photos: nextPhotos }),
        )
        .catch(() => {});
      void refreshProjects();
    }

    if (nextIdx >= 0) {
      await selectPhoto(nextIdx, nextPhotos);
    } else {
      invalidatePhoto();
      setActiveIndex(-1);
      setActiveMeta(null);
      setAfterFrame(null);
      setBeforeFrame(null);
      setOverlayFrame(null);
      setAiSummary(null);
      setFaceThumbnails({});
      setCustomMaskUi(createDefaultCustomMaskUiState());
      if (defaultParams) {
        setParams(structuredClone(defaultParams));
        setCurves(defaultCurves());
        setLocalCurves({});
        localCurvesRef.current = {};
      }
    }
  };

  const activePhoto = photos[activeIndex] ?? null;
  const activeHistory = activePhoto ? historyByPhoto[activePhoto.path] : undefined;
  const regionTilesRef = useRef<RegionFrame[]>([]);
  regionTilesRef.current = regionTiles;
  const beforeRegionFrameRef = useRef<RegionFrame | null>(null);
  beforeRegionFrameRef.current = beforeRegionFrame;
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const curvesRef = useRef(curves);
  curvesRef.current = curves;

  const photoExtent = computePhotoExtent(
    activeMeta,
    params ? toPreviewParams(params, tab === 'crop') : null,
  );

  const tilesCoverCell = (
    tiles: RegionFrame[],
    cell: { x0: number; y0: number; w: number; h: number },
    estFullW: number,
    estFullH: number,
  ) =>
    tiles.some(
      (frame) =>
        frame.fullWidth === estFullW &&
        frame.fullHeight === estFullH &&
        frame.originX <= cell.x0 &&
        frame.originY <= cell.y0 &&
        frame.originX + frame.width >= cell.x0 + cell.w &&
        frame.originY + frame.height >= cell.y0 + cell.h,
    );

  const regionViewportInfo = (() => {
    const refFrame = compareMode === 'before' ? (beforeFrame ?? afterFrame) : afterFrame;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const geom = computeRegionViewport(photoExtent, refFrame, params, viewportSize, zoom, pan, dpr);
    if (!geom) return null;

    const currentTiles = regionTiles.filter(
      (t) =>
        regionTileSeqsRef.current.get(`${t.originX},${t.originY},${t.width},${t.height}`) ===
        regionRecipeSeq.current,
    );
    const missingCells = geom.visibleCells.filter(
      (cell) => !tilesCoverCell(currentTiles, cell, geom.estFullW, geom.estFullH),
    );
    const needAfter = compareMode !== 'before' && missingCells.length > 0;
    const needBefore =
      compareMode !== 'none' &&
      !(
        beforeRegionFrame &&
        beforeRegionFrame.fullWidth === geom.estFullW &&
        beforeRegionFrame.fullHeight === geom.estFullH &&
        beforeRegionFrame.originX <= geom.visX0 &&
        beforeRegionFrame.originY <= geom.visY0 &&
        beforeRegionFrame.originX + beforeRegionFrame.width >= geom.visX1 &&
        beforeRegionFrame.originY + beforeRegionFrame.height >= geom.visY1
      );
    return {
      afterTile: missingCells[0] ?? geom.afterTile,
      missingCells,
      beforeTileRect: geom.beforeTileRect,
      needAfter,
      needBefore,
      ready: !needAfter && !needBefore,
    };
  })();

  const regionHighResReady = Boolean(regionViewportInfo?.ready);

  useEffect(() => {
    const epoch = photoEpoch.current;
    if (!activePhoto || nativeReadyEpoch.current !== epoch) {
      return;
    }
    if (rendering || !activeMeta || !params || !regionViewportInfo || tab === 'crop') {
      return;
    }
    if (!regionViewportInfo.needAfter && !regionViewportInfo.needBefore) {
      return;
    }
    if (regionPumpRunningRef.current) {
      return;
    }

    regionPumpRunningRef.current = true;
    const kickPump = async () => {
      try {
        while (epoch === photoEpoch.current && nativeReadyEpoch.current === epoch) {
          const curParams = paramsRef.current;
          const curMeta = activeMetaRef.current;
          if (!curParams || !curMeta) break;
          const curExtent = computePhotoExtent(curMeta, curParams);
          const curRef = compareModeRef.current === 'before' ? (beforeFrameRef.current ?? afterFrameRef.current) : afterFrameRef.current;
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const geom = computeRegionViewport(
            curExtent,
            curRef,
            curParams,
            viewportSizeRef.current,
            zoomRef.current,
            panRef.current,
            dpr,
          );
          if (!geom) break;

          const recipeSeq = regionRecipeSeq.current;
          const currentTiles = regionTilesRef.current.filter(
            (t) =>
              regionTileSeqsRef.current.get(`${t.originX},${t.originY},${t.width},${t.height}`) ===
              recipeSeq,
          );
          const missingCells = geom.visibleCells.filter(
            (cell) => !tilesCoverCell(currentTiles, cell, geom.estFullW, geom.estFullH),
          );
          const needAfter = compareModeRef.current !== 'before' && missingCells.length > 0;
          const br = beforeRegionFrameRef.current;
          const needBefore =
            compareModeRef.current !== 'none' &&
            !(
              br &&
              br.fullWidth === geom.estFullW &&
              br.fullHeight === geom.estFullH &&
              br.originX <= geom.visX0 &&
              br.originY <= geom.visY0 &&
              br.originX + br.width >= geom.visX1 &&
              br.originY + br.height >= geom.visY1
            );
          if (!needAfter && !needBefore) break;

          const target = missingCells[0] ?? geom.afterTile;
          const expectedBeforeKey = comparisonFrameKey(epoch, curParams, 0, dcpProfilePathRef.current);
          const requestKey = `${epoch}:${recipeSeq}:${compareModeRef.current}:${target.x0},${target.y0},${target.w},${target.h}:${geom.beforeTileRect.x0},${geom.beforeTileRect.y0},${geom.beforeTileRect.w},${geom.beforeTileRect.h}`;
          if (failedRegionKeyRef.current === requestKey) break;

          const lcMap = localCurvesRef.current;
          const lcJson = Object.keys(lcMap).length > 0 ? JSON.stringify(lcMap) : null;
          const pJson = JSON.stringify(curParams);
          const cJson = JSON.stringify(curvesRef.current);
          const curRetouchSig = retouchModelSig(curParams, dcpProfilePathRef.current);
          const useInteractive =
            hasAiRetouchParams(curParams) && lastExactRetouchSigRef.current === curRetouchSig;

          const reqSeq = ++regionSeq.current;
          let completed = false;
          await new Promise<void>((resolve) => {
            renderQueue.enqueue({
              kind: 'region',
              epoch,
              onDrop: () => resolve(),
              onError: (err) => {
                if (epoch === photoEpoch.current) setErrorMsg(String(err));
                resolve();
              },
              run: async () => {
                if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) {
                  resolve();
                  return;
                }
                setRegionLoading(true);
                try {
                  if (needAfter) {
                    const tReg = performance.now();
                    const tile = await window.pixelmaster.renderRegion({
                      paramsJson: pJson,
                      curvesJson: cJson,
                      localCurvesJson: lcJson,
                      originX: target.x0,
                      originY: target.y0,
                      width: target.w,
                      height: target.h,
                      neutralCompare: false,
                      interactive: useInteractive,
                    });
                    if (
                      epoch === photoEpoch.current &&
                      nativeReadyEpoch.current === epoch &&
                      recipeSeq === regionRecipeSeq.current
                    ) {
                      lastRegionMsRef.current = performance.now() - tReg;
                      failedRegionKeyRef.current = null;
                      upsertRegionTiles([tile], recipeSeq, false);
                      completed = true;
                    }
                  }
                  if (needBefore) {
                    const beforeTile = await window.pixelmaster.renderRegion({
                      paramsJson: pJson,
                      curvesJson: null,
                      localCurvesJson: null,
                      originX: geom.beforeTileRect.x0,
                      originY: geom.beforeTileRect.y0,
                      width: geom.beforeTileRect.w,
                      height: geom.beforeTileRect.h,
                      neutralCompare: true,
                    });
                    if (
                      epoch === photoEpoch.current &&
                      nativeReadyEpoch.current === epoch &&
                      beforeRegionKeyRef.current === expectedBeforeKey
                    ) {
                      failedRegionKeyRef.current = null;
                      setBeforeRegionFrame(beforeTile);
                      completed = true;
                    }
                  }
                } catch (err) {
                  failedRegionKeyRef.current = requestKey;
                  throw err;
                } finally {
                  if (reqSeq === regionSeq.current && epoch === photoEpoch.current) {
                    setRegionLoading(false);
                  }
                  resolve();
                }
              },
            });
          });
          if (!completed) break;
        }
      } finally {
        regionPumpRunningRef.current = false;
      }
    };
    void kickPump();
  }, [zoom, pan, viewportSize, compareMode, rendering, activePhoto, activeMeta, afterFrame, beforeFrame, regionTiles, beforeRegionFrame, params, curves, localCurves, renderQueue, upsertRegionTiles]);

  const commitState = useCallback(
    (nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
      const prevParams = params;
      const cropChanged = prevParams ? nextParams.crop !== prevParams.crop : false;
      const cropOverlayOnlyInCropTab =
        tabRef.current === 'crop' &&
        Boolean(prevParams) &&
        cropChanged &&
        prevParams!.crop.quarterTurns === nextParams.crop.quarterTurns &&
        prevParams!.crop.flipH === nextParams.crop.flipH &&
        prevParams!.crop.flipV === nextParams.crop.flipV &&
        prevParams!.keystoneV === nextParams.keystoneV &&
        prevParams!.keystoneH === nextParams.keystoneH &&
        prevParams!.distortion === nextParams.distortion;
      setParams(nextParams);
      setCurves(nextCurves);
      if (activePhoto) {
        if (commit) {
          setPhotos((prev) => {
            const curItem = prev[activeIndex];
            if (!curItem) return prev;
            const updatedSource: PhotoRecord = {
              ...curItem,
              params: nextParams,
              curves: nextCurves,
            };
            if (!autoSyncRef.current || prev.length <= 1) {
              return prev.map((item, i) => (i === activeIndex ? updatedSource : item));
            }
            const targets = new Set(
              resolveSyncTargetIndices(
                prev.length,
                activeIndex,
                syncScopeRef.current,
                selectedPhotoIndicesRef.current,
              ),
            );
            return prev.map((item, i) =>
              i === activeIndex
                ? updatedSource
                : targets.has(i)
                  ? applySyncSettings(updatedSource, item, syncGroupsRef.current)
                  : item,
            );
          });
          setHistoryByPhoto((prev) => {
            const cur = prev[activePhoto.path] ?? createInitialHistory(nextParams, nextCurves);
            return {
              ...prev,
              [activePhoto.path]: pushHistoryStep(
                cur,
                { label: field ?? '调整', field, params: nextParams, curves: nextCurves },
                true,
              ),
            };
          });
        }
        if (cropOverlayOnlyInCropTab) {
          return;
        }
        if (cropChanged && tabRef.current !== 'crop' && customMaskUiRef.current.active.some(Boolean)) {
          const epoch = photoEpoch.current;
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            customMaskUiRef.current.document,
            nextParams.crop,
          );
          void window.pixelmaster
            .applyCustomMasks(docJson, cropJson)
            .then(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
              }
            })
            .catch(() => {
              if (epoch === photoEpoch.current) {
                void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
              }
            });
          return;
        }
        void scheduleRender(nextParams, nextCurves, compareMode, localCurvesRef.current, commit);
      }
    },
    [activePhoto, activeIndex, compareMode, params, scheduleRender],
  );

  const commitLocalCurves = useCallback(
    (nextLocal: Record<string, CurveBank>, commit: boolean) => {
      setLocalCurves(nextLocal);
      if (activePhoto && params) {
        if (commit) {
          setPhotos((prev) => {
            const curItem = prev[activeIndex];
            if (!curItem) return prev;
            const updatedSource: PhotoRecord = { ...curItem, localCurves: nextLocal };
            if (!autoSyncRef.current || !syncGroupsRef.current.localMasks || prev.length <= 1) {
              return prev.map((item, i) => (i === activeIndex ? updatedSource : item));
            }
            const targets = new Set(
              resolveSyncTargetIndices(
                prev.length,
                activeIndex,
                syncScopeRef.current,
                selectedPhotoIndicesRef.current,
              ),
            );
            return prev.map((item, i) =>
              i === activeIndex
                ? updatedSource
                : targets.has(i)
                  ? applySyncSettings(updatedSource, item, {
                      ...syncGroupsRef.current,
                      color: false,
                      retouch: false,
                      geometry: false,
                      crop: false,
                      manual: false,
                      localMasks: true,
                    })
                  : item,
            );
          });
        }
        void scheduleRender(params, curves, compareMode, nextLocal, commit);
      }
    },
    [activePhoto, activeIndex, params, curves, compareMode, scheduleRender],
  );

  const persistPhotoMaskState = useCallback(
    (nextUi: CustomMaskUiState, nextParams?: AdjustParams, nextLocal?: Record<string, CurveBank>) => {
      if (!activePhoto) return;
      setPhotos((prev) =>
        prev.map((item, i) =>
          i === activeIndex
            ? {
                ...item,
                customMasks: nextUi,
                ...(nextParams ? { params: nextParams } : {}),
                ...(nextLocal ? { localCurves: nextLocal } : {}),
              }
            : item,
        ),
      );
    },
    [activePhoto, activeIndex],
  );

  const applyCustomDocAndRender = useCallback(
    async (
      doc: CustomMaskDocument,
      nextParams?: AdjustParams,
      nextLocal?: Record<string, CurveBank>,
      commit = true,
    ) => {
      const targetParams = nextParams ?? params;
      if (!activePhoto || !targetParams) return;
      const epoch = photoEpoch.current;
      const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(doc, targetParams.crop);
      try {
        await window.pixelmaster.applyCustomMasks(docJson, cropJson);
        if (epoch !== photoEpoch.current) return;
        void scheduleRender(
          targetParams,
          curves,
          compareModeRef.current,
          nextLocal ?? localCurvesRef.current,
          commit,
        );
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    },
    [activePhoto, params, curves, scheduleRender],
  );

  const refreshOverlayForUi = useCallback(
    async (ui: CustomMaskUiState) => {
      if (!ui.overlay || !activePhoto) {
        setOverlayFrame(null);
        return;
      }
      if (ui.areaScope === 'main') {
        const epoch = photoEpoch.current;
        const maskZero = ui.personSlot === 0 ? 0 : 1 + ui.personSlot;
        try {
          const res = await window.pixelmaster.getLocalOverlay(maskZero, ui.semanticId);
          if (epoch === photoEpoch.current) setOverlayFrame(res);
        } catch {
          if (epoch === photoEpoch.current) setOverlayFrame(null);
        }
        return;
      }
      if (ui.areaScope === 'other' && ui.otherTarget === 'bg') {
        const epoch = photoEpoch.current;
        try {
          const res = await window.pixelmaster.getLocalOverlay(1, 11);
          if (epoch === photoEpoch.current) setOverlayFrame(res);
        } catch {
          if (epoch === photoEpoch.current) setOverlayFrame(null);
        }
        return;
      }
      // Custom slots / luminance / color ranges use SVG overlay or active mask strokes in CanvasViewport.
      setOverlayFrame(null);
    },
    [activePhoto],
  );

  const handlePreviewAiMaskOverlay = useCallback(
    (target: { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' } | null) => {
      const seq = ++hoverPreviewSeqRef.current;
      if (!target || !activePhoto) {
        void refreshOverlayForUi(customMaskUiRef.current);
        return;
      }
      const epoch = photoEpoch.current;
      const maskZero = target.kind === 'bg' ? 1 : target.personSlot === 0 ? 0 : 1 + target.personSlot;
      const semantic = target.kind === 'bg' ? 11 : target.semanticId;
      void window.pixelmaster
        .getLocalOverlay(maskZero, semantic)
        .then((res) => {
          if (epoch === photoEpoch.current && seq === hoverPreviewSeqRef.current) {
            setOverlayFrame(res);
          }
        })
        .catch(() => {
          if (epoch === photoEpoch.current && seq === hoverPreviewSeqRef.current) {
            setOverlayFrame(null);
          }
        });
    },
    [activePhoto, refreshOverlayForUi],
  );

  const handleToggleMaskOverlay = useCallback(
    (show: boolean) => {
      hoverPreviewSeqRef.current += 1;
      const nextUi = { ...customMaskUiRef.current, overlay: show };
      setCustomMaskUi(nextUi);
      void refreshOverlayForUi(nextUi);
    },
    [refreshOverlayForUi, setCustomMaskUi],
  );

  const handleUpdateCustomMaskUi = useCallback(
    (updater: (prev: CustomMaskUiState) => CustomMaskUiState, applyToEngine = false) => {
      const nextUi = updater(customMaskUiRef.current);
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi);
      if (applyToEngine) {
        void applyCustomDocAndRender(nextUi.document, undefined, undefined, true);
      }
      if (nextUi.overlay) {
        void refreshOverlayForUi(nextUi);
      } else {
        setOverlayFrame(null);
      }
    },
    [applyCustomDocAndRender, persistPhotoMaskState, refreshOverlayForUi, setCustomMaskUi],
  );

  const handleSelectAiScope = useCallback(
    (personSlot: number, semanticId: number) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      const draftUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'main',
        personSlot,
        semanticId,
        armedTool: 'none',
      };
      const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(draftUi);
      const nextAdded =
        record !== null && !prev.addedAiRecords.includes(record)
          ? [...prev.addedAiRecords, record]
          : prev.addedAiRecords;
      const nextUi: CustomMaskUiState = {
        ...draftUi,
        addedAiRecords: nextAdded,
      };
      setCustomMaskUi(nextUi);
      const nextParams = syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic);
      setParams(nextParams);
      persistPhotoMaskState(nextUi, nextParams);
      void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
      if (nextUi.overlay) void refreshOverlayForUi(nextUi);
    },
    [params, curves, scheduleRender, persistPhotoMaskState, refreshOverlayForUi, setCustomMaskUi],
  );

  const handleSelectOtherTarget = useCallback(
    (target: OtherMaskTarget) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      if (target === 'bg') {
        const nextAdded = prev.addedAiRecords.includes(17)
          ? prev.addedAiRecords
          : [...prev.addedAiRecords, 17];
        const nextUi: CustomMaskUiState = {
          ...prev,
          areaScope: 'other',
          otherTarget: 'bg',
          addedAiRecords: nextAdded,
          armedTool: 'none',
        };
        setCustomMaskUi(nextUi);
        const nextParams = syncLegacyFieldsForRecord(params, 17, 2, 0);
        setParams(nextParams);
        persistPhotoMaskState(nextUi, nextParams);
        void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
        if (nextUi.overlay) void refreshOverlayForUi(nextUi);
        return;
      }

      const targetDef = TURING_OTHER_TARGETS.find((t) => t.id === target);
      const targetLabel = targetDef?.label ?? '亮度区域';
      const lower = targetDef?.lower ?? 0;
      const upper = targetDef?.upper ?? 0.35;

      // Activate an existing slot for this tonal zone if already added; otherwise create in next free slot.
      const existingIdx = prev.active.findIndex((isActive, idx) => isActive && prev.names[idx] === targetLabel);
      const freeIdx = prev.active.findIndex((a) => !a);
      const slotIdx: number = existingIdx >= 0 ? existingIdx : freeIdx >= 0 ? freeIdx : 7;

      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      if (existingIdx < 0) {
        nextSlots[slotIdx] = {
          ...emptySlot(),
          components: [
            {
              operation: 'add',
              geometry: {
                kind: 'luminance-range',
                lower,
                upper,
                feather: 0.35,
                density: 1.0,
              },
            },
          ],
        };
      }
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[slotIdx] = true;
      const nextNames = [...prev.names] as CustomMaskUiState['names'];
      nextNames[slotIdx] = targetLabel;

      const nextUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'other',
        otherTarget: target,
        selectedSlot: slotIdx,
        active: nextActive,
        names: nextNames,
        armedTool: 'none',
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      const record = 102 + slotIdx;
      const nextParams = syncLegacyFieldsForRecord(params, record, 7 + slotIdx, 0);
      setParams(nextParams);
      persistPhotoMaskState(nextUi, nextParams);
      if (existingIdx < 0) {
        void applyCustomDocAndRender(nextUi.document, nextParams, undefined, true);
      } else {
        void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
      }
      if (nextUi.overlay) void refreshOverlayForUi(nextUi);
    },
    [
      params,
      curves,
      scheduleRender,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      refreshOverlayForUi,
      setCustomMaskUi,
    ],
  );

  const handleCreateCustomSlot = useCallback(
    (initialTool: CustomMaskToolKind) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      const freeIdx = prev.active.findIndex((a) => !a);
      if (freeIdx < 0) {
        setErrorMsg('最多支持 8 个自定义蒙版图层');
        return;
      }
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[freeIdx] = emptySlot();
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[freeIdx] = true;
      const nextNames = [...prev.names] as CustomMaskUiState['names'];
      nextNames[freeIdx] = `蒙版 ${freeIdx + 1}`;

      const nextUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'custom',
        selectedSlot: freeIdx,
        active: nextActive,
        names: nextNames,
        armedTool: initialTool,
        layersViewOpen: false,
        document: { version: 1, slots: nextSlots },
      };
      const record = 102 + freeIdx;
      const clearedParams = clearRecord(params, record);
      const syncedParams = syncLegacyFieldsForRecord(clearedParams, record, 7 + freeIdx, 0);
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(record)];
      setCustomMaskUi(nextUi);
      setParams(syncedParams);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, syncedParams, nextLocal);
      void applyCustomDocAndRender(nextUi.document, syncedParams, nextLocal, true);
    },
    [params, persistPhotoMaskState, applyCustomDocAndRender, setCustomMaskUi],
  );

  const handleDeleteCustomSlot = useCallback(
    (slotIdx: number) => {
      if (!params || slotIdx < 0 || slotIdx >= 8) return;
      const prev = customMaskUiRef.current;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[slotIdx] = emptySlot();
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[slotIdx] = false;
      const fallbackIdx = nextActive.findIndex((a) => a);
      const nextSelected =
        prev.selectedSlot === slotIdx ? (fallbackIdx >= 0 ? fallbackIdx : null) : prev.selectedSlot;

      const nextUi: CustomMaskUiState = {
        ...prev,
        selectedSlot: nextSelected,
        active: nextActive,
        armedTool: 'none',
        document: { version: 1, slots: nextSlots },
      };
      const deletedRecord = 102 + slotIdx;
      const cleared = clearRecord(params, deletedRecord);
      const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(nextUi);
      const synced = syncLegacyFieldsForRecord(cleared, record, ltMask, ltSemantic);
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(deletedRecord)];

      setCustomMaskUi(nextUi);
      setParams(synced);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, synced, nextLocal);
      void applyCustomDocAndRender(nextUi.document, synced, nextLocal, true);
    },
    [params, persistPhotoMaskState, applyCustomDocAndRender, setCustomMaskUi],
  );

  const handleDeleteCustomComponent = useCallback(
    (slotIdx: number, compIdx: number) => {
      const prev = customMaskUiRef.current;
      if (slotIdx < 0 || slotIdx >= 8) return;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      const slot = nextSlots[slotIdx];
      nextSlots[slotIdx] = {
        ...slot,
        components: slot.components.filter((_, idx) => idx !== compIdx),
      };
      const nextUi: CustomMaskUiState = {
        ...prev,
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi);
      void applyCustomDocAndRender(nextUi.document, undefined, undefined, true);
    },
    [applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi],
  );

  const appendGeometryToSlot = useCallback(
    (slotIdx: number, geometry: CustomMaskGeometry, disarmTool = false) => {
      const prev = customMaskUiRef.current;
      if (slotIdx < 0 || slotIdx >= 8 || !prev.active[slotIdx]) return;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[slotIdx] = {
        ...nextSlots[slotIdx],
        components: [...nextSlots[slotIdx].components, { operation: prev.operation, geometry }],
      };
      const nextUi: CustomMaskUiState = {
        ...prev,
        ...(disarmTool ? { armedTool: 'none' } : {}),
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi);
      void applyCustomDocAndRender(nextUi.document, undefined, undefined, true);
    },
    [applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi],
  );

  const handleCommitCanvasMaskGeometry = useCallback(
    (geometry: CustomMaskGeometry) => {
      const slotIdx = customMaskUiRef.current.selectedSlot;
      if (slotIdx === null) return;
      appendGeometryToSlot(slotIdx, geometry, false);
    },
    [appendGeometryToSlot],
  );

  const handleCommitDirectGeometry = useCallback(
    (slotIdx: number, geometry: CustomMaskGeometry) => {
      appendGeometryToSlot(slotIdx, geometry, false);
    },
    [appendGeometryToSlot],
  );

  const handleMaskColorPick = useCallback(
    (nx: number, ny: number) => {
      const ui = customMaskUiRef.current;
      if (ui.selectedSlot === null) return;
      let rgb: [number, number, number] = [0.5, 0.5, 0.5];
      if (afterFrame && afterFrame.width > 0 && afterFrame.height > 0) {
        const px = Math.max(0, Math.min(afterFrame.width - 1, Math.round(nx * (afterFrame.width - 1))));
        const py = Math.max(0, Math.min(afterFrame.height - 1, Math.round(ny * (afterFrame.height - 1))));
        const off = (py * afterFrame.width + px) * 4;
        const srgbToLin = (b: number) => Math.pow(Math.max(0, Math.min(255, b)) / 255, 2.2);
        rgb = [
          srgbToLin(afterFrame.rgba[off]),
          srgbToLin(afterFrame.rgba[off + 1]),
          srgbToLin(afterFrame.rgba[off + 2]),
        ];
      }
      appendGeometryToSlot(
        ui.selectedSlot,
        {
          kind: 'color-range',
          colorSpace: 'linear-srgb',
          rgb,
          tolerance: ui.colorTolerance,
          feather: ui.feather,
          density: ui.density,
        },
        true,
      );
    },
    [afterFrame, appendGeometryToSlot],
  );

  const handleLocalFieldChange = useCallback(
    (
      record: number,
      key: (typeof LOCAL_FIELD_KEYS)[number],
      val: number,
      commit: boolean,
      ltMask: number,
      ltSemantic: number,
    ) => {
      if (!params) return;
      const nextParams = writeRecordValue(params, record, key, val, ltMask, ltSemantic);
      commitState(nextParams, curves, commit, `局部调色:${key}`);
    },
    [params, curves, commitState],
  );

  const handleLocalHslChange = useCallback(
    (_record: number, nextBank: number[], commit: boolean) => {
      if (!params) return;
      commitState({ ...params, ltHslBank: nextBank }, curves, commit, '局部调色:HSL');
    },
    [params, curves, commitState],
  );

  const runAiRef = useRef<(() => Promise<void>) | null>(null);

  const handleResetLocalRecord = useCallback(
    (record: number) => {
      if (!params) return;
      const cleared = clearRecord(params, record);
      const prevUi = customMaskUiRef.current;
      const nextUi: CustomMaskUiState = {
        ...prevUi,
        addedAiRecords: prevUi.addedAiRecords.filter((r) => r !== record),
      };
      setCustomMaskUi(nextUi);
      const { record: activeRec, ltMask, ltSemantic } = resolveActiveLocalRecord(nextUi);
      const nextParams =
        activeRec === record
          ? syncLegacyFieldsForRecord(cleared, activeRec, ltMask, ltSemantic)
          : cleared;
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(record)];
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, nextParams, nextLocal);
      commitState(nextParams, curves, true, '重置局部蒙版');
    },
    [params, curves, commitState, persistPhotoMaskState, setCustomMaskUi],
  );

  const handleDeleteAllMasks = useCallback(() => {
    if (!params) return;
    let cleared = { ...params };
    for (let r = 0; r < 110; r += 1) {
      cleared = clearRecord(cleared, r);
    }
    const zeroLegacy: Partial<AdjustParams> = { ltMask: 0, ltSemantic: 0 };
    for (const key of LOCAL_FIELD_KEYS) zeroLegacy[key] = 0;
    const nextParams: AdjustParams = { ...cleared, ...zeroLegacy };
    const prevUi = customMaskUiRef.current;
    const nextUi: CustomMaskUiState = {
      ...createDefaultCustomMaskUiState(),
      areaScope: prevUi.areaScope,
    };
    setCustomMaskUi(nextUi);
    localCurvesRef.current = {};
    setLocalCurves({});
    setOverlayFrame(null);
    setParams(nextParams);
    persistPhotoMaskState(nextUi, nextParams, {});
    void applyCustomDocAndRender(nextUi.document, nextParams, {}, true);
  }, [params, applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi]);

  const handleLocalCurveRecordChange = useCallback(
    (record: number, nextBank: CurveBank, commit: boolean) => {
      if (!params) return;
      const nextLocal = { ...localCurvesRef.current, [String(record)]: nextBank };
      const curveActive = ensureLocalCurveActive(params.ltCurveActive ?? []);
      curveActive[record] = 1;
      const nextParams = { ...params, ltCurveActive: curveActive };
      setParams(nextParams);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      if (commit) {
        persistPhotoMaskState(customMaskUiRef.current, nextParams, nextLocal);
      }
      void scheduleRender(nextParams, curves, compareModeRef.current, nextLocal, commit);
    },
    [params, curves, scheduleRender, persistPhotoMaskState],
  );

  const handleAdjustSubModeChange = useCallback(
    (nextMode: AdjustSubMode) => {
      setAdjustSubMode(nextMode);
      if (nextMode === 'full') {
        const nextUi = {
          ...customMaskUiRef.current,
          overlay: false,
          armedTool: 'none' as const,
          layersViewOpen: false,
        };
        setCustomMaskUi(nextUi);
        setOverlayFrame(null);
        return;
      }
      if (params) {
        const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(customMaskUiRef.current);
        const synced = syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic);
        setParams(synced);
      }
      if (activePhoto && !aiSummary && !aiBusy) {
        void runAiRef.current?.();
      }
    },
    [activePhoto, aiSummary, aiBusy, params, setCustomMaskUi],
  );

  const handleUndo = useCallback(() => {
    if (!activePhoto || !activeHistory) return;
    const next = stepUndo(activeHistory);
    if (next === activeHistory) return;
    const snap = next.steps[next.cursor];
    setHistoryByPhoto((prev) => ({ ...prev, [activePhoto.path]: next }));
    setParams(snap.params);
    setCurves(snap.curves);
    setPhotos((prev) =>
      prev.map((p, i) => (i === activeIndex ? { ...p, params: snap.params, curves: snap.curves } : p)),
    );
    void scheduleRender(snap.params, snap.curves, compareMode);
  }, [activePhoto, activeHistory, activeIndex, compareMode, scheduleRender]);

  const handleRedo = useCallback(() => {
    if (!activePhoto || !activeHistory) return;
    const next = stepRedo(activeHistory);
    if (next === activeHistory) return;
    const snap = next.steps[next.cursor];
    setHistoryByPhoto((prev) => ({ ...prev, [activePhoto.path]: next }));
    setParams(snap.params);
    setCurves(snap.curves);
    setPhotos((prev) =>
      prev.map((p, i) => (i === activeIndex ? { ...p, params: snap.params, curves: snap.curves } : p)),
    );
    void scheduleRender(snap.params, snap.curves, compareMode);
  }, [activePhoto, activeHistory, activeIndex, compareMode, scheduleRender]);

  const handleJumpHistory = useCallback((targetCursor: number) => {
    if (!activePhoto || !activeHistory) return;
    const clamped = Math.max(0, Math.min(activeHistory.steps.length - 1, targetCursor));
    if (clamped === activeHistory.cursor) return;
    const next = { ...activeHistory, cursor: clamped };
    const snap = next.steps[clamped];
    setHistoryByPhoto((prev) => ({ ...prev, [activePhoto.path]: next }));
    setParams(snap.params);
    setCurves(snap.curves);
    setPhotos((prev) =>
      prev.map((p, i) => (i === activeIndex ? { ...p, params: snap.params, curves: snap.curves } : p)),
    );
    void scheduleRender(snap.params, snap.curves, compareMode);
  }, [activePhoto, activeHistory, activeIndex, compareMode, scheduleRender]);

  const handlePointColorPick = async (nx: number, ny: number) => {
    if (!params) return;
    const epoch = photoEpoch.current;
    try {
      const picked = await window.pixelmaster.pickPointColor(nx, ny, JSON.stringify(params));
      if (epoch !== photoEpoch.current || picked.length < 3) return;
      const newPoint: PointColorSelection = {
        lum: picked[0],
        chroma: picked[1],
        hue: picked[2],
        hueShift: 0,
        satShift: 0,
        lumShift: 0,
        variance: 0,
        range: 50,
        hueRange: 50,
        satRange: 50,
        lumRange: 50,
      };
      const nextPoints = [...readActivePointColors(params), newPoint].slice(0, 8);
      commitState(
        {
          ...params,
          pointCount: nextPoints.length,
          pointColors: writeActivePointColors(nextPoints),
        },
        curves,
        true,
        '取样点颜色',
      );
      setPointPicking(false);
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleSyncSelected = useCallback(() => {
    if (!params || photos.length <= 1) return;
    // Default scope to 'selected' if user has multi-selected other photos in the filmstrip
    const otherSelected = Array.from(selectedPhotoIndicesRef.current).filter(
      (i) => i !== activeIndex && i >= 0 && i < photos.length,
    );
    if (otherSelected.length > 0) {
      setSyncScope('selected');
    } else if (syncScopeRef.current === 'selected') {
      setSyncScope('all');
    }
    setSyncOpen(true);
  }, [params, photos.length, activeIndex]);

  const executeSyncSettings = useCallback(() => {
    if (!params || activeIndex < 0 || photos.length <= 1) return;
    const sourceRecord: PhotoRecord = {
      ...(photos[activeIndex] ?? { path: '', params, curves }),
      params,
      curves,
      localCurves: localCurvesRef.current,
      dcpProfilePath: dcpProfilePathRef.current,
      customMasks: customMaskUiRef.current,
    };
    const targets = resolveSyncTargetIndices(
      photos.length,
      activeIndex,
      syncScope,
      selectedPhotoIndices,
    );
    if (targets.length === 0) {
      setSyncOpen(false);
      return;
    }
    const targetSet = new Set(targets);
    setPhotos((prev) =>
      prev.map((item, idx) =>
        idx === activeIndex
          ? sourceRecord
          : targetSet.has(idx)
            ? applySyncSettings(sourceRecord, item, syncGroups)
            : item,
      ),
    );
    setHistoryByPhoto((prev) => {
      const next = { ...prev };
      for (const idx of targets) {
        const targetPhoto = photos[idx];
        if (!targetPhoto) continue;
        const synced = applySyncSettings(sourceRecord, targetPhoto, syncGroups);
        const cur = next[targetPhoto.path] ?? createInitialHistory(synced.params, synced.curves);
        next[targetPhoto.path] = pushHistoryStep(
          cur,
          { label: '同步配置', field: 'syncSettings', params: synced.params, curves: synced.curves },
          true,
        );
      }
      return next;
    });
    setSyncOpen(false);
    showToast(`已将修图配置同步至 ${targets.length} 张照片`);
  }, [params, curves, activeIndex, photos, syncScope, selectedPhotoIndices, syncGroups, showToast]);

  const handleFilmstripSelect = useCallback(
    (idx: number, modifiers?: { ctrlKey?: boolean; shiftKey?: boolean }) => {
      if (modifiers?.ctrlKey) {
        setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          if (next.has(idx)) next.delete(idx);
          else next.add(idx);
          return next;
        });
        return;
      }
      if (modifiers?.shiftKey && activeIndex >= 0) {
        const lo = Math.min(activeIndex, idx);
        const hi = Math.max(activeIndex, idx);
        setSelectedPhotoIndices((prev) => {
          const next = new Set(prev);
          for (let i = lo; i <= hi; i += 1) {
            next.add(i);
          }
          return next;
        });
        return;
      }
      setSelectedPhotoIndices(new Set());
      void selectPhoto(idx);
    },
    [activeIndex, selectPhoto],
  );

  const handleSetPhotoMeta = useCallback((photoPath: string, patch: Partial<PhotoMetaState>) => {
    setPhotoMetaMap((prev) => {
      const cur = prev[photoPath] ?? { rating: 0, flag: 'pending' as const };
      return { ...prev, [photoPath]: { ...cur, ...patch } };
    });
  }, []);

  const keyHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        handleRedo();
      } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 's') {
        e.preventDefault();
        handleSyncSelected();
      } else if (e.key === '\\' && !e.repeat && activePhoto && params) {
        if (keyHoldPrevModeRef.current === null) {
          keyHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
        }
        if (compareMode !== 'before') {
          switchCompare('before');
        }
      }
    };
    const releaseKeyHold = () => {
      if (keyHoldPrevModeRef.current === null) return;
      const restoreMode = keyHoldPrevModeRef.current;
      keyHoldPrevModeRef.current = null;
      switchCompare(restoreMode);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') {
        releaseKeyHold();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', releaseKeyHold);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', releaseKeyHold);
    };
  }, [handleUndo, handleRedo, activePhoto, params, compareMode, switchCompare]);

  const handleRunAiAnalysis = async () => {
    if (!activePhoto || aiBusy) return;
    const epoch = photoEpoch.current;
    setAiBusy(true);
    setFaceThumbnails({});
    try {
      // "重新分析" (a summary already exists) must re-run the models; a first
      // analysis may reuse the persistent cache.
      const summary = await window.pixelmaster.analyzePhoto(aiSummary !== null);
      if (epoch !== photoEpoch.current) return;
      setAiSummary(summary);
      if (params) {
        void scheduleRender(params, curves, compareMode);
      }
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    } finally {
      setAiBusy(false);
    }
  };
  runAiRef.current = handleRunAiAnalysis;

  // Build cropped face thumbnails for detected person slots in Inspector_Adjust_Area Peoples bar.
  useEffect(() => {
    if (!activePhoto || !aiSummary?.hasMasks || aiSummary.facesCount <= 0 || !afterFrame) return;
    if (Object.keys(faceThumbnails).length > 0) return;
    const epoch = photoEpoch.current;
    let cancelled = false;
    void (async () => {
      const count = Math.min(4, aiSummary.facesCount);
      const srcCanvas = document.createElement('canvas');
      srcCanvas.width = afterFrame.width;
      srcCanvas.height = afterFrame.height;
      const srcCtx = srcCanvas.getContext('2d');
      if (!srcCtx) return;
      const clamped = new Uint8ClampedArray(afterFrame.rgba);
      srcCtx.putImageData(new ImageData(clamped, afterFrame.width, afterFrame.height), 0, 0);

      const dstCanvas = document.createElement('canvas');
      dstCanvas.width = 56;
      dstCanvas.height = 56;
      const dstCtx = dstCanvas.getContext('2d');
      if (!dstCtx) return;

      const nextThumbs: Record<number, string> = {};
      for (let slot = 1; slot <= count; slot += 1) {
        if (cancelled || epoch !== photoEpoch.current) return;
        const maskZero = 1 + slot;
        let overlay = await window.pixelmaster.getLocalOverlay(maskZero, 12).catch(() => null);
        if (!overlay || overlay.rgba.length === 0) {
          overlay = await window.pixelmaster.getLocalOverlay(maskZero, 0).catch(() => null);
        }
        if (!overlay || overlay.width <= 0 || overlay.height <= 0) continue;
        let minX = overlay.width;
        let minY = overlay.height;
        let maxX = -1;
        let maxY = -1;
        for (let y = 0; y < overlay.height; y += 2) {
          for (let x = 0; x < overlay.width; x += 2) {
            if (overlay.rgba[(y * overlay.width + x) * 4 + 3] > 20) {
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
        if (maxX <= minX || maxY <= minY) continue;
        const nx0 = minX / overlay.width;
        const ny0 = minY / overlay.height;
        const nx1 = maxX / overlay.width;
        const ny1 = maxY / overlay.height;
        const cx = ((nx0 + nx1) * 0.5) * afterFrame.width;
        const cy = ((ny0 + ny1) * 0.5) * afterFrame.height;
        const side = Math.max(
          24,
          Math.max((nx1 - nx0) * afterFrame.width, (ny1 - ny0) * afterFrame.height) * 1.45,
        );
        const sx = Math.max(0, Math.min(afterFrame.width - side, cx - side * 0.5));
        const sy = Math.max(0, Math.min(afterFrame.height - side, cy - side * 0.5));
        dstCtx.clearRect(0, 0, 56, 56);
        dstCtx.drawImage(srcCanvas, sx, sy, Math.min(side, afterFrame.width - sx), Math.min(side, afterFrame.height - sy), 0, 0, 56, 56);
        nextThumbs[slot] = dstCanvas.toDataURL('image/jpeg', 0.88);
      }
      if (!cancelled && epoch === photoEpoch.current && Object.keys(nextThumbs).length > 0) {
        setFaceThumbnails(nextThumbs);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activePhoto, aiSummary, afterFrame, faceThumbnails]);

  const handleSelectBuiltinProfile = async (profileId: number) => {
    if (!params) return;
    const epoch = photoEpoch.current;
    setDcpBusy(true);
    try {
      if (dcpProfilePath) {
        await window.pixelmaster.setDcpProfile(null, 100);
        if (epoch !== photoEpoch.current) return;
        setDcpProfilePath(null);
        setPhotos((prev) =>
          prev.map((item, i) => (i === activeIndex ? { ...item, dcpProfilePath: null } : item)),
        );
      }
      commitState({ ...params, profileId }, curves, true, 'profileId');
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    } finally {
      setDcpBusy(false);
    }
  };

  const handleSelectDcpProfile = async (nextPath: string) => {
    if (!params || !activePhoto) return;
    const epoch = photoEpoch.current;
    setDcpBusy(true);
    try {
      const nextAmount = params.profileAmount ?? 100;
      await window.pixelmaster.setDcpProfile(nextPath, nextAmount);
      if (epoch !== photoEpoch.current) return;
      setDcpProfilePath(nextPath);
      const nextParams = { ...params, profileId: 0 };
      setPhotos((prev) =>
        prev.map((item, i) =>
          i === activeIndex
            ? { ...item, params: nextParams, curves, dcpProfilePath: nextPath }
            : item,
        ),
      );
      commitState(nextParams, curves, true, 'dcpProfile');
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    } finally {
      setDcpBusy(false);
    }
  };

  const handleProfileAmountChange = (amount: number, commit: boolean) => {
    if (!params) return;
    const nextParams = { ...params, profileAmount: amount };
    if (!dcpProfilePath) {
      commitState(nextParams, curves, commit, 'profileAmount');
      return;
    }
    setParams(nextParams);
    setOverlayFrame(null);
    setOriginalHist(null);
    if (dcpAmountTimer.current !== null) {
      window.clearTimeout(dcpAmountTimer.current);
      dcpAmountTimer.current = null;
    }
    const epoch = photoEpoch.current;
    const applyAmount = async (settled: boolean) => {
      if (epoch !== photoEpoch.current) return;
      try {
        await window.pixelmaster.setDcpProfile(dcpProfilePath, amount);
        if (epoch !== photoEpoch.current) return;
        if (settled) {
          commitState(nextParams, curves, true, 'profileAmount');
        } else {
          void scheduleRender(nextParams, curves, compareMode, localCurves, false);
        }
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    };
    if (commit) {
      void applyAmount(true);
    } else {
      dcpAmountTimer.current = window.setTimeout(() => {
        if (epoch !== photoEpoch.current) return;
        dcpAmountTimer.current = null;
        void applyAmount(false);
      }, 120);
    }
  };

  const handleImportDcpFiles = async () => {
    const epoch = photoEpoch.current;
    try {
      const files = await window.pixelmaster.openDcpFilesDialog();
      if (!files.length || epoch !== photoEpoch.current) return;
      const imported = await window.pixelmaster.importDcpProfileFiles(files);
      if (epoch !== photoEpoch.current) return;
      await refreshDcpProfiles(activeMeta);
      if (epoch !== photoEpoch.current) return;
      if (activePhoto && imported.length === 1) {
        await handleSelectDcpProfile(imported[0].path);
      }
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleAddDcpDir = async () => {
    try {
      const dir = await window.pixelmaster.pickFolderDialog();
      if (!dir) return;
      await window.pixelmaster.addDcpProfileDir(dir);
      await refreshDcpProfiles(activeMeta);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleRemoveDcpDir = async (dir: string) => {
    try {
      await window.pixelmaster.removeDcpProfileDir(dir);
      await refreshDcpProfiles(activeMeta);
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleExport = async (opts: {
    dir: string;
    format: 'jpg' | 'png' | 'tiff';
    quality: number;
    allPhotos: boolean;
  }) => {
    if (!activePhoto || !params) return;
    const exportEpoch = photoEpoch.current;
    nativeReadyEpoch.current = -1;
    renderQueue.clear();
    comparisonFrames.clear();
    wantedBeforeKey.current = null;
    setExporting(true);
    try {
      const targets = opts.allPhotos ? photos : [activePhoto];
      for (let i = 0; i < targets.length; i += 1) {
        const item = targets[i];
        const stem = pathStem(item.path, 'photo');
        const outPath = `${opts.dir.replace(/\/+$/, '')}/${stem}_pm.${opts.format}`;
        const taskId = `${Date.now()}-${i}`;
        setTasks((prev) => [
          { id: taskId, fileName: `${stem}.${opts.format}`, status: 'running', detail: '正在渲染导出...' },
          ...prev.slice(0, 14),
        ]);
        setExportProgress(`正在导出 (${i + 1}/${targets.length}): ${stem}.${opts.format}`);
        if (item.path !== activePhoto.path) {
          await window.pixelmaster.loadPhoto(item.path);
          const itemMaskUi = item.customMasks as CustomMaskUiState | undefined;
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            itemMaskUi?.document ?? createDefaultCustomMaskUiState().document,
            item.params.crop,
          );
          await window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
          await window.pixelmaster
            .liquifyCommand(JSON.stringify({ action: 'importState', state: item.manualLiquify ?? null }))
            .catch(() => {});
          await window.pixelmaster
            .repairCommand(JSON.stringify({ action: 'importState', state: item.manualRepair ?? null }))
            .catch(() => {});
        }
        const res = await window.pixelmaster.exportPhoto({
          outPath,
          paramsJson: JSON.stringify(item.params),
          curvesJson: JSON.stringify(item.curves),
          localCurvesJson:
            item.localCurves && Object.keys(item.localCurves).length > 0
              ? JSON.stringify(item.localCurves)
              : null,
          format: opts.format,
          quality: opts.quality,
          dcpProfilePath: item.dcpProfilePath ?? null,
        });
        const detail = `${res.width}×${res.height} (${res.ms.toFixed(0)} ms)`;
        setTasks((prev) =>
          prev.map((t) => (t.id === taskId ? { ...t, status: 'done', detail } : t)),
        );
        setExportProgress(
          `完成 (${i + 1}/${targets.length}): ${detail}`,
        );
      }
    } catch (err) {
      setExportProgress(`导出失败: ${String(err)}`);
    } finally {
      if (exportEpoch === photoEpoch.current) {
        try {
          if (opts.allPhotos && photos.length > 1) {
            await window.pixelmaster.loadPhoto(activePhoto.path);
            await window.pixelmaster.setDcpProfile(dcpProfilePathRef.current, params.profileAmount ?? 100);
            const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
              customMaskUiRef.current.document,
              params.crop,
            );
            await window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
            await window.pixelmaster
              .liquifyCommand(
                JSON.stringify({ action: 'importState', state: activePhoto.manualLiquify ?? null }),
              )
              .catch(() => {});
            await window.pixelmaster
              .repairCommand(
                JSON.stringify({ action: 'importState', state: activePhoto.manualRepair ?? null }),
              )
              .catch(() => {});
          }
          if (exportEpoch === photoEpoch.current) {
            nativeReadyEpoch.current = exportEpoch;
            scheduleRender(params, curves, compareModeRef.current, localCurvesRef.current);
          }
        } catch (err) {
          setExportProgress(`恢复当前照片失败: ${String(err)}`);
        }
      }
      setExporting(false);
    }
  };

  useEffect(() => {
    if (!activeProjectPath) return;
    const timer = window.setTimeout(() => {
      void window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({
            version: 2,
            current: photos.length > 0 ? Math.max(0, activeIndex) : -1,
            photos,
          }),
        )
        .catch(() => {});
    }, 600);
    return () => window.clearTimeout(timer);
  }, [activeProjectPath, activeIndex, photos]);

  const handleSelectProject = async (projPath: string) => {
    if (!defaultParams) return;
    try {
      const json = await window.pixelmaster.loadProject(projPath);
      const parsed = JSON.parse(json) as {
        current?: number;
        photos?: Array<{
          path: string;
          params?: AdjustParams;
          curves?: CurveBank;
          localCurves?: Record<string, CurveBank>;
          customMasks?: unknown;
          dcpProfilePath?: string | null;
          manualLiquify?: string | null;
          manualRepair?: string | null;
        }>;
      };
      const loadedPhotos: PhotoRecord[] = (parsed.photos ?? []).map((p) => ({
        path: p.path,
        params: { ...defaultParams, ...(p.params ?? {}) },
        curves: p.curves ?? defaultCurves(),
        localCurves: p.localCurves ?? {},
        customMasks: p.customMasks,
        dcpProfilePath: p.dcpProfilePath ?? null,
        manualLiquify: p.manualLiquify ?? null,
        manualRepair: p.manualRepair ?? null,
      }));
      setActiveProjectPath(projPath);
      setPhotos(loadedPhotos);
      setView('workspace');
      if (loadedPhotos.length > 0) {
        const idx = Math.max(0, Math.min(loadedPhotos.length - 1, parsed.current ?? 0));
        await selectPhoto(idx, loadedPhotos);
        loadThumbnailsQueue(loadedPhotos, 280);
      } else {
        invalidatePhoto();
        setActiveIndex(-1);
        setActiveMeta(null);
        setAfterFrame(null);
        setBeforeFrame(null);
        setOverlayFrame(null);
        setAiSummary(null);
        setFaceThumbnails({});
        setCustomMaskUi(createDefaultCustomMaskUiState());
        setParams(structuredClone(defaultParams));
        setCurves(defaultCurves());
        localCurvesRef.current = {};
        setLocalCurves({});
      }
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const createProjectWithPhotos = async (projectName: string, chosen: string[]) => {
    if (!defaultParams || chosen.length === 0) return;
    try {
      const createdPath = await window.pixelmaster.createProject(projectName);
      const uniquePaths = Array.from(new Set(chosen));
      const initialPhotos: PhotoRecord[] = uniquePaths.map((p) => ({
        path: p,
        params: defaultParamsForPhoto(defaultParams, p),
        curves: defaultCurves(),
        localCurves: {},
      }));
      await window.pixelmaster
        .saveProject(
          createdPath,
          JSON.stringify({ version: 2, current: 0, photos: initialPhotos }),
        )
        .catch(() => {});

      invalidatePhoto();
      setActiveProjectPath(createdPath);
      setPhotos(initialPhotos);
      setActiveIndex(-1);
      setActiveMeta(null);
      setAfterFrame(null);
      setBeforeFrame(null);
      setOverlayFrame(null);
      setAiSummary(null);
      setFaceThumbnails({});
      setParams(structuredClone(defaultParams));
      setCurves(defaultCurves());
      localCurvesRef.current = {};
      setLocalCurves({});
      setCustomMaskUi(createDefaultCustomMaskUiState());
      setView('workspace');

      await selectPhoto(0, initialPhotos);
      loadThumbnailsQueue(initialPhotos, 280);
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleImportPhotosProject = async () => {
    const chosen = await window.pixelmaster.openPhotosDialog();
    if (!chosen.length) return;
    const dirs = chosen.map((p) => p.split(/[/\\]/).slice(0, -1));
    let common = dirs[0] ?? [];
    for (let i = 1; i < dirs.length; i++) {
      let len = 0;
      while (len < common.length && len < dirs[i].length && common[len] === dirs[i][len]) {
        len++;
      }
      common = common.slice(0, len);
    }
    const folderName = common[common.length - 1]?.trim();
    const projectName = folderName || `导入图片_${new Date().toISOString().slice(0, 10)}`;
    await createProjectWithPhotos(projectName, chosen);
  };

  const handleImportFolderProject = async () => {
    const picked = await window.pixelmaster.pickFolderPhotos();
    if (!picked) return;
    if (picked.filePaths.length === 0) {
      setErrorMsg(`文件夹「${picked.folderName}」内未找到支持的图片文件`);
      return;
    }
    await createProjectWithPhotos(picked.folderName, picked.filePaths);
  };

  const handleCreateProject = async (rawName: string) => {
    if (!defaultParams) return;
    try {
      const name = rawName.trim() || `PixelMaster_${new Date().toISOString().slice(0, 10)}`;
      const createdPath = await window.pixelmaster.createProject(name);
      invalidatePhoto();
      setActiveProjectPath(createdPath);
      setPhotos([]);
      setActiveIndex(-1);
      setActiveMeta(null);
      setAfterFrame(null);
      setBeforeFrame(null);
      setOverlayFrame(null);
      setAiSummary(null);
      setFaceThumbnails({});
      setParams(structuredClone(defaultParams));
      setCurves(defaultCurves());
      localCurvesRef.current = {};
      setLocalCurves({});
      setCustomMaskUi(createDefaultCustomMaskUiState());
      setView('workspace');
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleRenameProject = async (projPath: string, nextName: string) => {
    if (!nextName.trim()) return;
    try {
      const renamedPath = await window.pixelmaster.renameProject(projPath, nextName.trim());
      if (activeProjectPath === projPath) {
        setActiveProjectPath(renamedPath);
      }
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeleteProject = async (projPath: string) => {
    try {
      await window.pixelmaster.deleteProject(projPath);
      if (activeProjectPath === projPath) {
        invalidatePhoto();
        setActiveProjectPath(null);
        setPhotos([]);
        setActiveIndex(-1);
        setActiveMeta(null);
        setAfterFrame(null);
      }
      await refreshProjects();
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleGoHome = async () => {
    if (activeProjectPath) {
      await window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({
            version: 2,
            current: photos.length > 0 ? Math.max(0, activeIndex) : -1,
            photos,
          }),
        )
        .catch(() => {});
    }
    setView('home');
    await refreshProjects();
  };

  const handleApplyPreset = async (presetPath: string) => {
    if (!params) return;
    const epoch = photoEpoch.current;
    try {
      const applied = await window.pixelmaster.applyPreset(presetPath, JSON.stringify(params));
      if (epoch !== photoEpoch.current) return;
      const nextParams = JSON.parse(applied.paramsJson) as AdjustParams;
      const nextCurves = JSON.parse(applied.curvesJson) as CurveBank;
      commitState(nextParams, nextCurves, true, `应用预设: ${applied.name}`);
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  };

  const handleSavePreset = async (name: string) => {
    if (!params) return;
    try {
      await window.pixelmaster.savePreset(name, JSON.stringify(params), JSON.stringify(curves));
      setPresets(await window.pixelmaster.listPresets());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeletePreset = async (presetPath: string) => {
    await window.pixelmaster.deletePreset(presetPath);
    setPresets(await window.pixelmaster.listPresets());
  };

  const updateTuringUi = useCallback((patch: Partial<TuringUiState>) => {
    setTuringUi((prev) => ({ ...prev, ...patch }));
  }, []);

  const runAiRemoveCmd = useCallback(
    async (cmd: Record<string, unknown>): Promise<Record<string, unknown> | null> => {
      const curParams = paramsRef.current;
      if (!curParams) return null;
      const epoch = photoEpoch.current;
      try {
        const raw = await window.pixelmaster.aiRemoveCommand(JSON.stringify(cmd));
        if (epoch !== photoEpoch.current) return null;
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        if (cmd.action === 'eraseObject' || cmd.action === 'erasePassersby') {
          setRepairStatus({
            active: Boolean(parsed.active),
            count: Number(parsed.count ?? 0),
            canUndo: Boolean(parsed.canUndo),
            canRedo: Boolean(parsed.canRedo),
          });
          clearRegionTiles();
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        }
        return parsed;
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
        return null;
      }
    },
    [clearRegionTiles, scheduleRender],
  );

  const handleRepairAction = useCallback(
    (action: 'undo' | 'redo' | 'clear') => {
      const curParams = paramsRef.current;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      void (async () => {
        try {
          const raw = await window.pixelmaster.repairCommand(JSON.stringify({ action }));
          if (epoch !== photoEpoch.current) return;
          const st = JSON.parse(raw);
          setRepairStatus({
            active: Boolean(st.active),
            count: Number(st.count ?? 0),
            canUndo: Boolean(st.canUndo),
            canRedo: Boolean(st.canRedo),
          });
          clearRegionTiles();
          void persistManualRepair(epoch);
          void scheduleRender(
            curParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        } catch (err) {
          if (epoch === photoEpoch.current) setErrorMsg(String(err));
        }
      })();
    },
    [clearRegionTiles, persistManualRepair, scheduleRender],
  );

  const handleAiCreativeClearSelection = useCallback(() => {
    setAiCreativeState(createEmptyAiCreativeState());
    void runAiRemoveCmd({ action: 'clearSelection' });
  }, [runAiRemoveCmd]);

  const handleAiDetectPassersby = useCallback(async () => {
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: '正在识别前景主角与背景路人 (Depth + SAM 2)...',
    }));
    try {
      const res = await runAiRemoveCmd({ action: 'detectPassersby' });
      if (!res) {
        setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
        return;
      }
      const cands = (Array.isArray(res.candidates) ? res.candidates : []) as PasserbyCandidate[];
      const initSelected = cands.filter((c) => c.isPasserby).map((c) => c.id);
      const overlayDataUrl = typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null;
      const hint =
        cands.length === 0
          ? '未在画面中检测到人物'
          : initSelected.length === 0
            ? `检测到 ${cands.length} 位人物（均判定为主角），可点击切换为待消除`
            : `已自动标记 ${initSelected.length} 位背景路人（红框），保护 ${cands.length - initSelected.length} 位主角（绿框）`;
      setAiCreativeState({
        busy: false,
        hint,
        overlayDataUrl,
        objectPoints: [],
        objectIou: null,
        passerbyCandidates: cands,
        selectedPasserbyIds: initSelected,
      });
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd]);

  const handleAiCreativeSelectMode = useCallback(
    (mode: AiCreativeSubMode) => {
      updateTuringUi({ aiCreativeMode: mode });
      setAiCreativeState(createEmptyAiCreativeState());
      void runAiRemoveCmd({ action: 'clearSelection' });
      if (mode === 'passerby') {
        void handleAiDetectPassersby();
      }
    },
    [updateTuringUi, runAiRemoveCmd, handleAiDetectPassersby],
  );

  const handleAiObjectPoint = useCallback(
    async (nx: number, ny: number, positive: boolean) => {
      const nextPts = [...aiCreativeStateRef.current.objectPoints, { x: nx, y: ny, positive }];
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectPoints: nextPts,
        hint: positive ? '正在吸附杂物边缘...' : '正在排除点击区域...',
      }));
      try {
        const res = await runAiRemoveCmd({ action: 'segmentObject', points: nextPts });
        if (res && typeof res.overlayDataUrl === 'string') {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: res.overlayDataUrl as string,
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: positive
              ? '已吸附目标边缘；可继续左键加选、右键排除，或点击「一键消除」'
              : '已排除误选区域；点击「一键消除」执行无痕擦除',
          }));
        }
      } finally {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    },
    [runAiRemoveCmd],
  );

  const handleAiObjectBox = useCallback(
    async (box: [number, number, number, number]) => {
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectPoints: [],
        hint: '正在框选识别目标物体...',
      }));
      try {
        const res = await runAiRemoveCmd({ action: 'segmentObject', points: [], box });
        if (res && typeof res.overlayDataUrl === 'string') {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: res.overlayDataUrl as string,
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: '已框选吸附目标边缘；可左/右键微调选区，或点击「一键消除」',
          }));
        }
      } finally {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    },
    [runAiRemoveCmd],
  );

  const handleAiEraseObject = useCallback(async () => {
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: '正在使用自适应 AI 引擎重建背景...',
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'eraseObject',
        dilatePx: turingUi.aiObjectDilatePx,
      });
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          hint: '已无痕消除杂物（可在下方撤销或继续点选）',
        });
      }
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd, turingUi.aiObjectDilatePx]);

  const handleAiTogglePasserby = useCallback(
    async (id: number) => {
      const cur = aiCreativeStateRef.current.selectedPasserbyIds;
      const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
      setAiCreativeState((prev) => ({ ...prev, selectedPasserbyIds: next }));
      const res = await runAiRemoveCmd({ action: 'previewPasserbySelection', candidateIds: next });
      if (res && typeof res.overlayDataUrl === 'string') {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: res.overlayDataUrl as string,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const handleAiSelectAllPassersby = useCallback(
    async (selectAll: boolean) => {
      const next = selectAll ? aiCreativeStateRef.current.passerbyCandidates.map((c) => c.id) : [];
      setAiCreativeState((prev) => ({ ...prev, selectedPasserbyIds: next }));
      const res = await runAiRemoveCmd({ action: 'previewPasserbySelection', candidateIds: next });
      if (res && typeof res.overlayDataUrl === 'string') {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: res.overlayDataUrl as string,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const handleAiErasePassersby = useCallback(async () => {
    const ids = aiCreativeStateRef.current.selectedPasserbyIds;
    if (ids.length === 0) return;
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: `正在消除 ${ids.length} 位路人并严格保护前景主角...`,
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'erasePassersby',
        candidateIds: ids,
        dilatePx: turingUi.aiPasserbyDilatePx,
      });
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          hint: `已一键消除 ${ids.length} 位路人（支持随时撤销）`,
        });
      }
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd, turingUi.aiPasserbyDilatePx]);

  // Clear AI Creative overlay whenever switching photos
  useEffect(() => {
    setAiCreativeState(createEmptyAiCreativeState());
  }, [activePhoto?.path]);

  const handleTabChange = useCallback(
    (nextTab: InspectorTab) => {
      const prevTab = tabRef.current;
      if (prevTab === nextTab) return;

      // Entering Composition (crop) mode: snapshot geometry and render full uncropped canvas
      if (nextTab === 'crop') {
        prevNonCropTabRef.current = prevTab;
        const curParams = paramsRef.current;
        if (curParams) {
          cropSnapshotRef.current = {
            crop: { ...curParams.crop, rect: { ...curParams.crop.rect }, aspect: { ...curParams.crop.aspect } },
            keystoneV: curParams.keystoneV,
            keystoneH: curParams.keystoneH,
            distortion: curParams.distortion,
          };
        }
        setCanvasTool('none');
        updateTuringUi({ cropStraightenTool: false });
      }

      // Entering AI Creative mode: dismiss manual canvas tools so SAM2 / passerby clicks work directly
      if (nextTab === 'aiCreative') {
        setCanvasTool('none');
      }

      // Leaving AI Creative mode: clear active overlay selection
      if (prevTab === 'aiCreative') {
        setAiCreativeState(createEmptyAiCreativeState());
        void runAiRemoveCmd({ action: 'clearSelection' });
      }

      tabRef.current = nextTab;
      setTab(nextTab);

      const curParams = paramsRef.current;
      if (!curParams) return;

      // Leaving Composition mode: constrain & apply final crop + refresh custom masks
      if (prevTab === 'crop' && nextTab !== 'crop') {
        updateTuringUi({ cropStraightenTool: false });
        const meta = activeMetaRef.current;
        const safeCrop = meta
          ? constrainCrop(curParams.crop, meta.width, meta.height)
          : curParams.crop;
        const finalParams = { ...curParams, crop: safeCrop };
        setParams(finalParams);
        clearRegionTiles();
        if (customMaskUiRef.current.active.some(Boolean)) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            customMaskUiRef.current.document,
            finalParams.crop,
          );
          void window.pixelmaster.applyCustomMasks(docJson, cropJson).finally(() => {
            void scheduleRender(
              finalParams,
              curvesRef.current,
              compareModeRef.current,
              localCurvesRef.current,
              true,
            );
          });
        } else {
          void scheduleRender(
            finalParams,
            curvesRef.current,
            compareModeRef.current,
            localCurvesRef.current,
            true,
          );
        }
      } else if (nextTab === 'crop') {
        clearRegionTiles();
        void scheduleRender(
          curParams,
          curvesRef.current,
          compareModeRef.current,
          localCurvesRef.current,
          true,
        );
      }
    },
    [clearRegionTiles, runAiRemoveCmd, scheduleRender, updateTuringUi],
  );

  const handleResetComposition = useCallback(() => {
    const curParams = paramsRef.current;
    if (!curParams) return;
    commitState(
      {
        ...curParams,
        crop: {
          rect: { x: 0, y: 0, width: 1, height: 1 },
          aspect: { kind: 'free' },
          quarterTurns: 0,
          straighten: 0,
          flipH: false,
          flipV: false,
        },
        keystoneV: 0,
        keystoneH: 0,
        distortion: 0,
      },
      curvesRef.current,
      true,
      'resetComposition',
    );
  }, [commitState]);

  const handleCancelComposition = useCallback(() => {
    const curParams = paramsRef.current;
    const snap = cropSnapshotRef.current;
    const targetTab = prevNonCropTabRef.current === 'crop' ? 'adjust' : prevNonCropTabRef.current;
    updateTuringUi({ cropStraightenTool: false });
    tabRef.current = targetTab;
    setTab(targetTab);
    if (curParams && snap) {
      const restored: AdjustParams = {
        ...curParams,
        crop: snap.crop,
        keystoneV: snap.keystoneV,
        keystoneH: snap.keystoneH,
        distortion: snap.distortion,
      };
      setParams(restored);
      clearRegionTiles();
      void scheduleRender(
        restored,
        curvesRef.current,
        compareModeRef.current,
        localCurvesRef.current,
        true,
      );
    }
  }, [clearRegionTiles, scheduleRender, updateTuringUi]);

  const handleConfirmComposition = useCallback(() => {
    const targetTab = prevNonCropTabRef.current === 'crop' ? 'adjust' : prevNonCropTabRef.current;
    handleTabChange(targetTab);
  }, [handleTabChange]);

  const handleAutoPerspective = useCallback(
    async (mode: 'auto' | 'vertical' | 'horizontal') => {
      const curParams = paramsRef.current;
      const meta = activeMetaRef.current;
      if (!curParams) return;
      const epoch = photoEpoch.current;
      try {
        const res = await window.pixelmaster.autoPerspective(JSON.stringify(curParams), mode);
        if (epoch !== photoEpoch.current) return;
        const nextCrop = meta
          ? constrainCrop(
              { ...curParams.crop, straighten: res.straighten },
              meta.width,
              meta.height,
            )
          : { ...curParams.crop, straighten: res.straighten };
        commitState(
          {
            ...curParams,
            crop: nextCrop,
            keystoneV: res.keystoneV,
            keystoneH: res.keystoneH,
          },
          curvesRef.current,
          true,
          'autoPerspective',
        );
        showToast(
          `透视校正完成：水平 ${res.straighten.toFixed(1)}° · 竖向 ${res.keystoneV.toFixed(0)} · 横向 ${res.keystoneH.toFixed(0)}`,
        );
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    },
    [commitState, showToast],
  );

  // Composition keyboard shortcuts: C toggles 构图调整, Enter confirms, Escape cancels
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')
      ) {
        return;
      }
      if (view !== 'workspace' || workspaceMode !== 'retouch' || !activePhoto) return;
      if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'c' || e.key === 'C')) {
        e.preventDefault();
        if (tabRef.current === 'crop') {
          handleConfirmComposition();
        } else {
          handleTabChange('crop');
        }
      } else if (tabRef.current === 'crop' && e.key === 'Enter') {
        e.preventDefault();
        handleConfirmComposition();
      } else if (tabRef.current === 'crop' && e.key === 'Escape') {
        e.preventDefault();
        handleCancelComposition();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [view, workspaceMode, activePhoto, handleTabChange, handleConfirmComposition, handleCancelComposition]);

  if (view === 'home') {
    return (
      <ProjectHome
        backend={backend}
        projects={projects}
        thumbnails={thumbnails}
        errorMsg={errorMsg}
        onDismissError={() => setErrorMsg(null)}
        onCreateProject={(name) => void handleCreateProject(name)}
        onOpenProject={(projPath) => void handleSelectProject(projPath)}
        onRenameProject={(projPath, newName) => void handleRenameProject(projPath, newName)}
        onDeleteProject={(projPath) => void handleDeleteProject(projPath)}
        onImportPhotosProject={() => void handleImportPhotosProject()}
        onImportFolderProject={() => void handleImportFolderProject()}
      />
    );
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-[#111113] text-[#ECECEF] overflow-hidden">
      <TopBar
        backend={backend}
        projectTitle={activePhoto ? pathBasename(activePhoto.path) : '未打开照片'}
        projects={projects}
        activeProjectPath={activeProjectPath}
        workspaceMode={workspaceMode}
        canUndo={Boolean(activeHistory && activeHistory.cursor > 0)}
        canRedo={Boolean(activeHistory && activeHistory.cursor < activeHistory.steps.length - 1)}
        hasPhoto={Boolean(activePhoto)}
        canSync={Boolean(activePhoto && photos.length > 1)}
        autoSync={autoSync}
        aiBusy={aiBusy}
        exporting={exporting}
        tasks={tasks}
        onGoHome={() => void handleGoHome()}
        onWorkspaceModeChange={setWorkspaceMode}
        onSelectProject={(p) => void handleSelectProject(p)}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onOpenSync={handleSyncSelected}
        onResetAll={() => {
          if (defaultParams) {
            const emptyUi = createDefaultCustomMaskUiState();
            setCustomMaskUi(emptyUi);
            setOverlayFrame(null);
            localCurvesRef.current = {};
            setLocalCurves({});
            const freshParams = activePhoto
              ? defaultParamsForPhoto(defaultParams, activePhoto.path)
              : structuredClone(defaultParams);
            const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
              emptyUi.document,
              freshParams.crop,
            );
            void window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
            setPhotos((prev) =>
              prev.map((item, i) =>
                i === activeIndex
                  ? {
                      ...item,
                      localCurves: {},
                      customMasks: emptyUi,
                      ...(dcpProfilePath ? { dcpProfilePath: null } : {}),
                    }
                  : item,
              ),
            );
            if (dcpProfilePath) {
              const epoch = photoEpoch.current;
              setDcpProfilePath(null);
              void window.pixelmaster
                .setDcpProfile(null, 100)
                .then(() => {
                  if (epoch === photoEpoch.current) {
                    commitState(freshParams, defaultCurves(), true, '全部重置');
                  }
                })
                .catch((err) => {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                });
            } else {
              commitState(freshParams, defaultCurves(), true, '全部重置');
            }
          }
        }}
        onOpenExport={() => {
          setExportProgress('');
          setExportOpen(true);
        }}
      />

      {errorMsg && (
        <div className="bg-[#381A22] border-b border-[#803044] px-4 py-1.5 text-xs text-[#F5B0C0] flex justify-between items-center shrink-0">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline ml-4">
            关闭
          </button>
        </div>
      )}

      {workspaceMode === 'library' ? (
        <LibraryGridOverlay
          photos={photos}
          activeIndex={activeIndex}
          thumbnails={thumbnails}
          photoMetaMap={photoMetaMap}
          onSelectPhoto={(i) => void selectPhoto(i)}
          onEnterRetouch={(i) => {
            void selectPhoto(i);
            setWorkspaceMode('retouch');
          }}
          onAddPhotos={() => void handleOpenPhotos(true)}
          onAddFolder={() => void handleOpenFolder(true)}
          onRemovePhoto={(i) => void handleRemovePhoto(i)}
          onSetPhotoMeta={handleSetPhotoMeta}
        />
      ) : (
        <div className="flex-1 flex min-h-0">
          <CanvasViewport
            afterFrame={afterFrame}
            beforeFrame={beforeFrame}
            regionTiles={regionViewportInfo ? regionTiles : []}
            beforeRegionFrame={regionViewportInfo ? beforeRegionFrame : null}
            overlayFrame={overlayFrame}
            liveGpuPreview={liveGpuPreview}
            compareMode={compareMode}
            activeTab={tab}
            canvasTool={canvasTool}
            pointPicking={pointPicking}
            localModeActive={adjustSubMode === 'local'}
            customMaskUi={customMaskUi}
            crop={params?.crop ?? {
              rect: { x: 0, y: 0, width: 1, height: 1 },
              aspect: { kind: 'free' },
              quarterTurns: 0,
              straighten: 0,
              flipH: false,
              flipV: false,
            }}
            zoom={zoom}
            pan={pan}
            rendering={rendering}
            photoLoading={photoLoading}
            loadingThumbUrl={loadingThumbUrl}
            regionLoading={regionLoading}
            regionHighResReady={regionHighResReady}
            photoExtent={photoExtent}
            presets={presets}
            turingUi={turingUi}
            onUpdateTuringUi={updateTuringUi}
            onCanvasToolChange={(nextTool) => {
              const prevTool = canvasTool;
              setCanvasTool(nextTool);
              const epoch = photoEpoch.current;
              if (nextTool === 'liquify' && prevTool !== 'liquify') {
                void (async () => {
                  try {
                    const raw = await window.pixelmaster.liquifyCommand(
                      JSON.stringify({ action: 'beginSession' }),
                    );
                    if (epoch !== photoEpoch.current) return;
                    const st = JSON.parse(raw);
                    setLiquifyStatus({
                      active: Boolean(st.active),
                      hasFreeze: Boolean(st.hasFreeze),
                      canUndo: Boolean(st.canUndo),
                      canRedo: Boolean(st.canRedo),
                    });
                    const ov = await window.pixelmaster.liquifyFreezeOverlay();
                    if (epoch === photoEpoch.current) setOverlayFrame(ov);
                  } catch (err) {
                    if (epoch === photoEpoch.current) setErrorMsg(String(err));
                  }
                })();
              } else if (prevTool === 'liquify' && nextTool !== 'liquify') {
                setOverlayFrame(null);
              }
              if (nextTool === 'remove' && prevTool !== 'remove') {
                void window.pixelmaster
                  .repairCommand(JSON.stringify({ action: 'status' }))
                  .then((raw) => {
                    if (epoch !== photoEpoch.current) return;
                    const st = JSON.parse(raw);
                    setRepairStatus({
                      active: Boolean(st.active),
                      count: Number(st.count ?? 0),
                      canUndo: Boolean(st.canUndo),
                      canRedo: Boolean(st.canRedo),
                    });
                  })
                  .catch(() => {});
              }
            }}
            liquifyStatus={liquifyStatus}
            repairStatus={repairStatus}
            onLiquifyStrokeBegin={() => {
              const epoch = photoEpoch.current;
              void window.pixelmaster
                .liquifyCommand(JSON.stringify({ action: 'beginStroke' }))
                .then((raw) => {
                  if (epoch !== photoEpoch.current) return;
                  const st = JSON.parse(raw);
                  setLiquifyStatus({
                    active: Boolean(st.active),
                    hasFreeze: Boolean(st.hasFreeze),
                    canUndo: Boolean(st.canUndo),
                    canRedo: Boolean(st.canRedo),
                  });
                })
                .catch((err) => {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                });
            }}
            onLiquifyDabs={(dabs, interactive) => {
              if (!params) return;
              if (dabs.length > 0) {
                liquifyDabQueueRef.current.push(...dabs);
              }
              if (!interactive) {
                liquifySettledWantedRef.current = true;
              }
              if (liquifyFlushBusyRef.current) return;
              liquifyFlushBusyRef.current = true;
              const epoch = photoEpoch.current;
              void (async () => {
                try {
                  while (
                    liquifyDabQueueRef.current.length > 0 ||
                    liquifySettledWantedRef.current
                  ) {
                    const batch = liquifyDabQueueRef.current.splice(0, 64);
                    const settle =
                      liquifyDabQueueRef.current.length === 0 &&
                      liquifySettledWantedRef.current;
                    if (settle) liquifySettledWantedRef.current = false;
                    let hasFreeze = liquifyStatus.hasFreeze;
                    if (batch.length > 0) {
                      const raw = await window.pixelmaster.liquifyCommand(
                        JSON.stringify({ action: 'dabs', dabs: batch }),
                      );
                      if (epoch !== photoEpoch.current) return;
                      const st = JSON.parse(raw);
                      hasFreeze = Boolean(st.hasFreeze);
                      setLiquifyStatus({
                        active: Boolean(st.active),
                        hasFreeze,
                        canUndo: Boolean(st.canUndo),
                        canRedo: Boolean(st.canRedo),
                      });
                    }
                    if (batch.some((d) => d.mode === 'freeze' || d.mode === 'thaw') || settle) {
                      const ov = await window.pixelmaster.liquifyFreezeOverlay();
                      if (epoch === photoEpoch.current) setOverlayFrame(ov);
                    }
                    clearRegionTiles();
                    if (settle) {
                      void persistManualLiquify(epoch);
                      void scheduleRender(
                        params,
                        curves,
                        compareModeRef.current,
                        localCurvesRef.current,
                        true,
                      );
                    } else {
                      const edge = getDraftMaxEdge(params);
                      const draft = await window.pixelmaster.renderPreview({
                        paramsJson: JSON.stringify(params),
                        curvesJson: JSON.stringify(curves),
                        localCurvesJson: JSON.stringify(localCurvesRef.current),
                        maxWidth: edge,
                        maxHeight: edge,
                        neutralCompare: false,
                        interactive: true,
                      });
                      if (epoch !== photoEpoch.current) return;
                      setAfterFrame(draft);
                    }
                  }
                } catch (err) {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                } finally {
                  liquifyFlushBusyRef.current = false;
                }
              })();
            }}
            onLiquifyAction={(action, pinEdges) => {
              if (!params) return;
              const epoch = photoEpoch.current;
              const payload =
                action === 'cancel'
                  ? { action: 'cancelSession' }
                  : action === 'commit'
                    ? { action: 'commitSession' }
                    : action === 'pinEdges'
                      ? { action: 'setPinEdges', pinEdges: Boolean(pinEdges) }
                      : { action };
              void (async () => {
                try {
                  const raw = await window.pixelmaster.liquifyCommand(
                    JSON.stringify(payload),
                  );
                  if (epoch !== photoEpoch.current) return;
                  const st = JSON.parse(raw);
                  setLiquifyStatus({
                    active: Boolean(st.active),
                    hasFreeze: Boolean(st.hasFreeze),
                    canUndo: Boolean(st.canUndo),
                    canRedo: Boolean(st.canRedo),
                  });
                  if (action === 'cancel' || action === 'commit') {
                    setOverlayFrame(null);
                  } else {
                    const ov = await window.pixelmaster.liquifyFreezeOverlay();
                    if (epoch === photoEpoch.current) setOverlayFrame(ov);
                  }
                  clearRegionTiles();
                  void persistManualLiquify(epoch);
                  void scheduleRender(
                    params,
                    curves,
                    compareModeRef.current,
                    localCurvesRef.current,
                    true,
                  );
                } catch (err) {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                }
              })();
            }}
            onRepairStroke={(stroke) => {
              if (!params) return;
              const epoch = photoEpoch.current;
              void (async () => {
                try {
                  const raw = await window.pixelmaster.repairCommand(
                    JSON.stringify({ action: 'addStroke', stroke }),
                  );
                  if (epoch !== photoEpoch.current) return;
                  const st = JSON.parse(raw);
                  setRepairStatus({
                    active: Boolean(st.active),
                    count: Number(st.count ?? 0),
                    canUndo: Boolean(st.canUndo),
                    canRedo: Boolean(st.canRedo),
                  });
                  clearRegionTiles();
                  void persistManualRepair(epoch);
                  void scheduleRender(
                    params,
                    curves,
                    compareModeRef.current,
                    localCurvesRef.current,
                    true,
                  );
                } catch (err) {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                }
              })();
            }}
            onRepairAction={handleRepairAction}
            onOpenAiCreativeTab={() => handleTabChange('aiCreative')}
            aiCreativeState={aiCreativeState}
            onAiObjectPoint={(nx, ny, pos) => void handleAiObjectPoint(nx, ny, pos)}
            onAiObjectBox={(box) => void handleAiObjectBox(box)}
            onAiPasserbyToggle={(id) => void handleAiTogglePasserby(id)}
            onCycleCompare={switchCompare}
            onZoomChange={setZoom}
            onZoomFit={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            onPanChange={setPan}
            onViewportSize={setViewportSize}
            sourceDimensions={
              activeMeta ? { width: activeMeta.width, height: activeMeta.height } : null
            }
            onCropChange={(nextCrop, commit) => {
              if (!params) return;
              commitState({ ...params, crop: nextCrop }, curves, commit, 'crop');
            }}
            onRemoveClick={async (nx, ny) => {
              if (!params) return;
              const epoch = photoEpoch.current;
              try {
                const op = {
                  kind: 'spotHeal',
                  source: [nx, ny],
                  radius: Math.max(0.005, turingUi.repairSize / 1400),
                };
                await window.pixelmaster.applyRemove(JSON.stringify(op));
                if (epoch !== photoEpoch.current) return;
                void scheduleRender(params, curves, compareMode);
              } catch (err) {
                if (epoch === photoEpoch.current) setErrorMsg(String(err));
              }
            }}
            onPointColorPick={(nx, ny) => void handlePointColorPick(nx, ny)}
            onCommitMaskGeometry={handleCommitCanvasMaskGeometry}
            onMaskColorPick={handleMaskColorPick}
            onApplyPreset={(presetPath) => void handleApplyPreset(presetPath)}
            onSavePreset={(name) => void handleSavePreset(name)}
            onDeletePreset={(presetPath) => void handleDeletePreset(presetPath)}
            onAddPhotos={() => void handleOpenPhotos(true)}
            onAddFolder={() => void handleOpenFolder(true)}
          />

          {params && (
            <RightInspector
              tab={tab}
              params={params}
              activeMeta={activeMeta}
              curves={curves}
              localCurves={localCurves}
              frame={afterFrame}
              originalHist={originalHist}
              aiSummary={aiSummary}
              aiBusy={aiBusy}
              faceThumbnails={faceThumbnails}
              hasPhoto={Boolean(activePhoto)}
              pointPicking={pointPicking}
              adjustSubMode={adjustSubMode}
              customMaskUi={customMaskUi}
              history={activeHistory}
              dcpProfilePath={dcpProfilePath}
              dcpProfiles={dcpProfiles}
              dcpDirs={dcpDirs}
              dcpBusy={dcpBusy}
              turingUi={turingUi}
              onAdjustSubModeChange={handleAdjustSubModeChange}
              onPreviewAiMaskOverlay={handlePreviewAiMaskOverlay}
              onUpdateCustomMaskUi={handleUpdateCustomMaskUi}
              onLocalFieldChange={handleLocalFieldChange}
              onLocalHslChange={handleLocalHslChange}
              onResetLocalRecord={handleResetLocalRecord}
              onDeleteAllMasks={handleDeleteAllMasks}
              onSelectAiScope={handleSelectAiScope}
              onSelectOtherTarget={handleSelectOtherTarget}
              onCreateCustomSlot={handleCreateCustomSlot}
              onDeleteCustomSlot={handleDeleteCustomSlot}
              onDeleteCustomComponent={handleDeleteCustomComponent}
              onCommitDirectGeometry={handleCommitDirectGeometry}
              onLocalCurveRecordChange={handleLocalCurveRecordChange}
              onToggleMaskOverlay={handleToggleMaskOverlay}
              onUpdateTuringUi={updateTuringUi}
              onTogglePointPicking={() => setPointPicking((v) => !v)}
              onTabChange={handleTabChange}
              onParamsChange={(next, commit, field) => commitState(next, curves, commit, field)}
              onCurvesChange={(nextCurves, commit) => commitState(params, nextCurves, commit, 'curves')}
              onSelectBuiltinProfile={(id) => void handleSelectBuiltinProfile(id)}
              onSelectDcpProfile={(p) => void handleSelectDcpProfile(p)}
              onProfileAmountChange={handleProfileAmountChange}
              onImportDcpFiles={() => void handleImportDcpFiles()}
              onAddDcpDir={() => void handleAddDcpDir()}
              onRemoveDcpDir={(d) => void handleRemoveDcpDir(d)}
              onRunAiAnalysis={() => void handleRunAiAnalysis()}
              onAutoStraighten={async () => {
                const epoch = photoEpoch.current;
                try {
                  const neutral = toPreviewParams(params, true);
                  const angle = await window.pixelmaster.autoStraighten(JSON.stringify(neutral));
                  if (epoch !== photoEpoch.current) return;
                  const nextCrop = activeMeta
                    ? constrainCrop(
                        { ...params.crop, straighten: Math.round(angle * 10) / 10 },
                        activeMeta.width,
                        activeMeta.height,
                      )
                    : { ...params.crop, straighten: Math.round(angle * 10) / 10 };
                  commitState(
                    { ...params, crop: nextCrop },
                    curves,
                    true,
                    'autoStraighten',
                  );
                } catch (err) {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                }
              }}
              onAutoPerspective={(mode) => void handleAutoPerspective(mode)}
              onResetComposition={handleResetComposition}
              onCancelComposition={handleCancelComposition}
              onConfirmComposition={handleConfirmComposition}
              aiCreativeState={aiCreativeState}
              repairStatus={repairStatus}
              onAiCreativeSelectMode={handleAiCreativeSelectMode}
              onAiCreativeEraseObject={() => void handleAiEraseObject()}
              onAiCreativeClearSelection={handleAiCreativeClearSelection}
              onAiCreativeDetectPassersby={() => void handleAiDetectPassersby()}
              onAiCreativeTogglePasserby={(id) => void handleAiTogglePasserby(id)}
              onAiCreativeSelectAllPassersby={(sel) => void handleAiSelectAllPassersby(sel)}
              onAiCreativeErasePassersby={() => void handleAiErasePassersby()}
              onRepairAction={handleRepairAction}
              onJumpHistory={handleJumpHistory}
              onSavePreset={(name) => void handleSavePreset(name)}
              onSyncSelected={handleSyncSelected}
              onActivateRepairTool={() => setCanvasTool('remove')}
            />
          )}
        </div>
      )}

      <BottomFilmstrip
        photos={photos}
        activeIndex={activeIndex}
        selectedIndices={selectedPhotoIndices}
        autoSync={autoSync}
        thumbnails={thumbnails}
        activeMeta={activeMeta}
        photoMetaMap={photoMetaMap}
        onSelectPhoto={handleFilmstripSelect}
        onOpenSync={handleSyncSelected}
        onAddPhotos={() => void handleOpenPhotos(true)}
        onAddFolder={() => void handleOpenFolder(true)}
        onRemovePhoto={(i) => void handleRemovePhoto(i)}
        onSetPhotoMeta={handleSetPhotoMeta}
      />

      <SyncSettingsModal
        open={syncOpen}
        sourceName={activePhoto ? pathBasename(activePhoto.path) : ''}
        totalPhotos={photos.length}
        activeIndex={activeIndex}
        selectedOtherCount={
          Array.from(selectedPhotoIndices).filter((i) => i !== activeIndex && i >= 0 && i < photos.length)
            .length
        }
        followingCount={activeIndex >= 0 ? Math.max(0, photos.length - 1 - activeIndex) : 0}
        scope={syncScope}
        groups={syncGroups}
        autoSync={autoSync}
        onScopeChange={setSyncScope}
        onGroupsChange={setSyncGroups}
        onAutoSyncChange={(enabled) => {
          setAutoSync(enabled);
          showToast(enabled ? '已开启自动同步：后续修改将自动同步至目标照片' : '已关闭自动同步');
        }}
        onConfirm={executeSyncSettings}
        onClose={() => setSyncOpen(false)}
      />

      <BatchExportModal
        open={exportOpen}
        photoCount={photos.length}
        exporting={exporting}
        progressText={exportProgress}
        onClose={() => setExportOpen(false)}
        onExport={(opts) => void handleExport(opts)}
      />

      {toastMsg && (
        <div className="pointer-events-none fixed bottom-28 left-1/2 -translate-x-1/2 z-50 px-4 py-2 rounded-lg bg-[#1F2428]/95 border border-[#3B424D] shadow-2xl text-xs text-[#ECEFF4]">
          {toastMsg}
        </div>
      )}
    </div>
  );
};
