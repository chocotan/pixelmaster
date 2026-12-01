import React, { useCallback, useEffect, useRef, useState } from 'react';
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
  PointColorSelection,
  PresetItem,
  ProjectSummary,
  RegionFrame,
  RenderFrame,
  WorkspaceMode,
} from './types/editor';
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
import { TopBar } from './components/TopBar';
import { ProjectHome } from './components/ProjectHome';
import { BottomFilmstrip } from './components/BottomFilmstrip';
import { CanvasViewport } from './components/CanvasViewport';
import { RightInspector } from './components/RightInspector';
import { BatchExportModal } from './components/BatchExportModal';
import { LibraryGridOverlay } from './components/LibraryGridOverlay';
import { CreativeModal } from './components/CreativeModal';

export const App: React.FC = () => {
  const [view, setView] = useState<'home' | 'workspace'>('home');
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>('retouch');
  const [creativeOpen, setCreativeOpen] = useState(false);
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
    setDcpProfilePathState(path);
  }, []);
  const [dcpProfiles, setDcpProfiles] = useState<DcpProfileInfo[]>([]);
  const [dcpDirs, setDcpDirs] = useState<string[]>([]);
  const [dcpBusy, setDcpBusy] = useState(false);

  const [afterFrame, setAfterFrame] = useState<RenderFrame | null>(null);
  const [beforeFrame, setBeforeFrame] = useState<RenderFrame | null>(null);
  const [regionFrame, setRegionFrame] = useState<RegionFrame | null>(null);
  const [viewportSize, setViewportSize] = useState({ width: 1280, height: 800 });
  const [overlayFrame, setOverlayFrame] = useState<{
    width: number;
    height: number;
    rgba: Uint8Array;
  } | null>(null);

  const [compareMode, setCompareModeState] = useState<'none' | 'before' | 'split'>('none');
  const compareModeRef = useRef<'none' | 'before' | 'split'>('none');
  const setCompareMode = useCallback((mode: 'none' | 'before' | 'split') => {
    compareModeRef.current = mode;
    setCompareModeState(mode);
  }, []);
  const [tab, setTab] = useState<InspectorTab>('adjust');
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
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [rendering, setRendering] = useState(false);

  const [aiSummary, setAiSummary] = useState<AiAnalysisSummary | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [faceThumbnails, setFaceThumbnails] = useState<Record<number, string>>({});
  const hoverPreviewSeqRef = useRef(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [exportOpen, setExportOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState('');

  const dcpAmountTimer = useRef<number | null>(null);
  const photoEpoch = useRef(0);
  const regionSeq = useRef(0);
  const localCurvesRef = useRef(localCurves);
  localCurvesRef.current = localCurves;
  const [comparisonFrames] = useState(() => createComparisonFrameCache<RenderFrame>());
  const wantedBeforeKey = useRef<string | null>(null);
  const effectRevision = useRef(0);
  const afterDirty = useRef(true);
  const nativeReadyEpoch = useRef(-1);
  const [renderQueue] = useState(() =>
    createRenderScheduler(() => photoEpoch.current, () => setRendering(false)),
  );
  const invalidatePhoto = useCallback(() => {
    const epoch = ++photoEpoch.current;
    regionSeq.current += 1;
    renderQueue.clear();
    comparisonFrames.clear();
    wantedBeforeKey.current = null;
    effectRevision.current += 1;
    afterDirty.current = true;
    nativeReadyEpoch.current = -1;
    setRegionFrame(null);
    if (dcpAmountTimer.current !== null) {
      window.clearTimeout(dcpAmountTimer.current);
      dcpAmountTimer.current = null;
    }
    setRendering(false);
    return epoch;
  }, [renderQueue, comparisonFrames]);

  useEffect(() => () => {
    invalidatePhoto();
  }, [invalidatePhoto]);
  const lastDraftMsRef = useRef(0);
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;

  const getSettledMaxEdge = useCallback(() => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const longest = Math.max(viewportSizeRef.current.width, viewportSizeRef.current.height);
    return Math.min(2048, Math.max(1280, Math.round(longest * dpr)));
  }, []);

  const getDraftMaxEdge = useCallback(() => {
    return lastDraftMsRef.current > 36 ? 960 : 1280;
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
      const beforeEdge = 2048;
      const beforeKey = comparisonFrameKey(epoch, nextParams, beforeEdge, dcpProfilePathRef.current);
      wantedBeforeKey.current = beforeKey;
      setBeforeFrame(comparisonFrames.peek(beforeKey) ?? null);
      const needsBefore = compareModeRef.current !== 'none';
      renderQueue.cancelSettled();
      regionSeq.current += 1;
      setRegionFrame(null);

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
            const before = await prepareBeforeFrame(nextParams, epoch, beforeEdge);
            if (epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
            if (wantedBeforeKey.current === beforeKey) {
              setAfterFrame(previous => previous ?? before);
            }
            if (compareModeRef.current === 'before') return;
          }
          const pJson = JSON.stringify(nextParams);
          const cJson = JSON.stringify(nextCurves);
          const lcJson =
            Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
          const edge = settled ? getSettledMaxEdge() : getDraftMaxEdge();
          const after = await window.pixelmaster.renderPreview({
            paramsJson: pJson,
            curvesJson: cJson,
            localCurvesJson: lcJson,
            maxWidth: edge,
            maxHeight: edge,
            neutralCompare: false,
          });
          if (epoch !== photoEpoch.current) return;
          if (!settled) {
            lastDraftMsRef.current = after.gpuMs;
          }
          setAfterFrame(after);
          if (revision === effectRevision.current) afterDirty.current = false;
        },
      });
    },
    [renderQueue, comparisonFrames, prepareBeforeFrame, getSettledMaxEdge, getDraftMaxEdge],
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
      const edge = 2048;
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
          const initial: PhotoRecord = {
            path: startupPhoto,
            params: structuredClone(parsed),
            curves: defaultCurves(),
            localCurves: {},
            dcpProfilePath: null,
          };
          setPhotos([initial]);
          setActiveIndex(0);
          setDcpProfilePath(null);
          window.pixelmaster
            .readThumbnail(startupPhoto, 280)
            .then((url) => setThumbnails((prev) => ({ ...prev, [startupPhoto]: url })))
            .catch(() => {});
          const meta = await window.pixelmaster.loadPhoto(startupPhoto);
          if (epoch !== photoEpoch.current) return;
          setActiveMeta(meta);
          setAiSummary(meta.aiAnalysis ?? null);
          void refreshDcpProfiles(meta);
          setHistoryByPhoto({
            [startupPhoto]: createInitialHistory(initial.params, initial.curves),
          });
          nativeReadyEpoch.current = epoch;
          const edge = 2048;
          const key = comparisonFrameKey(epoch, initial.params, edge, dcpProfilePathRef.current);
          wantedBeforeKey.current = key;
          void prepareBeforeFrame(initial.params, epoch, edge).catch(err => {
            if (epoch === photoEpoch.current && wantedBeforeKey.current === key) setErrorMsg(String(err));
          });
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
      setAiSummary(null);
      setFaceThumbnails({});
      hoverPreviewSeqRef.current += 1;
      setOverlayFrame(null);
      setBeforeFrame(null);
      setRegionFrame(null);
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
        const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
          restoredMaskUi.document,
          target.params.crop,
        );
        await window.pixelmaster.applyCustomMasks(docJson, cropJson).catch(() => {});
        if (epoch !== photoEpoch.current) return;
        nativeReadyEpoch.current = epoch;
        const edge = 2048;
        const key = comparisonFrameKey(epoch, target.params, edge, dcpProfilePathRef.current);
        wantedBeforeKey.current = key;
        void prepareBeforeFrame(target.params, epoch, edge).catch(err => {
          if (epoch === photoEpoch.current && wantedBeforeKey.current === key) setErrorMsg(String(err));
        });
        void scheduleRender(target.params, target.curves, compareMode, target.localCurves ?? {});
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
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
        params: structuredClone(defaultParams),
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

    for (const item of added) {
      window.pixelmaster
        .readThumbnail(item.path, 280)
        .then((url) => setThumbnails((prev) => ({ ...prev, [item.path]: url })))
        .catch(() => {});
    }
    if (activeIndex < 0 && nextPhotos.length > 0) {
      await selectPhoto(0, nextPhotos);
    } else if (added.length > 0) {
      await selectPhoto(photos.length, nextPhotos);
    }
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
  const prevZoomRef = useRef(zoom);
  const regionFrameRef = useRef<RegionFrame | null>(null);
  regionFrameRef.current = regionFrame;

  useEffect(() => {
    const prevZoom = prevZoomRef.current;
    prevZoomRef.current = zoom;
    const zoomingOut = zoom < prevZoom - 1e-4;
    const seq = ++regionSeq.current;
    const epoch = photoEpoch.current;

    if (compareMode !== 'none' || !activePhoto || nativeReadyEpoch.current !== epoch) {
      return;
    }
    // Never recompute or discard already-rendered 1:1 pixels when zooming out:
    // shrinking is pure GPU texture downscaling.
    if (zoomingOut || zoom < 2.0) {
      return;
    }
    if (rendering || !activeMeta || !afterFrame || !params) {
      return;
    }

    const turns = ((params.crop.quarterTurns % 4) + 4) % 4;
    const rotW = turns % 2 === 1 ? activeMeta.height : activeMeta.width;
    const rotH = turns % 2 === 1 ? activeMeta.width : activeMeta.height;
    const estFullW = Math.max(1, Math.round(rotW * params.crop.rect.width));
    const estFullH = Math.max(1, Math.round(rotH * params.crop.rect.height));

    if (estFullW <= afterFrame.width * 1.25 && estFullH <= afterFrame.height * 1.25) {
      return;
    }

    const availW = Math.max(1, viewportSize.width - 24);
    const availH = Math.max(1, viewportSize.height - 24);
    const fitScale = Math.min(availW / afterFrame.width, availH / afterFrame.height, 1);
    const baseW = Math.max(1, afterFrame.width * fitScale);
    const baseH = Math.max(1, afterFrame.height * fitScale);

    const u0 = Math.max(0, Math.min(1, (-viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
    const u1 = Math.max(0, Math.min(1, (viewportSize.width / 2 - pan.x) / (baseW * zoom) + 0.5));
    const v0 = Math.max(0, Math.min(1, (-viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
    const v1 = Math.max(0, Math.min(1, (viewportSize.height / 2 - pan.y) / (baseH * zoom) + 0.5));
    if (u1 <= u0 || v1 <= v0) return;

    const visX0 = Math.floor(u0 * estFullW);
    const visY0 = Math.floor(v0 * estFullH);
    const visX1 = Math.ceil(u1 * estFullW);
    const visY1 = Math.ceil(v1 * estFullH);

    // If the currently cached 1:1 region already covers the entire visible area,
    // do not recompute when zooming further in or panning slightly.
    const existing = regionFrameRef.current;
    if (
      existing &&
      existing.fullWidth === estFullW &&
      existing.fullHeight === estFullH &&
      existing.originX <= visX0 &&
      existing.originY <= visY0 &&
      existing.originX + existing.width >= visX1 &&
      existing.originY + existing.height >= visY1
    ) {
      return;
    }

    const timer = window.setTimeout(() => {
      if (seq !== regionSeq.current || epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
      const GRID = 128;
      const MARGIN = 128;
      const MAX_TILE = 1536;
      let x0 = Math.max(0, Math.floor((visX0 - MARGIN) / GRID) * GRID);
      let y0 = Math.max(0, Math.floor((visY0 - MARGIN) / GRID) * GRID);
      let x1 = Math.min(estFullW, Math.ceil((visX1 + MARGIN) / GRID) * GRID);
      let y1 = Math.min(estFullH, Math.ceil((visY1 + MARGIN) / GRID) * GRID);

      if (x1 - x0 > MAX_TILE) {
        const cx = Math.round(((u0 + u1) * 0.5) * estFullW);
        x0 = Math.max(0, Math.min(estFullW - MAX_TILE, Math.floor((cx - MAX_TILE / 2) / GRID) * GRID));
        x1 = Math.min(estFullW, x0 + MAX_TILE);
      }
      if (y1 - y0 > MAX_TILE) {
        const cy = Math.round(((v0 + v1) * 0.5) * estFullH);
        y0 = Math.max(0, Math.min(estFullH - MAX_TILE, Math.floor((cy - MAX_TILE / 2) / GRID) * GRID));
        y1 = Math.min(estFullH, y0 + MAX_TILE);
      }
      const rw = Math.max(64, x1 - x0);
      const rh = Math.max(64, y1 - y0);

      const lcJson = Object.keys(localCurves).length > 0 ? JSON.stringify(localCurves) : null;
      renderQueue.enqueue({
        kind: 'region',
        epoch,
        run: async () => {
          if (seq !== regionSeq.current || nativeReadyEpoch.current !== epoch) return;
          const tile = await window.pixelmaster.renderRegion({
            paramsJson: JSON.stringify(params),
            curvesJson: JSON.stringify(curves),
            localCurvesJson: lcJson,
            originX: x0,
            originY: y0,
            width: rw,
            height: rh,
            neutralCompare: false,
          });
          if (seq !== regionSeq.current || epoch !== photoEpoch.current || nativeReadyEpoch.current !== epoch) return;
          setRegionFrame(tile);
        },
      });
    }, 180);

    return () => {
      window.clearTimeout(timer);
      if (seq === regionSeq.current) regionSeq.current += 1;
    };
  }, [zoom, pan, viewportSize, compareMode, rendering, activePhoto, activeMeta, afterFrame, params, curves, localCurves, renderQueue]);

  const commitState = useCallback(
    (nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
      const cropChanged = params ? nextParams.crop !== params.crop : false;
      setParams(nextParams);
      setCurves(nextCurves);
      if (activePhoto) {
        if (commit) {
          setPhotos((prev) =>
            prev.map((item, i) =>
              i === activeIndex ? { ...item, params: nextParams, curves: nextCurves } : item,
            ),
          );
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
        if (cropChanged && customMaskUiRef.current.active.some(Boolean)) {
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
          setPhotos((prev) =>
            prev.map((item, i) => (i === activeIndex ? { ...item, localCurves: nextLocal } : item)),
          );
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
      const nextPoints = [...(params.pointColors ?? []), newPoint].slice(0, 8);
      commitState(
        { ...params, pointCount: nextPoints.length, pointColors: nextPoints },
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
    setPhotos((prev) =>
      prev.map((item, idx) =>
        idx === activeIndex
          ? item
          : {
              ...item,
              params: { ...params, crop: item.params.crop },
              curves: structuredClone(curves),
            },
      ),
    );
  }, [params, curves, photos.length, activeIndex]);

  const handleSetPhotoMeta = useCallback((photoPath: string, patch: Partial<PhotoMetaState>) => {
    setPhotoMetaMap((prev) => {
      const cur = prev[photoPath] ?? { rating: 0, flag: 'pending' as const };
      return { ...prev, [photoPath]: { ...cur, ...patch } };
    });
  }, []);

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
      } else if (e.key === '\\' && activePhoto && params) {
        const nextMode = compareMode === 'before' ? 'none' : 'before';
        switchCompare(nextMode);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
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
        const stem = (item.path.split('/').pop() ?? 'photo').replace(/\.[^.]+$/, '');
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
        }>;
      };
      const loadedPhotos: PhotoRecord[] = (parsed.photos ?? []).map((p) => ({
        path: p.path,
        params: { ...defaultParams, ...(p.params ?? {}) },
        curves: p.curves ?? defaultCurves(),
        localCurves: p.localCurves ?? {},
        customMasks: p.customMasks,
        dcpProfilePath: p.dcpProfilePath ?? null,
      }));
      setActiveProjectPath(projPath);
      setPhotos(loadedPhotos);
      setView('workspace');
      for (const item of loadedPhotos) {
        window.pixelmaster
          .readThumbnail(item.path, 280)
          .then((url) => setThumbnails((prev) => ({ ...prev, [item.path]: url })))
          .catch(() => {});
      }
      if (loadedPhotos.length > 0) {
        const idx = Math.max(0, Math.min(loadedPhotos.length - 1, parsed.current ?? 0));
        await selectPhoto(idx, loadedPhotos);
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
        onQuickOpenPhotos={() => {
          invalidatePhoto();
          setActiveProjectPath(null);
          setPhotos([]);
          setActiveIndex(-1);
          setActiveMeta(null);
          setAfterFrame(null);
          void handleOpenPhotos(true);
        }}
        onQuickOpenFolder={() => {
          invalidatePhoto();
          setActiveProjectPath(null);
          setPhotos([]);
          setActiveIndex(-1);
          setActiveMeta(null);
          setAfterFrame(null);
          void handleOpenFolder(true);
        }}
      />
    );
  }

  return (
    <div className="h-screen w-screen flex flex-col bg-[#111113] text-[#ECECEF] overflow-hidden">
      <TopBar
        backend={backend}
        projectTitle={activePhoto ? activePhoto.path.split('/').pop() ?? '' : '未打开照片'}
        projects={projects}
        activeProjectPath={activeProjectPath}
        workspaceMode={workspaceMode}
        canUndo={Boolean(activeHistory && activeHistory.cursor > 0)}
        canRedo={Boolean(activeHistory && activeHistory.cursor < activeHistory.steps.length - 1)}
        hasPhoto={Boolean(activePhoto)}
        aiBusy={aiBusy}
        exporting={exporting}
        tasks={tasks}
        onGoHome={() => void handleGoHome()}
        onWorkspaceModeChange={setWorkspaceMode}
        onOpenCreative={() => setCreativeOpen(true)}
        onSelectProject={(p) => void handleSelectProject(p)}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onResetAll={() => {
          if (defaultParams) {
            const emptyUi = createDefaultCustomMaskUiState();
            setCustomMaskUi(emptyUi);
            setOverlayFrame(null);
            localCurvesRef.current = {};
            setLocalCurves({});
            const freshParams = structuredClone(defaultParams);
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
            regionFrame={regionFrame}
            overlayFrame={overlayFrame}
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
            presets={presets}
            turingUi={turingUi}
            onUpdateTuringUi={updateTuringUi}
            onCanvasToolChange={setCanvasTool}
            onCycleCompare={switchCompare}
            onZoomChange={setZoom}
            onZoomFit={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            onPanChange={setPan}
            onViewportSize={setViewportSize}
            onCropRectChange={(rect, commit) => {
              if (!params) return;
              commitState({ ...params, crop: { ...params.crop, rect } }, curves, commit, 'crop');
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
              onTabChange={setTab}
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
                  const angle = await window.pixelmaster.autoStraighten(JSON.stringify(params));
                  if (epoch !== photoEpoch.current) return;
                  commitState(
                    { ...params, crop: { ...params.crop, straighten: angle } },
                    curves,
                    true,
                    'autoStraighten',
                  );
                } catch (err) {
                  if (epoch === photoEpoch.current) setErrorMsg(String(err));
                }
              }}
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
        thumbnails={thumbnails}
        activeMeta={activeMeta}
        photoMetaMap={photoMetaMap}
        onSelectPhoto={(i) => void selectPhoto(i)}
        onAddPhotos={() => void handleOpenPhotos(true)}
        onAddFolder={() => void handleOpenFolder(true)}
        onRemovePhoto={(i) => void handleRemovePhoto(i)}
        onSetPhotoMeta={handleSetPhotoMeta}
      />

      <BatchExportModal
        open={exportOpen}
        photoCount={photos.length}
        exporting={exporting}
        progressText={exportProgress}
        onClose={() => setExportOpen(false)}
        onExport={(opts) => void handleExport(opts)}
      />

      <CreativeModal open={creativeOpen} onClose={() => setCreativeOpen(false)} />
    </div>
  );
};
