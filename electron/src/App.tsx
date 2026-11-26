import React, { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AdjustParams,
  AiAnalysisSummary,
  BackendInfo,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
  PresetItem,
  ProjectSummary,
  RenderFrame,
} from './types/editor';
import { defaultCurves } from './schema/controls';
import {
  createInitialHistory,
  pushHistoryStep,
  stepRedo,
  stepUndo,
  type EditorHistoryState,
} from './state/history';
import { TopBar } from './components/TopBar';
import { LeftSidebar } from './components/LeftSidebar';
import { CanvasViewport } from './components/CanvasViewport';
import { RightInspector } from './components/RightInspector';
import { BatchExportModal } from './components/BatchExportModal';

export const App: React.FC = () => {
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
  const [pickingPointColor, setPickingPointColor] = useState(false);

  const [afterFrame, setAfterFrame] = useState<RenderFrame | null>(null);
  const [beforeFrame, setBeforeFrame] = useState<RenderFrame | null>(null);
  const [overlayFrame, setOverlayFrame] = useState<{
    width: number;
    height: number;
    rgba: Uint8Array;
  } | null>(null);

  const [compareMode, setCompareMode] = useState<'none' | 'before' | 'split'>('none');
  const [tab, setTab] = useState<InspectorTab>('adjust');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [rendering, setRendering] = useState(false);

  const [aiSummary, setAiSummary] = useState<AiAnalysisSummary | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [exportOpen, setExportOpen] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [exportProgress, setExportProgress] = useState('');

  // Render coalescing: never queue stale GPU renders while dragging sliders.
  const renderInFlight = useRef(false);
  const pendingRender = useRef<{
    params: AdjustParams;
    curves: CurveBank;
    localCurves: Record<string, CurveBank>;
    compare: 'none' | 'before' | 'split';
    fullRes: boolean;
  } | null>(null);
  const fullResTimer = useRef<number | null>(null);
  const photoEpoch = useRef(0);

  useEffect(() => {
    void (async () => {
      try {
        const [defJson, info, presetList, projectList, startupPhoto] = await Promise.all([
          window.pixelmaster.defaultParamsJson(),
          window.pixelmaster.probeBackend(),
          window.pixelmaster.listPresets(),
          window.pixelmaster.listProjects(),
          window.pixelmaster.getStartupPhoto(),
        ]);
        const parsed = JSON.parse(defJson) as AdjustParams;
        setDefaultParams(parsed);
        setParams(parsed);
        setBackend(info);
        setPresets(presetList);
        setProjects(projectList);

        if (startupPhoto) {
          const initial: PhotoRecord = {
            path: startupPhoto,
            params: structuredClone(parsed),
            curves: defaultCurves(),
            localCurves: {},
          };
          setPhotos([initial]);
          setActiveIndex(0);
          window.pixelmaster
            .readThumbnail(startupPhoto, 280)
            .then((url) => setThumbnails((prev) => ({ ...prev, [startupPhoto]: url })))
            .catch(() => {});
          const meta = await window.pixelmaster.loadPhoto(startupPhoto);
          setActiveMeta(meta);
          setHistoryByPhoto({
            [startupPhoto]: createInitialHistory(initial.params, initial.curves),
          });
          const frame = await window.pixelmaster.renderPreview({
            paramsJson: JSON.stringify(initial.params),
            curvesJson: JSON.stringify(initial.curves),
            localCurvesJson: null,
            maxWidth: 0,
            maxHeight: 0,
            neutralCompare: false,
          });
          setAfterFrame(frame);
        }
      } catch (err) {
        setErrorMsg(String(err));
      }
    })();
  }, []);

  const scheduleRender = useCallback(
    async (
      nextParams: AdjustParams,
      nextCurves: CurveBank,
      mode: 'none' | 'before' | 'split',
      nextLocalCurves: Record<string, CurveBank> = localCurves,
      fullRes = true,
    ) => {
      if (fullResTimer.current !== null) {
        window.clearTimeout(fullResTimer.current);
        fullResTimer.current = null;
      }
      if (!fullRes) {
        fullResTimer.current = window.setTimeout(() => {
          fullResTimer.current = null;
          void scheduleRender(nextParams, nextCurves, mode, nextLocalCurves, true);
        }, 180);
      }
      pendingRender.current = {
        params: nextParams,
        curves: nextCurves,
        localCurves: nextLocalCurves,
        compare: mode,
        fullRes,
      };
      if (renderInFlight.current) return;
      renderInFlight.current = true;
      setRendering(true);
      const epoch = photoEpoch.current;
      try {
        while (pendingRender.current) {
          const req = pendingRender.current;
          pendingRender.current = null;
          const pJson = JSON.stringify(req.params);
          const cJson = JSON.stringify(req.curves);
          const lcJson =
            Object.keys(req.localCurves).length > 0 ? JSON.stringify(req.localCurves) : null;
          const reqMaxW = req.fullRes ? 0 : 2560;
          const reqMaxH = req.fullRes ? 0 : 2048;
          const after = await window.pixelmaster.renderPreview({
            paramsJson: pJson,
            curvesJson: cJson,
            localCurvesJson: lcJson,
            maxWidth: reqMaxW,
            maxHeight: reqMaxH,
            neutralCompare: false,
          });
          if (epoch !== photoEpoch.current) break;
          setAfterFrame(after);

          if (req.compare !== 'none') {
            const before = await window.pixelmaster.renderPreview({
              paramsJson: pJson,
              curvesJson: cJson,
              localCurvesJson: null,
              maxWidth: reqMaxW,
              maxHeight: reqMaxH,
              neutralCompare: true,
            });
            if (epoch === photoEpoch.current) {
              setBeforeFrame(before);
            }
          }
        }
      } catch (err) {
        setErrorMsg(String(err));
      } finally {
        renderInFlight.current = false;
        setRendering(false);
      }
    },
    [localCurves],
  );

  const selectPhoto = useCallback(
    async (idx: number, listOverride?: PhotoRecord[]) => {
      const list = listOverride ?? photos;
      const target = list[idx];
      if (!target) return;
      const epoch = ++photoEpoch.current;
      setActiveIndex(idx);
      setAiSummary(null);
      setOverlayFrame(null);
      setBeforeFrame(null);
      setErrorMsg(null);
      setParams(target.params);
      setCurves(target.curves);
      setLocalCurves(target.localCurves ?? {});

      try {
        const meta = await window.pixelmaster.loadPhoto(target.path);
        if (epoch !== photoEpoch.current) return;
        setActiveMeta(meta);
        setHistoryByPhoto((prev) =>
          prev[target.path]
            ? prev
            : { ...prev, [target.path]: createInitialHistory(target.params, target.curves) },
        );
        void scheduleRender(target.params, target.curves, compareMode, target.localCurves ?? {});
      } catch (err) {
        setErrorMsg(String(err));
      }
    },
    [photos, compareMode, scheduleRender],
  );

  const handleOpenPhotos = async () => {
    if (!defaultParams) return;
    const chosen = await window.pixelmaster.openPhotosDialog();
    if (!chosen.length) return;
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
    setPhotos(nextPhotos);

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

  const activePhoto = photos[activeIndex] ?? null;
  const activeHistory = activePhoto ? historyByPhoto[activePhoto.path] : undefined;

  const commitState = useCallback(
    (nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
      setParams(nextParams);
      setCurves(nextCurves);
      if (activePhoto) {
        setPhotos((prev) =>
          prev.map((item, i) =>
            i === activeIndex ? { ...item, params: nextParams, curves: nextCurves } : item,
          ),
        );
        if (commit) {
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
        void scheduleRender(nextParams, nextCurves, compareMode, localCurves, commit);
      }
    },
    [activePhoto, activeIndex, compareMode, localCurves, scheduleRender],
  );

  const commitLocalCurves = useCallback(
    (nextLocal: Record<string, CurveBank>, commit: boolean) => {
      setLocalCurves(nextLocal);
      if (activePhoto && params) {
        setPhotos((prev) =>
          prev.map((item, i) => (i === activeIndex ? { ...item, localCurves: nextLocal } : item)),
        );
        void scheduleRender(params, curves, compareMode, nextLocal, commit);
      }
    },
    [activePhoto, activeIndex, params, curves, compareMode, scheduleRender],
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
        setCompareMode(nextMode);
        void scheduleRender(params, curves, nextMode);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleUndo, handleRedo, activePhoto, params, curves, compareMode, scheduleRender]);

  const handleRunAiAnalysis = async () => {
    if (!activePhoto || aiBusy) return;
    setAiBusy(true);
    try {
      const summary = await window.pixelmaster.analyzePhoto();
      setAiSummary(summary);
      if (params) {
        void scheduleRender(params, curves, compareMode);
      }
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setAiBusy(false);
    }
  };

  const handleExport = async (opts: {
    dir: string;
    format: 'jpg' | 'png' | 'tiff';
    quality: number;
    allPhotos: boolean;
  }) => {
    if (!activePhoto || !params) return;
    setExporting(true);
    try {
      const targets = opts.allPhotos ? photos : [activePhoto];
      for (let i = 0; i < targets.length; i += 1) {
        const item = targets[i];
        const stem = (item.path.split('/').pop() ?? 'photo').replace(/\.[^.]+$/, '');
        const outPath = `${opts.dir.replace(/\/+$/, '')}/${stem}_pm.${opts.format}`;
        setExportProgress(`正在导出 (${i + 1}/${targets.length}): ${stem}.${opts.format}`);
        if (item.path !== activePhoto.path) {
          await window.pixelmaster.loadPhoto(item.path);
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
        });
        setExportProgress(
          `完成 (${i + 1}/${targets.length}): ${res.width}×${res.height} (${res.ms.toFixed(0)} ms)`,
        );
      }
      if (opts.allPhotos && targets.length > 1) {
        await window.pixelmaster.loadPhoto(activePhoto.path);
      }
    } catch (err) {
      setExportProgress(`导出失败: ${String(err)}`);
    } finally {
      setExporting(false);
    }
  };

  useEffect(() => {
    if (!activeProjectPath || photos.length === 0) return;
    const timer = window.setTimeout(() => {
      void window.pixelmaster
        .saveProject(
          activeProjectPath,
          JSON.stringify({ version: 2, current: Math.max(0, activeIndex), photos }),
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
        }>;
      };
      const loadedPhotos: PhotoRecord[] = (parsed.photos ?? []).map((p) => ({
        path: p.path,
        params: { ...defaultParams, ...(p.params ?? {}) },
        curves: p.curves ?? defaultCurves(),
        localCurves: p.localCurves ?? {},
      }));
      setActiveProjectPath(projPath);
      setPhotos(loadedPhotos);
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
        setActiveIndex(-1);
        setAfterFrame(null);
      }
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleCreateProject = async () => {
    try {
      const name = `PixelMaster_${new Date().toISOString().slice(0, 10)}`;
      const createdPath = await window.pixelmaster.createProject(name);
      if (photos.length > 0) {
        await window.pixelmaster.saveProject(
          createdPath,
          JSON.stringify({ version: 2, current: Math.max(0, activeIndex), photos }),
        );
      }
      setActiveProjectPath(createdPath);
      setProjects(await window.pixelmaster.listProjects());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleRenameProject = async () => {
    if (!activeProjectPath) return;
    const currentProj = projects.find((p) => p.path === activeProjectPath);
    const nextName = window.prompt('输入新工程名称：', currentProj?.name ?? 'PixelMaster');
    if (!nextName || !nextName.trim()) return;
    try {
      const renamedPath = await window.pixelmaster.renameProject(activeProjectPath, nextName.trim());
      setActiveProjectPath(renamedPath);
      setProjects(await window.pixelmaster.listProjects());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handleDeleteProject = async () => {
    if (!activeProjectPath) return;
    const currentProj = projects.find((p) => p.path === activeProjectPath);
    if (!window.confirm(`确认删除工程「${currentProj?.name ?? activeProjectPath}」？`)) return;
    try {
      await window.pixelmaster.deleteProject(activeProjectPath);
      setActiveProjectPath(null);
      setProjects(await window.pixelmaster.listProjects());
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  const handlePointColorPick = async (nx: number, ny: number) => {
    if (!params) return;
    setPickingPointColor(false);
    try {
      const [hue, chroma, lum] = await window.pixelmaster.pickPointColor(
        nx,
        ny,
        JSON.stringify(params),
      );
      const nextPoints = [
        ...(params.pointColors ?? []).slice(0, 7),
        {
          lum,
          chroma,
          hue,
          hueShift: 0,
          satShift: 0,
          lumShift: 0,
          variance: 0,
          range: 50,
          hueRange: 50,
          satRange: 50,
          lumRange: 50,
        },
      ];
      commitState(
        { ...params, pointCount: nextPoints.length, pointColors: nextPoints },
        curves,
        true,
        'pointColorPick',
      );
    } catch (err) {
      setErrorMsg(String(err));
    }
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#121215] text-[#ECECEF] overflow-hidden">
      <TopBar
        backend={backend}
        projectTitle={activePhoto ? activePhoto.path.split('/').pop() ?? '' : '未打开照片'}
        projects={projects}
        activeProjectPath={activeProjectPath}
        canUndo={Boolean(activeHistory && activeHistory.cursor > 0)}
        canRedo={Boolean(activeHistory && activeHistory.cursor < activeHistory.steps.length - 1)}
        compareMode={compareMode}
        zoomPct={zoom}
        hasPhoto={Boolean(activePhoto)}
        onSelectProject={(p) => void handleSelectProject(p)}
        onCreateProject={() => void handleCreateProject()}
        onRenameProject={() => void handleRenameProject()}
        onDeleteProject={() => void handleDeleteProject()}
        onOpenPhotos={() => void handleOpenPhotos()}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onCycleCompare={(mode) => {
          setCompareMode(mode);
          if (params) void scheduleRender(params, curves, mode);
        }}
        onZoomChange={setZoom}
        onZoomFit={() => {
          setZoom(1);
          setPan({ x: 0, y: 0 });
        }}
        onResetAll={() => {
          if (defaultParams) {
            setLocalCurves({});
            commitState(structuredClone(defaultParams), defaultCurves(), true, '全部重置');
          }
        }}
        onOpenExport={() => {
          setExportProgress('');
          setExportOpen(true);
        }}
      />

      {errorMsg && (
        <div className="bg-[#381C1C] border-b border-[#803030] px-4 py-1.5 text-xs text-[#F5B0B0] flex justify-between items-center shrink-0">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline ml-4">
            关闭
          </button>
        </div>
      )}

      <div className="flex-1 flex min-h-0">
        <LeftSidebar
          photos={photos}
          activeIndex={activeIndex}
          thumbnails={thumbnails}
          activeMeta={activeMeta}
          presets={presets}
          onSelectPhoto={(i) => void selectPhoto(i)}
          onAddPhotos={() => void handleOpenPhotos()}
          onApplyPreset={async (presetPath) => {
            if (!params) return;
            try {
              const applied = await window.pixelmaster.applyPreset(presetPath, JSON.stringify(params));
              const nextParams = JSON.parse(applied.paramsJson) as AdjustParams;
              const nextCurves = JSON.parse(applied.curvesJson) as CurveBank;
              commitState(nextParams, nextCurves, true, `应用预设: ${applied.name}`);
            } catch (err) {
              setErrorMsg(String(err));
            }
          }}
          onSavePreset={async (name) => {
            if (!params) return;
            try {
              await window.pixelmaster.savePreset(name, JSON.stringify(params), JSON.stringify(curves));
              setPresets(await window.pixelmaster.listPresets());
            } catch (err) {
              setErrorMsg(String(err));
            }
          }}
          onDeletePreset={async (presetPath) => {
            await window.pixelmaster.deletePreset(presetPath);
            setPresets(await window.pixelmaster.listPresets());
          }}
        />

        <CanvasViewport
          afterFrame={afterFrame}
          beforeFrame={beforeFrame}
          overlayFrame={overlayFrame}
          compareMode={compareMode}
          activeTab={tab}
          pickingPointColor={pickingPointColor}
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
          onZoomChange={setZoom}
          onPanChange={setPan}
          onCropRectChange={(rect, commit) => {
            if (!params) return;
            commitState({ ...params, crop: { ...params.crop, rect } }, curves, commit, 'crop');
          }}
          onRemoveClick={async (nx, ny) => {
            if (!params) return;
            try {
              const op = {
                kind: 'spotHeal',
                source: [nx, ny],
                radius: 0.02,
              };
              await window.pixelmaster.applyRemove(JSON.stringify(op));
              void scheduleRender(params, curves, compareMode);
            } catch (err) {
              setErrorMsg(String(err));
            }
          }}
          onPointColorPick={(nx, ny) => void handlePointColorPick(nx, ny)}
        />

        {params && (
          <RightInspector
            tab={tab}
            params={params}
            curves={curves}
            localCurves={localCurves}
            frame={afterFrame}
            aiSummary={aiSummary}
            aiBusy={aiBusy}
            hasPhoto={Boolean(activePhoto)}
            pickingPointColor={pickingPointColor}
            onTabChange={setTab}
            onParamsChange={(next, commit, field) => commitState(next, curves, commit, field)}
            onCurvesChange={(nextCurves, commit) => commitState(params, nextCurves, commit, 'curves')}
            onLocalCurvesChange={commitLocalCurves}
            onTogglePickingPointColor={() => setPickingPointColor((v) => !v)}
            onRunAiAnalysis={() => void handleRunAiAnalysis()}
            onToggleLocalOverlay={async (mask, semantic) => {
              if (mask < 0) {
                setOverlayFrame(null);
                return;
              }
              const res = await window.pixelmaster.getLocalOverlay(mask, semantic);
              setOverlayFrame(res);
            }}
            onAutoStraighten={async () => {
              try {
                const angle = await window.pixelmaster.autoStraighten(JSON.stringify(params));
                commitState(
                  { ...params, crop: { ...params.crop, straighten: angle } },
                  curves,
                  true,
                  'autoStraighten',
                );
              } catch (err) {
                setErrorMsg(String(err));
              }
            }}
          />
        )}
      </div>

      <BatchExportModal
        open={exportOpen}
        photoCount={photos.length}
        exporting={exporting}
        progressText={exportProgress}
        onClose={() => setExportOpen(false)}
        onExport={(opts) => void handleExport(opts)}
      />
    </div>
  );
};
