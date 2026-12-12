import { isInteractionActive } from '../state/interactionTrace';
import { isSdkCancellationError } from '../state/renderHelpers';
import { useEffect } from 'react';

const startedFaceThumbKeys = new WeakMap<object, string>();
import type {
  AdjustParams,
  CurveBank,
  ExportJobInput,
  ExportQueueSnapshot,
  LoadedPhotoInfo,
  RenderFrame,
} from '../types/editor';
import type { BatchExportRequest } from '../components/BatchExportModal';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from '../state/customMasks';
import { pathDirname, pathJoin } from '../utils/platform';
import type { OriginalHist } from './useRenderPipeline';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../store/editorStore';

export interface UseCameraProfilesAndExportOptions {
  afterFrame: RenderFrame | null;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  invalidateRecipeCaches: () => void;
  compareMode: 'none' | 'before' | 'split';
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef: React.MutableRefObject<CustomMaskUiState>;
  runAiRef: React.MutableRefObject<(() => Promise<void>) | null>;
  renderQueue: { clear: () => void };
  comparisonFrames: { clear: () => void };
  setDcpProfilePath: (path: string | null) => void;
  setOriginalHist: React.Dispatch<React.SetStateAction<OriginalHist | null>>;
  refreshDcpProfiles: (meta?: LoadedPhotoInfo | null) => Promise<void>;
  commitState: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    commit: boolean,
    field?: string,
  ) => void;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
  showToast?: (msg: string, action?: { label: string; onClick: () => void } | null) => void;
}

export function useCameraProfilesAndExport({
  afterFrame,
  paramsRef,
  invalidateRecipeCaches,
  compareMode,
  compareModeRef,
  photoEpoch,
  nativeReadyEpoch,
  dcpProfilePathRef,
  dcpAmountTimer,
  localCurvesRef,
  customMaskUiRef,
  runAiRef,
  renderQueue,
  comparisonFrames,
  setDcpProfilePath,
  setOriginalHist,
  refreshDcpProfiles,
  commitState,
  scheduleRender,
  showToast,
}: UseCameraProfilesAndExportOptions) {
  const activePhoto = useEditorStore(selectActivePhoto);
  const activeIndex = useEditorStore((s) => s.activeIndex);
  const activeMeta = useEditorStore((s) => s.activeMeta);
  const photos = useEditorStore((s) => s.photos);
  const params = useEditorStore((s) => s.params);
  const curves = useEditorStore((s) => s.curves);
  const localCurves = useEditorStore((s) => s.localCurves);
  const aiSummary = useEditorStore((s) => s.aiSummary);
  const aiBusy = useEditorStore((s) => s.aiBusy);
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const rendering = useEditorStore((s) => s.rendering);
  const faceThumbnails = useEditorStore((s) => s.faceThumbnails);
  const dcpProfilePath = useEditorStore((s) => s.dcpProfilePath);
  const {
    setParams,
    setPhotos,
    setAiBusy,
    setAiSummary,
    setFaceThumbnails,
    setDcpBusy,
    setOverlayFrame,
    setExporting,
    setExportProgress,
    setTasks,
    setErrorMsg,
  } = editorActions;
  const handleRunAiAnalysis = async () => {
    if (!activePhoto || aiBusy) return;
    const epoch = photoEpoch.current;
    setAiBusy(true);
    setFaceThumbnails({});
    try {
      const summary = await window.pixelmaster.analyzePhoto(aiSummary !== null);
      if (epoch !== photoEpoch.current) return;
      setAiSummary(summary);
      invalidateRecipeCaches();
      const current=editorStore.getState();
      const liveParams=paramsRef.current ?? current.params;
      if (liveParams) {
        void scheduleRender(liveParams,current.curves,compareModeRef.current,localCurvesRef.current,!isInteractionActive());
      }
    } catch (err) {
      if (epoch === photoEpoch.current && !isSdkCancellationError(err)) setErrorMsg(String(err));
    } finally {
      if (epoch === photoEpoch.current) setAiBusy(false);
    }
  };
  runAiRef.current = handleRunAiAnalysis;

  // Build cropped face thumbnails after the settled edited frame paints so photo open never contends on Session lock
  useEffect(() => {
    if (!activePhoto || !aiSummary?.hasMasks || aiSummary.facesCount <= 0 || !afterFrame || photoLoading || rendering) return;
    if (Object.keys(faceThumbnails).length > 0) return;
    const epoch = photoEpoch.current;
    const reqKey = `${epoch}:${activePhoto.path}:${aiSummary.facesCount}`;
    if (startedFaceThumbKeys.get(photoEpoch) === reqKey) return;
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void (async () => {
        if (cancelled || epoch !== photoEpoch.current) return;
        startedFaceThumbKeys.set(photoEpoch, reqKey);
        try {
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
          dstCtx.drawImage(
            srcCanvas,
            sx,
            sy,
            Math.min(side, afterFrame.width - sx),
            Math.min(side, afterFrame.height - sy),
            0,
            0,
            56,
            56,
          );
          nextThumbs[slot] = dstCanvas.toDataURL('image/jpeg', 0.88);
        }
        if (!cancelled && epoch === photoEpoch.current && Object.keys(nextThumbs).length > 0) {
          setFaceThumbnails(nextThumbs);
        } else if (startedFaceThumbKeys.get(photoEpoch) === reqKey) {
          startedFaceThumbKeys.delete(photoEpoch);
        }
        } catch {
          if (startedFaceThumbKeys.get(photoEpoch) === reqKey) startedFaceThumbKeys.delete(photoEpoch);
        }
      })();
    }, 220);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      if (startedFaceThumbKeys.get(photoEpoch) === reqKey) startedFaceThumbKeys.delete(photoEpoch);
    };
  }, [activePhoto, aiSummary, afterFrame, photoLoading, rendering, faceThumbnails, photoEpoch, setFaceThumbnails]);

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

  // Subscribe to Electron Main background export queue events so progress stays live across UI views
  useEffect(() => {
    const applySnapshot = (snap: ExportQueueSnapshot) => {
      setTasks(snap.items);
      setExporting(snap.activeCount > 0);
      const running = snap.items.find((t) => t.status === 'running');
      if (running) {
        const pct = Math.round((running.progress ?? 0) * 100);
        setExportProgress(`${running.fileName} · ${running.stage ?? '处理中'} (${pct}%)`);
      } else if (snap.activeCount === 0 && snap.batchCompleted) {
        const { succeeded, failed, canceled, lastOutDir } = snap.batchCompleted;
        const parts: string[] = [];
        if (succeeded > 0) parts.push(`成功导出 ${succeeded} 张`);
        if (failed > 0) parts.push(`失败 ${failed} 张`);
        if (canceled > 0) parts.push(`已取消 ${canceled} 张`);
        const summary = parts.join('，') || '导出任务已结束';
        setExportProgress(summary);
        if (showToast) {
          showToast(
            summary,
            lastOutDir
              ? {
                  label: '打开目录',
                  onClick: () => void window.pixelmaster.openPath(lastOutDir),
                }
              : null,
          );
        }
      }
    };

    void window.pixelmaster
      ?.exportGetState?.()
      .then((snap) => {
        if (snap) applySnapshot(snap);
      })
      .catch(() => {});

    const unsub = window.pixelmaster?.onExportEvent?.((snap) => {
      applySnapshot(snap);
    });
    return () => {
      unsub?.();
    };
  }, [setTasks, setExporting, setExportProgress, showToast]);

  const handleExport = async (opts: BatchExportRequest) => {
    if (!activePhoto || !params) return;
    const epoch = photoEpoch.current;
    try {
      const state = editorStore.getState();
      const targets = opts.scope === 'all'
        ? state.photos
        : opts.scope === 'selected'
          ? [...state.selectedPhotoIndices].sort((a, b) => a - b)
            .map((idx) => state.photos[idx]).filter((p): p is NonNullable<typeof p> => Boolean(p))
          : [activePhoto];
      if (!targets.length) return;

      // Serialize every recipe before awaiting native state so subsequent editing cannot change a queued snapshot.
      const jobs: ExportJobInput[] = targets.map((item) => {
        const isCurrent = item.path === activePhoto.path;
        const itemParams = isCurrent ? params : item.params;
        const itemLocalCurves = isCurrent ? localCurvesRef.current : (item.localCurves ?? {});
        const maskUi = isCurrent ? customMaskUiRef.current
          : ((item.customMasks as CustomMaskUiState | undefined) ?? createDefaultCustomMaskUiState());
        const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(maskUi.document, itemParams.crop);
        return {
          photoPath: item.path,
          outDir: opts.dirMode === 'custom' && opts.customDir.trim()
            ? opts.customDir.trim() : pathJoin(pathDirname(item.path), 'pixelmaster_export'),
          format: opts.format, quality: opts.quality,
          paramsJson: JSON.stringify(itemParams), curvesJson: JSON.stringify(isCurrent ? curves : item.curves),
          localCurvesJson: Object.keys(itemLocalCurves).length ? JSON.stringify(itemLocalCurves) : null,
          dcpProfilePath: isCurrent ? dcpProfilePathRef.current : (item.dcpProfilePath ?? null),
          customMasksDocJson: docJson, customMasksCropJson: cropJson,
          manualLiquify: item.manualLiquify ?? null, manualRepair: item.manualRepair ?? null,
        };
      });
      const currentJob = jobs.find((job) => job.photoPath === activePhoto.path);
      if (currentJob) {
        if (nativeReadyEpoch.current !== epoch) throw new Error('原图尚未加载完成，请等待预览就绪后导出。');
        for (const [command, field] of [
          [window.pixelmaster.liquifyCommand, 'manualLiquify'],
          [window.pixelmaster.repairCommand, 'manualRepair'],
        ] as const) {
          const result = JSON.parse(await command(JSON.stringify({ action: 'exportState' }))) as { state?: unknown };
          if (photoEpoch.current !== epoch || nativeReadyEpoch.current !== epoch) {
            throw new Error('导出快照期间切换了原图，请重新提交导出。');
          }
          if (!result || !(result.state === null || typeof result.state === 'string')) {
            throw new Error('无法读取完整的手工编辑快照，请重试导出。');
          }
          currentJob[field] = result.state;
        }
      }
      const snap = await window.pixelmaster.exportEnqueue(jobs);
      setTasks(snap.items);
      setExporting(snap.activeCount > 0);
      setExportProgress(`已加入后台导出队列 (${jobs.length} 张)`);
      showToast?.(`已加入后台导出队列 (${jobs.length} 张)，可继续修图`);
    } catch (err) {
      const message = `提交导出任务失败: ${String(err)}`;
      setExportProgress(message);
      setErrorMsg(message);
    }
  };

  const handleCancelExportTask = (id: string) => {
    void window.pixelmaster.exportCancel(id).catch((err) => setErrorMsg(String(err)));
  };

  const handleCancelAllExports = () => {
    void window.pixelmaster.exportCancelAll().catch((err) => setErrorMsg(String(err)));
  };

  const handleClearFinishedExports = () => {
    void window.pixelmaster.exportClearFinished().catch((err) => setErrorMsg(String(err)));
  };

  return {
    handleRunAiAnalysis,
    handleSelectBuiltinProfile,
    handleSelectDcpProfile,
    handleProfileAmountChange,
    handleImportDcpFiles,
    handleAddDcpDir,
    handleRemoveDcpDir,
    handleExport,
    handleCancelExportTask,
    handleCancelAllExports,
    handleClearFinishedExports,
  };
}
