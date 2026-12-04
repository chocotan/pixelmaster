import { useEffect } from 'react';
import type {
  AdjustParams,
  AiAnalysisSummary,
  CurveBank,
  ExportTaskRecord,
  LoadedPhotoInfo,
  PhotoRecord,
  RenderFrame,
} from '../types/editor';
import {
  createDefaultCustomMaskUiState,
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from '../state/customMasks';
import { pathStem } from '../utils/platform';
import type { OriginalHist } from './useRenderPipeline';

export interface UseCameraProfilesAndExportOptions {
  activePhoto: PhotoRecord | null;
  activeIndex: number;
  activeMeta: LoadedPhotoInfo | null;
  photos: PhotoRecord[];
  params: AdjustParams | null;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  afterFrame: RenderFrame | null;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  dcpProfilePath: string | null;
  compareMode: 'none' | 'before' | 'split';
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  wantedBeforeKey: React.MutableRefObject<string | null>;
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef: React.MutableRefObject<CustomMaskUiState>;
  runAiRef: React.MutableRefObject<(() => Promise<void>) | null>;
  renderQueue: { clear: () => void };
  comparisonFrames: { clear: () => void };
  setParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setPhotos: React.Dispatch<React.SetStateAction<PhotoRecord[]>>;
  setAiBusy: React.Dispatch<React.SetStateAction<boolean>>;
  setAiSummary: React.Dispatch<React.SetStateAction<AiAnalysisSummary | null>>;
  setFaceThumbnails: React.Dispatch<React.SetStateAction<Record<number, string>>>;
  setDcpBusy: React.Dispatch<React.SetStateAction<boolean>>;
  setDcpProfilePath: (path: string | null) => void;
  setOverlayFrame: React.Dispatch<
    React.SetStateAction<{ width: number; height: number; rgba: Uint8Array } | null>
  >;
  setOriginalHist: React.Dispatch<React.SetStateAction<OriginalHist | null>>;
  setExporting: React.Dispatch<React.SetStateAction<boolean>>;
  setExportProgress: React.Dispatch<React.SetStateAction<string>>;
  setTasks: React.Dispatch<React.SetStateAction<ExportTaskRecord[]>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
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
}

export function useCameraProfilesAndExport({
  activePhoto,
  activeIndex,
  activeMeta,
  photos,
  params,
  curves,
  localCurves,
  afterFrame,
  aiSummary,
  aiBusy,
  faceThumbnails,
  dcpProfilePath,
  compareMode,
  compareModeRef,
  photoEpoch,
  nativeReadyEpoch,
  wantedBeforeKey,
  dcpProfilePathRef,
  dcpAmountTimer,
  localCurvesRef,
  customMaskUiRef,
  runAiRef,
  renderQueue,
  comparisonFrames,
  setParams,
  setPhotos,
  setAiBusy,
  setAiSummary,
  setFaceThumbnails,
  setDcpBusy,
  setDcpProfilePath,
  setOverlayFrame,
  setOriginalHist,
  setExporting,
  setExportProgress,
  setTasks,
  setErrorMsg,
  refreshDcpProfiles,
  commitState,
  scheduleRender,
}: UseCameraProfilesAndExportOptions) {
  const handleRunAiAnalysis = async () => {
    if (!activePhoto || aiBusy) return;
    const epoch = photoEpoch.current;
    setAiBusy(true);
    setFaceThumbnails({});
    try {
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

  // Build cropped face thumbnails for detected person slots in local mask selector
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
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activePhoto, aiSummary, afterFrame, faceThumbnails, photoEpoch, setFaceThumbnails]);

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
          {
            id: taskId,
            fileName: `${stem}.${opts.format}`,
            status: 'running',
            detail: '正在渲染导出...',
          },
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
            .liquifyCommand(
              JSON.stringify({ action: 'importState', state: item.manualLiquify ?? null }),
            )
            .catch(() => {});
          await window.pixelmaster
            .repairCommand(
              JSON.stringify({ action: 'importState', state: item.manualRepair ?? null }),
            )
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
        setExportProgress(`完成 (${i + 1}/${targets.length}): ${detail}`);
      }
    } catch (err) {
      setExportProgress(`导出失败: ${String(err)}`);
    } finally {
      if (exportEpoch === photoEpoch.current) {
        try {
          if (opts.allPhotos && photos.length > 1) {
            await window.pixelmaster.loadPhoto(activePhoto.path);
            await window.pixelmaster.setDcpProfile(
              dcpProfilePathRef.current,
              params.profileAmount ?? 100,
            );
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

  return {
    handleRunAiAnalysis,
    handleSelectBuiltinProfile,
    handleSelectDcpProfile,
    handleProfileAmountChange,
    handleImportDcpFiles,
    handleAddDcpDir,
    handleRemoveDcpDir,
    handleExport,
  };
}
