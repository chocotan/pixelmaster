import { isInteractionActive } from '../state/interactionTrace';
import { isSdkCancellationError } from '../state/renderHelpers';
import { useEffect } from 'react';

const startedFaceThumbKeys = new WeakMap<object, string>();
import type {
  AdjustParams,
  CurveBank,
  LoadedPhotoInfo,
  RenderFrame,
} from '../types/editor';
import { usePhotoExport, type PhotoExportOptions } from '../features/export/usePhotoExport';
import { clearDcpTimer } from '../features/history/nativeReplay';
import type { useManualTools } from './useManualTools';
import type { OriginalHist } from './useRenderPipeline';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../store/editorStore';

export interface UseCameraProfilesAndExportOptions extends PhotoExportOptions {
  dcpProfilePathRef: React.MutableRefObject<string | null>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef: React.MutableRefObject<import('../state/customMasks').CustomMaskUiState>;
  afterFrame: RenderFrame | null;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  invalidateRecipeCaches: () => void;
  compareMode: 'none' | 'before' | 'split';
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  dcpAmountTimer: React.MutableRefObject<number | null>;
  runAiRef: React.MutableRefObject<(() => Promise<void>) | null>;
  runPhotoEdit: ReturnType<typeof useManualTools>['runPhotoEdit'];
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
}

export type UseCameraProfilesAndExportInput = Omit<
  UseCameraProfilesAndExportOptions,
  'dcpProfilePathRef' | 'localCurvesRef' | 'customMaskUiRef'
> &
  Partial<Pick<UseCameraProfilesAndExportOptions, 'dcpProfilePathRef' | 'localCurvesRef' | 'customMaskUiRef'>>;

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
  runPhotoEdit,
  enqueueWriteBarrier,
  setDcpProfilePath,
  setOriginalHist,
  refreshDcpProfiles,
  commitState,
  scheduleRender,
  showToast,
}: UseCameraProfilesAndExportInput) {
  const activePhoto = useEditorStore(selectActivePhoto);
  const activeMeta = useEditorStore((s) => s.activeMeta);
  const aiSummary = useEditorStore((s) => s.aiSummary);
  const aiBusy = useEditorStore((s) => s.aiBusy);
  const photoLoading = useEditorStore((s) => s.photoLoading);
  const rendering = useEditorStore((s) => s.rendering);
  const faceThumbnails = useEditorStore((s) => s.faceThumbnails);
  const {
    setParams,
    setAiBusy,
    setAiSummary,
    setFaceThumbnails,
    setDcpBusy,
    setOverlayFrame,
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
        void scheduleRender(liveParams,current.curves,compareModeRef.current,localCurvesRef?.current ?? current.localCurves,!isInteractionActive());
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

  const selectProfile = async (path: string | null, profileId: number) => {
    if (nativeReadyEpoch.current !== photoEpoch.current) return;
    clearDcpTimer(dcpAmountTimer);
    await runPhotoEdit(async (isCurrent) => {
      const s = editorStore.getState();
      if (!s.params) return;
      setDcpBusy(true);
      try {
        if (path || s.dcpProfilePath) {
          await window.pixelmaster.setDcpProfile(path, path ? s.params.profileAmount ?? 100 : 100);
          if (!isCurrent()) return;
          if (path && window.pixelmaster.getDcpProfileEvidence) {
            const evidence = await window.pixelmaster.getDcpProfileEvidence(path);
            if (!isCurrent()) return;
            editorActions.setDcpEvidence(path, evidence);
          }
          setDcpProfilePath(path);
        }
        const latest = editorStore.getState();
        if (latest.params) commitState({ ...latest.params, profileId }, latest.curves, true, path ? 'dcpProfile' : 'profileId');
      } finally {
        if (isCurrent()) setDcpBusy(false);
      }
    });
  };

  const handleSelectBuiltinProfile = (id: number) => selectProfile(null, id);
  const handleSelectDcpProfile = (path: string) => selectProfile(path, 0);

  const handleProfileAmountChange = (amount: number, commit: boolean) => {
    const { params, curves, dcpProfilePath } = editorStore.getState();
    if (!params || nativeReadyEpoch.current !== photoEpoch.current) return;
    const nextParams = { ...params, profileAmount: amount };
    if (!dcpProfilePath) {
      commitState(nextParams, curves, commit, 'profileAmount');
      return;
    }
    setParams(nextParams);
    setOverlayFrame(null);
    setOriginalHist(null);
    clearDcpTimer(dcpAmountTimer);
    const epoch = photoEpoch.current;
    const applyAmount = () => {
      if (epoch !== photoEpoch.current) return;
      dcpAmountTimer.current = null;
      void runPhotoEdit(async (isCurrent) => {
        if (editorStore.getState().dcpProfilePath !== dcpProfilePath) return;
        await window.pixelmaster.setDcpProfile(dcpProfilePath, amount);
        if (!isCurrent()) return;
        if (window.pixelmaster.getDcpProfileEvidence) {
          const evidence = await window.pixelmaster.getDcpProfileEvidence(dcpProfilePath);
          if (!isCurrent()) return;
          editorActions.setDcpEvidence(dcpProfilePath, evidence);
        }
        const latest = editorStore.getState();
        if (latest.params?.profileAmount !== amount || latest.dcpProfilePath !== dcpProfilePath) return;
        invalidateRecipeCaches();
        if (commit) commitState(latest.params, latest.curves, true, 'profileAmount');
        else scheduleRender(latest.params, latest.curves, compareMode, latest.localCurves, false);
      });
    };
    if (commit) applyAmount();
    else dcpAmountTimer.current = window.setTimeout(applyAmount, 120);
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

  const exportActions = usePhotoExport({
    photoEpoch,
    nativeReadyEpoch,
    dcpProfilePathRef,
    localCurvesRef,
    customMaskUiRef,
    enqueueWriteBarrier,
    showToast,
  });

  return {
    handleRunAiAnalysis,
    handleSelectBuiltinProfile,
    handleSelectDcpProfile,
    handleProfileAmountChange,
    handleImportDcpFiles,
    handleAddDcpDir,
    handleRemoveDcpDir,
    ...exportActions,
  };
}
