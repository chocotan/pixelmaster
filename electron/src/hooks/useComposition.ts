import { useCallback, useEffect, useRef } from 'react';
import type {
  AdjustParams,
  CanvasToolMode,
  CropSettings,
  CurveBank,
  InspectorTab,
  LoadedPhotoInfo,
  PhotoRecord,
  WorkspaceMode,
} from '../types/editor';
import { constrainCrop } from '../state/cropMath';
import {
  serializeCustomMaskDocumentForCrop,
  type CustomMaskUiState,
} from '../state/customMasks';
import { toPreviewParams } from '../state/renderHelpers';
import type { TuringUiState } from '../state/turingUiState';

export interface UseCompositionOptions {
  view: 'home' | 'workspace';
  workspaceMode: WorkspaceMode;
  activePhoto: PhotoRecord | null;
  tabRef: React.MutableRefObject<InspectorTab>;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  curvesRef: React.MutableRefObject<CurveBank>;
  activeMetaRef: React.MutableRefObject<LoadedPhotoInfo | null>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef: React.MutableRefObject<CustomMaskUiState>;
  photoEpoch: React.MutableRefObject<number>;
  setTab: React.Dispatch<React.SetStateAction<InspectorTab>>;
  setParams: React.Dispatch<React.SetStateAction<AdjustParams | null>>;
  setCanvasTool: React.Dispatch<React.SetStateAction<CanvasToolMode>>;
  setErrorMsg: React.Dispatch<React.SetStateAction<string | null>>;
  updateTuringUi: (patch: Partial<TuringUiState>) => void;
  clearRegionTiles: () => void;
  handleAiCreativeClearSelection: () => void;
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
  showToast: (msg: string) => void;
}

export function useComposition({
  view,
  workspaceMode,
  activePhoto,
  tabRef,
  paramsRef,
  curvesRef,
  activeMetaRef,
  compareModeRef,
  localCurvesRef,
  customMaskUiRef,
  photoEpoch,
  setTab,
  setParams,
  setCanvasTool,
  setErrorMsg,
  updateTuringUi,
  clearRegionTiles,
  handleAiCreativeClearSelection,
  commitState,
  scheduleRender,
  showToast,
}: UseCompositionOptions) {
  const prevNonCropTabRef = useRef<InspectorTab>('adjust');
  const cropSnapshotRef = useRef<{
    crop: CropSettings;
    keystoneV: number;
    keystoneH: number;
    distortion: number;
  } | null>(null);

  const handleTabChange = useCallback(
    (nextTab: InspectorTab) => {
      const prevTab = tabRef.current;
      if (prevTab === nextTab) return;

      if (nextTab === 'crop') {
        prevNonCropTabRef.current = prevTab;
        const curParams = paramsRef.current;
        if (curParams) {
          cropSnapshotRef.current = {
            crop: {
              ...curParams.crop,
              rect: { ...curParams.crop.rect },
              aspect: { ...curParams.crop.aspect },
            },
            keystoneV: curParams.keystoneV,
            keystoneH: curParams.keystoneH,
            distortion: curParams.distortion,
          };
        }
        setCanvasTool('none');
        updateTuringUi({ cropStraightenTool: false });
      }

      if (nextTab === 'aiCreative') {
        setCanvasTool('none');
      }

      if (prevTab === 'aiCreative') {
        handleAiCreativeClearSelection();
      }

      tabRef.current = nextTab;
      setTab(nextTab);

      const curParams = paramsRef.current;
      if (!curParams) return;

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
    [
      tabRef,
      paramsRef,
      curvesRef,
      activeMetaRef,
      compareModeRef,
      localCurvesRef,
      customMaskUiRef,
      setTab,
      setParams,
      setCanvasTool,
      clearRegionTiles,
      handleAiCreativeClearSelection,
      scheduleRender,
      updateTuringUi,
    ],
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
  }, [commitState, paramsRef, curvesRef]);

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
  }, [
    tabRef,
    paramsRef,
    curvesRef,
    compareModeRef,
    localCurvesRef,
    setTab,
    setParams,
    clearRegionTiles,
    scheduleRender,
    updateTuringUi,
  ]);

  const handleConfirmComposition = useCallback(() => {
    const targetTab = prevNonCropTabRef.current === 'crop' ? 'adjust' : prevNonCropTabRef.current;
    handleTabChange(targetTab);
  }, [handleTabChange]);

  const handleAutoStraighten = useCallback(async () => {
    const curParams = paramsRef.current;
    const meta = activeMetaRef.current;
    if (!curParams) return;
    const epoch = photoEpoch.current;
    try {
      const neutral = toPreviewParams(curParams, true);
      const angle = await window.pixelmaster.autoStraighten(JSON.stringify(neutral));
      if (epoch !== photoEpoch.current) return;
      const nextCrop = meta
        ? constrainCrop(
            { ...curParams.crop, straighten: Math.round(angle * 10) / 10 },
            meta.width,
            meta.height,
          )
        : { ...curParams.crop, straighten: Math.round(angle * 10) / 10 };
      commitState({ ...curParams, crop: nextCrop }, curvesRef.current, true, 'autoStraighten');
    } catch (err) {
      if (epoch === photoEpoch.current) setErrorMsg(String(err));
    }
  }, [paramsRef, curvesRef, activeMetaRef, photoEpoch, commitState, setErrorMsg]);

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
    [paramsRef, curvesRef, activeMetaRef, photoEpoch, commitState, showToast, setErrorMsg],
  );

  // Composition keyboard shortcuts: C toggles composition, Enter confirms, Escape cancels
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
  }, [
    view,
    workspaceMode,
    activePhoto,
    tabRef,
    handleTabChange,
    handleConfirmComposition,
    handleCancelComposition,
  ]);

  return {
    handleTabChange,
    handleResetComposition,
    handleCancelComposition,
    handleConfirmComposition,
    handleAutoStraighten,
    handleAutoPerspective,
  };
}
