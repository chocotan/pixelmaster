import { useCallback, useEffect, useRef } from 'react';
import type { AdjustParams, CropSettings, CurveBank, InspectorTab } from '../types/editor';
import { constrainCrop } from '../state/cropMath';
import { serializeCustomMaskDocumentForCrop } from '../state/customMasks';
import { isDefaultUncroppedRect, toPreviewParams } from '../state/renderHelpers';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';

export interface UseCompositionOptions {
  photoEpoch: React.MutableRefObject<number>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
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
  photoEpoch,
  compareModeRef,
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
      const s = editorStore.getState();
      const prevTab = s.tab;
      if (prevTab === nextTab) return;

      if (nextTab === 'crop') {
        prevNonCropTabRef.current = prevTab;
        if (s.params) {
          cropSnapshotRef.current = {
            crop: {
              ...s.params.crop,
              rect: { ...s.params.crop.rect },
              aspect: { ...s.params.crop.aspect },
            },
            keystoneV: s.params.keystoneV,
            keystoneH: s.params.keystoneH,
            distortion: s.params.distortion,
          };
        }
        editorActions.setCanvasTool('none');
        editorActions.updateEditorUi({ cropStraightenTool: false });
      }

      if (nextTab === 'aiCreative') {
        editorActions.setCanvasTool('none');
      }

      if (prevTab === 'aiCreative') {
        handleAiCreativeClearSelection();
      }

      editorActions.setTab(nextTab);

      const curParams = s.params;
      if (!curParams) return;

      if (prevTab === 'crop' && nextTab !== 'crop') {
        editorActions.updateEditorUi({ cropStraightenTool: false });
        const meta = s.activeMeta;
        const safeCrop = meta
          ? constrainCrop(curParams.crop, meta.width, meta.height)
          : curParams.crop;
        const finalParams = { ...curParams, crop: safeCrop };
        editorActions.setParams(finalParams);
        clearRegionTiles();
        if (s.customMaskUi.active.some(Boolean)) {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            s.customMaskUi.document,
            finalParams.crop,
          );
          void window.pixelmaster.applyCustomMasks(docJson, cropJson).finally(() => {
            const latest = editorStore.getState();
            void scheduleRender(
              finalParams,
              latest.curves,
              compareModeRef.current,
              latest.localCurves,
              true,
            );
          });
        } else {
          void scheduleRender(
            finalParams,
            s.curves,
            compareModeRef.current,
            s.localCurves,
            true,
          );
        }
      } else if (nextTab === 'crop') {
        clearRegionTiles();
        // If the photo is already uncropped (rect={0,0,1,1} & straighten=0),
        // the current `afterFrame` already matches the crop-editing view — skip redundant AI re-render!
        if (!isDefaultUncroppedRect(curParams.crop)) {
          void scheduleRender(
            curParams,
            s.curves,
            compareModeRef.current,
            s.localCurves,
            true,
          );
        }
      }
    },
    [compareModeRef, clearRegionTiles, handleAiCreativeClearSelection, scheduleRender],
  );

  const handleResetComposition = useCallback(() => {
    const s = editorStore.getState();
    if (!s.params) return;
    commitState(
      {
        ...s.params,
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
      s.curves,
      true,
      'resetComposition',
    );
  }, [commitState]);

  const handleCancelComposition = useCallback(() => {
    const s = editorStore.getState();
    const snap = cropSnapshotRef.current;
    const targetTab = prevNonCropTabRef.current === 'crop' ? 'adjust' : prevNonCropTabRef.current;
    editorActions.updateEditorUi({ cropStraightenTool: false });
    editorActions.setTab(targetTab);
    if (s.params && snap) {
      const restored: AdjustParams = {
        ...s.params,
        crop: snap.crop,
        keystoneV: snap.keystoneV,
        keystoneH: snap.keystoneH,
        distortion: snap.distortion,
      };
      editorActions.setParams(restored);
      clearRegionTiles();
      void scheduleRender(
        restored,
        s.curves,
        compareModeRef.current,
        s.localCurves,
        true,
      );
    }
  }, [compareModeRef, clearRegionTiles, scheduleRender]);

  const handleConfirmComposition = useCallback(() => {
    const targetTab = prevNonCropTabRef.current === 'crop' ? 'adjust' : prevNonCropTabRef.current;
    handleTabChange(targetTab);
  }, [handleTabChange]);

  const handleAutoStraighten = useCallback(async () => {
    const s = editorStore.getState();
    if (!s.params) return;
    const curParams = s.params;
    const meta = s.activeMeta;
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
      commitState(
        { ...curParams, crop: nextCrop },
        editorStore.getState().curves,
        true,
        'autoStraighten',
      );
    } catch (err) {
      if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
    }
  }, [photoEpoch, commitState]);

  const handleAutoPerspective = useCallback(
    async (mode: 'auto' | 'vertical' | 'horizontal') => {
      const s = editorStore.getState();
      if (!s.params) return;
      const curParams = s.params;
      const meta = s.activeMeta;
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
          editorStore.getState().curves,
          true,
          'autoPerspective',
        );
        showToast(
          `透视校正完成：水平 ${res.straighten.toFixed(1)}° · 竖向 ${res.keystoneV.toFixed(0)} · 横向 ${res.keystoneH.toFixed(0)}`,
        );
      } catch (err) {
        if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
      }
    },
    [photoEpoch, commitState, showToast],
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
      const s = editorStore.getState();
      if (s.view !== 'workspace' || s.workspaceMode !== 'retouch' || !selectActivePhoto(s)) return;
      if (!e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'c' || e.key === 'C')) {
        e.preventDefault();
        if (s.tab === 'crop') handleConfirmComposition();
        else handleTabChange('crop');
      } else if (s.tab === 'crop' && e.key === 'Enter') {
        e.preventDefault();
        handleConfirmComposition();
      } else if (s.tab === 'crop' && e.key === 'Escape') {
        e.preventDefault();
        handleCancelComposition();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleTabChange, handleConfirmComposition, handleCancelComposition]);

  return {
    handleTabChange,
    handleResetComposition,
    handleCancelComposition,
    handleConfirmComposition,
    handleAutoStraighten,
    handleAutoPerspective,
  };
}
