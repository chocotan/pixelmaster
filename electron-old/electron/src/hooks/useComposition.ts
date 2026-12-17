import { useCallback, useEffect, useRef } from 'react';
import type { AdjustParams, CanvasToolMode, CropSettings, CurveBank, InspectorTab } from '../types/editor';
import { constrainCrop } from '../state/cropMath';
import { isDefaultUncroppedRect, toPreviewParams } from '../state/renderHelpers';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';

export interface UseCompositionOptions {
  photoEpoch: React.MutableRefObject<number>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  onCanvasToolChange?: (tool: CanvasToolMode) => void;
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
  onCanvasToolChange,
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
        if (onCanvasToolChange) onCanvasToolChange('none');
        else editorActions.setCanvasTool('none');
        editorActions.updateEditorUi({ cropStraightenTool: false });
      }

      if (nextTab === 'aiCreative') {
        if (onCanvasToolChange) onCanvasToolChange('none');
        else editorActions.setCanvasTool('none');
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
        const snap = cropSnapshotRef.current;
        const changed = !snap ||
          JSON.stringify(snap.crop) !== JSON.stringify(finalParams.crop) ||
          snap.keystoneV !== finalParams.keystoneV ||
          snap.keystoneH !== finalParams.keystoneH ||
          snap.distortion !== finalParams.distortion;
        if (changed) {
          commitState(finalParams, s.curves, true, 'crop');
        } else {
          editorActions.setParams(finalParams);
          void scheduleRender(
            finalParams,
            s.curves,
            compareModeRef.current,
            s.localCurves,
            true,
          );
        }
      } else if (nextTab === 'crop') {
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
    [compareModeRef, commitState, handleAiCreativeClearSelection, onCanvasToolChange, scheduleRender],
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
      const changed =
        JSON.stringify(snap.crop) !== JSON.stringify(s.params.crop) ||
        snap.keystoneV !== s.params.keystoneV ||
        snap.keystoneH !== s.params.keystoneH ||
        snap.distortion !== s.params.distortion;
      const restored: AdjustParams = {
        ...s.params,
        crop: snap.crop,
        keystoneV: snap.keystoneV,
        keystoneH: snap.keystoneH,
        distortion: snap.distortion,
      };
      if (changed) {
        commitState(restored, s.curves, true, '取消构图修改');
      } else {
        editorActions.setParams(restored);
        void scheduleRender(
          restored,
          s.curves,
          compareModeRef.current,
          s.localCurves,
          true,
        );
      }
    }
  }, [compareModeRef, commitState, scheduleRender]);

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
      const rawAngle = await window.pixelmaster.autoStraighten(JSON.stringify(neutral));
      if (epoch !== photoEpoch.current) return;
      const flipSign = curParams.crop.flipH !== curParams.crop.flipV ? -1 : 1;
      const angle = Math.max(-45, Math.min(45, Math.round(rawAngle * flipSign * 10) / 10));
      const nextCrop = meta
        ? constrainCrop({ ...curParams.crop, straighten: angle }, meta.width, meta.height)
        : { ...curParams.crop, straighten: angle };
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
        const flipSign = curParams.crop.flipH !== curParams.crop.flipV ? -1 : 1;
        const nextStraighten = mode === 'auto'
          ? Math.max(-45, Math.min(45, Math.round(res.straighten * flipSign * 10) / 10))
          : curParams.crop.straighten;
        const nextKeystoneV = mode === 'horizontal' ? curParams.keystoneV : res.keystoneV;
        const nextKeystoneH = mode === 'vertical' ? curParams.keystoneH : res.keystoneH;
        const nextCrop = meta
          ? constrainCrop(
              { ...curParams.crop, straighten: nextStraighten },
              meta.width,
              meta.height,
            )
          : { ...curParams.crop, straighten: nextStraighten };
        commitState(
          {
            ...curParams,
            crop: nextCrop,
            keystoneV: nextKeystoneV,
            keystoneH: nextKeystoneH,
          },
          editorStore.getState().curves,
          true,
          'autoPerspective',
        );
        showToast(
          `透视校正完成：水平 ${nextStraighten.toFixed(1)}° · 竖向 ${nextKeystoneV.toFixed(0)} · 横向 ${nextKeystoneH.toFixed(0)}`,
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
      if (target) {
        if (target.isContentEditable || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT') return;
        if (target instanceof HTMLInputElement && !['range', 'checkbox', 'radio', 'button', 'submit', 'reset'].includes(target.type)) {
          return;
        }
      }
      const s = editorStore.getState();
      if (s.view !== 'workspace' || s.workspaceMode !== 'retouch' || s.syncOpen || s.exportOpen || !selectActivePhoto(s)) return;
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
