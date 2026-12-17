import { useCallback, useRef } from 'react';
import type { AdjustParams, CurveBank } from '../../types/editor';
import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import { beginInteraction, currentTraceId, markInteraction } from '../../state/interactionTrace';
import { editorEventBus } from '../../state/eventBus';
import { serializeCustomMaskDocumentForCrop } from '../../state/customMasks';
import { commitPhotoEdit } from './commitPhotoEdit';
import { photoEditSnapshot } from './photoEditSnapshot';

interface CommitOptions {
  photoEpoch: React.MutableRefObject<number>;
  recipeRevisionRef: React.MutableRefObject<number>;
  compareMode: 'none' | 'before' | 'split';
  runPhotoEdit?: (work: (isCurrent: () => boolean) => Promise<void>) => Promise<void>;
  hasPendingBarrier?: () => boolean;
  scheduleRender: (
    params: AdjustParams, curves: CurveBank, mode: 'none' | 'before' | 'split',
    localCurves: Record<string, CurveBank>, settled: boolean,
  ) => void;
}

export function useCommitState({
  photoEpoch,
  recipeRevisionRef,
  compareMode,
  runPhotoEdit,
  hasPendingBarrier,
  scheduleRender,
}: CommitOptions) {
  const commitStateRevision = useRef(0);
  return useCallback((nextParams: AdjustParams, nextCurves: CurveBank, commit: boolean, field?: string) => {
    const commitRevision = ++commitStateRevision.current;
    const recipeRevision = recipeRevisionRef.current;
    const s = editorStore.getState();
    const activePhoto = selectActivePhoto(s);
    const prev = s.params;
    const cropChanged = prev && nextParams.crop !== prev.crop;
    const cropOverlayOnly = s.tab === 'crop' && cropChanged &&
      prev.crop.quarterTurns === nextParams.crop.quarterTurns &&
      prev.crop.straighten === nextParams.crop.straighten &&
      prev.crop.flipH === nextParams.crop.flipH && prev.crop.flipV === nextParams.crop.flipV &&
      prev.keystoneV === nextParams.keystoneV && prev.keystoneH === nextParams.keystoneH &&
      prev.distortion === nextParams.distortion;
    if (currentTraceId() === undefined) beginInteraction('preset');
    markInteraction(currentTraceId(), { field });
    if (commit || cropOverlayOnly) editorActions.setParams(nextParams);
    if (commit || nextCurves !== s.curves) editorActions.setCurves(nextCurves);
    if (!activePhoto) return;

    const emitAndPublish = () => {
      const val = field ? nextParams[field as keyof AdjustParams] : undefined;
      editorEventBus.emit({
        type: 'param:committed', tab: s.tab, field: field ?? 'adjust',
        ...(typeof val === 'number' || typeof val === 'boolean' || typeof val === 'string' ? { value: val } : {}),
      });
      commitPhotoEdit(activePhoto.path, { params: nextParams, curves: nextCurves }, {
        label: field ?? '调整', field, sync: 'all',
      });
    };

    const needsMaskReapply = !cropOverlayOnly && Boolean(cropChanged && s.tab !== 'crop' && s.customMaskUi.active.some(Boolean));
    if (needsMaskReapply) {
      const epoch = photoEpoch.current;
      const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(s.customMaskUi.document, nextParams.crop);
      const runMaskApply = async (isQueueCurrent?: () => boolean) => {
        const isCurrent = () =>
          epoch === photoEpoch.current &&
          commitRevision === commitStateRevision.current &&
          recipeRevision === recipeRevisionRef.current &&
          (isQueueCurrent ? isQueueCurrent() : selectActivePhoto(editorStore.getState())?.path === activePhoto.path);
        try {
          await window.pixelmaster.applyCustomMasks(docJson, cropJson);
          if (!isCurrent()) return;
          if (commit) emitAndPublish();
          scheduleRender(nextParams, nextCurves, compareMode, editorStore.getState().localCurves, commit);
        } catch (err) {
          if (isCurrent()) {
            const committedPhoto = editorStore.getState().photos.find((p) => p.path === activePhoto.path);
            if (committedPhoto && commit) {
              const restored = photoEditSnapshot(committedPhoto);
              editorActions.setParams(restored.params);
              editorActions.setCurves(restored.curves);
            }
            editorActions.setErrorMsg(String(err));
          }
        }
      };
      if (runPhotoEdit) {
        void runPhotoEdit((isQueueCurrent) => runMaskApply(isQueueCurrent));
      } else {
        void runMaskApply();
      }
      return;
    }

    if (commit) {
      if (hasPendingBarrier?.() && runPhotoEdit) {
        void runPhotoEdit(async (isCurrent) => {
          if (!isCurrent()) return;
          emitAndPublish();
        });
      } else {
        emitAndPublish();
      }
    }
    if (cropOverlayOnly) return;
    scheduleRender(nextParams, nextCurves, compareMode, s.localCurves, commit);
  }, [compareMode, hasPendingBarrier, photoEpoch, recipeRevisionRef, runPhotoEdit, scheduleRender]);
}
