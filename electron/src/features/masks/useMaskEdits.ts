import { useCallback, useRef } from 'react';
import type { UseLocalMasksOptions } from '../../hooks/useLocalMasks';
import { serializeCustomMaskDocumentForCrop, type CustomMaskUiState } from '../../state/customMasks';
import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import { commitPhotoEdit } from '../history/commitPhotoEdit';
import { photoEditSnapshot } from '../history/photoEditSnapshot';
import type { AdjustParams, CurveBank } from '../../types/editor';
import type { MaskState } from './maskCommands';

export interface MaskEdit extends Partial<MaskState> {
  historyLabel?: string;
  mergeField?: string;
  sync?: boolean;
  applyToEngine?: boolean;
  commit?: boolean;
}

export function useMaskEdits(
  {
    photoEpoch,
    compareModeRef,
    runPhotoEdit,
    hasPendingBarrier,
    scheduleRender,
  }: Pick<
    UseLocalMasksOptions,
    | 'photoEpoch'
    | 'compareModeRef'
    | 'runPhotoEdit'
    | 'hasPendingBarrier'
    | 'scheduleRender'
  >,
  refreshOverlay: (ui: CustomMaskUiState) => void,
) {
  const applySeq = useRef(0);

  const applyAndPublishDocument = useCallback(
    (
      photoPath: string,
      ui: CustomMaskUiState,
      params: AdjustParams,
      localCurves: Record<string, CurveBank>,
      commit: boolean,
      change: MaskEdit,
    ) => {
      const epoch = photoEpoch.current;
      const seq = ++applySeq.current;
      const runApply = async (isQueueCurrent?: () => boolean) => {
        const isCurrent = () =>
          epoch === photoEpoch.current &&
          seq === applySeq.current &&
          editorStore.getState().customMaskUi.document === ui.document &&
          (isQueueCurrent ? isQueueCurrent() : selectActivePhoto(editorStore.getState())?.path === photoPath);
        try {
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(ui.document, params.crop);
          await window.pixelmaster.applyCustomMasks(docJson, cropJson);
          if (!isCurrent()) return;
          if (commit) {
            commitPhotoEdit(photoPath, { customMasks: ui, params, localCurves }, {
              label: change.historyLabel,
              field: change.mergeField,
              sync: (change.sync ?? Boolean(change.historyLabel)) && 'localMasks',
            });
          }
          const live = editorStore.getState();
          if (isCurrent() && live.params) {
            scheduleRender(live.params, live.curves, compareModeRef.current, live.localCurves, commit);
          }
        } catch (err) {
          if (isCurrent()) {
            // Never publish a failed native mask write as committed; restore the last committed record.
            const live = editorStore.getState();
            const committedPhoto = live.photos.find((p) => p.path === photoPath);
            if (committedPhoto && commit) {
              const prevCommitted = photoEditSnapshot(committedPhoto);
              editorActions.setCustomMaskUi(prevCommitted.customMasks);
              editorActions.setParams(prevCommitted.params);
              editorActions.setLocalCurves(prevCommitted.localCurves);
            }
            editorActions.setErrorMsg(String(err));
          }
        }
      };

      if (runPhotoEdit) {
        void runPhotoEdit((isQueueCurrent) => runApply(isQueueCurrent));
      } else {
        void runApply();
      }
    },
    [compareModeRef, photoEpoch, runPhotoEdit, scheduleRender],
  );

  return useCallback((change: MaskEdit) => {
    const s = editorStore.getState();
    const photo = selectActivePhoto(s);
    const prev = s.customMaskUi;
    const { ui = prev, params = s.params, localCurves = s.localCurves, commit = true } = change;
    const apply = change.applyToEngine ?? ui.document !== prev.document;
    if (ui !== prev) editorActions.setCustomMaskUi(ui);
    if (change.params) editorActions.setParams(params);
    if (change.localCurves) editorActions.setLocalCurves(localCurves);

    if (photo && params) {
      if (apply) {
        applyAndPublishDocument(photo.path, ui, params, localCurves, commit, change);
      } else {
        if (commit) {
          const publish = () => {
            commitPhotoEdit(photo.path, { customMasks: ui, params, localCurves }, {
              label: change.historyLabel,
              field: change.mergeField,
              sync: (change.sync ?? Boolean(change.historyLabel)) && 'localMasks',
            });
          };
          if (hasPendingBarrier?.() && runPhotoEdit) {
            void runPhotoEdit(async (isCurrent) => {
              if (!isCurrent()) return;
              publish();
            });
          } else {
            publish();
          }
        }
        if (change.params || change.localCurves) {
          scheduleRender(params, s.curves, compareModeRef.current, localCurves, commit);
        }
      }
    }
    if (apply || ui.overlay !== prev.overlay || ui.areaScope !== prev.areaScope ||
        ui.selectedSlot !== prev.selectedSlot || ui.otherTarget !== prev.otherTarget ||
        ui.personSlot !== prev.personSlot || ui.semanticId !== prev.semanticId) {
      refreshOverlay(ui);
    }
  }, [
    applyAndPublishDocument,
    compareModeRef,
    hasPendingBarrier,
    refreshOverlay,
    runPhotoEdit,
    scheduleRender,
  ]);
}
