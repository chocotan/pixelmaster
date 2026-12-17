import { useCallback, useRef, useState } from 'react';
import type { UseManualToolsOptions } from '../../hooks/useManualTools';
import { nativeClient, type RepairStrokePayload } from '../../services/nativeClient';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../../store/editorStore';
import { recordManualStep, type ManualCommands } from '../manual/useManualCommands';

export interface RepairStatus {
  active: boolean;
  count: number;
  canUndo: boolean;
  canRedo: boolean;
  undoDepth?: number;
  redoDepth?: number;
}

export function useRepairTools(
  { photoEpoch, compareModeRef, invalidateRecipeCaches, stepRepairHistoryRef, scheduleRender }: UseManualToolsOptions,
  { enqueueManualSync, persistManualToolState, sourceChangingRef }: ManualCommands,
) {
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const [pendingRepairStroke, setPendingRepairStroke] = useState<RepairStrokePayload | null>(null);
  const pendingRepairSeqRef = useRef(0);

  const resetRepair = useCallback(() => {
    pendingRepairSeqRef.current += 1;
    setPendingRepairStroke(null);
    editorActions.setRepairStatus({
      active: false, count: 0, canUndo: false, canRedo: false, undoDepth: 0, redoDepth: 0,
    });
  }, []);

  const refreshRepairStatus = useCallback(() => {
    const epoch = photoEpoch.current;
    void nativeClient
      .repair({ action: 'status' })
      .then((st) => {
        if (epoch !== photoEpoch.current) return;
        editorActions.setRepairStatus({
          active: st.active,
          count: st.count,
          canUndo: st.canUndo,
          canRedo: st.canRedo,
          undoDepth: st.undoDepth ?? st.count,
          redoDepth: st.redoDepth ?? (st.canRedo ? 1 : 0),
        });
      })
      .catch(() => {});
  }, [photoEpoch]);

  const runAiRemoveCmd = useCallback(
    async (cmd: Record<string, unknown>): Promise<Record<string, unknown> | null> => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return null;
      const epoch = photoEpoch.current;
      const isMutating =
        cmd.action === 'eraseObject' ||
        cmd.action === 'erasePassersby' ||
        cmd.action === 'eraseBackStroke';
      if (!isMutating) {
        try {
          const parsed = await nativeClient.aiRemove(cmd);
          if (epoch !== photoEpoch.current) return null;
          return parsed;
        } catch (err) {
          const msg = String(err);
          if (epoch === photoEpoch.current && !msg.includes('SDK operation cancelled')) {
            editorActions.setErrorMsg(msg);
          }
          return null;
        }
      }
      return (await enqueueManualSync(async () => {
        const beforeRepair = selectActivePhoto(editorStore.getState())?.manualRepair ?? null;
        const parsed = await nativeClient.aiRemove(cmd);
        if (epoch !== photoEpoch.current) return null;
        if (
          cmd.action === 'eraseObject' ||
          cmd.action === 'erasePassersby' ||
          (cmd.action === 'eraseBackStroke' && parsed.modified)
        ) {
          editorActions.setRepairStatus({
            active: Boolean(parsed.active),
            count: Number(parsed.count ?? 0),
            canUndo: Boolean(parsed.canUndo),
            canRedo: Boolean(parsed.canRedo),
            undoDepth: typeof parsed.undoDepth === 'number' ? parsed.undoDepth : Number(parsed.count ?? 0),
            redoDepth: typeof parsed.redoDepth === 'number' ? parsed.redoDepth : (parsed.canRedo ? 1 : 0),
          });
          const afterRepair = await persistManualToolState(epoch, 'repair');
          if (epoch !== photoEpoch.current) return null;
          const label =
            cmd.action === 'erasePassersby'
              ? 'AI 去路人'
              : cmd.action === 'eraseBackStroke'
                ? 'AI 局部恢复'
                : 'AI 去杂物';
          recordManualStep('repair', label, {
            before: { manualRepair: beforeRepair },
            after: { manualRepair: afterRepair ?? null },
          });
          const latest = editorStore.getState();
          if (epoch !== photoEpoch.current || !latest.params) return null;
          invalidateRecipeCaches(false);
          void scheduleRender(
            latest.params,
            latest.curves,
            compareModeRef.current,
            latest.localCurves,
            true,
          );
        }
        return parsed;
      }).catch(() => null)) ?? null;
    },
    [photoEpoch, sourceChangingRef, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

  const handleRepairStroke = useCallback(
    (stroke: RepairStrokePayload) => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return false;
      const curParams = s.params;
      const activePhoto = selectActivePhoto(s);
      const epoch = photoEpoch.current;
      const reqId = ++pendingRepairSeqRef.current;
      setPendingRepairStroke(stroke);
      void enqueueManualSync(async () => {
        try {
          const beforeRepair = selectActivePhoto(editorStore.getState())?.manualRepair ?? null;
          const st = await nativeClient.repair({ action: 'addStroke', stroke, crop: curParams.crop });
          if (epoch !== photoEpoch.current) return;
          editorActions.setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
            undoDepth: st.undoDepth ?? st.count,
            redoDepth: st.redoDepth ?? (st.canRedo ? 1 : 0),
          });
          invalidateRecipeCaches(false);
          const latestBeforePersist = editorStore.getState();
          if (epoch === photoEpoch.current && latestBeforePersist.params) {
            if (compareModeRef.current === 'before') {
              if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
            } else {
              void scheduleRender(
                latestBeforePersist.params,
                latestBeforePersist.curves,
                compareModeRef.current,
                latestBeforePersist.localCurves,
                true,
                () => {
                  if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
                },
              );
            }
          }
          const afterRepair = await persistManualToolState(epoch, 'repair');
          if (epoch !== photoEpoch.current) return;
          if (activePhoto) {
            const label =
              stroke.mode === 'stamp'
                ? '仿制图章'
                : stroke.mode === 'patch'
                  ? '修补画笔'
                  : '智能消除笔';
            recordManualStep('repair', label, {
              before: { manualRepair: beforeRepair },
              after: { manualRepair: afterRepair ?? null },
            });
          }
        } catch (err) {
          if (pendingRepairSeqRef.current === reqId) setPendingRepairStroke(null);
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
          throw err;
        }
      }).catch(() => {});
      return true;
    },
    [photoEpoch, sourceChangingRef, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

  const handleRepairAction = useCallback(
    (action: 'undo' | 'redo' | 'clear') => {
      const s = editorStore.getState();
      const activePhoto = selectActivePhoto(s);
      if (!s.params || !activePhoto || sourceChangingRef.current) return;
      if (action === 'undo' || action === 'redo') {
        const hist = s.historyByPhoto[activePhoto.path];
        const targetSnap =
          action === 'undo'
            ? hist && hist.cursor > 0
              ? hist.steps[hist.cursor]
              : undefined
            : hist && hist.cursor + 1 < hist.steps.length
              ? hist.steps[hist.cursor + 1]
              : undefined;
        if (targetSnap?.kind === 'repair' && stepRepairHistoryRef?.current) {
          pendingRepairSeqRef.current += 1;
          setPendingRepairStroke(null);
          invalidateRecipeCaches(false);
          stepRepairHistoryRef.current(action);
          return;
        }
      }
      const curParams = s.params;
      const epoch = photoEpoch.current;
      pendingRepairSeqRef.current += 1;
      setPendingRepairStroke(null);
      void enqueueManualSync(async () => {
        try {
          const beforeRepair = selectActivePhoto(editorStore.getState())?.manualRepair ?? null;
          const st = await nativeClient.repair({ action });
          if (epoch !== photoEpoch.current) return;
          editorActions.setRepairStatus({
            active: st.active,
            count: st.count,
            canUndo: st.canUndo,
            canRedo: st.canRedo,
            undoDepth: st.undoDepth ?? st.count,
            redoDepth: st.redoDepth ?? (st.canRedo ? 1 : 0),
          });
          const afterRepair = await persistManualToolState(epoch, 'repair');
          if (epoch !== photoEpoch.current) return;
          if (action === 'clear' && beforeRepair !== (afterRepair ?? null)) {
            recordManualStep('repair', '清空修复', {
              before: { manualRepair: beforeRepair },
              after: { manualRepair: afterRepair ?? null },
            });
          }
          invalidateRecipeCaches(false);
          const latest = editorStore.getState();
          if (latest.params) {
            void scheduleRender(
              latest.params,
              latest.curves,
              compareModeRef.current,
              latest.localCurves,
              true,
            );
          }
        } catch (err) {
          if (epoch === photoEpoch.current) editorActions.setErrorMsg(String(err));
          throw err;
        }
      }).catch(() => {});
    },
    [photoEpoch, sourceChangingRef, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender, stepRepairHistoryRef],
  );

  const handleRemoveClick = useCallback(
    async (nx: number, ny: number) => {
      const s = editorStore.getState();
      if (!s.params || !selectActivePhoto(s) || sourceChangingRef.current) return;
      const epoch = photoEpoch.current;
      await enqueueManualSync(async () => {
        const beforeRepair = selectActivePhoto(editorStore.getState())?.manualRepair ?? null;
        const op = {
          kind: 'spotHeal',
          source: [nx, ny],
          radius: Math.max(0.005, s.editorUi.repairSize / 1400),
        };
        await window.pixelmaster.applyRemove(JSON.stringify(op));
        if (epoch !== photoEpoch.current) return;
        const afterRepair = await persistManualToolState(epoch, 'repair');
        if (epoch !== photoEpoch.current) return;
        if (beforeRepair !== (afterRepair ?? null)) {
          recordManualStep('repair', '污点修复', {
            before: { manualRepair: beforeRepair },
            after: { manualRepair: afterRepair ?? null },
          });
        }
        invalidateRecipeCaches(false);
        const latest = editorStore.getState();
        void scheduleRender(s.params!, latest.curves, compareModeRef.current);
      }).catch(() => {});
    },
    [photoEpoch, sourceChangingRef, compareModeRef, enqueueManualSync, invalidateRecipeCaches, persistManualToolState, scheduleRender],
  );

  return {
    resetRepair,
    refreshRepairStatus,
    repairStatus,
    setRepairStatus: editorActions.setRepairStatus,
    pendingRepairStroke,
    runAiRemoveCmd,
    handleRepairStroke,
    handleRepairAction,
    handleRemoveClick,
  };
}
