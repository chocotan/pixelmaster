import { useCallback, useRef } from 'react';
import { useLiquifySession } from '../features/liquify/useLiquifySession';
import { useManualCommands } from '../features/manual/useManualCommands';
import { useRepairTools } from '../features/repair/useRepairTools';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';
import type { AdjustParams, CanvasToolMode, CurveBank } from '../types/editor';

export type { LiquifyAction, LiquifyStatus } from '../features/liquify/useLiquifySession';
export type { RepairStatus } from '../features/repair/useRepairTools';

export interface UseManualToolsOptions {
  photoEpoch: React.MutableRefObject<number>;
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  getOverlayVersion: () => import('../../shared/renderProtocol').RenderVersion;
  invalidateRecipeCaches: (bumpGeometry?: boolean) => void;
  stepRepairHistoryRef?: React.MutableRefObject<((dir: 'undo' | 'redo') => void) | null>;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
    onSettled?: () => void,
  ) => void;
}

export function useManualTools(options: UseManualToolsOptions) {
  const commands = useManualCommands(options.photoEpoch);
  const {
    sourceChangingRef,
    flushBeforeSourceChange,
    resumeManualTools,
    runPhotoEdit,
    enqueueWriteBarrier,
    hasPendingBarrier,
  } = commands;
  const liquifySessionSeqRef = useRef(0);
  const { onLiquifyToolChange, resetLiquify, ...liquify } = useLiquifySession(options, commands, liquifySessionSeqRef);
  const { refreshRepairStatus, resetRepair, ...repair } = useRepairTools(options, commands);

  const resetManualToolsState = useCallback(() => {
    liquifySessionSeqRef.current += 1;
    resetLiquify();
    resetRepair();
  }, [resetLiquify, resetRepair]);

  const handleCanvasToolChange = useCallback((nextTool: CanvasToolMode) => {
    const state = editorStore.getState();
    if (sourceChangingRef.current || (nextTool !== 'none' && !selectActivePhoto(state))) return;
    const prevTool = state.canvasTool;
    if (nextTool !== 'none' && prevTool === 'none') {
      if (state.adjustSubMode === 'local') editorActions.setAdjustSubMode('full');
      if (state.pointPicking) editorActions.setPointPicking(false);
      editorActions.setOverlayFrame(null);
    }
    editorActions.setCanvasTool(nextTool);
    onLiquifyToolChange(prevTool, nextTool);
    if (nextTool === 'remove' && prevTool !== 'remove') refreshRepairStatus();
  }, [sourceChangingRef, onLiquifyToolChange, refreshRepairStatus]);

  const flushManualTools = useCallback(
    () => flushBeforeSourceChange(() => handleCanvasToolChange('none')),
    [flushBeforeSourceChange, handleCanvasToolChange],
  );

  return {
    ...liquify,
    ...repair,
    resetManualToolsState,
    flushManualTools,
    resumeManualTools,
    runPhotoEdit,
    enqueueWriteBarrier,
    hasPendingBarrier,
    handleCanvasToolChange,
  };
}
