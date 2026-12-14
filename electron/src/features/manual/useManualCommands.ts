import { useCallback, useRef } from 'react';
import { nativeClient } from '../../services/nativeClient';
import {
  createInitialHistory,
  enforceTotalHistoryManualByteBudget,
  pushHistoryStep,
  type ManualState,
} from '../../state/history';
import { commitManualState } from '../history/commitPhotoEdit';
import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import { activeEditSnapshot, photoEditSnapshot } from '../history/photoEditSnapshot';

export function recordManualStep(
  kind: 'repair' | 'liquify',
  label: string,
  manualSync?: { before: Partial<ManualState>; after: Partial<ManualState> },
) {
  const s = editorStore.getState();
  const photo = selectActivePhoto(s);
  const edit = activeEditSnapshot(s);
  if (!photo || !edit) return;
  const history = s.historyByPhoto[photo.path] ?? createInitialHistory(photoEditSnapshot(photo));
  const nextHistoryByPhoto = enforceTotalHistoryManualByteBudget(
    {
      ...s.historyByPhoto,
      [photo.path]: pushHistoryStep(history, { ...edit, kind, label, manualSync }),
    },
    photo.path,
  );
  editorActions.setHistoryByPhoto(nextHistoryByPhoto);
}

export function useManualCommands(photoEpoch: React.MutableRefObject<number>) {
  const manualSyncChainRef = useRef<Promise<void>>(Promise.resolve());
  const manualFailureRef = useRef<unknown>(null);
  const sourceChangingRef = useRef(false);
  const flushPromiseRef = useRef<Promise<void> | null>(null);
  const insideQueueRef = useRef(false);
  const pendingBarriersRef = useRef(0);

  const enqueueManualSync = useCallback(<T,>(fn: () => Promise<T>): Promise<T | undefined> => {
    const epoch = photoEpoch.current;
    const work = manualSyncChainRef.current.then(async () => {
      if (epoch !== photoEpoch.current) return undefined;
      insideQueueRef.current = true;
      try {
        return await fn();
      } finally {
        insideQueueRef.current = false;
      }
    });
    manualSyncChainRef.current = work.then(() => {}, (err) => {
      const msg = String(err);
      if (epoch === photoEpoch.current && !/SDK operation cancelled/i.test(msg)) {
        manualFailureRef.current = err;
        editorActions.setErrorMsg(msg);
      }
    });
    return work;
  }, [photoEpoch]);

  /**
   * Insert a read/commit barrier behind all previously accepted writes WITHOUT closing the active
   * tool or rejecting new edits. Subsequent edits queue behind this barrier.
   */
  const enqueueWriteBarrier = useCallback(<T,>(fn: () => Promise<T> | T): Promise<T> => {
    if (insideQueueRef.current) {
      return Promise.resolve().then(fn);
    }
    const epoch = photoEpoch.current;
    pendingBarriersRef.current += 1;
    const work = manualSyncChainRef.current.then(async () => {
      if (epoch !== photoEpoch.current) {
        throw new Error('快照等待期间切换了原图，请重新发起操作。');
      }
      if (manualFailureRef.current !== null) {
        const error = manualFailureRef.current;
        manualFailureRef.current = null;
        throw error;
      }
      insideQueueRef.current = true;
      try {
        return await fn();
      } finally {
        insideQueueRef.current = false;
      }
    }).finally(() => {
      pendingBarriersRef.current = Math.max(0, pendingBarriersRef.current - 1);
    });
    manualSyncChainRef.current = work.then(() => {}, () => {});
    return work;
  }, [photoEpoch]);

  const hasPendingBarrier = useCallback(() => pendingBarriersRef.current > 0, []);

  // History, DCP and mask writes must drain with the manual queue before the source can change.
  const runPhotoEdit = useCallback(async (work: (isCurrent: () => boolean) => Promise<void>) => {
    const path = selectActivePhoto(editorStore.getState())?.path;
    if (!path || sourceChangingRef.current) return;
    const epoch = photoEpoch.current;
    const isCurrent = () => epoch === photoEpoch.current && selectActivePhoto(editorStore.getState())?.path === path;
    await enqueueManualSync(async () => {
      if (!isCurrent()) return;
      try {
        await work(isCurrent);
      } catch (err) {
        if (isCurrent()) editorActions.setErrorMsg(String(err));
      }
    });
  }, [photoEpoch, enqueueManualSync]);

  const persistManualToolState = useCallback(
    async (epoch: number, kind: 'liquify' | 'repair', sync = true): Promise<string | null | undefined> => {
      const sourcePath = selectActivePhoto(editorStore.getState())?.path;
      if (epoch !== photoEpoch.current || !sourcePath) return undefined;
      const st = kind === 'liquify'
        ? await nativeClient.liquify({ action: 'exportState' })
        : await nativeClient.repair({ action: 'exportState' });
      if (epoch !== photoEpoch.current) return undefined;
      if (st.state === undefined) {
        throw new Error(`无法读取完整的${kind === 'liquify' ? '液化' : '修复'}状态快照`);
      }
      const saved = st.state;
      commitManualState(sourcePath, kind === 'liquify' ? { manualLiquify: saved } : { manualRepair: saved }, sync);
      return saved;
    },
    [photoEpoch],
  );

  const flushBeforeSourceChange = useCallback((closeTools: () => void): Promise<void> => {
    if (flushPromiseRef.current) return flushPromiseRef.current;
    // Close once before blocking new input; explicit cancel/commit has already closed acceptance.
    closeTools();
    sourceChangingRef.current = true;
    const epoch = photoEpoch.current;
    const work = manualSyncChainRef.current.then(async () => {
      if (manualFailureRef.current !== null) {
        const error = manualFailureRef.current;
        manualFailureRef.current = null;
        throw error;
      }
      await persistManualToolState(epoch, 'liquify', false);
      await persistManualToolState(epoch, 'repair', false);
    });
    flushPromiseRef.current = work.catch((err) => {
      sourceChangingRef.current = false;
      flushPromiseRef.current = null;
      editorActions.setErrorMsg(String(err));
      throw err;
    });
    return flushPromiseRef.current;
  }, [photoEpoch, persistManualToolState]);

  const resumeManualTools = useCallback(() => {
    sourceChangingRef.current = false;
    flushPromiseRef.current = null;
    manualFailureRef.current = null;
  }, []);

  return {
    enqueueManualSync,
    enqueueWriteBarrier,
    hasPendingBarrier,
    persistManualToolState,
    sourceChangingRef,
    flushBeforeSourceChange,
    resumeManualTools,
    runPhotoEdit,
  };
}

export type ManualCommands = Pick<ReturnType<typeof useManualCommands>,
  'enqueueManualSync' | 'enqueueWriteBarrier' | 'hasPendingBarrier' | 'persistManualToolState' | 'sourceChangingRef'>;
