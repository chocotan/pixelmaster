import { useEffect } from 'react';
import type { ExportJobInput } from '../../../shared/exportTypes';
import type { ExportQueueSnapshot } from '../../../shared/tasks';
import type { BatchExportRequest } from '../../components/BatchExportModal';
import { serializeCustomMaskDocumentForCrop, type CustomMaskUiState } from '../../state/customMasks';
import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import type { CurveBank, PhotoRecord } from '../../types/editor';
import { pathDirname, pathJoin } from '../../utils/platform';
import { activeEditSnapshot, photoEditSnapshot } from '../history/photoEditSnapshot';
import type { WriteBarrierRunner } from '../history/syncSelectedPhotos';

export interface PhotoExportOptions {
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  dcpProfilePathRef?: React.MutableRefObject<string | null>;
  localCurvesRef?: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef?: React.MutableRefObject<CustomMaskUiState>;
  enqueueWriteBarrier?: WriteBarrierRunner;
  showToast?: (msg: string, action?: { label: string; onClick: () => void } | null) => void;
}

export function usePhotoExport({
  photoEpoch,
  nativeReadyEpoch,
  dcpProfilePathRef,
  localCurvesRef,
  customMaskUiRef,
  enqueueWriteBarrier,
  showToast,
}: PhotoExportOptions) {
  const { setTasks, setExporting, setExportProgress, setErrorMsg } = editorActions;
  // Subscribe to Electron Main background export queue events so progress stays live across UI views
  useEffect(() => {
    const applySnapshot = (snap: ExportQueueSnapshot) => {
      setTasks(snap.items);
      setExporting(snap.activeCount > 0);
      const running = snap.items.find((t) => t.status === 'running');
      if (running) {
        const pct = Math.round((running.progress ?? 0) * 100);
        setExportProgress(`${running.fileName} · ${running.stage ?? '处理中'} (${pct}%)`);
      } else if (snap.activeCount > 0) {
        setExportProgress('等待后台导出...');
      }
      if (snap.batchCompleted) {
        const { succeeded, failed, canceled, lastOutDir } = snap.batchCompleted;
        const parts: string[] = [];
        if (succeeded > 0) parts.push(`成功导出 ${succeeded} 张`);
        if (failed > 0) parts.push(`失败 ${failed} 张`);
        if (canceled > 0) parts.push(`已取消 ${canceled} 张`);
        const summary = parts.join('，') || '导出任务已结束';
        if (snap.activeCount === 0) setExportProgress(summary);
        if (showToast) {
          showToast(
            summary,
            lastOutDir
              ? {
                  label: '打开目录',
                  onClick: () => void window.pixelmaster.openPath(lastOutDir),
                }
              : null,
          );
        }
      }
    };

    let awaitingInitial = true;
    const unsub = window.pixelmaster?.onExportEvent?.((snap) => {
      awaitingInitial = false;
      applySnapshot(snap);
    });
    void window.pixelmaster
      ?.exportGetState?.()
      .then((snap) => {
        if (awaitingInitial && snap) applySnapshot(snap);
      })
      .catch(() => {});
    return () => {
      awaitingInitial = false;
      unsub?.();
    };
  }, [setTasks, setExporting, setExportProgress, showToast]);

  const handleExport = async (opts: BatchExportRequest) => {
    const initialState = editorStore.getState();
    const initialActivePhoto = selectActivePhoto(initialState);
    if (!initialActivePhoto) return;
    if (initialState.canvasTool === 'liquify') {
      const msg = '请先确认或取消当前液化会话，再导出照片。';
      setExportProgress(msg);
      setErrorMsg(msg);
      showToast?.(msg);
      return;
    }
    const epoch = photoEpoch.current;
    // Fix target photo paths and order synchronously at click time so later selection changes never alter the batch.
    const clickTargets: PhotoRecord[] = opts.scope === 'all'
      ? initialState.photos
      : opts.scope === 'selected'
        ? [...initialState.selectedPhotoIndices].sort((a, b) => a - b)
          .map((idx) => initialState.photos[idx]).filter((p): p is NonNullable<typeof p> => Boolean(p))
        : [initialActivePhoto];
    const fixedTargetPaths = clickTargets.map((p) => p.path);
    if (!fixedTargetPaths.length) return;
    const activePath = initialActivePhoto.path;

    try {
      const buildJobsFromCommitted = (
        state: ReturnType<typeof editorStore.getState>,
        useActiveProjection: boolean,
      ): ExportJobInput[] => {
        const byPath = new Map(state.photos.map((p) => [p.path, p] as const));
        const activeProjection = useActiveProjection
          ? activeEditSnapshot(state, {
              localCurves: localCurvesRef?.current ?? state.localCurves,
              customMasks: customMaskUiRef?.current ?? state.customMaskUi,
              dcpProfilePath: dcpProfilePathRef?.current ?? state.dcpProfilePath,
            })
          : null;
        const jobs: ExportJobInput[] = [];
        for (const targetPath of fixedTargetPaths) {
          if (state.desyncedPhotos[targetPath]) {
            throw new Error(`照片原生状态不一致，已暂停导出，请先重新加载: ${targetPath}`);
          }
          const item = byPath.get(targetPath);
          if (!item) {
            throw new Error(`导出目标已从当前工程中移除: ${targetPath}`);
          }
          const edit = item.path === activePath && activeProjection ? activeProjection : photoEditSnapshot(item);
          const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(
            edit.customMasks.document,
            edit.params.crop,
          );
          const knownSha =
            state.sourceSha256ByPhoto[item.path] ??
            (item.path === activePath ? state.activeMeta?.sourceSha256 ?? null : null);
          const job: ExportJobInput = {
            photoPath: item.path,
            outDir: opts.dirMode === 'custom' && opts.customDir.trim()
              ? opts.customDir.trim()
              : pathJoin(pathDirname(item.path), 'pixelmaster_export'),
            format: opts.format,
            quality: opts.quality,
            paramsJson: JSON.stringify(edit.params),
            curvesJson: JSON.stringify(edit.curves),
            localCurvesJson: Object.keys(edit.localCurves).length ? JSON.stringify(edit.localCurves) : null,
            dcpProfilePath: edit.dcpProfilePath,
            customMasksDocJson: docJson,
            customMasksCropJson: cropJson,
            manualLiquify: item.manualLiquify ?? null,
            manualRepair: item.manualRepair ?? null,
          };
          if (knownSha) {
            job.expectedSourceSha256 = knownSha;
          }
          jobs.push(job);
        }
        return jobs;
      };

      let jobs: ExportJobInput[];
      if (enqueueWriteBarrier) {
        // Unified committed-snapshot path: wait for previously accepted writes in queue order
        // without blocking new edits, then read all jobs once from committed PhotoRecords.
        jobs = await enqueueWriteBarrier(() => {
          const latest = editorStore.getState();
          if (latest.canvasTool === 'liquify') {
            throw new Error('请先确认或取消当前液化会话，再导出照片。');
          }
          if (fixedTargetPaths.includes(activePath)) {
            if (
              photoEpoch.current !== epoch ||
              nativeReadyEpoch.current !== epoch ||
              selectActivePhoto(latest)?.path !== activePath
            ) {
              throw new Error('导出快照期间切换了原图或原图尚未加载完成，请重新提交导出。');
            }
          }
          return buildJobsFromCommitted(latest, false);
        });
      } else {
        // Compatibility fallback when invoked without the write queue barrier.
        jobs = buildJobsFromCommitted(initialState, true);
        const currentJob = jobs.find((job) => job.photoPath === activePath);
        if (currentJob) {
          if (nativeReadyEpoch.current !== epoch) throw new Error('原图尚未加载完成，请等待预览就绪后导出。');
          for (const [command, field] of [
            [window.pixelmaster.liquifyCommand, 'manualLiquify'],
            [window.pixelmaster.repairCommand, 'manualRepair'],
          ] as const) {
            const result = JSON.parse(await command(JSON.stringify({ action: 'exportState' }))) as { state?: unknown };
            if (
              photoEpoch.current !== epoch ||
              nativeReadyEpoch.current !== epoch ||
              selectActivePhoto(editorStore.getState())?.path !== activePath
            ) {
              throw new Error('导出快照期间切换了原图，请重新提交导出。');
            }
            if (!result || !(result.state === null || typeof result.state === 'string')) {
              throw new Error('无法读取完整的手工编辑快照，请重试导出。');
            }
            currentJob[field] = result.state;
          }
        }
      }

      const previousTasks = editorStore.getState().tasks;
      const snap = await window.pixelmaster.exportEnqueue(jobs);
      // The queue can broadcast newer progress before the enqueue reply arrives.
      if (editorStore.getState().tasks === previousTasks) {
        setTasks(snap.items);
        setExporting(snap.activeCount > 0);
        setExportProgress(`已加入后台导出队列 (${jobs.length} 张)`);
      }
      showToast?.(`已加入后台导出队列 (${jobs.length} 张)，可继续修图`);
    } catch (err) {
      const message = `提交导出任务失败: ${String(err)}`;
      setExportProgress(message);
      setErrorMsg(message);
    }
  };

  const handleCancelExportTask = (id: string) => {
    void window.pixelmaster.exportCancel(id).catch((err) => setErrorMsg(String(err)));
  };

  const handleCancelAllExports = () => {
    void window.pixelmaster.exportCancelAll().catch((err) => setErrorMsg(String(err)));
  };

  const handleClearFinishedExports = () => {
    void window.pixelmaster.exportClearFinished().catch((err) => setErrorMsg(String(err)));
  };

  return { handleExport, handleCancelExportTask, handleCancelAllExports, handleClearFinishedExports };
}
