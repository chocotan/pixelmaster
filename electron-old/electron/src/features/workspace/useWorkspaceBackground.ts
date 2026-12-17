import { useCallback, useEffect, useState } from 'react';
import { useViewportThumbnails } from '../../hooks/useViewportThumbnails';
import { observePointer } from '../../state/interactionTrace';
import { PostFirstPaintScheduler } from '../../state/postFirstPaintScheduler';
import { editorActions, editorStore, useEditorStore } from '../../store/editorStore';

interface WorkspaceBackground {
  epoch: number;
  path?: string;
  hasFrame: boolean;
  basePaintEpoch: number;
}

function prefetchNeighbors(path: string) {
  const s = editorStore.getState();
  if (s.photos.length < 2 || s.photos[s.activeIndex]?.path !== path || s.view !== 'workspace' ||
      s.workspaceMode !== 'retouch' || document.hidden || s.aiBusy) return;
  const start = Math.max(0, s.activeIndex - 1);
  const paths = s.photos.slice(start, s.activeIndex + 2).map(p => p.path);
  void window.pixelmaster?.scheduleRawWindow?.(paths, s.activeIndex - start)?.catch(() => {});
}

export function useWorkspaceBackground({ epoch, path, hasFrame, basePaintEpoch }: WorkspaceBackground) {
  const stage = useEditorStore(s => s.photoStage);
  const loading = useEditorStore(s => s.photoLoading);
  const workspaceMode = useEditorStore(s => s.workspaceMode);
  const [scheduler] = useState(() => new PostFirstPaintScheduler({
    onWindowAndThumbsReady: prefetchNeighbors,
    onStartupPrewarmIdle: (path) => {
      const s = editorStore.getState();
      if (s.aiSummary && !s.aiBusy && s.activeMeta?.path === path && !document.hidden) {
        void window.pixelmaster?.prewarmStartupModels?.().catch(() => {});
      }
    },
  }, { rawWindowDelayMs: 150 }));

  useEffect(() => {
    const prep = window.pixelmaster?.onPrepEvent?.(editorActions.setPrepSnapshot);
    const sync = window.pixelmaster?.onSyncPrebakeEvent?.(editorActions.setSyncPrebakeSnapshot);
    const pointer = observePointer(active => scheduler.setInteractivePaused(active));
    return () => {
      prep?.();
      sync?.();
      pointer();
      scheduler.dispose();
    };
  }, [scheduler]);

  useEffect(() => {
    scheduler.onPhotoChanged(epoch);
    return () => { void window.pixelmaster?.cancelRawWindow?.().catch(() => {}); };
  }, [epoch, path, scheduler]);

  useEffect(() => {
    if (path && stage === 'exact_preview_ready') scheduler.onFirstPaintSettled(epoch, path);
  }, [epoch, path, stage, scheduler]);

  const ready = hasFrame || basePaintEpoch === epoch || stage === 'proxy_visible' || stage === 'exact_preview_ready';
  const { reportWindow } = useViewportThumbnails({
    epoch, activePhotoPath: path ?? null,
    paused: workspaceMode === 'library' ? false : ((loading && !hasFrame) || (Boolean(path) && !ready)),
  });
  type WindowRange = Parameters<typeof reportWindow>[1];
  const handleFilmstripVisiblePaths = useCallback((win: WindowRange) => reportWindow('filmstrip', win), [reportWindow]);
  const handleLibraryVisiblePaths = useCallback((win: WindowRange) => reportWindow('library', win), [reportWindow]);
  return { handleFilmstripVisiblePaths, handleLibraryVisiblePaths };
}
