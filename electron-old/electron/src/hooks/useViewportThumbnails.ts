import { useCallback, useEffect, useRef } from 'react';
import {
  buildPrioritizedThumbnailQueue,
  type ThumbnailWindowRequest,
} from '../state/thumbnailViewport';
import { isInteractionActive } from '../state/interactionTrace';
import { putBoundedThumbnail } from '../state/renderHelpers';
import { editorActions, editorStore } from '../store/editorStore';

const DEFAULT_THUMB_EDGE = 256;
const MAX_CONCURRENT_THUMBS = 2;
const PRIORITY_RETRY_MS = 90;

export interface UseViewportThumbnailsOptions {
  epoch: number;
  activePhotoPath: string | null;
  paused: boolean;
  thumbnailsRef?: React.MutableRefObject<Record<string, string>>;
}

/**
 * Visible-window + small-neighbor lazy thumbnail loader.
 *
 * Replaces whole-folder upfront thumbnail decoding so scrolling only fetches
 * visible cards plus a few neighbors, cancels superseded work across
 * window/project switches, and yields immediately to active photo decode or
 * interactive slider drags.
 */
export function useViewportThumbnails({
  epoch,
  activePhotoPath,
  paused,
  thumbnailsRef,
}: UseViewportThumbnailsOptions) {
  const windowsRef = useRef<Map<string, ThumbnailWindowRequest>>(new Map());
  const inFlightRef = useRef<Map<string, number>>(new Map());
  const failedRef = useRef<Set<string>>(new Set());
  const epochRef = useRef(epoch);
  epochRef.current = epoch;
  const pausedRef = useRef(paused);
  pausedRef.current = paused;
  const activePathRef = useRef(activePhotoPath);
  activePathRef.current = activePhotoPath;
  const retryTimerRef = useRef<number | null>(null);
  const windowSeqRef = useRef(0);

  const readThumbnails = useCallback(
    () => thumbnailsRef?.current ?? editorStore.getState().thumbnails,
    [thumbnailsRef],
  );

  const wantedPaths = useCallback((): string[] => {
    const priority = activePathRef.current ? [activePathRef.current] : [];
    return buildPrioritizedThumbnailQueue(
      Array.from(windowsRef.current.values()),
      readThumbnails(),
      priority,
    );
  }, [readThumbnails]);

  const pump = useCallback(() => {
    if (retryTimerRef.current !== null) {
      window.clearTimeout(retryTimerRef.current);
      retryTimerRef.current = null;
    }
    if (pausedRef.current || isInteractionActive()) {
      const pending = wantedPaths().some((p) => !failedRef.current.has(p));
      if (pending) {
        retryTimerRef.current = window.setTimeout(pump, PRIORITY_RETRY_MS);
      }
      return;
    }

    const candidates = wantedPaths();
    const wantedSet = new Set(candidates);
    for (const path of Array.from(inFlightRef.current.keys())) {
      if (!wantedSet.has(path)) {
        // Drop stale out-of-window ownership so scroll jumps don't commit off-screen thumbs.
        inFlightRef.current.delete(path);
      }
    }

    for (const path of candidates) {
      if (inFlightRef.current.size >= MAX_CONCURRENT_THUMBS) break;
      if (inFlightRef.current.has(path) || failedRef.current.has(path)) continue;
      if (readThumbnails()[path]) continue;

      const reqEpoch = epochRef.current;
      const reqSeq = windowSeqRef.current;
      inFlightRef.current.set(path, reqSeq);

      void window.pixelmaster
        .readThumbnail(path, DEFAULT_THUMB_EDGE)
        .then((url) => {
          const trackedSeq = inFlightRef.current.get(path);
          if (trackedSeq === reqSeq) {
            inFlightRef.current.delete(path);
          }
          if (reqEpoch !== epochRef.current) return;
          // Commit if still present in the current requested window (active, visible, or neighbor).
          if (!wantedPaths().includes(path) && trackedSeq === undefined) return;
          editorActions.setThumbnails((prev) => putBoundedThumbnail(prev, path, url));
        })
        .catch(() => {
          const trackedSeq = inFlightRef.current.get(path);
          if (trackedSeq === reqSeq) {
            inFlightRef.current.delete(path);
          }
          if (reqEpoch === epochRef.current) {
            failedRef.current.add(path);
          }
        })
        .finally(() => {
          if (reqEpoch === epochRef.current) {
            pump();
          }
        });
    }
  }, [readThumbnails, wantedPaths]);

  const reportWindow = useCallback(
    (sourceId: string, request: ThumbnailWindowRequest) => {
      windowSeqRef.current += 1;
      if (request.visiblePaths.length === 0 && request.neighborPaths.length === 0) {
        windowsRef.current.delete(sourceId);
      } else {
        windowsRef.current.set(sourceId, request);
      }
      pump();
    },
    [pump],
  );

  useEffect(() => {
    inFlightRef.current.clear();
    failedRef.current.clear();
    windowSeqRef.current += 1;
    pump();
  }, [epoch, activePhotoPath, pump]);

  useEffect(() => {
    if (!paused) pump();
  }, [paused, pump]);

  useEffect(
    () => () => {
      if (retryTimerRef.current !== null) {
        window.clearTimeout(retryTimerRef.current);
      }
    },
    [],
  );

  return { reportWindow };
}
