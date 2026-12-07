import { useCallback, useRef } from 'react';
import type { AdjustParams, CurveBank, RenderFrame } from '../../types/editor';
import type { LiveGpuPreview } from '../../components/CanvasViewport';

export interface UseRetouchBlendOptions {
  photoEpoch: React.MutableRefObject<number>;
  afterFrameRef: React.MutableRefObject<RenderFrame | null>;
  getDraftMaxEdge: (nextParams?: AdjustParams | null) => number;
  setLiveGpuPreview: React.Dispatch<React.SetStateAction<LiveGpuPreview | null>>;
}

/**
 * Diff-texture-style <0.5ms 120 FPS WebGL2 blending for single-slider
 * AI retouch and Halide beauty adjustments using exact backend `f0` and `f100` renders.
 * Uses O(1) reference identity caching (zero per-tick JSON.stringify) and reuses
 * `afterFrame` directly as `f0` whenever dragging up from 0.
 */
export function useRetouchBlend({
  photoEpoch,
  afterFrameRef,
  getDraftMaxEdge,
  setLiveGpuPreview,
}: UseRetouchBlendOptions) {
  const cacheRef = useRef<{
    epoch: number;
    field: keyof AdjustParams;
    settledBase: AdjustParams;
    frame0: RenderFrame;
    frame100: RenderFrame;
  } | null>(null);
  const warmingRef = useRef<{
    epoch: number;
    field: keyof AdjustParams;
    settledBase: AdjustParams;
  } | null>(null);
  const latestValRef = useRef(0);

  const cancelWarming = useCallback(() => {
    warmingRef.current = null;
  }, []);

  const resetBlendCache = useCallback(() => {
    cacheRef.current = null;
    warmingRef.current = null;
  }, []);

  const applyOrWarmRetouchBlend = useCallback(
    (
      epoch: number,
      field: keyof AdjustParams,
      value: number,
      settledBase: AdjustParams,
      nextParams: AdjustParams,
      nextCurves: CurveBank,
      nextLocalCurves: Record<string, CurveBank>,
    ) => {
      latestValRef.current = value;
      const cached = cacheRef.current;
      if (
        cached &&
        cached.epoch === epoch &&
        cached.field === field &&
        cached.settledBase === settledBase
      ) {
        setLiveGpuPreview({
          blend: {
            frame0: cached.frame0,
            frame100: cached.frame100,
            t: value / 100,
          },
        });
        return;
      }

      const warming = warmingRef.current;
      const alreadyWarming =
        warming !== null &&
        warming.epoch === epoch &&
        warming.field === field &&
        warming.settledBase === settledBase;
      if (alreadyWarming) return;

      const warmToken = { epoch, field, settledBase };
      warmingRef.current = warmToken;
      const baseZero = { ...settledBase, [field]: 0 };
      const cJsonWarm = JSON.stringify(nextCurves);
      const lcJsonWarm =
        Object.keys(nextLocalCurves).length > 0 ? JSON.stringify(nextLocalCurves) : null;
      const edgeWarm = getDraftMaxEdge(nextParams);
      const p0Json = JSON.stringify(baseZero);
      const p100Json = JSON.stringify({ ...settledBase, [field]: 100 });
      const baseAlreadyZero =
        Number((settledBase as unknown as Record<string, unknown>)[field as string] ?? 0) === 0;
      const reusableF0 = baseAlreadyZero ? afterFrameRef.current : null;

      void (async () => {
        try {
          const f0 =
            reusableF0 ??
            (await window.pixelmaster.renderPreview({
              paramsJson: p0Json,
              curvesJson: cJsonWarm,
              localCurvesJson: lcJsonWarm,
              maxWidth: edgeWarm,
              maxHeight: edgeWarm,
              neutralCompare: false,
              interactive: true,
            }));
          if (epoch !== photoEpoch.current || warmingRef.current !== warmToken) {
            return;
          }
          const f100 = await window.pixelmaster.renderPreview({
            paramsJson: p100Json,
            curvesJson: cJsonWarm,
            localCurvesJson: lcJsonWarm,
            maxWidth: reusableF0 ? reusableF0.width : edgeWarm,
            maxHeight: reusableF0 ? reusableF0.height : edgeWarm,
            neutralCompare: false,
            interactive: true,
          });
          if (epoch !== photoEpoch.current || warmingRef.current !== warmToken) {
            return;
          }
          cacheRef.current = { epoch, field, settledBase, frame0: f0, frame100: f100 };
          setLiveGpuPreview({
            blend: {
              frame0: f0,
              frame100: f100,
              t: latestValRef.current / 100,
            },
          });
        } catch {
          // Settled render on release will still update exact frame
        } finally {
          if (warmingRef.current === warmToken) {
            warmingRef.current = null;
          }
        }
      })();
    },
    [photoEpoch, afterFrameRef, getDraftMaxEdge, setLiveGpuPreview],
  );

  return {
    applyOrWarmRetouchBlend,
    cancelWarming,
    resetBlendCache,
  };
}
