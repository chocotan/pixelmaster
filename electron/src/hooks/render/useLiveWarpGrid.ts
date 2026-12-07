import { useCallback, useRef } from 'react';
import type { AdjustParams } from '../../types/editor';
import type { LiveGpuPreview } from '../../components/CanvasViewport';

export interface UseLiveWarpGridOptions {
  photoEpoch: React.MutableRefObject<number>;
  nativeReadyEpoch: React.MutableRefObject<number>;
  settledFrameParamsRef: React.MutableRefObject<AdjustParams | null>;
  paramsRef: React.MutableRefObject<AdjustParams | null>;
  setLiveGpuPreview: React.Dispatch<React.SetStateAction<LiveGpuPreview | null>>;
}

function toAlignedFloat32(data: Uint8Array): Float32Array {
  return data.byteOffset % 4 === 0
    ? new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4)
    : new Float32Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength));
}

/**
 * Encapsulates coalesced async 192x192 WebGL2 warp-grid generation (~2ms)
 * for instant interactive face/body/liquify dragging and post-settle rebasing.
 */
export function useLiveWarpGrid({
  photoEpoch,
  nativeReadyEpoch,
  settledFrameParamsRef,
  paramsRef,
  setLiveGpuPreview,
}: UseLiveWarpGridOptions) {
  const busyRef = useRef(false);
  const pendingRef = useRef<{ epoch: number; baseJson: string; liveJson: string } | null>(null);

  const cancelPendingWarp = useCallback(() => {
    pendingRef.current = null;
  }, []);

  const resetWarpState = useCallback(() => {
    busyRef.current = false;
    pendingRef.current = null;
  }, []);

  const enqueueLiveWarpGrid = useCallback(
    (epoch: number, baseParams: AdjustParams, liveParams: AdjustParams) => {
      pendingRef.current = {
        epoch,
        baseJson: JSON.stringify(baseParams),
        liveJson: JSON.stringify(liveParams),
      };
      if (busyRef.current) return;
      busyRef.current = true;
      const flushWarp = async () => {
        try {
          while (pendingRef.current) {
            const req = pendingRef.current;
            pendingRef.current = null;
            if (req.epoch !== photoEpoch.current || nativeReadyEpoch.current !== req.epoch) {
              continue;
            }
            const grid = await window.pixelmaster.computeWarpGrid({
              baseParamsJson: req.baseJson,
              liveParamsJson: req.liveJson,
              gridW: 192,
              gridH: 192,
            });
            if (
              !grid ||
              req.epoch !== photoEpoch.current ||
              nativeReadyEpoch.current !== req.epoch ||
              settledFrameParamsRef.current === null ||
              paramsRef.current === settledFrameParamsRef.current
            ) {
              continue;
            }
            setLiveGpuPreview({
              warpGrid: { width: grid.width, height: grid.height, data: toAlignedFloat32(grid.data) },
            });
          }
        } catch {
          // Fall through cleanly to settled Halide render on release
        } finally {
          busyRef.current = false;
        }
      };
      void flushWarp();
    },
    [photoEpoch, nativeReadyEpoch, settledFrameParamsRef, paramsRef, setLiveGpuPreview],
  );

  const rebaseWarpAfterSettle = useCallback(
    (epoch: number, settledBase: AdjustParams, liveParams: AdjustParams) => {
      const rebasedBase = JSON.stringify(settledBase);
      const rebasedLive = JSON.stringify(liveParams);
      pendingRef.current = { epoch, baseJson: rebasedBase, liveJson: rebasedLive };
      void window.pixelmaster
        .computeWarpGrid({
          baseParamsJson: rebasedBase,
          liveParamsJson: rebasedLive,
          gridW: 192,
          gridH: 192,
        })
        .then((grid) => {
          if (
            !grid ||
            epoch !== photoEpoch.current ||
            settledFrameParamsRef.current !== settledBase
          ) {
            return;
          }
          setLiveGpuPreview({
            warpGrid: { width: grid.width, height: grid.height, data: toAlignedFloat32(grid.data) },
          });
        })
        .catch(() => {});
    },
    [photoEpoch, settledFrameParamsRef, setLiveGpuPreview],
  );

  return {
    enqueueLiveWarpGrid,
    rebaseWarpAfterSettle,
    cancelPendingWarp,
    resetWarpState,
  };
}
