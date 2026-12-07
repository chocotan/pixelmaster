/**
 * Strategy pattern for interactive preview execution.
 * Replaces tangled nested `if/else` routing in `useRenderPipeline` with explicit,
 * prioritized, unit-testable strategies.
 */
import type { AdjustParams, BackendInfo, LoadedPhotoInfo } from '../types/editor';
import {
  classifyLiveDelta,
  shouldUseLiveGpuColorShader,
  type LiveDeltaKind,
} from './liveGpuPreview';
import { hasAiRetouchParams } from './renderHelpers';

export type PreviewStrategyId =
  | 'noop_unchanged'
  | 'webgl_warp_grid'
  | 'webgl_color_delta'
  | 'webgl_retouch_blend'
  | 'halide_single_roi_zoom'
  | 'halide_draft_preview'
  | 'halide_settled_preview';

export interface PreviewRoutingContext {
  settled: boolean;
  canUseLiveGpu: boolean;
  settledBase: AdjustParams | null;
  nextParams: AdjustParams;
  backend: BackendInfo | null;
  activeMeta: LoadedPhotoInfo | null;
  hasRegionTiles: boolean;
  zoomed: boolean;
  canDragTiles: boolean;
}

export interface PreviewStrategyDecision {
  strategy: PreviewStrategyId;
  liveDelta: LiveDeltaKind | null;
  /** When true, also schedule a debounced settled Halide pass on release. */
  needsSettle: boolean;
  /** When true, strategy completes immediately without enqueueing a full Halide pass. */
  shortCircuit: boolean;
}

/**
 * Pure strategy resolver selecting the optimal preview strategy for the current
 * drag/settle state. Every branch is deterministic and independently testable.
 */
export function selectPreviewStrategy(ctx: PreviewRoutingContext): PreviewStrategyDecision {
  const liveDelta =
    ctx.canUseLiveGpu && ctx.settledBase
      ? classifyLiveDelta(ctx.settledBase, ctx.nextParams)
      : null;

  // 1. Live WebGL2 192x192 warp grid (~2ms) during drag or settled-with-AI-retouch
  if (
    liveDelta?.kind === 'warp' &&
    (!ctx.settled || hasAiRetouchParams(ctx.nextParams))
  ) {
    return {
      strategy: 'webgl_warp_grid',
      liveDelta,
      needsSettle: !ctx.settled,
      shortCircuit: !ctx.settled,
    };
  }

  // 2. Interactive non-settled fast strategies
  if (!ctx.settled && liveDelta) {
    if (liveDelta.kind === 'none') {
      return {
        strategy: 'noop_unchanged',
        liveDelta,
        needsSettle: false,
        shortCircuit: true,
      };
    }
    if (
      liveDelta.kind === 'color' &&
      shouldUseLiveGpuColorShader(ctx.backend?.backend, ctx.activeMeta?.isRaw)
    ) {
      return {
        strategy: 'webgl_color_delta',
        liveDelta,
        needsSettle: true,
        shortCircuit: true,
      };
    }
    if (liveDelta.kind === 'retouchSingle' && !ctx.hasRegionTiles) {
      return {
        strategy: 'webgl_retouch_blend',
        liveDelta,
        needsSettle: true,
        shortCircuit: true,
      };
    }
  }

  // 3. Backend Halide paths (zoomed single-ROI, draft preview, or full settled preview)
  if (!ctx.settled) {
    return {
      strategy: ctx.zoomed && ctx.canDragTiles ? 'halide_single_roi_zoom' : 'halide_draft_preview',
      liveDelta,
      needsSettle: true,
      shortCircuit: false,
    };
  }

  return {
    strategy: 'halide_settled_preview',
    liveDelta,
    needsSettle: false,
    shortCircuit: false,
  };
}
