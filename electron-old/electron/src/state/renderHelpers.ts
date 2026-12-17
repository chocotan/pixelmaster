import type {
  AdjustParams,
  LoadedPhotoInfo,
  PhotoRecord,
  RenderFrame,
} from '../types/editor';

/** Client/main queue, serialization and IPC overhead; native inference and lock waits stay native. */
export function renderIpcOverheadMs(frame:Pick<RenderFrame,'gpuMs'|'timings'>,wallMs:number):number {
  const native=frame.timings;
  return Math.max(0,wallMs-(native?native.totalNativeMs+native.lockWaitMs+(native.schedulerWaitMs??0):frame.gpuMs));
}

export function hasAuxiliaryPhotoState(photo: Pick<PhotoRecord, 'manualLiquify' | 'manualRepair' | 'customMasks'>): boolean {
  if (photo.manualLiquify || photo.manualRepair) return true;
  const masks = photo.customMasks;
  if (masks == null) return false;
  if (typeof masks !== 'object' || Array.isArray(masks)) return true;
  const state = masks as { active?: unknown; document?: { slots?: unknown } };
  if (!Array.isArray(state.active) || !Array.isArray(state.document?.slots)) return true;
  return state.active.some(Boolean) || state.document.slots.some((slot: unknown) => {
    if (!slot || typeof slot !== 'object') return true;
    const components = (slot as { components?: unknown }).components;
    return !Array.isArray(components) || components.length > 0;
  });
}

export const MAX_RENDERER_THUMBS = 160;

export function putBoundedThumbnail(
  prev: Record<string, string>,
  key: string,
  url: string,
): Record<string, string> {
  if (prev[key] === url) return prev;
  const keys = Object.keys(prev);
  if (keys.length < MAX_RENDERER_THUMBS) {
    return { ...prev, [key]: url };
  }
  const next: Record<string, string> = {};
  const dropCount = keys.length - MAX_RENDERER_THUMBS + 1;
  for (let i = dropCount; i < keys.length; i++) {
    next[keys[i]] = prev[keys[i]];
  }
  next[key] = url;
  return next;
}

export const isRawPhotoPath = (filePath: string): boolean =>
  /\.(arw|cr2|cr3|nef|nrw|dng|orf|raf|rw2|pef|srw|x3f|rwl|iiq)$/i.test(filePath);

export const defaultParamsForPhoto = (base: AdjustParams, filePath: string): AdjustParams => {
  const next = structuredClone(base);
  if (isRawPhotoPath(filePath)) {
    next.colorNoise = 25;
  }
  return next;
};

export function toPreviewParams(p: AdjustParams, cropEditing: boolean): AdjustParams {
  if (!cropEditing) return p;
  return {
    ...p,
    crop: {
      rect: { x: 0, y: 0, width: 1, height: 1 },
      aspect: { kind: 'free' },
      quarterTurns: p.crop.quarterTurns,
      straighten: 0,
      flipH: p.crop.flipH,
      flipV: p.crop.flipV,
    },
  };
}

export function isDefaultUncroppedRect(crop: AdjustParams['crop']): boolean {
  return (
    Math.abs(crop.rect.x) < 1e-4 &&
    Math.abs(crop.rect.y) < 1e-4 &&
    Math.abs(crop.rect.width - 1) < 1e-4 &&
    Math.abs(crop.rect.height - 1) < 1e-4 &&
    Math.abs(crop.straighten) < 1e-4
  );
}

export function computePhotoExtent(
  activeMeta: LoadedPhotoInfo | null,
  params: AdjustParams | null,
): { width: number; height: number } | null {
  if (!activeMeta || !params) return null;
  const turns = ((params.crop.quarterTurns % 4) + 4) % 4;
  const rotW = turns % 2 === 1 ? activeMeta.height : activeMeta.width;
  const rotH = turns % 2 === 1 ? activeMeta.width : activeMeta.height;
  // `crop.rect` is in source coordinates (before quarterTurns), so swap width/height on 90°/270°.
  const rectW = turns % 2 === 1 ? params.crop.rect.height : params.crop.rect.width;
  const rectH = turns % 2 === 1 ? params.crop.rect.width : params.crop.rect.height;
  return {
    width: Math.max(1, Math.round(rotW * rectW)),
    height: Math.max(1, Math.round(rotH * rectH)),
  };
}

const SDK_CANCEL_PATTERN =
  /^(?:Error:\s*)*(?:Error invoking remote method '[^']+':\s*)?(?:Error:\s*)*SDK operation cancelled(?:\s*\(generation \d+ -> \d+\))?\s*$/i;

/** True when `error` represents an expected SDK generation cancellation rather than a failure. */
export function isSdkCancellationError(error: unknown): boolean {
  if (error && typeof error === 'object' && 'code' in error && (error as { code?: unknown }).code === 'Cancelled') {
    return true;
  }
  const msg = error instanceof Error ? error.message : String(error ?? '');
  return SDK_CANCEL_PATTERN.test(msg.trim());
}
