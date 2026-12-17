import type {
  CropSettings,
  RenderStageTimings,
} from '../types/editor';
import { rectCovers, type PixelRect, type PixelSize } from './viewMath';

export type TextureRole = 'after' | 'neutral' | 'uncropped' | 'overlay';
export type FrameQuality = 'proxy' | 'interactive' | 'exact';

const QUALITY_RANK: Record<FrameQuality, number> = {
  proxy: 0,
  interactive: 1,
  exact: 2,
};

export interface VersionBarrier {
  photoEpoch: number;
  intentSeq: number;
  geometryRevision: number;
  viewportSeq: number;
}

export interface PresentationView {
  viewportSize: PixelSize;
  dpr: number;
  imageRect: { left: number; top: number; width: number; height: number };
  zoom: number;
  cropEditing: boolean;
  compareMode: 'none' | 'before' | 'split';
  crop: CropSettings;
}

export interface TextureSlotState {
  role: TextureRole;
  width: number;
  height: number;
  rgba: Uint8Array;
  validRect: PixelRect;
  fullSize: PixelSize;
  contentDigest: string;
  quality: FrameQuality;
  kind?: 'edited' | 'original';
  version: VersionBarrier;
  uploadedToGl: boolean;
  visibleRectCovered: boolean;
  targetDensityMet: boolean;
  crop?: CropSettings | null;
  timings?: RenderStageTimings;
  gpuMs?: number;
  traceId?: number;
}

export interface PresentedSnapshot {
  view?: PresentationView;
  version: VersionBarrier;
  afterViewport: TextureSlotState | null;
  neutralBefore: TextureSlotState | null;
  uncroppedOverview: TextureSlotState | null;
  overlayMask: TextureSlotState | null;
}

export interface PresenterTarget {
  view?: PresentationView;
  version: VersionBarrier;
  canvasSize: PixelSize;
  visibleRect: PixelRect;
  targetDensity: number;
  needsNeutral: boolean;
  cropEditing: boolean;
  crop?: CropSettings;
}

export interface StageTextureCandidate {
  kind?: 'edited' | 'original';
  role: TextureRole;
  width: number;
  height: number;
  rgba: Uint8Array;
  validRect: PixelRect;
  fullSize: PixelSize;
  quality: FrameQuality;
  version: VersionBarrier;
  crop?: CropSettings | null;
  timings?: RenderStageTimings;
  gpuMs?: number;
  traceId?: number;
  contentDigest?: string;
}

export type StageRejectionReason =
  | 'invalid_rgba'
  | 'stale_epoch'
  | 'stale_geometry'
  | 'geometry_mismatch'
  | 'stale_intent'
  | 'stale_viewport'
  | 'quality_downgrade'
  | 'proxy_not_displayable'
  | 'density_downgrade';

export type StageDecision =
  | { accept: true; slot: TextureSlotState }
  | { accept: false; reason: StageRejectionReason };

export function textureMatchesCrop(
  slot: Pick<StageTextureCandidate, 'crop' | 'validRect' | 'fullSize'> | null,
  crop: CropSettings,
  uncropped: boolean,
): boolean {
  const sourceCrop = slot?.crop;
  if (!slot || !sourceCrop) return false;
  if (
    ((sourceCrop.quarterTurns % 4) + 4) % 4 !== ((crop.quarterTurns % 4) + 4) % 4 ||
    sourceCrop.flipH !== crop.flipH || sourceCrop.flipV !== crop.flipV ||
    Math.abs(sourceCrop.straighten - crop.straighten) > 1e-4
  ) return false;
  const rect = uncropped ? { x: 0, y: 0, width: 1, height: 1 } : crop.rect;
  if (Math.abs(sourceCrop.rect.x - rect.x) > 1e-4 || Math.abs(sourceCrop.rect.y - rect.y) > 1e-4 ||
    Math.abs(sourceCrop.rect.width - rect.width) > 1e-4 || Math.abs(sourceCrop.rect.height - rect.height) > 1e-4) return false;
  return !uncropped || rectCovers(slot.validRect, { x: 0, y: 0, ...slot.fullSize }, 0);
}

export interface CommitResult {
  promotedRoles: TextureRole[];
  snapshot: PresentedSnapshot;
}

export function computeContentDigest(
  role: TextureRole,
  width: number,
  height: number,
  validRect: PixelRect,
  version: VersionBarrier,
  rgba: Uint8Array,
): string {
  let h = 2166136261 >>> 0;
  const mix = (n: number) => {
    h ^= n >>> 0;
    h = Math.imul(h, 16777619) >>> 0;
  };
  mix(width);
  mix(height);
  mix(validRect.x);
  mix(validRect.y);
  mix(validRect.width);
  mix(validRect.height);
  mix(version.photoEpoch);
  mix(version.intentSeq);
  mix(version.geometryRevision);
  mix(version.viewportSeq);
  mix(rgba.byteLength);
  const len = rgba.byteLength;
  if (len > 0) {
    const samples = 48;
    const step = Math.max(1, Math.floor(len / samples));
    for (let i = 0; i < len; i += step) {
      mix(rgba[i]);
    }
    mix(rgba[len - 1]);
  }
  return `${role}:${width}x${height}:${validRect.x},${validRect.y},${validRect.width}x${validRect.height}:${h.toString(16)}`;
}

function sameSizeWithTolerance(a: PixelSize, b: PixelSize, tol = 2): boolean {
  return Math.abs(a.width - b.width) <= tol && Math.abs(a.height - b.height) <= tol;
}

/**
 * Owns ONE authoritative snapshot of 4 independent texture identities:
 * `afterViewport`, `neutralBefore`, `uncroppedOverview`, `overlayMask`.
 * Enforces strict `(photoEpoch, intentSeq, geometryRevision, viewportSeq)` version barriers
 * and two-stage readiness (`uploadedToGl && visibleRectCovered && targetDensityMet`)
 * so texture uploads happen off-draw and swap atomically inside one rAF GL draw pass.
 */
export class AtomicPresenter {
  private target: PresenterTarget = {
    version: { photoEpoch: 0, intentSeq: 0, geometryRevision: 0, viewportSeq: 0 },
    canvasSize: { width: 1, height: 1 },
    visibleRect: { x: 0, y: 0, width: 1, height: 1 },
    targetDensity: 0,
    needsNeutral: false,
    cropEditing: false,
  };

  private staged: Record<TextureRole, TextureSlotState | null> = {
    after: null,
    neutral: null,
    uncropped: null,
    overlay: null,
  };

  private failedVersion: VersionBarrier | null = null;
  private cameraOverview: TextureSlotState | null = null;

  getCameraOverview = (): TextureSlotState | null => this.cameraOverview;

  /** An overview follows the edit across camera positions, never satisfying an exact viewport request. */
  setCameraOverview(frame: StageTextureCandidate): void {
    const { version, fullSize, validRect, width, height, rgba } = frame;
    const target = this.target;
    if (target.cropEditing || frame.role !== 'after' || frame.kind === 'original' || frame.quality !== 'exact' ||
        version.photoEpoch !== target.version.photoEpoch || version.intentSeq !== target.version.intentSeq ||
        version.geometryRevision !== target.version.geometryRevision || !target.crop ||
        !textureMatchesCrop(frame, target.crop, false) || !sameSizeWithTolerance(fullSize, target.canvasSize, 0) ||
        validRect.x !== 0 || validRect.y !== 0 || validRect.width !== fullSize.width || validRect.height !== fullSize.height ||
        !Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        rgba.byteLength !== width * height * 4 || this.cameraOverview) return;
    this.cameraOverview = { ...frame, kind: 'edited', uploadedToGl: false, visibleRectCovered: true, targetDensityMet: false,
      contentDigest: frame.contentDigest ?? computeContentDigest('after', width, height, validRect, version, rgba) };
    this.notify();
  }

  private presented: PresentedSnapshot = {
    version: { photoEpoch: 0, intentSeq: 0, geometryRevision: 0, viewportSeq: 0 },
    afterViewport: null,
    neutralBefore: null,
    uncroppedOverview: null,
    overlayMask: null,
  };

  private listeners = new Set<() => void>();

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  private notify(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  getTarget(): PresenterTarget {
    return this.target;
  }

  getStaged(): Readonly<Record<TextureRole, TextureSlotState | null>> {
    return this.staged;
  }

  getProcessing = (): boolean => {
    const target = this.target.version;
    if (this.failedVersion && Object.entries(target).every(([key, value]) =>
      this.failedVersion![key as keyof VersionBarrier] === value)) return false;
    const frame = this.presented.view?.cropEditing ? this.presented.uncroppedOverview : this.presented.afterViewport;
    return (this.presented.view?.compareMode !== 'before' && frame?.kind === 'original') ||
      Object.entries(target).some(([key, value]) => this.presented.version[key as keyof VersionBarrier] !== value);
  };

  failTarget(version: VersionBarrier): void {
    if (!Object.entries(this.target.version).every(([key, value]) => version[key as keyof VersionBarrier] === value)) return;
    this.failedVersion = { ...version };
    this.notify();
  }

  getPresented = (): PresentedSnapshot => {
    return this.presented;
  };

  getDisplayTarget = () => {
    const scene = this.presented;
    const frame = scene.view?.compareMode === 'before' ? scene.neutralBefore
      : scene.view?.cropEditing ? scene.uncroppedOverview : scene.afterViewport;
    return { version: scene.version, camera: scene.view ?? null,
      kind: frame ? (scene.view?.compareMode === 'before' ? 'original' : frame.kind) : null,
      processing: this.getProcessing(),
      quality: frame?.quality ?? null,
      pixelSize: frame ? { width: frame.width, height: frame.height } : null };
  };

  reset(photoEpoch = this.target.version.photoEpoch): void {
    const version: VersionBarrier = {
      photoEpoch,
      intentSeq: 0,
      geometryRevision: 0,
      viewportSeq: 0,
    };
    this.target = {
      version,
      canvasSize: { width: 1, height: 1 },
      visibleRect: { x: 0, y: 0, width: 1, height: 1 },
      targetDensity: 0,
      needsNeutral: false,
      cropEditing: false,
    };
    this.staged = { after: null, neutral: null, uncropped: null, overlay: null };
    this.failedVersion = null;
    this.cameraOverview = null;
    this.presented = {
      version,
      afterViewport: null,
      neutralBefore: null,
      uncroppedOverview: null,
      overlayMask: null,
    };
    this.notify();
  }

  /** A new target never mutates current; image and camera change only in commitReady. */
  setTarget(next: PresenterTarget): void {
    if (next.version.photoEpoch !== this.target.version.photoEpoch) {
      this.reset(next.version.photoEpoch);
    }
    if (next.version.intentSeq !== this.target.version.intentSeq ||
        next.version.geometryRevision !== this.target.version.geometryRevision) this.cameraOverview = null;
    this.target = next;
    for (const role of ['after', 'neutral', 'uncropped', 'overlay'] as const) {
      const slot = this.staged[role];
      if (!slot) continue;
      const flags = this.evaluateReadinessFlags(role, slot.width, slot.height, slot.validRect, slot.fullSize, slot.crop);
      if (slot.visibleRectCovered !== flags.visibleRectCovered || slot.targetDensityMet !== flags.targetDensityMet) {
        this.staged = { ...this.staged, [role]: { ...slot, ...flags } };
      }
    }
    this.notify();
  }

  /**
   * Synchronizes the active camera transform immediately without re-rendering when
   * currently presented GL textures already cover the new visible region and density.
   */
  syncCameraIfCovered(next: PresenterTarget): boolean {
    if (
      !next.view ||
      next.version.photoEpoch !== this.target.version.photoEpoch ||
      next.version.intentSeq !== this.target.version.intentSeq ||
      next.version.geometryRevision !== this.target.version.geometryRevision ||
      next.cropEditing !== this.target.cropEditing ||
      next.needsNeutral !== this.target.needsNeutral
    ) {
      return false;
    }
    const primaryRole: TextureRole = next.cropEditing ? 'uncropped' : 'after';
    const requiredRoles: TextureRole[] = next.needsNeutral ? [primaryRole, 'neutral'] : [primaryRole];
    const isCoveredAtTarget = (slot: TextureSlotState | null, role: TextureRole): boolean => {
      if (!slot || !slot.uploadedToGl || slot.quality === 'proxy') return false;
      if (
        slot.version.photoEpoch !== next.version.photoEpoch ||
        slot.version.geometryRevision !== next.version.geometryRevision
      ) {
        return false;
      }
      if (role !== 'neutral' && slot.version.intentSeq !== next.version.intentSeq) return false;
      if (!sameSizeWithTolerance(slot.fullSize, next.canvasSize)) return false;
      if (next.cropEditing && next.crop && !textureMatchesCrop(slot, next.crop, true)) return false;
      if (!rectCovers(slot.validRect, next.visibleRect, 2)) return false;
      return (
        slot.width + 1 >= slot.validRect.width * next.targetDensity &&
        slot.height + 1 >= slot.validRect.height * next.targetDensity
      );
    };
    for (const role of requiredRoles) {
      if (this.staged[role]) return false;
      if (!isCoveredAtTarget(this.getPresentedSlot(role), role)) return false;
    }
    const bumpSlot = (slot: TextureSlotState | null): TextureSlotState | null =>
      slot ? { ...slot, version: { ...slot.version, viewportSeq: next.version.viewportSeq } } : null;
    this.target = next;
    this.presented = {
      view: next.view,
      version: { ...next.version },
      afterViewport: primaryRole === 'after' ? bumpSlot(this.presented.afterViewport) : this.presented.afterViewport,
      neutralBefore: next.needsNeutral ? bumpSlot(this.presented.neutralBefore) : this.presented.neutralBefore,
      uncroppedOverview:
        primaryRole === 'uncropped' ? bumpSlot(this.presented.uncroppedOverview) : this.presented.uncroppedOverview,
      overlayMask:
        this.presented.overlayMask &&
        this.presented.overlayMask.version.photoEpoch === next.version.photoEpoch &&
        this.presented.overlayMask.version.geometryRevision === next.version.geometryRevision
          ? bumpSlot(this.presented.overlayMask)
          : this.presented.overlayMask,
    };
    this.notify();
    return true;
  }

  private evaluateReadinessFlags(
    role: TextureRole,
    pixelWidth: number,
    pixelHeight: number,
    validRect: PixelRect,
    fullSize: PixelSize,
    crop?: CropSettings | null,
  ): { visibleRectCovered: boolean; targetDensityMet: boolean } {
    if (role === 'overlay') {
      return {
        visibleRectCovered: pixelWidth > 0 && pixelHeight > 0 && validRect.width > 0 && validRect.height > 0,
        targetDensityMet: pixelWidth > 0 && pixelHeight > 0,
      };
    }

    const sizeMatches = sameSizeWithTolerance(fullSize, this.target.canvasSize);
    const sourceMatches = !this.target.cropEditing || !this.target.crop ||
      textureMatchesCrop({ crop, validRect, fullSize }, this.target.crop, true);
    const visibleRectCovered = sizeMatches && sourceMatches && rectCovers(validRect, this.target.visibleRect, 2);

    const requiredDensity = this.target.targetDensity;
    const targetDensityMet =
      pixelWidth + 1 >= validRect.width * requiredDensity &&
      pixelHeight + 1 >= validRect.height * requiredDensity;

    return { visibleRectCovered, targetDensityMet };
  }

  private validateBarrier(candidate: StageTextureCandidate): StageRejectionReason | null {
    if (
      !Number.isSafeInteger(candidate.width) || !Number.isSafeInteger(candidate.height) ||
      candidate.width <= 0 || candidate.height <= 0 ||
      candidate.rgba.byteLength !== candidate.width * candidate.height * 4
    ) return 'invalid_rgba';
    const { version, role } = candidate;
    if (version.photoEpoch !== this.target.version.photoEpoch) return 'stale_epoch';
    if (this.target.view && role !== 'overlay') {
      if (version.intentSeq !== this.target.version.intentSeq) return 'stale_intent';
      if (version.geometryRevision !== this.target.version.geometryRevision) return 'stale_geometry';
      if (version.viewportSeq !== this.target.version.viewportSeq) return 'stale_viewport';
    }
    const recipeIndependent = role === 'neutral' || role === 'overlay';
    if (recipeIndependent && version.geometryRevision !== this.target.version.geometryRevision) {
      return 'geometry_mismatch';
    }
    if (!recipeIndependent) {
      if (version.geometryRevision < this.target.version.geometryRevision) return 'stale_geometry';
      if (version.intentSeq < this.target.version.intentSeq) return 'stale_intent';
    }
    if (role !== 'overlay' && version.viewportSeq < this.target.version.viewportSeq) return 'stale_viewport';

    for (const baseline of [this.getPresentedSlot(role), this.staged[role]]) {
      if (!baseline) continue;
      if (candidate.kind === 'original' && baseline.kind !== 'original') return 'quality_downgrade';
      if (baseline.kind === 'original' && candidate.kind !== 'original') continue;
      if (!recipeIndependent) {
        if (version.geometryRevision < baseline.version.geometryRevision) return 'stale_geometry';
        if (version.intentSeq < baseline.version.intentSeq) return 'stale_intent';
      }
      const sameRecipe = version.geometryRevision === baseline.version.geometryRevision &&
        (recipeIndependent || version.intentSeq === baseline.version.intentSeq);
      if (!sameRecipe) continue;
      if (role !== 'overlay' && version.viewportSeq < baseline.version.viewportSeq) return 'stale_viewport';
      if (QUALITY_RANK[candidate.quality] < QUALITY_RANK[baseline.quality]) return 'quality_downgrade';
      if (
        role !== 'overlay' &&
        version.viewportSeq === baseline.version.viewportSeq &&
        sameSizeWithTolerance(baseline.fullSize, this.target.canvasSize) &&
        rectCovers(baseline.validRect, this.target.visibleRect, 2) &&
        (candidate.width + 1 < candidate.validRect.width * baseline.width / baseline.validRect.width ||
          candidate.height + 1 < candidate.validRect.height * baseline.height / baseline.validRect.height)
      ) return 'density_downgrade';
    }
    return candidate.quality === 'proxy' ? 'proxy_not_displayable' : null;
  }

  private getPresentedSlot(role: TextureRole): TextureSlotState | null {
    switch (role) {
      case 'after':
        return this.presented.afterViewport;
      case 'neutral':
        return this.presented.neutralBefore;
      case 'uncropped':
        return this.presented.uncroppedOverview;
      case 'overlay':
        return this.presented.overlayMask;
    }
  }

  stageTexture(candidate: StageTextureCandidate): StageDecision {
    const rejection = this.validateBarrier(candidate);
    if (rejection) {
      return { accept: false, reason: rejection };
    }
    const contentDigest =
      candidate.contentDigest ??
      computeContentDigest(
        candidate.role,
        candidate.width,
        candidate.height,
        candidate.validRect,
        candidate.version,
        candidate.rgba,
      );
    const { visibleRectCovered, targetDensityMet } = this.evaluateReadinessFlags(
      candidate.role,
      candidate.width,
      candidate.height,
      candidate.validRect,
      candidate.fullSize,
      candidate.crop,
    );
    const slot: TextureSlotState = {
      role: candidate.role,
      width: candidate.width,
      height: candidate.height,
      rgba: candidate.rgba,
      validRect: candidate.validRect,
      fullSize: candidate.fullSize,
      contentDigest,
      quality: candidate.quality,
      kind: candidate.kind ?? 'edited',
      version: { ...candidate.version },
      uploadedToGl: false,
      visibleRectCovered,
      targetDensityMet,
      crop: candidate.crop ?? null,
      timings: candidate.timings,
      gpuMs: candidate.gpuMs,
      traceId: candidate.traceId,
    };
    this.staged = { ...this.staged, [candidate.role]: slot };
    this.notify();
    return { accept: true, slot };
  }

  clearOverlay(): void {
    const hadStaged = this.staged.overlay !== null;
    const hadPresented = this.presented.overlayMask !== null;
    if (!hadStaged && !hadPresented) return;
    this.staged = { ...this.staged, overlay: null };
    if (hadPresented) {
      this.presented = { ...this.presented, overlayMask: null };
    }
    this.notify();
  }

  clearNeutralBefore(): void {
    const hadStaged = this.staged.neutral !== null;
    const hadPresented = this.presented.neutralBefore !== null;
    if (!hadStaged && !hadPresented) return;
    this.staged = { ...this.staged, neutral: null };
    if (hadPresented) {
      this.presented = { ...this.presented, neutralBefore: null };
    }
    this.notify();
  }

  /** Mark a staged texture slot as uploaded to its off-draw GL back texture. */
  markUploadedToGl(role: TextureRole, contentDigest: string): boolean {
    const slot = this.staged[role];
    if (!slot || slot.contentDigest !== contentDigest) return false;
    this.staged = { ...this.staged, [role]: { ...slot, uploadedToGl: true } };
    return true;
  }

  /**
   * Two-stage readiness check: returns true only when
   * `uploadedToGl && visibleRectCovered && targetDensityMet`.
   */
  isReadyToPromote(role: TextureRole): boolean {
    const slot = this.staged[role];
    if (!slot || this.validateBarrier(slot)) return false;
    return slot.uploadedToGl && slot.visibleRectCovered && slot.targetDensityMet;
  }

  /**
   * Called only by the draw transaction, immediately before its GL front/back swap.
   * Atomically swap all staged ready slots (`uploadedToGl && visibleRectCovered && targetDensityMet`)
   * into the authoritative `PresentedSnapshot`.
   * Never clears existing crisp `afterViewport` if a staged replacement is not yet ready!
   */
  commitReady(): CommitResult {
    const promotedRoles: TextureRole[] = [];
    const ready = (slot: TextureSlotState | null) => {
      if (!slot || !slot.uploadedToGl || this.validateBarrier(slot)) return false;
      const flags = this.evaluateReadinessFlags(slot.role, slot.width, slot.height, slot.validRect, slot.fullSize, slot.crop);
      return flags.visibleRectCovered && flags.targetDensityMet;
    };
    const candidate = (role: TextureRole) => this.isReadyToPromote(role) ? this.staged[role] : this.getPresentedSlot(role);
    const targetView = this.target.view;
    const primaryRole = targetView?.compareMode === 'before' ? 'neutral' : targetView?.cropEditing ? 'uncropped' : 'after';
    const sceneReady = !targetView || (ready(candidate(primaryRole)) &&
      (targetView.compareMode !== 'split' || ready(candidate('neutral'))));
    const nextStaged = { ...this.staged };
    let nextAfter = this.presented.afterViewport;
    let nextNeutral = this.presented.neutralBefore;
    let nextUncropped = this.presented.uncroppedOverview;
    let nextOverlay = this.presented.overlayMask;
    let nextVersion = this.presented.version;
    let nextView = this.presented.view;

    if (sceneReady && this.isReadyToPromote('after') && this.staged.after) {
      nextAfter = this.staged.after;
      if (nextAfter.kind === 'edited' && nextAfter.quality === 'exact' &&
          nextAfter.validRect.x === 0 && nextAfter.validRect.y === 0 &&
          nextAfter.validRect.width === nextAfter.fullSize.width && nextAfter.validRect.height === nextAfter.fullSize.height) {
        this.cameraOverview = nextAfter;
      }
      nextStaged.after = null;
      nextVersion = nextAfter.version;
      promotedRoles.push('after');
    }

    if (sceneReady && this.isReadyToPromote('neutral') && this.staged.neutral) {
      nextNeutral = this.staged.neutral;
      nextStaged.neutral = null;
      promotedRoles.push('neutral');
    }

    if (sceneReady && this.isReadyToPromote('uncropped') && this.staged.uncropped) {
      nextUncropped = this.staged.uncropped;
      nextStaged.uncropped = null;
      promotedRoles.push('uncropped');
    }

    // Overlay masks depend only on photoEpoch + geometryRevision, never on a pending color render.
    if (this.isReadyToPromote('overlay') && this.staged.overlay) {
      nextOverlay = this.staged.overlay;
      nextStaged.overlay = null;
      promotedRoles.push('overlay');
    }

    if (promotedRoles.length > 0) {
      this.staged = nextStaged;
    }

    if (targetView) {
      if (sceneReady) {
        nextView = targetView;
        nextVersion = this.target.version;
      } else nextVersion = this.presented.version;
    }

    const changed =
      promotedRoles.length > 0 ||
      nextView !== this.presented.view ||
      nextAfter !== this.presented.afterViewport ||
      nextNeutral !== this.presented.neutralBefore ||
      nextUncropped !== this.presented.uncroppedOverview ||
      nextOverlay !== this.presented.overlayMask;

    if (changed) {
      this.presented = {
        view: nextView,
        version: nextVersion,
        afterViewport: nextAfter,
        neutralBefore: nextNeutral,
        uncroppedOverview: nextUncropped,
        overlayMask: nextOverlay,
      };
      this.notify();
    }

    return { promotedRoles, snapshot: this.presented };
  }
}
