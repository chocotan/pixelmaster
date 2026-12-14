import { sourceRectToDisplayRect } from '../../../state/cropMath';
import { textureMatchesCrop, type PresentedSnapshot, type PresenterTarget, type TextureSlotState, type VersionBarrier } from '../../../viewport/AtomicPresenter';
import { rectCovers } from '../../../viewport/viewMath';

function sameEdit(a: VersionBarrier, b: VersionBarrier) {
  return a.photoEpoch === b.photoEpoch && a.geometryRevision === b.geometryRevision && a.intentSeq === b.intentSeq;
}

/** Reproject the displayed edit while the exact viewport is pending. */
export function cameraPreview(snapshot: PresentedSnapshot, target: PresenterTarget | undefined,
  full: TextureSlotState | null | undefined, processing: boolean) {
  const prev = snapshot.view, view = target?.view;
  if (!processing || !target || !prev || !view ||
      prev.compareMode !== view.compareMode || prev.dpr !== view.dpr ||
      prev.viewportSize.width !== view.viewportSize.width || prev.viewportSize.height !== view.viewportSize.height ||
      snapshot.version.viewportSeq === target.version.viewportSeq) return null;
  if (prev.cropEditing) {
    const source = snapshot.uncroppedOverview;
    const { rect, quarterTurns, flipH, flipV } = view.crop;
    if (view.compareMode !== 'none' || snapshot.version.photoEpoch !== target.version.photoEpoch ||
        !source?.uploadedToGl || source.kind === 'original' || source.quality !== 'exact' ||
        !sameEdit(source.version, snapshot.version) || !textureMatchesCrop(source, view.crop, true)) return null;
    if (view.cropEditing) return sameEdit(snapshot.version, target.version) ? { view, after: null } : null;
    return { view, after: null, selection: sourceRectToDisplayRect(rect, quarterTurns, flipH, flipV) };
  }
  if (view.cropEditing || !sameEdit(snapshot.version, target.version)) return null;
  // The dedicated overview texture is uploaded on first use by the renderer.
  const covers = (s: TextureSlotState | null | undefined) => s && (s.uploadedToGl || s === full) && s.quality !== 'proxy' &&
    s.version.photoEpoch === target.version.photoEpoch && s.version.geometryRevision === target.version.geometryRevision &&
    s.fullSize.width === target.canvasSize.width && s.fullSize.height === target.canvasSize.height &&
    textureMatchesCrop(s, view.crop, false) && rectCovers(s.validRect, target.visibleRect, 2);
  if (view.compareMode !== 'none' && !covers(snapshot.neutralBefore)) return null;
  if (view.compareMode === 'before') return { view, after: null };
  const after = [snapshot.afterViewport, full].find(s => s && s.kind !== 'original' &&
    s.version.intentSeq === target.version.intentSeq && covers(s));
  return after ? { view, after } : null;
}
