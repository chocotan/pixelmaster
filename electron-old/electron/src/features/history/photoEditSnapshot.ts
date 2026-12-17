import type { AdjustParams, CurveBank, PhotoRecord } from '../../types/editor';
import { createDefaultCustomMaskUiState, type CustomMaskUiState } from '../../state/customMasks';
import type { EditorStoreState } from '../../store/editorStore';

// Manual repair and liquify own native stacks, not parameter snapshots.
export interface PhotoEditSnapshot {
  params: AdjustParams;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  customMasks: CustomMaskUiState;
  dcpProfilePath: string | null;
}

export function photoEditSnapshot(photo: Omit<PhotoRecord, 'path'>): PhotoEditSnapshot {
  return {
    params: photo.params,
    curves: photo.curves,
    localCurves: photo.localCurves ?? {},
    customMasks: (photo.customMasks as CustomMaskUiState | undefined) ?? createDefaultCustomMaskUiState(),
    dcpProfilePath: photo.dcpProfilePath ?? null,
  };
}

export function activeEditSnapshot(
  state: EditorStoreState,
  patch: Partial<PhotoEditSnapshot> = {},
): PhotoEditSnapshot | null {
  const params = patch.params ?? state.params;
  if (!params) return null;
  return {
    params,
    curves: state.curves,
    localCurves: state.localCurves,
    customMasks: state.customMaskUi,
    dcpProfilePath: state.dcpProfilePath,
    ...patch,
  };
}

export function samePhotoEdit(a: PhotoEditSnapshot, b: PhotoEditSnapshot): boolean {
  return a.dcpProfilePath === b.dcpProfilePath &&
    JSON.stringify(a.params) === JSON.stringify(b.params) &&
    JSON.stringify(a.curves) === JSON.stringify(b.curves) &&
    JSON.stringify(a.localCurves) === JSON.stringify(b.localCurves) &&
    JSON.stringify(a.customMasks) === JSON.stringify(b.customMasks);
}
