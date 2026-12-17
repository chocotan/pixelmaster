import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import { hasAuxiliaryPhotoState } from '../../state/renderHelpers';
import { resolveSyncTargetIndices } from '../../utils/syncSettings';
import { commitManualBatchSync } from './commitPhotoEdit';

export type WriteBarrierRunner = <T>(fn: () => Promise<T> | T) => Promise<T>;

export async function syncSelectedPhotos(enqueueWriteBarrier?: WriteBarrierRunner): Promise<number> {
  const s = editorStore.getState();
  const active = selectActivePhoto(s);
  if (!active || s.photos.length < 2) return 0;
  if (s.canvasTool === 'liquify') {
    throw new Error('请先确认或取消当前液化会话，再执行批量同步。');
  }
  const sourcePath = active.path;
  // Fix target paths, order, and sync groups synchronously at click time so later selection changes cannot mutate the batch.
  const targetIndices = resolveSyncTargetIndices(s.photos.length, s.activeIndex, s.syncScope, s.selectedPhotoIndices);
  const targetPaths = targetIndices
    .map((idx: number) => s.photos[idx]?.path)
    .filter((p): p is string => Boolean(p && p !== sourcePath));
  if (!targetPaths.length) {
    editorActions.setSyncOpen(false);
    return 0;
  }
  const fixedGroups = { ...s.syncGroups };
  const projectEpoch = s.projectEpoch;

  const execute = () => {
    const latest = editorStore.getState();
    const current = selectActivePhoto(latest);
    if (!current || current.path !== sourcePath) {
      throw new Error('同步等待期间切换了原图，已取消本次批量同步。');
    }
    if (latest.canvasTool === 'liquify') {
      throw new Error('请先确认或取消当前液化会话，再执行批量同步。');
    }
    const result = commitManualBatchSync(sourcePath, targetPaths, fixedGroups);
    editorActions.setSyncOpen(false);
    if (!result) return 0;
    const { source, sourceRecord, targets, epochs } = result;
    void window.pixelmaster?.syncPrebakeEnqueue?.({
      projectEpoch,
      sourceParamsJson: JSON.stringify(source.params),
      sourceCurvesJson: JSON.stringify(source.curves),
      sourceLocalCurvesJson: JSON.stringify(source.localCurves),
      sourceDcpProfilePath: source.dcpProfilePath,
      hasCustomMasks: hasAuxiliaryPhotoState({ customMasks: source.customMasks }),
      hasManualTools: Boolean(sourceRecord.manualLiquify || sourceRecord.manualRepair),
      targets: targets.map((photo) => ({
        photoPath: photo.path,
        targetEpoch: epochs[photo.path],
        paramsJson: JSON.stringify(photo.params),
        curvesJson: JSON.stringify(photo.curves),
        localCurvesJson: JSON.stringify(photo.localCurves ?? {}),
        dcpProfilePath: photo.dcpProfilePath ?? null,
        hasAuxiliaryState: hasAuxiliaryPhotoState(photo),
      })),
    }).catch(() => {});
    return targets.length;
  };

  return enqueueWriteBarrier ? enqueueWriteBarrier(execute) : execute();
}
