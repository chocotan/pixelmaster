import {
  createInitialHistory,
  enforceTotalHistoryManualByteBudget,
  pushHistoryStep,
  type ManualState,
} from '../../state/history';
import { updateActivePhotoWithSync } from '../../state/photoSyncMutation';
import { applySyncSettings, type SyncGroups } from '../../utils/syncSettings';
import { projectPersistence } from '../../services/projectPersistence';
import { editorActions, editorStore, selectActivePhoto } from '../../store/editorStore';
import type { PhotoRecord } from '../../types/editor';
import { activeEditSnapshot, photoEditSnapshot, type PhotoEditSnapshot } from './photoEditSnapshot';

interface CommitOptions {
  label?: string;
  field?: string;
  sync?: 'localMasks' | 'all' | 'batch' | false;
  manual?: Partial<ManualState>;
}

function manualChange(before: PhotoRecord, after: PhotoRecord) {
  const previous: Partial<ManualState> = {};
  const next: Partial<ManualState> = {};
  for (const field of ['manualRepair', 'manualLiquify'] as const) {
    if ((before[field] ?? null) === (after[field] ?? null)) continue;
    previous[field] = before[field] ?? null;
    next[field] = after[field] ?? null;
  }
  if (Object.keys(next).length) return { before: previous, after: next };
}

export function invalidateSyncTargets(paths: string[]) {
  const epochs = editorActions.bumpTargetEpochs(paths);
  void window.pixelmaster?.syncPrebakeInvalidate?.(paths).catch(() => {});
  return epochs;
}

// The source, each target history and the prebake request all use the same computed records.
export function commitPhotoEdit(
  path: string,
  patch: Partial<PhotoEditSnapshot>,
  { label, field, sync, manual }: CommitOptions,
) {
  const s = editorStore.getState();
  if (s.desyncedPhotos[path]) {
    editorActions.setErrorMsg('当前照片原生状态不一致，已暂停提交，请先重新加载该照片。');
    return;
  }
  const source = selectActivePhoto(s);
  if (!source || source.path !== path) return;
  const edit = activeEditSnapshot(s, patch);
  if (!edit) return;
  const photos = updateActivePhotoWithSync(s.photos, s.activeIndex, { ...edit, ...manual }, {
    autoSync: sync === 'batch' || (Boolean(sync) && s.autoSync),
    syncScope: s.syncScope,
    syncGroups: s.syncGroups,
    selectedIndices: s.selectedPhotoIndices,
  }, sync === 'localMasks' ? {
    requiredGroup: 'localMasks',
    groupsOverride: { color: false, retouch: false, geometry: false, localMasks: true, crop: false, manual: false },
  } : undefined);
  const historyByPhoto = { ...s.historyByPhoto };
  if (label) {
    const history = historyByPhoto[path] ?? createInitialHistory(photoEditSnapshot(source));
    historyByPhoto[path] = pushHistoryStep(history, {
      ...edit, label, field, manualSync: manualChange(source, photos[s.activeIndex]),
    }, Boolean(field));
  }
  return publishPhotoChanges(s.photos, photos, s.activeIndex, historyByPhoto, edit, field, sync === 'batch');
}

export function commitManualState(path: string, patch: Partial<ManualState>, sync: boolean) {
  const s = editorStore.getState();
  if (s.desyncedPhotos[path]) {
    throw new Error('当前照片原生状态不一致，已暂停提交，请先重新加载该照片。');
  }
  const index = s.photos.findIndex(photo => photo.path === path);
  if (index < 0) throw new Error('Manual tool source disappeared before saving');
  const photos = updateActivePhotoWithSync(s.photos, index, patch, {
    autoSync: sync && s.autoSync, syncScope: s.syncScope, syncGroups: s.syncGroups,
    selectedIndices: s.selectedPhotoIndices,
  }, { requiredGroup: 'manual', applyToTarget: (_source, target) => ({ ...target, ...patch }) });
  publishPhotoChanges(s.photos, photos, index, { ...s.historyByPhoto }, photoEditSnapshot(photos[index]));
}

export function commitManualBatchSync(
  sourcePath: string,
  targetPaths: string[],
  syncGroups: SyncGroups,
) {
  const s = editorStore.getState();
  if (s.desyncedPhotos[sourcePath]) {
    throw new Error('源照片原生状态不一致，已暂停同步，请先重新加载该照片。');
  }
  const sourceIndex = s.photos.findIndex((p) => p.path === sourcePath);
  if (sourceIndex < 0) {
    throw new Error('同步源照片已不在当前工程中。');
  }
  const sourceRecord = s.photos[sourceIndex];
  const sourceEdit = photoEditSnapshot(sourceRecord);
  const targetSet = new Set(targetPaths);
  for (const path of targetSet) {
    if (s.desyncedPhotos[path]) {
      throw new Error(`目标照片状态不一致，已取消批量同步: ${path}`);
    }
  }
  const photos = s.photos.slice();
  const orderedTargets: PhotoRecord[] = [];
  const indexByPath = new Map(photos.map((p, i) => [p.path, i] as const));
  for (const path of targetPaths) {
    if (path === sourcePath) continue;
    const idx = indexByPath.get(path);
    if (idx === undefined) continue;
    const target = photos[idx];
    const updated = applySyncSettings(sourceRecord, target, syncGroups);
    if (updated !== target) {
      photos[idx] = updated;
      orderedTargets.push(updated);
    }
  }
  if (!orderedTargets.length) return;
  const historyByPhoto = { ...s.historyByPhoto };
  const published = publishPhotoChanges(s.photos, photos, sourceIndex, historyByPhoto, sourceEdit, undefined, true);
  if (!published) return;
  // Preserve click-time target order in returned targets.
  const byPath = new Map(published.targets.map((p) => [p.path, p] as const));
  return {
    ...published,
    sourceRecord,
    targets: orderedTargets.map((t) => byPath.get(t.path) ?? t),
  };
}

function publishPhotoChanges(
  previous: PhotoRecord[], photos: PhotoRecord[], sourceIndex: number,
  historyByPhoto: ReturnType<typeof editorStore.getState>['historyByPhoto'],
  edit: PhotoEditSnapshot, field?: string, batch = false,
) {
  const targets: PhotoRecord[] = [];
  const touchedPaths: string[] = [];
  const sourcePath = photos[sourceIndex]?.path;
  if (sourcePath) touchedPaths.push(sourcePath);
  photos.forEach((after, index) => {
    const before = previous[index];
    if (index === sourceIndex || before === after) return;
    targets.push(after);
    touchedPaths.push(after.path);
    const history = historyByPhoto[before.path] ?? createInitialHistory(photoEditSnapshot(before));
    historyByPhoto[before.path] = pushHistoryStep(history, {
      ...photoEditSnapshot(after), label: '同步配置',
      field: batch ? 'syncSettings' : field && `sync:${field}`,
      manualSync: manualChange(before, after),
    }, !batch);
  });
  const boundedHistory = enforceTotalHistoryManualByteBudget(historyByPhoto, sourcePath);
  editorStore.setState({ photos, historyByPhoto: boundedHistory });
  if (touchedPaths.length) editorActions.bumpCommitSeqs(touchedPaths);
  projectPersistence.markDirty(editorStore.getState().activeProjectPath);
  if (!targets.length) return;
  const epochs = invalidateSyncTargets(targets.map((target) => target.path));
  return { source: edit, targets, epochs };
}
