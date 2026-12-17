import type { PhotoRecord } from '../types/editor';
import {
  applySyncSettings,
  resolveSyncTargetIndices,
  type SyncGroups,
  type SyncScope,
} from '../utils/syncSettings';

export interface ActiveSyncContext {
  autoSync: boolean;
  syncScope: SyncScope;
  syncGroups: SyncGroups;
  selectedIndices: ReadonlySet<number>;
}

/**
 * Update the active photo in `photos` with `patch`, and when auto-sync is enabled
 * propagate either a custom per-target patch or full `applySyncSettings` groups to all
 * resolved sync targets.
 */
export function updateActivePhotoWithSync(
  photos: PhotoRecord[],
  activeIndex: number,
  patch: Partial<PhotoRecord>,
  sync: ActiveSyncContext,
  options?: {
    /** Restrict propagation to a single SyncGroups key (e.g. 'manual' | 'localMasks'). */
    requiredGroup?: keyof SyncGroups;
    /** Custom target transformer; defaults to `applySyncSettings` with `groupsOverride ?? sync.syncGroups`. */
    applyToTarget?: (updatedSource: PhotoRecord, target: PhotoRecord) => PhotoRecord;
    /** Optional sync groups mask override when using default `applySyncSettings`. */
    groupsOverride?: SyncGroups;
  },
): PhotoRecord[] {
  const curItem = photos[activeIndex];
  if (!curItem) return photos;
  const updatedSource: PhotoRecord = { ...curItem, ...patch };
  const groupEnabled = options?.requiredGroup ? sync.syncGroups[options.requiredGroup] : true;
  if (!sync.autoSync || !groupEnabled || photos.length <= 1) {
    return photos.map((item, i) => (i === activeIndex ? updatedSource : item));
  }
  const targets = new Set(
    resolveSyncTargetIndices(photos.length, activeIndex, sync.syncScope, sync.selectedIndices),
  );
  if (targets.size === 0) {
    return photos.map((item, i) => (i === activeIndex ? updatedSource : item));
  }
  const transform =
    options?.applyToTarget ??
    ((src: PhotoRecord, dst: PhotoRecord) =>
      applySyncSettings(src, dst, options?.groupsOverride ?? sync.syncGroups));
  return photos.map((item, i) =>
    i === activeIndex ? updatedSource : targets.has(i) ? transform(updatedSource, item) : item,
  );
}
