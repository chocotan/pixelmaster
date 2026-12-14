import React, { Suspense } from "react";
import { hasActiveHdr } from "../../../shared/exportTypes";
import { pathBasename } from "../../utils/platform";
import { editorActions, useEditorStore } from "../../store/editorStore";
import type { BatchExportRequest } from "../../components/BatchExportModal";

const BatchExportModal = React.lazy(() =>
  import('../../components/BatchExportModal').then((m) => ({ default: m.BatchExportModal })),
);
const SyncSettingsModal = React.lazy(() =>
  import('../../components/SyncSettingsModal').then((m) => ({ default: m.SyncSettingsModal })),
);

interface DialogActions {
  executeSyncSettings: () => void;
  handleExport: (request: BatchExportRequest) => void;
  showToast: (message: string) => void;
}

export function WorkspaceDialogs({executeSyncSettings, handleExport, showToast}: DialogActions) {
  const photos = useEditorStore(s => s.photos);
  const activeIndex = useEditorStore(s => s.activeIndex);
  const selectedPhotoIndices = useEditorStore(s => s.selectedPhotoIndices);
  const autoSync = useEditorStore(s => s.autoSync);
  const params = useEditorStore(s => s.params);
  const syncOpen = useEditorStore(s => s.syncOpen);
  const syncScope = useEditorStore(s => s.syncScope);
  const syncGroups = useEditorStore(s => s.syncGroups);
  const exportOpen = useEditorStore(s => s.exportOpen);
  const exporting = useEditorStore(s => s.exporting);
  const exportProgress = useEditorStore(s => s.exportProgress);
  const tasks = useEditorStore(s => s.tasks);
  const activePhoto = photos[activeIndex];
  const {setSyncScope, setSyncGroups, setAutoSync, setSyncOpen, setExportOpen} = editorActions;
  return (
    <>
      {syncOpen && (
        <Suspense fallback={null}>
          <SyncSettingsModal
            open={syncOpen}
            sourceName={activePhoto ? pathBasename(activePhoto.path) : ''}
            totalPhotos={photos.length}
            activeIndex={activeIndex}
            selectedOtherCount={
              Array.from(selectedPhotoIndices).filter(
                (i) => i !== activeIndex && i >= 0 && i < photos.length,
              ).length
            }
            followingCount={activeIndex >= 0 ? Math.max(0, photos.length - 1 - activeIndex) : 0}
            scope={syncScope}
            groups={syncGroups}
            autoSync={autoSync}
            onScopeChange={setSyncScope}
            onGroupsChange={setSyncGroups}
            onAutoSyncChange={(enabled) => {
              setAutoSync(enabled);
              showToast(
                enabled ? '已开启自动同步：后续修改将自动同步至目标照片' : '已关闭自动同步',
              );
            }}
            onConfirm={executeSyncSettings}
            onClose={() => setSyncOpen(false)}
          />
        </Suspense>
      )}

      {exportOpen && (
        <Suspense fallback={null}>
          <BatchExportModal
            open={exportOpen}
            activePhotoPath={activePhoto?.path ?? null}
            photoCount={photos.length}
            selectedCount={selectedPhotoIndices.size}
            hdrReady={{
              current: Boolean(params && hasActiveHdr(params)),
              selected: selectedPhotoIndices.size > 0 && [...selectedPhotoIndices].every((index) => {
                const photo = photos[index];
                return Boolean(photo && hasActiveHdr(photo.path === activePhoto?.path && params ? params : photo.params));
              }),
              all: photos.length > 0 && photos.every((photo) =>
                hasActiveHdr(photo.path === activePhoto?.path && params ? params : photo.params)),
            }}
            exporting={exporting}
            progressText={exportProgress}
            tasks={tasks}
            onClose={() => setExportOpen(false)}
            onExport={(opts) => void handleExport(opts)}
          />
        </Suspense>
      )}
    </>
  );
}
