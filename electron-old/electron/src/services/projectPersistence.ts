import { editorActions, editorStore } from '../store/editorStore';
import type { PhotoMetaState, PhotoRecord } from '../types/editor';

export interface ProjectSavePayload {
  current: number;
  photos: PhotoRecord[];
  photoMetaMap?: Record<string, PhotoMetaState>;
}

const DEFAULT_DEBOUNCE_MS = 600;

class ProjectSaveCoordinator {
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;
  private debounceProjectPath: string | null = null;
  private inFlightWrite: Promise<void> = Promise.resolve();
  private activeProjectKey: string | null = null;
  private dirtySeq = 0;
  private savedSeq = 0;
  private unsavedWorkspaceDirty = false;

  /** Bind the coordinator to a freshly opened, created, or cleared project baseline. */
  bindProject(projectPath: string | null, clean = true): void {
    if (this.activeProjectKey !== projectPath) {
      this.cancelDebounce();
      this.activeProjectKey = projectPath;
      this.dirtySeq += 1;
      if (clean) {
        this.savedSeq = this.dirtySeq;
        this.unsavedWorkspaceDirty = false;
      }
    } else if (clean) {
      this.savedSeq = this.dirtySeq;
      if (projectPath === null) this.unsavedWorkspaceDirty = false;
    }
  }

  /** Record a committed state change so close/save knows whether persistence is required. */
  markDirty(projectPath: string | null): void {
    if (this.activeProjectKey !== projectPath) {
      this.activeProjectKey = projectPath;
    }
    this.dirtySeq += 1;
    if (projectPath === null) {
      this.unsavedWorkspaceDirty = true;
    }
  }

  isProjectDirty(projectPath: string | null): boolean {
    if (projectPath === null) {
      return this.unsavedWorkspaceDirty;
    }
    return this.activeProjectKey === projectPath && this.dirtySeq !== this.savedSeq;
  }

  hasUnsavedWorkspaceEdits(): boolean {
    const state = editorStore.getState();
    if (state.activeProjectPath !== null || state.photos.length === 0) return false;
    if (this.unsavedWorkspaceDirty) return true;
    return state.photos.some((photo) => {
      const history = state.historyByPhoto[photo.path];
      return Boolean(
        (history && history.cursor > 0) ||
        photo.manualLiquify ||
        photo.manualRepair ||
        photo.dcpProfilePath,
      );
    });
  }

  cancelDebounce(projectPath?: string | null): void {
    if (this.debounceTimer === null) return;
    if (projectPath !== undefined && this.debounceProjectPath !== projectPath) return;
    clearTimeout(this.debounceTimer);
    this.debounceTimer = null;
    this.debounceProjectPath = null;
  }

  scheduleDebouncedSave(
    projectPath: string,
    onError: (err: unknown) => void = (err) => editorActions.setErrorMsg(String(err)),
    delayMs = DEFAULT_DEBOUNCE_MS,
  ): void {
    this.markDirty(projectPath);
    this.cancelDebounce();
    this.debounceProjectPath = projectPath;
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = null;
      this.debounceProjectPath = null;
      const current = editorStore.getState();
      if (current.activeProjectPath !== projectPath) return;
      void this.saveNow(projectPath).catch(onError);
    }, delayMs);
  }

  /**
   * Cancel any pending debounce timer, wait for previously dispatched writes,
   * and persist the latest committed project record with confirmation.
   */
  async saveNow(projectPath: string, explicitPayload?: ProjectSavePayload): Promise<void> {
    this.cancelDebounce(projectPath);
    const run = this.inFlightWrite.catch(() => {}).then(async () => {
      const state = editorStore.getState();
      if (!explicitPayload && state.activeProjectPath !== projectPath) {
        return;
      }
      const capturedSeq = this.activeProjectKey === projectPath ? this.dirtySeq : -1;
      const payload = explicitPayload ?? {
        current: state.activeIndex,
        photos: state.photos,
        photoMetaMap: state.photoMetaMap,
      };
      const json = JSON.stringify({
        version: 2,
        current: payload.current,
        photos: payload.photos,
        meta: payload.photoMetaMap ?? {},
      });
      const result = await window.pixelmaster.saveProject(projectPath, json);
      if (result === false) {
        throw new Error(`保存工程失败: ${projectPath}`);
      }
      // An older project write finishing late must never clear a newer project's dirty flag.
      if (this.activeProjectKey === projectPath && capturedSeq >= 0 && this.dirtySeq === capturedSeq) {
        this.savedSeq = capturedSeq;
      }
    });
    this.inFlightWrite = run.catch(() => {});
    await run;
  }

  reset(): void {
    this.cancelDebounce();
    this.inFlightWrite = Promise.resolve();
    this.activeProjectKey = null;
    this.dirtySeq = 0;
    this.savedSeq = 0;
    this.unsavedWorkspaceDirty = false;
  }
}

export const projectPersistence = new ProjectSaveCoordinator();
