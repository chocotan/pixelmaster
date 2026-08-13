import { useCallback, useEffect, useRef } from "react";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  exportCurrent,
  confirmRegionAnalysisEvent,
  removePhoto,
  getThumbnail,
  rendererStatus,
  retryRenderer,
  IMAGE_FILTERS,
  importFiles,
  loadProject,
  newProject,
  saveProject,
  selectPhoto,
  startupExport,
  startupFile,
  startupTab,
  startupSave,
  startupSet,
} from "../api/ipc";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { expandPaths } from "../api/ipc";
import { useStore } from "../store";
import type {
  AIContext,
  PhotoMeta,
  SelectionFailure,
  SelectPhotoOutcome,
  SelectResult,
} from "../types";

interface AnalysisCompletedPayload {
  index: number;
  photoPath: string;
  sourceKey: string;
  revision: number;
  ai: AIContext;
}

function flushProject(path: string) {
  const state = useStore.getState();
  const hasLoadedSource = state.source !== null && state.currentIndex >= 0;
  const currentIndex = hasLoadedSource ? state.currentIndex : null;
  const photoPath =
    currentIndex === null ? null : (state.photos[currentIndex]?.path ?? null);
  const params = hasLoadedSource
    ? { ...state.params, zoom: 1, panX: 0, panY: 0 }
    : null;
  const curves = hasLoadedSource ? state.curves : null;
  return saveProject(
    path,
    currentIndex,
    photoPath,
    state.activeInstanceId,
    params,
    curves,
  );
}

/** Library + project flows: import, switch, open/create project, autosave, export. */
export function useImageLoader(afterLoad: () => void) {
  const selectRequest = useRef(0);
  const projectOperation = useRef<Promise<void>>(Promise.resolve());
  const pendingAnalysis = useRef<AnalysisCompletedPayload | null>(null);
  const selectedSourceKey = useRef<string | null>(null);
  const enqueueProjectOperation = useCallback(
    (operation: () => Promise<void>) => {
      const queued = projectOperation.current.then(operation);
      projectOperation.current = queued.catch(() => {});
      return queued;
    },
    [],
  );
  const consumePendingAnalysis = useCallback(async () => {
    const payload = pendingAnalysis.current;
    if (!payload) return;
    const matchesCurrentSelection = () => {
      const state = useStore.getState();
      return (
        payload.index === state.currentIndex &&
        state.photos[payload.index]?.path === payload.photoPath &&
        payload.sourceKey === selectedSourceKey.current &&
        payload.revision === state.regionRevision &&
        state.source !== null
      );
    };
    if (!matchesCurrentSelection()) return;
    let confirmed = false;
    try {
      confirmed = await confirmRegionAnalysisEvent(
        payload.index,
        payload.photoPath,
        payload.sourceKey,
        payload.revision,
      );
    } catch {
      confirmed = false;
    }
    if (pendingAnalysis.current !== payload) return;
    if (!confirmed || !matchesCurrentSelection()) {
      pendingAnalysis.current = null;
      return;
    }
    pendingAnalysis.current = null;
    const state = useStore.getState();
    state.replaceAIKeepingTarget(payload.ai);
    state.bumpRenderRevision();
  }, []);

  /** fetch embedded-preview thumbnails lazily, one objectURL per photo */
  const fetchThumb = useCallback((index: number, path: string) => {
    getThumbnail(path)
      .then((buf) => {
        const url = URL.createObjectURL(
          new Blob([buf], { type: "image/jpeg" }),
        );
        const state = useStore.getState();
        if (state.photos[index]?.path !== path) {
          URL.revokeObjectURL(url);
          return;
        }
        state.setThumb(index, url);
      })
      .catch(() => {});
  }, []);

  const publishSelection = useCallback(
    (result: SelectResult) => {
      const state = useStore.getState();
      selectedSourceKey.current = result.sourceKey;
      state.setCurrentIndex(result.index);
      state.setSource(result.info, result.sourceKey);
      state.loadPhotoState(result.params, result.curves);
      state.setRegionRevision(result.regionRevision);
      state.loadAIState(result.ai, result.activeInstanceId, result.params.activeFace);
      state.setPerf(0, 0);
      afterLoad();
      void consumePendingAnalysis();
    },
    [afterLoad, consumePendingAnalysis],
  );

  const publishSelectionFailure = useCallback(
    (failure: SelectionFailure): "unavailable" | "source-file" | "selection-runtime" => {
      const state = useStore.getState();
      selectedSourceKey.current = null;
      pendingAnalysis.current = null;
      state.setCurrentIndex(failure.index);
      state.setSource(null);
      state.setRegionRevision(0);
      state.loadAIState(null, null, -1);
      if (failure.kind === "renderer-unavailable") {
        state.setPhotoSelectionError("");
        state.setRendererUnavailable("渲染器进程已停止，当前照片与调整已保留。");
        return "unavailable";
      }
      state.setRendererReady();
      if (failure.kind === "source-file") {
        state.setPhotoSelectionError("");
        state.markBroken(failure.index);
      } else {
        state.setPhotoSelectionError(failure.message || "照片加载流程失败，请重试。");
      }
      console.warn("photo selection failed", failure.message);
      return failure.kind;
    },
    [],
  );

  const select = useCallback(
    async (index: number, recoveringRenderer = false) => {
      const rendererState = useStore.getState().rendererUiState;
      if (!recoveringRenderer && rendererState !== "ready") return;
      const request = ++selectRequest.current;
      pendingAnalysis.current = null;
      selectedSourceKey.current = null;
      useStore.getState().setLoading(true);
      await enqueueProjectOperation(async () => {
        try {
          if (request !== selectRequest.current) return;
          if (!recoveringRenderer && useStore.getState().rendererUiState !== "ready") return;
          const currentProjectPath = useStore.getState().projectPath;
          if (currentProjectPath) {
            await flushProject(currentProjectPath);
            if (request !== selectRequest.current) return;
            if (!recoveringRenderer && useStore.getState().rendererUiState !== "ready") return;
          }
          const expectedPhotoPath = useStore.getState().photos[index]?.path;
          if (!expectedPhotoPath) return;
          const outcome: SelectPhotoOutcome = await selectPhoto(index, expectedPhotoPath);
          if (request !== selectRequest.current) return;
          if (outcome.status === "selected") {
            publishSelection(outcome.result);
          } else {
            publishSelectionFailure(outcome.failure);
          }
        } catch (reason) {
          if (request !== selectRequest.current) return;
          console.warn("select_photo command failed", reason);
          try {
            const status = await rendererStatus();
            if (request !== selectRequest.current) return;
            if (status.state === "unavailable") {
              const retainedIndex = useStore.getState().currentIndex;
              publishSelectionFailure({
                index: retainedIndex >= 0 ? retainedIndex : index,
                kind: "renderer-unavailable",
                message: String(reason),
              });
              return;
            }
          } catch (statusReason) {
            console.warn("renderer_status failed after selection transport error", statusReason);
          }
          publishSelectionFailure({
            index,
            kind: "selection-runtime",
            message: String(reason),
          });
        } finally {
          if (request === selectRequest.current) {
            useStore.getState().setLoading(false);
          }
        }
      });
    },
    [enqueueProjectOperation, publishSelection, publishSelectionFailure],
  );

  const importPaths = useCallback(
    async (paths: string[]) => {
      if (useStore.getState().rendererUiState !== "ready") return;
      if (!paths.length) return;
      const request = ++selectRequest.current;
      pendingAnalysis.current = null;
      selectedSourceKey.current = null;
      useStore.getState().setLoading(true);
      let metas: PhotoMeta[] = [];
      try {
        await enqueueProjectOperation(async () => {
          if (
            request !== selectRequest.current ||
            useStore.getState().rendererUiState !== "ready"
          ) {
            return;
          }
          metas = await importFiles(paths);
          if (request !== selectRequest.current) return;
          useStore.getState().addPhotos(metas);
          for (const meta of metas) fetchThumb(meta.index, meta.path);
        });
        if (request !== selectRequest.current || !metas.length) return;
        await select(metas[metas.length - 1].index);
      } finally {
        if (request === selectRequest.current)
          useStore.getState().setLoading(false);
      }
    },
    [enqueueProjectOperation, fetchThumb, select],
  );

  const openFiles = useCallback(async () => {
    const paths = await open({ multiple: true, filters: IMAGE_FILTERS });
    if (paths) importPaths(Array.isArray(paths) ? paths : [paths]);
  }, [importPaths]);

  const openProjectPath = useCallback(
    async (path: string) => {
      if (useStore.getState().rendererUiState !== "ready") return;
      const request = ++selectRequest.current;
      pendingAnalysis.current = null;
      selectedSourceKey.current = null;
      useStore.getState().setLoading(true);
      await enqueueProjectOperation(async () => {
        try {
          if (
            request !== selectRequest.current ||
            useStore.getState().rendererUiState !== "ready"
          ) {
            return;
          }
          const currentProjectPath = useStore.getState().projectPath;
          if (currentProjectPath) {
            await flushProject(currentProjectPath);
            if (
              request !== selectRequest.current ||
              useStore.getState().rendererUiState !== "ready"
            ) {
              return;
            }
          }
          const r = await loadProject(path);
          const st = useStore.getState();
          st.resetAll();
          st.setPhotos(r.photos.map((m) => ({ ...m })));
          for (const m of r.photos) fetchThumb(m.index, m.path);
          const name =
            path
              .split("/")
              .pop()
              ?.replace(/\.pmp$/i, "") ?? path;
          st.setProject(path, name);
          st.setView("editor");
          if (r.select) {
            publishSelection(r.select);
          } else if (r.failure) {
            publishSelectionFailure(r.failure);
          } else {
            st.setCurrentIndex(-1);
            st.setSource(null);
            st.setRegionRevision(0);
            st.loadAIState(null, null, -1);
          }
        } catch (e) {
          if (request === selectRequest.current) alert(`打开工程失败: ${e}`);
        } finally {
          if (request === selectRequest.current)
            useStore.getState().setLoading(false);
        }
      });
    },
    [enqueueProjectOperation, fetchThumb, publishSelection, publishSelectionFailure],
  );

  const createProject = useCallback(
    async (name: string) => {
      if (useStore.getState().rendererUiState !== "ready") return;
      const request = ++selectRequest.current;
      pendingAnalysis.current = null;
      selectedSourceKey.current = null;
      useStore.getState().setLoading(true);
      await enqueueProjectOperation(async () => {
        try {
          if (
            request !== selectRequest.current ||
            useStore.getState().rendererUiState !== "ready"
          ) {
            return;
          }
          const currentProjectPath = useStore.getState().projectPath;
          if (currentProjectPath) {
            await flushProject(currentProjectPath);
            if (
              request !== selectRequest.current ||
              useStore.getState().rendererUiState !== "ready"
            ) {
              return;
            }
          }
          const path = await newProject(name);
          const st = useStore.getState();
          st.resetAll();
          st.setPhotos([]);
          st.setCurrentIndex(-1);
          st.setSource(null);
          st.setRegionRevision(0);
          st.setProject(path, name);
          st.setView("editor");
        } finally {
          if (request === selectRequest.current)
            useStore.getState().setLoading(false);
        }
      });
    },
    [enqueueProjectOperation],
  );

  const backToHome = useCallback(async () => {
    if (useStore.getState().rendererUiState !== "ready") return;
    const request = ++selectRequest.current;
    pendingAnalysis.current = null;
    selectedSourceKey.current = null;
    useStore.getState().setLoading(true);
    try {
      await enqueueProjectOperation(async () => {
        if (
          request !== selectRequest.current ||
          useStore.getState().rendererUiState !== "ready"
        ) {
          return;
        }
        try {
          const currentProjectPath = useStore.getState().projectPath;
          if (currentProjectPath) await flushProject(currentProjectPath);
          if (
            request !== selectRequest.current ||
            useStore.getState().rendererUiState !== "ready"
          ) {
            return;
          }
          pendingAnalysis.current = null;
          selectedSourceKey.current = null;
          useStore.getState().setView("home");
        } catch (error) {
          if (request === selectRequest.current)
            alert(`保存工程失败: ${error}`);
        } finally {
          if (request === selectRequest.current)
            useStore.getState().setLoading(false);
        }
      });
    } catch {
      // The queued operation owns user-visible error handling.
    }
  }, [enqueueProjectOperation]);

  /** remove photo from project; backend returns refreshed list + selection */
  const removePhotoAt = useCallback(
    async (index: number) => {
      if (useStore.getState().rendererUiState !== "ready") return;
      const expectedPhotoPath = useStore.getState().photos[index]?.path;
      if (!expectedPhotoPath) return;
      const request = ++selectRequest.current;
      pendingAnalysis.current = null;
      selectedSourceKey.current = null;
      useStore.getState().setLoading(true);
      await enqueueProjectOperation(async () => {
        try {
          if (
            request !== selectRequest.current ||
            useStore.getState().rendererUiState !== "ready"
          ) {
            return;
          }
          const currentProjectPath = useStore.getState().projectPath;
          if (currentProjectPath) {
            await flushProject(currentProjectPath);
            if (
              request !== selectRequest.current ||
              useStore.getState().rendererUiState !== "ready"
            ) {
              return;
            }
          }
          const r = await removePhoto(index, expectedPhotoPath);
          const st = useStore.getState();
          st.setPhotos(r.photos.map((m) => ({ ...m })));
          for (const m of r.photos) fetchThumb(m.index, m.path);
          if (r.select) {
            publishSelection(r.select);
          } else if (r.failure) {
            publishSelectionFailure(r.failure);
          } else {
            st.setCurrentIndex(-1);
            st.setSource(null);
            st.setRegionRevision(0);
            st.loadAIState(null, null, -1);
          }
        } finally {
          if (request === selectRequest.current)
            useStore.getState().setLoading(false);
        }
      });
    },
    [enqueueProjectOperation, fetchThumb, publishSelection, publishSelectionFailure],
  );

  const retryCurrentRenderer = useCallback(async () => {
    const initial = useStore.getState();
    if (initial.rendererUiState !== "unavailable") return;
    const index = initial.currentIndex;
    const expectedPhotoPath = initial.photos[index]?.path;
    if (index < 0 || !expectedPhotoPath) return;
    const request = ++selectRequest.current;
    pendingAnalysis.current = null;
    selectedSourceKey.current = null;
    initial.setRendererRetrying();
    initial.setLoading(true);
    await enqueueProjectOperation(async () => {
      try {
        const stillExpected = () => {
          const state = useStore.getState();
          return (
            request === selectRequest.current &&
            state.currentIndex === index &&
            state.photos[index]?.path === expectedPhotoPath
          );
        };
        if (!stillExpected()) return;
        const status = await retryRenderer(index, expectedPhotoPath);
        if (!stillExpected()) return;
        if (status.state !== "ready") {
          throw new Error(`unexpected renderer state: ${status.state}`);
        }
        const current = useStore.getState();
        if (current.source === null) {
          const outcome: SelectPhotoOutcome = await selectPhoto(index, expectedPhotoPath);
          if (!stillExpected()) return;
          if (outcome.status === "selected") {
            if (outcome.result.index !== index) throw new Error("recovery selected another photo");
            publishSelection(outcome.result);
          } else {
            publishSelectionFailure(outcome.failure);
          }
        } else {
          current.bumpRenderRevision();
        }
      } catch (reason) {
        if (request !== selectRequest.current) return;
        console.warn("retry_renderer failed", reason);
        useStore
          .getState()
          .setRendererUnavailable("渲染器仍无法启动。请检查显卡驱动后再次重试。");
      } finally {
        if (request === selectRequest.current) useStore.getState().setLoading(false);
      }
    });
  }, [enqueueProjectOperation, publishSelection, publishSelectionFailure]);

  const exportJpeg = useCallback(async () => {
    const st = useStore.getState();
    const cur = st.photos[st.currentIndex];
    if (!cur) return;
    const base = cur.name.replace(/\.[^.]+$/, "");
    const path = await save({
      defaultPath: `${base}_pixelmaster.jpg`,
      filters: [{ name: "JPEG", extensions: ["jpg"] }],
    });
    if (!path) return;
    st.setLoading(true);
    try {
      await exportCurrent(
        path,
        92,
        cur.path,
        { ...st.params, zoom: 1, panX: 0, panY: 0 },
        st.activeInstanceId,
      );
    } catch (e) {
      alert(`导出失败: ${e}`);
    } finally {
      useStore.getState().setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!isTauri()) return;

    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<AnalysisCompletedPayload>(
      "region-analysis-completed",
      (event) => {
        pendingAnalysis.current = event.payload;
        void consumePendingAnalysis();
      },
    )
      .then((cleanup) => {
        if (disposed) cleanup();
        else unlisten = cleanup;
      })
      .catch((error) =>
        console.error("region analysis listener failed", error),
      );
    return () => {
      disposed = true;
      unlisten?.();
      pendingAnalysis.current = null;
    };
  }, [consumePendingAnalysis]);

  // ---- autosave: any params/curve/photos/selection change -> debounced write
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let prev = {
      params: useStore.getState().params,
      curve: useStore.getState().curves,
      photos: useStore.getState().photos,
      current: useStore.getState().currentIndex,
      regionRevision: useStore.getState().regionRevision,
      ai: useStore.getState().ai,
      activeFace: useStore.getState().activeFace,
      activeInstanceId: useStore.getState().activeInstanceId,
    };
    const unsub = useStore.subscribe((s) => {
      const changed =
        s.params !== prev.params ||
        s.curves !== prev.curve ||
        s.photos !== prev.photos ||
        s.currentIndex !== prev.current ||
        s.regionRevision !== prev.regionRevision ||
        s.ai !== prev.ai ||
        s.activeFace !== prev.activeFace ||
        s.activeInstanceId !== prev.activeInstanceId;
      prev = {
        params: s.params,
        curve: s.curves,
        photos: s.photos,
        current: s.currentIndex,
        regionRevision: s.regionRevision,
        ai: s.ai,
        activeFace: s.activeFace,
        activeInstanceId: s.activeInstanceId,
      };
      if (!changed || !s.projectPath) return;
      if (timer) clearTimeout(timer);
      const projectPath = s.projectPath;
      timer = setTimeout(() => {
        void enqueueProjectOperation(async () => {
          if (useStore.getState().projectPath === projectPath) {
            await flushProject(projectPath);
          }
        }).catch(() => {});
      }, 1000);
    });
    return () => {
      unsub();
      if (timer) clearTimeout(timer);
    };
  }, [enqueueProjectOperation]);

  // ---- drag & drop (PixCake semantics):
  // home blank area -> new project named after first folder/photo;
  // home project card -> append to that project; editor -> append to current.
  const handleDrop = useCallback(
    async (rawPaths: string[], x: number, y: number) => {
      if (useStore.getState().loading) return;
      const files = await expandPaths(rawPaths);
      if (!files.length) return;
      const st = useStore.getState();
      if (st.view === "editor") {
        await importPaths(files);
        return;
      }
      const el = document
        .elementFromPoint(x, y)
        ?.closest("[data-project-path]");
      const target = el?.getAttribute("data-project-path");
      if (target) {
        await openProjectPath(target);
        await importPaths(files);
      } else {
        const base =
          (rawPaths[0] ?? "未命名").split("/").filter(Boolean).pop() ??
          "未命名";
        const name = base.replace(/\.[^.]+$/, "") || "未命名";
        await createProject(name);
        await importPaths(files);
      }
    },
    [importPaths, openProjectPath, createProject],
  );

  useEffect(() => {
    if (!isTauri()) return;

    let unlisten: (() => void) | undefined;
    getCurrentWebviewWindow()
      .onDragDropEvent((ev) => {
        const p = ev.payload;
        if (p.type === "drop") {
          window.dispatchEvent(
            new CustomEvent("pm-drag", { detail: { active: false } }),
          );
          handleDrop(p.paths, p.position.x, p.position.y);
        } else if (p.type === "leave") {
          window.dispatchEvent(
            new CustomEvent("pm-drag", { detail: { active: false } }),
          );
        } else {
          window.dispatchEvent(
            new CustomEvent("pm-drag", {
              detail: { active: true, x: p.position.x, y: p.position.y },
            }),
          );
        }
      })
      .then((u) => (unlisten = u));
    return () => unlisten?.();
  }, [handleDrop]);

  // register the switcher used by cross-photo undo/redo
  useEffect(() => {
    useStore.getState().setPhotoSwitcher(select);
    return () => useStore.getState().setPhotoSwitcher(null);
  }, [select]);

  useEffect(() => {
    if (!isTauri()) return;

    startupTab().then((tab) => {
      if (tab === "develop" || tab === "local" || tab === "beauty") {
        useStore.getState().setRightTab(tab);
      }
    });
    startupSet().then((spec) => {
      if (!spec) return;
      // PM_SET="faceSlim=60,eyeSize=30" — applied once after load settles
      setTimeout(() => {
        const st = useStore.getState();
        for (const kv of spec.split(",")) {
          const [k, v] = kv.split("=");
          const n = Number(v);
          if (k && Number.isFinite(n) && k in st.params) {
            st.setParam(k as never, n as never);
          }
        }
        // PM_SET + PM_EXPORT: 等参数重渲后覆盖导出，便于无头 A/B 回归
        setTimeout(async () => {
          const ep = await startupExport();
          const current = useStore.getState();
          const photoPath = current.photos[current.currentIndex]?.path;
          if (ep && photoPath) {
            await exportCurrent(
              ep,
              92,
              photoPath,
              { ...current.params, zoom: 1, panX: 0, panY: 0 },
              current.activeInstanceId,
            );
          }
        }, 1500);
      }, 5000);
    });
    startupFile().then(async (p) => {
      if (!p) return;
      const paths = p.split(";").filter(Boolean);
      if (paths.length === 1 && paths[0].toLowerCase().endsWith(".pmp")) {
        await openProjectPath(paths[0]);
      } else {
        await importPaths(paths);
        const sp = await startupSave();
        if (sp) await flushProject(sp);
        const ep = await startupExport();
        const current = useStore.getState();
        const photoPath = current.photos[current.currentIndex]?.path;
        if (ep && photoPath) {
          await exportCurrent(
            ep,
            92,
            photoPath,
            { ...current.params, zoom: 1, panX: 0, panY: 0 },
            current.activeInstanceId,
          );
        }
        useStore.getState().setView("editor");
      }
    });
  }, [importPaths, openProjectPath]);

  return {
    openFiles,
    select,
    openProjectPath,
    createProject,
    backToHome,
    exportJpeg,
    removePhotoAt,
    retryCurrentRenderer,
  };
}
