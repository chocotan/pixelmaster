import { useCallback, useEffect, useRef } from "react";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  exportCurrent,
  setFaceData,
  removePhoto,
  getThumbnail,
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
import { expandPaths } from "../api/ipc";
import { useStore } from "../store";

/** normalize faces to uv space and upload to the engine skin mask */
interface AiLike {
  faces: {
    bbox: number[];
    kps: number[][];
    regions?: { eyeL: number[]; eyeR: number[]; mouth: number[] } | null;
    skinTone?: number[];
  }[];
}

function pushFaceData(
  ai: AiLike | null,
  info: { width: number; height: number },
  photoPath: string,
) {
  const faces = (ai?.faces ?? []).slice(0, 8).map((f) => {
    const out = new Array<number>(32).fill(0);
    out[0] = f.bbox[0] / info.width;
    out[1] = f.bbox[1] / info.height;
    out[2] = f.bbox[2] / info.width;
    out[3] = f.bbox[3] / info.height;
    f.kps.slice(0, 5).forEach((kp, i) => {
      out[4 + i * 2] = kp[0] / info.width;
      out[5 + i * 2] = kp[1] / info.height;
    });
    if (f.regions) {
      const put = (off: number, vals: number[]) =>
        vals.forEach((v, i) => (out[off + i] = v / (i % 2 === 0 || i < 2 ? info.width : info.height)));
      // eye/嘴半径用宽度归一
      out[16] = f.regions.eyeL[0] / info.width;
      out[17] = f.regions.eyeL[1] / info.height;
      out[18] = f.regions.eyeL[2] / info.width;
      out[20] = f.regions.eyeR[0] / info.width;
      out[21] = f.regions.eyeR[1] / info.height;
      out[22] = f.regions.eyeR[2] / info.width;
      out[24] = f.regions.mouth[0] / info.width;
      out[25] = f.regions.mouth[1] / info.height;
      out[26] = f.regions.mouth[2] / info.width;
      out[27] = f.regions.mouth[3] / info.width;
      void put;
    }
    const tone = f.skinTone;
    if (
      tone?.length === 3 &&
      tone.every((v) => Number.isFinite(v) && v >= 0 && v <= 1) &&
      tone[0] + tone[1] + tone[2] > 0.15
    ) {
      out[28] = tone[0];
      out[29] = tone[1];
      out[30] = tone[2];
      out[31] = 1;
    }
    return out;
  });
  setFaceData(faces, photoPath).catch(() => {});
}

/** Library + project flows: import, switch, open/create project, autosave, export. */
export function useImageLoader(afterLoad: () => void) {
  const selectRequest = useRef(0);
  /** fetch embedded-preview thumbnails lazily, one objectURL per photo */
  const fetchThumb = useCallback((index: number, path: string) => {
    getThumbnail(path)
      .then((buf) => {
        const url = URL.createObjectURL(new Blob([buf], { type: "image/jpeg" }));
        useStore.getState().setThumb(index, url);
      })
      .catch(() => {});
  }, []);

  const select = useCallback(
    async (index: number) => {
      const request = ++selectRequest.current;
      const st = useStore.getState();
      st.setLoading(true);
      try {
        const r = await selectPhoto(index);
        if (request !== selectRequest.current) return;
        st.setCurrentIndex(index);
        st.setSource(r.info);
        st.loadPhotoState(r.params, r.curves);
        st.setAI(r.ai);
        const photoPath = useStore.getState().photos[index]?.path;
        if (photoPath) pushFaceData(r.ai, r.info, photoPath);
        st.setPerf(0, 0);
        afterLoad();
      } catch {
        if (request !== selectRequest.current) return;
        // 图片损坏/丢失：仍进入选中态，主视图与胶片带显示占位
        st.setCurrentIndex(index);
        st.setSource(null);
        st.markBroken(index);
      } finally {
        if (request === selectRequest.current) {
          useStore.getState().setLoading(false);
        }
      }
    },
    [afterLoad],
  );

  const importPaths = useCallback(
    async (paths: string[]) => {
      if (!paths.length) return;
      const metas = await importFiles(paths);
      useStore.getState().addPhotos(metas);
      for (const m of metas) fetchThumb(m.index, m.path);
      await select(metas[metas.length - 1].index);
    },
    [fetchThumb, select],
  );

  const openFiles = useCallback(async () => {
    const paths = await open({ multiple: true, filters: IMAGE_FILTERS });
    if (paths) importPaths(Array.isArray(paths) ? paths : [paths]);
  }, [importPaths]);

  const openProjectPath = useCallback(
    async (path: string) => {
      ++selectRequest.current;
      const st = useStore.getState();
      st.setLoading(true);
      try {
        const r = await loadProject(path);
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
          st.setCurrentIndex(r.select.index);
          st.setSource(r.select.info);
          st.loadPhotoState(r.select.params, r.select.curves);
          st.setAI(r.select.ai);
          const photoPath = r.photos[r.select.index]?.path;
          if (photoPath) pushFaceData(r.select.ai, r.select.info, photoPath);
          afterLoad();
        } else if (r.failedIndex !== null) {
          st.setCurrentIndex(r.failedIndex);
          st.setSource(null);
          st.setAI(null);
          st.markBroken(r.failedIndex);
        } else {
          st.setCurrentIndex(-1);
          st.setSource(null);
          st.setAI(null);
        }
      } catch (e) {
        alert(`打开工程失败: ${e}`);
      } finally {
        useStore.getState().setLoading(false);
      }
    },
    [afterLoad, fetchThumb],
  );

  const createProject = useCallback(
    async (name: string) => {
      ++selectRequest.current;
      const path = await newProject(name);
      const st = useStore.getState();
      st.resetAll();
      st.setPhotos([]);
      st.setCurrentIndex(-1);
      st.setSource(null);
      st.setProject(path, name);
      st.setView("editor");
    },
    [],
  );

  const backToHome = useCallback(() => {
    ++selectRequest.current;
    useStore.getState().setView("home");
  }, []);

  /** remove photo from project; backend returns refreshed list + selection */
  const removePhotoAt = useCallback(
    async (index: number) => {
      ++selectRequest.current;
      const st = useStore.getState();
      st.setLoading(true);
      try {
        const r = await removePhoto(index);
        st.setPhotos(r.photos.map((m) => ({ ...m })));
        for (const m of r.photos) fetchThumb(m.index, m.path);
        if (r.select) {
          st.setCurrentIndex(r.select.index);
          st.setSource(r.select.info);
          st.loadPhotoState(r.select.params, r.select.curves);
          st.setAI(r.select.ai);
          const photoPath = r.photos[r.select.index]?.path;
          if (photoPath) pushFaceData(r.select.ai, r.select.info, photoPath);
          afterLoad();
        } else if (r.failedIndex !== null) {
          st.setCurrentIndex(r.failedIndex);
          st.setSource(null);
          st.markBroken(r.failedIndex);
        } else {
          st.setCurrentIndex(-1);
          st.setSource(null);
        }
      } finally {
        useStore.getState().setLoading(false);
      }
    },
    [afterLoad, fetchThumb],
  );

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
      await exportCurrent(path, 92, cur.path);
    } catch (e) {
      alert(`导出失败: ${e}`);
    } finally {
      useStore.getState().setLoading(false);
    }
  }, []);

  // ---- autosave: any params/curve/photos/selection change -> debounced write
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    let prev = {
      params: useStore.getState().params,
      curve: useStore.getState().curves,
      photos: useStore.getState().photos,
      current: useStore.getState().currentIndex,
    };
    const unsub = useStore.subscribe((s) => {
      const changed =
        s.params !== prev.params ||
        s.curves !== prev.curve ||
        s.photos !== prev.photos ||
        s.currentIndex !== prev.current;
      prev = { params: s.params, curve: s.curves, photos: s.photos, current: s.currentIndex };
      if (!changed || !s.projectPath) return;
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => {
        const p = useStore.getState().projectPath;
        if (p) saveProject(p).catch(() => {});
      }, 1000);
    });
    return () => {
      unsub();
      if (timer) clearTimeout(timer);
    };
  }, []);

  // ---- drag & drop (PixCake semantics):
  // home blank area -> new project named after first folder/photo;
  // home project card -> append to that project; editor -> append to current.
  const handleDrop = useCallback(
    async (rawPaths: string[], x: number, y: number) => {
      const files = await expandPaths(rawPaths);
      if (!files.length) return;
      const st = useStore.getState();
      if (st.view === "editor") {
        await importPaths(files);
        return;
      }
      const el = document.elementFromPoint(x, y)?.closest("[data-project-path]");
      const target = el?.getAttribute("data-project-path");
      if (target) {
        await openProjectPath(target);
        await importPaths(files);
      } else {
        const base = (rawPaths[0] ?? "未命名").split("/").filter(Boolean).pop() ?? "未命名";
        const name = base.replace(/\.[^.]+$/, "") || "未命名";
        await createProject(name);
        await importPaths(files);
      }
    },
    [importPaths, openProjectPath, createProject],
  );

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    getCurrentWebviewWindow()
      .onDragDropEvent((ev) => {
        const p = ev.payload;
        if (p.type === "drop") {
          window.dispatchEvent(new CustomEvent("pm-drag", { detail: { active: false } }));
          handleDrop(p.paths, p.position.x, p.position.y);
        } else if (p.type === "leave") {
          window.dispatchEvent(new CustomEvent("pm-drag", { detail: { active: false } }));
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
    startupTab().then((t) => {
      if (t === "beauty") useStore.getState().setRightTab("beauty");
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
          if (ep && photoPath) await exportCurrent(ep, 92, photoPath);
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
        if (sp) await saveProject(sp);
        const ep = await startupExport();
        const current = useStore.getState();
        const photoPath = current.photos[current.currentIndex]?.path;
        if (ep && photoPath) await exportCurrent(ep, 92, photoPath);
        useStore.getState().setView("editor");
      }
    });
  }, [importPaths, openProjectPath]);

  return { openFiles, select, openProjectPath, createProject, backToHome, exportJpeg, removePhotoAt };
}
