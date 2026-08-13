import { create } from "zustand";
import { defaultParams } from "../types";
import type {
  AIContext,
  CurvePoints,
  InpaintStroke,
  InpaintSummary,
  PhotoMeta,
  RenderParams,
  SourceInfo,
} from "../types";
import { faceInstanceIdAt, resolveActiveTarget } from "./identity";
import { setCurvePoints as pushCurve } from "../api/ipc";

export interface HistogramData {
  r: number[];
  g: number[];
  b: number[];
}

export interface PhotoItem extends PhotoMeta {
  thumb?: string;
  /** 文件损坏/丢失：缩略图与主视图显示占位 */
  broken?: boolean;
}

interface Snapshot {
  photo: number;
  params: RenderParams;
  curves: CurvePoints[];
  activeFace: number;
  activeInstanceId: string | null;
}

export type RendererUiState = "ready" | "unavailable" | "retrying";

interface State {
  params: RenderParams;
  /** 0=master(RGB) 1=R 2=G 3=B */
  curves: CurvePoints[];
  activeCurveChannel: number;
  source: SourceInfo | null;
  sourceKey: string | null;
  loading: boolean;
  fps: number;
  frameMs: number;
  histogram: HistogramData | null;
  /** 曲线面板底纹：未应用曲线的图像直方图（调色生效、曲线跳过） */
  curveUnderlay: HistogramData | null;
  /** 色阶编辑器底纹：色阶级输入（levels 恒等 + HSL 置零 + 无曲线），不随色阶拖动变化 */
  levelsUnderlay: HistogramData | null;
  panelWidth: number;
  panelOpen: boolean;
  photos: PhotoItem[];
  currentIndex: number;
  /** 右侧面板：影调调整 | 人像美化（像素蛋糕语义） */
  rightTab: "develop" | "local" | "beauty";
  ai: AIContext | null;
  /** Backend mutation epoch; delayed analysis events must match before UI publication. */
  regionRevision: number;
  /** -1 = 所有人（像素蛋糕语义）；>=0 单人；255 = stable target 已缺失（禁用） */
  activeFace: number;
  /** 稳定身份目标（InstanceId UUID）；null = 仅 legacy index 语义 */
  activeInstanceId: string | null;
  inpaintEnabled: boolean;
  /** 白平衡吸管待取色状态 */
  wbPicker: boolean;
  /** 色彩编辑器吸管待取色状态 */
  cePicker: boolean;
  /** 自动白平衡请求计数（App 监听并执行整帧分析） */
  autoWbTick: number;
  inpaintRadius: number;
  inpaintMode: "add" | "erase";
  inpaintStrokes: InpaintStroke[];
  inpaintBusy: boolean;
  inpaintError: string;
  inpaintAssets: InpaintSummary[];
  renderRevision: number;
  rendererUiState: RendererUiState;
  rendererError: string;
  photoSelectionError: string;
  view: "home" | "editor";
  projectPath: string | null;
  projectName: string;
  past: Snapshot[];
  future: Snapshot[];
  /** injected by useImageLoader — async photo switcher for cross-photo undo */
  photoSwitcher: ((index: number) => Promise<void>) | null;

  setPanelWidth: (w: number) => void;
  togglePanel: () => void;
  setParam: <K extends keyof RenderParams>(k: K, v: RenderParams[K]) => void;
  /** 原子更新一组相关参数，只产生一条撤销记录。 */
  setParams: (values: Partial<RenderParams>, label: string) => void;
  /** 批量重置参数为默认值（单条撤销记录；数组值深拷贝） */
  resetParams: (keys: (keyof RenderParams)[]) => void;
  /** 重置四通道曲线（单条撤销记录） */
  resetCurves: () => void;
  setHsl: (sector: number, channel: number, v: number) => void;
  setCurvePoints: (channel: number, p: CurvePoints) => void;
  setActiveCurveChannel: (c: number) => void;
  setSource: (s: SourceInfo | null, sourceKey?: string | null) => void;
  setLoading: (b: boolean) => void;
  setPerf: (fps: number, frameMs: number) => void;
  setHistogram: (h: HistogramData | null) => void;
  setCurveUnderlay: (h: HistogramData | null) => void;
  setLevelsUnderlay: (h: HistogramData | null) => void;
  resetAll: () => void;

  setPhotos: (p: PhotoItem[]) => void;
  addPhotos: (p: PhotoMeta[]) => void;
  setThumb: (index: number, url: string) => void;
  markBroken: (index: number) => void;
  setCurrentIndex: (i: number) => void;
  /** apply a selected photo's stored params/curves without recording history */
  loadPhotoState: (params: RenderParams, curves: CurvePoints[]) => void;
  setPhotoSwitcher: (fn: ((index: number) => Promise<void>) | null) => void;
  setView: (v: "home" | "editor") => void;
  setProject: (path: string | null, name: string) => void;
  setRightTab: (t: "develop" | "local" | "beauty") => void;
  setAI: (ai: AIContext | null) => void;
  /** 后端 select/open 原子恢复：ai + 稳定 target + legacy index 一次性落库。 */
  loadAIState: (ai: AIContext | null, target: string | null, legacyIndex: number) => void;
  /** completion/delete 下发新 ai 时保持当前 target：按 ID 重解，缺失=>255 且保留 ID。 */
  replaceAIKeepingTarget: (ai: AIContext | null) => void;
  setRegionRevision: (revision: number) => void;
  /** Advance before an AIContext mutation so delayed completion events are rejected. */
  beginRegionMutation: () => number;
  setActiveFace: (i: number) => void;
  setInpaintEnabled: (enabled: boolean) => void;
  setWbPicker: (v: boolean) => void;
  setCePicker: (v: boolean) => void;
  /** 色彩编辑器取色（单条撤销记录）：写入第一个空槽（无空槽覆盖当前槽），返回槽位 */
  pickColorEditor: (h: number, s: number, l: number) => number;
  /** 设置选区字段（field = 0..11） */
  setCeSelection: (slot: number, field: number, v: number) => void;
  /** 删除选区（清零整槽） */
  deleteCeSelection: (slot: number) => void;
  /** 当前编辑的选区槽（UI 状态，不入工程） */
  ceSelected: number;
  setCeSelected: (i: number) => void;
  requestAutoWb: () => void;
  setInpaintRadius: (radius: number) => void;
  setInpaintMode: (mode: "add" | "erase") => void;
  addInpaintStroke: (stroke: InpaintStroke) => void;
  clearInpaintStrokes: () => void;
  setInpaintBusy: (busy: boolean) => void;
  setInpaintError: (error: string) => void;
  setInpaintAssets: (assets: InpaintSummary[]) => void;
  bumpRenderRevision: () => void;
  setRendererUnavailable: (error?: string) => void;
  setRendererRetrying: () => void;
  setRendererReady: () => void;
  setPhotoSelectionError: (error: string) => void;

  undo: () => Promise<void>;
  redo: () => Promise<void>;
}

const LINEAR_CURVE: CurvePoints = [
  [0, 0],
  [1, 1],
];

const linearCurves = (): CurvePoints[] => [
  LINEAR_CURVE,
  LINEAR_CURVE,
  LINEAR_CURVE,
  LINEAR_CURVE,
];

const cloneCurves = (cs: CurvePoints[]): CurvePoints[] =>
  cs.map((c) => c.map((p) => [...p]) as CurvePoints);

/** coalescing window for continuous drags (per param key) */
const COALESCE_MS = 800;
let lastKey = "";
let lastTime = 0;

function cloneParams(p: RenderParams): RenderParams {
  return { ...p, hsl: p.hsl.map((r) => [...r]) as RenderParams["hsl"] };
}

export const useStore = create<State>((set, get) => {
  let historyOperation: Promise<void> = Promise.resolve();
  const enqueueHistory = (operation: () => Promise<void>) => {
    const queued = historyOperation.then(operation);
    historyOperation = queued.catch(() => {});
    return queued;
  };

  const snapshotOf = (s: State): Snapshot => ({
    photo: s.currentIndex,
    params: cloneParams(s.params),
    curves: cloneCurves(s.curves),
    activeFace: s.activeFace,
    activeInstanceId: s.activeInstanceId,
  });

  /** record current state into past[] before a mutation (with drag coalescing) */
  const record = (key: string) => {
    const now = Date.now();
    if (key === lastKey && now - lastTime < COALESCE_MS) {
      lastTime = now;
      return;
    }
    lastKey = key;
    lastTime = now;
    const s = get();
    set({ past: [...s.past.slice(-99), snapshotOf(s)], future: [] });
  };

  const applySnapshot = async (snap: Snapshot): Promise<boolean> => {
    const s = get();
    if (snap.photo !== s.currentIndex) {
      if (!s.photoSwitcher) return false;
      await s.photoSwitcher(snap.photo);
    }
    const current = get();
    if (current.currentIndex !== snap.photo) return false;
    const photoPath = current.photos[current.currentIndex]?.path;
    if (!photoPath) return false;
    const curvesChanged = JSON.stringify(snap.curves) !== JSON.stringify(current.curves);
    set({
      params: cloneParams(snap.params),
      curves: cloneCurves(snap.curves),
      activeFace: resolveActiveTarget(current.ai, snap.activeInstanceId, snap.activeFace),
      activeInstanceId: snap.activeInstanceId,
    });
    if (curvesChanged) {
      for (let ch = 0; ch < 4; ch++) await pushCurve(ch, snap.curves[ch], photoPath);
    }
    return true;
  };

  return {
    params: defaultParams(),
    curves: linearCurves(),
    activeCurveChannel: 0,
    source: null,
    sourceKey: null,
    loading: false,
    fps: 0,
    frameMs: 0,
    histogram: null,
    curveUnderlay: null,
    levelsUnderlay: null,
    panelWidth: 320,
    panelOpen: true,
    photos: [],
    currentIndex: -1,
    rightTab: "develop",
    ai: null,
    regionRevision: 0,
    activeFace: -1,
    activeInstanceId: null,
    inpaintEnabled: false,
    wbPicker: false,
    cePicker: false,
    autoWbTick: 0,
    inpaintRadius: 24,
    inpaintMode: "add",
    inpaintStrokes: [],
    inpaintBusy: false,
    inpaintError: "",
    inpaintAssets: [],
    renderRevision: 0,
    rendererUiState: "ready",
    rendererError: "",
    photoSelectionError: "",
    view: "home",
    projectPath: null,
    projectName: "",
    past: [],
    future: [],
    photoSwitcher: null,

    setPanelWidth: (w) => set({ panelWidth: Math.min(560, Math.max(240, w)) }),
    togglePanel: () => set((s) => ({ panelOpen: !s.panelOpen })),
    setParam: (k, v) => {
      record(String(k));
      set((s) => ({ params: { ...s.params, [k]: v } }));
    },
    setParams: (values, label) => {
      record(label);
      set((s) => ({ params: { ...s.params, ...values } }));
    },
    resetParams: (keys) => {
      record(`reset:${String(keys[0])}${keys.length > 1 ? "+" : ""}`);
      const d = defaultParams();
      set((s) => {
        const next = { ...s.params };
        for (const k of keys) {
          const dv = d[k];
          (next as Record<string, unknown>)[k] = Array.isArray(dv)
            ? JSON.parse(JSON.stringify(dv))
            : dv;
        }
        return { params: next };
      });
    },
    resetCurves: () => {
      record("resetCurves");
      set({ curves: linearCurves() });
    },
    setHsl: (sector, channel, v) => {
      record(`hsl${sector}.${channel}`);
      set((s) => {
        const hsl = s.params.hsl.map((row) => [...row]);
        hsl[sector][channel] = v;
        return { params: { ...s.params, hsl } };
      });
    },
    setCurvePoints: (channel, p) => {
      record("curve");
      set((s) => {
        const curves = cloneCurves(s.curves);
        curves[channel] = p;
        return { curves };
      });
    },
    setActiveCurveChannel: (activeCurveChannel) => set({ activeCurveChannel }),
    setSource: (source, sourceKey = null) =>
      set({
        source,
        sourceKey: source ? sourceKey : null,
        photoSelectionError: source ? "" : get().photoSelectionError,
        inpaintStrokes: [],
        inpaintError: "",
        inpaintAssets: [],
      }),
    setLoading: (loading) => set({ loading }),
    setPerf: (fps, frameMs) => set({ fps, frameMs }),
    setHistogram: (histogram) => set({ histogram }),
    setCurveUnderlay: (curveUnderlay) => set({ curveUnderlay }),
    setLevelsUnderlay: (levelsUnderlay) => set({ levelsUnderlay }),
    resetAll: () =>
      set({
        params: defaultParams(),
        curves: linearCurves(),
        past: [],
        future: [],
        ai: null,
        regionRevision: 0,
        activeFace: -1,
        activeInstanceId: null,
        source: null,
        sourceKey: null,
      }),

    setPhotos: (photos) => set({ photos }),
    addPhotos: (metas) =>
      set((s) => {
        const photos = [...s.photos];
        for (const m of metas) {
          photos[m.index] = { ...m, thumb: photos[m.index]?.thumb };
        }
        return { photos };
      }),
    setThumb: (index, url) =>
      set((s) => {
        const photos = [...s.photos];
        if (photos[index]) photos[index] = { ...photos[index], thumb: url };
        return { photos };
      }),
    markBroken: (index) =>
      set((s) => {
        const photos = [...s.photos];
        if (photos[index]) photos[index] = { ...photos[index], broken: true };
        return { photos };
      }),
    setCurrentIndex: (currentIndex) => set({ currentIndex }),
    loadPhotoState: (params, curves) =>
      set({
        params: cloneParams(params),
        curves: curves.length === 4 ? cloneCurves(curves) : linearCurves(),
      }),
    setPhotoSwitcher: (fn) => set({ photoSwitcher: fn }),
    setView: (view) => set({ view }),
    setProject: (projectPath, projectName) => set({ projectPath, projectName }),
    setRightTab: (rightTab) => set({ rightTab }),
    setAI: (ai) => get().replaceAIKeepingTarget(ai),
    loadAIState: (ai, target, legacyIndex) =>
      set({
        ai,
        activeInstanceId: target,
        activeFace: resolveActiveTarget(ai, target, legacyIndex),
      }),
    replaceAIKeepingTarget: (ai) =>
      set((s) => {
        if (s.activeInstanceId !== null) {
          // stable target 按 ID 重解；缺失 => 255（禁用）且保留 ID，不自动切所有人
          return { ai, activeFace: resolveActiveTarget(ai, s.activeInstanceId, s.activeFace) };
        }
        const count = ai?.faces.length ?? 0;
        const activeFace = s.activeFace >= 0 && s.activeFace < count ? s.activeFace : -1;
        return { ai, activeFace };
      }),
    setRegionRevision: (regionRevision) => set({ regionRevision }),
    beginRegionMutation: () => {
      const previous = get().regionRevision;
      set({ regionRevision: previous + 1 });
      return previous;
    },
    setActiveFace: (i) =>
      set((s) => {
        if (i < 0) return { activeFace: -1, activeInstanceId: null };
        return { activeFace: i, activeInstanceId: faceInstanceIdAt(s.ai, i) };
      }),
    setInpaintEnabled: (inpaintEnabled) => set({ inpaintEnabled, inpaintError: "" }),
    setWbPicker: (wbPicker) => set({ wbPicker }),
    setCePicker: (cePicker) => set({ cePicker }),
    pickColorEditor: (h, s, l) => {
      record("cePick");
      const st = get();
      let slot = st.params.ceSelections.findIndex((row) => row[0] < 0.5);
      if (slot < 0) slot = st.ceSelected;
      set((cur) => {
        const ceSelections = cur.params.ceSelections.map((row) => [...row]);
        // [active, hue, sat, light, hueWidth, hueSmooth, lightWidth, lightSmooth, shifts…, uniform]
        ceSelections[slot] = [1, Math.round(h), Math.round(s), Math.round(l), 30, 50, 25, 50, 0, 0, 0, 0];
        return { params: { ...cur.params, ceSelections }, ceSelected: slot };
      });
      return slot;
    },
    setCeSelection: (slot, field, v) => {
      record(`ceSel${slot}.${field}`);
      set((cur) => {
        const ceSelections = cur.params.ceSelections.map((row) => [...row]);
        ceSelections[slot][field] = v;
        return { params: { ...cur.params, ceSelections } };
      });
    },
    deleteCeSelection: (slot) => {
      record("ceDelete");
      set((cur) => {
        const ceSelections = cur.params.ceSelections.map((row) => [...row]);
        ceSelections[slot] = new Array(12).fill(0);
        return { params: { ...cur.params, ceSelections } };
      });
    },
    ceSelected: 0,
    setCeSelected: (ceSelected) => set({ ceSelected }),
    requestAutoWb: () => set((s) => ({ autoWbTick: s.autoWbTick + 1 })),
    setInpaintRadius: (inpaintRadius) =>
      set({ inpaintRadius: Math.min(256, Math.max(1, inpaintRadius)) }),
    setInpaintMode: (inpaintMode) => set({ inpaintMode }),
    addInpaintStroke: (stroke) =>
      set((state) => ({ inpaintStrokes: [...state.inpaintStrokes, stroke] })),
    clearInpaintStrokes: () => set({ inpaintStrokes: [], inpaintError: "" }),
    setInpaintBusy: (inpaintBusy) => set({ inpaintBusy }),
    setInpaintError: (inpaintError) => set({ inpaintError }),
    setInpaintAssets: (inpaintAssets) => set({ inpaintAssets }),
    bumpRenderRevision: () => set((state) => ({ renderRevision: state.renderRevision + 1 })),
    setRendererUnavailable: (rendererError = "") =>
      set({ rendererUiState: "unavailable", rendererError }),
    setRendererRetrying: () => set({ rendererUiState: "retrying", rendererError: "" }),
    setRendererReady: () => set({ rendererUiState: "ready", rendererError: "" }),
    setPhotoSelectionError: (photoSelectionError) => set({ photoSelectionError }),

    undo: () =>
      enqueueHistory(async () => {
        const s = get();
        const snap = s.past[s.past.length - 1];
        if (!snap) return;
        lastKey = "";
        const nextPast = s.past.slice(0, -1);
        const nextFuture = [...s.future, snapshotOf(s)];
        set({ past: nextPast, future: nextFuture });
        if (!(await applySnapshot(snap))) {
          set((current) =>
            current.past === nextPast && current.future === nextFuture
              ? { past: s.past, future: s.future }
              : {},
          );
        }
      }),
    redo: () =>
      enqueueHistory(async () => {
        const s = get();
        const snap = s.future[s.future.length - 1];
        if (!snap) return;
        lastKey = "";
        const nextFuture = s.future.slice(0, -1);
        const nextPast = [...s.past, snapshotOf(s)];
        set({ future: nextFuture, past: nextPast });
        if (!(await applySnapshot(snap))) {
          set((current) =>
            current.past === nextPast && current.future === nextFuture
              ? { past: s.past, future: s.future }
              : {},
          );
        }
      }),
  };
});
