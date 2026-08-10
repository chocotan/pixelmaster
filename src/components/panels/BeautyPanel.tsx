import { useEffect } from "react";
import { inpaintClear, inpaintList, inpaintPrepare, inpaintRemove } from "../../api/ipc";
import { useStore } from "../../store";
import type { InpaintRequest, InpaintStroke, SourceInfo } from "../../types";
import { Section, Slider } from "../controls";

const TOOL_BUTTON =
  "rounded border border-[var(--hairline)] px-2 py-1 text-[11px] transition hover:text-[var(--text)] disabled:opacity-40";

function axisBounds(minimum: number, maximum: number, limit: number): [number, number] {
  let start = Math.max(0, Math.floor(minimum));
  let end = Math.min(limit, Math.ceil(maximum));
  if (end - start < 32) {
    const center = (start + end) / 2;
    start = Math.max(0, Math.floor(center - 16));
    end = Math.min(limit, start + 32);
    start = Math.max(0, end - 32);
  }
  return [start, end];
}

function buildRequest(
  photoPath: string,
  source: SourceInfo,
  strokes: InpaintStroke[],
): InpaintRequest {
  if (strokes.length === 0) throw new Error("请先在照片上涂抹需要修复的区域");
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  let maxRadius = 1;
  for (const stroke of strokes) {
    maxRadius = Math.max(maxRadius, stroke.radius);
    for (const point of stroke.points) {
      minX = Math.min(minX, point.x - stroke.radius);
      minY = Math.min(minY, point.y - stroke.radius);
      maxX = Math.max(maxX, point.x + stroke.radius);
      maxY = Math.max(maxY, point.y + stroke.radius);
    }
  }
  const context = Math.max(24, maxRadius * 1.5);
  const [x1, x2] = axisBounds(minX - context, maxX + context, source.width);
  const [y1, y2] = axisBounds(minY - context, maxY + context, source.height);
  if (x2 - x1 > 1024 || y2 - y1 > 1024) {
    throw new Error("本次涂抹范围超过 1024 像素，请分成多次生成");
  }
  return { photoPath, roi: [x1, y1, x2 - x1, y2 - y1], strokes };
}

const inpaintMutationGeneration = new Map<string, number>();
const inpaintPendingPaths = new Set<string>();

/** 人像美化功能区，以及不传输像素的 LaMa 局部修复工具。 */
export default function BeautyPanel() {
  const ai = useStore((state) => state.ai);
  const source = useStore((state) => state.source);
  const currentIndex = useStore((state) => state.currentIndex);
  const photos = useStore((state) => state.photos);
  const photoPath = currentIndex >= 0 ? photos[currentIndex]?.path : undefined;
  const enabled = useStore((state) => state.inpaintEnabled);
  const mode = useStore((state) => state.inpaintMode);
  const radius = useStore((state) => state.inpaintRadius);
  const strokes = useStore((state) => state.inpaintStrokes);
  const busy = useStore((state) => state.inpaintBusy);
  const error = useStore((state) => state.inpaintError);
  const assets = useStore((state) => state.inpaintAssets);

  const pathIsCurrent = (path: string) => {
    const state = useStore.getState();
    return state.photos[state.currentIndex]?.path === path;
  };
  const mutationIsLatest = (token: number, path: string) =>
    inpaintMutationGeneration.get(path) === token;
  const mutationIsVisible = (token: number, path: string) =>
    mutationIsLatest(token, path) && pathIsCurrent(path);
  const beginMutation = (path: string) => {
    const token = (inpaintMutationGeneration.get(path) ?? 0) + 1;
    inpaintMutationGeneration.set(path, token);
    inpaintPendingPaths.add(path);
    return token;
  };

  useEffect(() => {
    let cancelled = false;
    const store = useStore.getState();
    if (!source || !photoPath) {
      store.setInpaintBusy(false);
      store.setInpaintAssets([]);
      return () => {
        cancelled = true;
      };
    }
    const mutationAtStart = inpaintMutationGeneration.get(photoPath) ?? 0;
    store.setInpaintBusy(inpaintPendingPaths.has(photoPath));
    void inpaintList(photoPath)
      .then((items) => {
        if (
          !cancelled &&
          pathIsCurrent(photoPath) &&
          (inpaintMutationGeneration.get(photoPath) ?? 0) === mutationAtStart
        ) {
          useStore.getState().setInpaintAssets(items);
        }
      })
      .catch(() => {
        if (
          !cancelled &&
          pathIsCurrent(photoPath) &&
          (inpaintMutationGeneration.get(photoPath) ?? 0) === mutationAtStart
        ) {
          useStore.getState().setInpaintAssets([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [photoPath, source]);

  const generate = async () => {
    if (!source || !photoPath || busy || inpaintPendingPaths.has(photoPath)) return;
    const store = useStore.getState();
    store.setInpaintError("");
    let request: InpaintRequest;
    try {
      request = buildRequest(photoPath, source, strokes);
    } catch (reason) {
      store.setInpaintError(reason instanceof Error ? reason.message : String(reason));
      return;
    }
    const token = beginMutation(photoPath);
    store.setInpaintBusy(true);
    try {
      await inpaintPrepare(request);
      const items = await inpaintList(photoPath);
      if (!mutationIsVisible(token, photoPath)) return;
      store.setInpaintAssets(items);
      store.clearInpaintStrokes();
      store.bumpRenderRevision();
    } catch (reason) {
      if (mutationIsVisible(token, photoPath)) {
        store.setInpaintError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (mutationIsLatest(token, photoPath)) {
        inpaintPendingPaths.delete(photoPath);
        if (pathIsCurrent(photoPath)) useStore.getState().setInpaintBusy(false);
      }
    }
  };

  const removeLatest = async () => {
    const latest = assets.at(-1);
    if (!photoPath || !latest || busy || inpaintPendingPaths.has(photoPath)) return;
    const token = beginMutation(photoPath);
    const store = useStore.getState();
    store.setInpaintError("");
    store.setInpaintBusy(true);
    try {
      const items = await inpaintRemove(photoPath, latest.id);
      if (!mutationIsVisible(token, photoPath)) return;
      store.setInpaintAssets(items);
      store.bumpRenderRevision();
    } catch (reason) {
      if (mutationIsVisible(token, photoPath)) {
        store.setInpaintError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (mutationIsLatest(token, photoPath)) {
        inpaintPendingPaths.delete(photoPath);
        if (pathIsCurrent(photoPath)) useStore.getState().setInpaintBusy(false);
      }
    }
  };

  const clearAssets = async () => {
    if (!photoPath || busy || inpaintPendingPaths.has(photoPath)) return;
    const token = beginMutation(photoPath);
    const store = useStore.getState();
    store.setInpaintError("");
    store.setInpaintBusy(true);
    try {
      await inpaintClear(photoPath);
      if (!mutationIsVisible(token, photoPath)) return;
      store.setInpaintAssets([]);
      store.clearInpaintStrokes();
      store.bumpRenderRevision();
    } catch (reason) {
      if (mutationIsVisible(token, photoPath)) {
        store.setInpaintError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      if (mutationIsLatest(token, photoPath)) {
        inpaintPendingPaths.delete(photoPath);
        if (pathIsCurrent(photoPath)) useStore.getState().setInpaintBusy(false);
      }
    }
  };

  const hasFaces = Boolean(ai && ai.faces.length > 0);
  const resetParams = useStore((s) => s.resetParams);
  return (
    <>
      <Section title="AI 局部修复" open>
        <div className="space-y-2 text-[11px]">
          <div className="grid grid-cols-2 gap-1">
            <button
              className={`${TOOL_BUTTON} ${
                enabled ? "border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--text)]" : "text-[var(--text-2)]"
              }`}
              onClick={() => useStore.getState().setInpaintEnabled(!enabled)}
              disabled={!source || busy}
            >
              {enabled ? "关闭笔刷" : "启用笔刷"}
            </button>
            <button
              className={`${TOOL_BUTTON} text-[var(--text-2)]`}
              onClick={() => useStore.getState().clearInpaintStrokes()}
              disabled={busy || strokes.length === 0}
            >
              清除本次涂抹
            </button>
          </div>
          <div className="grid grid-cols-2 rounded border border-[var(--hairline)] bg-[var(--bg)] p-0.5 text-center">
            {(["add", "erase"] as const).map((item) => (
              <button
                key={item}
                className={`rounded py-1 ${
                  mode === item ? "bg-[var(--panel)] text-[var(--text)]" : "text-[var(--text-2)]"
                }`}
                onClick={() => useStore.getState().setInpaintMode(item)}
              >
                {item === "add" ? "涂抹" : "擦除"}
              </button>
            ))}
          </div>
          <label className="grid grid-cols-[58px_1fr_34px] items-center gap-2 text-[var(--text-2)]">
            <span>笔刷半径</span>
            <input
              type="range"
              min={1}
              max={256}
              step={1}
              value={radius}
              onChange={(event) => useStore.getState().setInpaintRadius(Number(event.target.value))}
            />
            <span className="text-right font-mono">{Math.round(radius)}</span>
          </label>
          <div className="grid grid-cols-2 gap-1">
            <button
              className="rounded bg-[var(--accent)] px-2 py-1 font-semibold text-white disabled:opacity-40"
              onClick={() => void generate()}
              disabled={!source || busy || strokes.length === 0}
            >
              {busy ? "处理中…" : "生成修复"}
            </button>
            <button
              className={`${TOOL_BUTTON} text-[var(--text-2)]`}
              onClick={() => void removeLatest()}
              disabled={busy || assets.length === 0}
            >
              撤销上次修复
            </button>
          </div>
          <button
            className={`${TOOL_BUTTON} w-full text-[var(--text-2)]`}
            onClick={() => void clearAssets()}
            disabled={busy || assets.length === 0}
          >
            清空全部修复 ({assets.length})
          </button>
          {error ? <div className="text-red-400">{error}</div> : null}
        </div>
      </Section>

      {hasFaces ? (
        <>
          <Section title="皮肤" open onReset={() => resetParams(["skinSmooth", "skinTexture", "skinGlow", "faceBright", "faceSkinUniform", "bodySkinUniform", "skinWhiten", "skinRuddy"])}>
            <Slider k="skinSmooth" label="磨皮" min={0} max={100} step={1} />
            <Slider k="skinTexture" label="纹理度" min={-100} max={100} step={1} />
            <Slider k="skinGlow" label="光泽度" min={0} max={100} step={1} />
            <Slider k="faceBright" label="面部提亮" min={0} max={100} step={1} />
            <Slider k="faceSkinUniform" label="面部肤色统一" min={0} max={100} step={1} />
            <Slider k="bodySkinUniform" label="身体肤色统一" min={0} max={100} step={1} />
            <Slider k="skinWhiten" label="美白" min={0} max={100} step={1} />
            <Slider k="skinRuddy" label="红润" min={0} max={100} step={1} />
          </Section>
          <Section title="祛除瑕疵" open onReset={() => resetParams(["blemish", "keepTexture", "deoil", "darkCircle"])}>
            <Slider k="blemish" label="祛斑祛痘" min={0} max={100} step={1} />
            <Slider k="keepTexture" label="质感保留" min={0} max={100} step={1} />
            <Slider k="deoil" label="祛油光" min={0} max={100} step={1} />
            <Slider k="darkCircle" label="祛黑眼圈" min={0} max={100} step={1} />
          </Section>
          <Section title="眼睛增强" onReset={() => resetParams(["eyeBright", "eyeRed"])}>
            <Slider k="eyeBright" label="亮眼" min={0} max={100} step={1} />
            <Slider k="eyeRed" label="祛红血丝" min={0} max={100} step={1} />
          </Section>
          <Section title="牙齿美化" onReset={() => resetParams(["teethWhite"])}>
            <Slider k="teethWhite" label="牙齿美白" min={0} max={100} step={1} />
          </Section>
          <Section title="面部重塑" onReset={() => resetParams(["faceSlim", "faceSmall", "vFace", "chinLen", "chinSharp", "eyeSize", "eyeDist", "noseSize", "mouthSize", "mouthWidth"])}>
            <Slider k="faceSlim" label="瘦脸" min={-100} max={100} step={1} />
            <Slider k="faceSmall" label="小脸" min={-100} max={100} step={1} />
            <Slider k="vFace" label="V脸" min={-100} max={100} step={1} />
            <Slider k="chinLen" label="下巴长短" min={-100} max={100} step={1} />
            <Slider k="chinSharp" label="尖下巴" min={-100} max={100} step={1} />
            <Slider k="eyeSize" label="大眼" min={-100} max={100} step={1} />
            <Slider k="eyeDist" label="眼距" min={-100} max={100} step={1} />
            <Slider k="noseSize" label="鼻子大小" min={-100} max={100} step={1} />
            <Slider k="mouthSize" label="嘴巴大小" min={-100} max={100} step={1} />
            <Slider k="mouthWidth" label="嘴宽" min={-100} max={100} step={1} />
          </Section>
        </>
      ) : null}
    </>
  );
}
