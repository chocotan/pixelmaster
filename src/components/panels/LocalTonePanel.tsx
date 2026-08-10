import { useStore } from "../../store";
import { Slider } from "../controls";

const MASKS = [
  { v: 0, name: "无蒙版" },
  { v: 1, name: "主体" },
  { v: 2, name: "背景" },
] as const;

const SLIDERS = [
  { key: "ltExposure", label: "曝光", min: -5, max: 5, step: 0.01 },
  { key: "ltContrast", label: "对比度", min: -100, max: 100, step: 1 },
  { key: "ltBrightness", label: "亮度", min: -100, max: 100, step: 1 },
  { key: "ltHighlights", label: "高光", min: -100, max: 100, step: 1 },
  { key: "ltShadows", label: "阴影", min: -100, max: 100, step: 1 },
  { key: "ltWhites", label: "白色", min: -100, max: 100, step: 1 },
  { key: "ltBlacks", label: "黑色", min: -100, max: 100, step: 1 },
  { key: "ltTexture", label: "纹理", min: -100, max: 100, step: 1 },
  { key: "ltClarity", label: "清晰度", min: -100, max: 100, step: 1 },
  { key: "ltDehaze", label: "祛雾", min: -100, max: 100, step: 1 },
  { key: "ltVibrance", label: "鲜艳度", min: -100, max: 100, step: 1 },
  { key: "ltSaturation", label: "饱和度", min: -100, max: 100, step: 1 },
] as const;

/** 局部影调：主体/背景蒙版 + 与全局一致的影调滑杆组。 */
export function LocalTonePanel() {
  const ltMask = useStore((s) => s.params.ltMask);
  const setParam = useStore((s) => s.setParam);
  const ai = useStore((s) => s.ai);
  const hasPerson = Boolean(ai && (ai.faces.length > 0 || (ai.poses?.length ?? 0) > 0));

  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-3 rounded border border-[var(--hairline)] bg-[var(--bg)] p-0.5 text-center text-[11px]">
        {MASKS.map((m) => (
          <button
            key={m.v}
            onClick={() => setParam("ltMask", m.v)}
            className={`rounded py-1 transition ${
              ltMask === m.v
                ? "bg-[var(--panel)] font-semibold text-[var(--text)]"
                : "text-[var(--text-2)] hover:text-[var(--text)]"
            }`}
          >
            {m.name}
          </button>
        ))}
      </div>
      {ltMask > 0 && !hasPerson && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-600">
          未检测到人物：主体蒙版为空，背景 = 全图
        </div>
      )}
      {SLIDERS.map((sl) => (
        <Slider key={sl.key} k={sl.key} label={sl.label} min={sl.min} max={sl.max} step={sl.step} />
      ))}
    </div>
  );
}
