import { useStore } from "../../store";
import { Slider } from "../controls";

const SEMANTICS = [
  { v: 0, name: "整个人物" },
  { v: 1, name: "脸部皮肤" },
  { v: 2, name: "全部皮肤" },
  { v: 3, name: "服饰" },
  { v: 4, name: "头发" },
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

/** 局部影调：先选择人物实例，再选择该实例内的软语义区域。 */
export function LocalTonePanel() {
  const ltMask = useStore((s) => s.params.ltMask);
  const ltSemantic = useStore((s) => s.params.ltSemantic);
  const setParam = useStore((s) => s.setParam);
  const ai = useStore((s) => s.ai);
  const faces = ai?.faces ?? [];
  const people = (ai?.poses ?? [])
    .filter((pose) => {
      const faceIndex = pose.faceIndex;
      return (
        faceIndex != null &&
        faceIndex >= 0 &&
        faceIndex < faces.length &&
        faces[faceIndex]?.personId === pose.personId
      );
    })
    .sort((left, right) => left.personId - right.personId)
    .slice(0, 4);
  const detectedSlots = Math.min(people.length, 4);
  const hasPersonAnalysis = Boolean(
    ai && (faces.length > 0 || (ai.poses?.length ?? 0) > 0),
  );
  const selectedSlotUnavailable =
    ltMask >= 3 && ltMask <= 6 && ltMask - 3 >= detectedSlots;
  const primary = [
    { v: 0, name: "无蒙版", available: true },
    { v: 1, name: "全部人物", available: hasPersonAnalysis },
    ...Array.from({ length: 4 }, (_, index) => ({
      v: index + 3,
      name: `人${index + 1}`,
      available: index < detectedSlots,
    })),
    { v: 2, name: "背景", available: true },
  ];

  return (
    <div className="flex flex-col gap-2">
      <div
        className="grid grid-cols-3 gap-0.5 rounded border border-[var(--hairline)] bg-[var(--bg)] p-0.5 text-center text-[11px]"
        aria-label="局部影调一级蒙版"
      >
        {primary.map((option) => (
          <button
            key={option.v}
            type="button"
            aria-pressed={ltMask === option.v}
            aria-disabled={!option.available}
            title={option.available ? undefined : `${option.name}未检测到`}
            onClick={() => option.available && setParam("ltMask", option.v)}
            className={`rounded px-1 py-1 transition ${
              !option.available ? "cursor-not-allowed opacity-35" : ""
            } ${
              ltMask === option.v
                ? "bg-[var(--panel)] font-semibold text-[var(--text)]"
                : "text-[var(--text-2)] hover:text-[var(--text)]"
            }`}
          >
            {option.name}
          </button>
        ))}
      </div>
      {ltMask > 0 && ltMask !== 2 && (
        <div
          className="grid grid-cols-3 gap-0.5 rounded border border-[var(--hairline)] bg-[var(--bg)] p-0.5 text-center text-[10px]"
          aria-label="局部影调二级语义"
        >
          {SEMANTICS.map((semantic) => (
            <button
              key={semantic.v}
              type="button"
              aria-pressed={ltSemantic === semantic.v}
              onClick={() => setParam("ltSemantic", semantic.v)}
              className={`rounded px-1 py-1 transition ${
                ltSemantic === semantic.v
                  ? "bg-[var(--panel)] font-semibold text-[var(--text)]"
                  : "text-[var(--text-2)] hover:text-[var(--text)]"
              }`}
            >
              {semantic.name}
            </button>
          ))}
        </div>
      )}
      {ltMask === 1 && !hasPersonAnalysis && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-600">
          未检测到人物，人物蒙版为空
        </div>
      )}
      {ltMask === 2 && !hasPersonAnalysis && (
        <div className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-600">
          未检测到人物，背景蒙版覆盖全图
        </div>
      )}
      {selectedSlotUnavailable && (
        <div className="flex items-center justify-between gap-2 rounded border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-600">
          <span>所选人物槽当前不可用；旧版分析可能回退到全部人物</span>
          <button
            type="button"
            onClick={() => setParam("ltMask", 1)}
            className="shrink-0 font-semibold text-[var(--text)] hover:underline"
          >
            改为全部人物
          </button>
        </div>
      )}
      {SLIDERS.map((slider) => (
        <Slider
          key={slider.key}
          k={slider.key}
          label={slider.label}
          min={slider.min}
          max={slider.max}
          step={slider.step}
        />
      ))}
    </div>
  );
}
