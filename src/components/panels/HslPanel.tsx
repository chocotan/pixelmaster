import { useState } from "react";
import { useStore } from "../../store";
import { HSL_SECTORS } from "../../store/panels";

const MODES = ["色相", "饱和度", "明亮度"] as const;

/** HSL 混色：模式页签（色相/饱和度/明亮度）× 8 色区滑杆，轨道渐变指示方向。 */
export function HslPanel() {
  const [mode, setMode] = useState<0 | 1 | 2>(0);
  const hsl = useStore((s) => s.params.hsl);
  const setHsl = useStore((s) => s.setHsl);

  const gradient = (sector: number): string => {
    const center = HSL_SECTORS[sector].hue;
    if (mode === 0) {
      // 色相：左邻色区 → 本区 → 右邻色区
      const left = (center - 45 + 360) % 360;
      const right = (center + 45) % 360;
      return `linear-gradient(to right, hsl(${left} 85% 55%), hsl(${center} 85% 55%), hsl(${right} 85% 55%))`;
    }
    if (mode === 1) {
      // 饱和度：灰 → 纯色
      return `linear-gradient(to right, hsl(${center} 0% 55%), hsl(${center} 85% 55%))`;
    }
    // 明亮度：暗 → 纯色 → 亮
    return `linear-gradient(to right, hsl(${center} 60% 12%), hsl(${center} 70% 50%), hsl(${center} 55% 88%))`;
  };

  const fmt = (v: number) => (v > 0 ? `+${v}` : `${v}`);

  return (
    <div>
      <div className="mb-2 grid grid-cols-3 rounded border border-[var(--hairline)] bg-[var(--panel)] p-0.5 text-center text-[11px]">
        {MODES.map((m, i) => (
          <button
            key={m}
            onClick={() => setMode(i as 0 | 1 | 2)}
            className={`rounded py-1 transition ${
              mode === i
                ? "bg-[var(--bg)] font-semibold text-[var(--text)] shadow-sm"
                : "text-[var(--text-2)] hover:text-[var(--text)]"
            }`}
          >
            {m}
          </button>
        ))}
      </div>

      {HSL_SECTORS.map((s) => (
        <label key={s.key} className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
          <span className="text-xs text-[var(--text-2)]">{s.name}</span>
          <input
            type="range"
            min={-100}
            max={100}
            step={1}
            value={hsl[s.key][mode]}
            onChange={(e) => setHsl(s.key, mode, parseFloat(e.target.value))}
            onDoubleClick={() => setHsl(s.key, mode, 0)}
            style={{ background: gradient(s.key) }}
          />
          <span className="text-right font-mono text-[11px]">{fmt(hsl[s.key][mode])}</span>
        </label>
      ))}
    </div>
  );
}
