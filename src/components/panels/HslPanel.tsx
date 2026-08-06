import { useState } from "react";
import { useStore } from "../../store";
import { HSL_SECTORS } from "../../store/panels";

/** HSL 混色：8 色区切换；色相滑杆带目标色渐变（左/右相邻色区方向）。 */
export function HslPanel() {
  const [sector, setSector] = useState(0);
  const hsl = useStore((s) => s.params.hsl);
  const setHsl = useStore((s) => s.setHsl);
  const center = HSL_SECTORS[sector].hue;
  const left = (center - 45 + 360) % 360;
  const right = (center + 45) % 360;
  const hueGradient = `linear-gradient(to right, hsl(${left} 85% 55%), hsl(${center} 85% 55%), hsl(${right} 85% 55%))`;

  return (
    <div>
      <div className="mb-2 flex gap-1">
        {HSL_SECTORS.map((s) => (
          <button
            key={s.key}
            title={s.name}
            onClick={() => setSector(s.key)}
            className="h-5 w-5 rounded-full border-2"
            style={{
              background: s.color,
              borderColor: sector === s.key ? "#fff" : "transparent",
              opacity: sector === s.key ? 1 : 0.65,
            }}
          />
        ))}
      </div>

      <label className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
        <span className="text-xs text-[var(--text-2)]">{HSL_SECTORS[sector].name}·色相</span>
        <span className="relative block h-4">
          <span className="absolute inset-x-0 top-[6px] h-1 rounded" style={{ background: hueGradient }} />
          <input
            type="range"
            min={-100}
            max={100}
            step={1}
            value={hsl[sector][0]}
            onChange={(e) => setHsl(sector, 0, parseFloat(e.target.value))}
            onDoubleClick={() => setHsl(sector, 0, 0)}
            className="absolute inset-0 w-full bg-transparent"
          />
        </span>
        <span className="text-right font-mono text-[11px]">{hsl[sector][0]}</span>
      </label>
      <div className="grid grid-cols-[64px_1fr_44px] gap-2 pb-0.5 text-[9px] text-[var(--text-3)]">
        <span />
        <span className="flex justify-between">
          <span style={{ color: `hsl(${left} 85% 60%)` }}>← {HSL_SECTORS[(sector + 7) % 8].name}方向</span>
          <span style={{ color: `hsl(${right} 85% 60%)` }}>{HSL_SECTORS[(sector + 1) % 8].name}方向 →</span>
        </span>
        <span />
      </div>

      {([1, 2] as const).map((ch) => (
        <label key={ch} className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
          <span className="text-xs text-[var(--text-2)]">
            {HSL_SECTORS[sector].name}·{ch === 1 ? "饱和" : "明度"}
          </span>
          <input
            type="range"
            min={-100}
            max={100}
            step={1}
            value={hsl[sector][ch]}
            onChange={(e) => setHsl(sector, ch, parseFloat(e.target.value))}
            onDoubleClick={() => setHsl(sector, ch, 0)}
          />
          <span className="text-right font-mono text-[11px]">{hsl[sector][ch]}</span>
        </label>
      ))}
    </div>
  );
}
