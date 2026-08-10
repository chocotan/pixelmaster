import { useStore } from "../../store";

const PRIMARIES = [
  {
    name: "红原色",
    hKey: "calibRH",
    sKey: "calibRS",
    // 色相轨道：品红 ← 红 → 橙（参考图方向）
    hGrad: "linear-gradient(to right, hsl(320 85% 55%), hsl(0 85% 55%), hsl(40 85% 55%))",
    sGrad: "linear-gradient(to right, hsl(0 0% 55%), hsl(0 85% 55%))",
  },
  {
    name: "绿原色",
    hKey: "calibGH",
    sKey: "calibGS",
    hGrad: "linear-gradient(to right, hsl(75 85% 55%), hsl(120 85% 55%), hsl(165 85% 55%))",
    sGrad: "linear-gradient(to right, hsl(120 0% 55%), hsl(120 85% 55%))",
  },
  {
    name: "蓝原色",
    hKey: "calibBH",
    sKey: "calibBS",
    hGrad: "linear-gradient(to right, hsl(195 85% 55%), hsl(240 85% 55%), hsl(285 85% 55%))",
    sGrad: "linear-gradient(to right, hsl(240 0% 55%), hsl(240 85% 55%))",
  },
] as const;

/** 校准：三原色色相/饱和度（LR Calibration 布局）。 */
export function CalibrationPanel() {
  const params = useStore((s) => s.params);
  const setParam = useStore((s) => s.setParam);

  return (
    <div className="flex flex-col gap-3">
      {PRIMARIES.map((p, pi) => (
        <div key={p.name} className={pi > 0 ? "border-t border-[var(--hairline)] pt-2" : ""}>
          <div className="mb-1 text-xs text-[var(--text-2)]">{p.name}</div>
          {(
            [
              { label: "色相", key: p.hKey, grad: p.hGrad },
              { label: "饱和度", key: p.sKey, grad: p.sGrad },
            ] as const
          ).map((row) => (
            <label key={row.key} className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
              <span className="text-xs text-[var(--text-2)]">{row.label}</span>
              <input
                type="range"
                min={-100}
                max={100}
                step={1}
                value={params[row.key]}
                onChange={(e) => setParam(row.key, parseFloat(e.target.value))}
                onDoubleClick={() => setParam(row.key, 0)}
                style={{ background: row.grad }}
              />
              <span className="text-right font-mono text-[11px]">
                {params[row.key] > 0 ? "+" : ""}
                {Math.round(params[row.key])}
              </span>
            </label>
          ))}
        </div>
      ))}
    </div>
  );
}
