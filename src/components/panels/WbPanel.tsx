import { isRawSource } from "../../types";
import { useStore } from "../../store";
import { Slider } from "../controls";

/** 白平衡：RAW 显示 Kelvin（相机 WB 基准 5250K），栅格显示相对色温。 */
export function WbPanel() {
  const source = useStore((s) => s.source);
  const kelvin = useStore((s) => s.params.kelvin);
  const setParam = useStore((s) => s.setParam);
  const raw = isRawSource(source);
  return (
    <div>
      {raw ? (
        <label className="grid grid-cols-[64px_1fr_56px] items-center gap-2 py-0.5">
          <span className="text-xs text-[var(--text-2)]">色温</span>
          <input
            type="range"
            min={2000}
            max={12000}
            step={10}
            value={kelvin === 0 ? 5250 : kelvin}
            onChange={(e) => setParam("kelvin", parseFloat(e.target.value))}
            onDoubleClick={() => setParam("kelvin", 0)}
          />
          <span className="text-right font-mono text-[11px]">
            {kelvin === 0 ? "5250K" : `${kelvin.toFixed(0)}K`}
          </span>
        </label>
      ) : (
        <Slider k="temperature" label="色温" min={-100} max={100} step={1} />
      )}
      <Slider k="tint" label="色调" min={-100} max={100} step={1} />
    </div>
  );
}
