import { useStore } from "../store";
import type { RenderParams } from "../types";

/** Collapsible panel section. */
export function Section({
  title,
  children,
  open = false,
}: {
  title: string;
  children: React.ReactNode;
  open?: boolean;
}) {
  return (
    <details open={open} className="rounded border border-[var(--hairline)] bg-[var(--bg)] px-2.5 py-1.5">
      <summary className="cursor-pointer select-none text-xs font-semibold text-[var(--text-2)]">{title}</summary>
      <div className="pt-1">{children}</div>
    </details>
  );
}

/** Generic render-param slider row (double-click resets to 0). */
export function Slider({
  k,
  label,
  min,
  max,
  step,
}: {
  k: keyof RenderParams;
  label: string;
  min: number;
  max: number;
  step: number;
}) {
  const value = useStore((s) => s.params[k] as number);
  const setParam = useStore((s) => s.setParam);
  return (
    <label className="grid grid-cols-[64px_1fr_44px] items-center gap-2 py-0.5">
      <span className="text-xs text-[var(--text-2)]">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => setParam(k, parseFloat(e.target.value) as never)}
        onDoubleClick={() => setParam(k, 0 as never)}
      />
      <span className="text-right font-mono text-[11px]">
        {step < 0.1 ? value.toFixed(2) : value.toFixed(step < 1 ? 1 : 0)}
      </span>
    </label>
  );
}
