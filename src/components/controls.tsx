import { useStore } from "../store";
import type { RenderParams } from "../types";

/** Collapsible panel section. onReset 在头部右侧显示 ↺ 重置按钮（不触发展开/折叠） */
export function Section({
  title,
  children,
  open = false,
  onReset,
}: {
  title: string;
  children: React.ReactNode;
  open?: boolean;
  onReset?: () => void;
}) {
  return (
    <details open={open} className="relative rounded border border-[var(--hairline)] bg-[var(--bg)] px-2.5 py-1.5">
      <summary className="cursor-pointer select-none pr-5 text-xs font-semibold text-[var(--text-2)]">{title}</summary>
      {onReset ? (
        <button
          title="重置本组"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            onReset();
          }}
          className="absolute right-2 top-1.5 text-[13px] leading-none text-[var(--text-3)] transition hover:rotate-[-30deg] hover:text-[var(--text)]"
        >
          ↺
        </button>
      ) : null}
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
