import { isRawSource } from "../../types";
import { useStore } from "../../store";

/** 白平衡预设（对齐像素蛋糕：原照设置 / 自动 / 自定义） */
const PRESET_ASHOT = 0;
const PRESET_AUTO = 1;

const fmtSigned = (v: number) => (v > 0 ? `+${v.toFixed(0)}` : v.toFixed(0));

/** 白平衡：预设 + 渐变滑杆 + 吸管。RAW 显示 Kelvin，栅格显示相对色温。 */
export function WbPanel() {
  const source = useStore((s) => s.source);
  const params = useStore((s) => s.params);
  const setParam = useStore((s) => s.setParam);
  const setParams = useStore((s) => s.setParams);
  const wbPicker = useStore((s) => s.wbPicker);
  const setWbPicker = useStore((s) => s.setWbPicker);
  const requestAutoWb = useStore((s) => s.requestAutoWb);
  const raw = isRawSource(source);

  const { kelvin, temperature, tint } = params;
  const asShotKelvin = source?.asShotWb?.kelvin ?? 6500;
  const asShotTint = source?.asShotWb?.tint ?? 0;
  const displayKelvin = raw && kelvin === 0 ? asShotKelvin : kelvin;
  const displayTint = raw && kelvin === 0
    ? Math.min(100, Math.max(-100, asShotTint + tint))
    : tint;

  const preset = raw
    ? kelvin === 0 && tint === 0
      ? PRESET_ASHOT
      : "custom"
    : temperature === 0 && tint === 0
      ? PRESET_ASHOT
      : "custom";

  const onPreset = (v: string) => {
    if (v === "custom") return;
    const i = Number(v);
    if (i === PRESET_ASHOT) {
      if (raw) {
        setParams({ kelvin: 0, tint: 0 }, "wb:as-shot");
      } else {
        setParams({ temperature: 0, tint: 0 }, "wb:as-shot");
      }
    } else if (i === PRESET_AUTO) {
      requestAutoWb();
    }
  };

  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-[64px_1fr_28px] items-center gap-2">
        <span className="text-xs text-[var(--text-2)]">白平衡</span>
        <select
          value={preset}
          onChange={(e) => onPreset(e.target.value)}
          className="w-full rounded border border-[var(--hairline)] bg-[var(--bg)] px-1.5 py-1 text-xs text-[var(--text)] outline-none"
        >
          <option value={PRESET_ASHOT}>原照设置</option>
          <option value={PRESET_AUTO}>自动</option>
          {preset === "custom" && <option value="custom">自定义</option>}
        </select>
        <button
          title="白平衡吸管：点击画面中的中性灰区域"
          onClick={() => setWbPicker(!wbPicker)}
          className={`grid h-6 w-6 place-items-center rounded border transition ${
            wbPicker
              ? "border-[var(--accent)] text-[var(--accent)]"
              : "border-[var(--hairline)] text-[var(--text-2)] hover:text-[var(--text)]"
          }`}
        >
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="currentColor">
            <path d="M20.71 5.63a2 2 0 0 0 0-2.83 2 2 0 0 0-2.83 0l-3.1 3.1-1.77-1.77-1.41 1.41 1.06 1.06-8.49 8.49V17a2 2 0 0 0 2 2h1.9l8.49-8.49 1.06 1.06 1.41-1.41-1.77-1.77zM7.07 18.07 5.93 16.93l7.07-7.07 1.14 1.14z" />
          </svg>
        </button>
      </div>

      <div>
        <div className="flex items-baseline justify-between px-0.5">
          <span className="text-xs text-[var(--text-2)]">色温</span>
          <span className="font-mono text-[11px] text-[var(--text)]">
            {raw ? `${displayKelvin.toFixed(0)}K` : fmtSigned(temperature)}
          </span>
        </div>
        {raw ? (
          <input
            type="range"
            className="wb-temp w-full"
            min={2000}
            max={12000}
            step={10}
            value={displayKelvin}
            onChange={(e) => {
              const next = parseFloat(e.target.value);
              if (kelvin === 0) {
                setParams({ kelvin: next, tint: displayTint }, "wb:temperature");
              } else {
                setParam("kelvin", next);
              }
            }}
            onDoubleClick={() => {
              const offset = kelvin === 0
                ? tint
                : Math.min(100, Math.max(-100, tint - asShotTint));
              setParams({ kelvin: 0, tint: offset }, "wb:temperature-reset");
            }}
          />
        ) : (
          <input
            type="range"
            className="wb-temp w-full"
            min={-100}
            max={100}
            step={1}
            value={temperature}
            onChange={(e) => setParam("temperature", parseFloat(e.target.value))}
            onDoubleClick={() => setParam("temperature", 0)}
          />
        )}
      </div>

      <div>
        <div className="flex items-baseline justify-between px-0.5">
          <span className="text-xs text-[var(--text-2)]">色调</span>
          <span className="font-mono text-[11px] text-[var(--text)]">{fmtSigned(displayTint)}</span>
        </div>
        <input
          type="range"
          className="wb-tint w-full"
          min={-100}
          max={100}
          step={1}
          value={displayTint}
          onChange={(e) => {
            const next = parseFloat(e.target.value);
            if (raw && kelvin === 0) {
              setParams({ kelvin: asShotKelvin, tint: next }, "wb:tint");
            } else {
              setParam("tint", next);
            }
          }}
          onDoubleClick={() => {
            if (raw && kelvin === 0) {
              setParams({ kelvin: 0, tint: 0 }, "wb:tint-reset");
            } else {
              setParam("tint", 0);
            }
          }}
        />
      </div>

      {wbPicker && (
        <div className="px-0.5 text-[10px] text-[var(--accent)]">
          吸管已激活：点击画面中的中性灰/白区域（Esc 取消）
        </div>
      )}
    </div>
  );
}
