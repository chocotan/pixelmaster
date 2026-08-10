import { useRef } from "react";
import type React from "react";
import { useStore } from "../store";
import { Slider } from "./controls";
import { hslToCss } from "../utils/color";

type Zone = "sh" | "mid" | "hi";

const ZONES: { id: Zone; label: string; hKey: "cgShH" | "cgMidH" | "cgHiH"; sKey: "cgShS" | "cgMidS" | "cgHiS"; lKey: "cgShL" | "cgMidL" | "cgHiL" }[] = [
  { id: "mid", label: "中间调", hKey: "cgMidH", sKey: "cgMidS", lKey: "cgMidL" },
  { id: "sh", label: "阴影", hKey: "cgShH", sKey: "cgShS", lKey: "cgShL" },
  { id: "hi", label: "高光", hKey: "cgHiH", sKey: "cgHiS", lKey: "cgHiL" },
];

/** 单个色轮：角度=色相，半径=饱和度（LR Color Grading 语义） */
function Wheel({ zone, size }: { zone: (typeof ZONES)[number]; size: number }) {
  const params = useStore((s) => s.params);
  const setParam = useStore((s) => s.setParam);
  const ref = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const hue = params[zone.hKey];
  const sat = params[zone.sKey];

  const setFromPointer = (e: React.PointerEvent) => {
    const rect = ref.current!.getBoundingClientRect();
    const x = e.clientX - rect.left - rect.width / 2;
    const y = e.clientY - rect.top - rect.height / 2;
    let deg = (Math.atan2(y, x) * 180) / Math.PI + 90;
    deg = ((deg % 360) + 360) % 360;
    const r = Math.min(1, Math.hypot(x, y) / (rect.width / 2));
    setParam(zone.hKey, Math.round(deg));
    setParam(zone.sKey, Math.round(r * 100));
  };

  const R = size / 2;
  const dotX = R + Math.cos(((hue - 90) * Math.PI) / 180) * (sat / 100) * R;
  const dotY = R + Math.sin(((hue - 90) * Math.PI) / 180) * (sat / 100) * R;

  return (
    <div className="flex flex-col items-center gap-0.5">
      <span className="text-[11px] text-[var(--text-2)]">{zone.label}</span>
      <div
        ref={ref}
        className="relative touch-none rounded-full border border-[var(--hairline)]"
        style={{
          width: size,
          height: size,
          cursor: "crosshair",
          // 角度=色相（conic），半径=饱和度（中心灰 → 边缘纯色的径向衰减）
          background:
            "radial-gradient(circle, #c8c8c8 0%, rgba(200,200,200,0) 68%)," +
            "conic-gradient(hsl(0 85% 55%), hsl(60 85% 55%), hsl(120 85% 55%), hsl(180 85% 55%), hsl(240 85% 55%), hsl(300 85% 55%), hsl(360 85% 55%))",
        }}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          dragging.current = true;
          (e.target as Element).setPointerCapture(e.pointerId);
          setFromPointer(e);
        }}
        onPointerMove={(e) => {
          if (dragging.current) setFromPointer(e);
        }}
        onPointerUp={() => (dragging.current = false)}
        onPointerCancel={() => (dragging.current = false)}
        onDoubleClick={() => setParam(zone.sKey, 0)}
      >
        <span
          className="absolute h-3 w-3 rounded-full border-2 border-white shadow"
          style={{
            left: dotX - 6,
            top: dotY - 6,
            background: hslToCss(hue, 85, 55),
            boxShadow: "0 0 0 1px rgba(35,38,45,.5)",
          }}
        />
      </div>
      <input
        type="range"
        min={-100}
        max={100}
        step={1}
        title={`${zone.label}明度`}
        value={params[zone.lKey]}
        onChange={(e) => setParam(zone.lKey, parseFloat(e.target.value))}
        onDoubleClick={() => setParam(zone.lKey, 0)}
        style={{ width: size }}
      />
    </div>
  );
}

/** 颜色分级：中间调/阴影/高光三轮 + 混合/平衡（LR 布局）。 */
export function ColorGrading() {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex justify-center">
        <Wheel zone={ZONES[0]} size={112} />
      </div>
      <div className="flex justify-center gap-3">
        <Wheel zone={ZONES[1]} size={96} />
        <Wheel zone={ZONES[2]} size={96} />
      </div>
      <div className="grid grid-cols-2 gap-x-3 px-1 text-[9px] text-[var(--text-3)]">
        <span className="text-center">双击色轮复位饱和度</span>
        <span className="text-center">轮下滑杆 = 明度</span>
      </div>
      <Slider k="cgBlend" label="混合" min={0} max={100} step={1} />
      <Slider k="cgBalance" label="平衡" min={-100} max={100} step={1} />
    </div>
  );
}
