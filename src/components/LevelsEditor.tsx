import { useRef, useState } from "react";
import { useStore } from "../store";

const W = 256;
const H = 120;
const TOP = 8; // 输出手柄行
const BOT = H - 8; // 输入手柄行（贴住直方图底边）
const IDENTITY = [0, 1, 1, 0, 1];

const CHANNELS = [
  { name: "RGB", color: "#2f3540" },
  { name: "R", color: "#d43a3a" },
  { name: "G", color: "#2ea44f" },
  { name: "B", color: "#3b6fd4" },
];

const MASTER_KEYS = [
  "levelsInBlack",
  "levelsInWhite",
  "levelsGamma",
  "levelsOutBlack",
  "levelsOutWhite",
] as const;

type HandleId = 0 | 1 | 2 | 3 | 4; // inBlack, inWhite, gamma, outBlack, outWhite

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** 直方图色阶编辑器：黑场/灰场/白场手柄直接拖在直方图上，支持 RGB 单通道。 */
export function LevelsEditor() {
  const [channel, setChannel] = useState(0); // 0=master, 1..3=R/G/B
  const params = useStore((s) => s.params);
  const setParam = useStore((s) => s.setParam);
  // 底纹 = 色阶级输入（不随本面板手柄拖动变化；只有上游影调变化才更新）
  const hist = useStore((s) => s.levelsUnderlay);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragHandle = useRef<HandleId | null>(null);

  const vals: number[] =
    channel === 0
      ? [
          params.levelsInBlack,
          params.levelsInWhite,
          params.levelsGamma,
          params.levelsOutBlack,
          params.levelsOutWhite,
        ]
      : params.levelsRgb[channel - 1];

  const [inBlack, inWhite, gamma, outBlack, outWhite] = vals;

  const write = (field: HandleId, v: number) => {
    if (channel === 0) {
      setParam(MASTER_KEYS[field], v as never);
    } else {
      const next = params.levelsRgb.map((row, i) =>
        i === channel - 1 ? row.map((x, j) => (j === field ? v : x)) : row,
      );
      setParam("levelsRgb", next);
    }
  };

  // 手柄 x 位置：gamma 手柄显示在「映射到中间灰的输入值」处
  const gammaX = (inBlack + (inWhite - inBlack) * Math.pow(0.5, gamma)) * W;
  // 参考线：输出锚点(顶) → 输入手柄(底) 的斜线 + gamma 竖线（参考图语义）
  const guideLines = [
    { key: "bl", x1: outBlack * W, y1: TOP, x2: inBlack * W, y2: BOT },
    { key: "wh", x1: outWhite * W, y1: TOP, x2: inWhite * W, y2: BOT },
    { key: "gm", x1: gammaX, y1: TOP, x2: gammaX, y2: BOT },
  ];
  // 手柄：gamma 上下两个都可拖（同 id）
  const handles: { id: HandleId; x: number; y: number; shape: "house" | "circle" }[] = [
    { id: 3, x: outBlack * W, y: TOP, shape: "house" },
    { id: 4, x: outWhite * W, y: TOP, shape: "house" },
    { id: 0, x: inBlack * W, y: BOT, shape: "house" },
    { id: 2, x: gammaX, y: BOT, shape: "house" },
    { id: 2, x: gammaX, y: TOP, shape: "circle" },
    { id: 1, x: inWhite * W, y: BOT, shape: "house" },
  ];

  const toX = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    return clamp(((e.clientX - rect.left) / rect.width) * W, 0, W);
  };
  const toY = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    return ((e.clientY - rect.top) / rect.height) * H;
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    const x = toX(e);
    const y = toY(e);
    let best: HandleId | null = null;
    let bestDist = 12;
    for (const h of handles) {
      const d = Math.hypot(h.x - x, (h.y - y) * 0.6);
      if (d < bestDist) {
        bestDist = d;
        best = h.id;
      }
    }
    if (best === null) return;
    e.preventDefault();
    dragHandle.current = best;
    (e.target as Element).setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const h = dragHandle.current;
    if (h === null) return;
    const t = toX(e) / W;
    if (h === 0) write(0, clamp(t, 0, Math.min(0.5, inWhite - 0.01)));
    else if (h === 1) write(1, clamp(t, Math.max(0.5, inBlack + 0.01), 1));
    else if (h === 3) write(3, clamp(t, 0, Math.min(0.5, outWhite - 0.01)));
    else if (h === 4) write(4, clamp(t, Math.max(0.5, outBlack + 0.01), 1));
    else {
      // 手柄位置 = 映射到中灰的输入点：t^(1/gamma)=0.5 ⇒ gamma=ln(t)/ln(0.5)
      // （往左拖 t 减小 → gamma>1 → 中间调提亮，与 PS/LR 一致）
      const tt = clamp((t - inBlack) / (inWhite - inBlack), 0.05, 0.95);
      write(2, clamp(Math.log(tt) / Math.log(0.5), 0.2, 5));
    }
  };

  const onPointerUp = () => {
    dragHandle.current = null;
  };

  const onDoubleClick = (e: React.MouseEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * W;
    const y = ((e.clientY - rect.top) / rect.height) * H;
    for (const h of handles) {
      if (Math.hypot(h.x - x, (h.y - y) * 0.6) < 12) {
        write(h.id, IDENTITY[h.id]);
        return;
      }
    }
  };

  // 直方图底纹（master 显示 RGB 加色混合，单通道显示对应通道）
  const histPath = (arr: number[]) =>
    `M0,${H} ` +
    arr.map((v, i) => `L${((i + 0.5) * W) / arr.length},${H - v * (H - 24)}`).join(" ") +
    ` L${W},${H} Z`;

  const handleShape = (id: HandleId, x: number, y: number, shape: "house" | "circle") => {
    const isWhite = id === 1 || id === 4;
    if (shape === "circle") {
      return (
        <circle
          key={`c${id}`}
          cx={x}
          cy={y}
          r={5.5}
          fill="#8a8f99"
          stroke="#ffffff"
          strokeWidth={1.2}
        />
      );
    }
    // 房子五边形：底排尖朝上，顶排尖朝下
    const fill = isWhite ? "#ffffff" : "#2f3540";
    const stroke = "#2f3540";
    const d = id === 3 || id === 4 ? -1 : 1; // -1 = 顶排（尖朝下）
    const pts =
      d === 1
        ? `${x - 6},${y + 5} ${x - 6},${y - 1} ${x},${y - 6} ${x + 6},${y - 1} ${x + 6},${y + 5} Z`
        : `${x - 6},${y - 5} ${x - 6},${y + 1} ${x},${y + 6} ${x + 6},${y + 1} ${x + 6},${y - 5} Z`;
    return <polygon key={`p${id}`} points={pts} fill={fill} stroke={stroke} strokeWidth={1.2} />;
  };

  const numBox = "rounded bg-[#e7e9ee] px-1.5 py-0.5 text-center font-mono text-[11px] text-[var(--text)]";

  return (
    <div>
      {/* 通道选择 */}
      <div className="mb-1 flex gap-2 px-1">
        {CHANNELS.map((c, i) => (
          <button
            key={c.name}
            title={c.name}
            onClick={() => setChannel(i)}
            className="h-4 w-4 rounded-full border-2 transition"
            style={{
              backgroundColor: i === 0 ? "transparent" : c.color,
              borderColor: c.color,
              boxShadow: channel === i ? `0 0 0 2px ${c.color}55` : undefined,
              opacity: channel === i ? 1 : 0.55,
            }}
          />
        ))}
      </div>

      {/* 输出数值（上排两端） */}
      <div className="mb-0.5 flex justify-between px-0.5">
        <span className={numBox}>{Math.round(outBlack * 255)}</span>
        <span className={numBox}>{Math.round(outWhite * 255)}</span>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none rounded bg-[#f4f5f7]"
        style={{ height: 128, cursor: "ew-resize" }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onDoubleClick={onDoubleClick}
      >
        {hist ? (
          channel === 0 ? (
            <>
              <path d={histPath(hist.r)} fill="rgba(220,40,40,.55)" style={{ mixBlendMode: "multiply" }} />
              <path d={histPath(hist.g)} fill="rgba(40,170,60,.55)" style={{ mixBlendMode: "multiply" }} />
              <path d={histPath(hist.b)} fill="rgba(50,90,220,.55)" style={{ mixBlendMode: "multiply" }} />
            </>
          ) : (
            <path
              d={histPath([hist.r, hist.g, hist.b][channel - 1])}
              fill="rgba(90,96,110,.45)"
            />
          )
        ) : null}
        {/* 参考线：输出锚点→输入手柄斜线 + gamma 竖线 */}
        {guideLines.map((l) => (
          <line
            key={l.key}
            x1={l.x1}
            y1={l.y1}
            x2={l.x2}
            y2={l.y2}
            stroke="rgba(35,38,45,.35)"
            strokeWidth={1}
          />
        ))}
        {handles.map((h) => handleShape(h.id, h.x, h.y, h.shape))}
      </svg>

      {/* 输入数值（下排） */}
      <div className="mt-0.5 grid grid-cols-3 px-0.5 text-center">
        <div>
          <div className={numBox}>{Math.round(inBlack * 255)}</div>
          <div className="mt-0.5 text-[10px] text-[var(--text-2)]">黑场</div>
        </div>
        <div>
          <div className={numBox}>{(gamma - 1).toFixed(2)}</div>
          <div className="mt-0.5 text-[10px] text-[var(--text-2)]">灰场</div>
        </div>
        <div>
          <div className={numBox}>{Math.round(inWhite * 255)}</div>
          <div className="mt-0.5 text-[10px] text-[var(--text-2)]">白场</div>
        </div>
      </div>
      <div className="mt-1 px-0.5 text-[10px] text-[var(--text-3)]">拖动手柄调整 · 双击手柄复位</div>
    </div>
  );
}
