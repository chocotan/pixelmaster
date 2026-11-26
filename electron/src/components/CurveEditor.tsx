import React, { useRef, useState } from 'react';
import type { CurveBank, CurvePoint } from '../types/editor';

interface CurveEditorProps {
  curves: CurveBank;
  onChange: (next: CurveBank, commit: boolean) => void;
}

const CHANNELS = [
  { id: 0, label: 'RGB', color: '#ECECEF' },
  { id: 1, label: 'R', color: '#E06C6A' },
  { id: 2, label: 'G', color: '#7BC48B' },
  { id: 3, label: 'B', color: '#74A2DE' },
] as const;

export const CurveEditor: React.FC<CurveEditorProps> = ({ curves, onChange }) => {
  const [channel, setChannel] = useState<number>(0);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const pts = curves[channel] ?? [
    [0, 0],
    [1, 1],
  ];

  const toLocal = (clientX: number, clientY: number): CurvePoint => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return [0.5, 0.5];
    const x = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, 1 - (clientY - rect.top) / rect.height));
    return [x, y];
  };

  const updateChannel = (nextPts: CurvePoint[], commit: boolean) => {
    const nextBank = curves.map((c, idx) => (idx === channel ? nextPts : c)) as CurveBank;
    onChange(nextBank, commit);
  };

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    const hitIdx = pts.findIndex(([px, py]) => Math.hypot(px - nx, py - ny) < 0.055);
    if (e.button === 2) {
      if (hitIdx > 0 && hitIdx < pts.length - 1) {
        updateChannel(pts.filter((_, i) => i !== hitIdx), true);
      }
      return;
    }
    if (hitIdx >= 0) {
      setDragIdx(hitIdx);
      return;
    }
    const inserted = [...pts, [nx, ny] as CurvePoint].sort((a, b) => a[0] - b[0]);
    const idx = inserted.findIndex(([px, py]) => px === nx && py === ny);
    setDragIdx(idx);
    updateChannel(inserted, false);
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (dragIdx === null) return;
    const [nx, ny] = toLocal(e.clientX, e.clientY);
    const nextPts = pts.map((pt, idx) => {
      if (idx !== dragIdx) return pt;
      const minX = idx === 0 ? 0 : idx === pts.length - 1 ? 1 : pts[idx - 1][0] + 0.01;
      const maxX = idx === 0 ? 0 : idx === pts.length - 1 ? 1 : pts[idx + 1][0] - 0.01;
      return [Math.min(maxX, Math.max(minX, nx)), ny] as CurvePoint;
    });
    updateChannel(nextPts, false);
  };

  const handleMouseUp = () => {
    if (dragIdx !== null) {
      setDragIdx(null);
      updateChannel(pts, true);
    }
  };

  const pathD = pts
    .map(([x, y], i) => `${i === 0 ? 'M' : 'L'} ${(x * 200).toFixed(1)} ${((1 - y) * 140).toFixed(1)}`)
    .join(' ');

  return (
    <div className="bg-[#141418] border border-[#2A2A34] rounded-lg p-2.5 select-none">
      <div className="flex items-center justify-between mb-2">
        <div className="flex gap-1">
          {CHANNELS.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => setChannel(c.id)}
              className={`px-2 py-0.5 text-[10px] rounded font-medium border ${
                channel === c.id
                  ? 'border-[#FFDD4C] bg-[#262630] text-[#ECECEF]'
                  : 'border-[#2B2B36] bg-[#18181D] text-[#8B8B98]'
              }`}
              style={{ color: channel === c.id ? c.color : undefined }}
            >
              {c.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => updateChannel([[0, 0], [1, 1]], true)}
          className="text-[10px] text-[#8B8B98] hover:text-[#FFDD4C]"
        >
          重置曲线
        </button>
      </div>
      <svg
        ref={svgRef}
        viewBox="0 0 200 140"
        className="w-full h-[140px] bg-[#0F0F13] rounded border border-[#25252E] cursor-crosshair"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onContextMenu={(e) => e.preventDefault()}
      >
        <line x1="50" y1="0" x2="50" y2="140" stroke="#202028" />
        <line x1="100" y1="0" x2="100" y2="140" stroke="#202028" />
        <line x1="150" y1="0" x2="150" y2="140" stroke="#202028" />
        <line x1="0" y1="35" x2="200" y2="35" stroke="#202028" />
        <line x1="0" y1="70" x2="200" y2="70" stroke="#202028" />
        <line x1="0" y1="105" x2="200" y2="105" stroke="#202028" />
        <line x1="0" y1="140" x2="200" y2="0" stroke="#2B2B35" strokeDasharray="3 3" />
        <path d={pathD} fill="none" stroke={CHANNELS[channel].color} strokeWidth="2" />
        {pts.map(([px, py], i) => (
          <circle
            key={i}
            cx={px * 200}
            cy={(1 - py) * 140}
            r="4"
            fill="#141418"
            stroke="#FFDD4C"
            strokeWidth="1.5"
          />
        ))}
      </svg>
      <p className="mt-1 text-[10px] text-[#6E6E7C]">左键加点/拖拽，右键删除中间控制点</p>
    </div>
  );
};
