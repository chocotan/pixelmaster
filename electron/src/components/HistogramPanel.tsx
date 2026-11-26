import React, { useMemo } from 'react';

interface HistogramPanelProps {
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
}

function buildPath(bins: number[], maxVal: number, width: number, height: number): string {
  if (!bins.length || maxVal <= 0) return `M 0 ${height} L ${width} ${height} Z`;
  const stepX = width / Math.max(bins.length - 1, 1);
  const parts: string[] = [`M 0 ${height}`];
  for (let i = 0; i < bins.length; i += 2) {
    const x = i * stepX;
    const norm = Math.min(1, bins[i] / maxVal);
    const y = height - norm * (height - 4);
    parts.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  parts.push(`L ${width} ${height} Z`);
  return parts.join(' ');
}

export const HistogramPanel: React.FC<HistogramPanelProps> = ({ histR, histG, histB, histLuma }) => {
  const { pathR, pathG, pathB, pathL } = useMemo(() => {
    const peak = Math.max(
      1,
      ...histR.slice(2, 254),
      ...histG.slice(2, 254),
      ...histB.slice(2, 254),
      ...histLuma.slice(2, 254),
    );
    return {
      pathR: buildPath(histR, peak, 276, 68),
      pathG: buildPath(histG, peak, 276, 68),
      pathB: buildPath(histB, peak, 276, 68),
      pathL: buildPath(histLuma, peak, 276, 68),
    };
  }, [histR, histG, histB, histLuma]);

  return (
    <div className="bg-[#141418] border border-[#2A2A34] rounded-lg p-2">
      <div className="flex items-center justify-between text-[10px] text-[#8B8B98] mb-1">
        <span>直方图 (RGB / Luma)</span>
        <span className="font-mono">sRGB</span>
      </div>
      <svg viewBox="0 0 276 68" className="w-full h-[68px] block overflow-hidden rounded bg-[#101013]">
        <line x1="69" y1="0" x2="69" y2="68" stroke="#22222B" strokeWidth="1" />
        <line x1="138" y1="0" x2="138" y2="68" stroke="#22222B" strokeWidth="1" />
        <line x1="207" y1="0" x2="207" y2="68" stroke="#22222B" strokeWidth="1" />
        <path d={pathL} fill="rgba(220,220,232,0.16)" />
        <path d={pathR} fill="rgba(224,108,106,0.34)" stroke="rgba(224,108,106,0.75)" strokeWidth="0.9" />
        <path d={pathG} fill="rgba(123,196,139,0.32)" stroke="rgba(123,196,139,0.75)" strokeWidth="0.9" />
        <path d={pathB} fill="rgba(116,162,222,0.34)" stroke="rgba(116,162,222,0.75)" strokeWidth="0.9" />
      </svg>
    </div>
  );
};
