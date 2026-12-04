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

export const HistogramPanel: React.FC<HistogramPanelProps> = React.memo(({ histR, histG, histB, histLuma }) => {
  const { pathR, pathG, pathB, pathL } = useMemo(() => {
    const peak = Math.max(
      1,
      ...histR.slice(2, 254),
      ...histG.slice(2, 254),
      ...histB.slice(2, 254),
      ...histLuma.slice(2, 254),
    );
    return {
      pathR: buildPath(histR, peak, 280, 72),
      pathG: buildPath(histG, peak, 280, 72),
      pathB: buildPath(histB, peak, 280, 72),
      pathL: buildPath(histLuma, peak, 280, 72),
    };
  }, [histR, histG, histB, histLuma]);

  return (
    <div className="bg-pm-surface-0 border border-pm-border rounded overflow-hidden">
      <svg viewBox="0 0 280 72" className="w-full h-[76px] block">
        <line x1="70" y1="0" x2="70" y2="72" stroke="var(--pm-hist-grid)" strokeWidth="1" />
        <line x1="140" y1="0" x2="140" y2="72" stroke="var(--pm-hist-grid)" strokeWidth="1" />
        <line x1="210" y1="0" x2="210" y2="72" stroke="var(--pm-hist-grid)" strokeWidth="1" />
        <path d={pathL} fill="var(--pm-hist-luma)" />
        <path d={pathR} fill="rgba(225,58,68,0.34)" stroke="rgba(240,75,85,0.85)" strokeWidth="1" />
        <path d={pathG} fill="rgba(68,196,95,0.30)" stroke="rgba(84,218,112,0.85)" strokeWidth="1" />
        <path d={pathB} fill="rgba(56,120,238,0.34)" stroke="rgba(78,142,250,0.85)" strokeWidth="1" />
      </svg>
    </div>
  );
});
