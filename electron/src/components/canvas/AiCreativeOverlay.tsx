import React from 'react';
import type { AiCreativeRuntimeState, AiCreativeSubMode } from '../../types/editor';

interface AiCreativeOverlayProps {
  mode: AiCreativeSubMode;
  showMaskOverlay: boolean;
  state?: AiCreativeRuntimeState;
  boxDrag: { start: [number, number]; end: [number, number] } | null;
  frameWidth: number;
  frameHeight: number;
}

export const AiCreativeOverlay: React.FC<AiCreativeOverlayProps> = React.memo(
  ({ mode, showMaskOverlay, state, boxDrag, frameWidth, frameHeight }) => {
    const minEdge = Math.min(frameWidth, frameHeight);
    return (
      <>
        {showMaskOverlay && state?.overlayDataUrl && (
          <img
            src={state.overlayDataUrl}
            alt=""
            className="absolute inset-0 w-full h-full object-fill pointer-events-none select-none"
          />
        )}
        <svg
          viewBox={`0 0 ${frameWidth} ${frameHeight}`}
          className="absolute inset-0 w-full h-full pointer-events-none"
        >
          {boxDrag && (
            <rect
              x={Math.min(boxDrag.start[0], boxDrag.end[0]) * frameWidth}
              y={Math.min(boxDrag.start[1], boxDrag.end[1]) * frameHeight}
              width={Math.abs(boxDrag.end[0] - boxDrag.start[0]) * frameWidth}
              height={Math.abs(boxDrag.end[1] - boxDrag.start[1]) * frameHeight}
              fill="rgba(238, 43, 91, 0.14)"
              stroke="#EE2B5B"
              strokeWidth={Math.max(2, minEdge * 0.0025)}
              strokeDasharray="8 6"
            />
          )}
          {mode === 'object' &&
            (state?.objectPoints ?? []).map((pt, i) => {
              const r = Math.max(5, minEdge * 0.0065);
              return (
                <circle
                  key={i}
                  cx={pt.x * frameWidth}
                  cy={pt.y * frameHeight}
                  r={r}
                  fill={pt.positive ? '#EE2B5B' : '#F59E0B'}
                  stroke="#FFFFFF"
                  strokeWidth={Math.max(1.5, r * 0.25)}
                />
              );
            })}
          {mode === 'passerby' &&
            (state?.passerbyCandidates ?? []).map((cand, idx) => {
              const selected = state?.selectedPasserbyIds.includes(cand.id) ?? false;
              const x = cand.bboxNorm[0] * frameWidth;
              const y = cand.bboxNorm[1] * frameHeight;
              const w = (cand.bboxNorm[2] - cand.bboxNorm[0]) * frameWidth;
              const h = (cand.bboxNorm[3] - cand.bboxNorm[1]) * frameHeight;
              const sw = Math.max(2, minEdge * 0.0024);
              const color = selected ? '#EE2B5B' : '#4EC978';
              const fontSize = Math.max(12, minEdge * 0.018);
              return (
                <g key={cand.id}>
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={color}
                    strokeWidth={sw}
                    strokeDasharray={selected ? undefined : '8 5'}
                  />
                  <rect
                    x={x}
                    y={Math.max(0, y - fontSize * 1.45)}
                    width={fontSize * 4.5}
                    height={fontSize * 1.4}
                    rx={3}
                    fill={color}
                  />
                  <text
                    x={x + fontSize * 0.35}
                    y={Math.max(fontSize, y - fontSize * 0.38)}
                    fill="#FFFFFF"
                    fontSize={fontSize * 0.85}
                    fontWeight="600"
                  >
                    {selected ? `路人#${idx + 1}` : `主角#${idx + 1}`}
                  </text>
                </g>
              );
            })}
        </svg>
      </>
    );
  },
);
