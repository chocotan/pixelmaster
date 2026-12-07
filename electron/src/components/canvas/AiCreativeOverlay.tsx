import React from 'react';
import type { AiCreativeRuntimeState, AiCreativeSubMode } from '../../types/editor';

export interface AiBrushStrokePreview {
  points: Array<[number, number]>;
  radiusNorm: number;
  add: boolean;
  kind: 'mask' | 'eraseBack';
}

interface AiCreativeOverlayProps {
  mode: AiCreativeSubMode;
  showMaskOverlay: boolean;
  state?: AiCreativeRuntimeState;
  boxDrag: { start: [number, number]; end: [number, number] } | null;
  brushDrag?: AiBrushStrokePreview | null;
  brushHover?: { pos: [number, number]; radiusNorm: number; add: boolean; kind: 'mask' | 'eraseBack' } | null;
  frameWidth: number;
  frameHeight: number;
}

export const AiCreativeOverlay: React.FC<AiCreativeOverlayProps> = React.memo(
  ({ mode, showMaskOverlay, state, boxDrag, brushDrag, brushHover, frameWidth, frameHeight }) => {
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

          {/* Live brush trail while dragging */}
          {brushDrag && brushDrag.points.length > 0 && (
            <polyline
              points={brushDrag.points
                .map(([x, y]) => `${x * frameWidth},${y * frameHeight}`)
                .join(' ')}
              fill="none"
              stroke={
                brushDrag.kind === 'eraseBack'
                  ? brushDrag.add
                    ? 'rgba(238, 43, 91, 0.55)'
                    : 'rgba(78, 201, 120, 0.65)'
                  : brushDrag.add
                    ? 'rgba(238, 43, 91, 0.6)'
                    : 'rgba(245, 158, 11, 0.6)'
              }
              strokeWidth={Math.max(4, brushDrag.radiusNorm * minEdge * 2)}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Live circular brush cursor */}
          {brushHover && (
            <g>
              <circle
                cx={brushHover.pos[0] * frameWidth}
                cy={brushHover.pos[1] * frameHeight}
                r={Math.max(4, brushHover.radiusNorm * minEdge)}
                fill="none"
                stroke="#FFFFFF"
                strokeWidth={Math.max(1.5, minEdge * 0.002)}
              />
              <circle
                cx={brushHover.pos[0] * frameWidth}
                cy={brushHover.pos[1] * frameHeight}
                r={Math.max(3, brushHover.radiusNorm * minEdge - Math.max(1.5, minEdge * 0.002))}
                fill="none"
                stroke={
                  brushHover.kind === 'eraseBack'
                    ? brushHover.add
                      ? '#EE2B5B'
                      : '#4EC978'
                    : brushHover.add
                      ? '#EE2B5B'
                      : '#F59E0B'
                }
                strokeWidth={Math.max(1.2, minEdge * 0.0016)}
                strokeDasharray={brushHover.add ? undefined : '5 4'}
              />
              <text
                x={brushHover.pos[0] * frameWidth}
                y={brushHover.pos[1] * frameHeight + Math.max(4, minEdge * 0.006)}
                textAnchor="middle"
                fill="#FFFFFF"
                fontSize={Math.max(11, minEdge * 0.014)}
                fontWeight="700"
              >
                {brushHover.add ? '+' : '−'}
              </text>
            </g>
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
