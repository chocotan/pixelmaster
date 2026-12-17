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
  displayWidth?: number;
}

export const AiCreativeOverlay: React.FC<AiCreativeOverlayProps> = React.memo(
  ({ mode, showMaskOverlay, state, boxDrag, brushDrag, brushHover, frameWidth, frameHeight, displayWidth }) => {
    const minEdge = Math.min(frameWidth, frameHeight);
    const displayScale = Math.max(0.05, (displayWidth ?? frameWidth) / Math.max(1, frameWidth));
    const px = 1 / displayScale;
    const brushDragColor = brushDrag
      ? brushDrag.kind === 'eraseBack'
        ? brushDrag.add
          ? 'rgba(238, 43, 91, 0.55)'
          : 'rgba(78, 201, 120, 0.65)'
        : brushDrag.add
          ? 'rgba(238, 43, 91, 0.6)'
          : 'rgba(245, 158, 11, 0.6)'
      : 'transparent';
    const hoverColor = brushHover
      ? brushHover.kind === 'eraseBack'
        ? brushHover.add
          ? '#EE2B5B'
          : '#4EC978'
        : brushHover.add
          ? '#EE2B5B'
          : '#F59E0B'
      : '#EE2B5B';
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
              strokeWidth={2 * px}
              strokeDasharray={`${6 * px} ${4 * px}`}
            />
          )}

          {/* Live brush trail while dragging */}
          {brushDrag && brushDrag.points.length === 1 && (
            <circle
              cx={brushDrag.points[0][0] * frameWidth}
              cy={brushDrag.points[0][1] * frameHeight}
              r={Math.max(4 * px, brushDrag.radiusNorm * minEdge)}
              fill={brushDragColor}
            />
          )}
          {brushDrag && brushDrag.points.length > 1 && (
            <polyline
              points={brushDrag.points
                .map(([x, y]) => `${x * frameWidth},${y * frameHeight}`)
                .join(' ')}
              fill="none"
              stroke={brushDragColor}
              strokeWidth={Math.max(8 * px, brushDrag.radiusNorm * minEdge * 2)}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Live circular brush cursor (constant CSS screen-pixel ring + dark halo) */}
          {brushHover && (() => {
            const cx = brushHover.pos[0] * frameWidth;
            const cy = brushHover.pos[1] * frameHeight;
            const r = Math.max(3.5 * px, brushHover.radiusNorm * minEdge);
            return (
              <g>
                <circle cx={cx} cy={cy} r={r} fill="none" stroke="rgba(0,0,0,0.65)" strokeWidth={1.9 * px} />
                <circle cx={cx} cy={cy} r={r} fill="none" stroke="#FFFFFF" strokeWidth={1.1 * px} />
                {r >= 8 * px && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={Math.max(2 * px, r - 1.5 * px)}
                    fill="none"
                    stroke={hoverColor}
                    strokeWidth={0.95 * px}
                    strokeDasharray={brushHover.add ? undefined : `${4 * px} ${3 * px}`}
                  />
                )}
                {r >= 9 * px ? (
                  <text
                    x={cx}
                    y={cy}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill="#FFFFFF"
                    stroke="rgba(0,0,0,0.78)"
                    strokeWidth={1.6 * px}
                    paintOrder="stroke"
                    fontSize={10 * px}
                    fontWeight="700"
                  >
                    {brushHover.add ? '+' : '−'}
                  </text>
                ) : (
                  <circle cx={cx} cy={cy} r={1.15 * px} fill="#FFFFFF" stroke="rgba(0,0,0,0.75)" strokeWidth={0.8 * px} />
                )}
              </g>
            );
          })()}

          {mode === 'object' &&
            (state?.objectPoints ?? []).map((pt, i) => {
              const r = 6 * px;
              return (
                <circle
                  key={i}
                  cx={pt.x * frameWidth}
                  cy={pt.y * frameHeight}
                  r={r}
                  fill={pt.positive ? '#EE2B5B' : '#F59E0B'}
                  stroke="#FFFFFF"
                  strokeWidth={2 * px}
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
              const sw = 2 * px;
              const color = selected ? '#EE2B5B' : '#4EC978';
              const fontSize = 12 * px;
              return (
                <g key={cand.id}>
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke="rgba(0,0,0,0.65)"
                    strokeWidth={3.5 * px}
                    strokeDasharray={selected ? undefined : `${6 * px} ${4 * px}`}
                  />
                  <rect
                    x={x}
                    y={y}
                    width={w}
                    height={h}
                    fill="none"
                    stroke={color}
                    strokeWidth={sw}
                    strokeDasharray={selected ? undefined : `${6 * px} ${4 * px}`}
                  />
                  <rect
                    x={x}
                    y={Math.max(0, y - fontSize * 1.55)}
                    width={fontSize * 4.7}
                    height={fontSize * 1.45}
                    rx={3 * px}
                    fill={color}
                  />
                  <text
                    x={x + fontSize * 0.4}
                    y={Math.max(fontSize * 1.05, y - fontSize * 0.42)}
                    fill="#FFFFFF"
                    fontSize={fontSize * 0.88}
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
