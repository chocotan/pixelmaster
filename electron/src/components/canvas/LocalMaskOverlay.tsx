import type { CropSettings } from '../../types/editor';
import type { PixelSize } from '../../viewport/viewMath';
import {
  sourceLinearToDisplay,
  sourceRadialToDisplay,
  type CustomMaskUiState,
} from '../../state/customMasks';
import { strokePath } from './gestures/coordinates';
import { hasMaskSlot, type MaskHandleKind, type MaskDragState } from './tools/useMaskGestures';

interface LocalMaskOverlayProps {
  frameWidth: number;
  frameHeight: number;
  displayWidth: number;
  sourceSize: PixelSize;
  crop: CropSettings;
  handlesEnabled: boolean;
  altPressed: boolean;
  maskDrawArmed: boolean;
  customMaskUi: CustomMaskUiState;
  maskDrag: MaskDragState;
  maskHover: [number, number] | null;
  onStartMaskHandleDrag: (compIdx: number, handle: MaskHandleKind, e: React.MouseEvent) => void;
  onFlipLinearGradient: (compIdx: number) => void;
}

export function LocalMaskOverlay({
  frameWidth: svgW,
  frameHeight: svgH,
  displayWidth,
  sourceSize,
  crop,
  handlesEnabled,
  altPressed,
  maskDrawArmed,
  customMaskUi,
  maskDrag,
  maskHover,
  onStartMaskHandleDrag,
  onFlipLinearGradient,
}: LocalMaskOverlayProps) {
  const hasActiveCustomSlot = hasMaskSlot(customMaskUi) && customMaskUi.selectedSlot !== null &&
    customMaskUi.active[customMaskUi.selectedSlot];
  const currentSlot = hasActiveCustomSlot && customMaskUi.selectedSlot !== null
    ? customMaskUi.document.slots[customMaskUi.selectedSlot]
    : null;
  const showHandles = handlesEnabled && Boolean(currentSlot?.visible);
  if (!maskDrawArmed && !showHandles && !maskDrag) return null;

  const minEdge = Math.min(svgW, svgH);
  const displayScale = displayWidth > 0 ? displayWidth / Math.max(1, svgW) : 1;
  const px = 1 / Math.max(1e-4, displayScale);
  const maskUnitStroke = 1.6 * px;
  const ptR = 6.5 * px;
  const linearR = 7 * px;
  const radialR = 6.5 * px;

  const handle = (idx: number, kind: MaskHandleKind, x: number, y: number) => {
    const handleR = kind.startsWith('linear-') ? linearR : radialR;
    const center = kind === 'linear-mid' || kind === 'radial-center';
    const edge = !center && kind !== 'linear-start' && kind !== 'linear-end';
    return (
      <g
        className={center ? 'pointer-events-auto cursor-move' : 'pointer-events-auto cursor-grab'}
        onMouseDown={(e) => {
          e.stopPropagation();
          onStartMaskHandleDrag(idx, kind, e);
        }}
      >
        <circle cx={x} cy={y} r={handleR * 1.9} fill="transparent" />
        <circle
          cx={x}
          cy={y}
          r={center ? handleR * 1.15 : handleR}
          fill={kind === 'linear-mid' ? 'rgba(24,24,27,0.92)' : edge ? '#FFFFFF' : '#EE2B5B'}
          stroke={edge ? '#EE2B5B' : '#FFFFFF'}
          strokeWidth={maskUnitStroke}
        />
      </g>
    );
  };

  return (
    <svg
      viewBox={`0 0 ${svgW} ${svgH}`}
      className="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
    >
      {showHandles && currentSlot &&
        currentSlot.components.map((comp, idx) => {
          const g = comp.geometry;
          if (g.kind === 'radial') {
            const rad = sourceRadialToDisplay(g.center, g.radii, sourceSize, crop);
            const cx = rad.center[0] * svgW;
            const cy = rad.center[1] * svgH;
            const rx = Math.max(ptR * 2, rad.radii[0] * svgW);
            const ry = Math.max(ptR * 2, rad.radii[1] * svgH);
            const innerFactor = Math.max(0.05, 1 - g.feather);
            return (
              <g key={idx}>
                <ellipse
                  cx={cx}
                  cy={cy}
                  rx={rx}
                  ry={ry}
                  fill="none"
                  stroke="rgba(0, 0, 0, 0.6)"
                  strokeWidth={2.8 * px}
                />
                <ellipse
                  cx={cx}
                  cy={cy}
                  rx={rx}
                  ry={ry}
                  fill="none"
                  stroke="rgba(255, 255, 255, 0.94)"
                  strokeWidth={maskUnitStroke}
                />
                {g.feather > 0.04 && (
                  <ellipse
                    cx={cx}
                    cy={cy}
                    rx={rx * innerFactor}
                    ry={ry * innerFactor}
                    fill="none"
                    stroke="rgba(255, 255, 255, 0.65)"
                    strokeWidth={1.15 * px}
                    strokeDasharray={`${5 * px} ${4 * px}`}
                  />
                )}
                {handle(idx, 'radial-center', cx, cy)}
                {handle(idx, 'radial-left', cx - rx, cy)}
                {handle(idx, 'radial-right', cx + rx, cy)}
                {handle(idx, 'radial-top', cx, cy - ry)}
                {handle(idx, 'radial-bottom', cx, cy + ry)}
              </g>
            );
          }
          if (g.kind === 'linear') {
            const lin = sourceLinearToDisplay(g.start, g.end, sourceSize, crop);
            const x1 = lin.start[0] * svgW;
            const y1 = lin.start[1] * svgH;
            const x2 = lin.end[0] * svgW;
            const y2 = lin.end[1] * svgH;
            const mx = (x1 + x2) * 0.5;
            const my = (y1 + y2) * 0.5;
            const dx = x2 - x1;
            const dy = y2 - y1;
            const len = Math.max(1, Math.hypot(dx, dy));
            const perpLen = Math.max(minEdge * 0.14, 56 * px);
            const nxPerp = (-dy / len) * perpLen;
            const nyPerp = (dx / len) * perpLen;
            const halfFeather = g.feather * 0.5;
            const f1x = mx - dx * halfFeather;
            const f1y = my - dy * halfFeather;
            const f2x = mx + dx * halfFeather;
            const f2y = my + dy * halfFeather;
            return (
              <g key={idx}>
                {g.feather > 0.02 && (
                  <>
                    <line
                      x1={f1x - nxPerp}
                      y1={f1y - nyPerp}
                      x2={f1x + nxPerp}
                      y2={f1y + nyPerp}
                      stroke="rgba(255,255,255,0.65)"
                      strokeWidth={1.25 * px}
                      strokeDasharray={`${5 * px} ${4 * px}`}
                    />
                    <line
                      x1={f2x - nxPerp}
                      y1={f2y - nyPerp}
                      x2={f2x + nxPerp}
                      y2={f2y + nyPerp}
                      stroke="rgba(255,255,255,0.65)"
                      strokeWidth={1.25 * px}
                      strokeDasharray={`${5 * px} ${4 * px}`}
                    />
                  </>
                )}
                <line
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="rgba(0,0,0,0.65)"
                  strokeWidth={3.0 * px}
                />
                <line
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="#EE2B5B"
                  strokeWidth={1.8 * px}
                />
                {handle(idx, 'linear-start', x1, y1)}
                {handle(idx, 'linear-mid', mx, my)}
                {handle(idx, 'linear-end', x2, y2)}
                <g
                  className="pointer-events-auto cursor-pointer"
                  onMouseDown={(e) => {
                    e.stopPropagation();
                    onFlipLinearGradient(idx);
                  }}
                >
                  <circle
                    cx={mx + 22 * px}
                    cy={my - 22 * px}
                    r={11 * px}
                    fill="rgba(18, 18, 22, 0.9)"
                    stroke="rgba(255,255,255,0.85)"
                    strokeWidth={1.2 * px}
                  />
                  <text
                    x={mx + 22 * px}
                    y={my - 22 * px}
                    fill="#FFFFFF"
                    fontSize={12 * px}
                    fontWeight={700}
                    textAnchor="middle"
                    dominantBaseline="central"
                  >
                    ⇄
                  </text>
                </g>
              </g>
            );
          }
          return null;
        })}

      {maskDrag?.kind === 'brush' && (
        <path
          d={strokePath(maskDrag.points, svgW, svgH)}
          fill="none"
          stroke={
            (maskDrag.altKey ? customMaskUi.operation !== 'subtract' : customMaskUi.operation === 'subtract')
              ? 'rgba(56, 148, 255, 0.55)'
              : 'rgba(238, 43, 91, 0.58)'
          }
          strokeWidth={Math.max(12 * px, customMaskUi.brushRadius * 2 * minEdge)}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      )}

      {maskDrag?.kind === 'linear' && (
        <g>
          <line
            x1={maskDrag.start[0] * svgW}
            y1={maskDrag.start[1] * svgH}
            x2={maskDrag.end[0] * svgW}
            y2={maskDrag.end[1] * svgH}
            stroke="rgba(0, 0, 0, 0.65)"
            strokeWidth={3.0 * px}
          />
          <line
            x1={maskDrag.start[0] * svgW}
            y1={maskDrag.start[1] * svgH}
            x2={maskDrag.end[0] * svgW}
            y2={maskDrag.end[1] * svgH}
            stroke="#FFFFFF"
            strokeWidth={1.8 * px}
            strokeDasharray={`${6 * px} ${4 * px}`}
          />
          <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={1.4 * px} />
          <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" stroke="rgba(0,0,0,0.7)" strokeWidth={1.4 * px} />
        </g>
      )}

      {maskDrag?.kind === 'radial' && (
        <g>
          <ellipse
            cx={maskDrag.center[0] * svgW}
            cy={maskDrag.center[1] * svgH}
            rx={Math.max(ptR * 2, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
            ry={Math.max(ptR * 2, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
            fill="none"
            stroke="rgba(0, 0, 0, 0.65)"
            strokeWidth={3.0 * px}
          />
          <ellipse
            cx={maskDrag.center[0] * svgW}
            cy={maskDrag.center[1] * svgH}
            rx={Math.max(ptR * 2, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
            ry={Math.max(ptR * 2, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
            fill="rgba(238, 43, 91, 0.24)"
            stroke="#FFFFFF"
            strokeWidth={1.6 * px}
            strokeDasharray={`${6 * px} ${4 * px}`}
          />
        </g>
      )}

      {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (() => {
        const cx = maskHover[0] * svgW;
        const cy = maskHover[1] * svgH;
        const outerR = Math.max(3.5 * px, customMaskUi.brushRadius * minEdge);
        const innerR = outerR * Math.max(0.08, 1 - customMaskUi.feather * 0.85);
        const isSub = altPressed
          ? customMaskUi.operation !== 'subtract'
          : customMaskUi.operation === 'subtract';
        const strokeCol = isSub ? '#38BDF8' : '#FFFFFF';
        return (
          <g>
            <circle
              cx={cx}
              cy={cy}
              r={outerR}
              fill="none"
              stroke="rgba(0, 0, 0, 0.65)"
              strokeWidth={1.9 * px}
            />
            <circle
              cx={cx}
              cy={cy}
              r={outerR}
              fill="none"
              stroke={strokeCol}
              strokeWidth={1.1 * px}
            />
            {innerR >= 5 * px && innerR < outerR - 3.5 * px && (
              <circle
                cx={cx}
                cy={cy}
                r={innerR}
                fill="none"
                stroke={strokeCol}
                strokeOpacity={0.55}
                strokeWidth={0.9 * px}
                strokeDasharray={`${3.5 * px} ${2.5 * px}`}
              />
            )}
            {outerR >= 9 * px ? (
              <text
                x={cx}
                y={cy}
                fill={strokeCol}
                stroke="rgba(0,0,0,0.8)"
                strokeWidth={1.6 * px}
                paintOrder="stroke"
                fontSize={10 * px}
                fontWeight={700}
                textAnchor="middle"
                dominantBaseline="central"
              >
                {isSub ? '−' : '+'}
              </text>
            ) : (
              <circle
                cx={cx}
                cy={cy}
                r={1.15 * px}
                fill={strokeCol}
                stroke="rgba(0,0,0,0.75)"
                strokeWidth={0.8 * px}
              />
            )}
          </g>
        );
      })()}
    </svg>
  );
}
