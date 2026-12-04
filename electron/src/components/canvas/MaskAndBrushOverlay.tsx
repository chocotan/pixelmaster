import React from 'react';
import type { CanvasToolMode, RenderFrame } from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import type { CustomMaskUiState } from '../../state/customMasks';
import type { LiveGpuWarpGrid } from './webglRenderer';
import { LiveBrushPreviewCanvas } from './LiveBrushPreviewCanvas';

export type MaskDragState =
  | { kind: 'brush'; points: Array<[number, number]> }
  | { kind: 'linear'; start: [number, number]; end: [number, number] }
  | { kind: 'radial'; center: [number, number]; edge: [number, number] }
  | null;

interface BrushAndMaskOverlayProps {
  afterFrame: RenderFrame | null;
  frameWidth: number;
  frameHeight: number;
  canvasTool: CanvasToolMode;
  turingUi: TuringUiState;
  liquifyRadiusNorm: number;
  repairRadiusNorm: number;
  repairDrag: { points: Array<[number, number]>; offset?: [number, number] } | null;
  repairSource: [number, number] | null;
  activeRepairOffset: [number, number] | null;
  liquifyWarpGrid: LiveGpuWarpGrid | null;
  toolHover: [number, number] | null;
  maskDrawArmed: boolean;
  customMaskUi: CustomMaskUiState;
  maskDrag: MaskDragState;
  maskHover: [number, number] | null;
}

export const MaskAndBrushOverlay: React.FC<BrushAndMaskOverlayProps> = React.memo(
  ({
    afterFrame,
    frameWidth,
    frameHeight,
    canvasTool,
    turingUi,
    liquifyRadiusNorm,
    repairRadiusNorm,
    repairDrag,
    repairSource,
    activeRepairOffset,
    liquifyWarpGrid,
    toolHover,
    maskDrawArmed,
    customMaskUi,
    maskDrag,
    maskHover,
  }) => {
    const svgW = frameWidth;
    const svgH = frameHeight;
    const minEdge = Math.min(svgW, svgH);

    const showBrush = canvasTool === 'liquify' || canvasTool === 'remove';
    const showMask =
      maskDrawArmed ||
      (customMaskUi.overlay &&
        (customMaskUi.areaScope === 'custom' ||
          (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
        customMaskUi.selectedSlot !== null);

    if (!showBrush && !showMask) return null;

    const unitStroke = Math.max(1.5, minEdge * 0.0022);
    const maskUnitStroke = Math.max(1.5, minEdge * 0.0025);
    const ptR = Math.max(4, minEdge * 0.006);
    const activeRadius =
      (canvasTool === 'liquify' ? liquifyRadiusNorm : repairRadiusNorm) * minEdge;
    const liveSourcePt =
      canvasTool === 'remove' && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')
        ? activeRepairOffset && toolHover
          ? ([toolHover[0] + activeRepairOffset[0], toolHover[1] + activeRepairOffset[1]] as [number, number])
          : repairSource
        : null;

    return (
      <>
        {showBrush && (
          <LiveBrushPreviewCanvas
            afterFrame={afterFrame}
            frameWidth={svgW}
            frameHeight={svgH}
            canvasTool={canvasTool}
            turingUi={turingUi}
            repairRadiusNorm={repairRadiusNorm}
            repairDrag={repairDrag}
            activeRepairOffset={activeRepairOffset}
            toolHover={toolHover}
            liquifyWarpGrid={liquifyWarpGrid}
          />
        )}
        {showBrush && (
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            {canvasTool === 'remove' &&
              turingUi.repairMode === 'spot' &&
              repairDrag &&
              repairDrag.points.length > 0 && (
                <path
                  d={repairDrag.points
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                    .join(' ')}
                  fill="none"
                  stroke="rgba(238, 43, 91, 0.28)"
                  strokeWidth={Math.max(2, repairRadiusNorm * 2 * minEdge)}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}
            {canvasTool === 'remove' && turingUi.repairShowGuides && liveSourcePt && (
              <g>
                {toolHover && (
                  <line
                    x1={liveSourcePt[0] * svgW}
                    y1={liveSourcePt[1] * svgH}
                    x2={toolHover[0] * svgW}
                    y2={toolHover[1] * svgH}
                    stroke="rgba(56, 217, 245, 0.75)"
                    strokeWidth={unitStroke}
                    strokeDasharray={`${unitStroke * 4} ${unitStroke * 3}`}
                  />
                )}
                <circle
                  cx={liveSourcePt[0] * svgW}
                  cy={liveSourcePt[1] * svgH}
                  r={Math.max(4, activeRadius * 0.4)}
                  fill="none"
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.1}
                />
                <line
                  x1={liveSourcePt[0] * svgW - unitStroke * 5}
                  y1={liveSourcePt[1] * svgH}
                  x2={liveSourcePt[0] * svgW + unitStroke * 5}
                  y2={liveSourcePt[1] * svgH}
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.1}
                />
                <line
                  x1={liveSourcePt[0] * svgW}
                  y1={liveSourcePt[1] * svgH - unitStroke * 5}
                  x2={liveSourcePt[0] * svgW}
                  y2={liveSourcePt[1] * svgH + unitStroke * 5}
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.1}
                />
              </g>
            )}
            {toolHover && (
              <g>
                <circle
                  cx={toolHover[0] * svgW}
                  cy={toolHover[1] * svgH}
                  r={Math.max(4, activeRadius)}
                  fill="none"
                  stroke="rgba(0, 0, 0, 0.65)"
                  strokeWidth={unitStroke * 1.8}
                />
                <circle
                  cx={toolHover[0] * svgW}
                  cy={toolHover[1] * svgH}
                  r={Math.max(4, activeRadius)}
                  fill="none"
                  stroke={
                    canvasTool === 'liquify' && turingUi.liquifyTool === 'freeze'
                      ? '#EE2B5B'
                      : canvasTool === 'liquify' && turingUi.liquifyTool === 'thaw'
                        ? '#38D9F5'
                        : '#FFFFFF'
                  }
                  strokeWidth={unitStroke}
                />
                <circle
                  cx={toolHover[0] * svgW}
                  cy={toolHover[1] * svgH}
                  r={Math.max(1.5, unitStroke * 1.1)}
                  fill="#FFFFFF"
                />
              </g>
            )}
          </svg>
        )}

        {showMask && (
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            {customMaskUi.overlay &&
              customMaskUi.selectedSlot !== null &&
              customMaskUi.document.slots[customMaskUi.selectedSlot]?.components.map((comp, idx) => {
                const g = comp.geometry;
                const fill =
                  comp.operation === 'subtract' ? 'rgba(40, 120, 255, 0.25)' : 'rgba(255, 64, 96, 0.35)';
                if (g.kind === 'brush') {
                  const d = g.points
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                    .join(' ');
                  return (
                    <path
                      key={idx}
                      d={d}
                      fill="none"
                      stroke={fill}
                      strokeWidth={Math.max(4, g.radius * 2 * minEdge)}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  );
                }
                if (g.kind === 'radial') {
                  return (
                    <ellipse
                      key={idx}
                      cx={g.center[0] * svgW}
                      cy={g.center[1] * svgH}
                      rx={g.radii[0] * svgW}
                      ry={g.radii[1] * svgH}
                      fill={fill}
                      stroke="rgba(255, 255, 255, 0.75)"
                      strokeWidth={maskUnitStroke}
                    />
                  );
                }
                if (g.kind === 'linear') {
                  return (
                    <g key={idx}>
                      <line
                        x1={g.start[0] * svgW}
                        y1={g.start[1] * svgH}
                        x2={g.end[0] * svgW}
                        y2={g.end[1] * svgH}
                        stroke="#EE2B5B"
                        strokeWidth={maskUnitStroke * 1.3}
                      />
                      <circle cx={g.start[0] * svgW} cy={g.start[1] * svgH} r={ptR} fill="#FFFFFF" stroke="#EE2B5B" strokeWidth={maskUnitStroke} />
                      <circle cx={g.end[0] * svgW} cy={g.end[1] * svgH} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={maskUnitStroke} />
                    </g>
                  );
                }
                return null;
              })}

            {maskDrag?.kind === 'brush' && (
              <path
                d={maskDrag.points
                  .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                  .join(' ')}
                fill="none"
                stroke="rgba(238, 43, 91, 0.55)"
                strokeWidth={Math.max(4, customMaskUi.brushRadius * 2 * minEdge)}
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
                  stroke="#FFFFFF"
                  strokeWidth={maskUnitStroke * 1.2}
                  strokeDasharray={`${ptR} ${ptR * 0.7}`}
                />
                <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" />
                <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" />
              </g>
            )}

            {maskDrag?.kind === 'radial' && (
              <ellipse
                cx={maskDrag.center[0] * svgW}
                cy={maskDrag.center[1] * svgH}
                rx={Math.max(ptR * 3, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
                ry={Math.max(ptR * 3, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
                fill="rgba(238, 43, 91, 0.22)"
                stroke="#FFFFFF"
                strokeWidth={maskUnitStroke}
                strokeDasharray={`${ptR} ${ptR * 0.7}`}
              />
            )}

            {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (
              <circle
                cx={maskHover[0] * svgW}
                cy={maskHover[1] * svgH}
                r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                fill="none"
                stroke="#FFFFFF"
                strokeWidth={maskUnitStroke}
              />
            )}
          </svg>
        )}
      </>
    );
  },
);
