import React from 'react';
import type { CanvasToolMode } from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import type { CustomMaskUiState } from '../../state/customMasks';
import type { RepairStrokePayload } from '../../services/nativeClient';
import type { LiveGpuWarpGrid } from './webglRenderer';
import { LiquifyMeshOverlay } from './LiquifyMeshOverlay';

export type MaskDragState =
  | { kind: 'brush'; points: Array<[number, number]> }
  | { kind: 'linear'; start: [number, number]; end: [number, number] }
  | { kind: 'radial'; center: [number, number]; edge: [number, number] }
  | null;

interface BrushAndMaskOverlayProps {
  frameWidth: number;
  frameHeight: number;
  canvasTool: CanvasToolMode;
  editorUi: EditorUiState;
  liquifyRadiusNorm: number;
  repairRadiusNorm: number;
  repairDrag: { points: Array<[number, number]>; offset?: [number, number] } | null;
  pendingRepairStroke?: RepairStrokePayload | null;
  repairSource: [number, number] | null;
  activeRepairOffset: [number, number] | null;
  pickingRepairSource?: boolean;
  altPressed?: boolean;
  liquifyWarpGrid: LiveGpuWarpGrid | null;
  toolHover: [number, number] | null;
  maskDrawArmed: boolean;
  customMaskUi: CustomMaskUiState;
  maskDrag: MaskDragState;
  maskHover: [number, number] | null;
}

export const MaskAndBrushOverlay: React.FC<BrushAndMaskOverlayProps> = React.memo(
  ({
    frameWidth,
    frameHeight,
    canvasTool,
    editorUi,
    liquifyRadiusNorm,
    repairRadiusNorm,
    repairDrag,
    pendingRepairStroke = null,
    repairSource,
    activeRepairOffset,
    pickingRepairSource = false,
    altPressed = false,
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
    const repairPath = repairDrag ?? pendingRepairStroke;

    const showBrush = canvasTool === 'liquify' || canvasTool === 'remove';
    const showMask =
      maskDrawArmed ||
      (customMaskUi.overlay &&
        (customMaskUi.areaScope === 'custom' ||
          (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
        customMaskUi.selectedSlot !== null);

    if (!showBrush && !showMask) return null;

    const unitStroke = Math.max(1.2, minEdge * 0.0018);
    const maskUnitStroke = Math.max(1.5, minEdge * 0.0025);
    const ptR = Math.max(4, minEdge * 0.006);
    const activeRadius =
      (canvasTool === 'liquify' ? liquifyRadiusNorm : repairRadiusNorm) * minEdge;
    const isSourcePickMode =
      canvasTool === 'remove' &&
      (editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') &&
      (pickingRepairSource ||
        altPressed ||
        (editorUi.repairMode === 'stamp' && !repairSource));
    const liveSourcePt =
      canvasTool === 'remove' &&
      !isSourcePickMode &&
      (editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch')
        ? activeRepairOffset && toolHover
          ? ([toolHover[0] + activeRepairOffset[0], toolHover[1] + activeRepairOffset[1]] as [number, number])
          : repairSource
        : null;

    return (
      <>
        {canvasTool === 'liquify' && editorUi.liquifyShowMesh && (
          <LiquifyMeshOverlay frameWidth={svgW} frameHeight={svgH} grid={liquifyWarpGrid} />
        )}
        {showBrush && (
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            className="absolute inset-0 w-full h-full pointer-events-none"
          >
            {canvasTool === 'remove' && repairPath && repairPath.points.length > 0 && (
                <path
                  d={repairPath.points
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                    .join(' ')}
                  fill="none"
                  stroke="rgba(238, 43, 91, 0.28)"
                  strokeWidth={Math.max(2, repairRadiusNorm * 2 * minEdge)}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}
            {canvasTool === 'remove' && editorUi.repairShowGuides && liveSourcePt && (
              <g>
                {toolHover && (
                  <line
                    x1={liveSourcePt[0] * svgW}
                    y1={liveSourcePt[1] * svgH}
                    x2={toolHover[0] * svgW}
                    y2={toolHover[1] * svgH}
                    stroke="rgba(56, 217, 245, 0.72)"
                    strokeWidth={unitStroke}
                    strokeDasharray={`${unitStroke * 4} ${unitStroke * 3}`}
                  />
                )}
                <circle
                  cx={liveSourcePt[0] * svgW}
                  cy={liveSourcePt[1] * svgH}
                  r={Math.max(4, activeRadius)}
                  fill="none"
                  stroke="rgba(0, 0, 0, 0.55)"
                  strokeWidth={unitStroke * 1.6}
                />
                <circle
                  cx={liveSourcePt[0] * svgW}
                  cy={liveSourcePt[1] * svgH}
                  r={Math.max(4, activeRadius)}
                  fill="none"
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.05}
                  strokeDasharray={`${unitStroke * 3} ${unitStroke * 2}`}
                />
                <line
                  x1={liveSourcePt[0] * svgW - unitStroke * 5}
                  y1={liveSourcePt[1] * svgH}
                  x2={liveSourcePt[0] * svgW + unitStroke * 5}
                  y2={liveSourcePt[1] * svgH}
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.15}
                />
                <line
                  x1={liveSourcePt[0] * svgW}
                  y1={liveSourcePt[1] * svgH - unitStroke * 5}
                  x2={liveSourcePt[0] * svgW}
                  y2={liveSourcePt[1] * svgH + unitStroke * 5}
                  stroke="#38D9F5"
                  strokeWidth={unitStroke * 1.15}
                />
              </g>
            )}
            {toolHover &&
              (() => {
                const cx = toolHover[0] * svgW;
                const cy = toolHover[1] * svgH;
                const outerR = Math.max(4, activeRadius);
                const isLiquify = canvasTool === 'liquify';
                const effectiveLiquifyMode = isLiquify
                  ? altPressed && editorUi.liquifyTool === 'bloat'
                    ? 'pucker'
                    : altPressed && editorUi.liquifyTool === 'pucker'
                      ? 'bloat'
                      : altPressed && editorUi.liquifyTool === 'freeze'
                        ? 'thaw'
                        : altPressed && editorUi.liquifyTool === 'thaw'
                          ? 'freeze'
                          : editorUi.liquifyTool
                  : null;
                const strokeColor = isSourcePickMode
                  ? '#38D9F5'
                  : isLiquify
                    ? effectiveLiquifyMode === 'freeze'
                      ? '#EE2B5B'
                      : effectiveLiquifyMode === 'thaw'
                        ? '#22C55E'
                        : effectiveLiquifyMode === 'reconstruct' || effectiveLiquifyMode === 'smooth'
                          ? '#38D9F5'
                          : effectiveLiquifyMode === 'twirl'
                            ? '#F59E0B'
                            : '#FFFFFF'
                    : '#FFFFFF';
                const innerR = isLiquify
                  ? Math.max(2, outerR * (0.22 + 0.68 * (editorUi.liquifyPressure / 100)))
                  : editorUi.repairDensity < 95
                    ? Math.max(2, outerR * (0.25 + 0.72 * (editorUi.repairDensity / 100)))
                    : 0;
                const crossLen = Math.max(3, Math.min(outerR * 0.28, unitStroke * 4.5));
                const modeGlyph = isSourcePickMode
                  ? '⊕'
                  : isLiquify
                    ? effectiveLiquifyMode === 'bloat'
                      ? '+'
                      : effectiveLiquifyMode === 'pucker'
                        ? '−'
                        : effectiveLiquifyMode === 'twirl'
                          ? altPressed ? '↺' : '↻'
                          : effectiveLiquifyMode === 'pushLeft'
                            ? altPressed ? '→' : '←'
                            : effectiveLiquifyMode === 'smooth'
                              ? '≈'
                              : null
                    : null;
                const cursorTag = isSourcePickMode
                  ? '点击吸取取样源点'
                  : isLiquify && altPressed && (effectiveLiquifyMode === 'twirl' || effectiveLiquifyMode === 'pushLeft' || editorUi.liquifyTool === 'bloat' || editorUi.liquifyTool === 'pucker' || editorUi.liquifyTool === 'freeze' || editorUi.liquifyTool === 'thaw')
                    ? 'Alt 反向'
                    : null;
                return (
                  <g>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={outerR}
                      fill="none"
                      stroke="rgba(0, 0, 0, 0.65)"
                      strokeWidth={unitStroke * 1.8}
                    />
                    <circle
                      cx={cx}
                      cy={cy}
                      r={outerR}
                      fill="none"
                      stroke={strokeColor}
                      strokeWidth={unitStroke}
                    />
                    {innerR >= 4 && innerR < outerR - unitStroke * 2 && (
                      <circle
                        cx={cx}
                        cy={cy}
                        r={innerR}
                        fill="none"
                        stroke={strokeColor}
                        strokeOpacity={0.55}
                        strokeWidth={unitStroke * 0.75}
                        strokeDasharray={`${unitStroke * 3} ${unitStroke * 2.5}`}
                      />
                    )}
                    <line
                      x1={cx - crossLen}
                      y1={cy}
                      x2={cx + crossLen}
                      y2={cy}
                      stroke="rgba(0, 0, 0, 0.7)"
                      strokeWidth={unitStroke * 1.7}
                    />
                    <line
                      x1={cx}
                      y1={cy - crossLen}
                      x2={cx}
                      y2={cy + crossLen}
                      stroke="rgba(0, 0, 0, 0.7)"
                      strokeWidth={unitStroke * 1.7}
                    />
                    <line
                      x1={cx - crossLen}
                      y1={cy}
                      x2={cx + crossLen}
                      y2={cy}
                      stroke={strokeColor}
                      strokeWidth={unitStroke * 0.85}
                    />
                    <line
                      x1={cx}
                      y1={cy - crossLen}
                      x2={cx}
                      y2={cy + crossLen}
                      stroke={strokeColor}
                      strokeWidth={unitStroke * 0.85}
                    />
                    {modeGlyph && outerR >= unitStroke * 10 && (
                      <text
                        x={cx + outerR * 0.7}
                        y={cy - outerR * 0.7}
                        fill={strokeColor}
                        stroke="rgba(0, 0, 0, 0.75)"
                        strokeWidth={unitStroke * 0.8}
                        paintOrder="stroke"
                        fontSize={Math.max(10, unitStroke * 7.5)}
                        fontWeight={700}
                        textAnchor="middle"
                        dominantBaseline="central"
                      >
                        {modeGlyph}
                      </text>
                    )}
                    {cursorTag && (
                      <text
                        x={cx}
                        y={cy + outerR + unitStroke * 9}
                        fill={isSourcePickMode ? '#38D9F5' : '#FBBF24'}
                        stroke="rgba(0, 0, 0, 0.85)"
                        strokeWidth={unitStroke * 1.4}
                        paintOrder="stroke"
                        fontSize={Math.max(11, unitStroke * 6.5)}
                        fontWeight={600}
                        textAnchor="middle"
                      >
                        {cursorTag}
                      </text>
                    )}
                  </g>
                );
              })()}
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
                    <g key={idx}>
                      <ellipse
                        cx={g.center[0] * svgW}
                        cy={g.center[1] * svgH}
                        rx={g.radii[0] * svgW}
                        ry={g.radii[1] * svgH}
                        fill="none"
                        stroke="rgba(0, 0, 0, 0.55)"
                        strokeWidth={maskUnitStroke * 2.1}
                      />
                      <ellipse
                        cx={g.center[0] * svgW}
                        cy={g.center[1] * svgH}
                        rx={g.radii[0] * svgW}
                        ry={g.radii[1] * svgH}
                        fill={fill}
                        stroke="rgba(255, 255, 255, 0.9)"
                        strokeWidth={maskUnitStroke}
                      />
                    </g>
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
                  stroke="rgba(0, 0, 0, 0.55)"
                  strokeWidth={maskUnitStroke * 2.2}
                />
                <line
                  x1={maskDrag.start[0] * svgW}
                  y1={maskDrag.start[1] * svgH}
                  x2={maskDrag.end[0] * svgW}
                  y2={maskDrag.end[1] * svgH}
                  stroke="#FFFFFF"
                  strokeWidth={maskUnitStroke * 1.2}
                  strokeDasharray={`${ptR} ${ptR * 0.7}`}
                />
                <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" stroke="rgba(0,0,0,0.5)" strokeWidth={maskUnitStroke * 0.7} />
                <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" stroke="rgba(0,0,0,0.65)" strokeWidth={maskUnitStroke * 0.8} />
              </g>
            )}

            {maskDrag?.kind === 'radial' && (
              <g>
                <ellipse
                  cx={maskDrag.center[0] * svgW}
                  cy={maskDrag.center[1] * svgH}
                  rx={Math.max(ptR * 3, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
                  ry={Math.max(ptR * 3, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
                  fill="none"
                  stroke="rgba(0, 0, 0, 0.55)"
                  strokeWidth={maskUnitStroke * 2.1}
                />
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
              </g>
            )}

            {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (
              <g>
                <circle
                  cx={maskHover[0] * svgW}
                  cy={maskHover[1] * svgH}
                  r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                  fill="none"
                  stroke="rgba(0, 0, 0, 0.55)"
                  strokeWidth={maskUnitStroke * 2.1}
                />
                <circle
                  cx={maskHover[0] * svgW}
                  cy={maskHover[1] * svgH}
                  r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                  fill="none"
                  stroke="#FFFFFF"
                  strokeWidth={maskUnitStroke}
                />
              </g>
            )}
          </svg>
        )}
      </>
    );
  },
);
