import React from 'react';
import type { CanvasToolMode, CropSettings } from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import {
  sourceBrushRadiusToDisplay,
  sourceLinearToDisplay,
  sourceRadialToDisplay,
  sourceStrokePointsToDisplay,
  type CustomMaskUiState,
} from '../../state/customMasks';
import type { RepairStrokePayload } from '../../services/nativeClient';
import type { LiveGpuWarpGrid } from './webglRenderer';
import { LiquifyMeshOverlay } from './LiquifyMeshOverlay';

export type MaskHandleKind =
  | 'linear-start'
  | 'linear-end'
  | 'linear-mid'
  | 'radial-center'
  | 'radial-right'
  | 'radial-left'
  | 'radial-top'
  | 'radial-bottom';

export type MaskDragState =
  | { kind: 'brush'; points: Array<[number, number]>; altKey?: boolean }
  | { kind: 'linear'; start: [number, number]; end: [number, number]; altKey?: boolean }
  | { kind: 'radial'; center: [number, number]; edge: [number, number]; altKey?: boolean }
  | null;

interface BrushAndMaskOverlayProps {
  frameWidth: number;
  frameHeight: number;
  sourceSize: { width: number; height: number };
  crop: CropSettings;
  localModeActive?: boolean;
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
  onStartMaskHandleDrag?: (compIdx: number, handle: MaskHandleKind, e: React.MouseEvent) => void;
  onFlipLinearGradient?: (compIdx: number) => void;
}

export const MaskAndBrushOverlay: React.FC<BrushAndMaskOverlayProps> = React.memo(
  ({
    frameWidth,
    frameHeight,
    sourceSize,
    crop,
    localModeActive = false,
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
    onStartMaskHandleDrag,
    onFlipLinearGradient,
  }) => {
    const svgW = frameWidth;
    const svgH = frameHeight;
    const minEdge = Math.min(svgW, svgH);
    const repairPath = repairDrag ?? pendingRepairStroke;

    const showBrush = canvasTool === 'liquify' || canvasTool === 'remove';
    const hasActiveCustomSlot =
      (customMaskUi.areaScope === 'custom' ||
        (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
      customMaskUi.selectedSlot !== null &&
      customMaskUi.active[customMaskUi.selectedSlot];
    const showHandles = localModeActive && canvasTool === 'none' && hasActiveCustomSlot;
    const showMask = maskDrawArmed || showHandles || (customMaskUi.overlay && hasActiveCustomSlot);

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
            {canvasTool === 'remove' && repairPath && repairPath.points.length > 0 && (() => {
              const strokeOffset =
                'offset' in repairPath
                  ? repairPath.offset
                  : 'sourceOffset' in repairPath
                    ? repairPath.sourceOffset
                    : undefined;
              return (
                <g>
                  {strokeOffset && (
                    <path
                      d={repairPath.points
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${(pt[0] + strokeOffset[0]) * svgW} ${(pt[1] + strokeOffset[1]) * svgH}`)
                        .join(' ')}
                      fill="none"
                      stroke="rgba(56, 217, 245, 0.32)"
                      strokeWidth={Math.max(2, repairRadiusNorm * 2 * minEdge)}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeDasharray={`${unitStroke * 4} ${unitStroke * 3}`}
                    />
                  )}
                  <path
                    d={repairPath.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.34)"
                    strokeWidth={Math.max(2, repairRadiusNorm * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </g>
              );
            })()}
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
                  : (() => {
                      const repairFeather = Math.max(0.05, 1 - editorUi.repairDensity / 100);
                      return editorUi.repairDensity < 95
                        ? Math.max(2, outerR * (1 - repairFeather * 0.85))
                        : 0;
                    })();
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
            {hasActiveCustomSlot &&
              customMaskUi.selectedSlot !== null &&
              customMaskUi.document.slots[customMaskUi.selectedSlot]?.components.map((comp, idx) => {
                const g = comp.geometry;
                const fill =
                  comp.operation === 'subtract' ? 'rgba(40, 120, 255, 0.25)' : 'rgba(255, 64, 96, 0.28)';
                if (g.kind === 'brush' && customMaskUi.overlay) {
                  const pts = sourceStrokePointsToDisplay(g.points, sourceSize, crop);
                  const strokeR = sourceBrushRadiusToDisplay(g.radius, sourceSize, crop);
                  const d = pts
                    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                    .join(' ');
                  return (
                    <path
                      key={idx}
                      d={d}
                      fill="none"
                      stroke="rgba(255, 255, 255, 0.22)"
                      strokeWidth={Math.max(4, strokeR * 2 * minEdge)}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  );
                }
                if (g.kind === 'radial' && showHandles) {
                  const rad = sourceRadialToDisplay(g.center, g.radii, sourceSize, crop);
                  const cx = rad.center[0] * svgW;
                  const cy = rad.center[1] * svgH;
                  const rx = Math.max(ptR * 2, rad.radii[0] * svgW);
                  const ry = Math.max(ptR * 2, rad.radii[1] * svgH);
                  const innerFactor = Math.max(0.05, 1 - g.feather);
                  const handleR = Math.max(ptR * 1.1, 5);
                  return (
                    <g key={idx}>
                      <ellipse
                        cx={cx}
                        cy={cy}
                        rx={rx}
                        ry={ry}
                        fill="none"
                        stroke="rgba(0, 0, 0, 0.55)"
                        strokeWidth={maskUnitStroke * 2.1}
                      />
                      <ellipse
                        cx={cx}
                        cy={cy}
                        rx={rx}
                        ry={ry}
                        fill={customMaskUi.overlay ? fill : 'none'}
                        stroke="rgba(255, 255, 255, 0.92)"
                        strokeWidth={maskUnitStroke}
                      />
                      {g.feather > 0.04 && (
                        <ellipse
                          cx={cx}
                          cy={cy}
                          rx={rx * innerFactor}
                          ry={ry * innerFactor}
                          fill="none"
                          stroke="rgba(255, 255, 255, 0.55)"
                          strokeWidth={maskUnitStroke * 0.75}
                          strokeDasharray={`${ptR} ${ptR * 0.8}`}
                        />
                      )}
                      {onStartMaskHandleDrag && (
                        <>
                          <circle
                            cx={cx}
                            cy={cy}
                            r={handleR * 1.15}
                            fill="#EE2B5B"
                            stroke="#FFFFFF"
                            strokeWidth={maskUnitStroke}
                            className="pointer-events-auto cursor-move"
                            onMouseDown={(e) => {
                              e.stopPropagation();
                              onStartMaskHandleDrag(idx, 'radial-center', e);
                            }}
                          />
                          {(
                            [
                              ['radial-left', cx - rx, cy],
                              ['radial-right', cx + rx, cy],
                              ['radial-top', cx, cy - ry],
                              ['radial-bottom', cx, cy + ry],
                            ] as const
                          ).map(([kind, hx, hy]) => (
                            <circle
                              key={kind}
                              cx={hx}
                              cy={hy}
                              r={handleR}
                              fill="#FFFFFF"
                              stroke="#EE2B5B"
                              strokeWidth={maskUnitStroke}
                              className="pointer-events-auto cursor-grab"
                              onMouseDown={(e) => {
                                e.stopPropagation();
                                onStartMaskHandleDrag(idx, kind, e);
                              }}
                            />
                          ))}
                        </>
                      )}
                    </g>
                  );
                }
                if (g.kind === 'linear' && showHandles) {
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
                  const nxPerp = (-dy / len) * Math.max(minEdge * 0.14, 48);
                  const nyPerp = (dx / len) * Math.max(minEdge * 0.14, 48);
                  const halfFeather = g.feather * 0.5;
                  const f1x = mx - dx * halfFeather;
                  const f1y = my - dy * halfFeather;
                  const f2x = mx + dx * halfFeather;
                  const f2y = my + dy * halfFeather;
                  const handleR = Math.max(ptR * 1.15, 5);
                  return (
                    <g key={idx}>
                      {g.feather > 0.02 && (
                        <>
                          <line
                            x1={f1x - nxPerp}
                            y1={f1y - nyPerp}
                            x2={f1x + nxPerp}
                            y2={f1y + nyPerp}
                            stroke="rgba(255,255,255,0.55)"
                            strokeWidth={maskUnitStroke * 0.85}
                            strokeDasharray={`${ptR * 0.9} ${ptR * 0.7}`}
                          />
                          <line
                            x1={f2x - nxPerp}
                            y1={f2y - nyPerp}
                            x2={f2x + nxPerp}
                            y2={f2y + nyPerp}
                            stroke="rgba(255,255,255,0.55)"
                            strokeWidth={maskUnitStroke * 0.85}
                            strokeDasharray={`${ptR * 0.9} ${ptR * 0.7}`}
                          />
                        </>
                      )}
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="rgba(0,0,0,0.55)"
                        strokeWidth={maskUnitStroke * 2.2}
                      />
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke="#EE2B5B"
                        strokeWidth={maskUnitStroke * 1.25}
                      />
                      {onStartMaskHandleDrag ? (
                        <>
                          <circle
                            cx={x1}
                            cy={y1}
                            r={handleR}
                            fill="#EE2B5B"
                            stroke="#FFFFFF"
                            strokeWidth={maskUnitStroke}
                            className="pointer-events-auto cursor-grab"
                            onMouseDown={(e) => {
                              e.stopPropagation();
                              onStartMaskHandleDrag(idx, 'linear-start', e);
                            }}
                          />
                          <circle
                            cx={mx}
                            cy={my}
                            r={handleR * 1.15}
                            fill="rgba(24,24,27,0.9)"
                            stroke="#FFFFFF"
                            strokeWidth={maskUnitStroke}
                            className="pointer-events-auto cursor-move"
                            onMouseDown={(e) => {
                              e.stopPropagation();
                              onStartMaskHandleDrag(idx, 'linear-mid', e);
                            }}
                          />
                          <circle
                            cx={x2}
                            cy={y2}
                            r={handleR}
                            fill="#FFFFFF"
                            stroke="#EE2B5B"
                            strokeWidth={maskUnitStroke}
                            className="pointer-events-auto cursor-grab"
                            onMouseDown={(e) => {
                              e.stopPropagation();
                              onStartMaskHandleDrag(idx, 'linear-end', e);
                            }}
                          />
                          {onFlipLinearGradient && (
                            <g
                              className="pointer-events-auto cursor-pointer"
                              onMouseDown={(e) => {
                                e.stopPropagation();
                                onFlipLinearGradient(idx);
                              }}
                            >
                              <circle
                                cx={mx + maskUnitStroke * 12}
                                cy={my - maskUnitStroke * 12}
                                r={handleR * 1.1}
                                fill="rgba(18, 18, 22, 0.85)"
                                stroke="rgba(255,255,255,0.8)"
                                strokeWidth={maskUnitStroke * 0.75}
                              />
                              <text
                                x={mx + maskUnitStroke * 12}
                                y={my - maskUnitStroke * 12}
                                fill="#FFFFFF"
                                fontSize={Math.max(10, handleR * 1.5)}
                                fontWeight={700}
                                textAnchor="middle"
                                dominantBaseline="central"
                              >
                                ⇄
                              </text>
                            </g>
                          )}
                        </>
                      ) : (
                        <>
                          <circle cx={x1} cy={y1} r={ptR} fill="#FFFFFF" stroke="#EE2B5B" strokeWidth={maskUnitStroke} />
                          <circle cx={x2} cy={y2} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={maskUnitStroke} />
                        </>
                      )}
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
                stroke={
                  (maskDrag.altKey ? customMaskUi.operation !== 'subtract' : customMaskUi.operation === 'subtract')
                    ? 'rgba(56, 148, 255, 0.5)'
                    : 'rgba(238, 43, 91, 0.55)'
                }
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

            {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (() => {
              const cx = maskHover[0] * svgW;
              const cy = maskHover[1] * svgH;
              const outerR = Math.max(4, customMaskUi.brushRadius * minEdge);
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
                    stroke="rgba(0, 0, 0, 0.55)"
                    strokeWidth={maskUnitStroke * 2.1}
                  />
                  <circle
                    cx={cx}
                    cy={cy}
                    r={outerR}
                    fill="none"
                    stroke={strokeCol}
                    strokeWidth={maskUnitStroke}
                  />
                  {innerR >= 4 && innerR < outerR - maskUnitStroke * 2 && (
                    <circle
                      cx={cx}
                      cy={cy}
                      r={innerR}
                      fill="none"
                      stroke={strokeCol}
                      strokeOpacity={0.55}
                      strokeWidth={maskUnitStroke * 0.75}
                      strokeDasharray={`${maskUnitStroke * 3} ${maskUnitStroke * 2.5}`}
                    />
                  )}
                  <text
                    x={cx}
                    y={cy}
                    fill={strokeCol}
                    stroke="rgba(0,0,0,0.75)"
                    strokeWidth={maskUnitStroke * 0.9}
                    paintOrder="stroke"
                    fontSize={Math.max(11, maskUnitStroke * 5.5)}
                    fontWeight={700}
                    textAnchor="middle"
                    dominantBaseline="central"
                  >
                    {isSub ? '−' : '+'}
                  </text>
                </g>
              );
            })()}
          </svg>
        )}
      </>
    );
  },
);
