import type { CanvasToolMode } from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import type { RepairStrokePayload } from '../../services/nativeClient';
import type { LiveGpuWarpGrid } from './webglRenderer';
import { strokePath } from './gestures/coordinates';
import { LiquifyMeshOverlay } from './LiquifyMeshOverlay';
import { liquifyMode, repairFeather } from './tools/manualBrush';
import type { RepairPath } from './tools/useRepairStroke';

interface BrushOverlayProps {
  frameWidth: number;
  frameHeight: number;
  displayWidth: number;
  displayHeight: number;
  canvasTool: CanvasToolMode;
  editorUi: EditorUiState;
  liquifyRadiusNorm: number;
  repairRadiusNorm: number;
  repairDrag: RepairPath | null;
  pendingRepairStroke?: RepairStrokePayload | null;
  repairSource: [number, number] | null;
  activeRepairOffset: [number, number] | null;
  pickingRepairSource: boolean;
  altPressed: boolean;
  liquifyWarpGrid: LiveGpuWarpGrid | null;
  toolHover: [number, number] | null;
}

export function MaskAndBrushOverlay({
  frameWidth: svgW,
  frameHeight: svgH,
  displayWidth,
  displayHeight,
  canvasTool,
  editorUi,
  liquifyRadiusNorm,
  repairRadiusNorm,
  repairDrag,
  pendingRepairStroke,
  repairSource,
  activeRepairOffset,
  pickingRepairSource,
  altPressed,
  liquifyWarpGrid,
  toolHover,
}: BrushOverlayProps) {
  if (canvasTool !== 'liquify' && canvasTool !== 'remove') return null;
  const minEdge = Math.min(svgW, svgH);
  // Constant CSS screen-pixel conversion factor regardless of photo resolution or zoom level
  const displayScale = displayWidth > 0 ? displayWidth / Math.max(1, svgW) : 1;
  const px = 1 / Math.max(1e-4, displayScale);
  const repairPath = repairDrag ?? pendingRepairStroke;
  const strokeOffset = repairPath?.sourceOffset;
  const activeRadius = (canvasTool === 'liquify' ? liquifyRadiusNorm : repairRadiusNorm) * minEdge;
  const visibleRadius = Math.max(3.5 * px, activeRadius);
  const isSourcePickMode =
    canvasTool === 'remove' &&
    (editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') &&
    (pickingRepairSource ||
      altPressed ||
      (editorUi.repairMode === 'stamp' && !repairSource));
  const showSourceGuide = Boolean(toolHover || repairDrag || pickingRepairSource);
  const liveSourcePt =
    canvasTool === 'remove' &&
    showSourceGuide &&
    !isSourcePickMode &&
    (editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch')
      ? activeRepairOffset && toolHover
        ? ([toolHover[0] + activeRepairOffset[0], toolHover[1] + activeRepairOffset[1]] as [number, number])
        : repairSource
      : null;

  return (
    <>
      {canvasTool === 'liquify' && editorUi.liquifyShowMesh && (
        <LiquifyMeshOverlay
          frameWidth={svgW}
          frameHeight={svgH}
          displayWidth={displayWidth}
          displayHeight={displayHeight}
          grid={liquifyWarpGrid}
        />
      )}
      <svg
        viewBox={`0 0 ${svgW} ${svgH}`}
        className="absolute inset-0 w-full h-full pointer-events-none overflow-visible"
      >
        {canvasTool === 'remove' && repairPath && repairPath.points.length > 0 && (
          <g>
            {strokeOffset && editorUi.repairShowGuides && (
              <path
                d={strokePath(repairPath.points, svgW, svgH, strokeOffset)}
                fill="none"
                stroke="rgba(56, 217, 245, 0.45)"
                strokeWidth={2 * px}
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeDasharray={`${5 * px} ${4 * px}`}
              />
            )}
            {(!strokeOffset || editorUi.repairMode === 'spot') && (
              <path
                d={strokePath(repairPath.points, svgW, svgH)}
                fill="none"
                stroke="rgba(238, 43, 91, 0.34)"
                strokeWidth={Math.max(5 * px, repairRadiusNorm * 2 * minEdge)}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}
          </g>
        )}
        {canvasTool === 'remove' && editorUi.repairShowGuides && liveSourcePt && (
          <g>
            {toolHover && (
              <line
                x1={liveSourcePt[0] * svgW}
                y1={liveSourcePt[1] * svgH}
                x2={toolHover[0] * svgW}
                y2={toolHover[1] * svgH}
                stroke="rgba(56, 217, 245, 0.7)"
                strokeWidth={1.0 * px}
                strokeDasharray={`${4 * px} ${3.5 * px}`}
              />
            )}
            <circle
              cx={liveSourcePt[0] * svgW}
              cy={liveSourcePt[1] * svgH}
              r={visibleRadius}
              fill="none"
              stroke="rgba(0, 0, 0, 0.58)"
              strokeWidth={1.8 * px}
            />
            <circle
              cx={liveSourcePt[0] * svgW}
              cy={liveSourcePt[1] * svgH}
              r={visibleRadius}
              fill="none"
              stroke="#38D9F5"
              strokeWidth={1.05 * px}
              strokeDasharray={`${4 * px} ${2.5 * px}`}
            />
            <line
              x1={liveSourcePt[0] * svgW - 3.8 * px}
              y1={liveSourcePt[1] * svgH}
              x2={liveSourcePt[0] * svgW + 3.8 * px}
              y2={liveSourcePt[1] * svgH}
              stroke="rgba(0, 0, 0, 0.72)"
              strokeWidth={1.8 * px}
            />
            <line
              x1={liveSourcePt[0] * svgW}
              y1={liveSourcePt[1] * svgH - 3.8 * px}
              x2={liveSourcePt[0] * svgW}
              y2={liveSourcePt[1] * svgH + 3.8 * px}
              stroke="rgba(0, 0, 0, 0.72)"
              strokeWidth={1.8 * px}
            />
            <line
              x1={liveSourcePt[0] * svgW - 3.8 * px}
              y1={liveSourcePt[1] * svgH}
              x2={liveSourcePt[0] * svgW + 3.8 * px}
              y2={liveSourcePt[1] * svgH}
              stroke="#38D9F5"
              strokeWidth={1.0 * px}
            />
            <line
              x1={liveSourcePt[0] * svgW}
              y1={liveSourcePt[1] * svgH - 3.8 * px}
              x2={liveSourcePt[0] * svgW}
              y2={liveSourcePt[1] * svgH + 3.8 * px}
              stroke="#38D9F5"
              strokeWidth={1.0 * px}
            />
          </g>
        )}
        {toolHover &&
          (() => {
            const cx = toolHover[0] * svgW;
            const cy = toolHover[1] * svgH;
            const outerR = visibleRadius;
            const isLiquify = canvasTool === 'liquify';
            const { mode: effectiveLiquifyMode, direction } = liquifyMode(editorUi.liquifyTool, altPressed);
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
              ? outerR * (0.22 + 0.68 * (editorUi.liquifyPressure / 100))
              : editorUi.repairDensity < 95
                ? outerR * (1 - repairFeather(editorUi.repairDensity) * 0.85)
                : 0;
            const showCrosshair = outerR >= 9 * px;
            const crossLen = Math.max(2.5 * px, Math.min(outerR * 0.22, 4.5 * px));
            const modeGlyph = isSourcePickMode
              ? null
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
              ? '点取源点'
              : isLiquify && (direction < 0 || effectiveLiquifyMode !== editorUi.liquifyTool)
                ? 'Alt 反向'
                : null;
            const tagFont = 10 * px;
            const tagPadX = 6 * px;
            const tagH = 17 * px;
            const tagW = cursorTag ? cursorTag.length * 9.5 * px + tagPadX * 2 : 0;
            const tagY = cy + outerR + 7 * px;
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
                  stroke={strokeColor}
                  strokeWidth={1.1 * px}
                />
                {innerR >= 5 * px && innerR < outerR - 3.5 * px && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={innerR}
                    fill="none"
                    stroke={strokeColor}
                    strokeOpacity={0.55}
                    strokeWidth={0.9 * px}
                    strokeDasharray={`${3.5 * px} ${2.5 * px}`}
                  />
                )}
                {showCrosshair ? (
                  <>
                    <line
                      x1={cx - crossLen}
                      y1={cy}
                      x2={cx + crossLen}
                      y2={cy}
                      stroke="rgba(0, 0, 0, 0.72)"
                      strokeWidth={1.8 * px}
                    />
                    <line
                      x1={cx}
                      y1={cy - crossLen}
                      x2={cx}
                      y2={cy + crossLen}
                      stroke="rgba(0, 0, 0, 0.72)"
                      strokeWidth={1.8 * px}
                    />
                    <line
                      x1={cx - crossLen}
                      y1={cy}
                      x2={cx + crossLen}
                      y2={cy}
                      stroke={strokeColor}
                      strokeWidth={1.0 * px}
                    />
                    <line
                      x1={cx}
                      y1={cy - crossLen}
                      x2={cx}
                      y2={cy + crossLen}
                      stroke={strokeColor}
                      strokeWidth={1.0 * px}
                    />
                  </>
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={1.15 * px}
                    fill={strokeColor}
                    stroke="rgba(0, 0, 0, 0.75)"
                    strokeWidth={0.8 * px}
                  />
                )}
                {modeGlyph && outerR >= 16 * px && (
                  <text
                    x={cx + outerR * 0.72}
                    y={cy - outerR * 0.72}
                    fill={strokeColor}
                    stroke="rgba(0, 0, 0, 0.8)"
                    strokeWidth={1.8 * px}
                    paintOrder="stroke"
                    fontSize={10.5 * px}
                    fontWeight={700}
                    textAnchor="middle"
                    dominantBaseline="central"
                  >
                    {modeGlyph}
                  </text>
                )}
                {cursorTag && (
                  <g>
                    <rect
                      x={cx - tagW * 0.5}
                      y={tagY}
                      width={tagW}
                      height={tagH}
                      rx={4 * px}
                      fill="rgba(16, 16, 20, 0.84)"
                      stroke={isSourcePickMode ? 'rgba(56, 217, 245, 0.55)' : 'rgba(251, 191, 36, 0.55)'}
                      strokeWidth={0.9 * px}
                    />
                    <text
                      x={cx}
                      y={tagY + tagH * 0.52}
                      fill={isSourcePickMode ? '#38D9F5' : '#FBBF24'}
                      fontSize={tagFont}
                      fontWeight={600}
                      textAnchor="middle"
                      dominantBaseline="central"
                    >
                      {cursorTag}
                    </text>
                  </g>
                )}
              </g>
            );
          })()}
      </svg>
    </>
  );
}
