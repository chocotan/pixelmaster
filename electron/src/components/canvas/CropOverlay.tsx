import React from 'react';
import { RotateCw } from 'lucide-react';
import type { CropOverlayGuide, CropSettings } from '../../types/editor';
import { sourceRectToDisplayRect, type CropDragHandle } from '../../state/cropMath';

interface CropOverlayProps {
  crop: CropSettings;
  frameWidth: number;
  frameHeight: number;
  displayWidth?: number;
  guide: CropOverlayGuide;
  straightenToolActive: boolean;
  rotating: boolean;
  straightenLine: { start: [number, number]; end: [number, number] } | null;
  onHandleDown: (e: React.MouseEvent, mode: CropDragHandle) => void;
  onRotateDown: (e: React.MouseEvent) => void;
  onConfirm?: () => void;
}

export const CropOverlay: React.FC<CropOverlayProps> = React.memo(
  ({
    crop,
    frameWidth,
    frameHeight,
    displayWidth,
    guide,
    straightenToolActive,
    rotating,
    straightenLine,
    onHandleDown,
    onRotateDown,
    onConfirm,
  }) => {
    const dispRect = sourceRectToDisplayRect(
      crop.rect,
      crop.quarterTurns,
      crop.flipH,
      crop.flipV,
    );
    const activeGuide = rotating ? 'grid' : guide;
    const displayScale = displayWidth && displayWidth > 0 ? displayWidth / Math.max(1, frameWidth) : 1;
    const px = 1 / Math.max(1e-4, displayScale);

    return (
      <>
        {straightenLine && (
          <svg
            viewBox={`0 0 ${frameWidth} ${frameHeight}`}
            className="absolute inset-0 w-full h-full pointer-events-none z-30 overflow-visible"
          >
            <line
              x1={straightenLine.start[0] * frameWidth}
              y1={straightenLine.start[1] * frameHeight}
              x2={straightenLine.end[0] * frameWidth}
              y2={straightenLine.end[1] * frameHeight}
              stroke="rgba(0, 0, 0, 0.7)"
              strokeWidth={3.6 * px}
            />
            <line
              x1={straightenLine.start[0] * frameWidth}
              y1={straightenLine.start[1] * frameHeight}
              x2={straightenLine.end[0] * frameWidth}
              y2={straightenLine.end[1] * frameHeight}
              stroke="#EE2B5B"
              strokeWidth={2 * px}
              strokeDasharray={`${6 * px} ${4 * px}`}
            />
            <circle
              cx={straightenLine.start[0] * frameWidth}
              cy={straightenLine.start[1] * frameHeight}
              r={5.5 * px}
              fill="#FFFFFF"
              stroke="#EE2B5B"
              strokeWidth={2 * px}
            />
            <circle
              cx={straightenLine.end[0] * frameWidth}
              cy={straightenLine.end[1] * frameHeight}
              r={5.5 * px}
              fill="#FFFFFF"
              stroke="#EE2B5B"
              strokeWidth={2 * px}
            />
          </svg>
        )}

        <div
          data-testid="pm-crop-frame"
          onMouseDown={(e) => {
            if (straightenToolActive) return;
            onHandleDown(e, 'move');
          }}
          onDoubleClick={(e) => {
            if (straightenToolActive || !onConfirm) return;
            e.stopPropagation();
            onConfirm();
          }}
          className={`absolute border border-white/95 shadow-[0_0_0_9999px_rgba(0,0,0,0.58)] ${
            straightenToolActive ? 'pointer-events-none' : 'cursor-move pointer-events-auto'
          }`}
          style={{
            left: `${dispRect.x * 100}%`,
            top: `${dispRect.y * 100}%`,
            width: `${dispRect.width * 100}%`,
            height: `${dispRect.height * 100}%`,
          }}
        >
          {activeGuide === 'thirds' && (
            <div className="absolute inset-0 grid grid-cols-3 grid-rows-3 pointer-events-none">
              {Array.from({ length: 9 }).map((_, idx) => (
                <div key={idx} className="border border-white/30" />
              ))}
            </div>
          )}
          {activeGuide === 'grid' && (
            <div className="absolute inset-0 grid grid-cols-6 grid-rows-6 pointer-events-none">
              {Array.from({ length: 36 }).map((_, idx) => (
                <div key={idx} className="border border-white/25" />
              ))}
            </div>
          )}
          {activeGuide === 'diagonal' && (
            <svg
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              <line x1="0" y1="0" x2="100" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
              <line x1="100" y1="0" x2="0" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
            </svg>
          )}
          {activeGuide === 'golden' && (
            <svg
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              <line x1="38.2" y1="0" x2="38.2" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
              <line x1="61.8" y1="0" x2="61.8" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
              <line x1="0" y1="38.2" x2="100" y2="38.2" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
              <line x1="0" y1="61.8" x2="100" y2="61.8" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
            </svg>
          )}

          {!straightenToolActive &&
            (['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
              <div
                key={`rot-${corner}`}
                title="拖动自由旋转角度"
                onMouseDown={onRotateDown}
                className={`group/rot absolute w-7 h-7 flex items-center justify-center cursor-grab active:cursor-grabbing ${
                  corner === 'nw'
                    ? '-top-7 -left-7'
                    : corner === 'ne'
                      ? '-top-7 -right-7'
                      : corner === 'sw'
                        ? '-bottom-7 -left-7'
                        : '-bottom-7 -right-7'
                }`}
              >
                <span className="w-5 h-5 rounded-full bg-black/55 border border-white/50 text-white/85 opacity-60 group-hover/rot:opacity-100 group-hover/rot:scale-110 transition flex items-center justify-center shadow">
                  <RotateCw className="w-3 h-3" />
                </span>
              </div>
            ))}

          {!straightenToolActive && (
            <>
              <div
                onMouseDown={(e) => onHandleDown(e, 'n')}
                className="absolute -top-2.5 left-1/2 -translate-x-1/2 w-12 h-5 flex items-center justify-center cursor-ns-resize"
              >
                <span className="w-8 h-1.5 bg-white rounded-sm shadow" />
              </div>
              <div
                onMouseDown={(e) => onHandleDown(e, 's')}
                className="absolute -bottom-2.5 left-1/2 -translate-x-1/2 w-12 h-5 flex items-center justify-center cursor-ns-resize"
              >
                <span className="w-8 h-1.5 bg-white rounded-sm shadow" />
              </div>
              <div
                onMouseDown={(e) => onHandleDown(e, 'w')}
                className="absolute -left-2.5 top-1/2 -translate-y-1/2 w-5 h-12 flex items-center justify-center cursor-ew-resize"
              >
                <span className="w-1.5 h-8 bg-white rounded-sm shadow" />
              </div>
              <div
                onMouseDown={(e) => onHandleDown(e, 'e')}
                className="absolute -right-2.5 top-1/2 -translate-y-1/2 w-5 h-12 flex items-center justify-center cursor-ew-resize"
              >
                <span className="w-1.5 h-8 bg-white rounded-sm shadow" />
              </div>
            </>
          )}

          {!straightenToolActive &&
            (['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
              <div
                key={corner}
                onMouseDown={(e) => onHandleDown(e, corner)}
                className={`absolute w-6 h-6 ${
                  corner === 'nw'
                    ? '-top-1.5 -left-1.5 border-t-[3.5px] border-l-[3.5px] border-white cursor-nwse-resize'
                    : corner === 'ne'
                      ? '-top-1.5 -right-1.5 border-t-[3.5px] border-r-[3.5px] border-white cursor-nesw-resize'
                      : corner === 'sw'
                        ? '-bottom-1.5 -left-1.5 border-b-[3.5px] border-l-[3.5px] border-white cursor-nesw-resize'
                        : '-bottom-1.5 -right-1.5 border-b-[3.5px] border-r-[3.5px] border-white cursor-nwse-resize'
                }`}
              />
            ))}

          {rotating && (
            <div className="absolute top-2 left-1/2 -translate-x-1/2 px-2 py-0.5 rounded bg-black/75 border border-white/25 text-[11px] font-mono text-white pointer-events-none">
              {crop.straighten.toFixed(1)}°
            </div>
          )}
        </div>
      </>
    );
  },
);
