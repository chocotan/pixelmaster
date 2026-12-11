import React from 'react';
import type { CropOverlayGuide, CropSettings } from '../../types/editor';
import { sourceRectToDisplayRect, type CropDragHandle } from '../../state/cropMath';

interface CropOverlayProps {
  crop: CropSettings;
  frameWidth: number;
  frameHeight: number;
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

    return (
      <>
        {straightenLine && (
          <svg
            viewBox={`0 0 ${frameWidth} ${frameHeight}`}
            className="absolute inset-0 w-full h-full pointer-events-none z-30"
          >
            <line
              x1={straightenLine.start[0] * frameWidth}
              y1={straightenLine.start[1] * frameHeight}
              x2={straightenLine.end[0] * frameWidth}
              y2={straightenLine.end[1] * frameHeight}
              stroke="#EE2B5B"
              strokeWidth={Math.max(2, Math.min(frameWidth, frameHeight) * 0.003)}
              strokeDasharray="6 4"
            />
            <circle
              cx={straightenLine.start[0] * frameWidth}
              cy={straightenLine.start[1] * frameHeight}
              r={Math.max(4, Math.min(frameWidth, frameHeight) * 0.005)}
              fill="#FFFFFF"
              stroke="#EE2B5B"
              strokeWidth={2}
            />
            <circle
              cx={straightenLine.end[0] * frameWidth}
              cy={straightenLine.end[1] * frameHeight}
              r={Math.max(4, Math.min(frameWidth, frameHeight) * 0.005)}
              fill="#FFFFFF"
              stroke="#EE2B5B"
              strokeWidth={2}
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
                className={`absolute w-6 h-6 cursor-grab active:cursor-grabbing ${
                  corner === 'nw'
                    ? '-top-6 -left-6'
                    : corner === 'ne'
                      ? '-top-6 -right-6'
                      : corner === 'sw'
                        ? '-bottom-6 -left-6'
                        : '-bottom-6 -right-6'
                }`}
              />
            ))}

          {!straightenToolActive && (
            <>
              <div
                onMouseDown={(e) => onHandleDown(e, 'n')}
                className="absolute -top-1 left-1/2 -translate-x-1/2 w-7 h-2 bg-white rounded-sm shadow cursor-ns-resize"
              />
              <div
                onMouseDown={(e) => onHandleDown(e, 's')}
                className="absolute -bottom-1 left-1/2 -translate-x-1/2 w-7 h-2 bg-white rounded-sm shadow cursor-ns-resize"
              />
              <div
                onMouseDown={(e) => onHandleDown(e, 'w')}
                className="absolute -left-1 top-1/2 -translate-y-1/2 w-2 h-7 bg-white rounded-sm shadow cursor-ew-resize"
              />
              <div
                onMouseDown={(e) => onHandleDown(e, 'e')}
                className="absolute -right-1 top-1/2 -translate-y-1/2 w-2 h-7 bg-white rounded-sm shadow cursor-ew-resize"
              />
            </>
          )}

          {!straightenToolActive &&
            (['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
              <div
                key={corner}
                onMouseDown={(e) => onHandleDown(e, corner)}
                className={`absolute w-4 h-4 ${
                  corner === 'nw'
                    ? '-top-1 -left-1 border-t-[3px] border-l-[3px] border-white cursor-nwse-resize'
                    : corner === 'ne'
                      ? '-top-1 -right-1 border-t-[3px] border-r-[3px] border-white cursor-nesw-resize'
                      : corner === 'sw'
                        ? '-bottom-1 -left-1 border-b-[3px] border-l-[3px] border-white cursor-nesw-resize'
                        : '-bottom-1 -right-1 border-b-[3px] border-r-[3px] border-white cursor-nwse-resize'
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
