import { editorActions } from '../../../store/editorStore';
import type { EditorUiState } from '../../../state/editorUiState';
import type { CanvasViewportProps } from '../viewportProps';

export function PasserbyToolbar({ editorUi, onAiInvertMask, onAiClearTargetMask }:
  Pick<CanvasViewportProps, 'onAiInvertMask' | 'onAiClearTargetMask'> & { editorUi: EditorUiState }) {
  const { updateEditorUi: onUpdateEditorUi } = editorActions;
  return (
    <div
      onMouseDown={(e) => e.stopPropagation()}
      onMouseMove={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
      className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-2.5 px-3 py-1.5 rounded-xl bg-pm-surface-2/95 border border-pm-border-strong shadow-2xl text-[11px] text-pm-text-1 backdrop-blur-sm"
    >
      {editorUi.aiPasserbyEditMask ? (
        <>
          <span className="text-pm-text-2 font-medium">编辑路人选区</span>
          <div className="flex items-center bg-pm-surface-0 rounded-lg p-0.5 border border-pm-border">
            <button
              type="button"
              onClick={() => onUpdateEditorUi({ aiPasserbyBrushMode: 'add' })}
              className={`px-2 py-0.5 rounded text-[11px] transition ${
                editorUi.aiPasserbyBrushMode === 'add'
                  ? 'bg-pm-accent text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              添加
            </button>
            <button
              type="button"
              onClick={() => onUpdateEditorUi({ aiPasserbyBrushMode: 'sub' })}
              className={`px-2 py-0.5 rounded text-[11px] transition ${
                editorUi.aiPasserbyBrushMode === 'sub'
                  ? 'bg-[#D97706] text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              减去
            </button>
          </div>
          <label className="flex items-center gap-1.5 text-pm-text-2">
            <span>大小</span>
            <input
              type="range"
              min={8}
              max={140}
              step={2}
              value={editorUi.aiPasserbyBrushSize}
              onChange={(e) =>
                onUpdateEditorUi({ aiPasserbyBrushSize: Number(e.target.value) })
              }
              className="w-20 accent-[#EE2B5B]"
            />
            <span className="w-7 text-right font-mono text-[10px] text-pm-text-3">
              {editorUi.aiPasserbyBrushSize}
            </span>
          </label>
          {onAiInvertMask && (
            <button
              type="button"
              onClick={onAiInvertMask}
              className="px-2 py-0.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1"
            >
              反选
            </button>
          )}
          {onAiClearTargetMask && (
            <button
              type="button"
              onClick={onAiClearTargetMask}
              className="px-2 py-0.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1"
            >
              清空
            </button>
          )}
          <button
            type="button"
            onClick={() => onUpdateEditorUi({ aiPasserbyEditMask: false })}
            className="px-2.5 py-0.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white font-medium"
          >
            完成
          </button>
        </>
      ) : (
        <>
          <span className="text-pm-success font-medium">蒙版精修</span>
          <div className="flex items-center bg-pm-surface-0 rounded-lg p-0.5 border border-pm-border">
            <button
              type="button"
              onClick={() => onUpdateEditorUi({ aiPasserbyEraseBackRestore: false })}
              className={`px-2 py-0.5 rounded text-[11px] transition ${
                !editorUi.aiPasserbyEraseBackRestore
                  ? 'bg-pm-success text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              擦回原图
            </button>
            <button
              type="button"
              onClick={() => onUpdateEditorUi({ aiPasserbyEraseBackRestore: true })}
              className={`px-2 py-0.5 rounded text-[11px] transition ${
                editorUi.aiPasserbyEraseBackRestore
                  ? 'bg-pm-accent text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              恢复消除
            </button>
          </div>
          <label className="flex items-center gap-1.5 text-pm-text-2">
            <span>大小</span>
            <input
              type="range"
              min={8}
              max={140}
              step={2}
              value={editorUi.aiPasserbyEraseBackSize}
              onChange={(e) =>
                onUpdateEditorUi({ aiPasserbyEraseBackSize: Number(e.target.value) })
              }
              className="w-16 accent-[#4EC978]"
            />
            <span className="w-6 text-right font-mono text-[10px] text-pm-text-3">
              {editorUi.aiPasserbyEraseBackSize}
            </span>
          </label>
          <label className="flex items-center gap-1.5 text-pm-text-2">
            <span>羽化</span>
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={editorUi.aiPasserbyEraseBackFeather}
              onChange={(e) =>
                onUpdateEditorUi({ aiPasserbyEraseBackFeather: Number(e.target.value) })
              }
              className="w-14 accent-[#4EC978]"
            />
            <span className="w-7 text-right font-mono text-[10px] text-pm-text-3">
              {editorUi.aiPasserbyEraseBackFeather}%
            </span>
          </label>
          <label className="flex items-center gap-1.5 text-pm-text-2">
            <span>不透明度</span>
            <input
              type="range"
              min={10}
              max={100}
              step={5}
              value={editorUi.aiPasserbyEraseBackOpacity}
              onChange={(e) =>
                onUpdateEditorUi({ aiPasserbyEraseBackOpacity: Number(e.target.value) })
              }
              className="w-14 accent-[#4EC978]"
            />
            <span className="w-7 text-right font-mono text-[10px] text-pm-text-3">
              {editorUi.aiPasserbyEraseBackOpacity}%
            </span>
          </label>
          <button
            type="button"
            onClick={() => onUpdateEditorUi({ aiPasserbyEraseBack: false })}
            className="px-2.5 py-0.5 rounded bg-pm-success/90 hover:bg-pm-success text-white font-semibold"
          >
            完成
          </button>
        </>
      )}
    </div>
  );
}
