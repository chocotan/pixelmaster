import { X } from 'lucide-react';
import type { EditorUiState } from '../../../state/editorUiState';
import { editorActions, useEditorStore } from '../../../store/editorStore';
import { ResetSlider, EditorSwitch } from '../../ResetSlider';
import type { CanvasViewportProps } from '../viewportProps';

const LIQUIFY_MODES = [
  { id: 'push', label: '推挤' }, { id: 'pushLeft', label: '左推' }, { id: 'reconstruct', label: '重建' },
  { id: 'smooth', label: '平滑' }, { id: 'twirl', label: '旋转' }, { id: 'pucker', label: '收缩' },
  { id: 'bloat', label: '膨胀' }, { id: 'freeze', label: '冻结' }, { id: 'thaw', label: '解冻' },
] as const;

export function LiquifyPanel({ editorUi, onCanvasToolChange, onLiquifyAction }:
  Pick<CanvasViewportProps, 'onCanvasToolChange' | 'onLiquifyAction'> & { editorUi: EditorUiState }) {
  const liquifyStatus = useEditorStore(s => s.liquifyStatus);
  const { updateEditorUi: onUpdateEditorUi } = editorActions;
  return (
    <div className="flex flex-col flex-1 min-h-0 text-xs">
      <div className="flex items-center justify-between px-3 py-1.5 border-y border-pm-border">
        <span className="font-semibold text-pm-text-1">液化属性</span>
        <button
          type="button"
          title="应用当前液化并关闭"
          onClick={() => onCanvasToolChange('none')}
          className="p-1 rounded text-pm-text-2 hover:text-pm-text-1 hover:bg-pm-hover"
        >
          <X className="size-4" />
        </button>
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain p-3 space-y-1.5">
        <div className="grid grid-cols-3 gap-1">
          {LIQUIFY_MODES.map((m) => (
            <button
              key={m.id}
              type="button"
              aria-pressed={editorUi.liquifyTool === m.id}
              onClick={() => onUpdateEditorUi({ liquifyTool: m.id })}
              className={`py-1 rounded-md text-[11px] border transition ${
                editorUi.liquifyTool === m.id
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                  : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
        <ResetSlider
          label="画笔大小"
          value={editorUi.liquifySize}
          min={5}
          max={240}
          step={1}
          defaultValue={32}
          onChange={(v) => onUpdateEditorUi({ liquifySize: v })}
        />
        <ResetSlider
          label="压力"
          unit="%"
          value={editorUi.liquifyPressure}
          min={1}
          max={100}
          step={1}
          defaultValue={65}
          onChange={(v) => onUpdateEditorUi({ liquifyPressure: v })}
        />
        <ResetSlider
          label="速率"
          unit="%"
          value={editorUi.liquifyRate}
          min={1}
          max={100}
          step={1}
          defaultValue={60}
          onChange={(v) => onUpdateEditorUi({ liquifyRate: v })}
        />
        <div className="space-y-1">
          <EditorSwitch
            label="固定边缘"
            checked={editorUi.liquifyPinEdges}
            onChange={(v) => {
              onUpdateEditorUi({ liquifyPinEdges: v });
              onLiquifyAction('pinEdges', v);
            }}
          />
          <EditorSwitch
            label="显示保护蒙版"
            checked={editorUi.liquifyShowMask}
            onChange={(v) => {
              onUpdateEditorUi({ liquifyShowMask: v });
              onLiquifyAction('showMask');
            }}
          />
          <EditorSwitch
            label="显示变形网格"
            checked={editorUi.liquifyShowMesh}
            onChange={(v) => onUpdateEditorUi({ liquifyShowMesh: v })}
          />
        </div>
        <div className="space-y-1 pt-0.5">
          <div className="text-[11px] text-pm-text-3 font-medium">AI 一键保护 / 冻结蒙版</div>
          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              onClick={() => onLiquifyAction('freezeFace')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[11px]"
            >
              保护人脸
            </button>
            <button
              type="button"
              onClick={() => onLiquifyAction('freezeOrgans')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[11px]"
            >
              保护五官
            </button>
            <button
              type="button"
              onClick={() => onLiquifyAction('freezePerson')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[11px]"
            >
              保护人物
            </button>
            <button
              type="button"
              onClick={() => onLiquifyAction('freezeBackground')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[11px]"
            >
              保护背景
            </button>
            <button
              type="button"
              onClick={() => onLiquifyAction('invertFreeze')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[11px]"
            >
              反选冻结
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.hasFreeze}
              onClick={() => onLiquifyAction('clearFreeze')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[11px]"
            >
              清除冻结
            </button>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-1 pt-0.5">
          <button
            type="button"
            disabled={!liquifyStatus?.active}
            onClick={() => onLiquifyAction('scaleWarp', 0.5)}
            title="将当前全部液化变形幅度等比减弱 50%"
            className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[11px]"
          >
            全局减弱 50%
          </button>
          <button
            type="button"
            disabled={!liquifyStatus?.active}
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation();
              onLiquifyAction('compareStart');
            }}
            onPointerUp={() => onLiquifyAction('compareEnd')}
            onPointerLeave={() => onLiquifyAction('compareEnd')}
            onPointerCancel={() => onLiquifyAction('compareEnd')}
            onKeyDown={(e) => {
              if (e.key !== ' ' && e.key !== 'Enter') return;
              e.preventDefault();
              if (!e.repeat) onLiquifyAction('compareStart');
            }}
            onKeyUp={(e) => {
              if (e.key === ' ' || e.key === 'Enter') onLiquifyAction('compareEnd');
            }}
            onBlur={() => onLiquifyAction('compareEnd')}
            title="按住实时对比液化前原图（快捷键 \\）"
            className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[11px] select-none"
          >
            按住对比
          </button>
        </div>
        <div className="grid grid-cols-3 gap-1 pt-0.5">
          <button
            type="button"
            disabled={!liquifyStatus?.canUndo}
            onClick={() => onLiquifyAction('undo')}
            className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
          >
            撤销
          </button>
          <button
            type="button"
            disabled={!liquifyStatus?.canRedo}
            onClick={() => onLiquifyAction('redo')}
            className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
          >
            重做
          </button>
          <button
            type="button"
            disabled={!liquifyStatus?.active && !liquifyStatus?.hasFreeze}
            onClick={() => onLiquifyAction('reset')}
            className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
          >
            重置
          </button>
        </div>
        <p className="text-[11px] text-pm-text-3 leading-relaxed">
          [ / ] 调大小 · Shift+[ / ] 调压力 · Space 抓手 · \ 对比 · Ctrl+Z 撤销 · Alt 反向
          <br />切换工具或关闭会应用液化，按 Esc 取消。
        </p>
      </div>
      <div className="grid grid-cols-2 gap-1.5 px-2.5 py-2 border-t border-pm-border bg-pm-surface-2 shrink-0">
        <button
          type="button"
          onClick={() => {
            onLiquifyAction('cancel');
            onCanvasToolChange('none');
          }}
          className="py-1.5 rounded-md bg-pm-surface-3 hover:bg-pm-hover text-pm-text-1 text-xs"
        >
          取消
        </button>
        <button
          type="button"
          onClick={() => {
            onLiquifyAction('commit');
            onCanvasToolChange('none');
          }}
          className="py-1.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover text-white font-medium text-xs"
        >
          确认
        </button>
      </div>
    </div>
  );
}
