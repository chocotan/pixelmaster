import { Crosshair, RotateCcw, Sparkles, X } from 'lucide-react';
import type { EditorUiState } from '../../../state/editorUiState';
import { editorActions, useEditorStore } from '../../../store/editorStore';
import { ResetSlider, EditorSwitch } from '../../ResetSlider';
import type { CanvasViewportProps } from '../viewportProps';

interface RepairPanelProps extends Pick<CanvasViewportProps, 'onCanvasToolChange' | 'onRepairAction' | 'onOpenAiCreativeTab'> {
  editorUi: EditorUiState;
  repairSource: [number, number] | null;
  hasAlignedOffset: boolean;
  pickingRepairSource: boolean;
  onTogglePickRepairSource: () => void;
  onResetRepairAligned: () => void;
}

export function RepairPanel({ editorUi, onCanvasToolChange, onRepairAction, onOpenAiCreativeTab,
  repairSource, hasAlignedOffset, pickingRepairSource, onTogglePickRepairSource, onResetRepairAligned }: RepairPanelProps) {
  const repairStatus = useEditorStore(s => s.repairStatus);
  const { updateEditorUi: onUpdateEditorUi } = editorActions;
  return (
    <div
      onMouseDown={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
      className="pointer-events-auto w-[280px] max-h-full overflow-y-auto rounded-lg bg-pm-surface-2/95 border border-pm-border shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
    >
      <div className="flex items-center justify-between">
        <span className="font-semibold text-xs text-pm-text-1">
          {editorUi.repairMode === 'stamp'
            ? '仿制图章'
            : editorUi.repairMode === 'patch'
              ? '修补画笔'
              : '污点修复'}
          {repairStatus && repairStatus.count > 0 && (
            <span className="ml-1.5 text-[11px] text-pm-accent font-normal">
              ({repairStatus.count})
            </span>
          )}
        </span>
        <button
          type="button"
          onClick={() => onCanvasToolChange('none')}
          className="p-1 rounded text-pm-text-muted hover:text-pm-text-1 hover:bg-pm-hover"
        >
          <X className="w-4 h-4" />
        </button>
      </div>
      <div className="grid grid-cols-3 gap-1.5">
        {(
          [
            { id: 'spot', label: '污点修复' },
            { id: 'patch', label: '修补' },
            { id: 'stamp', label: '仿制图章' },
          ] as const
        ).map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => onUpdateEditorUi({ repairMode: m.id })}
            className={`py-1.5 rounded-md text-[11px] border transition ${
              editorUi.repairMode === m.id
                ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>
      {(editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') && (
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTogglePickRepairSource}
            className={`flex-1 py-1.5 px-2.5 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition ${
              pickingRepairSource || (editorUi.repairMode === 'stamp' && !repairSource)
                ? 'border-[#38D9F5] bg-[#38D9F5]/15 text-[#0891B2] dark:text-[#38D9F5] font-medium'
                : 'border-pm-border bg-pm-surface-3 hover:bg-pm-hover text-pm-text-1'
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            <span>
              {pickingRepairSource
                ? '请在画布点击源点...'
                : repairSource
                  ? '重设取样源 (Alt)'
                  : '吸取取样源 (Alt+点)'}
            </span>
          </button>
          {editorUi.repairAligned && hasAlignedOffset && (
            <button
              type="button"
              onClick={onResetRepairAligned}
              title="重置已锁定的对齐偏移，下一次涂抹从当前源点重新对齐"
              className="py-1.5 px-2 rounded-md border border-pm-border bg-pm-surface-3 hover:bg-pm-hover text-pm-text-2 text-[11px] flex items-center gap-1 shrink-0"
            >
              <RotateCcw className="w-3 h-3" />
              <span>重置</span>
            </button>
          )}
        </div>
      )}
      {editorUi.repairMode === 'stamp' && (
        <div className="space-y-1">
          <div className="text-[11px] text-pm-text-3">混合模式</div>
          <div className="grid grid-cols-5 gap-1">
            {(
              [
                { id: 'normal', label: '正常' },
                { id: 'multiply', label: '叠底' },
                { id: 'screen', label: '滤色' },
                { id: 'darken', label: '变暗' },
                { id: 'lighten', label: '变亮' },
              ] as const
            ).map((b) => (
              <button
                key={b.id}
                type="button"
                onClick={() => onUpdateEditorUi({ repairBlendMode: b.id })}
                className={`py-1 rounded text-[11px] border transition ${
                  editorUi.repairBlendMode === b.id
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                }`}
              >
                {b.label}
              </button>
            ))}
          </div>
        </div>
      )}
      <ResetSlider
        label="画笔大小"
        value={editorUi.repairSize}
        min={1}
        max={180}
        step={1}
        defaultValue={16}
        onChange={(v) => onUpdateEditorUi({ repairSize: v })}
      />
      <ResetSlider
        label="硬度"
        value={editorUi.repairDensity}
        min={0}
        max={100}
        step={1}
        defaultValue={65}
        onChange={(v) => onUpdateEditorUi({ repairDensity: v })}
      />
      <ResetSlider
        label="不透明度"
        value={editorUi.repairPressure}
        min={1}
        max={100}
        step={1}
        defaultValue={85}
        onChange={(v) => onUpdateEditorUi({ repairPressure: v })}
      />
      {(editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') && (
        <>
          <EditorSwitch
            label="对齐取样"
            checked={editorUi.repairAligned}
            onChange={(v) => onUpdateEditorUi({ repairAligned: v })}
          />
          <EditorSwitch
            label="源纹理预览"
            checked={editorUi.repairShowOverlay}
            onChange={(v) => onUpdateEditorUi({ repairShowOverlay: v })}
          />
          {editorUi.repairShowOverlay && (
            <ResetSlider
              label="预览透明度"
              value={editorUi.repairOverlayOpacity}
              min={15}
              max={90}
              step={5}
              defaultValue={55}
              onChange={(v) => onUpdateEditorUi({ repairOverlayOpacity: v })}
            />
          )}
        </>
      )}
      <EditorSwitch
        label="显示取样参考线"
        checked={editorUi.repairShowGuides}
        onChange={(v) => onUpdateEditorUi({ repairShowGuides: v })}
      />
      <div className="grid grid-cols-3 gap-1.5 pt-0.5">
        <button
          type="button"
          disabled={!repairStatus?.canUndo}
          onClick={() => onRepairAction('undo')}
          className="py-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
        >
          撤销
        </button>
        <button
          type="button"
          disabled={!repairStatus?.canRedo}
          onClick={() => onRepairAction('redo')}
          className="py-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
        >
          重做
        </button>
        <button
          type="button"
          disabled={!repairStatus?.active}
          onClick={() => onRepairAction('clear')}
          className="py-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
        >
          清空
        </button>
      </div>
      {onOpenAiCreativeTab && (
        <button
          type="button"
          onClick={() => {
            onCanvasToolChange('none');
            onOpenAiCreativeTab();
          }}
          className="w-full py-1.5 rounded-md bg-pm-accent-soft hover:bg-pm-accent/20 border border-pm-accent/40 text-[11px] font-medium text-pm-accent flex items-center justify-center gap-1.5 transition"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>大面积去杂物 / 去路人 → AI 创意</span>
        </button>
      )}
      <p className="text-[11px] text-pm-text-3 leading-snug">
        {editorUi.repairMode === 'spot'
          ? '点按或涂抹瑕疵自动匹配邻域并无痕融合 · [ / ] 调大小 · Space 抓手 · Ctrl+Z 撤销'
          : editorUi.repairMode === 'stamp'
            ? '首次点击或 Alt+点击吸取源点，再涂抹目标区域 · Ctrl+Z 撤销 · [ / ] 调大小'
            : 'Alt+点击自选源点（不选则自动匹配）并无痕融合 · Ctrl+Z 撤销 · Space 抓手'}
      </p>
    </div>
  );
}
