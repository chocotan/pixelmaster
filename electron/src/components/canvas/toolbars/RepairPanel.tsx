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
  onClearRepairSource: () => void;
}

const blendModes = [
  ['normal', '正常'], ['multiply', '叠底'], ['screen', '滤色'], ['darken', '变暗'], ['lighten', '变亮'],
] as const;

export function RepairPanel({ editorUi, onCanvasToolChange, onRepairAction, onOpenAiCreativeTab,
  repairSource, hasAlignedOffset, pickingRepairSource, onTogglePickRepairSource, onResetRepairAligned,
  onClearRepairSource }: RepairPanelProps) {
  const repairStatus = useEditorStore(s => s.repairStatus);
  const { updateEditorUi } = editorActions;
  const stamp = editorUi.repairMode === 'stamp';
  const patch = editorUi.repairMode === 'patch';
  const needsSource = stamp && !repairSource;
  const sampling = pickingRepairSource || needsSource;
  return (
    <div className="flex flex-col flex-1 min-h-0 text-xs">
      <div className="flex items-center justify-between px-3 py-1.5 border-y border-pm-border">
        <span className="font-semibold text-pm-text-1">
          {stamp ? '仿制图章' : '修复'}
          {repairStatus && repairStatus.count > 0 && (
            <span className="ml-1.5 text-[11px] text-pm-text-2 font-normal" title="全部修复与图章笔画">
              ({repairStatus.count})
            </span>
          )}
        </span>
        <button
          type="button"
          title={stamp ? '关闭图章' : '关闭修复'}
          onClick={() => onCanvasToolChange('none')}
          className="p-1 rounded text-pm-text-2 hover:text-pm-text-1 hover:bg-pm-hover"
        >
          <X className="size-4" />
        </button>
      </div>
      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain p-3 space-y-2">
        {!stamp && (
          <div className="grid grid-cols-2 gap-1.5">
            {([['spot', '污点修复'], ['patch', '修补画笔']] as const).map(([id, label]) => (
              <button
                key={id}
                type="button"
                aria-pressed={editorUi.repairMode === id}
                onClick={() => updateEditorUi({ repairMode: id })}
                className="py-1.5 rounded-md border border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1 aria-pressed:border-pm-accent aria-pressed:bg-pm-accent-soft aria-pressed:text-pm-accent"
              >
                {label}
              </button>
            ))}
          </div>
        )}
        {(stamp || patch) && (
          <div className="space-y-1.5">
            <div className="flex gap-1.5">
              <button
                type="button"
                aria-pressed={sampling}
                disabled={needsSource}
                onClick={onTogglePickRepairSource}
                className="flex-1 h-7 rounded-md border border-pm-border bg-pm-surface-3 enabled:hover:bg-pm-hover text-pm-text-1 text-[11px] flex items-center justify-center gap-1.5 aria-pressed:border-pm-accent aria-pressed:bg-pm-accent-soft aria-pressed:text-pm-accent"
              >
                <Crosshair className="size-3.5" />
                {needsSource ? '请在照片上点击取样' : pickingRepairSource ? '取消取样 (Esc)' : repairSource ? '重新取样' : '手动取样'}
              </button>
              {patch && repairSource && (
                <button type="button" onClick={onClearRepairSource} className="px-1 text-pm-text-2 hover:text-pm-text-1 text-[11px]">
                  恢复自动
                </button>
              )}
              {editorUi.repairAligned && hasAlignedOffset && (
                <button
                  type="button"
                  onClick={onResetRepairAligned}
                  title="重置对齐偏移，下一笔从原取样点开始"
                  className="px-1 rounded hover:bg-pm-hover text-pm-text-2 text-[11px] flex items-center gap-1"
                >
                  <RotateCcw className="size-3" />
                  重置对齐
                </button>
              )}
            </div>
            <p className="text-[11px] text-pm-text-2 leading-relaxed">
              {sampling ? '点击照片设置源点，再涂抹目标区域。' : patch && !repairSource
                ? '当前自动匹配纹理，按 Alt 点击可指定源点。' : '涂抹目标区域，按 Alt 点击可重新取样。'}
            </p>
          </div>
        )}
        {stamp && (
          <div className="space-y-1">
            <div className="text-[11px] text-pm-text-2">混合模式</div>
            <div className="grid grid-cols-5 gap-1">
              {blendModes.map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={editorUi.repairBlendMode === id}
                  onClick={() => updateEditorUi({ repairBlendMode: id })}
                  className="py-1 rounded text-[11px] border border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1 aria-pressed:border-pm-accent aria-pressed:bg-pm-accent-soft aria-pressed:text-pm-accent"
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        )}
        <div className="space-y-1">
          <ResetSlider label="画笔大小" value={editorUi.repairSize} min={1} max={180} step={1} defaultValue={16}
            onChange={(v) => updateEditorUi({ repairSize: v })} />
          <ResetSlider label="硬度" value={editorUi.repairDensity} min={0} max={100} step={1} defaultValue={65} unit="%"
            onChange={(v) => updateEditorUi({ repairDensity: v })} />
          <ResetSlider label="不透明度" value={editorUi.repairPressure} min={1} max={100} step={1} defaultValue={85} unit="%"
            onChange={(v) => updateEditorUi({ repairPressure: v })} />
        </div>
        {(stamp || patch) && (
          <div className="space-y-1 pt-2 border-t border-pm-border">
            <EditorSwitch label="对齐取样" checked={editorUi.repairAligned} onChange={(v) => updateEditorUi({ repairAligned: v })} />
            <EditorSwitch label="显示取样参考线" checked={editorUi.repairShowGuides} onChange={(v) => updateEditorUi({ repairShowGuides: v })} />
            <EditorSwitch label="源纹理预览" checked={editorUi.repairShowOverlay} onChange={(v) => updateEditorUi({ repairShowOverlay: v })} />
            {editorUi.repairShowOverlay && (
              <ResetSlider label="预览不透明度" value={editorUi.repairOverlayOpacity} min={15} max={90} step={5} defaultValue={55} unit="%"
                onChange={(v) => updateEditorUi({ repairOverlayOpacity: v })} />
            )}
          </div>
        )}
        {!stamp && !patch && <p className="text-[11px] text-pm-text-2">点按或涂抹瑕疵，自动匹配周围纹理。</p>}
        <p className="text-[11px] text-pm-text-3 leading-relaxed">[ / ] 调大小 · Space 抓手 · Ctrl+Z 撤销</p>
        {onOpenAiCreativeTab && (
          <button
            type="button"
            onClick={() => {
              onCanvasToolChange('none');
              onOpenAiCreativeTab();
            }}
            className="w-full py-1.5 rounded-md bg-pm-accent-soft hover:bg-pm-accent/20 border border-pm-accent/40 text-[11px] font-medium text-pm-accent flex items-center justify-center gap-1.5"
          >
            <Sparkles className="size-3.5" />
            大面积去杂物 / 去路人 → AI 创意
          </button>
        )}
      </div>
      <div className="grid grid-cols-3 gap-1.5 p-2.5 border-t border-pm-border shrink-0">
        {([['undo', '撤销', repairStatus?.canUndo], ['redo', '重做', repairStatus?.canRedo], ['clear', '清空', repairStatus?.active]] as const).map(([action, label, enabled]) => (
          <button
            key={action}
            type="button"
            disabled={!enabled}
            title={action === 'clear' ? '清空全部修复与图章笔画' : label}
            onClick={() => onRepairAction(action)}
            className="py-1.5 rounded bg-pm-surface-3 enabled:hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[11px]"
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}
