import { useState } from 'react';
import { ArrowLeftRight, Check, Copy, Eye, EyeOff, Minus, Pencil, Plus, Trash2 } from 'lucide-react';
import { ResetSlider, EditorSwitch } from '../../components/ResetSlider';
import { describeComponent, type CustomMaskComponent } from '../../state/customMasks';
import { patchSlot } from './maskCommands';
import { OverlayToggle } from './MaskTargets';
import { MaskTools, ToolPicker, type SemanticSelection } from './MaskTools';
import type { MaskPanelProps } from './panelTypes';

type SlotProps = Pick<MaskPanelProps, 'customMaskUi' | 'onUpdateCustomMaskUi' | 'onRenameCustomSlot' |
  'onDuplicateCustomSlot' | 'onDeleteCustomSlot' | 'onUpdateCustomComponent' | 'onDeleteCustomComponent' |
  'onCommitDirectGeometry'> & { semantic: SemanticSelection };

type EditorProps = SlotProps & Pick<MaskPanelProps, 'hasPhoto' | 'onCreateCustomSlot' | 'onToggleMaskOverlay' | 'onPreviewCustomMaskOverlay'> & {
  activeCustomSlots: number[];
};

export function CustomMaskEditor(props: EditorProps) {
  const { customMaskUi, activeCustomSlots, hasPhoto, onCreateCustomSlot, onToggleMaskOverlay, onUpdateCustomMaskUi } = props;
  const { selectedSlot } = customMaskUi;
  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between">
        <span className="text-[11px] text-pm-text-2">自定义蒙版 ({activeCustomSlots.length}/8)</span>
        {activeCustomSlots.length > 0 && <div className="flex items-center gap-1.5">
          <OverlayToggle show={customMaskUi.overlay} onToggle={onToggleMaskOverlay} compact />
          <button
            type="button"
            disabled={!hasPhoto || activeCustomSlots.length >= 8}
            onClick={() => onCreateCustomSlot('brush')}
            title={activeCustomSlots.length >= 8 ? '已达到 8 个蒙版上限' : '新建自定义蒙版'}
            className="h-7 px-2 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-[11px] text-pm-text-1 flex items-center gap-1"
          >
            <Plus className="w-3 h-3 text-pm-accent" />
            <span>新建</span>
          </button>
        </div>}
      </div>

      {activeCustomSlots.length === 0 ? (
        <div className="rounded-lg border border-dashed border-pm-border-strong bg-pm-surface-1 p-4 flex flex-col items-center gap-2.5 text-center">
          <p className="text-xs text-pm-text-2">选择工具创建自定义蒙版</p>
          <ToolPicker onSelect={onCreateCustomSlot} disabled={!hasPhoto} />
        </div>
      ) : (
        <div className="space-y-2.5">
          {activeCustomSlots.length > 1 && <div className="flex flex-wrap gap-1">
            {activeCustomSlots.map((slotIdx) => {
              const sel = selectedSlot === slotIdx;
              const name = customMaskUi.names[slotIdx];
              return (
                <button
                  key={slotIdx}
                  type="button"
                  aria-pressed={sel}
                  title={name}
                  onMouseEnter={() => props.onPreviewCustomMaskOverlay(slotIdx)}
                  onMouseLeave={() => props.onPreviewCustomMaskOverlay(null)}
                  onClick={() => {
                    props.onPreviewCustomMaskOverlay(null);
                    onUpdateCustomMaskUi((p) => ({ ...p, selectedSlot: slotIdx }), false);
                  }}
                  className={`max-w-full min-h-7 px-2 rounded text-[11px] border flex items-center gap-1 transition-colors ${
                    sel
                      ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                  }`}
                >
                  {!customMaskUi.document.slots[slotIdx].visible && <EyeOff className="size-3 shrink-0" />}
                  <span className="truncate">{name}</span>
                </button>
              );
            })}
          </div>}

          {selectedSlot !== null && customMaskUi.active[selectedSlot] && (
            <SlotEditor {...props} selectedSlot={selectedSlot} key={selectedSlot} />
          )}
        </div>
      )}
    </div>
  );
}

function reverseGradient(component: CustomMaskComponent): CustomMaskComponent {
  const { geometry } = component;
  return geometry.kind === 'linear'
    ? { ...component, geometry: { ...geometry, start: geometry.end, end: geometry.start } }
    : component;
}

function SlotEditor({
  selectedSlot, customMaskUi, onRenameCustomSlot, onDuplicateCustomSlot, onUpdateCustomMaskUi,
  onDeleteCustomSlot, onUpdateCustomComponent, onDeleteCustomComponent, onCommitDirectGeometry, semantic,
}: SlotProps & { selectedSlot: number }) {
  const [draft, setDraft] = useState<string | null>(null);
  const currentSlot = customMaskUi.document.slots[selectedSlot];
  const saveName = () => {
    if (draft !== null) onRenameCustomSlot(selectedSlot, draft);
    setDraft(null);
  };
  return (
    <div className="rounded-lg bg-pm-surface-1 border border-pm-border p-2.5 space-y-2">
      <div className="flex items-center justify-between gap-2 text-[11px]">
        {draft !== null ? (
          <div className="flex-1 flex items-center gap-1 min-w-0">
            <input
              type="text"
              value={draft}
              aria-label="蒙版名称"
              autoFocus
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') saveName();
                if (e.key === 'Escape') setDraft(null);
              }}
              onBlur={saveName}
              className="flex-1 min-w-0 h-5 px-1.5 rounded bg-pm-stage border border-pm-accent text-[11px] text-pm-text-1 outline-none"
            />
            <button
              type="button"
              onClick={saveName}
              className="text-pm-accent"
              title="保存名称"
            >
              <Check className="w-3 h-3" />
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => setDraft(customMaskUi.names[selectedSlot])}
            className="flex h-6 items-center gap-1 font-medium text-pm-text-1 truncate hover:text-pm-accent"
            title={`重命名蒙版 · ${customMaskUi.names[selectedSlot]}`}
          >
            <span className="truncate">{customMaskUi.names[selectedSlot]}</span>
            <Pencil className="w-2.5 h-2.5 text-pm-text-3 shrink-0" />
          </button>
        )}
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            disabled={customMaskUi.active.every(Boolean)}
            onClick={() => onDuplicateCustomSlot(selectedSlot, false)}
            className="p-1.5 rounded text-pm-text-2 enabled:hover:bg-pm-hover disabled:opacity-40"
            title={customMaskUi.active.every(Boolean) ? '已达到 8 个蒙版上限' : '复制蒙版图层'}
          >
            <Copy className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => onUpdateCustomMaskUi((p) => patchSlot(p, selectedSlot, {
              visible: !p.document.slots[selectedSlot].visible,
            }), true)}
            className="p-1.5 rounded text-pm-text-2 hover:bg-pm-hover"
            title={currentSlot.visible ? '隐藏蒙版' : '显示蒙版'}
          >
            {currentSlot.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          </button>
          <button
            type="button"
            onClick={() => onDeleteCustomSlot(selectedSlot)}
            className="p-1.5 rounded text-pm-text-2 hover:bg-pm-hover hover:text-pm-accent"
            title="删除该蒙版"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <EditorSwitch
        label="反相蒙版"
        checked={currentSlot.invert}
        onChange={(invert) => onUpdateCustomMaskUi((p) => patchSlot(p, selectedSlot, { invert }), true)}
      />
      <ResetSlider
        label="蒙版不透明度"
        value={Math.round(currentSlot.amount * 100)}
        min={0}
        max={100}
        step={1}
        defaultValue={100}
        unit="%"
        onChange={(v, commit) =>
          onUpdateCustomMaskUi(
            (p) => patchSlot(p, selectedSlot, { amount: v / 100 }),
            true,
            commit
              ? { sync: true, historyLabel: '调整蒙版不透明度', mergeField: 'customMaskAmount' }
              : false,
          )
        }
      />
      {currentSlot.visible ? (
        <MaskTools
          customMaskUi={customMaskUi}
          selectedSlot={selectedSlot}
          semantic={semantic}
          onUpdateCustomMaskUi={onUpdateCustomMaskUi}
          onCommitDirectGeometry={onCommitDirectGeometry}
        />
      ) : (
        <p className="text-[11px] text-pm-text-2">此蒙版已隐藏，点击眼睛图标后可继续绘制。</p>
      )}
      {currentSlot.components.length > 0 && (
        <div className="pt-1.5 border-t border-pm-border space-y-1">
          <div className="flex items-center justify-between text-[11px] text-pm-text-muted">
            <span>已包含蒙版组件 ({currentSlot.components.length})</span>
            <button
              type="button"
              onClick={() =>
                onUpdateCustomMaskUi(
                  (p) => ({ ...patchSlot(p, selectedSlot, { components: [], invert: false }), operation: 'add' }),
                  true,
                  { sync: true, historyLabel: '清空蒙版绘制内容' },
                )
              }
              className="text-[10px] text-pm-text-3 hover:text-pm-accent"
            >
              清空绘制
            </button>
          </div>
          <div className="max-h-36 overflow-y-auto space-y-1">
            {currentSlot.components.map((comp, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between px-2 py-1 rounded bg-pm-surface-2 border border-pm-border text-[10px] text-pm-text-1"
              >
                <span className="truncate flex-1">{describeComponent(comp)}</span>
                <div className="flex items-center gap-1 ml-1 shrink-0">
                  {comp.geometry.kind === 'linear' && (
                    <button
                      type="button"
                      onClick={() => onUpdateCustomComponent(selectedSlot, idx, reverseGradient)}
                      className="p-1 text-pm-text-2 hover:text-pm-text-1"
                      title="反转渐变方向"
                    >
                      <ArrowLeftRight className="w-3 h-3" />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => onDeleteCustomComponent(selectedSlot, idx)}
                    className="p-1 text-pm-text-2 hover:text-pm-accent"
                    title="移除组件"
                  >
                    <Minus className="w-3 h-3" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
