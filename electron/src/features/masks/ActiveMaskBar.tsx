import { Layers, Minus } from 'lucide-react';
import { describeRecordName } from '../../state/customMasks';
import type { ActiveMasks, MaskPanelProps } from './panelTypes';
import type { AiPreviewTarget } from './useMaskPreview';

type BarProps = ActiveMasks & Pick<MaskPanelProps, 'customMaskUi' | 'onSelectAiScope' | 'onSelectOtherTarget' |
  'onPreviewAiMaskOverlay' | 'onPreviewCustomMaskOverlay' | 'onUpdateCustomMaskUi' | 'onResetLocalRecord' |
  'onDeleteCustomSlot'> & { record: number | null; openLayers: () => void };

function MaskChip({ active, label, custom, preview, select, remove }: {
  active: boolean;
  label: string;
  custom?: boolean;
  preview: (show: boolean) => void;
  select: () => void;
  remove: () => void;
}) {
  return (
    <div
      onMouseEnter={() => preview(true)}
      onMouseLeave={() => preview(false)}
      className={`flex items-center rounded border text-[10px] ${
        active ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
          : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
      }`}
    >
      <button
        type="button"
        aria-pressed={active}
        title={label}
        onClick={select}
        className={`px-2 py-0.5 truncate ${custom ? 'max-w-[110px]' : 'max-w-[130px]'}`}
      >
        {label}
      </button>
      <button
        type="button"
        onClick={remove}
        title={custom ? '删除自定义蒙版' : '移除该蒙版'}
        className="pr-1.5 pl-0.5 text-pm-text-muted hover:text-pm-accent"
      >
        <Minus className="w-2.5 h-2.5" />
      </button>
    </div>
  );
}

export function ActiveMaskBar({
  record, activeAiRecords, activeCustomSlots, customMaskUi, openLayers, onSelectAiScope,
  onSelectOtherTarget, onPreviewAiMaskOverlay, onPreviewCustomMaskOverlay, onResetLocalRecord,
  onDeleteCustomSlot, onUpdateCustomMaskUi,
}: BarProps) {
  const total = activeAiRecords.length + activeCustomSlots.length;
  if (!total) return null;
  return (
    <div className="pt-2 border-t border-pm-border space-y-1.5">
      <div className="flex items-center justify-between text-[10px] text-pm-text-3">
        <span>{customMaskUi.areaScope === 'custom' ? '已添加 AI 蒙版' : '已添加蒙版'} ({total})</span>
        <button type="button" onClick={openLayers} className="text-pm-text-2 hover:text-white flex items-center gap-1">
          <Layers className="w-3 h-3" />
          <span>管理列表</span>
        </button>
      </div>
      <div className="flex flex-wrap gap-1">
        {activeAiRecords.map((rec) => {
          const target: AiPreviewTarget = rec === 17 ? { kind: 'bg' } : {
            kind: 'ai', personSlot: Math.max(0, Math.floor(rec / 17) - 1), semanticId: rec % 17,
          };
          return (
            <MaskChip
              key={rec}
              active={record === rec}
              label={describeRecordName(rec)}
              preview={(show) => onPreviewAiMaskOverlay(show ? target : null)}
              select={() => {
                onPreviewAiMaskOverlay(null);
                if (target.kind === 'bg') onSelectOtherTarget('bg');
                else onSelectAiScope(target.personSlot, target.semanticId);
              }}
              remove={() => {
                onPreviewAiMaskOverlay(null);
                onResetLocalRecord(rec);
              }}
            />
          );
        })}
        {activeCustomSlots.map((slot) => (
          <MaskChip
            key={102 + slot}
            custom
            active={record === 102 + slot}
            label={customMaskUi.names[slot]}
            preview={(show) => onPreviewCustomMaskOverlay(show ? slot : null)}
            select={() => onUpdateCustomMaskUi((p) => ({ ...p, areaScope: 'custom', selectedSlot: slot }))}
            remove={() => onDeleteCustomSlot(slot)}
          />
        ))}
      </div>
    </div>
  );
}
