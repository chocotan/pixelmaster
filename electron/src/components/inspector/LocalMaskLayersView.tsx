import React, { useState } from 'react';
import { ArrowLeft, Eye, EyeOff, MoreHorizontal, Trash2 } from 'lucide-react';
import {
  describeRecordName,
  type CustomMaskUiState,
  type OtherMaskTarget,
} from '../../state/customMasks';

interface LocalMaskLayersViewProps {
  record: number | null;
  selectedSlot: number | null;
  activeAiRecords: number[];
  activeCustomSlots: number[];
  customMaskUi: CustomMaskUiState;
  onBackToFull: () => void;
  onPreviewAiMaskOverlay: (
    target: { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' } | null,
  ) => void;
  onUpdateCustomMaskUi: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
  ) => void;
  onResetRecord: (record: number) => void;
  onDeleteAllMasks: () => void;
  onSelectAiScope: (personSlot: number, semanticId: number) => void;
  onSelectOtherTarget: (target: OtherMaskTarget) => void;
  onDeleteCustomSlot: (slotIdx: number) => void;
}

export const LocalMaskLayersView: React.FC<LocalMaskLayersViewProps> = React.memo(({
  record,
  selectedSlot,
  activeAiRecords,
  activeCustomSlots,
  customMaskUi,
  onBackToFull,
  onPreviewAiMaskOverlay,
  onUpdateCustomMaskUi,
  onResetRecord,
  onDeleteAllMasks,
  onSelectAiScope,
  onSelectOtherTarget,
  onDeleteCustomSlot,
}) => {
  const [deleteMenuOpen, setDeleteMenuOpen] = useState(false);

  return (
    <div className="p-3 space-y-2.5">
      <div className="flex items-center justify-between pb-1.5 border-b border-pm-border">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false }), false)}
            title="返回局部调色"
            className="w-6 h-6 rounded hover:bg-pm-surface-3 text-pm-text-1 flex items-center justify-center"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
          </button>
          <span className="text-xs font-semibold text-white">蒙板列表</span>
        </div>

        <div className="relative">
          <button
            type="button"
            onClick={() => setDeleteMenuOpen((v) => !v)}
            className="w-6 h-6 rounded hover:bg-pm-surface-3 text-pm-text-2 hover:text-white flex items-center justify-center"
            title="蒙版菜单"
          >
            <MoreHorizontal className="w-3.5 h-3.5" />
          </button>
          {deleteMenuOpen && (
            <div
              className="absolute right-0 top-7 w-32 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-[11px]"
              onMouseLeave={() => setDeleteMenuOpen(false)}
            >
              <button
                type="button"
                disabled={record === null}
                onClick={() => {
                  if (record !== null) {
                    if (record >= 102 && selectedSlot !== null) {
                      onDeleteCustomSlot(selectedSlot);
                    } else {
                      onResetRecord(record);
                    }
                  }
                  setDeleteMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover disabled:opacity-40"
              >
                删除当前蒙板
              </button>
              <button
                type="button"
                onClick={() => {
                  onDeleteAllMasks();
                  setDeleteMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-accent hover:bg-pm-hover"
              >
                删除所有蒙板
              </button>
            </div>
          )}
        </div>
      </div>

      <div className="space-y-1.5">
        {/* 全图 base item */}
        <button
          type="button"
          onClick={() => {
            onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false }), false);
            onBackToFull();
          }}
          className="w-full px-2.5 py-2 rounded-md bg-pm-surface-1 hover:bg-pm-surface-3 border border-pm-border flex items-center justify-between text-xs text-pm-text-1"
        >
          <span>全图</span>
          <span className="text-[10px] text-pm-text-muted">基础图层</span>
        </button>

        {/* Active AI semantic layers */}
        {activeAiRecords.map((rec) => {
          const isSelected = record === rec;
          const hoverTarget =
            rec === 17
              ? ({ kind: 'bg' } as const)
              : ({
                  kind: 'ai',
                  personSlot: Math.floor(rec / 17) + 1 === 1 ? 0 : Math.floor(rec / 17) - 1,
                  semanticId: rec % 17,
                } as const);
          return (
            <div
              key={`ai-${rec}`}
              onMouseEnter={() => onPreviewAiMaskOverlay(hoverTarget)}
              onMouseLeave={() => onPreviewAiMaskOverlay(null)}
              className={`px-2.5 py-2 rounded-md border flex items-center justify-between gap-2 text-xs ${
                isSelected
                  ? 'border-pm-accent bg-pm-surface-2 text-white'
                  : 'border-pm-border bg-pm-surface-1 hover:bg-pm-surface-3 text-pm-text-1'
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  onPreviewAiMaskOverlay(null);
                  if (rec === 17) {
                    onSelectOtherTarget('bg');
                  } else {
                    const mask = Math.floor(rec / 17) + 1;
                    const sem = rec % 17;
                    onSelectAiScope(mask === 1 ? 0 : mask - 2, sem);
                  }
                  onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false }), false);
                }}
                className="flex-1 text-left flex items-center gap-1.5 min-w-0"
              >
                <span className="px-1 py-px text-[9px] rounded border border-[#4E3C22] text-pm-gold bg-pm-surface-2">
                  AI
                </span>
                <span className="truncate">{describeRecordName(rec)}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onPreviewAiMaskOverlay(null);
                  onResetRecord(rec);
                }}
                title="删除此 AI 蒙版"
                className="text-pm-text-muted hover:text-pm-accent p-0.5"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}

        {/* Active Custom mask layers */}
        {activeCustomSlots.map((slotIdx) => {
          const slot = customMaskUi.document.slots[slotIdx];
          const isSelected = customMaskUi.areaScope === 'custom' && selectedSlot === slotIdx;
          return (
            <div
              key={`custom-${slotIdx}`}
              className={`px-2.5 py-2 rounded-md border flex items-center justify-between gap-2 text-xs ${
                isSelected
                  ? 'border-pm-accent bg-pm-surface-2 text-white'
                  : 'border-pm-border bg-pm-surface-1 hover:bg-pm-surface-3 text-pm-text-1'
              }`}
            >
              <button
                type="button"
                onClick={() => {
                  onUpdateCustomMaskUi(
                    (p) => ({
                      ...p,
                      areaScope: 'custom',
                      selectedSlot: slotIdx,
                      layersViewOpen: false,
                    }),
                    false,
                  );
                }}
                className="flex-1 text-left flex items-center gap-1.5 min-w-0"
              >
                <span className="px-1 py-px text-[9px] rounded border border-pm-border-strong text-pm-text-2">
                  自定义
                </span>
                <span className="truncate">{customMaskUi.names[slotIdx]}</span>
                <span className="text-[10px] text-pm-text-muted">({slot.components.length})</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  onUpdateCustomMaskUi((p) => {
                    const nextSlots = [...p.document.slots] as typeof p.document.slots;
                    nextSlots[slotIdx] = { ...nextSlots[slotIdx], visible: !nextSlots[slotIdx].visible };
                    return { ...p, document: { ...p.document, slots: nextSlots } };
                  }, true);
                }}
                title={slot.visible ? '隐藏蒙版' : '显示蒙版'}
                className="text-pm-text-2 hover:text-white p-0.5"
              >
                {slot.visible ? (
                  <Eye className="w-3.5 h-3.5" />
                ) : (
                  <EyeOff className="w-3.5 h-3.5 text-pm-text-muted" />
                )}
              </button>
              <button
                type="button"
                onClick={() => onDeleteCustomSlot(slotIdx)}
                title="删除自定义蒙版"
                className="text-pm-text-muted hover:text-pm-accent p-0.5"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          );
        })}

        {activeAiRecords.length === 0 && activeCustomSlots.length === 0 && (
          <div className="py-6 text-center text-[11px] text-pm-text-muted">
            暂无已激活的局部蒙版图层
          </div>
        )}
      </div>
    </div>
  );
});
