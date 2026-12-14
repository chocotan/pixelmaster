import React, { useEffect, useRef, useState } from 'react';
import { ArrowLeft, Check, Eye, EyeOff, MoreHorizontal, Pencil, Trash2 } from 'lucide-react';
import {
  describeRecordName,
  type CustomMaskUiState,
  type OtherMaskTarget,
} from '../../state/customMasks';
import type { PersistMaskOptions } from '../../hooks/useLocalMasks';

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
  onPreviewCustomMaskOverlay: (slotIdx: number | null) => void;
  onUpdateCustomMaskUi: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
    persistOpts?: PersistMaskOptions,
  ) => void;
  onToggleOverlay: (show: boolean) => void;
  onResetRecord: (record: number) => void;
  onDeleteAllMasks: () => void;
  onSelectAiScope: (personSlot: number, semanticId: number) => void;
  onSelectOtherTarget: (target: OtherMaskTarget) => void;
  onDeleteCustomSlot: (slotIdx: number) => void;
  onDuplicateCustomSlot: (slotIdx: number, invertCopy?: boolean) => void;
  onConvertAiToCustom: (aiRecord: number) => void;
  onRenameCustomSlot: (slotIdx: number, name: string) => void;
}

export const LocalMaskLayersView: React.FC<LocalMaskLayersViewProps> = React.memo(({
  record,
  selectedSlot,
  activeAiRecords,
  activeCustomSlots,
  customMaskUi,
  onBackToFull,
  onPreviewAiMaskOverlay,
  onPreviewCustomMaskOverlay,
  onUpdateCustomMaskUi,
  onToggleOverlay,
  onResetRecord,
  onDeleteAllMasks,
  onSelectAiScope,
  onSelectOtherTarget,
  onDeleteCustomSlot,
  onDuplicateCustomSlot,
  onConvertAiToCustom,
  onRenameCustomSlot,
}) => {
  const [openMenu, setOpenMenu] = useState<string | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [editingSlot, setEditingSlot] = useState<number | null>(null);
  const [draftName, setDraftName] = useState('');
  const atLimit = activeCustomSlots.length >= customMaskUi.active.length;

  useEffect(() => {
    if (!openMenu) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null;
      if (!target?.closest('[data-mask-menu-root]')) setOpenMenu(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenMenu(null);
    };
    document.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [openMenu]);

  const beginRename = (slotIdx: number) => {
    setEditingSlot(slotIdx);
    setDraftName(customMaskUi.names[slotIdx]);
    setOpenMenu(null);
  };

  const commitRename = () => {
    if (editingSlot !== null) {
      onRenameCustomSlot(editingSlot, draftName);
      setEditingSlot(null);
    }
  };

  return (
    <div ref={containerRef} className="p-3 space-y-2.5">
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
          <span className="text-xs font-semibold text-pm-text-1">蒙版列表</span>
        </div>

        <div data-mask-menu-root className="relative">
          <button
            type="button"
            onClick={() => setOpenMenu((v) => (v === 'top' ? null : 'top'))}
            className="w-6 h-6 rounded hover:bg-pm-surface-3 text-pm-text-2 hover:text-pm-text-1 flex items-center justify-center"
            title="蒙版菜单"
          >
            <MoreHorizontal className="w-3.5 h-3.5" />
          </button>
          {openMenu === 'top' && (
            <div className="absolute right-0 top-7 w-36 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-[11px]">
              <button
                type="button"
                onClick={() => {
                  onToggleOverlay(!customMaskUi.overlay);
                  setOpenMenu(null);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover"
              >
                {customMaskUi.overlay ? '隐藏红色叠加' : '显示红色叠加 (O)'}
              </button>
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
                  setOpenMenu(null);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover disabled:opacity-40"
              >
                删除当前蒙版
              </button>
              <button
                type="button"
                onClick={() => {
                  onDeleteAllMasks();
                  setOpenMenu(null);
                }}
                className="w-full px-3 py-1.5 text-left text-pm-accent hover:bg-pm-hover"
              >
                删除所有蒙版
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
          const menuKey = `ai-${rec}`;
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
              data-mask-menu-root
              onMouseEnter={() => onPreviewAiMaskOverlay(hoverTarget)}
              onMouseLeave={() => onPreviewAiMaskOverlay(null)}
              className={`relative px-2.5 py-2 rounded-md border flex items-center justify-between gap-1.5 text-xs ${
                isSelected
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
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
                onClick={() => setOpenMenu((v) => (v === menuKey ? null : menuKey))}
                title="AI 蒙版操作"
                className="text-pm-text-2 hover:text-pm-text-1 p-0.5"
              >
                <MoreHorizontal className="w-3.5 h-3.5" />
              </button>
              {openMenu === menuKey && (
                <div className="absolute right-1 top-8 w-36 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-[11px]">
                  <button
                    type="button"
                    disabled={atLimit}
                    title={atLimit ? '已达到 8 个蒙版上限' : undefined}
                    onClick={() => {
                      onPreviewAiMaskOverlay(null);
                      onConvertAiToCustom(rec);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 enabled:hover:bg-pm-hover disabled:opacity-40"
                  >
                    转为可编辑蒙版
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onPreviewAiMaskOverlay(null);
                      onResetRecord(rec);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-accent hover:bg-pm-hover"
                  >
                    删除此 AI 蒙版
                  </button>
                </div>
              )}
            </div>
          );
        })}

        {/* Active Custom mask layers */}
        {activeCustomSlots.map((slotIdx) => {
          const slot = customMaskUi.document.slots[slotIdx];
          const isSelected = customMaskUi.areaScope === 'custom' && selectedSlot === slotIdx;
          const menuKey = `custom-${slotIdx}`;
          const isEditing = editingSlot === slotIdx;
          return (
            <div
              key={`custom-${slotIdx}`}
              data-mask-menu-root
              onMouseEnter={() => onPreviewCustomMaskOverlay(slotIdx)}
              onMouseLeave={() => onPreviewCustomMaskOverlay(null)}
              className={`relative px-2.5 py-2 rounded-md border flex items-center justify-between gap-1.5 text-xs ${
                isSelected
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                  : 'border-pm-border bg-pm-surface-1 hover:bg-pm-surface-3 text-pm-text-1'
              }`}
            >
              {isEditing ? (
                <div className="flex-1 flex items-center gap-1 min-w-0">
                  <input
                    type="text"
                    value={draftName}
                    aria-label="蒙版名称"
                    autoFocus
                    onChange={(e) => setDraftName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') commitRename();
                      if (e.key === 'Escape') setEditingSlot(null);
                    }}
                    onBlur={commitRename}
                    className="flex-1 min-w-0 h-5 px-1.5 rounded bg-pm-stage border border-pm-accent text-[11px] text-white outline-none"
                  />
                  <button
                    type="button"
                    onClick={commitRename}
                    className="text-pm-accent p-0.5"
                    title="确认重命名"
                  >
                    <Check className="w-3 h-3" />
                  </button>
                </div>
              ) : (
                <button
                  type="button"
                  title={customMaskUi.names[slotIdx]}
                  aria-pressed={isSelected}
                  onClick={() => {
                    onPreviewCustomMaskOverlay(null);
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
                  <span className="shrink-0 px-1 py-px text-[9px] rounded border border-pm-border-strong text-pm-text-2">
                    自定义
                  </span>
                  <span className="truncate">{customMaskUi.names[slotIdx]}</span>
                  <span className="shrink-0 text-[10px] text-pm-text-2">({slot.components.length})</span>
                </button>
              )}

              <button
                type="button"
                onClick={() => {
                  onUpdateCustomMaskUi(
                    (p) => {
                      const nextSlots = [...p.document.slots] as typeof p.document.slots;
                      nextSlots[slotIdx] = { ...nextSlots[slotIdx], visible: !nextSlots[slotIdx].visible };
                      return { ...p, document: { ...p.document, slots: nextSlots } };
                    },
                    true,
                    { sync: true, historyLabel: slot.visible ? '隐藏蒙版' : '显示蒙版' },
                  );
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
                onClick={() => beginRename(slotIdx)}
                title="重命名蒙版"
                className="text-pm-text-2 hover:text-white p-0.5"
              >
                <Pencil className="w-3 h-3" />
              </button>
              <button
                type="button"
                onClick={() => setOpenMenu((v) => (v === menuKey ? null : menuKey))}
                title="图层操作菜单"
                className="text-pm-text-2 hover:text-white p-0.5"
              >
                <MoreHorizontal className="w-3.5 h-3.5" />
              </button>

              {openMenu === menuKey && (
                <div className="absolute right-1 top-8 w-36 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-[11px]">
                  <button
                    type="button"
                    onClick={() => {
                      onToggleOverlay(!customMaskUi.overlay);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover"
                  >
                    {customMaskUi.overlay ? '隐藏红色叠加' : '显示红色叠加'}
                  </button>
                  <button
                    type="button"
                    disabled={atLimit}
                    title={atLimit ? '已达到 8 个蒙版上限' : undefined}
                    onClick={() => {
                      onDuplicateCustomSlot(slotIdx, false);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 enabled:hover:bg-pm-hover disabled:opacity-40"
                  >
                    复制蒙版图层
                  </button>
                  <button
                    type="button"
                    disabled={atLimit}
                    title={atLimit ? '已达到 8 个蒙版上限' : undefined}
                    onClick={() => {
                      onDuplicateCustomSlot(slotIdx, true);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 enabled:hover:bg-pm-hover disabled:opacity-40"
                  >
                    复制并反相蒙版
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onUpdateCustomMaskUi(
                        (p) => {
                          const nextSlots = [...p.document.slots] as typeof p.document.slots;
                          nextSlots[slotIdx] = { ...nextSlots[slotIdx], invert: !nextSlots[slotIdx].invert };
                          return { ...p, document: { ...p.document, slots: nextSlots } };
                        },
                        true,
                        { sync: true, historyLabel: '反相蒙版' },
                      );
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover"
                  >
                    {slot.invert ? '取消反相' : '反相蒙版'}
                  </button>
                  <button
                    type="button"
                    onClick={() => beginRename(slotIdx)}
                    className="w-full px-3 py-1.5 text-left text-pm-text-1 hover:bg-pm-hover"
                  >
                    重命名
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onPreviewCustomMaskOverlay(null);
                      onDeleteCustomSlot(slotIdx);
                      setOpenMenu(null);
                    }}
                    className="w-full px-3 py-1.5 text-left text-pm-accent hover:bg-pm-hover flex items-center gap-1.5"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>删除此蒙版</span>
                  </button>
                </div>
              )}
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
