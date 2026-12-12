import React, { useState } from 'react';
import {
  ArrowLeftRight,
  Brush,
  Check,
  Circle,
  Copy,
  Eye,
  EyeOff,
  Layers,
  Minus,
  Pencil,
  Pipette,
  Plus,
  Sliders,
  Sparkles,
  SquareSplitHorizontal,
  Trash2,
  Users,
  User,
} from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary, CurveBank } from '../../types/editor';
import {
  type CustomMaskComponent,
  type CustomMaskGeometry,
  type CustomMaskOperation,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  describeComponent,
  describeRecordName,
  linearRgbToCss,
  listActiveAiMaskRecords,
  LOCAL_FIELD_KEYS,
  readRecordValues,
  resolveActiveLocalRecord,
  EDITOR_ALL_PEOPLE_SEMANTICS,
  EDITOR_OTHER_TARGETS,
  EDITOR_SINGLE_FACE_SEMANTICS,
} from '../../state/customMasks';
import type { PersistMaskOptions } from '../../hooks/useLocalMasks';
import { ResetSlider, EditorSwitch } from '../ResetSlider';
import { LocalMaskLayersView } from './LocalMaskLayersView';
import { LocalMaskAdjustPanel } from './LocalMaskAdjustPanel';

interface LocalMaskSectionProps {
  params: AdjustParams;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  localCurves: Record<string, CurveBank>;
  originalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  customMaskUi: CustomMaskUiState;
  hasPhoto: boolean;
  onBackToFull: () => void;
  onRunAiAnalysis: () => void;
  onPreviewAiMaskOverlay: (
    target: { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' } | null,
  ) => void;
  onPreviewCustomMaskOverlay: (slotIdx: number | null) => void;
  onUpdateCustomMaskUi: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
    persistOpts?: PersistMaskOptions,
  ) => void;
  onLocalFieldChange: (
    record: number,
    key: (typeof LOCAL_FIELD_KEYS)[number],
    val: number,
    commit: boolean,
    ltMask: number,
    ltSemantic: number,
  ) => void;
  onLocalHslChange: (record: number, nextBank: number[], commit: boolean) => void;
  onResetRecord: (record: number) => void;
  onDeleteAllMasks: () => void;
  onSelectAiScope: (personSlot: number, semanticId: number) => void;
  onSelectOtherTarget: (target: 'bg' | 'shadows' | 'midtones' | 'highlights') => void;
  onCreateCustomSlot: (initialTool: CustomMaskToolKind) => void;
  onDeleteCustomSlot: (slot: number) => void;
  onDeleteCustomComponent: (slot: number, compIdx: number) => void;
  onUpdateCustomComponent: (
    slot: number,
    compIdx: number,
    updater: (comp: CustomMaskComponent) => CustomMaskComponent,
    commit?: boolean,
  ) => void;
  onDuplicateCustomSlot: (slot: number, invertCopy?: boolean) => void;
  onConvertAiToCustom: (aiRecord: number) => void;
  onRenameCustomSlot: (slot: number, name: string) => void;
  onCommitDirectGeometry: (slot: number, geometry: CustomMaskGeometry) => void;
  onLocalCurveChange: (record: number, nextBank: CurveBank, commit: boolean) => void;
  onToggleOverlay: (show: boolean) => void;
}

const TOOL_ITEMS: Array<{ id: CustomMaskToolKind; label: string; icon: React.ReactNode }> = [
  { id: 'brush', label: '画笔', icon: <Brush className="w-3 h-3" /> },
  { id: 'linear', label: '线性', icon: <SquareSplitHorizontal className="w-3 h-3" /> },
  { id: 'radial', label: '径向', icon: <Circle className="w-3 h-3" /> },
  { id: 'luminance-range', label: '亮度', icon: <Sliders className="w-3 h-3" /> },
  { id: 'color-range', label: '颜色', icon: <Pipette className="w-3 h-3" /> },
  { id: 'semantic', label: 'AI语义', icon: <Sparkles className="w-3 h-3" /> },
];

export const LocalMaskSection: React.FC<LocalMaskSectionProps> = ({
  params,
  aiSummary,
  aiBusy,
  faceThumbnails,
  localCurves,
  originalHist,
  customMaskUi,
  hasPhoto,
  onBackToFull,
  onRunAiAnalysis,
  onPreviewAiMaskOverlay,
  onPreviewCustomMaskOverlay,
  onUpdateCustomMaskUi,
  onLocalFieldChange,
  onLocalHslChange,
  onResetRecord,
  onDeleteAllMasks,
  onSelectAiScope,
  onSelectOtherTarget,
  onCreateCustomSlot,
  onDeleteCustomSlot,
  onDeleteCustomComponent,
  onUpdateCustomComponent,
  onDuplicateCustomSlot,
  onConvertAiToCustom,
  onRenameCustomSlot,
  onCommitDirectGeometry,
  onLocalCurveChange,
  onToggleOverlay,
}) => {
  const [semanticAddPerson, setSemanticAddPerson] = useState(0);
  const [semanticAddPart, setSemanticAddPart] = useState(3);
  const [editingSlotName, setEditingSlotName] = useState(false);
  const [draftSlotName, setDraftSlotName] = useState('');

  const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(customMaskUi);
  const activeValues = record !== null ? readRecordValues(params, record) : null;
  const activeAiRecords = listActiveAiMaskRecords(params, localCurves, customMaskUi.addedAiRecords);
  const activeCustomSlots = customMaskUi.active
    .map((isActive, idx) => (isActive ? idx : -1))
    .filter((idx) => idx >= 0);

  const selectedSlot = customMaskUi.selectedSlot;
  const currentSlot =
    selectedSlot !== null && customMaskUi.active[selectedSlot]
      ? customMaskUi.document.slots[selectedSlot]
      : null;

  const semanticOptions =
    customMaskUi.personSlot === 0 ? EDITOR_ALL_PEOPLE_SEMANTICS : EDITOR_SINGLE_FACE_SEMANTICS;

  if (customMaskUi.layersViewOpen) {
    return (
      <LocalMaskLayersView
        record={record}
        selectedSlot={selectedSlot}
        activeAiRecords={activeAiRecords}
        activeCustomSlots={activeCustomSlots}
        customMaskUi={customMaskUi}
        onBackToFull={onBackToFull}
        onPreviewAiMaskOverlay={onPreviewAiMaskOverlay}
        onPreviewCustomMaskOverlay={onPreviewCustomMaskOverlay}
        onUpdateCustomMaskUi={onUpdateCustomMaskUi}
        onToggleOverlay={onToggleOverlay}
        onResetRecord={onResetRecord}
        onDeleteAllMasks={onDeleteAllMasks}
        onSelectAiScope={onSelectAiScope}
        onSelectOtherTarget={onSelectOtherTarget}
        onDeleteCustomSlot={onDeleteCustomSlot}
        onDuplicateCustomSlot={onDuplicateCustomSlot}
        onConvertAiToCustom={onConvertAiToCustom}
        onRenameCustomSlot={onRenameCustomSlot}
      />
    );
  }

  return (
    <div className="p-3 space-y-3">
      {/* Contain_Mode: 主体 | 其他 | 自定义 */}
      <div className="grid grid-cols-3 gap-1 bg-pm-stage p-0.5 rounded border border-pm-border">
        {(
          [
            { id: 'main', label: '主体' },
            { id: 'other', label: '其他' },
            { id: 'custom', label: '自定义' },
          ] as const
        ).map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => {
              if (m.id === 'main') {
                onSelectAiScope(customMaskUi.personSlot, customMaskUi.semanticId);
              } else if (m.id === 'other') {
                onSelectOtherTarget(customMaskUi.otherTarget);
              } else {
                const firstActive = activeCustomSlots[0] ?? null;
                onUpdateCustomMaskUi(
                  (p) => ({
                    ...p,
                    areaScope: 'custom',
                    selectedSlot: p.selectedSlot !== null && p.active[p.selectedSlot] ? p.selectedSlot : firstActive,
                  }),
                  false,
                );
              }
            }}
            className={`py-1 rounded text-[11px] transition ${
              customMaskUi.areaScope === m.id
                ? 'bg-pm-hover text-white font-medium'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      {/* Scope 1: 主体 (AI Detected Peoples + DropDown_PartSelect) */}
      {customMaskUi.areaScope === 'main' && (() => {
        const detectedCount = aiSummary ? Math.min(4, Math.max(0, aiSummary.facesCount)) : 1;
        const personButtons = [
          { slot: 0, label: '所有人', icon: <Users className="w-4 h-4" /> },
          ...Array.from({ length: detectedCount }, (_, idx) => ({
            slot: idx + 1,
            label: `人物 ${idx + 1}`,
            icon: <User className="w-4 h-4" />,
          })),
        ];
        return (
          <div className="space-y-2.5">
            {/* Peoples Row */}
            <div className="flex items-center justify-between gap-1">
              <span className="text-[10px] text-pm-text-3">
                {aiBusy
                  ? 'AI 识别人物与部位中...'
                  : aiSummary
                    ? `AI 已识别 ${aiSummary.facesCount} 位人物 · 点击部位自动添加蒙版`
                    : '点击主体或部位自动识别并添加蒙版'}
              </span>
              {hasPhoto && (
                <button
                  type="button"
                  disabled={aiBusy}
                  onClick={onRunAiAnalysis}
                  className="text-[10px] text-pm-gold hover:text-white disabled:opacity-40 shrink-0"
                >
                  {aiBusy ? '识别中' : aiSummary ? '重识别' : 'AI识别'}
                </button>
              )}
            </div>

            <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
              {personButtons.map((p) => {
                const active = customMaskUi.personSlot === p.slot;
                const thumb = p.slot > 0 ? faceThumbnails[p.slot] : undefined;
                const targetSem = p.slot === 0 ? customMaskUi.semanticId : customMaskUi.semanticId === 2 ? 0 : customMaskUi.semanticId;
                return (
                  <button
                    key={p.slot}
                    type="button"
                    onMouseEnter={() =>
                      onPreviewAiMaskOverlay({ kind: 'ai', personSlot: p.slot, semanticId: targetSem })
                    }
                    onMouseLeave={() => onPreviewAiMaskOverlay(null)}
                    onClick={() => onSelectAiScope(p.slot, targetSem)}
                    className={`flex flex-col items-center gap-1 px-2 py-1.5 rounded-md border shrink-0 transition ${
                      active
                        ? 'border-pm-accent bg-pm-surface-2 text-white'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-white'
                    }`}
                  >
                    <div
                      className={`w-7 h-7 rounded-full overflow-hidden flex items-center justify-center border ${
                        active ? 'border-pm-accent bg-pm-accent-soft' : 'border-pm-border-strong bg-pm-surface-2'
                      }`}
                    >
                      {thumb ? (
                        <img src={thumb} alt={p.label} className="w-full h-full object-cover" />
                      ) : (
                        p.icon
                      )}
                    </div>
                    <span className="text-[10px] leading-none">{p.label}</span>
                  </button>
                );
              })}
            </div>

            {/* PartsSelect: 选择区域 + Part-Manual + DropDown_PartSelect */}
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-pm-text-2">选择部位（悬停预览 / 点击添加蒙版）</span>
                <button
                  type="button"
                  onClick={() => onToggleOverlay(!customMaskUi.overlay)}
                  className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                    customMaskUi.overlay
                      ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-white'
                  }`}
                >
                  <Eye className="w-2.5 h-2.5" />
                  <span>{customMaskUi.overlay ? '隐藏红膜' : '红膜预览'}</span>
                </button>
              </div>

              <select
                value={customMaskUi.semanticId}
                onChange={(e) => onSelectAiScope(customMaskUi.personSlot, Number.parseInt(e.target.value, 10))}
                className="w-full h-8 bg-pm-stage border border-pm-border focus:border-pm-accent rounded px-2.5 text-xs text-pm-text-1 outline-none"
              >
                {semanticOptions.map((opt) => (
                  <option key={opt.semantic} value={opt.semantic}>
                    {opt.label}
                  </option>
                ))}
              </select>

              <div className="flex flex-wrap gap-1 pt-0.5">
                {semanticOptions.map((opt) => {
                  const baseMask = customMaskUi.personSlot === 0 ? 1 : 2 + customMaskUi.personSlot;
                  const optRecord = (baseMask - 1) * 17 + opt.semantic;
                  const isAdded = activeAiRecords.includes(optRecord);
                  const isSelected = customMaskUi.semanticId === opt.semantic;
                  return (
                    <button
                      key={opt.semantic}
                      type="button"
                      onMouseEnter={() =>
                        onPreviewAiMaskOverlay({
                          kind: 'ai',
                          personSlot: customMaskUi.personSlot,
                          semanticId: opt.semantic,
                        })
                      }
                      onMouseLeave={() => onPreviewAiMaskOverlay(null)}
                      onClick={() => onSelectAiScope(customMaskUi.personSlot, opt.semantic)}
                      className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                        isSelected
                          ? 'border-pm-accent bg-pm-accent-soft text-white'
                          : isAdded
                            ? 'border-pm-accent/45 bg-pm-surface-2 text-pm-text-1 hover:border-pm-accent'
                            : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-white'
                      }`}
                    >
                      {isAdded && <span className="w-1.5 h-1.5 rounded-full bg-pm-accent shrink-0" />}
                      <span>{opt.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        );
      })()}

      {/* Scope 2: 其他 (背景 / 暗部区域 / 中灰区域 / 亮部区域) */}
      {customMaskUi.areaScope === 'other' && (
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[11px] text-pm-text-2">选择区域（点击自动添加蒙版）</span>
            <button
              type="button"
              onClick={() => onToggleOverlay(!customMaskUi.overlay)}
              className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                customMaskUi.overlay
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
                  : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-white'
              }`}
            >
              <Eye className="w-2.5 h-2.5" />
              <span>{customMaskUi.overlay ? '隐藏红膜' : '红膜预览'}</span>
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {EDITOR_OTHER_TARGETS.map((item) => (
              <button
                key={item.id}
                type="button"
                onMouseEnter={() => {
                  if (item.id === 'bg') onPreviewAiMaskOverlay({ kind: 'bg' });
                }}
                onMouseLeave={() => {
                  if (item.id === 'bg') onPreviewAiMaskOverlay(null);
                }}
                onClick={() => onSelectOtherTarget(item.id)}
                className={`py-2 px-2.5 rounded border text-xs text-left transition ${
                  customMaskUi.otherTarget === item.id
                    ? 'border-pm-accent bg-pm-surface-2 text-white font-medium'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-white'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Scope 3: 自定义 (Contain_User + SetAddButton + 8 Slots + Tools) */}
      {customMaskUi.areaScope === 'custom' && (
        <div className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] text-pm-text-2">自定义 ({activeCustomSlots.length}/8)</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onToggleOverlay(!customMaskUi.overlay)}
                className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 ${
                  customMaskUi.overlay
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-3'
                }`}
              >
                <Eye className="w-2.5 h-2.5" />
                <span>红膜</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto || activeCustomSlots.length >= 8}
                onClick={() => onCreateCustomSlot('brush')}
                title="新建自定义蒙版"
                className="h-6 px-2 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-[10px] text-white flex items-center gap-1"
              >
                <Plus className="w-3 h-3 text-pm-accent" />
                <span>新建</span>
              </button>
            </div>
          </div>

          {activeCustomSlots.length === 0 ? (
            <div className="rounded-lg border border-dashed border-pm-border-strong bg-pm-surface-1 p-4 flex flex-col items-center gap-2.5 text-center">
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => onCreateCustomSlot('brush')}
                className="px-3.5 py-2 rounded-md bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-xs text-white flex items-center gap-1.5 transition"
              >
                <Plus className="w-3.5 h-3.5 text-pm-accent" />
                <span>创建自定义蒙版</span>
              </button>
              <div className="grid grid-cols-3 gap-1 w-full">
                {TOOL_ITEMS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    disabled={!hasPhoto}
                    onClick={() => onCreateCustomSlot(t.id)}
                    className="py-1.5 px-1 rounded bg-pm-surface-2 hover:bg-pm-surface-3 disabled:opacity-40 border border-pm-border text-[10px] text-pm-text-2 hover:text-white flex items-center justify-center gap-1"
                  >
                    {t.icon}
                    <span>{t.label}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="space-y-2.5">
              {/* Custom mask slot selector */}
              <div className="flex flex-wrap gap-1">
                {activeCustomSlots.map((slotIdx) => {
                  const sel = selectedSlot === slotIdx;
                  return (
                    <button
                      key={slotIdx}
                      type="button"
                      onClick={() =>
                        onUpdateCustomMaskUi((p) => ({ ...p, selectedSlot: slotIdx }), false)
                      }
                      className={`px-2 py-1 rounded text-[11px] border flex items-center gap-1 transition ${
                        sel
                          ? 'border-pm-accent bg-pm-accent-soft text-white font-medium'
                          : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-white'
                      }`}
                    >
                      <span>{customMaskUi.names[slotIdx]}</span>
                    </button>
                  );
                })}
              </div>

              {currentSlot && selectedSlot !== null && (
                <div className="rounded-lg bg-pm-surface-1 border border-pm-border p-2.5 space-y-2">
                  {/* Slot Header Controls */}
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    {editingSlotName ? (
                      <div className="flex-1 flex items-center gap-1 min-w-0">
                        <input
                          type="text"
                          value={draftSlotName}
                          autoFocus
                          onChange={(e) => setDraftSlotName(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') {
                              onRenameCustomSlot(selectedSlot, draftSlotName);
                              setEditingSlotName(false);
                            } else if (e.key === 'Escape') {
                              setEditingSlotName(false);
                            }
                          }}
                          onBlur={() => {
                            onRenameCustomSlot(selectedSlot, draftSlotName);
                            setEditingSlotName(false);
                          }}
                          className="flex-1 min-w-0 h-5 px-1.5 rounded bg-pm-stage border border-pm-accent text-[11px] text-white outline-none"
                        />
                        <button
                          type="button"
                          onClick={() => {
                            onRenameCustomSlot(selectedSlot, draftSlotName);
                            setEditingSlotName(false);
                          }}
                          className="text-pm-accent"
                          title="保存名称"
                        >
                          <Check className="w-3 h-3" />
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onDoubleClick={() => {
                          setDraftSlotName(customMaskUi.names[selectedSlot]);
                          setEditingSlotName(true);
                        }}
                        className="flex items-center gap-1 font-medium text-white truncate hover:text-pm-accent"
                        title="双击重命名"
                      >
                        <span className="truncate">{customMaskUi.names[selectedSlot]}</span>
                        <Pencil className="w-2.5 h-2.5 text-pm-text-3 shrink-0" />
                      </button>
                    )}
                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => onDuplicateCustomSlot(selectedSlot, false)}
                        className="text-pm-text-2 hover:text-white"
                        title="复制蒙版图层"
                      >
                        <Copy className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          onUpdateCustomMaskUi((p) => {
                            const nextSlots = [...p.document.slots] as typeof p.document.slots;
                            nextSlots[selectedSlot] = {
                              ...nextSlots[selectedSlot],
                              visible: !nextSlots[selectedSlot].visible,
                            };
                            return { ...p, document: { ...p.document, slots: nextSlots } };
                          }, true)
                        }
                        className="text-pm-text-2 hover:text-white"
                        title={currentSlot.visible ? '隐藏蒙版' : '显示蒙版'}
                      >
                        {currentSlot.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteCustomSlot(selectedSlot)}
                        className="text-pm-text-3 hover:text-pm-accent"
                        title="删除该蒙版"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  <EditorSwitch
                    label="反相蒙版"
                    checked={currentSlot.invert}
                    onChange={(v) =>
                      onUpdateCustomMaskUi((p) => {
                        const nextSlots = [...p.document.slots] as typeof p.document.slots;
                        nextSlots[selectedSlot] = { ...nextSlots[selectedSlot], invert: v };
                        return { ...p, document: { ...p.document, slots: nextSlots } };
                      }, true)
                    }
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
                        (p) => {
                          const nextSlots = [...p.document.slots] as typeof p.document.slots;
                          nextSlots[selectedSlot] = { ...nextSlots[selectedSlot], amount: v / 100 };
                          return { ...p, document: { ...p.document, slots: nextSlots } };
                        },
                        true,
                        commit
                          ? { sync: true, historyLabel: '调整蒙版不透明度', mergeField: 'customMaskAmount' }
                          : false,
                      )
                    }
                  />

                  {/* Operation mode: Add / Subtract / Intersect */}
                  <div className="grid grid-cols-3 gap-1 pt-0.5">
                    {(
                      [
                        { op: 'add', label: '+ 添加' },
                        { op: 'subtract', label: '- 减去' },
                        { op: 'intersect', label: '∩ 交集' },
                      ] as ReadonlyArray<{ op: CustomMaskOperation; label: string }>
                    ).map((item) => (
                      <button
                        key={item.op}
                        type="button"
                        onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, operation: item.op }), false)}
                        className={`py-1 rounded text-[10px] border transition ${
                          customMaskUi.operation === item.op
                            ? 'border-pm-accent bg-pm-accent-soft text-white'
                            : 'border-pm-border bg-pm-surface-2 text-pm-text-3'
                        }`}
                      >
                        {item.label}
                      </button>
                    ))}
                  </div>

                  {/* Tool Picker */}
                  <div className="grid grid-cols-3 gap-1">
                    {TOOL_ITEMS.map((t) => {
                      const armed = customMaskUi.armedTool === t.id;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() =>
                            onUpdateCustomMaskUi(
                              (p) => ({ ...p, armedTool: armed ? 'none' : t.id }),
                              false,
                            )
                          }
                          className={`py-1 rounded text-[10px] border flex items-center justify-center gap-1 transition ${
                            armed
                              ? 'border-pm-accent bg-pm-accent text-white font-medium'
                              : 'border-pm-border bg-pm-surface-2 text-pm-text-2 hover:text-white'
                          }`}
                        >
                          {t.icon}
                          <span>{t.label}</span>
                        </button>
                      );
                    })}
                  </div>

                  {/* Armed Tool Parameters */}
                  {customMaskUi.armedTool === 'brush' && (
                    <div className="pt-1 border-t border-pm-border space-y-0.5">
                      <ResetSlider
                        label="画笔大小"
                        value={Math.round(customMaskUi.brushRadius * 1000)}
                        min={5}
                        max={150}
                        step={1}
                        defaultValue={40}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, brushRadius: v / 1000 }), false)}
                      />
                      <ResetSlider
                        label="羽化"
                        value={Math.round(customMaskUi.feather * 100)}
                        min={0}
                        max={100}
                        step={1}
                        defaultValue={50}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, feather: v / 100 }), false)}
                      />
                      <ResetSlider
                        label="密度"
                        value={Math.round(customMaskUi.density * 100)}
                        min={1}
                        max={100}
                        step={1}
                        defaultValue={100}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, density: v / 100 }), false)}
                      />
                      <div className="text-[10px] text-pm-text-muted">在左侧照片画布上涂抹以添加画笔区域</div>
                    </div>
                  )}

                  {(customMaskUi.armedTool === 'linear' || customMaskUi.armedTool === 'radial') && (
                    <div className="pt-1 border-t border-pm-border space-y-0.5">
                      <ResetSlider
                        label="羽化"
                        value={Math.round(customMaskUi.feather * 100)}
                        min={0}
                        max={100}
                        step={1}
                        defaultValue={50}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, feather: v / 100 }), false)}
                      />
                      <ResetSlider
                        label="密度"
                        value={Math.round(customMaskUi.density * 100)}
                        min={1}
                        max={100}
                        step={1}
                        defaultValue={100}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, density: v / 100 }), false)}
                      />
                      <div className="text-[10px] text-pm-text-muted">
                        {customMaskUi.armedTool === 'linear'
                          ? '在左侧照片上按住拖拽绘制线性渐变'
                          : '在左侧照片上按住拖拽绘制椭圆径向蒙版'}
                      </div>
                    </div>
                  )}

                  {customMaskUi.armedTool === 'luminance-range' && (
                    <div className="pt-1 border-t border-pm-border space-y-1">
                      <ResetSlider
                        label="亮度下限"
                        value={Math.round(customMaskUi.lumLower * 100)}
                        min={0}
                        max={100}
                        step={1}
                        defaultValue={0}
                        unit="%"
                        onChange={(v) =>
                          onUpdateCustomMaskUi((p) => ({
                            ...p,
                            lumLower: Math.min(p.lumUpper, v / 100),
                          }), false)
                        }
                      />
                      <ResetSlider
                        label="亮度上限"
                        value={Math.round(customMaskUi.lumUpper * 100)}
                        min={0}
                        max={100}
                        step={1}
                        defaultValue={35}
                        unit="%"
                        onChange={(v) =>
                          onUpdateCustomMaskUi((p) => ({
                            ...p,
                            lumUpper: Math.max(p.lumLower, v / 100),
                          }), false)
                        }
                      />
                      <ResetSlider
                        label="羽化"
                        value={Math.round(customMaskUi.feather * 100)}
                        min={0}
                        max={100}
                        step={1}
                        defaultValue={50}
                        onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, feather: v / 100 }), false)}
                      />
                      <div className="text-[10px] text-pm-accent">
                        点击左侧照片吸取目标亮度范围，或滑块微调后添加
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          onCommitDirectGeometry(selectedSlot, {
                            kind: 'luminance-range',
                            lower: customMaskUi.lumLower,
                            upper: customMaskUi.lumUpper,
                            feather: customMaskUi.feather,
                            density: customMaskUi.density,
                          })
                        }
                        className="w-full py-1.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-[11px] font-medium"
                      >
                        添加到当前蒙版
                      </button>
                    </div>
                  )}

                  {customMaskUi.armedTool === 'color-range' && (() => {
                    const latestColorComp = [...currentSlot.components]
                      .reverse()
                      .find((c) => c.geometry.kind === 'color-range');
                    const swatchRgb =
                      customMaskUi.pickedRgb ??
                      (latestColorComp?.geometry.kind === 'color-range'
                        ? latestColorComp.geometry.rgb
                        : null);
                    return (
                      <div className="pt-1 border-t border-pm-border space-y-1">
                        {swatchRgb && (
                          <div className="flex items-center justify-between text-[10px] text-pm-text-2 px-1 py-0.5 rounded bg-pm-surface-2 border border-pm-border">
                            <span>已取样目标色</span>
                            <div className="flex items-center gap-1.5">
                              <span
                                className="inline-block w-5 h-3.5 rounded border border-white/40"
                                style={{ backgroundColor: linearRgbToCss(swatchRgb) }}
                              />
                              <span className="tabular-nums text-[9px] text-pm-text-muted">
                                {swatchRgb.map((c) => c.toFixed(2)).join(', ')}
                              </span>
                            </div>
                          </div>
                        )}
                        <ResetSlider
                          label="颜色容差"
                          value={Math.round(customMaskUi.colorTolerance * 100)}
                          min={1}
                          max={100}
                          step={1}
                          defaultValue={25}
                          onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, colorTolerance: v / 100 }), false)}
                        />
                        <ResetSlider
                          label="羽化"
                          value={Math.round(customMaskUi.feather * 100)}
                          min={0}
                          max={100}
                          step={1}
                          defaultValue={50}
                          onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, feather: v / 100 }), false)}
                        />
                        <div className="text-[10px] text-pm-accent">点击左侧照片画布吸取线性目标颜色范围</div>
                      </div>
                    );
                  })()}

                  {customMaskUi.armedTool === 'semantic' && (
                    <div className="pt-1 border-t border-pm-border space-y-1.5">
                      <div className="grid grid-cols-2 gap-1.5">
                        <select
                          value={semanticAddPerson}
                          onChange={(e) => setSemanticAddPerson(Number.parseInt(e.target.value, 10))}
                          className="h-7 bg-pm-surface-2 border border-pm-border rounded px-1.5 text-[11px] text-white outline-none"
                        >
                          <option value={0}>所有人</option>
                          <option value={1}>背景</option>
                          <option value={2}>人物 1</option>
                          <option value={3}>人物 2</option>
                          <option value={4}>人物 3</option>
                          <option value={5}>人物 4</option>
                        </select>
                        <select
                          value={semanticAddPerson === 1 ? 11 : semanticAddPart}
                          disabled={semanticAddPerson === 1}
                          onChange={(e) => setSemanticAddPart(Number.parseInt(e.target.value, 10))}
                          title={semanticAddPerson === 1 ? '背景选区默认覆盖整张背景区域' : undefined}
                          className="h-7 bg-pm-surface-2 border border-pm-border rounded px-1.5 text-[11px] text-white outline-none disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {semanticAddPerson === 1 ? (
                            <option value={11}>整体背景</option>
                          ) : (
                            EDITOR_ALL_PEOPLE_SEMANTICS.map((s) => (
                              <option key={s.semantic} value={s.semantic}>
                                {s.label}
                              </option>
                            ))
                          )}
                        </select>
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          onCommitDirectGeometry(selectedSlot, {
                            kind: 'semantic',
                            mask: semanticAddPerson,
                            semantic: semanticAddPerson === 1 ? 11 : semanticAddPart,
                          })
                        }
                        className="w-full py-1.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-[11px] font-medium"
                      >
                        叠加 AI 语义组件
                      </button>
                    </div>
                  )}

                  {/* Component Stack */}
                  {currentSlot.components.length > 0 && (
                    <div className="pt-1.5 border-t border-pm-border space-y-1">
                      <div className="text-[10px] text-pm-text-muted">已包含蒙版组件</div>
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
                                onClick={() =>
                                  onUpdateCustomComponent(
                                    selectedSlot,
                                    idx,
                                    (c) =>
                                      c.geometry.kind === 'linear'
                                        ? {
                                            ...c,
                                            geometry: {
                                              ...c.geometry,
                                              start: c.geometry.end,
                                              end: c.geometry.start,
                                            },
                                          }
                                        : c,
                                    true,
                                  )
                                }
                                className="text-pm-text-muted hover:text-white"
                                title="反转渐变方向"
                              >
                                <ArrowLeftRight className="w-3 h-3" />
                              </button>
                            )}
                            <button
                              type="button"
                              onClick={() => onDeleteCustomComponent(selectedSlot, idx)}
                              className="text-pm-text-muted hover:text-pm-accent"
                              title="移除组件"
                            >
                              <Minus className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Quick Added Masks Bar (shows AI + Custom masks auto-added by clicking parts) */}
      {(activeAiRecords.length > 0 || activeCustomSlots.length > 0) && (
        <div className="pt-2 border-t border-pm-border space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-pm-text-3">
            <span>已添加蒙版 ({activeAiRecords.length + activeCustomSlots.length})</span>
            <button
              type="button"
              onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: true }), false)}
              className="text-pm-text-2 hover:text-white flex items-center gap-1"
            >
              <Layers className="w-3 h-3" />
              <span>管理列表</span>
            </button>
          </div>
          <div className="flex flex-wrap gap-1">
            {activeAiRecords.map((rec) => {
              const sel = record === rec;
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
                  key={`chip-ai-${rec}`}
                  onMouseEnter={() => onPreviewAiMaskOverlay(hoverTarget)}
                  onMouseLeave={() => onPreviewAiMaskOverlay(null)}
                  className={`flex items-center rounded border text-[10px] ${
                    sel
                      ? 'border-pm-accent bg-pm-accent-soft text-white'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-white'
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
                    }}
                    className="px-2 py-0.5 truncate max-w-[130px]"
                  >
                    {describeRecordName(rec)}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      onPreviewAiMaskOverlay(null);
                      onResetRecord(rec);
                    }}
                    title="移除该蒙版"
                    className="pr-1.5 pl-0.5 text-pm-text-muted hover:text-pm-accent"
                  >
                    <Minus className="w-2.5 h-2.5" />
                  </button>
                </div>
              );
            })}
            {activeCustomSlots.map((slotIdx) => {
              const sel = record === 102 + slotIdx;
              return (
                <div
                  key={`chip-custom-${slotIdx}`}
                  onMouseEnter={() => onPreviewCustomMaskOverlay(slotIdx)}
                  onMouseLeave={() => onPreviewCustomMaskOverlay(null)}
                  className={`flex items-center rounded border text-[10px] ${
                    sel
                      ? 'border-pm-accent bg-pm-accent-soft text-white'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-white'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateCustomMaskUi(
                        (p) => ({ ...p, areaScope: 'custom', selectedSlot: slotIdx }),
                        false,
                      )
                    }
                    className="px-2 py-0.5 truncate max-w-[110px]"
                  >
                    {customMaskUi.names[slotIdx]}
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeleteCustomSlot(slotIdx)}
                    title="删除自定义蒙版"
                    className="pr-1.5 pl-0.5 text-pm-text-muted hover:text-pm-accent"
                  >
                    <Minus className="w-2.5 h-2.5" />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {record !== null && activeValues && (
        <LocalMaskAdjustPanel
          record={record}
          ltMask={ltMask}
          ltSemantic={ltSemantic}
          params={params}
          activeValues={activeValues}
          localCurves={localCurves}
          originalHist={originalHist}
          onLocalFieldChange={onLocalFieldChange}
          onLocalHslChange={onLocalHslChange}
          onLocalCurveChange={onLocalCurveChange}
          onResetRecord={onResetRecord}
        />
      )}

      {/* Quick Layer button at bottom if user wants list */}
      <div className="pt-1 flex justify-end">
        <button
          type="button"
          onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: true }), false)}
          className="text-[10px] text-pm-text-3 hover:text-white flex items-center gap-1"
        >
          <Layers className="w-3 h-3" />
          <span>打开蒙板列表</span>
        </button>
      </div>
    </div>
  );
};
