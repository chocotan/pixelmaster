import React, { useState } from 'react';
import {
  ArrowLeft,
  Brush,
  Circle,
  Eye,
  EyeOff,
  Layers,
  Minus,
  MoreHorizontal,
  Pipette,
  Plus,
  RotateCcw,
  Sliders,
  Sparkles,
  SquareSplitHorizontal,
  Trash2,
  Users,
  User,
} from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary, CurveBank } from '../../types/editor';
import { defaultCurves, LOCAL_CONTROLS } from '../../schema/controls';
import {
  type CustomMaskGeometry,
  type CustomMaskOperation,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  describeComponent,
  describeRecordName,
  listActiveAiMaskRecords,
  LOCAL_FIELD_KEYS,
  readRecordHslRows,
  readRecordValues,
  resolveActiveLocalRecord,
  TURING_ALL_PEOPLE_SEMANTICS,
  TURING_OTHER_TARGETS,
  TURING_SINGLE_FACE_SEMANTICS,
  writeRecordHslRows,
} from '../../state/customMasks';
import { CurveEditor } from '../CurveEditor';
import { HslGrid } from '../HslGrid';
import { ResetSlider, TuringSwitch } from '../ResetSlider';
import { AccordionSection } from './InspectorCommon';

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
  onUpdateCustomMaskUi: (updater: (prev: CustomMaskUiState) => CustomMaskUiState, applyToEngine?: boolean) => void;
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
  onCommitDirectGeometry,
  onLocalCurveChange,
  onToggleOverlay,
}) => {
  const [deleteMenuOpen, setDeleteMenuOpen] = useState(false);
  const [semanticAddPerson, setSemanticAddPerson] = useState(0);
  const [localOpen, setLocalOpen] = useState<Record<string, boolean>>({
    color: true,
    tone: true,
    curves: false,
    hsl: false,
  });
  const toggleLocalSection = (key: string) =>
    setLocalOpen((prev) => ({ ...prev, [key]: !prev[key] }));
  const [semanticAddPart, setSemanticAddPart] = useState(3);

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
    customMaskUi.personSlot === 0 ? TURING_ALL_PEOPLE_SEMANTICS : TURING_SINGLE_FACE_SEMANTICS;

  // Turing `Adjust_Area_Layers` View
  if (customMaskUi.layersViewOpen) {
    return (
      <div className="p-3 space-y-2.5">
        <div className="flex items-center justify-between pb-1.5 border-b border-[#25252A]">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false }), false)}
              title="返回局部调色"
              className="w-6 h-6 rounded hover:bg-[#25252B] text-[#D8D8E0] flex items-center justify-center"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
            </button>
            <span className="text-xs font-semibold text-white">蒙板列表</span>
          </div>

          <div className="relative">
            <button
              type="button"
              onClick={() => setDeleteMenuOpen((v) => !v)}
              className="w-6 h-6 rounded hover:bg-[#25252B] text-[#9A9AA6] hover:text-white flex items-center justify-center"
              title="蒙版菜单"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
            {deleteMenuOpen && (
              <div
                className="absolute right-0 top-7 w-32 rounded-lg bg-[#222226] border border-[#32323A] shadow-2xl py-1 z-50 text-[11px]"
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
                  className="w-full px-3 py-1.5 text-left text-[#E4E4EA] hover:bg-[#2D2D35] disabled:opacity-40"
                >
                  删除当前蒙板
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onDeleteAllMasks();
                    setDeleteMenuOpen(false);
                  }}
                  className="w-full px-3 py-1.5 text-left text-[#EE2B5B] hover:bg-[#2D2D35]"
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
            className="w-full px-2.5 py-2 rounded-md bg-[#141416] hover:bg-[#202026] border border-[#26262C] flex items-center justify-between text-xs text-[#E4E4EA]"
          >
            <span>全图</span>
            <span className="text-[10px] text-[#7E7E8A]">基础图层</span>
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
                    ? 'border-[#EE2B5B] bg-[#26181E] text-white'
                    : 'border-[#26262C] bg-[#141416] hover:bg-[#1E1E24] text-[#D8D8E0]'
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
                  <span className="px-1 py-px text-[9px] rounded border border-[#4E3C22] text-[#E5A93B] bg-[#241E14]">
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
                  className="text-[#7E7E8A] hover:text-[#EE2B5B] p-0.5"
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
                    ? 'border-[#EE2B5B] bg-[#26181E] text-white'
                    : 'border-[#26262C] bg-[#141416] hover:bg-[#1E1E24] text-[#D8D8E0]'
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
                  <span className="px-1 py-px text-[9px] rounded border border-[#3E3E48] text-[#9A9AA6]">
                    自定义
                  </span>
                  <span className="truncate">{customMaskUi.names[slotIdx]}</span>
                  <span className="text-[10px] text-[#7E7E8A]">({slot.components.length})</span>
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
                  className="text-[#9A9AA6] hover:text-white p-0.5"
                >
                  {slot.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5 text-[#555560]" />}
                </button>
                <button
                  type="button"
                  onClick={() => onDeleteCustomSlot(slotIdx)}
                  title="删除自定义蒙版"
                  className="text-[#7E7E8A] hover:text-[#EE2B5B] p-0.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })}

          {activeAiRecords.length === 0 && activeCustomSlots.length === 0 && (
            <div className="py-6 text-center text-[11px] text-[#6E6E78]">
              暂无已激活的局部蒙版图层
            </div>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="p-3 space-y-3">
      {/* Contain_Mode: 主体 | 其他 | 自定义 */}
      <div className="grid grid-cols-3 gap-1 bg-[#121214] p-0.5 rounded border border-[#26262C]">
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
                ? 'bg-[#2C2C33] text-white font-medium'
                : 'text-[#8C8C96] hover:text-[#D8D8E0]'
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
              <span className="text-[10px] text-[#8E8E98]">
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
                  className="text-[10px] text-[#E5A93B] hover:text-white disabled:opacity-40 shrink-0"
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
                        ? 'border-[#EE2B5B] bg-[#26181E] text-white'
                        : 'border-[#282830] bg-[#141416] text-[#A6A6B2] hover:text-white'
                    }`}
                  >
                    <div
                      className={`w-7 h-7 rounded-full overflow-hidden flex items-center justify-center border ${
                        active ? 'border-[#EE2B5B] bg-[#381A24]' : 'border-[#303038] bg-[#1C1C20]'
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
                <span className="text-[11px] text-[#A6A6B0]">选择部位（悬停预览 / 点击添加蒙版）</span>
                <button
                  type="button"
                  onClick={() => onToggleOverlay(!customMaskUi.overlay)}
                  className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                    customMaskUi.overlay
                      ? 'border-[#EE2B5B] bg-[#2D1820] text-[#EE2B5B]'
                      : 'border-[#2C2C34] bg-[#161618] text-[#8E8E98] hover:text-white'
                  }`}
                >
                  <Eye className="w-2.5 h-2.5" />
                  <span>{customMaskUi.overlay ? '隐藏红膜' : '红膜预览'}</span>
                </button>
              </div>

              <select
                value={customMaskUi.semanticId}
                onChange={(e) => onSelectAiScope(customMaskUi.personSlot, Number.parseInt(e.target.value, 10))}
                className="w-full h-8 bg-[#121214] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2.5 text-xs text-[#ECECEF] outline-none"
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
                          ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                          : isAdded
                            ? 'border-[#663042] bg-[#1E1418] text-[#F2DCE2] hover:border-[#EE2B5B]'
                            : 'border-[#26262C] bg-[#141416] text-[#8E8E98] hover:text-white'
                      }`}
                    >
                      {isAdded && <span className="w-1.5 h-1.5 rounded-full bg-[#EE2B5B] shrink-0" />}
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
            <span className="text-[11px] text-[#A6A6B0]">选择区域（点击自动添加蒙版）</span>
            <button
              type="button"
              onClick={() => onToggleOverlay(!customMaskUi.overlay)}
              className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                customMaskUi.overlay
                  ? 'border-[#EE2B5B] bg-[#2D1820] text-[#EE2B5B]'
                  : 'border-[#2C2C34] bg-[#161618] text-[#8E8E98] hover:text-white'
              }`}
            >
              <Eye className="w-2.5 h-2.5" />
              <span>{customMaskUi.overlay ? '隐藏红膜' : '红膜预览'}</span>
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {TURING_OTHER_TARGETS.map((item) => (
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
                    ? 'border-[#EE2B5B] bg-[#26181E] text-white font-medium'
                    : 'border-[#26262C] bg-[#141416] text-[#A6A6B2] hover:text-white'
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
            <span className="text-[11px] text-[#A6A6B0]">自定义 ({activeCustomSlots.length}/8)</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onToggleOverlay(!customMaskUi.overlay)}
                className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 ${
                  customMaskUi.overlay
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-[#EE2B5B]'
                    : 'border-[#2C2C34] bg-[#161618] text-[#8E8E98]'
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
                className="h-6 px-2 rounded bg-[#222226] hover:bg-[#2C2C33] disabled:opacity-40 border border-[#303038] text-[10px] text-white flex items-center gap-1"
              >
                <Plus className="w-3 h-3 text-[#EE2B5B]" />
                <span>新建</span>
              </button>
            </div>
          </div>

          {activeCustomSlots.length === 0 ? (
            <div className="rounded-lg border border-dashed border-[#30303A] bg-[#141416] p-4 flex flex-col items-center gap-2.5 text-center">
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => onCreateCustomSlot('brush')}
                className="px-3.5 py-2 rounded-md bg-[#232328] hover:bg-[#2D2D35] disabled:opacity-40 border border-[#34343E] text-xs text-white flex items-center gap-1.5 transition"
              >
                <Plus className="w-3.5 h-3.5 text-[#EE2B5B]" />
                <span>创建自定义蒙版</span>
              </button>
              <div className="grid grid-cols-3 gap-1 w-full">
                {TOOL_ITEMS.map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    disabled={!hasPhoto}
                    onClick={() => onCreateCustomSlot(t.id)}
                    className="py-1.5 px-1 rounded bg-[#1A1A1D] hover:bg-[#24242A] disabled:opacity-40 border border-[#282830] text-[10px] text-[#B4B4C0] hover:text-white flex items-center justify-center gap-1"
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
                          ? 'border-[#EE2B5B] bg-[#2D1820] text-white font-medium'
                          : 'border-[#282830] bg-[#141416] text-[#9A9AA6] hover:text-white'
                      }`}
                    >
                      <span>{customMaskUi.names[slotIdx]}</span>
                    </button>
                  );
                })}
              </div>

              {currentSlot && selectedSlot !== null && (
                <div className="rounded-lg bg-[#141416] border border-[#26262C] p-2.5 space-y-2">
                  {/* Slot Header Controls */}
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-white">{customMaskUi.names[selectedSlot]}</span>
                    <div className="flex items-center gap-2">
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
                        className="text-[#A6A6B2] hover:text-white"
                        title={currentSlot.visible ? '隐藏蒙版' : '显示蒙版'}
                      >
                        {currentSlot.visible ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteCustomSlot(selectedSlot)}
                        className="text-[#8E8E98] hover:text-[#EE2B5B]"
                        title="删除该蒙版"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  <TuringSwitch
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
                      onUpdateCustomMaskUi((p) => {
                        const nextSlots = [...p.document.slots] as typeof p.document.slots;
                        nextSlots[selectedSlot] = { ...nextSlots[selectedSlot], amount: v / 100 };
                        return { ...p, document: { ...p.document, slots: nextSlots } };
                      }, commit)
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
                            ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                            : 'border-[#282830] bg-[#1A1A1D] text-[#8E8E98]'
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
                              ? 'border-[#EE2B5B] bg-[#EE2B5B] text-white font-medium'
                              : 'border-[#282830] bg-[#1A1A1D] text-[#C4C4CE] hover:text-white'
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
                    <div className="pt-1 border-t border-[#24242A] space-y-0.5">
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
                      <div className="text-[10px] text-[#7E7E8A]">在左侧照片画布上涂抹以添加画笔区域</div>
                    </div>
                  )}

                  {(customMaskUi.armedTool === 'linear' || customMaskUi.armedTool === 'radial') && (
                    <div className="pt-1 border-t border-[#24242A] space-y-0.5">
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
                      <div className="text-[10px] text-[#7E7E8A]">
                        {customMaskUi.armedTool === 'linear'
                          ? '在左侧照片上按住拖拽绘制线性渐变'
                          : '在左侧照片上按住拖拽绘制椭圆径向蒙版'}
                      </div>
                    </div>
                  )}

                  {customMaskUi.armedTool === 'luminance-range' && (
                    <div className="pt-1 border-t border-[#24242A] space-y-1">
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
                        className="w-full py-1.5 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-[11px] font-medium"
                      >
                        添加到当前蒙版
                      </button>
                    </div>
                  )}

                  {customMaskUi.armedTool === 'color-range' && (
                    <div className="pt-1 border-t border-[#24242A] space-y-0.5">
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
                      <div className="text-[10px] text-[#EE2B5B]">点击左侧照片画布直接吸取目标颜色范围</div>
                    </div>
                  )}

                  {customMaskUi.armedTool === 'semantic' && (
                    <div className="pt-1 border-t border-[#24242A] space-y-1.5">
                      <div className="grid grid-cols-2 gap-1.5">
                        <select
                          value={semanticAddPerson}
                          onChange={(e) => setSemanticAddPerson(Number.parseInt(e.target.value, 10))}
                          className="h-7 bg-[#1A1A1D] border border-[#2C2C34] rounded px-1.5 text-[11px] text-white outline-none"
                        >
                          <option value={0}>所有人</option>
                          <option value={1}>背景</option>
                          <option value={2}>人物 1</option>
                          <option value={3}>人物 2</option>
                          <option value={4}>人物 3</option>
                          <option value={5}>人物 4</option>
                        </select>
                        <select
                          value={semanticAddPart}
                          onChange={(e) => setSemanticAddPart(Number.parseInt(e.target.value, 10))}
                          className="h-7 bg-[#1A1A1D] border border-[#2C2C34] rounded px-1.5 text-[11px] text-white outline-none"
                        >
                          {TURING_ALL_PEOPLE_SEMANTICS.map((s) => (
                            <option key={s.semantic} value={s.semantic}>
                              {s.label}
                            </option>
                          ))}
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
                        className="w-full py-1.5 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-[11px] font-medium"
                      >
                        叠加 AI 语义组件
                      </button>
                    </div>
                  )}

                  {/* Component Stack */}
                  {currentSlot.components.length > 0 && (
                    <div className="pt-1.5 border-t border-[#24242A] space-y-1">
                      <div className="text-[10px] text-[#7E7E8A]">已包含蒙版组件</div>
                      {currentSlot.components.map((comp, idx) => (
                        <div
                          key={idx}
                          className="flex items-center justify-between px-2 py-1 rounded bg-[#1A1A1E] border border-[#282830] text-[10px] text-[#D2D2DA]"
                        >
                          <span className="truncate">{describeComponent(comp)}</span>
                          <button
                            type="button"
                            onClick={() => onDeleteCustomComponent(selectedSlot, idx)}
                            className="text-[#7E7E8A] hover:text-[#EE2B5B] ml-1 shrink-0"
                            title="移除组件"
                          >
                            <Minus className="w-3 h-3" />
                          </button>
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
        <div className="pt-2 border-t border-[#25252A] space-y-1.5">
          <div className="flex items-center justify-between text-[10px] text-[#8E8E98]">
            <span>已添加蒙版 ({activeAiRecords.length + activeCustomSlots.length})</span>
            <button
              type="button"
              onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: true }), false)}
              className="text-[#B4B4C0] hover:text-white flex items-center gap-1"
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
                      ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                      : 'border-[#2C2C34] bg-[#141416] text-[#B8B8C2] hover:text-white'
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
                    className="pr-1.5 pl-0.5 text-[#7E7E8A] hover:text-[#EE2B5B]"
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
                  className={`flex items-center rounded border text-[10px] ${
                    sel
                      ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                      : 'border-[#2C2C34] bg-[#141416] text-[#B8B8C2] hover:text-white'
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
                    className="pr-1.5 pl-0.5 text-[#7E7E8A] hover:text-[#EE2B5B]"
                  >
                    <Minus className="w-2.5 h-2.5" />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Active Record Adjustments: 颜色 | 影调 | 曲线 | HSL */}
      {record !== null && activeValues && (() => {
        const colorIds = new Set(['ltVibrance', 'ltSaturation']);
        const colorControls = LOCAL_CONTROLS.filter((c) => colorIds.has(c.id));
        const toneControls = LOCAL_CONTROLS.filter((c) => !colorIds.has(c.id));
        const hslRows = readRecordHslRows(params, record);

        const renderControlRow = (ctrl: (typeof LOCAL_CONTROLS)[number]) => {
          const key = ctrl.id as (typeof LOCAL_FIELD_KEYS)[number];
          return (
            <ResetSlider
              key={ctrl.id}
              label={ctrl.label}
              value={activeValues[key] ?? ctrl.defaultValue}
              min={ctrl.min}
              max={ctrl.max}
              step={ctrl.step}
              defaultValue={ctrl.defaultValue}
              unit={ctrl.unit}
              onChange={(val, commit) =>
                onLocalFieldChange(record, key, val, commit, ltMask, ltSemantic)
              }
            />
          );
        };

        return (
          <div className="pt-2 border-t border-[#25252A] -mx-3">
            <div className="flex items-center justify-between px-3 pb-2 border-b border-[#25252A]">
              <span className="text-[11px] font-medium text-[#E4E4EA] truncate">
                局部调节 · {describeRecordName(record)}
              </span>
              <button
                type="button"
                onClick={() => onResetRecord(record)}
                title="重置当前蒙版局部参数"
                className="text-[#7E7E8A] hover:text-[#EE2B5B] p-0.5 flex items-center gap-1 text-[10px]"
              >
                <RotateCcw className="w-3 h-3" />
                <span>重置</span>
              </button>
            </div>

            <AccordionSection
              title="颜色"
              open={localOpen.color}
              onToggle={() => toggleLocalSection('color')}
              onReset={() => {
                for (const ctrl of colorControls) {
                  onLocalFieldChange(
                    record,
                    ctrl.id as (typeof LOCAL_FIELD_KEYS)[number],
                    ctrl.defaultValue,
                    true,
                    ltMask,
                    ltSemantic,
                  );
                }
              }}
            >
              {colorControls.map(renderControlRow)}
            </AccordionSection>

            <AccordionSection
              title="影调"
              open={localOpen.tone}
              onToggle={() => toggleLocalSection('tone')}
              onReset={() => {
                for (const ctrl of toneControls) {
                  onLocalFieldChange(
                    record,
                    ctrl.id as (typeof LOCAL_FIELD_KEYS)[number],
                    ctrl.defaultValue,
                    true,
                    ltMask,
                    ltSemantic,
                  );
                }
              }}
            >
              {toneControls.map(renderControlRow)}
            </AccordionSection>

            <AccordionSection
              title="曲线"
              open={localOpen.curves}
              onToggle={() => toggleLocalSection('curves')}
              onReset={() => onLocalCurveChange(record, defaultCurves(), true)}
            >
              <CurveEditor
                curves={localCurves[String(record)] ?? defaultCurves()}
                histR={originalHist?.histR}
                histG={originalHist?.histG}
                histB={originalHist?.histB}
                histLuma={originalHist?.histLuma}
                onChange={(nextBank, commit) => onLocalCurveChange(record, nextBank, commit)}
              />
            </AccordionSection>

            <AccordionSection
              title="HSL"
              open={localOpen.hsl}
              onToggle={() => toggleLocalSection('hsl')}
              onReset={() => {
                const zeroRows = Array.from({ length: 8 }, () => [0, 0, 0]);
                onLocalHslChange(record, writeRecordHslRows(params, record, zeroRows), true);
              }}
            >
              <HslGrid
                hslRows={hslRows}
                onHslChange={(nextRows, commit) =>
                  onLocalHslChange(record, writeRecordHslRows(params, record, nextRows), commit)
                }
              />
            </AccordionSection>
          </div>
        );
      })()}

      {/* Quick Layer button at bottom if user wants list */}
      <div className="pt-1 flex justify-end">
        <button
          type="button"
          onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: true }), false)}
          className="text-[10px] text-[#8E8E98] hover:text-white flex items-center gap-1"
        >
          <Layers className="w-3 h-3" />
          <span>打开蒙板列表</span>
        </button>
      </div>
    </div>
  );
};
