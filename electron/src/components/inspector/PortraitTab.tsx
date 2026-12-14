import { FACE_RESHAPE_TABS } from "../../schema/portrait/shape";
import { PORTRAIT_SECTIONS_TOP } from "../../schema/portrait/skin";
import React, { useEffect, useMemo, useState } from 'react';
import { Search, SlidersHorizontal, Star, Wand2 } from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary } from '../../types/editor';
import { type EditorUiState } from '../../state/editorUiState';
import {
  collectControlDefaults,
  collectSectionDefaults,
  EYELIGHT_PRESETS,
  HAIR_COLOR_PRESETS,
  PORTRAIT_SECTIONS_BOTTOM,
  SKIN_TONE_PRESETS,
  type NumericParamKey,
  type PortraitControlDef,
  type PortraitSectionDef,
} from '../../schema/portraitSchema';
import { applyFacialPreset, FACIAL_PRESETS } from '../../schema/facialPresets';
import { LinkedPairSlider, ResetSlider, EditorSwitch } from '../ResetSlider';
import { AccordionSection, ClearSectionIcon } from './InspectorCommon';
import { BodySupportHint } from './BodySupportHint';
import { selectActivePhoto, useEditorStore } from '../../store/editorStore';

interface PortraitTabProps {
  params: AdjustParams;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  hasPhoto: boolean;
  editorUi: EditorUiState;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onRunAiAnalysis: () => void;
}

const SubGroupLabel: React.FC<{ title: string; first?: boolean }> = ({ title, first }) => (
  <div
    className={`text-[10px] font-medium tracking-wide text-pm-text-3 flex items-center gap-1.5 ${
      first ? 'pt-0.5 pb-1' : 'pt-2.5 pb-1 mt-1 border-t border-pm-border'
    }`}
  >
    <span className="w-1 h-2.5 rounded-full bg-pm-accent/75" />
    <span>{title}</span>
  </div>
);

const SectionBadge: React.FC<{ count: number }> = ({ count }) =>
  count > 0 ? (
    <span className="px-1.5 py-0.2 rounded-full bg-pm-accent/20 text-[#FF85A5] text-[9px] font-mono">
      {count}
    </span>
  ) : null;

function countModified(params: AdjustParams, entries: Array<[NumericParamKey, number]>): number {
  let n = 0;
  for (const [key, def] of entries) {
    if (Math.abs(params[key] - def) > 0.01) n += 1;
  }
  return n;
}

function resetPatch(entries: Array<[NumericParamKey, number]>): Partial<AdjustParams> {
  const patch: Partial<Record<NumericParamKey, number>> = {};
  for (const [key, def] of entries) {
    patch[key] = def;
  }
  return patch as Partial<AdjustParams>;
}

const FAVORITES_KEY = 'pixelmaster.portraitFavorites';
const symmetry: PortraitControlDef = {
  kind: 'switch', key: 'symLiquify', label: '对称液化', hint: '自动对称修正左右脸颊与五官比例',
};
const portraitGroups = [
  ...[...PORTRAIT_SECTIONS_TOP, ...PORTRAIT_SECTIONS_BOTTOM].flatMap(section =>
    section.subGroups.map(group => ({
      title: [section.title, group.title].filter(Boolean).join(' · '), parent: section.id, controls: group.controls,
    }))),
  ...FACE_RESHAPE_TABS.map(tab => ({
    title: `面部重塑 · ${tab.label}`, parent: `reshape:${tab.id}`, controls: tab.controls,
  })),
  { title: '面部重塑', parent: 'reshape', controls: [symmetry] },
];

function loadFavorites(): string[] {
  try {
    const keys = JSON.parse(localStorage.getItem(FAVORITES_KEY) ?? '[]');
    return Array.isArray(keys) ? keys.filter(key => typeof key === 'string') : [];
  } catch {
    return [];
  }
}

const FACE_ALL_DEFAULTS: Array<[NumericParamKey, number]> = [
  ...FACE_RESHAPE_TABS.flatMap((t) => collectControlDefaults(t.controls)),
  ['symLiquify', 0],
  ['dianxiaba', 0],
  ['shouxiaba', 0],
  ['noseRoot', 0],
];

export const PortraitTab: React.FC<PortraitTabProps> = React.memo(
  ({
    params,
    aiSummary,
    aiBusy,
    hasPhoto,
    editorUi,
    onUpdateEditorUi,
    onParamsChange,
    onRunAiAnalysis,
  }) => {
    const bodySupport = useEditorStore((state) => state.bodySupport);
    const activePhotoPath = useEditorStore((state) => selectActivePhoto(state)?.path ?? null);
    const [open, setOpen] = useState<Record<string, boolean>>({
      blemish: true,
      skin: true,
      face: false,
      makeup: false,
      eye: false,
      expression: false,
      teeth: false,
      hair: false,
      hand: false,
      body: false,
    });
    const [faceSubTab, setFaceSubTab] = useState<'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow'>(
      'face',
    );
    const [facePresetId, setFacePresetId] = useState<number>(0);
    const [facePresetStrength, setFacePresetStrength] = useState<number>(100);
    const [subExpand, setSubExpand] = useState<Record<string, boolean>>({});
    const [roleFixTip, setRoleFixTip] = useState(false);
    const [query, setQuery] = useState('');
    const [filter, setFilter] = useState<'收藏' | '已调整' | null>(null);
    const [favorites, setFavorites] = useState(loadFavorites);
    const term = query.trim().toLowerCase();
    const filtering = Boolean(term || filter);
    const toggleFavorite = (key: string) => {
      const next = favorites.includes(key) ? favorites.filter(k => k !== key) : [...favorites, key];
      setFavorites(next);
      try { localStorage.setItem(FAVORITES_KEY, JSON.stringify(next)); } catch { /* Keep in this session. */ }
    };
    const matchesChild = (ctrl: PortraitControlDef) => ctrl.children?.some(child =>
      (term && child.label.toLowerCase().includes(term)) ||
      (filter === '已调整' && countModified(params, collectControlDefaults([child])) > 0));
    const results = filtering ? portraitGroups.map(group => ({
      ...group,
      controls: group.controls.filter(ctrl => {
        if (filter === '收藏' && !favorites.includes(ctrl.key)) return false;
        if (filter === '已调整' && !countModified(params, collectControlDefaults([ctrl]))) return false;
        return !term || `${group.title} ${ctrl.label}`.toLowerCase().includes(term) ||
          ctrl.children?.some(child => child.label.toLowerCase().includes(term));
      }),
    })).filter(group => group.controls.length) : [];

    const toggle = (k: string) => setOpen((p) => ({ ...p, [k]: !p[k] }));

    const faceActiveCount = useMemo(
      () => countModified(params, FACE_ALL_DEFAULTS),
      [params],
    );
    useEffect(() => {
      setFacePresetId(0);
      setFacePresetStrength(100);
    }, [activePhotoPath]);
    useEffect(() => {
      if (faceActiveCount === 0 && facePresetId !== 0) {
        setFacePresetId(0);
        setFacePresetStrength(100);
      }
    }, [faceActiveCount, facePresetId]);
    const activeFaceTab = useMemo(
      () => FACE_RESHAPE_TABS.find((t) => t.id === faceSubTab) ?? FACE_RESHAPE_TABS[0],
      [faceSubTab],
    );

    const renderControl = (ctrl: PortraitControlDef, parent: string, child = false): React.ReactNode => {
      const favorite = favorites.includes(ctrl.key);
      return (
        <div key={ctrl.key} data-feature-parent={parent} className={child ? '' : 'relative pl-6 group/control'}>
          {!child && (
            <button type="button" aria-pressed={favorite} aria-label={`收藏${ctrl.label}`}
              title={favorite ? '取消收藏' : '收藏此项'} onClick={() => toggleFavorite(ctrl.key)}
              className={`absolute -left-1 top-0 size-6 grid place-items-center rounded hover:bg-pm-hover ${
                favorite ? 'text-pm-gold' : 'text-pm-text-muted opacity-60 group-hover/control:opacity-100 focus-visible:opacity-100'
              }`}>
              <Star className="size-3.5" fill={favorite ? 'currentColor' : 'none'} />
            </button>
          )}
          {renderControlContent(ctrl)}
        </div>
      );
    };

    const renderControlContent = (ctrl: PortraitControlDef): React.ReactNode => {
      const value = params[ctrl.key];
      const def = ctrl.defaultValue ?? 0;
      const min = ctrl.min ?? 0;
      const max = ctrl.max ?? 100;
      const step = ctrl.step ?? 1;
      const hasChildren = Boolean(ctrl.children && ctrl.children.length > 0 && ctrl.subKey);
      const subOpen = ctrl.subKey ? subExpand[ctrl.subKey] ?? Boolean(matchesChild(ctrl)) : false;

      if (ctrl.kind === 'skinPreset') {
        const selectedId = Math.round(params.skinTonePreset);
        return (
          <div key={ctrl.key} data-feature-key={ctrl.key} data-feature-kind="preset" data-feature-value={selectedId} data-feature-label={ctrl.label} className="py-1 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-pm-text-2">
              <span>{ctrl.label}</span>
              <span className="text-[10px] text-pm-text-3">
                {SKIN_TONE_PRESETS.find((p) => p.id === selectedId)?.label ?? '原色'}
              </span>
            </div>
            <div className="grid grid-cols-3 gap-1">
              {SKIN_TONE_PRESETS.map((preset) => {
                const active = selectedId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() =>
                      onParamsChange(
                        {
                          ...params,
                          skinTonePreset: preset.id,
                          skinTonePresetAmount:
                            preset.id === 0
                              ? 0
                              : params.skinTonePresetAmount > 0
                                ? params.skinTonePresetAmount
                                : 50,
                        },
                        true,
                        'skinTonePreset',
                      )
                    }
                    className={`h-6 px-1.5 rounded text-[10px] border flex items-center gap-1 transition ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 border border-white/20"
                      style={{
                        backgroundColor:
                          preset.id === 0 ? 'transparent' : preset.swatch,
                      }}
                    />
                    <span className="truncate">{preset.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        );
      }

      if (ctrl.kind === 'hairColorPreset') {
        const selectedId = Math.round(params.hairColorPreset);
        return (
          <div key={ctrl.key} data-feature-key={ctrl.key} data-feature-kind="preset" data-feature-value={selectedId} data-feature-label={ctrl.label} className="py-1 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-pm-text-2">
              <span>{ctrl.label}</span>
              <span className="text-[10px] text-pm-text-3">
                {HAIR_COLOR_PRESETS.find((p) => p.id === selectedId)?.label ?? '原色'}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {HAIR_COLOR_PRESETS.map((preset) => {
                const active = selectedId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() =>
                      onParamsChange(
                        {
                          ...params,
                          hairColorPreset: preset.id,
                          hairColorAmount:
                            preset.id === 0
                              ? 0
                              : params.hairColorAmount > 0
                                ? params.hairColorAmount
                                : 60,
                        },
                        true,
                        'hairColorPreset',
                      )
                    }
                    className={`h-6 px-1 rounded text-[10px] border flex items-center gap-1 transition ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 border border-white/20"
                      style={{
                        backgroundColor: preset.id === 0 ? 'transparent' : preset.swatch,
                      }}
                    />
                    <span className="truncate">{preset.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        );
      }

      if (ctrl.kind === 'eyelightPreset') {
        const selectedId = Math.round(params.eyelightPreset);
        return (
          <div key={ctrl.key} data-feature-key={ctrl.key} data-feature-kind="preset" data-feature-value={selectedId} data-feature-label={ctrl.label} className="py-1 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-pm-text-2">
              <span>{ctrl.label}</span>
              <span className="text-[10px] text-pm-text-3">
                {EYELIGHT_PRESETS.find((p) => p.id === selectedId)?.label ?? '无'}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {EYELIGHT_PRESETS.map((preset) => {
                const active = selectedId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() =>
                      onParamsChange(
                        {
                          ...params,
                          eyelightPreset: preset.id,
                          eyelightAmount:
                            preset.id === 0
                              ? 0
                              : params.eyelightAmount > 0
                                ? params.eyelightAmount
                                : 65,
                        },
                        true,
                        'eyelightPreset',
                      )
                    }
                    className={`h-6 px-1 rounded text-[10px] border transition truncate ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
            {selectedId > 0 && ctrl.children && (
              <div className="pl-2.5 border-l border-pm-border space-y-0.5">
                {ctrl.children.map((child) => renderControl(child, ctrl.key, true))}
              </div>
            )}
          </div>
        );
      }

      if (ctrl.kind === 'skinPicker') {
        const hex = `#${[params.skinPickerR, params.skinPickerG, params.skinPickerB]
          .map((c) => Math.max(0, Math.min(255, Math.round(c))).toString(16).padStart(2, '0'))
          .join('')}`;
        return (
          <div key={ctrl.key} className="py-1 space-y-1">
            <div className="flex items-center justify-between text-[11px] text-pm-text-2">
              <span>{ctrl.label}</span>
              <label className="flex items-center gap-1.5 cursor-pointer text-[10px] text-pm-text-3">
                <input
                  type="color"
                  value={hex}
                  onChange={(e) => {
                    const v = e.target.value.replace('#', '');
                    const r = parseInt(v.slice(0, 2), 16) || 226;
                    const g = parseInt(v.slice(2, 4), 16) || 184;
                    const b = parseInt(v.slice(4, 6), 16) || 162;
                    onParamsChange(
                      {
                        ...params,
                        skinPickerR: r,
                        skinPickerG: g,
                        skinPickerB: b,
                        skinPickerAmount: params.skinPickerAmount > 0 ? params.skinPickerAmount : 50,
                      },
                      true,
                      'skinPicker',
                    );
                  }}
                  className="w-5 h-5 rounded border border-pm-border bg-transparent cursor-pointer"
                />
                <span className="font-mono uppercase">{hex}</span>
              </label>
            </div>
            <ResetSlider
              field="skinPickerAmount"
              label="吸管肤色统一"
              isAi
              value={params.skinPickerAmount}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) =>
                onParamsChange({ ...params, skinPickerAmount: v }, c, 'skinPickerAmount')
              }
            />
          </div>
        );
      }

      if (ctrl.kind === 'makeupSwatch' && ctrl.swatches && ctrl.amountKey) {
        const selectedId = Math.round(params[ctrl.key]);
        const amountKey = ctrl.amountKey;
        return (
          <div key={ctrl.key} data-feature-key={ctrl.key} data-feature-kind="preset" data-feature-value={selectedId} data-feature-label={ctrl.label} className="py-1 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] text-pm-text-2">
              <span>{ctrl.label}</span>
              <span className="text-[10px] text-pm-text-3">
                {ctrl.swatches.find((p) => p.id === selectedId)?.label ?? '无'}
              </span>
            </div>
            <div className="grid grid-cols-4 gap-1">
              {ctrl.swatches.map((preset) => {
                const active = selectedId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() =>
                      onParamsChange(
                        {
                          ...params,
                          [ctrl.key]: preset.id,
                          [amountKey]:
                            preset.id === 0
                              ? 0
                              : params[amountKey] > 0
                                ? params[amountKey]
                                : 55,
                        },
                        true,
                        ctrl.key,
                      )
                    }
                    className={`h-6 px-1 rounded text-[10px] border flex items-center gap-1 transition ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0 border border-white/20"
                      style={{
                        backgroundColor: preset.id === 0 ? 'transparent' : preset.swatch,
                      }}
                    />
                    <span className="truncate">{preset.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        );
      }

      if (ctrl.kind === 'switch') {
        return (
          <EditorSwitch
            key={ctrl.key}
            field={ctrl.key}
            label={ctrl.label}
            hint={ctrl.hint}
            checked={value > 0.5}
            onChange={(v) =>
              onParamsChange({ ...params, [ctrl.key]: v ? 100 : 0 }, true, ctrl.key)
            }
          />
        );
      }

      const SliderComp = ctrl.kind === 'linked' ? LinkedPairSlider : ResetSlider;
      return (
        <React.Fragment key={ctrl.key}>
          <SliderComp
            field={ctrl.key}
            label={ctrl.label}
            hint={ctrl.hint}
            isAi={ctrl.isAi}
            value={value}
            min={min}
            max={max}
            step={step}
            defaultValue={def}
            trackColors={ctrl.trackColors}
            hasSubPanel={hasChildren}
            subPanelOpen={subOpen}
            onToggleSubPanel={ctrl.subKey ? () => setSubExpand(p => ({ ...p, [ctrl.subKey!]: !subOpen })) : undefined}
            onChange={(v, c) => onParamsChange({ ...params, [ctrl.key]: v }, c, ctrl.key)}
          />
          <BodySupportHint feature={hasPhoto ? bodySupport?.features.find((feature) => feature.featureKey === ctrl.key) : undefined} />
          {hasChildren && subOpen && (
            <div className="pl-3 border-l border-pm-border">
              {ctrl.children!.map((child) => renderControl(child, ctrl.key, true))}
            </div>
          )}
        </React.Fragment>
      );
    };

    const renderSection = (section: PortraitSectionDef) => {
      const defaults = collectSectionDefaults(section);
      const activeCount = countModified(params, defaults);
      return (
        <AccordionSection
          key={section.id}
          title={section.title}
          open={Boolean(open[section.id])}
          onToggle={() => toggle(section.id)}
          rightSlot={
            <div className="flex items-center gap-1.5">
              <SectionBadge count={activeCount} />
              <ClearSectionIcon
                onClick={() =>
                  onParamsChange({ ...params, ...resetPatch(defaults) }, true, section.resetField)
                }
              />
            </div>
          }
        >
          {section.subGroups.map((group, gIdx) => (
            <React.Fragment key={group.title ?? gIdx}>
              {group.title && <SubGroupLabel title={group.title} first={gIdx === 0} />}
              {group.controls.map((ctrl) => renderControl(ctrl, section.id))}
            </React.Fragment>
          ))}
        </AccordionSection>
      );
    };

    return (
      <div data-acceptance-tab="portrait" className="flex flex-col">
        {/* Header + Role Selector + AI Analysis */}
        <div className="p-3 space-y-2.5 border-b border-pm-border">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-pm-text-1">人像美化</h2>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setRoleFixTip((v) => !v)}
                className="h-6 px-2 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-[10px] text-pm-text-2 flex items-center gap-1"
              >
                <SlidersHorizontal className="w-2.5 h-2.5" />
                <span>人物状态</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto || aiBusy}
                onClick={onRunAiAnalysis}
                className="h-6 px-2 rounded bg-pm-surface-3 hover:bg-pm-accent-soft disabled:opacity-40 border border-pm-accent/70 text-pm-accent text-[10px] font-medium flex items-center gap-1 transition"
              >
                <Wand2 className="w-2.5 h-2.5" />
                <span>{aiBusy ? '分析中...' : aiSummary ? '重新分析' : 'AI 分析'}</span>
              </button>
            </div>
          </div>

          {roleFixTip && (
            <div className="rounded bg-pm-surface-1 border border-pm-border px-2 py-1.5 text-[10px] text-pm-text-3">
              {aiSummary
                ? `当前已识别 ${aiSummary.facesCount} 张人脸、${aiSummary.posesCount} 个人体姿态${aiSummary.fromCache ? '（来自本地缓存）' : ''}。`
                : '提示：点击右上角「AI 分析」可识别画面中的人脸关键点与人体姿态。'}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-1">
            <button
              type="button"
              onClick={() => onParamsChange({ ...params, activeFace: -1 }, true, 'activeFace')}
              className={`px-2 py-1 rounded text-[11px] border transition ${
                Math.round(params.activeFace) < 0
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                  : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              全部人物{aiSummary && aiSummary.facesCount > 0 ? ` (${aiSummary.facesCount})` : ''}
            </button>
            {aiSummary &&
              Array.from({ length: aiSummary.facesCount }).map((_, idx) => {
                const active = Math.round(params.activeFace) === idx;
                return (
                  <button
                    key={idx}
                    type="button"
                    onClick={() =>
                      onParamsChange({ ...params, activeFace: idx }, true, 'activeFace')
                    }
                    className={`px-2 py-1 rounded text-[11px] border transition ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
                    }`}
                  >
                    人物 #{idx + 1}
                  </button>
                );
              })}
          </div>

          <div className="flex items-center justify-between text-[10px] pt-0.5">
            {aiSummary ? (
              <span className="text-pm-success">
                已识别 {aiSummary.facesCount} 人脸 · {aiSummary.posesCount} 姿态
                {aiSummary.fromCache ? ' · 已缓存' : ''}
              </span>
            ) : (
              <span className="text-pm-text-muted">未运行 AI 分析，部分人像功能需先分析</span>
            )}
          </div>
          <div className="flex items-center gap-1 text-[11px]">
            <label className="flex min-w-0 flex-1 items-center gap-1 rounded-md h-7 px-2 border border-pm-border bg-pm-surface-0 focus-within:border-pm-accent">
              <Search className="size-3.5 shrink-0 text-pm-text-3" />
              <input type="search" aria-label="搜索人像功能" placeholder="搜索人像功能" value={query}
                onChange={e => setQuery(e.target.value)} className="w-full min-w-0 bg-transparent outline-none" />
            </label>
            {(['收藏', '已调整'] as const).map(mode => (
              <button key={mode} type="button" aria-pressed={filter === mode}
                onClick={() => setFilter(filter === mode ? null : mode)}
                className="h-7 rounded-md border border-pm-border px-2 text-pm-text-2 hover:bg-pm-hover aria-pressed:bg-pm-accent-soft aria-pressed:border-pm-accent aria-pressed:text-pm-accent">
                {mode}
              </button>
            ))}
          </div>
        </div>

        {filtering ? (
          <div className="px-3 py-2 space-y-1">
            {results.map(({ title, parent, controls }) => (
              <section key={`${parent}:${title}`}>
                <SubGroupLabel title={title} />
                {controls.map(ctrl => renderControl(ctrl, parent))}
              </section>
            ))}
            {!results.length && <p role="status" className="py-5 text-center text-xs text-pm-text-3">
              {term ? '没有匹配的功能' : filter === '收藏' ? '点击功能旁的星标即可收藏' : '当前照片还没有人像调整'}
            </p>}
          </div>
        ) : <>
        {/* 1. 祛除瑕疵 & 2. 皮肤调整 */}
        {PORTRAIT_SECTIONS_TOP.map(renderSection)}

        {/* 3. 面部重塑 (5 分区 Tab) */}
        <AccordionSection
          title="面部重塑"
          open={Boolean(open.face)}
          onToggle={() => toggle('face')}
          rightSlot={
            <div className="flex items-center gap-1.5">
              <SectionBadge count={faceActiveCount} />
              <ClearSectionIcon
                onClick={() => {
                  setFacePresetId(0);
                  setFacePresetStrength(100);
                  onParamsChange({ ...params, ...resetPatch(FACE_ALL_DEFAULTS) }, true, 'reshape');
                }}
              />
            </div>
          }
        >
          <div data-feature-parent="reshape" className="pb-2 mb-1.5 border-b border-pm-border space-y-1.5">
            <div className="flex items-center justify-between text-[10px] text-pm-text-3">
              <span>脸型预设</span>
              <span>{FACIAL_PRESETS.find((p) => p.id === facePresetId)?.label ?? '无'}</span>
            </div>
            <div data-feature-key="facialPreset" data-feature-kind="preset" data-feature-value={facePresetId} data-feature-label="脸型预设" className="grid grid-cols-4 gap-1">
              {FACIAL_PRESETS.map((preset) => {
                const active = facePresetId === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => {
                      const nextStrength = preset.id === 0 ? 100 : facePresetStrength;
                      setFacePresetId(preset.id);
                      if (preset.id === 0) setFacePresetStrength(100);
                      onParamsChange(
                        applyFacialPreset(params, preset.id, nextStrength),
                        true,
                        'facialPreset',
                      );
                    }}
                    className={`h-6 px-1 rounded text-[10px] border transition truncate ${
                      active
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
            {facePresetId > 0 && (
              <ResetSlider
                field="facialPresetStrength"
                label="预设程度"
                value={facePresetStrength}
                min={0}
                max={100}
                step={1}
                defaultValue={100}
                onChange={(v, commit) => {
                  setFacePresetStrength(v);
                  onParamsChange(applyFacialPreset(params, facePresetId, v), commit, 'facialPreset');
                }}
              />
            )}
          </div>

          <div className="grid grid-cols-5 gap-1 pt-0.5 pb-1.5">
            {FACE_RESHAPE_TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                data-acceptance-face-tab={t.id}
                aria-pressed={faceSubTab === t.id}
                onClick={() => setFaceSubTab(t.id)}
                className={`py-1 rounded text-[11px] border transition ${
                  faceSubTab === t.id
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="space-y-0.5">{activeFaceTab.controls.map((ctrl) => renderControl(ctrl, `reshape:${faceSubTab}`))}</div>

          <div className="pt-1.5 mt-1 border-t border-pm-border">
            {renderControl(symmetry, 'reshape')}
          </div>
        </AccordionSection>

        {/* 4. 眼睛增强 · 5. 牙齿与表情 · 6. 头发调整 · 7. 手部美化 · 8. 全身美型 */}
        {PORTRAIT_SECTIONS_BOTTOM.map(renderSection)}
        </>}
      </div>
    );
  },
);
