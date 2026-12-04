import React, { useMemo, useState } from 'react';
import { Link2, SlidersHorizontal, Wand2 } from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary } from '../../types/editor';
import { type RoleCategory, type TuringUiState } from '../../state/turingUiState';
import {
  collectControlDefaults,
  collectSectionDefaults,
  FACE_RESHAPE_TABS,
  PORTRAIT_SECTIONS_BOTTOM,
  PORTRAIT_SECTIONS_TOP,
  type NumericParamKey,
  type PortraitControlDef,
  type PortraitSectionDef,
} from '../../schema/portraitSchema';
import { LinkedPairSlider, ResetSlider, TuringSwitch } from '../ResetSlider';
import { AccordionSection, ClearSectionIcon } from './InspectorCommon';

interface PortraitTabProps {
  params: AdjustParams;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  hasPhoto: boolean;
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onRunAiAnalysis: () => void;
}

const ROLE_BUTTONS: Array<{ id: RoleCategory; label: string }> = [
  { id: 'female', label: '女' },
  { id: 'male', label: '男' },
  { id: 'child', label: '儿童' },
  { id: 'elderFemale', label: '长辈女' },
  { id: 'elderMale', label: '长辈男' },
  { id: 'single', label: '单人' },
  { id: 'all', label: '全选' },
];

const SubGroupLabel: React.FC<{ title: string; first?: boolean }> = ({ title, first }) => (
  <div
    className={`text-[10px] font-medium tracking-wide text-[#8E8E9A] flex items-center gap-1.5 ${
      first ? 'pt-0.5 pb-1' : 'pt-2.5 pb-1 mt-1 border-t border-[#24242B]'
    }`}
  >
    <span className="w-1 h-2.5 rounded-full bg-[#EE2B5B]/75" />
    <span>{title}</span>
  </div>
);

const SectionBadge: React.FC<{ count: number }> = ({ count }) =>
  count > 0 ? (
    <span className="px-1.5 py-0.2 rounded-full bg-[#EE2B5B]/20 text-[#FF85A5] text-[9px] font-mono">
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

const FACE_ALL_DEFAULTS: Array<[NumericParamKey, number]> = [
  ...FACE_RESHAPE_TABS.flatMap((t) => collectControlDefaults(t.controls)),
  ['symLiquify', 0],
];

export const PortraitTab: React.FC<PortraitTabProps> = React.memo(
  ({
    params,
    aiSummary,
    aiBusy,
    hasPhoto,
    turingUi,
    onUpdateTuringUi,
    onParamsChange,
    onRunAiAnalysis,
  }) => {
    const [open, setOpen] = useState<Record<string, boolean>>({
      blemish: true,
      skin: true,
      face: false,
      eye: false,
      teethExpr: false,
      hair: false,
      hand: false,
      body: false,
    });
    const [faceSubTab, setFaceSubTab] = useState<'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow'>(
      'face',
    );
    const [subExpand, setSubExpand] = useState<Record<string, boolean>>({});
    const [roleFixTip, setRoleFixTip] = useState(false);

    const toggle = (k: string) => setOpen((p) => ({ ...p, [k]: !p[k] }));
    const toggleSub = (k: string) => setSubExpand((p) => ({ ...p, [k]: !p[k] }));

    const faceActiveCount = useMemo(
      () => countModified(params, FACE_ALL_DEFAULTS),
      [params],
    );
    const activeFaceTab = useMemo(
      () => FACE_RESHAPE_TABS.find((t) => t.id === faceSubTab) ?? FACE_RESHAPE_TABS[0],
      [faceSubTab],
    );

    const renderControl = (ctrl: PortraitControlDef): React.ReactNode => {
      const value = params[ctrl.key];
      const def = ctrl.defaultValue ?? 0;
      const min = ctrl.min ?? 0;
      const max = ctrl.max ?? 100;
      const step = ctrl.step ?? 1;
      const hasChildren = Boolean(ctrl.children && ctrl.children.length > 0 && ctrl.subKey);
      const subOpen = ctrl.subKey ? Boolean(subExpand[ctrl.subKey]) : false;

      if (ctrl.kind === 'switch') {
        return (
          <TuringSwitch
            key={ctrl.key}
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
            label={ctrl.label}
            isAi={ctrl.isAi}
            value={value}
            min={min}
            max={max}
            step={step}
            defaultValue={def}
            trackColors={ctrl.trackColors}
            hasSubPanel={hasChildren}
            subPanelOpen={subOpen}
            onToggleSubPanel={ctrl.subKey ? () => toggleSub(ctrl.subKey!) : undefined}
            onChange={(v, c) => onParamsChange({ ...params, [ctrl.key]: v }, c, ctrl.key)}
          />
          {hasChildren && subOpen && (
            <div className="pl-3 border-l border-[#2A2A32]">
              {ctrl.children!.map((child) => renderControl(child))}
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
              {group.controls.map((ctrl) => renderControl(ctrl))}
            </React.Fragment>
          ))}
        </AccordionSection>
      );
    };

    return (
      <div className="flex flex-col">
        {/* Header + Role Selector + AI Analysis */}
        <div className="p-3 space-y-2.5 border-b border-[#25252A]">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-xs font-semibold text-[#F2F2F5]">人像美化</h2>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setRoleFixTip((v) => !v)}
                className="h-6 px-2 rounded bg-[#222226] hover:bg-[#2C2C32] border border-[#2E2E36] text-[10px] text-[#B4B4C0] flex items-center gap-1"
              >
                <SlidersHorizontal className="w-2.5 h-2.5" />
                <span>人物状态</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto || aiBusy}
                onClick={onRunAiAnalysis}
                className="h-6 px-2 rounded bg-[#2A1920] hover:bg-[#3A202A] disabled:opacity-40 border border-[#EE2B5B]/70 text-[#EE2B5B] text-[10px] font-medium flex items-center gap-1 transition"
              >
                <Wand2 className="w-2.5 h-2.5" />
                <span>{aiBusy ? '分析中...' : aiSummary ? '重新分析' : 'AI 分析'}</span>
              </button>
            </div>
          </div>

          {roleFixTip && (
            <div className="rounded bg-[#131315] border border-[#282830] px-2 py-1.5 text-[10px] text-[#8E8E98]">
              {aiSummary
                ? `当前已识别 ${aiSummary.facesCount} 张人脸、${aiSummary.posesCount} 个人体姿态${aiSummary.fromCache ? '（来自本地缓存）' : ''}。`
                : '提示：点击右上角「AI 分析」可识别画面中的人脸关键点与人体姿态。'}
            </div>
          )}

          <div className="grid grid-cols-4 gap-1">
            {ROLE_BUTTONS.map((r) => {
              const active = turingUi.roleCategory === r.id;
              return (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => onUpdateTuringUi({ roleCategory: r.id })}
                  className={`py-1 rounded text-[11px] border transition ${
                    active
                      ? 'border-[#ECECEF] bg-[#2B2B32] text-white font-medium'
                      : 'border-[#282830] bg-[#161618] text-[#8E8E98] hover:text-[#D2D2DC]'
                  }`}
                >
                  {r.label}
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => onUpdateTuringUi({ roleLinked: !turingUi.roleLinked })}
              title="联动人物角色参数"
              className={`py-1 rounded border flex items-center justify-center transition ${
                turingUi.roleLinked
                  ? 'border-[#EE2B5B] bg-[#2D1820] text-[#EE2B5B]'
                  : 'border-[#282830] bg-[#161618] text-[#8E8E98] hover:text-white'
              }`}
            >
              <Link2 className="w-3 h-3" />
            </button>
          </div>

          <div className="flex items-center justify-between text-[10px] pt-0.5">
            {aiSummary ? (
              <span className="text-[#4EC978]">
                已识别 {aiSummary.facesCount} 人脸 · {aiSummary.posesCount} 姿态
                {aiSummary.fromCache ? ' · 已缓存' : ''}
              </span>
            ) : (
              <span className="text-[#787882]">未运行 AI 分析，部分人像功能需先分析</span>
            )}
            {aiSummary && aiSummary.facesCount > 0 && (
              <select
                value={Math.round(params.activeFace)}
                onChange={(e) =>
                  onParamsChange(
                    { ...params, activeFace: Number.parseInt(e.target.value, 10) },
                    true,
                    'activeFace',
                  )
                }
                className="h-5 bg-[#121214] border border-[#2C2C34] rounded px-1.5 text-[10px] text-[#ECECEF] outline-none"
              >
                <option value={-1}>全部人脸 ({aiSummary.facesCount})</option>
                {Array.from({ length: aiSummary.facesCount }).map((_, idx) => (
                  <option key={idx} value={idx}>
                    人脸 #{idx + 1}
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>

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
                onClick={() =>
                  onParamsChange({ ...params, ...resetPatch(FACE_ALL_DEFAULTS) }, true, 'reshape')
                }
              />
            </div>
          }
        >
          <div className="grid grid-cols-5 gap-1 pt-0.5 pb-1.5">
            {FACE_RESHAPE_TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setFaceSubTab(t.id)}
                className={`py-1 rounded text-[11px] border transition ${
                  faceSubTab === t.id
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-white font-medium'
                    : 'border-[#26262C] bg-[#141416] text-[#8E8E98] hover:text-white'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="space-y-0.5">{activeFaceTab.controls.map(renderControl)}</div>

          <div className="pt-1.5 mt-1 border-t border-[#242429]">
            <TuringSwitch
              label="对称液化（适用证件照）"
              hint="自动对称修正左右脸颊与五官比例"
              checked={params.symLiquify > 0.5}
              onChange={(v) =>
                onParamsChange({ ...params, symLiquify: v ? 100 : 0 }, true, 'symLiquify')
              }
            />
          </div>
        </AccordionSection>

        {/* 4. 眼睛增强 · 5. 牙齿与表情 · 6. 头发调整 · 7. 手部美化 · 8. 全身美型 */}
        {PORTRAIT_SECTIONS_BOTTOM.map(renderSection)}
      </div>
    );
  },
);
