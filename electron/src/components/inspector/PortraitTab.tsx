import React, { useState } from 'react';
import { Link2, SlidersHorizontal, Sparkles, Wand2 } from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary } from '../../types/editor';
import {
  MAKEUP_CATEGORIES,
  MAKEUP_ITEMS,
  type RoleCategory,
  type TuringUiState,
} from '../../state/turingUiState';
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

const SKIN_SWATCHES = ['#F7EBE3', '#F2D8CA', '#EBC4B0', '#DDA98E', '#C98F73', '#9F6D56', '#724E3E'];

export const PortraitTab: React.FC<PortraitTabProps> = ({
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
    expression: false,
    teeth: false,
    eye: false,
    makeup: false,
    hair: false,
    hand: false,
    body: true,
  });
  const [faceSubTab, setFaceSubTab] = useState<'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow'>('face');
  const [subExpand, setSubExpand] = useState<Record<string, boolean>>({
    yandai: true,
    teethWhite: true,
    eyeBright: false,
    bodySlim: false,
    longLegs: false,
  });
  const [roleFixTip, setRoleFixTip] = useState(false);

  const toggle = (k: string) => setOpen((p) => ({ ...p, [k]: !p[k] }));
  const toggleSub = (k: string) => setSubExpand((p) => ({ ...p, [k]: !p[k] }));

  const uiVal = (k: string, def = 0) => turingUi.extraValues[k] ?? def;
  const setUiVal = (k: string, v: number) =>
    onUpdateTuringUi({ extraValues: { ...turingUi.extraValues, [k]: v } });
  const uiSw = (k: string, def = false) => turingUi.extraSwitches[k] ?? def;
  const setUiSw = (k: string, v: boolean) =>
    onUpdateTuringUi({ extraSwitches: { ...turingUi.extraSwitches, [k]: v } });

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
              <span>角色修正</span>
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

        {/* Role Selector Grid (matches r2-portrait-overview.png) */}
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

        {/* Face selection when AI detected faces */}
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

      {/* 1. 祛除瑕疵 */}
      <AccordionSection
        title="祛除瑕疵"
        open={open.blemish}
        onToggle={() => toggle('blemish')}
        rightSlot={
          <ClearSectionIcon
            onClick={() =>
              onParamsChange(
                {
                  ...params,
                  retouchBlemish: 0,
                  retouchBodyBlemish: 0,
                  retouchBodyBlemishDeep: 0,
                  retouchQuzhi: 0,
                  makeupProtect: 0,
                  retouchTtw: 0,
                  retouchYzw: 0,
                  darkCircle: 0,
                  retouchQyd: 0,
                  silkworm: 0,
                  retouchWocanKeep: 0,
                  retouchFlw: 0,
                  retouchCw: 0,
                  retouchJw: 0,
                  retouchSxb: 0,
                  retouchSxbCd: 0,
                  retouchSxbYy: 0,
                  retouchHuxu: 0,
                  retouchQhq: 0,
                  retouchQhz: 0,
                  retouchMow: 0,
                  retouchCzw: 0,
                  retouchFuru: 0,
                  blemish: 0,
                },
                true,
                'blemish',
              )
            }
          />
        }
      >
        <ResetSlider
          label="祛斑祛痘"
          isAi
          value={params.retouchBlemish}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchBlemish: v }, c, 'retouchBlemish')}
        />
        <ResetSlider
          label="身体祛瑕疵"
          isAi
          value={params.retouchBodyBlemish}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.bodyBlemish}
          onToggleSubPanel={() => toggleSub('bodyBlemish')}
          onChange={(v, c) => onParamsChange({ ...params, retouchBodyBlemish: v }, c, 'retouchBodyBlemish')}
        />
        {subExpand.bodyBlemish && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="深度身体祛瑕疵"
              isAi
              value={params.retouchBodyBlemishDeep}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchBodyBlemishDeep: v }, c, 'retouchBodyBlemishDeep')}
            />
          </div>
        )}
        <TuringSwitch
          label="祛痣"
          checked={params.retouchQuzhi > 0.5}
          onChange={(v) => onParamsChange({ ...params, retouchQuzhi: v ? 100 : 0 }, true, 'retouchQuzhi')}
        />
        <TuringSwitch
          label="妆容保护"
          hint="祛除瑕疵时自动避开眼影、腮红与眉眼唇妆区域"
          checked={params.makeupProtect > 0.5}
          onChange={(v) => onParamsChange({ ...params, makeupProtect: v ? 100 : 0 }, true, 'makeupProtect')}
        />
        <ResetSlider
          label="祛抬头纹"
          isAi
          value={params.retouchTtw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchTtw: v }, c, 'retouchTtw')}
        />
        <ResetSlider
          label="祛眼周纹"
          isAi
          value={params.retouchYzw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchYzw: v }, c, 'retouchYzw')}
        />
        <ResetSlider
          label="祛黑眼圈"
          isAi
          value={params.darkCircle}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, darkCircle: v }, c, 'darkCircle')}
        />
        <ResetSlider
          label="祛眼袋"
          isAi
          value={params.retouchQyd}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.yandai}
          onToggleSubPanel={() => toggleSub('yandai')}
          onChange={(v, c) => onParamsChange({ ...params, retouchQyd: v }, c, 'retouchQyd')}
        />
        {subExpand.yandai && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="卧蚕提亮"
              isAi
              value={params.silkworm}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, silkworm: v }, c, 'silkworm')}
            />
            <ResetSlider
              label="卧蚕保留"
              isAi
              value={params.retouchWocanKeep}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchWocanKeep: v }, c, 'retouchWocanKeep')}
            />
          </div>
        )}
        <ResetSlider
          label="祛法令纹"
          isAi
          value={params.retouchFlw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchFlw: v }, c, 'retouchFlw')}
        />
        <ResetSlider
          label="唇纹修整"
          isAi
          value={params.retouchCw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchCw: v }, c, 'retouchCw')}
        />
        <ResetSlider
          label="祛颈纹"
          isAi
          value={params.retouchJw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchJw: v }, c, 'retouchJw')}
        />
        <ResetSlider
          label="祛双下巴"
          isAi
          value={params.retouchSxb}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.sxb}
          onToggleSubPanel={() => toggleSub('sxb')}
          onChange={(v, c) => onParamsChange({ ...params, retouchSxb: v }, c, 'retouchSxb')}
        />
        {subExpand.sxb && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="祛除程度"
              isAi
              value={params.retouchSxbCd}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchSxbCd: v }, c, 'retouchSxbCd')}
            />
            <ResetSlider
              label="阴影程度"
              isAi
              value={params.retouchSxbYy}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchSxbYy: v }, c, 'retouchSxbYy')}
            />
          </div>
        )}
        <ResetSlider
          label="祛胡须"
          isAi
          value={params.retouchHuxu}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.huxu}
          onToggleSubPanel={() => toggleSub('huxu')}
          onChange={(v, c) => onParamsChange({ ...params, retouchHuxu: v }, c, 'retouchHuxu')}
        />
        {subExpand.huxu && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="祛胡青"
              isAi
              value={params.retouchQhq}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchQhq: v }, c, 'retouchQhq')}
            />
            <ResetSlider
              label="祛胡渣"
              isAi
              value={params.retouchQhz}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchQhz: v }, c, 'retouchQhz')}
            />
          </div>
        )}
        <ResetSlider
          label="祛木偶纹"
          isAi
          value={params.retouchMow}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchMow: v }, c, 'retouchMow')}
        />
        <ResetSlider
          label="祛川字纹"
          isAi
          value={params.retouchCzw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchCzw: v }, c, 'retouchCzw')}
        />
        <ResetSlider
          label="祛副乳"
          isAi
          value={params.retouchFuru}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchFuru: v }, c, 'retouchFuru')}
        />
      </AccordionSection>

      {/* 2. 皮肤美化 */}
      <AccordionSection
        title="皮肤美化"
        open={open.skin}
        onToggle={() => toggle('skin')}
        rightSlot={
          <ClearSectionIcon
            onClick={() =>
              onParamsChange(
                {
                  ...params,
                  retouchTextured: 0,
                  retouchNeutralGray: 0,
                  retouchFaceSkinUnify: 0,
                  retouchBodyHLSmooth: 0,
                  retouchBodyNeutralGray: 0,
                  retouchHandVeins: 0,
                  retouchHandNeutral: 0,
                  retouchWg: 0,
                  retouchLk: 0,
                  skinSmooth: 0,
                  keepTexture: 50,
                  neutralGrayStereoscopic: 0,
                  deoil: 0,
                  skinTexture: 0,
                  skinGlow: 0,
                  skinWhiten: 0,
                  skinRuddy: 0,
                  skinTemperature: 0,
                  skinTint: 0,
                  faceBright: 0,
                  faceSkinUniform: 0,
                  bodySkinUniform: 0,
                },
                true,
                'skin',
              )
            }
          />
        }
      >
        <ResetSlider
          label="质感磨皮"
          isAi
          value={params.retouchTextured}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchTextured: v }, c, 'retouchTextured')}
        />
        <ResetSlider
          label="面部中性灰"
          isAi
          value={params.retouchNeutralGray}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchNeutralGray: v }, c, 'retouchNeutralGray')}
        />
        <ResetSlider
          label="身体高低频磨皮"
          isAi
          value={params.retouchBodyHLSmooth}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchBodyHLSmooth: v }, c, 'retouchBodyHLSmooth')}
        />
        <ResetSlider
          label="身体中性灰"
          isAi
          value={params.retouchBodyNeutralGray}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchBodyNeutralGray: v }, c, 'retouchBodyNeutralGray')}
        />
        <ResetSlider
          label="手部祛青筋"
          isAi
          value={params.retouchHandVeins}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHandVeins: v }, c, 'retouchHandVeins')}
        />
        <ResetSlider
          label="手部中性灰"
          isAi
          value={params.retouchHandNeutral}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHandNeutral: v }, c, 'retouchHandNeutral')}
        />
        <ResetSlider
          label="光影平整 (中性灰)"
          isAi
          value={params.skinSmooth}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, skinSmooth: v }, c, 'skinSmooth')}
        />
        <ResetSlider
          label="质感保留磨皮"
          isAi
          value={params.keepTexture}
          min={0}
          max={100}
          step={1}
          defaultValue={50}
          onChange={(v, c) => onParamsChange({ ...params, keepTexture: v }, c, 'keepTexture')}
        />
        <ResetSlider
          label="中性灰立体"
          isAi
          value={params.neutralGrayStereoscopic}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) =>
            onParamsChange({ ...params, neutralGrayStereoscopic: v }, c, 'neutralGrayStereoscopic')
          }
        />
        <ResetSlider
          label="高低频磨皮(脸部)"
          value={uiVal('hlFace')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.hlFace}
          onToggleSubPanel={() => toggleSub('hlFace')}
          onChange={(v) => setUiVal('hlFace', v)}
        />
        {subExpand.hlFace && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="高频增强(脸部)" value={uiVal('hlFaceH')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hlFaceH', v)} />
            <ResetSlider label="低频平整(脸部)" value={uiVal('hlFaceL')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hlFaceL', v)} />
          </div>
        )}
        <ResetSlider
          label="五官光影"
          isAi
          value={params.retouchWg}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchWg: v }, c, 'retouchWg')}
        />
        <ResetSlider
          label="轮廓光影"
          isAi
          value={params.retouchLk}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchLk: v }, c, 'retouchLk')}
        />
        <ResetSlider label="匀肤磨皮(面部)" value={uiVal('yunfuFace')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('yunfuFace', v)} />
        <ResetSlider label="匀肤磨皮(身体)" value={uiVal('yunfuBody')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('yunfuBody', v)} />

        <div className="text-[11px] font-medium text-[#E4E4EA] pt-2 pb-0.5">皮肤质感</div>
        <ResetSlider
          label="面部祛油光"
          isAi
          value={params.deoil}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, deoil: v }, c, 'deoil')}
        />
        <ResetSlider
          label="皮肤纹理度"
          isAi
          value={params.skinTexture}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, skinTexture: v }, c, 'skinTexture')}
        />
        <ResetSlider
          label="水光质感"
          isAi
          value={params.skinGlow}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, skinGlow: v }, c, 'skinGlow')}
        />
        <ResetSlider label="皮肤光泽" value={uiVal('skinLuster')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinLuster', v)} />
        <ResetSlider label="皮肤高光" value={uiVal('skinHighlight')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinHighlight', v)} />
        <ResetSlider label="皮肤阴影" value={uiVal('skinShadow')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinShadow', v)} />
        <ResetSlider label="清晰度" value={uiVal('skinClarity')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinClarity', v)} />
        <ResetSlider label="质感增强(面部)" value={uiVal('texEnhanceFace')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('texEnhanceFace', v)} />
        <ResetSlider label="质感增强(身体)" value={uiVal('texEnhanceBody')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('texEnhanceBody', v)} />

        <div className="text-[11px] font-medium text-[#E4E4EA] pt-2 pb-0.5">皮肤颜色</div>
        <ResetSlider
          label="皮肤美白"
          isAi
          value={params.skinWhiten}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, skinWhiten: v }, c, 'skinWhiten')}
        />
        <ResetSlider
          label="皮肤红润"
          isAi
          value={params.skinRuddy}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, skinRuddy: v }, c, 'skinRuddy')}
        />
        <ResetSlider
          label="祛黄疸"
          badge="NEW"
          value={uiVal('deJaundice')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('deJaundice', v)}
        />
        <ResetSlider
          label="皮肤冷暖"
          isAi
          value={params.skinTemperature}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          trackColors={['#5E9DF5', '#E8D9CF', '#F28E5C']}
          onChange={(v, c) => onParamsChange({ ...params, skinTemperature: v }, c, 'skinTemperature')}
        />
        <ResetSlider
          label="皮肤色调"
          isAi
          value={params.skinTint}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          trackColors={['#70D493', '#E8D9CF', '#E878BA']}
          onChange={(v, c) => onParamsChange({ ...params, skinTint: v }, c, 'skinTint')}
        />
        <ResetSlider
          label="面部立体提亮"
          isAi
          value={params.faceBright}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, faceBright: v }, c, 'faceBright')}
        />
        <ResetSlider
          label="面部肤色统一"
          isAi
          value={params.retouchFaceSkinUnify}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchFaceSkinUnify: v }, c, 'retouchFaceSkinUnify')}
        />
        <ResetSlider
          label="面部匀肤提亮"
          isAi
          value={params.faceSkinUniform}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, faceSkinUniform: v }, c, 'faceSkinUniform')}
        />
        <ResetSlider
          label="全身肤色统一"
          isAi
          value={params.bodySkinUniform}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, bodySkinUniform: v }, c, 'bodySkinUniform')}
        />
        <div className="pt-1.5">
          <div className="text-[11px] text-[#A6A6B0] mb-1.5">肤色选择</div>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => onUpdateTuringUi({ skinColorSwatch: null })}
              className={`w-6 h-6 rounded border text-xs flex items-center justify-center bg-[#141416] text-[#8E8E98] ${
                turingUi.skinColorSwatch === null ? 'border-[#EE2B5B]' : 'border-[#2E2E36]'
              }`}
            >
              ⊘
            </button>
            {SKIN_SWATCHES.map((hex) => (
              <button
                key={hex}
                type="button"
                onClick={() => onUpdateTuringUi({ skinColorSwatch: hex })}
                className={`w-6 h-6 rounded border-2 transition ${
                  turingUi.skinColorSwatch === hex ? 'border-[#EE2B5B]' : 'border-transparent'
                }`}
                style={{ backgroundColor: hex }}
              />
            ))}
          </div>
        </div>
      </AccordionSection>

      {/* 3. 面部重塑 */}
      <AccordionSection
        title="面部重塑"
        open={open.face}
        onToggle={() => toggle('face')}
        onReset={() =>
          onParamsChange(
            {
              ...params,
              faceSlim: 0,
              faceSmall: 0,
              vFace: 0,
              chinLen: 0,
              chinSharp: 0,
              quangu: 0,
              hegu: 0,
              faceWidth: 0,
              temple: 0,
              dianxiaba: 0,
              shouxiaba: 0,
              eyeSize: 0,
              eyeDist: 0,
              eyeWidth: 0,
              eyeHeight: 0,
              eyeTilt: 0,
              eyeCornerIn: 0,
              eyeCornerOut: 0,
              eyeLidDown: 0,
              noseSize: 0,
              noseLen: 0,
              noseTip: 0,
              noseWing: 0,
              noseBridge: 0,
              noseRoot: 0,
              mouthSize: 0,
              mouthWidth: 0,
              mouthPos: 0,
              upperLip: 0,
              lowerLip: 0,
              browHeight: 0,
              browThick: 0,
              browLen: 0,
              browTilt: 0,
              browTail: 0,
              symLiquify: 0,
            },
            true,
            'reshape',
          )
        }
      >
        <ResetSlider label="AI面部流畅" value={uiVal('aiFaceFluency')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('aiFaceFluency', v)} />
        <ResetSlider label="AI面部重塑" value={uiVal('aiFaceReshape')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('aiFaceReshape', v)} />

        <div className="grid grid-cols-5 gap-1 pt-1 pb-1.5">
          {(
            [
              { id: 'face', label: '脸型' },
              { id: 'eyes', label: '眼睛' },
              { id: 'nose', label: '鼻子' },
              { id: 'mouth', label: '嘴巴' },
              { id: 'eyebrow', label: '眉毛' },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setFaceSubTab(t.id)}
              className={`py-1 rounded text-[11px] border transition ${
                faceSubTab === t.id
                  ? 'border-[#52525E] bg-[#2B2B32] text-white font-medium'
                  : 'border-[#26262C] bg-[#141416] text-[#8E8E98]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {faceSubTab === 'face' && (
          <div className="space-y-0.5">
            <LinkedPairSlider
              label="自然瘦脸"
              isAi
              value={params.faceSlim}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, faceSlim: v }, c, 'faceSlim')}
            />
            <ResetSlider label="颧骨" isAi value={params.quangu} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, quangu: v }, c, 'quangu')} />
            <ResetSlider label="颌骨" isAi value={params.hegu} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, hegu: v }, c, 'hegu')} />
            <ResetSlider
              label="精致小脸"
              isAi
              value={params.faceSmall}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, faceSmall: v }, c, 'faceSmall')}
            />
            <ResetSlider
              label="V 脸塑形"
              isAi
              value={params.vFace}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, vFace: v }, c, 'vFace')}
            />
            <ResetSlider label="脸宽" isAi value={params.faceWidth} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, faceWidth: v }, c, 'faceWidth')} />
            <ResetSlider label="太阳穴" isAi value={params.temple} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, temple: v }, c, 'temple')} />
            <ResetSlider
              label="下巴长度"
              isAi
              value={params.chinLen}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, chinLen: v }, c, 'chinLen')}
            />
            <ResetSlider
              label="下巴尖锐"
              isAi
              value={params.chinSharp}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, chinSharp: v }, c, 'chinSharp')}
            />
            <ResetSlider label="垫下巴" isAi value={params.dianxiaba} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, dianxiaba: v }, c, 'dianxiaba')} />
            <ResetSlider label="瘦下巴" isAi value={params.shouxiaba} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, shouxiaba: v }, c, 'shouxiaba')} />
          </div>
        )}

        {faceSubTab === 'eyes' && (
          <div className="space-y-0.5">
            <ResetSlider
              label="眼距微调"
              isAi
              value={params.eyeDist}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, eyeDist: v }, c, 'eyeDist')}
            />
            <LinkedPairSlider
              label="明亮大眼"
              isAi
              value={params.eyeSize}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, eyeSize: v }, c, 'eyeSize')}
            />
            <LinkedPairSlider label="眼宽" isAi value={params.eyeWidth} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeWidth: v }, c, 'eyeWidth')} />
            <LinkedPairSlider label="眼高" isAi value={params.eyeHeight} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeHeight: v }, c, 'eyeHeight')} />
            <LinkedPairSlider label="眼倾斜" isAi value={params.eyeTilt} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeTilt: v }, c, 'eyeTilt')} />
            <LinkedPairSlider label="开眼角" isAi value={params.eyeCornerIn} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeCornerIn: v }, c, 'eyeCornerIn')} />
            <LinkedPairSlider label="开眼尾" isAi value={params.eyeCornerOut} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeCornerOut: v }, c, 'eyeCornerOut')} />
            <LinkedPairSlider label="眼睑下至" isAi value={params.eyeLidDown} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, eyeLidDown: v }, c, 'eyeLidDown')} />
          </div>
        )}

        {faceSubTab === 'nose' && (
          <div className="space-y-0.5">
            <ResetSlider
              label="鼻型精修"
              isAi
              value={params.noseSize}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, noseSize: v }, c, 'noseSize')}
            />
            <ResetSlider label="鼻长短" isAi value={params.noseLen} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, noseLen: v }, c, 'noseLen')} />
            <ResetSlider label="鼻尖大小" isAi value={params.noseTip} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, noseTip: v }, c, 'noseTip')} />
            <ResetSlider label="鼻翼宽度" isAi value={params.noseWing} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, noseWing: v }, c, 'noseWing')} />
            <ResetSlider label="鼻梁宽度" isAi value={params.noseBridge} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, noseBridge: v }, c, 'noseBridge')} />
            <ResetSlider label="瘦山根" isAi value={params.noseRoot} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, noseRoot: v }, c, 'noseRoot')} />
          </div>
        )}

        {faceSubTab === 'mouth' && (
          <div className="space-y-0.5">
            <ResetSlider
              label="嘴型大小"
              isAi
              value={params.mouthSize}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, mouthSize: v }, c, 'mouthSize')}
            />
            <ResetSlider
              label="嘴角宽窄"
              isAi
              value={params.mouthWidth}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, mouthWidth: v }, c, 'mouthWidth')}
            />
            <ResetSlider label="嘴高低" isAi value={params.mouthPos} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, mouthPos: v }, c, 'mouthPos')} />
            <ResetSlider label="丰上唇" isAi value={params.upperLip} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, upperLip: v }, c, 'upperLip')} />
            <ResetSlider label="丰下唇" isAi value={params.lowerLip} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, lowerLip: v }, c, 'lowerLip')} />
          </div>
        )}

        {faceSubTab === 'eyebrow' && (
          <div className="space-y-0.5">
            <LinkedPairSlider label="眉高度" isAi value={params.browHeight} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, browHeight: v }, c, 'browHeight')} />
            <LinkedPairSlider label="眉粗细" isAi value={params.browThick} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, browThick: v }, c, 'browThick')} />
            <LinkedPairSlider label="眉长短" isAi value={params.browLen} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, browLen: v }, c, 'browLen')} />
            <LinkedPairSlider label="眉倾斜" isAi value={params.browTilt} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, browTilt: v }, c, 'browTilt')} />
            <LinkedPairSlider label="提眉尾" isAi value={params.browTail} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, browTail: v }, c, 'browTail')} />
          </div>
        )}

        <div className="pt-1 border-t border-[#242429]">
          <TuringSwitch
            label="对称液化（适用证件照）"
            hint="自动对称修正左右脸颊与五官比例"
            checked={params.symLiquify > 0.5}
            onChange={(v) => onParamsChange({ ...params, symLiquify: v ? 100 : 0 }, true, 'symLiquify')}
          />
        </div>
      </AccordionSection>

      {/* 4. 表情管理 */}
      <AccordionSection
        title="表情管理"
        open={open.expression}
        onToggle={() => toggle('expression')}
        onReset={() => onParamsChange({ ...params, smile: 0 }, true, 'smile')}
      >
        <ResetSlider label="微笑嘴角" isAi value={params.smile} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, smile: v }, c, 'smile')} />
      </AccordionSection>

      {/* 5. 牙齿美化 */}
      <AccordionSection
        title="牙齿美化"
        open={open.teeth}
        onToggle={() => toggle('teeth')}
        onReset={() =>
          onParamsChange(
            {
              ...params,
              retouchYcxc: 0,
              retouchYcby: 0,
              teethWhite: 0,
              teethBrightness: 70,
              teethDesaturation: 70,
            },
            true,
            'teeth',
          )
        }
      >
        <ResetSlider
          label="牙齿祛瑕疵"
          isAi
          value={params.retouchYcxc}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.teethFix}
          onToggleSubPanel={() => toggleSub('teethFix')}
          onChange={(v, c) => onParamsChange({ ...params, retouchYcxc: v }, c, 'retouchYcxc')}
        />
        {subExpand.teethFix && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <TuringSwitch
              label="边缘补齐"
              hint="修复门牙边缘缺口与参差轮廓"
              checked={params.retouchYcby > 0.5}
              onChange={(v) =>
                onParamsChange({ ...params, retouchYcby: v ? 100 : 0 }, true, 'retouchYcby')
              }
            />
          </div>
        )}
        <ResetSlider
          label="牙齿美白"
          isAi
          value={params.teethWhite}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.teethWhite}
          onToggleSubPanel={() => toggleSub('teethWhite')}
          onChange={(v, c) => onParamsChange({ ...params, teethWhite: v }, c, 'teethWhite')}
        />
        {subExpand.teethWhite && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="牙齿明度"
              isAi
              value={params.teethBrightness}
              min={0}
              max={100}
              step={1}
              defaultValue={70}
              onChange={(v, c) => onParamsChange({ ...params, teethBrightness: v }, c, 'teethBrightness')}
            />
            <ResetSlider
              label="牙齿祛黄"
              isAi
              value={params.teethDesaturation}
              min={0}
              max={100}
              step={1}
              defaultValue={70}
              onChange={(v, c) => onParamsChange({ ...params, teethDesaturation: v }, c, 'teethDesaturation')}
            />
          </div>
        )}
        <TuringSwitch label="修复" checked={uiSw('teethRepair')} onChange={(v) => setUiSw('teethRepair', v)} />
      </AccordionSection>

      {/* 6. 眼睛增强 */}
      <AccordionSection
        title="眼睛增强"
        open={open.eye}
        onToggle={() => toggle('eye')}
        onReset={() =>
          onParamsChange({ ...params, eyeBright: 0, eyeRed: 0, retouchEyeHxs: 0 }, true, 'eye')
        }
      >
        <LinkedPairSlider
          label="自然亮眼"
          isAi
          value={params.eyeBright}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, eyeBright: v }, c, 'eyeBright')}
        />
        <LinkedPairSlider
          label="祛眼睛红血丝"
          isAi
          value={params.retouchEyeHxs}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchEyeHxs: v }, c, 'retouchEyeHxs')}
        />
        <LinkedPairSlider label="眼瞳增强" value={uiVal('eyePupil')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyePupil', v)} />
        <LinkedPairSlider label="眼白提亮" value={uiVal('eyeWhite')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeWhite', v)} />
        <LinkedPairSlider label="祛双眼皮贴" value={uiVal('doubleEyelid')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('doubleEyelid', v)} />
        <ResetSlider label="祛眼镜反光" value={uiVal('glassGlare')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('glassGlare', v)} />

        <div className="pt-1.5 space-y-1.5">
          <div className="text-[11px] text-[#A6A6B0]">眼神光</div>
          <div className="flex gap-1">
            {(['universal', 'studio'] as const).map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => onUpdateTuringUi({ catchlightCategory: cat })}
                className={`px-2.5 py-0.5 rounded text-[10px] border ${
                  turingUi.catchlightCategory === cat
                    ? 'border-[#52525E] bg-[#292930] text-white'
                    : 'border-[#25252A] bg-[#141416] text-[#8E8E98]'
                }`}
              >
                {cat === 'universal' ? '通用' : '棚拍'}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-4 gap-1.5">
            {[
              { id: 'none', grad: '#1A1A1E', none: true },
              { id: 'cl1', grad: 'radial-gradient(circle at 35% 35%, #fff 0%, #2a2a32 40%, #0d0d10 100%)', none: false },
              { id: 'cl2', grad: 'radial-gradient(ellipse at 65% 30%, #fff 0%, #3a3a45 35%, #0d0d10 100%)', none: false },
              { id: 'cl3', grad: 'radial-gradient(circle at 50% 25%, #fff 0%, #505060 30%, #0d0d10 100%)', none: false },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onUpdateTuringUi({ catchlightId: item.id })}
                className={`aspect-square rounded border flex items-center justify-center text-[#7E7E8A] ${
                  turingUi.catchlightId === item.id ? 'border-[#EE2B5B]' : 'border-[#282830]'
                }`}
                style={{ background: item.grad }}
              >
                {item.none && '⊘'}
              </button>
            ))}
          </div>
        </div>
      </AccordionSection>

      {/* 7. 妆容调整 */}
      <AccordionSection
        title="妆容调整"
        open={open.makeup}
        onToggle={() => toggle('makeup')}
        onReset={() => onUpdateTuringUi({ makeupItemId: 'none', makeupIntensity: 65 })}
      >
        <ResetSlider label="高光立体" value={uiVal('mkHighlight')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkHighlight', v)} />
        <ResetSlider label="阴影立体" value={uiVal('mkShadow')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkShadow', v)} />
        <LinkedPairSlider label="眉毛增强" value={uiVal('mkEyebrow')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkEyebrow', v)} />
        <LinkedPairSlider label="眼妆增强" value={uiVal('mkEyes')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkEyes', v)} />
        <ResetSlider label="腮红增强" value={uiVal('mkBlush')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkBlush', v)} />
        <ResetSlider label="唇妆增强" value={uiVal('mkLip')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mkLip', v)} />

        <div className="flex flex-wrap gap-1 pt-1.5">
          {MAKEUP_CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => onUpdateTuringUi({ makeupCategory: cat })}
              className={`px-2 py-0.5 rounded text-[10px] border ${
                turingUi.makeupCategory === cat
                  ? 'border-[#ECECEF] bg-[#2B2B32] text-white'
                  : 'border-[#26262C] bg-[#141416] text-[#8E8E98]'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-4 gap-1.5 pt-1.5 max-h-48 overflow-y-auto">
          <button
            type="button"
            onClick={() => onUpdateTuringUi({ makeupItemId: 'none' })}
            className={`rounded border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
              turingUi.makeupItemId === 'none' ? 'border-[#EE2B5B]' : 'border-[#26262C]'
            }`}
          >
            <div className="w-full aspect-square rounded bg-[#1E1E22] flex items-center justify-center text-[#7E7E8A]">
              ⊘
            </div>
            <span className="text-[10px] text-[#C4C4CE]">无</span>
          </button>
          {(MAKEUP_ITEMS[turingUi.makeupCategory] ?? []).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onUpdateTuringUi({ makeupItemId: item.id })}
              className={`rounded border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                turingUi.makeupItemId === item.id ? 'border-[#EE2B5B]' : 'border-[#26262C]'
              }`}
            >
              <div className="w-full aspect-square rounded" style={{ background: item.color }} />
              <span className="text-[10px] text-[#C4C4CE] truncate w-full text-center">{item.name}</span>
            </button>
          ))}
        </div>
        {turingUi.makeupItemId !== 'none' && (
          <ResetSlider
            label="妆容程度"
            value={turingUi.makeupIntensity}
            min={0}
            max={100}
            step={1}
            defaultValue={65}
            onChange={(v) => onUpdateTuringUi({ makeupIntensity: v })}
          />
        )}
      </AccordionSection>

      {/* 8. 头发调整 */}
      <AccordionSection
        title="头发调整"
        open={open.hair}
        onToggle={() => toggle('hair')}
        onReset={() =>
          onParamsChange(
            {
              ...params,
              retouchHairPart: 0,
              retouchHairStrand: 0,
              retouchQsf: 0,
              retouchHairSmooth: 0,
              hairline: 0,
              hairCrown: 0,
              retouchHairGray: 0,
              retouchHairColorUnify: 0,
              retouchHairGloss: 0,
            },
            true,
            'hair',
          )
        }
      >
        <ResetSlider
          label="发缝填充"
          isAi
          value={params.retouchHairPart}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairPart: v }, c, 'retouchHairPart')}
        />
        <ResetSlider
          label="祛人物碎发"
          isAi
          value={params.retouchHairStrand}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairStrand: v }, c, 'retouchHairStrand')}
        />
        <ResetSlider
          label="祛背景碎发"
          isAi
          value={params.retouchQsf}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchQsf: v }, c, 'retouchQsf')}
        />
        <ResetSlider
          label="头发柔顺"
          isAi
          value={params.retouchHairSmooth}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.hairSmooth}
          onToggleSubPanel={() => toggleSub('hairSmooth')}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairSmooth: v }, c, 'retouchHairSmooth')}
        />
        {subExpand.hairSmooth && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="发丝调整"
              isAi
              value={params.retouchHairStrand}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, retouchHairStrand: v }, c, 'retouchHairStrand')}
            />
          </div>
        )}
        <ResetSlider label="发际线" isAi value={params.hairline} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, hairline: v }, c, 'hairline')} />
        <ResetSlider label="颅顶" isAi value={params.hairCrown} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, hairCrown: v }, c, 'hairCrown')} />
        <ResetSlider
          label="祛白发"
          isAi
          value={params.retouchHairGray}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairGray: v }, c, 'retouchHairGray')}
        />
        <ResetSlider
          label="发色统一"
          isAi
          value={params.retouchHairColorUnify}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairColorUnify: v }, c, 'retouchHairColorUnify')}
        />
        <ResetSlider
          label="头发光泽"
          isAi
          value={params.retouchHairGloss}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, retouchHairGloss: v }, c, 'retouchHairGloss')}
        />
      </AccordionSection>

      {/* 9. 手部美化 */}
      <AccordionSection
        title="手部美化"
        open={open.hand}
        onToggle={() => toggle('hand')}
      >
        <ResetSlider label="手部中性灰" value={uiVal('handNeutral')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('handNeutral', v)} />
        <ResetSlider label="手部祛青筋" value={uiVal('handVeins')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('handVeins', v)} />
      </AccordionSection>

      {/* 10. 全身美型 */}
      <AccordionSection
        title="全身美型"
        open={open.body}
        onToggle={() => toggle('body')}
        onReset={() =>
          onParamsChange(
            {
              ...params,
              bodySlim: 0,
              bodySlimInc: 0,
              bodyHeight: 0,
              littleHead: 0,
              neckLen: 0,
              slimNeck: 0,
              swanNeck: 0,
              rightShoulder: 0,
              slimArm: 0,
              slimWaist: 0,
              hips: 0,
              thigh: 0,
              calf: 0,
              pregnantProtect: 0,
              longLegs: 0,
            },
            true,
            'body',
          )
        }
      >
        <TuringSwitch
          label="孕肚保护"
          hint="开启后自动跳过腹部与瘦腰液化，保护孕肚轮廓"
          checked={params.pregnantProtect > 0.5}
          onChange={(v) => onParamsChange({ ...params, pregnantProtect: v ? 100 : 0 }, true, 'pregnantProtect')}
        />
        <ResetSlider
          label="AI 全身瘦身"
          isAi
          value={params.bodySlim}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.bodySlim}
          onToggleSubPanel={() => toggleSub('bodySlim')}
          onChange={(v, c) => onParamsChange({ ...params, bodySlim: v }, c, 'bodySlim')}
        />
        {subExpand.bodySlim && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="程度增强" isAi value={params.bodySlimInc} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, bodySlimInc: v }, c, 'bodySlimInc')} />
          </div>
        )}
        <ResetSlider label="身高" value={params.bodyHeight} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, bodyHeight: v }, c, 'bodyHeight')} />
        <ResetSlider label="小头" isAi value={params.littleHead} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, littleHead: v }, c, 'littleHead')} />
        <ResetSlider label="脖子长度" isAi value={params.neckLen} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, neckLen: v }, c, 'neckLen')} />
        <LinkedPairSlider label="瘦脖子" isAi value={params.slimNeck} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, slimNeck: v }, c, 'slimNeck')} />
        <LinkedPairSlider label="天鹅颈" isAi value={params.swanNeck} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, swanNeck: v }, c, 'swanNeck')} />
        <LinkedPairSlider label="直角肩" isAi value={params.rightShoulder} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, rightShoulder: v }, c, 'rightShoulder')} />
        <ResetSlider label="瘦手臂" isAi value={params.slimArm} min={-100} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, slimArm: v }, c, 'slimArm')} />
        <ResetSlider label="瘦腰" isAi value={params.slimWaist} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, slimWaist: v }, c, 'slimWaist')} />
        <ResetSlider label="美臀" isAi value={params.hips} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, hips: v }, c, 'hips')} />
        <ResetSlider
          label="大长腿"
          value={params.longLegs}
          min={-100}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.longLegs}
          onToggleSubPanel={() => toggleSub('longLegs')}
          onChange={(v, c) => onParamsChange({ ...params, longLegs: v }, c, 'longLegs')}
        />
        {subExpand.longLegs && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="大腿" isAi value={params.thigh} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, thigh: v }, c, 'thigh')} />
            <ResetSlider label="小腿" isAi value={params.calf} min={0} max={100} step={1} defaultValue={0} onChange={(v, c) => onParamsChange({ ...params, calf: v }, c, 'calf')} />
          </div>
        )}
      </AccordionSection>
    </div>
  );
};
