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
    studentSkin: true,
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

      {/* 自训练模型按当前强度顺序串联。 */}
      <AccordionSection
        title="自训练皮肤精修"
        badge="AI"
        open={open.studentSkin}
        onToggle={() => toggle('studentSkin')}
        onReset={() =>
          onParamsChange(
            {
              ...params,
              studentBlemish: 0,
              studentTextured: 0,
              studentNeutralGray: 0,
              studentFlw: 0,
              studentFaceSkinUnify: 0,
              studentBodyHLSmooth: 0,
              studentBodyNeutralGray: 0,
              studentEyeHxs: 0,
            },
            true,
            'studentSkin',
          )
        }
      >
        <ResetSlider
          label="祛斑祛痘 (整图)"
          isAi
          value={params.studentBlemish}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentBlemish: v }, c, 'studentBlemish')}
        />
        <ResetSlider
          label="质感磨皮 (整图)"
          isAi
          value={params.studentTextured}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentTextured: v }, c, 'studentTextured')}
        />
        <ResetSlider
          label="面部中性灰 (整图)"
          isAi
          value={params.studentNeutralGray}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentNeutralGray: v }, c, 'studentNeutralGray')}
        />
        <ResetSlider
          label="祛法令纹"
          isAi
          value={params.studentFlw}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentFlw: v }, c, 'studentFlw')}
        />
        <ResetSlider
          label="面部肤色统一"
          isAi
          value={params.studentFaceSkinUnify}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentFaceSkinUnify: v }, c, 'studentFaceSkinUnify')}
        />
        <ResetSlider
          label="身体高低频磨皮"
          isAi
          value={params.studentBodyHLSmooth}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentBodyHLSmooth: v }, c, 'studentBodyHLSmooth')}
        />
        <ResetSlider
          label="身体中性灰"
          isAi
          value={params.studentBodyNeutralGray}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentBodyNeutralGray: v }, c, 'studentBodyNeutralGray')}
        />
        <ResetSlider
          label="祛眼睛红血丝"
          isAi
          value={params.studentEyeHxs}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, studentEyeHxs: v }, c, 'studentEyeHxs')}
        />
      </AccordionSection>

      {/* 1. 祛除瑕疵 */}
      <AccordionSection
        title="祛除瑕疵"
        open={open.blemish}
        onToggle={() => toggle('blemish')}
        rightSlot={
          <ClearSectionIcon
            onClick={() => onParamsChange({ ...params, blemish: 0, darkCircle: 0, silkworm: 0 }, true, 'blemish')}
          />
        }
      >
        <ResetSlider
          label="祛斑祛痘"
          isAi
          value={params.blemish}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.faceBlemish}
          onToggleSubPanel={() => toggleSub('faceBlemish')}
          onChange={(v, c) => onParamsChange({ ...params, blemish: v }, c, 'faceRetouch')}
        />
        {subExpand.faceBlemish && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="深度祛斑祛痘"
              badge="UI预览"
              value={uiVal('deepFaceBlemish')}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v) => setUiVal('deepFaceBlemish', v)}
            />
          </div>
        )}
        <ResetSlider
          label="身体祛瑕疵"
          badge="UI预览"
          value={uiVal('bodyBlemish')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.bodyBlemish}
          onToggleSubPanel={() => toggleSub('bodyBlemish')}
          onChange={(v) => setUiVal('bodyBlemish', v)}
        />
        {subExpand.bodyBlemish && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider
              label="深度身体祛瑕疵"
              badge="UI预览"
              value={uiVal('deepBodyBlemish')}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v) => setUiVal('deepBodyBlemish', v)}
            />
          </div>
        )}
        <TuringSwitch label="祛痣" badge="UI预览" checked={uiSw('quzhi')} onChange={(v) => setUiSw('quzhi', v)} />
        <TuringSwitch
          label="妆容保护"
          badge="UI预览"
          hint="祛除瑕疵时自动避开眼影、腮红与唇妆区域"
          checked={uiSw('makeupProtect')}
          onChange={(v) => setUiSw('makeupProtect', v)}
        />
        <ResetSlider
          label="祛抬头纹"
          badge="UI预览"
          value={uiVal('taitouwen')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('taitouwen', v)}
        />
        <ResetSlider
          label="祛眼周纹"
          badge="UI预览"
          value={uiVal('yanzhouwen')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('yanzhouwen', v)}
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
          badge="UI预览"
          value={uiVal('yandai')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.yandai}
          onToggleSubPanel={() => toggleSub('yandai')}
          onChange={(v) => setUiVal('yandai', v)}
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
              badge="UI预览"
              value={uiVal('wocanKeep')}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v) => setUiVal('wocanKeep', v)}
            />
          </div>
        )}
        <ResetSlider
          label="祛法令纹"
          badge="UI预览"
          value={uiVal('falingwen')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('falingwen', v)}
        />
        <ResetSlider
          label="唇纹修整"
          badge="UI预览"
          value={uiVal('chunwen')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('chunwen', v)}
        />
        <ResetSlider
          label="祛颈纹"
          badge="UI预览"
          value={uiVal('jingwen')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v) => setUiVal('jingwen', v)}
        />
        <ResetSlider
          label="祛双下巴"
          badge="UI预览"
          value={uiVal('sxb')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.sxb}
          onToggleSubPanel={() => toggleSub('sxb')}
          onChange={(v) => setUiVal('sxb', v)}
        />
        {subExpand.sxb && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="祛除程度" value={uiVal('sxbCd')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('sxbCd', v)} />
            <ResetSlider label="阴影程度" value={uiVal('sxbYy')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('sxbYy', v)} />
          </div>
        )}
        <ResetSlider
          label="祛胡须"
          badge="UI预览"
          value={uiVal('huxu')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.huxu}
          onToggleSubPanel={() => toggleSub('huxu')}
          onChange={(v) => setUiVal('huxu', v)}
        />
        {subExpand.huxu && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="祛胡青" value={uiVal('huqing')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('huqing', v)} />
            <ResetSlider label="祛胡渣" value={uiVal('huzha')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('huzha', v)} />
          </div>
        )}
        <ResetSlider label="祛木偶纹" badge="UI预览" value={uiVal('muouwen')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('muouwen', v)} />
        <ResetSlider label="祛川字纹" badge="UI预览" value={uiVal('chuanziwen')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('chuanziwen', v)} />
        <ResetSlider label="祛副乳" badge="UI预览" value={uiVal('furu')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('furu', v)} />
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
          badge="UI预览"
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
          label="高低频磨皮(身体)"
          badge="UI预览"
          value={uiVal('hlBody')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.hlBody}
          onToggleSubPanel={() => toggleSub('hlBody')}
          onChange={(v) => setUiVal('hlBody', v)}
        />
        {subExpand.hlBody && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="高频增强(身体)" value={uiVal('hlBodyH')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hlBodyH', v)} />
            <ResetSlider label="低频平整(身体)" value={uiVal('hlBodyL')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hlBodyL', v)} />
          </div>
        )}
        <ResetSlider label="五官光影" badge="UI预览" value={uiVal('wuguanGuangying')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('wuguanGuangying', v)} />
        <ResetSlider label="轮廓光影" badge="UI预览" value={uiVal('lunkuoGuangying')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('lunkuoGuangying', v)} />
        <ResetSlider label="匀肤磨皮(面部)" badge="UI预览" value={uiVal('yunfuFace')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('yunfuFace', v)} />
        <ResetSlider label="匀肤磨皮(身体)" badge="UI预览" value={uiVal('yunfuBody')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('yunfuBody', v)} />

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
        <ResetSlider label="皮肤光泽" badge="UI预览" value={uiVal('skinLuster')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinLuster', v)} />
        <ResetSlider label="皮肤高光" badge="UI预览" value={uiVal('skinHighlight')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinHighlight', v)} />
        <ResetSlider label="皮肤阴影" badge="UI预览" value={uiVal('skinShadow')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinShadow', v)} />
        <ResetSlider label="清晰度" badge="UI预览" value={uiVal('skinClarity')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('skinClarity', v)} />
        <ResetSlider label="质感增强(面部)" badge="UI预览" value={uiVal('texEnhanceFace')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('texEnhanceFace', v)} />
        <ResetSlider label="质感增强(身体)" badge="UI预览" value={uiVal('texEnhanceBody')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('texEnhanceBody', v)} />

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
          <div className="text-[11px] text-[#A6A6B0] mb-1.5">肤色选择 (UI预览)</div>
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
              eyeSize: 0,
              eyeDist: 0,
              noseSize: 0,
              mouthSize: 0,
              mouthWidth: 0,
            },
            true,
            'reshape',
          )
        }
      >
        <ResetSlider label="AI面部流畅" badge="内测" value={uiVal('aiFaceFluency')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('aiFaceFluency', v)} />
        <ResetSlider label="AI面部重塑" badge="UI预览" value={uiVal('aiFaceReshape')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('aiFaceReshape', v)} />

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
            <ResetSlider label="颧骨" badge="UI预览" value={uiVal('quangu')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('quangu', v)} />
            <ResetSlider label="颌骨" badge="UI预览" value={uiVal('hegu')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hegu', v)} />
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
            <ResetSlider label="脸宽" badge="UI预览" value={uiVal('faceWidth')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('faceWidth', v)} />
            <ResetSlider label="太阳穴" badge="UI预览" value={uiVal('temple')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('temple', v)} />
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
            <ResetSlider label="垫下巴" badge="UI预览" value={uiVal('dianxiaba')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('dianxiaba', v)} />
            <ResetSlider label="瘦下巴" badge="UI预览" value={uiVal('shouxiaba')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('shouxiaba', v)} />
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
            <LinkedPairSlider label="眼宽" badge="UI预览" value={uiVal('eyeWidth')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeWidth', v)} />
            <LinkedPairSlider label="眼高" badge="UI预览" value={uiVal('eyeHeight')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeHeight', v)} />
            <LinkedPairSlider label="眼倾斜" badge="UI预览" value={uiVal('eyeTilt')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeTilt', v)} />
            <LinkedPairSlider label="开眼角" badge="UI预览" value={uiVal('eyeCornerIn')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeCornerIn', v)} />
            <LinkedPairSlider label="开眼尾" badge="UI预览" value={uiVal('eyeCornerOut')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeCornerOut', v)} />
            <LinkedPairSlider label="眼睑下至" badge="UI预览" value={uiVal('eyeLidDown')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeLidDown', v)} />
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
            <ResetSlider label="鼻长短" badge="UI预览" value={uiVal('noseLen')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('noseLen', v)} />
            <ResetSlider label="鼻尖大小" badge="UI预览" value={uiVal('noseTip')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('noseTip', v)} />
            <ResetSlider label="鼻翼宽度" badge="UI预览" value={uiVal('noseWing')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('noseWing', v)} />
            <ResetSlider label="鼻梁宽度" badge="UI预览" value={uiVal('noseBridge')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('noseBridge', v)} />
            <ResetSlider label="瘦山根" badge="UI预览" value={uiVal('noseRoot')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('noseRoot', v)} />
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
            <ResetSlider label="嘴高低" badge="UI预览" value={uiVal('mouthPos')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('mouthPos', v)} />
            <ResetSlider label="丰上唇" badge="UI预览" value={uiVal('upperLip')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('upperLip', v)} />
            <ResetSlider label="丰下唇" badge="UI预览" value={uiVal('lowerLip')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('lowerLip', v)} />
          </div>
        )}

        {faceSubTab === 'eyebrow' && (
          <div className="space-y-0.5">
            <LinkedPairSlider label="眉高度" badge="UI预览" value={uiVal('browHeight')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('browHeight', v)} />
            <LinkedPairSlider label="眉粗细" badge="UI预览" value={uiVal('browThick')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('browThick', v)} />
            <LinkedPairSlider label="眉长短" badge="UI预览" value={uiVal('browLen')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('browLen', v)} />
            <LinkedPairSlider label="眉倾斜" badge="UI预览" value={uiVal('browTilt')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('browTilt', v)} />
            <LinkedPairSlider label="提眉尾" badge="UI预览" value={uiVal('browTail')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('browTail', v)} />
          </div>
        )}

        <div className="pt-1 border-t border-[#242429]">
          <TuringSwitch
            label="对称液化（适用证件照）"
            badge="UI预览"
            hint="自动对称修正左右脸颊与五官比例"
            checked={uiSw('symLiquify')}
            onChange={(v) => setUiSw('symLiquify', v)}
          />
        </div>
      </AccordionSection>

      {/* 4. 表情管理 */}
      <AccordionSection
        title="表情管理"
        badge="UI预览"
        open={open.expression}
        onToggle={() => toggle('expression')}
      >
        <ResetSlider label="微笑嘴角" value={uiVal('smile')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('smile', v)} />
      </AccordionSection>

      {/* 5. 牙齿美化 */}
      <AccordionSection
        title="牙齿美化"
        open={open.teeth}
        onToggle={() => toggle('teeth')}
        onReset={() =>
          onParamsChange(
            { ...params, teethWhite: 0, teethBrightness: 70, teethDesaturation: 70 },
            true,
            'teeth',
          )
        }
      >
        <ResetSlider
          label="牙齿祛瑕疵"
          badge="UI预览"
          value={uiVal('teethFix')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.teethFix}
          onToggleSubPanel={() => toggleSub('teethFix')}
          onChange={(v) => setUiVal('teethFix', v)}
        />
        {subExpand.teethFix && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <TuringSwitch label="边缘补齐" checked={uiSw('teethEdge')} onChange={(v) => setUiSw('teethEdge', v)} />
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
        <TuringSwitch label="修复" badge="UI预览" checked={uiSw('teethRepair')} onChange={(v) => setUiSw('teethRepair', v)} />
      </AccordionSection>

      {/* 6. 眼睛增强 */}
      <AccordionSection
        title="眼睛增强"
        open={open.eye}
        onToggle={() => toggle('eye')}
        onReset={() => onParamsChange({ ...params, eyeBright: 0, eyeRed: 0 }, true, 'eye')}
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
          label="祛红血丝"
          isAi
          value={params.eyeRed}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, eyeRed: v }, c, 'eyeRed')}
        />
        <LinkedPairSlider label="眼瞳增强" badge="UI预览" value={uiVal('eyePupil')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyePupil', v)} />
        <LinkedPairSlider label="眼白提亮" badge="UI预览" value={uiVal('eyeWhite')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('eyeWhite', v)} />
        <LinkedPairSlider label="祛双眼皮贴" badge="内测" value={uiVal('doubleEyelid')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('doubleEyelid', v)} />
        <ResetSlider label="祛眼镜反光" badge="UI预览" value={uiVal('glassGlare')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('glassGlare', v)} />

        <div className="pt-1.5 space-y-1.5">
          <div className="text-[11px] text-[#A6A6B0]">眼神光 (UI预览)</div>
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
        badge="UI预览"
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
        badge="UI预览"
        open={open.hair}
        onToggle={() => toggle('hair')}
      >
        <ResetSlider label="发缝填充" badge="内测" value={uiVal('hairPart')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairPart', v)} />
        <ResetSlider label="祛人物碎发" value={uiVal('hairFlyPerson')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairFlyPerson', v)} />
        <ResetSlider label="祛背景碎发" value={uiVal('hairFlyBg')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairFlyBg', v)} />
        <ResetSlider
          label="头发柔顺"
          badge="内测"
          value={uiVal('hairSmooth')}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          hasSubPanel
          subPanelOpen={subExpand.hairSmooth}
          onToggleSubPanel={() => toggleSub('hairSmooth')}
          onChange={(v) => setUiVal('hairSmooth', v)}
        />
        {subExpand.hairSmooth && (
          <div className="pl-3 border-l border-[#2A2A32]">
            <ResetSlider label="发丝调整" value={uiVal('hairStrand')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairStrand', v)} />
          </div>
        )}
        <ResetSlider label="发际线" value={uiVal('hairline')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairline', v)} />
        <ResetSlider label="颅顶" value={uiVal('hairCrown')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairCrown', v)} />
        <ResetSlider label="祛白发" value={uiVal('hairGray')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairGray', v)} />
        <ResetSlider label="发色统一" badge="内测" value={uiVal('hairColorUnify')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairColorUnify', v)} />
        <ResetSlider label="头发光泽" value={uiVal('hairGloss')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hairGloss', v)} />
      </AccordionSection>

      {/* 9. 手部美化 */}
      <AccordionSection
        title="手部美化"
        badge="内测"
        open={open.hand}
        onToggle={() => toggle('hand')}
      >
        <ResetSlider label="手部中性灰" badge="UI预览" value={uiVal('handNeutral')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('handNeutral', v)} />
        <ResetSlider label="手部祛青筋" badge="UI预览" value={uiVal('handVeins')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('handVeins', v)} />
      </AccordionSection>

      {/* 10. 全身美型 */}
      <AccordionSection
        title="全身美型"
        open={open.body}
        onToggle={() => toggle('body')}
        onReset={() => onParamsChange({ ...params, bodySlim: 0, longLegs: 0 }, true, 'body')}
      >
        <TuringSwitch
          label="孕肚保护"
          badge="UI预览"
          checked={uiSw('pregnantProtect')}
          onChange={(v) => setUiSw('pregnantProtect', v)}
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
            <ResetSlider label="程度增强" badge="UI预览" value={uiVal('bodySlimInc')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('bodySlimInc', v)} />
          </div>
        )}
        <ResetSlider label="身高" badge="UI预览" value={uiVal('bodyHeight')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('bodyHeight', v)} />
        <ResetSlider label="小头" badge="UI预览" value={uiVal('littleHead')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('littleHead', v)} />
        <ResetSlider label="脖子长度" badge="UI预览" value={uiVal('neckLen')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('neckLen', v)} />
        <LinkedPairSlider label="瘦脖子" badge="UI预览" value={uiVal('slimNeck')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('slimNeck', v)} />
        <LinkedPairSlider label="天鹅颈" badge="UI预览" value={uiVal('swanNeck')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('swanNeck', v)} />
        <LinkedPairSlider label="直角肩" badge="UI预览" value={uiVal('rightShoulder')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('rightShoulder', v)} />
        <ResetSlider label="瘦手臂" badge="UI预览" value={uiVal('slimArm')} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('slimArm', v)} />
        <ResetSlider label="瘦腰" badge="UI预览" value={uiVal('slimWaist')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('slimWaist', v)} />
        <ResetSlider label="美臀" badge="UI预览" value={uiVal('hips')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('hips', v)} />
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
            <ResetSlider label="大腿" badge="UI预览" value={uiVal('thigh')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('thigh', v)} />
            <ResetSlider label="小腿" badge="UI预览" value={uiVal('calf')} min={0} max={100} step={1} defaultValue={0} onChange={(v) => setUiVal('calf', v)} />
          </div>
        )}
      </AccordionSection>
    </div>
  );
};
