import React, { useState } from 'react';
import { Paintbrush } from 'lucide-react';
import type { AdjustParams } from '../../types/editor';
import type { EditorHistoryState } from '../../state/history';
import {
  ID_BG_COLORS,
  SKY_CATEGORIES,
  SKY_PRESETS,
  type TuringUiState,
} from '../../state/turingUiState';
import { ResetSlider, TuringSwitch } from '../ResetSlider';
import { AccordionSection, ClearSectionIcon } from './InspectorCommon';

// ======================== 衣服调整 Tab ========================
export const ClothesTab: React.FC<{
  params: AdjustParams;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
}> = ({ params, onParamsChange }) => (
  <div className="p-3 space-y-2">
    <div className="flex items-center justify-between pb-1">
      <h2 className="text-xs font-semibold text-[#F2F2F5]">衣服调整</h2>
      <ClearSectionIcon
        onClick={() =>
          onParamsChange(
            { ...params, retouchClothesDetail: 0, retouchClothesCoarse: 0 },
            true,
            'clothes',
          )
        }
      />
    </div>
    <ResetSlider
      label="祛细褶皱"
      isAi
      value={params.retouchClothesDetail}
      min={0}
      max={100}
      step={1}
      defaultValue={0}
      onChange={(v, c) =>
        onParamsChange({ ...params, retouchClothesDetail: v }, c, 'retouchClothesDetail')
      }
    />
    <ResetSlider
      label="祛粗褶皱"
      isAi
      value={params.retouchClothesCoarse}
      min={0}
      max={100}
      step={1}
      defaultValue={0}
      onChange={(v, c) =>
        onParamsChange({ ...params, retouchClothesCoarse: v }, c, 'retouchClothesCoarse')
      }
    />
  </div>
);

// ======================== 背景 Tab ========================
export const BackgroundTab: React.FC<{
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onOpenBgBrush: () => void;
}> = ({ turingUi, onUpdateTuringUi, onOpenBgBrush }) => {
  const [open, setOpen] = useState({ adjust: true, id: false, sky: false });

  return (
    <div className="flex flex-col">
      <div className="px-3 py-2.5 border-b border-[#25252A] flex items-center justify-between">
        <h2 className="text-xs font-semibold text-[#F2F2F5]">背景</h2>
      </div>

      {/* 1. 背景调整 */}
      <AccordionSection
        title="背景调整"
        open={open.adjust}
        onToggle={() => setOpen((p) => ({ ...p, adjust: !p.adjust }))}
        rightSlot={
          <ClearSectionIcon
            onClick={() =>
              onUpdateTuringUi({
                bgSolidLeak: false,
                bgSolidBlemish: false,
                bgSolidBlemishStrength: 50,
                bgSolidSmooth: false,
              })
            }
          />
        }
      >
        <TuringSwitch
          label="纯色背景祛穿帮"
          hint="自动修复影棚纯色背景边缘穿帮或背景纸边界"
          checked={turingUi.bgSolidLeak}
          onChange={(v) => onUpdateTuringUi({ bgSolidLeak: v })}
        />
        <TuringSwitch
          label="纯色背景祛瑕疵"
          hint="自动消除纯色背景上的褶皱、污渍与脚印"
          checked={turingUi.bgSolidBlemish}
          onChange={(v) => onUpdateTuringUi({ bgSolidBlemish: v })}
        />
        {turingUi.bgSolidBlemish && (
          <ResetSlider
            label="祛瑕疵强度"
            value={turingUi.bgSolidBlemishStrength}
            min={0}
            max={100}
            step={1}
            defaultValue={50}
            onChange={(v) => onUpdateTuringUi({ bgSolidBlemishStrength: v })}
          />
        )}
        <TuringSwitch
          label="纯色背景平滑"
          checked={turingUi.bgSolidSmooth}
          onChange={(v) => onUpdateTuringUi({ bgSolidSmooth: v })}
        />
        <button
          type="button"
          onClick={onOpenBgBrush}
          className="mt-1.5 w-full h-8 px-3 rounded bg-[#222227] hover:bg-[#2C2C33] border border-[#2F2F38] text-xs text-[#E4E4EA] flex items-center justify-between transition"
        >
          <span className="flex items-center gap-2">
            <Paintbrush className="w-3.5 h-3.5 text-[#E4E4EA]" />
            <span>背景修复笔</span>
          </span>
          <span className="text-[#8E8E98]">›</span>
        </button>
      </AccordionSection>

      {/* 2. 证件照换背景 */}
      <AccordionSection
        title="证件照换背景"
        open={open.id}
        onToggle={() => setOpen((p) => ({ ...p, id: !p.id }))}
        rightSlot={
          <ClearSectionIcon
            onClick={() =>
              onUpdateTuringUi({ bgIdColor: 'none', bgIdEdge: 100, bgIdOpacity: 100 })
            }
          />
        }
      >
        <div className="space-y-2.5 pt-1">
          <div className="grid grid-cols-2 bg-[#121214] border border-[#26262C] rounded p-0.5">
            {(['recommended', 'mine'] as const).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => onUpdateTuringUi({ bgIdTab: t })}
                className={`py-1 rounded text-[11px] ${
                  turingUi.bgIdTab === t ? 'bg-[#2C2C33] text-white' : 'text-[#8C8C96]'
                }`}
              >
                {t === 'recommended' ? '推荐' : '我的'}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-4 gap-1.5">
            {ID_BG_COLORS.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => onUpdateTuringUi({ bgIdColor: c.id })}
                className={`rounded border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                  turingUi.bgIdColor === c.id ? 'border-[#EE2B5B]' : 'border-[#26262C]'
                }`}
              >
                <div
                  className="w-full aspect-square rounded flex items-center justify-center text-[#7E7E8A]"
                  style={{ background: c.bg }}
                >
                  {'isNone' in c && c.isNone ? '⊘' : null}
                </div>
                <span className="text-[10px] text-[#C4C4CE] truncate w-full text-center">
                  {c.label}
                </span>
              </button>
            ))}
          </div>

          <div className="space-y-1">
            <div className="text-[11px] text-[#A6A6B0]">抠像保留范围</div>
            <select
              value={turingUi.bgIdMattingScope}
              onChange={(e) => onUpdateTuringUi({ bgIdMattingScope: e.target.value })}
              className="w-full h-7 bg-[#121214] border border-[#2C2C34] rounded px-2 text-xs text-[#E4E4EA] outline-none"
            >
              <option value="主体+关联物品">主体+关联物品</option>
              <option value="仅人物主体">仅人物主体</option>
              <option value="发丝精细保留">发丝精细保留</option>
            </select>
          </div>

          <ResetSlider
            label="边缘调整"
            value={turingUi.bgIdEdge}
            min={0}
            max={100}
            step={1}
            defaultValue={100}
            onChange={(v) => onUpdateTuringUi({ bgIdEdge: v })}
          />
          <ResetSlider
            label="不透明度"
            value={turingUi.bgIdOpacity}
            min={0}
            max={100}
            step={1}
            defaultValue={100}
            onChange={(v) => onUpdateTuringUi({ bgIdOpacity: v })}
          />
        </div>
      </AccordionSection>

      {/* 3. 换天空 */}
      <AccordionSection
        title="换天空"
        open={open.sky}
        onToggle={() => setOpen((p) => ({ ...p, sky: !p.sky }))}
        rightSlot={
          <ClearSectionIcon
            onClick={() =>
              onUpdateTuringUi({
                bgSkyId: 'none',
                bgSkyPosX: 0,
                bgSkyPosY: 0,
                bgSkyFlipH: false,
                bgSkyEdge: 0,
                bgSkyTemp: 0,
                bgSkySat: 0,
                bgSkyBright: 0,
                bgSkyBlur: 0,
                bgSkyOpacity: 100,
                bgSkyFgColor: 0,
                bgSkySubjColor: 0,
              })
            }
          />
        }
      >
        <div className="space-y-2.5 pt-1">
          <div className="grid grid-cols-2 bg-[#121214] border border-[#26262C] rounded p-0.5">
            {(['recommended', 'mine'] as const).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => onUpdateTuringUi({ bgSkyTab: t })}
                className={`py-1 rounded text-[11px] ${
                  turingUi.bgSkyTab === t ? 'bg-[#2C2C33] text-white' : 'text-[#8C8C96]'
                }`}
              >
                {t === 'recommended' ? '推荐' : '我的'}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap gap-1">
            {SKY_CATEGORIES.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => onUpdateTuringUi({ bgSkyCategory: cat })}
                className={`px-2 py-0.5 rounded text-[10px] border ${
                  turingUi.bgSkyCategory === cat
                    ? 'border-[#ECECEF] bg-[#2B2B32] text-white'
                    : 'border-[#26262C] bg-[#141416] text-[#8E8E98]'
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-4 gap-1.5 max-h-48 overflow-y-auto">
            <button
              type="button"
              onClick={() => onUpdateTuringUi({ bgSkyId: 'none' })}
              className={`rounded border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                turingUi.bgSkyId === 'none' ? 'border-[#EE2B5B]' : 'border-[#26262C]'
              }`}
            >
              <div className="w-full aspect-square rounded bg-[#1E1E22] flex items-center justify-center text-[#7E7E8A]">
                ⊘
              </div>
              <span className="text-[10px] text-[#C4C4CE]">无</span>
            </button>
            {(SKY_PRESETS[turingUi.bgSkyCategory] ?? []).map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => onUpdateTuringUi({ bgSkyId: item.id })}
                className={`rounded border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                  turingUi.bgSkyId === item.id ? 'border-[#EE2B5B]' : 'border-[#26262C]'
                }`}
              >
                <div className="w-full aspect-square rounded" style={{ background: item.gradient }} />
                <span className="text-[10px] text-[#C4C4CE] truncate w-full text-center">
                  {item.name}
                </span>
              </button>
            ))}
          </div>

          <div className="text-[11px] font-medium text-[#E4E4EA] pt-1">天空调整</div>
          <ResetSlider label="水平位置" value={turingUi.bgSkyPosX} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyPosX: v })} />
          <ResetSlider label="垂直位置" value={turingUi.bgSkyPosY} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyPosY: v })} />
          <TuringSwitch label="水平翻转天空" checked={turingUi.bgSkyFlipH} onChange={(v) => onUpdateTuringUi({ bgSkyFlipH: v })} />
          <ResetSlider label="边缘过渡" value={turingUi.bgSkyEdge} min={0} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyEdge: v })} />
          <ResetSlider
            label="色温"
            value={turingUi.bgSkyTemp}
            min={-100}
            max={100}
            step={1}
            defaultValue={0}
            trackColors={['#4B7BE5', '#8C8C96', '#F5A623']}
            onChange={(v) => onUpdateTuringUi({ bgSkyTemp: v })}
          />
          <ResetSlider label="饱和度" value={turingUi.bgSkySat} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkySat: v })} />
          <ResetSlider label="亮度" value={turingUi.bgSkyBright} min={-100} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyBright: v })} />
          <ResetSlider label="天空虚化" value={turingUi.bgSkyBlur} min={0} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyBlur: v })} />
          <ResetSlider label="不透明度" value={turingUi.bgSkyOpacity} min={0} max={100} step={1} defaultValue={100} onChange={(v) => onUpdateTuringUi({ bgSkyOpacity: v })} />

          <div className="text-[11px] font-medium text-[#E4E4EA] pt-1">前景调整</div>
          <ResetSlider label="前景色彩（偏向天空）" value={turingUi.bgSkyFgColor} min={0} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkyFgColor: v })} />
          <ResetSlider label="主体色彩（偏向天空）" value={turingUi.bgSkySubjColor} min={0} max={100} step={1} defaultValue={0} onChange={(v) => onUpdateTuringUi({ bgSkySubjColor: v })} />
        </div>
      </AccordionSection>
    </div>
  );
};

// ======================== 历史记录 Tab ========================
export const HistoryTab: React.FC<{
  history?: EditorHistoryState;
  onJumpHistory: (cursor: number) => void;
}> = ({ history, onJumpHistory }) => {
  const steps = history?.steps ?? [];
  const cursor = history?.cursor ?? 0;

  return (
    <div className="flex flex-col h-full">
      <div className="px-3 py-2.5 border-b border-[#25252A]">
        <h2 className="text-xs font-semibold text-[#F2F2F5]">历史记录</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
        {steps.length === 0 ? (
          <div className="px-2 py-2 text-xs text-[#EE2B5B]">原图</div>
        ) : (
          steps.map((step, idx) => {
            const active = idx === cursor;
            return (
              <button
                key={`${idx}-${step.label}`}
                type="button"
                onClick={() => onJumpHistory(idx)}
                className={`w-full px-2.5 py-1.5 rounded text-left text-xs flex items-center justify-between transition ${
                  active
                    ? 'bg-[#26181E] text-[#EE2B5B] font-medium'
                    : idx > cursor
                      ? 'text-[#5C5C66] hover:bg-[#202024]'
                      : 'text-[#C8C8D2] hover:bg-[#202024]'
                }`}
              >
                <span className="truncate">{idx === 0 ? '原图' : step.label}</span>
                {idx > 0 && <span className="text-[10px] text-[#6E6E78] font-mono">#{idx}</span>}
              </button>
            );
          })
        )}
      </div>
    </div>
  );
};
