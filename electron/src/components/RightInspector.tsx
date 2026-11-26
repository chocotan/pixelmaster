import React, { useState } from 'react';
import {
  SlidersHorizontal,
  Sparkles,
  Layers,
  Crop,
  Eraser,
  ChevronDown,
  ChevronRight,
  RotateCcw,
  Wand2,
} from 'lucide-react';
import type { AdjustParams, AiAnalysisSummary, CurveBank, InspectorTab, RenderFrame } from '../types/editor';
import {
  ADJUSTMENT_GROUPS,
  defaultCurves,
  LOCAL_CONTROLS,
  LOCAL_MASK_TARGETS,
  LOCAL_SEMANTICS,
  PORTRAIT_GROUPS,
  resetGroupDefaults,
  type ControlGroupDef,
} from '../schema/controls';
import { ResetSlider } from './ResetSlider';
import { HistogramPanel } from './HistogramPanel';
import { CurveEditor } from './CurveEditor';
import { HslGrid } from './HslGrid';
import { ColorGradingPanel } from './ColorWheel';
import { PointColorPanel } from './PointColorPanel';

interface RightInspectorProps {
  tab: InspectorTab;
  params: AdjustParams;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  frame: RenderFrame | null;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  hasPhoto: boolean;
  pickingPointColor: boolean;
  onTabChange: (tab: InspectorTab) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onCurvesChange: (next: CurveBank, commit: boolean) => void;
  onLocalCurvesChange: (next: Record<string, CurveBank>, commit: boolean) => void;
  onTogglePickingPointColor: () => void;
  onRunAiAnalysis: () => void;
  onToggleLocalOverlay: (mask: number, semantic: number) => void;
  onAutoStraighten: () => void;
}

const TABS: { id: InspectorTab; label: string; icon: React.ReactNode }[] = [
  { id: 'adjust', label: '调色', icon: <SlidersHorizontal className="w-3.5 h-3.5" /> },
  { id: 'portrait', label: '人像', icon: <Sparkles className="w-3.5 h-3.5" /> },
  { id: 'local', label: '局部', icon: <Layers className="w-3.5 h-3.5" /> },
  { id: 'crop', label: '裁剪', icon: <Crop className="w-3.5 h-3.5" /> },
  { id: 'remove', label: '消除', icon: <Eraser className="w-3.5 h-3.5" /> },
];

const CROP_RATIOS = [
  { kind: 'free', label: '自由' },
  { kind: 'original', label: '原比例' },
  { kind: 'square', label: '1:1' },
  { kind: 'fourThree', label: '4:3' },
  { kind: 'threeTwo', label: '3:2' },
  { kind: 'fourFive', label: '4:5' },
  { kind: 'sixteenNine', label: '16:9' },
] as const;

export const RightInspector: React.FC<RightInspectorProps> = ({
  tab,
  params,
  curves,
  localCurves,
  frame,
  aiSummary,
  aiBusy,
  hasPhoto,
  pickingPointColor,
  onTabChange,
  onParamsChange,
  onCurvesChange,
  onLocalCurvesChange,
  onTogglePickingPointColor,
  onRunAiAnalysis,
  onToggleLocalOverlay,
  onAutoStraighten,
}) => {
  const [openGroups, setOpenGroups] = useState<Record<string, boolean>>(() => {
    const map: Record<string, boolean> = {};
    for (const g of [...ADJUSTMENT_GROUPS, ...PORTRAIT_GROUPS]) {
      map[g.id] = Boolean(g.defaultOpen);
    }
    map.curves = true;
    map.hsl = false;
    map.grading = false;
    map.pointColor = false;
    return map;
  });
  const [showOverlay, setShowOverlay] = useState(false);

  const renderGroup = (group: ControlGroupDef) => {
    const open = openGroups[group.id] ?? true;
    return (
      <section key={group.id} className="border border-[#272731] rounded-lg bg-[#1A1A20] overflow-hidden">
        <div
          onClick={() => setOpenGroups((prev) => ({ ...prev, [group.id]: !open }))}
          className="flex items-center justify-between px-2.5 py-2 cursor-pointer hover:bg-[#22222A] select-none"
        >
          <div className="flex items-center gap-1.5 text-xs font-medium text-[#ECECEF]">
            {open ? (
              <ChevronDown className="w-3.5 h-3.5 text-[#8B8B98]" />
            ) : (
              <ChevronRight className="w-3.5 h-3.5 text-[#8B8B98]" />
            )}
            <span>{group.title}</span>
          </div>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              const next = resetGroupDefaults(params, group);
              onParamsChange(group.id === 'hdr' ? { ...next, hdrEnabled: false } : next, true, group.id);
            }}
            className="text-[#787886] hover:text-[#FFDD4C] p-0.5"
            title="重置本组参数"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
        {open && (
          <div className="px-2.5 pb-2 pt-0.5 border-t border-[#23232C]">
            {group.id === 'hdr' && (
              <label className="flex items-center justify-between py-1.5 text-xs text-[#D2D2DA] border-b border-[#262630] mb-1 cursor-pointer select-none">
                <span>启用 HDR 图像渲染管线</span>
                <input
                  type="checkbox"
                  checked={params.hdrEnabled}
                  onChange={(e) =>
                    onParamsChange({ ...params, hdrEnabled: e.target.checked }, true, 'hdrEnabled')
                  }
                  className="accent-[#FFDD4C]"
                />
              </label>
            )}
            {group.controls.map((ctrl) => (
              <ResetSlider
                key={ctrl.id}
                label={ctrl.label}
                value={ctrl.get(params)}
                min={ctrl.min}
                max={ctrl.max}
                step={ctrl.step}
                defaultValue={ctrl.defaultValue}
                unit={ctrl.unit}
                isAi={ctrl.isAi}
                trackColors={ctrl.trackColors}
                onChange={(val, commit) => onParamsChange(ctrl.set(params, val), commit, ctrl.id)}
              />
            ))}
          </div>
        )}
      </section>
    );
  };

  return (
    <aside className="w-[344px] bg-[#17171C] border-l border-[#2B2B35] flex flex-col shrink-0">
      <div className="grid grid-cols-5 border-b border-[#2B2B35] bg-[#141418] select-none">
        {TABS.map((t) => {
          const active = tab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => onTabChange(t.id)}
              className={`py-2.5 flex flex-col items-center gap-1 text-[11px] border-b-2 transition ${
                active
                  ? 'border-[#FFDD4C] text-[#FFDD4C] bg-[#1D1D24]'
                  : 'border-transparent text-[#8B8B98] hover:text-[#ECECEF]'
              }`}
            >
              {t.icon}
              <span>{t.label}</span>
            </button>
          );
        })}
      </div>

      <div className="flex-1 overflow-y-auto p-2.5 space-y-2.5">
        {frame && (
          <HistogramPanel
            histR={frame.histR}
            histG={frame.histG}
            histB={frame.histB}
            histLuma={frame.histLuma}
          />
        )}

        {tab === 'adjust' && (
          <>
            {ADJUSTMENT_GROUPS.slice(0, 2).map(renderGroup)}

            <section className="border border-[#272731] rounded-lg bg-[#1A1A20] overflow-hidden">
              <div
                onClick={() => setOpenGroups((p) => ({ ...p, curves: !p.curves }))}
                className="flex items-center justify-between px-2.5 py-2 cursor-pointer hover:bg-[#22222A]"
              >
                <div className="flex items-center gap-1.5 text-xs font-medium">
                  {openGroups.curves ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#8B8B98]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#8B8B98]" />
                  )}
                  <span>影调曲线</span>
                </div>
              </div>
              {openGroups.curves && (
                <div className="px-2 pb-2">
                  <CurveEditor curves={curves} onChange={onCurvesChange} />
                </div>
              )}
            </section>

            {ADJUSTMENT_GROUPS.slice(2, 3).map(renderGroup)}

            <section className="border border-[#272731] rounded-lg bg-[#1A1A20] overflow-hidden">
              <div
                onClick={() => setOpenGroups((p) => ({ ...p, hsl: !p.hsl }))}
                className="flex items-center justify-between px-2.5 py-2 cursor-pointer hover:bg-[#22222A]"
              >
                <div className="flex items-center gap-1.5 text-xs font-medium">
                  {openGroups.hsl ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#8B8B98]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#8B8B98]" />
                  )}
                  <span>HSL 混色器 (8 色域)</span>
                </div>
              </div>
              {openGroups.hsl && (
                <div className="px-2 pb-2">
                  <HslGrid
                    params={params}
                    onChange={(next, commit) => onParamsChange(next, commit, 'hsl')}
                  />
                </div>
              )}
            </section>

            <section className="border border-[#272731] rounded-lg bg-[#1A1A20] overflow-hidden">
              <div
                onClick={() => setOpenGroups((p) => ({ ...p, grading: !p.grading }))}
                className="flex items-center justify-between px-2.5 py-2 cursor-pointer hover:bg-[#22222A]"
              >
                <div className="flex items-center gap-1.5 text-xs font-medium">
                  {openGroups.grading ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#8B8B98]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#8B8B98]" />
                  )}
                  <span>色彩分级 (三向色轮)</span>
                </div>
              </div>
              {openGroups.grading && (
                <div className="px-2 pb-2">
                  <ColorGradingPanel
                    params={params}
                    onChange={(next, commit) => onParamsChange(next, commit, 'colorGrading')}
                  />
                </div>
              )}
            </section>

            <section className="border border-[#272731] rounded-lg bg-[#1A1A20] overflow-hidden">
              <div
                onClick={() => setOpenGroups((p) => ({ ...p, pointColor: !p.pointColor }))}
                className="flex items-center justify-between px-2.5 py-2 cursor-pointer hover:bg-[#22222A]"
              >
                <div className="flex items-center gap-1.5 text-xs font-medium">
                  {openGroups.pointColor ? (
                    <ChevronDown className="w-3.5 h-3.5 text-[#8B8B98]" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5 text-[#8B8B98]" />
                  )}
                  <span>点颜色 (吸管局部调色)</span>
                </div>
              </div>
              {openGroups.pointColor && (
                <div className="px-2 pb-2">
                  <PointColorPanel
                    params={params}
                    picking={pickingPointColor}
                    hasPhoto={hasPhoto}
                    onTogglePicking={onTogglePickingPointColor}
                    onChange={(next, commit) => onParamsChange(next, commit, 'pointColor')}
                  />
                </div>
              )}
            </section>

            {ADJUSTMENT_GROUPS.slice(3).map(renderGroup)}
          </>
        )}

        {tab === 'portrait' && (
          <>
            <div className="bg-[#141418] border border-[#2B2B35] rounded-lg p-2.5 space-y-2">
              <div className="flex items-center justify-between">
                <div className="text-xs font-medium text-[#ECECEF]">AI 人脸与姿态识别</div>
                <button
                  type="button"
                  disabled={!hasPhoto || aiBusy}
                  onClick={onRunAiAnalysis}
                  className="px-2.5 py-1 rounded bg-[#2D2818] hover:bg-[#3A331E] disabled:opacity-40 border border-[#6E5F28] text-[#FFDD4C] text-[11px] flex items-center gap-1"
                >
                  <Wand2 className="w-3 h-3" />
                  <span>{aiBusy ? '分析中...' : aiSummary ? '重新分析' : '分析当前照片'}</span>
                </button>
              </div>
              <div className="text-[11px] text-[#8B8B98]">
                {aiSummary ? (
                  <span className="text-[#7ED496]">
                    已识别 {aiSummary.facesCount} 张人脸 · {aiSummary.posesCount} 个人体姿态
                  </span>
                ) : (
                  '未运行 AI 分析：皮肤/塑形/AI 瘦身前请点击右侧分析'
                )}
              </div>
              {aiSummary && aiSummary.facesCount > 0 && (
                <div className="flex items-center gap-2 pt-1">
                  <span className="text-[11px] text-[#A2A2AD]">作用目标：</span>
                  <select
                    value={Math.round(params.activeFace)}
                    onChange={(e) =>
                      onParamsChange(
                        { ...params, activeFace: Number.parseInt(e.target.value, 10) },
                        true,
                        'activeFace',
                      )
                    }
                    className="flex-1 bg-[#1E1E25] border border-[#30303C] rounded px-2 py-1 text-xs text-[#ECECEF]"
                  >
                    <option value={-1}>全部人脸 ({aiSummary.facesCount})</option>
                    {Array.from({ length: aiSummary.facesCount }).map((_, idx) => (
                      <option key={idx} value={idx}>
                        人脸 #{idx + 1}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {PORTRAIT_GROUPS.map(renderGroup)}
          </>
        )}

        {tab === 'local' && (
          <div className="space-y-2.5">
            <div className="bg-[#141418] border border-[#2B2B35] rounded-lg p-2.5 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium">选区与语义遮罩</span>
                <button
                  type="button"
                  onClick={() => {
                    const nextShow = !showOverlay;
                    setShowOverlay(nextShow);
                    onToggleLocalOverlay(
                      nextShow ? Math.max(0, Math.round(params.ltMask) - 1) : -1,
                      Math.round(params.ltSemantic),
                    );
                  }}
                  className={`px-2 py-0.5 rounded text-[10px] border ${
                    showOverlay
                      ? 'border-[#FF5555] bg-[#FF5555]/20 text-[#FF8888]'
                      : 'border-[#30303A] bg-[#1E1E24] text-[#9E9EAA]'
                  }`}
                >
                  {showOverlay ? '隐藏红膜预览' : '显示红膜预览'}
                </button>
              </div>
              <select
                value={Math.round(params.ltMask)}
                onChange={(e) => {
                  const val = Number.parseInt(e.target.value, 10);
                  onParamsChange({ ...params, ltMask: val }, true, 'ltMask');
                  if (showOverlay && val > 0) {
                    onToggleLocalOverlay(val - 1, Math.round(params.ltSemantic));
                  }
                }}
                className="w-full bg-[#1E1E25] border border-[#30303C] rounded px-2 py-1.5 text-xs"
              >
                {LOCAL_MASK_TARGETS.map((m) => (
                  <option key={m.value} value={m.value}>
                    {m.label}
                  </option>
                ))}
              </select>
              <select
                value={Math.round(params.ltSemantic)}
                onChange={(e) => {
                  const val = Number.parseInt(e.target.value, 10);
                  onParamsChange({ ...params, ltSemantic: val }, true, 'ltSemantic');
                  if (showOverlay && params.ltMask > 0) {
                    onToggleLocalOverlay(Math.round(params.ltMask) - 1, val);
                  }
                }}
                className="w-full bg-[#1E1E25] border border-[#30303C] rounded px-2 py-1.5 text-xs"
              >
                {LOCAL_SEMANTICS.map((s) => (
                  <option key={s.value} value={s.value}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="border border-[#272731] rounded-lg bg-[#1A1A20] p-2.5">
              {LOCAL_CONTROLS.map((ctrl) => (
                <ResetSlider
                  key={ctrl.id}
                  label={ctrl.label}
                  value={ctrl.get(params)}
                  min={ctrl.min}
                  max={ctrl.max}
                  step={ctrl.step}
                  defaultValue={ctrl.defaultValue}
                  unit={ctrl.unit}
                  onChange={(val, commit) => onParamsChange(ctrl.set(params, val), commit, ctrl.id)}
                />
              ))}
            </div>

            {Math.round(params.ltMask) > 0 && (
              <div className="border border-[#272731] rounded-lg bg-[#1A1A20] p-2.5 space-y-1.5">
                <div className="text-xs font-medium text-[#ECECEF]">
                  局部影调曲线 ·{' '}
                  {LOCAL_MASK_TARGETS.find((m) => m.value === Math.round(params.ltMask))?.label ?? ''}
                </div>
                <CurveEditor
                  curves={localCurves[String(Math.round(params.ltMask) - 1)] ?? defaultCurves()}
                  onChange={(nextBank, commit) =>
                    onLocalCurvesChange(
                      { ...localCurves, [String(Math.round(params.ltMask) - 1)]: nextBank },
                      commit,
                    )
                  }
                />
              </div>
            )}
          </div>
        )}

        {tab === 'crop' && (
          <div className="bg-[#1A1A20] border border-[#272731] rounded-lg p-3 space-y-3">
            <div>
              <div className="text-xs font-medium mb-2">裁切比例</div>
              <div className="grid grid-cols-3 gap-1.5">
                {CROP_RATIOS.map((r) => (
                  <button
                    key={r.kind}
                    type="button"
                    onClick={() =>
                      onParamsChange(
                        { ...params, crop: { ...params.crop, aspect: { kind: r.kind } } },
                        true,
                        'crop',
                      )
                    }
                    className={`py-1.5 rounded text-xs border ${
                      params.crop.aspect.kind === r.kind
                        ? 'border-[#FFDD4C] bg-[#2D2818] text-[#FFDD4C]'
                        : 'border-[#2E2E3A] bg-[#141418] text-[#D2D2DA]'
                    }`}
                  >
                    {r.label}
                  </button>
                ))}
              </div>
            </div>

            <ResetSlider
              label="水平校正角度"
              value={params.crop.straighten}
              min={-45}
              max={45}
              step={0.1}
              defaultValue={0}
              unit="°"
              onChange={(val, commit) =>
                onParamsChange(
                  { ...params, crop: { ...params.crop, straighten: val } },
                  commit,
                  'crop',
                )
              }
            />

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={onAutoStraighten}
                className="py-1.5 rounded bg-[#2D2818] border border-[#6E5F28] text-[#FFDD4C] text-xs"
              >
                AI 自动水平校正
              </button>
              <button
                type="button"
                onClick={() =>
                  onParamsChange(
                    {
                      ...params,
                      crop: {
                        ...params.crop,
                        quarterTurns: (params.crop.quarterTurns + 1) % 4,
                      },
                    },
                    true,
                    'crop',
                  )
                }
                className="py-1.5 rounded bg-[#23232C] border border-[#323240] text-xs"
              >
                旋转 90° ({params.crop.quarterTurns * 90}°)
              </button>
              <button
                type="button"
                onClick={() =>
                  onParamsChange(
                    { ...params, crop: { ...params.crop, flipH: !params.crop.flipH } },
                    true,
                    'crop',
                  )
                }
                className={`py-1.5 rounded border text-xs ${
                  params.crop.flipH
                    ? 'border-[#FFDD4C] bg-[#2D2818] text-[#FFDD4C]'
                    : 'border-[#323240] bg-[#23232C]'
                }`}
              >
                水平翻转
              </button>
              <button
                type="button"
                onClick={() =>
                  onParamsChange(
                    {
                      ...params,
                      crop: {
                        rect: { x: 0, y: 0, width: 1, height: 1 },
                        aspect: { kind: 'free' },
                        quarterTurns: 0,
                        straighten: 0,
                        flipH: false,
                        flipV: false,
                      },
                    },
                    true,
                    'crop',
                  )
                }
                className="py-1.5 rounded bg-[#23232C] border border-[#323240] text-xs text-[#E06C6A]"
              >
                重置裁剪
              </button>
            </div>
          </div>
        )}

        {tab === 'remove' && (
          <div className="bg-[#1A1A20] border border-[#272731] rounded-lg p-3 space-y-2.5 text-xs text-[#A2A2AD]">
            <div className="font-medium text-[#ECECEF]">AI 污点消除画笔</div>
            <p className="leading-relaxed">
              当前处于消除工具视图：直接在中央画布上点击污点或瑕疵位置，即可调用引擎 `apply_remove_operation` 进行无痕修补。
            </p>
          </div>
        )}
      </div>
    </aside>
  );
};
