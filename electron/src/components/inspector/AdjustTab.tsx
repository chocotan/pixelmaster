import React, { useState } from 'react';
import { Layers /* , Lock, MousePointer, PenTool, Sparkles */ } from 'lucide-react';
import type {
  AdjustParams,
  AdjustSubMode,
  AiAnalysisSummary,
  CurveBank,
  DcpProfileInfo,
  LoadedPhotoInfo,
  RenderFrame,
} from '../../types/editor';
import { defaultCurves } from '../../schema/controls';
import {
  // FILTER_CATEGORIES,
  // FILTER_PRESETS,
  type TuringUiState,
} from '../../state/turingUiState';
import {
  listActiveAiMaskRecords,
  type CustomMaskGeometry,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  LOCAL_FIELD_KEYS,
} from '../../state/customMasks';
import { ResetSlider, TuringSwitch } from '../ResetSlider';
import { HistogramPanel } from '../HistogramPanel';
import { CameraProfilePanel } from '../CameraProfilePanel';
import { CurveEditor } from '../CurveEditor';
import { HslGrid } from '../HslGrid';
// import { ColorGradingPanel } from '../ColorWheel';
// import { PointColorPanel, writeActivePointColors } from '../PointColorPanel';
import { AccordionSection } from './InspectorCommon';
import { LocalMaskSection } from './LocalMaskSection';

interface AdjustTabProps {
  params: AdjustParams;
  activeMeta: LoadedPhotoInfo | null;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  frame: RenderFrame | null;
  originalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  hasPhoto: boolean;
  pointPicking: boolean;
  subMode: AdjustSubMode;
  customMaskUi: CustomMaskUiState;
  dcpProfilePath: string | null;
  dcpProfiles: DcpProfileInfo[];
  dcpDirs: string[];
  dcpBusy: boolean;
  turingUi: TuringUiState;
  onSubModeChange: (mode: AdjustSubMode) => void;
  onRunAiAnalysis: () => void;
  onPreviewAiMaskOverlay: (
    target: { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' } | null,
  ) => void;
  onUpdateCustomMaskUi: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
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
  onResetLocalRecord: (record: number) => void;
  onDeleteAllMasks: () => void;
  onSelectAiScope: (personSlot: number, semanticId: number) => void;
  onSelectOtherTarget: (target: 'bg' | 'shadows' | 'midtones' | 'highlights') => void;
  onCreateCustomSlot: (initialTool: CustomMaskToolKind) => void;
  onDeleteCustomSlot: (slot: number) => void;
  onDeleteCustomComponent: (slot: number, compIdx: number) => void;
  onCommitDirectGeometry: (slot: number, geometry: CustomMaskGeometry) => void;
  onLocalCurveRecordChange: (record: number, nextBank: CurveBank, commit: boolean) => void;
  onToggleMaskOverlay: (show: boolean) => void;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onTogglePointPicking: () => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onCurvesChange: (next: CurveBank, commit: boolean) => void;
  onSelectBuiltinProfile: (profileId: number) => void;
  onSelectDcpProfile: (dcpPath: string) => void;
  onProfileAmountChange: (amount: number, commit: boolean) => void;
  onImportDcpFiles: () => void;
  onAddDcpDir: () => void;
  onRemoveDcpDir: (dir: string) => void;
}

/* const SELECTIVE_COLORS = [
  { id: 0, label: '红色', hex: '#E03232' },
  { id: 1, label: '黄色', hex: '#E5CA2B' },
  { id: 2, label: '绿色', hex: '#43B84B' },
  { id: 3, label: '青色', hex: '#38C2CF' },
  { id: 4, label: '蓝色', hex: '#3A74E8' },
  { id: 5, label: '洋红', hex: '#D642D6' },
  { id: 6, label: '白色', hex: '#F2F2F5' },
  { id: 7, label: '中性色', hex: '#7D7D84' },
  { id: 8, label: '黑色', hex: '#141416' },
]; */

export const AdjustTab: React.FC<AdjustTabProps> = ({
  params,
  activeMeta,
  aiSummary,
  aiBusy,
  faceThumbnails,
  curves,
  localCurves,
  frame,
  originalHist,
  hasPhoto,
  pointPicking,
  subMode,
  customMaskUi,
  dcpProfilePath,
  dcpProfiles,
  dcpDirs,
  dcpBusy,
  turingUi,
  onSubModeChange,
  onRunAiAnalysis,
  onPreviewAiMaskOverlay,
  onUpdateCustomMaskUi,
  onLocalFieldChange,
  onLocalHslChange,
  onResetLocalRecord,
  onDeleteAllMasks,
  onSelectAiScope,
  onSelectOtherTarget,
  onCreateCustomSlot,
  onDeleteCustomSlot,
  onDeleteCustomComponent,
  onCommitDirectGeometry,
  onLocalCurveRecordChange,
  onToggleMaskOverlay,
  onUpdateTuringUi,
  onTogglePointPicking,
  onParamsChange,
  onCurvesChange,
  onSelectBuiltinProfile,
  onSelectDcpProfile,
  onProfileAmountChange,
  onImportDcpFiles,
  onAddDcpDir,
  onRemoveDcpDir,
}) => {
  // const [aiExpand, setAiExpand] = useState(false);
  // const [aiMatchModal, setAiMatchModal] = useState(false);
  const [curveTab, setCurveTab] = useState<'param' | number>(0);
  const [hoverParamRegion, setHoverParamRegion] = useState<number | null>(null);
  const [open, setOpen] = useState<Record<string, boolean>>({
    profile: false,
    filter: false,
    color: true,
    tone: true,
    curves: false,
    hsl: false,
    selective: false,
    pointColor: false,
    warper: false,
    wheel: false,
    detail: false,
    grain: false,
    vignette: false,
    fx: false,
    lens: false,
    calibration: false,
  });

  const toggle = (k: string) => setOpen((p) => ({ ...p, [k]: !p[k] }));
  /* const selectiveCur = turingUi.selectiveColorValues[turingUi.selectiveColorTarget] ?? [0, 0, 0, 0];

  const updateSelective = (compIdx: 0 | 1 | 2 | 3, val: number) => {
    const prev = turingUi.selectiveColorValues[turingUi.selectiveColorTarget] ?? [0, 0, 0, 0];
    const nextRow: [number, number, number, number] = [...prev] as [number, number, number, number];
    nextRow[compIdx] = val;
    onUpdateTuringUi({
      selectiveColorValues: {
        ...turingUi.selectiveColorValues,
        [turingUi.selectiveColorTarget]: nextRow,
      },
    });
  }; */

  return (
    <div className="flex flex-col">
      {/* Header + Histogram + Full/Local segmented switch */}
      <div className="p-3 space-y-2.5 border-b border-[#25252A]">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-[#F2F2F5]">图像调整</h2>
          {frame && (
            <span className="text-[10px] font-mono text-[#6E6E78]">{frame.gpuMs.toFixed(1)} ms</span>
          )}
        </div>

        <HistogramPanel
          histR={frame?.histR ?? []}
          histG={frame?.histG ?? []}
          histB={frame?.histB ?? []}
          histLuma={frame?.histLuma ?? []}
        />

        <div className="flex items-center gap-1.5">
          <div className="flex-1 grid grid-cols-2 bg-[#121214] border border-[#26262C] rounded p-0.5">
            <button
              type="button"
              onClick={() => {
                onSubModeChange('full');
                onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false, armedTool: 'none' }), false);
                if (customMaskUi.overlay) onToggleMaskOverlay(false);
              }}
              className={`py-1 rounded text-[11px] transition ${
                subMode === 'full'
                  ? 'bg-[#2C2C33] text-white font-medium'
                  : 'text-[#8C8C96] hover:text-[#D8D8E0]'
              }`}
            >
              全图调色
            </button>
            <button
              type="button"
              onClick={() => onSubModeChange('local')}
              className={`py-1 rounded text-[11px] transition ${
                subMode === 'local'
                  ? 'bg-[#2C2C33] text-white font-medium'
                  : 'text-[#8C8C96] hover:text-[#D8D8E0]'
              }`}
            >
              局部调色
            </button>
          </div>
          {(() => {
            const totalMasks =
              listActiveAiMaskRecords(params, localCurves, customMaskUi.addedAiRecords).length +
              customMaskUi.active.filter(Boolean).length;
            return (
              <button
                type="button"
                onClick={() => {
                  if (subMode !== 'local') onSubModeChange('local');
                  onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: !p.layersViewOpen }), false);
                }}
                title="蒙板列表 (Button_Layer)"
                className={`relative w-7 h-7 rounded border flex items-center justify-center transition ${
                  subMode === 'local' && customMaskUi.layersViewOpen
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-[#EE2B5B]'
                    : 'border-[#2A2A32] bg-[#141416] text-[#8C8C96] hover:text-white'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                {totalMasks > 0 && (
                  <span className="absolute -top-1.5 -right-1.5 min-w-[14px] h-[14px] px-0.5 rounded-full bg-[#EE2B5B] text-[9px] leading-[14px] text-white font-semibold text-center">
                    {totalMasks}
                  </span>
                )}
              </button>
            );
          })()}
        </div>
      </div>

      {subMode === 'local' ? (
        <LocalMaskSection
          params={params}
          aiSummary={aiSummary}
          aiBusy={aiBusy}
          faceThumbnails={faceThumbnails}
          localCurves={localCurves}
          originalHist={originalHist}
          customMaskUi={customMaskUi}
          hasPhoto={hasPhoto}
          onBackToFull={() => onSubModeChange('full')}
          onRunAiAnalysis={onRunAiAnalysis}
          onPreviewAiMaskOverlay={onPreviewAiMaskOverlay}
          onUpdateCustomMaskUi={onUpdateCustomMaskUi}
          onLocalFieldChange={onLocalFieldChange}
          onLocalHslChange={onLocalHslChange}
          onResetRecord={onResetLocalRecord}
          onDeleteAllMasks={onDeleteAllMasks}
          onSelectAiScope={onSelectAiScope}
          onSelectOtherTarget={onSelectOtherTarget}
          onCreateCustomSlot={onCreateCustomSlot}
          onDeleteCustomSlot={onDeleteCustomSlot}
          onDeleteCustomComponent={onDeleteCustomComponent}
          onCommitDirectGeometry={onCommitDirectGeometry}
          onLocalCurveChange={onLocalCurveRecordChange}
          onToggleOverlay={onToggleMaskOverlay}
        />
      ) : (
        <div className="flex flex-col">
          {/* AI 智能调整（已暂时隐藏，详见根目录 ROADMAP.md）
          <div className="px-3 py-2.5 border-b border-[#25252A] space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-[#D2D2DC]">AI 智能调整</span>
            </div>

            <TuringSwitch
              label="AI智能校色"
              hint="智能分析画面曝光与色温"
              expandable
              expanded={aiExpand}
              onToggleExpand={() => setAiExpand((v) => !v)}
              checked={turingUi.aiColorEnabled}
              onChange={(v) => onUpdateTuringUi({ aiColorEnabled: v })}
            />
            {aiExpand && (
              <div className="pl-3 space-y-1.5 pb-1">
                <div className="grid grid-cols-2 gap-1">
                  {(['original', 'standard'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => onUpdateTuringUi({ aiColorMode: m })}
                      className={`py-1 rounded text-[11px] border ${
                        turingUi.aiColorMode === m
                          ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                          : 'border-[#2A2A32] bg-[#141416] text-[#9A9AA6]'
                      }`}
                    >
                      {m === 'original' ? '偏好原图' : '标准'}
                    </button>
                  ))}
                </div>
                <ResetSlider
                  label="程度"
                  value={turingUi.aiColorOpacity}
                  min={0}
                  max={100}
                  step={1}
                  defaultValue={75}
                  onChange={(v) => onUpdateTuringUi({ aiColorOpacity: v })}
                />
              </div>
            )}

            <div className="flex items-center justify-between pt-0.5">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-[#B4B4C0]">AI对样追色</span>
              </div>
              <button
                type="button"
                onClick={() => setAiMatchModal((v) => !v)}
                className="h-6 px-3 rounded border border-[#EE2B5B] text-[11px] text-[#EAEAEF] hover:bg-[#EE2B5B]/15 transition"
              >
                立即体验
              </button>
            </div>
            {aiMatchModal && (
              <div className="rounded bg-[#141416] border border-[#EE2B5B]/45 p-2 text-[10px] text-[#B4B4C0] space-y-1.5">
                <div className="flex items-center gap-1 text-white font-medium">
                  <Sparkles className="w-3 h-3 text-[#EE2B5B]" />
                  <span>AI 对样追色</span>
                </div>
                <p className="text-[#8E8E98] leading-snug">
                  可导入参考样片，自动提取影调与色彩风格。
                </p>
              </div>
            )}
          </div>
          */}

          {/* 相机配置文件 (Real DCP) */}
          <AccordionSection
            title="相机配置文件"
            open={open.profile}
            onToggle={() => toggle('profile')}
          >
            <CameraProfilePanel
              activeMeta={activeMeta}
              profileId={params.profileId ?? 0}
              profileAmount={params.profileAmount ?? 100}
              dcpProfilePath={dcpProfilePath}
              dcpProfiles={dcpProfiles}
              dcpDirs={dcpDirs}
              dcpBusy={dcpBusy}
              onSelectBuiltin={onSelectBuiltinProfile}
              onSelectDcp={onSelectDcpProfile}
              onAmountChange={onProfileAmountChange}
              onImportDcpFiles={onImportDcpFiles}
              onAddDcpDir={onAddDcpDir}
              onRemoveDcpDir={onRemoveDcpDir}
            />
          </AccordionSection>

          {/* 滤镜 (Turing UI，已暂时隐藏，详见根目录 ROADMAP.md)
          <AccordionSection
            title="滤镜"
            open={open.filter}
            onToggle={() => toggle('filter')}
            onReset={() => onUpdateTuringUi({ filterId: 'none', filterIntensity: 80 })}
          >
            <div className="space-y-2 pt-1">
              <div className="grid grid-cols-2 bg-[#121214] border border-[#26262C] rounded p-0.5">
                {(['recommended', 'recent'] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => onUpdateTuringUi({ filterTab: t })}
                    className={`py-1 rounded text-[11px] ${
                      turingUi.filterTab === t ? 'bg-[#2C2C33] text-white' : 'text-[#8C8C96]'
                    }`}
                  >
                    {t === 'recommended' ? '推荐' : '最近使用'}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap gap-1">
                {FILTER_CATEGORIES.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    onClick={() => onUpdateTuringUi({ filterCategory: cat })}
                    className={`px-2 py-0.5 rounded text-[10px] border transition ${
                      turingUi.filterCategory === cat
                        ? 'border-[#52525E] bg-[#26262C] text-white'
                        : 'border-[#25252A] bg-[#141416] text-[#8E8E98] hover:text-white'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-4 gap-1.5 max-h-52 overflow-y-auto pr-0.5">
                <button
                  type="button"
                  onClick={() => onUpdateTuringUi({ filterId: 'none' })}
                  className={`rounded overflow-hidden border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                    turingUi.filterId === 'none' ? 'border-[#EE2B5B]' : 'border-[#26262C]'
                  }`}
                >
                  <div className="w-full aspect-square rounded bg-[#1D1D22] flex items-center justify-center text-[#7E7E8A] text-sm">
                    ⊘
                  </div>
                  <span className="text-[10px] text-[#C4C4CE]">无</span>
                </button>
                {(FILTER_PRESETS[turingUi.filterCategory] ?? []).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onUpdateTuringUi({ filterId: item.id })}
                    className={`rounded overflow-hidden border p-1 flex flex-col items-center gap-1 bg-[#141416] ${
                      turingUi.filterId === item.id ? 'border-[#EE2B5B]' : 'border-[#26262C]'
                    }`}
                  >
                    <div className="w-full aspect-square rounded" style={{ background: item.gradient }} />
                    <span className="text-[10px] text-[#C4C4CE] truncate w-full text-center">
                      {item.name}
                    </span>
                  </button>
                ))}
              </div>
              {turingUi.filterId !== 'none' && (
                <ResetSlider
                  label="滤镜强度"
                  value={turingUi.filterIntensity}
                  min={0}
                  max={100}
                  step={1}
                  defaultValue={80}
                  onChange={(v) => onUpdateTuringUi({ filterIntensity: v })}
                />
              )}
            </div>
          </AccordionSection>
          */}

          {/* 颜色 / 白平衡 (REAL) */}
          <AccordionSection
            title="颜色"
            open={open.color}
            onToggle={() => toggle('color')}
            onReset={() =>
              onParamsChange(
                { ...params, kelvin: 0, temperature: 0, tint: 0, vibrance: 0, saturation: 0 },
                true,
                'color',
              )
            }
          >
            {(activeMeta?.asShotWb != null || params.kelvin > 0) && (
              <ResetSlider
                label={params.kelvin > 0 ? '色温 (RAW)' : '色温 (按拍摄)'}
                value={params.kelvin > 0 ? params.kelvin : Math.round(activeMeta?.asShotWb?.[0] ?? 6500)}
                min={2000}
                max={12500}
                step={50}
                defaultValue={Math.round(activeMeta?.asShotWb?.[0] ?? 6500)}
                unit="K"
                isModified={params.kelvin > 0}
                trackColors={['#4B7BE5', '#ECECEF', '#F5A623']}
                onReset={() => onParamsChange({ ...params, kelvin: 0 }, true, 'kelvin')}
                onChange={(v, c) => onParamsChange({ ...params, kelvin: v }, c, 'kelvin')}
              />
            )}
            {activeMeta?.asShotWb == null && params.kelvin === 0 && (
              <ResetSlider
                label="色温"
                value={params.temperature}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#4B7BE5', '#8C8C96', '#F5A623']}
                onChange={(v, c) => onParamsChange({ ...params, temperature: v }, c, 'temperature')}
              />
            )}
            <ResetSlider
              label="色调"
              value={params.tint}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              trackColors={['#4EC978', '#8C8C96', '#E064C8']}
              onChange={(v, c) => onParamsChange({ ...params, tint: v }, c, 'tint')}
            />
            <ResetSlider
              label="自然饱和度"
              value={params.vibrance}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              trackColors={['#6A6A74', '#50A8E8', '#E59C3C']}
              onChange={(v, c) => onParamsChange({ ...params, vibrance: v }, c, 'vibrance')}
            />
            <ResetSlider
              label="饱和度"
              value={params.saturation}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              trackColors={['#6A6A74', '#E05A5A', '#F5B841']}
              onChange={(v, c) => onParamsChange({ ...params, saturation: v }, c, 'saturation')}
            />
          </AccordionSection>

          {/* 影调 (REAL) */}
          <AccordionSection
            title="影调"
            open={open.tone}
            onToggle={() => toggle('tone')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  exposure: 0,
                  contrast: 0,
                  brightness: 0,
                  highlights: 0,
                  shadows: 0,
                  whites: 0,
                  blacks: 0,
                  clarity: 0,
                  dehaze: 0,
                },
                true,
                'tone',
              )
            }
          >
            <ResetSlider
              label="曝光"
              value={params.exposure}
              min={-5}
              max={5}
              step={0.01}
              defaultValue={0}
              unit=" EV"
              onChange={(v, c) => onParamsChange({ ...params, exposure: v }, c, 'exposure')}
            />
            <ResetSlider
              label="对比度"
              value={params.contrast}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, contrast: v }, c, 'contrast')}
            />
            <ResetSlider
              label="亮度"
              value={params.brightness}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, brightness: v }, c, 'brightness')}
            />
            <ResetSlider
              label="高光"
              value={params.highlights}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, highlights: v }, c, 'highlights')}
            />
            <ResetSlider
              label="阴影"
              value={params.shadows}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, shadows: v }, c, 'shadows')}
            />
            <ResetSlider
              label="白色"
              value={params.whites}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, whites: v }, c, 'whites')}
            />
            <ResetSlider
              label="黑色"
              value={params.blacks}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, blacks: v }, c, 'blacks')}
            />
            <ResetSlider
              label="清晰度"
              value={params.clarity}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, clarity: v }, c, 'clarity')}
            />
            <ResetSlider
              label="去雾"
              value={params.dehaze}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, dehaze: v }, c, 'dehaze')}
            />
          </AccordionSection>

          {/* 曲线 (REAL) */}
          <AccordionSection
            title="曲线"
            open={open.curves}
            onToggle={() => toggle('curves')}
            onReset={() => {
              onCurvesChange(defaultCurves(), true);
              onParamsChange(
                { ...params, parametricRegions: [0, 0, 0, 0], parametricSplits: [25, 50, 75] },
                true,
                'parametric',
              );
            }}
          >
            <CurveEditor
              curves={curves}
              histR={originalHist?.histR ?? frame?.histR}
              histG={originalHist?.histG ?? frame?.histG}
              histB={originalHist?.histB ?? frame?.histB}
              histLuma={originalHist?.histLuma ?? frame?.histLuma}
              onChange={onCurvesChange}
              tab={curveTab}
              onTabChange={setCurveTab}
              parametric={{
                regions: params.parametricRegions,
                splits: params.parametricSplits,
                activeRegion: hoverParamRegion,
                onActiveRegionChange: setHoverParamRegion,
                onChangeRegions: (next, commit) =>
                  onParamsChange({ ...params, parametricRegions: next }, commit, 'parametricRegions'),
                onReset: () =>
                  onParamsChange(
                    { ...params, parametricRegions: [0, 0, 0, 0], parametricSplits: [25, 50, 75] },
                    true,
                    'parametric',
                  ),
              }}
            />
            {curveTab === 'param' && (
              <div className="pt-1 border-t border-[#242429]">
                {(
                  [
                    { label: '高光', idx: 3 },
                    { label: '亮调', idx: 2 },
                    { label: '暗调', idx: 1 },
                    { label: '阴影', idx: 0 },
                  ] as const
                ).map((r) => (
                  <div
                    key={r.label}
                    onMouseEnter={() => setHoverParamRegion(r.idx)}
                    onMouseLeave={() => setHoverParamRegion((cur) => (cur === r.idx ? null : cur))}
                  >
                    <ResetSlider
                      label={r.label}
                      value={params.parametricRegions[r.idx] ?? 0}
                      min={-100}
                      max={100}
                      step={1}
                      defaultValue={0}
                      onChange={(v, c) => {
                        setHoverParamRegion(c ? null : r.idx);
                        const next: [number, number, number, number] = [...params.parametricRegions] as [
                          number,
                          number,
                          number,
                          number,
                        ];
                        next[r.idx] = v;
                        onParamsChange({ ...params, parametricRegions: next }, c, 'parametricRegions');
                      }}
                    />
                  </div>
                ))}
              </div>
            )}
          </AccordionSection>

          {/* HSL (REAL) */}
          <AccordionSection
            title="HSL"
            open={open.hsl}
            onToggle={() => toggle('hsl')}
            onReset={() =>
              onParamsChange({ ...params, hsl: Array.from({ length: 8 }, () => [0, 0, 0]) }, true, 'hsl')
            }
          >
            <HslGrid params={params} onChange={(n, c) => onParamsChange(n, c, 'hsl')} />
          </AccordionSection>

          {/* 可选颜色 (Turing UI stub 暂隐藏 — 已有真实 HSL + 点颜色)
          <AccordionSection
            title="可选颜色"
            open={open.selective}
            onToggle={() => toggle('selective')}
            onReset={() => onUpdateTuringUi({ selectiveColorValues: {} })}
          >
            <div className="space-y-2 pt-1">
              <div className="flex items-center justify-between gap-1">
                {SELECTIVE_COLORS.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    title={c.label}
                    onClick={() => onUpdateTuringUi({ selectiveColorTarget: c.id })}
                    className={`w-5 h-5 rounded-full border-2 transition ${
                      turingUi.selectiveColorTarget === c.id
                        ? 'border-white scale-110'
                        : 'border-[#2E2E36]'
                    }`}
                    style={{ backgroundColor: c.hex }}
                  />
                ))}
              </div>
              <ResetSlider
                label="青色"
                value={selectiveCur[0]}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(v) => updateSelective(0, v)}
              />
              <ResetSlider
                label="洋红"
                value={selectiveCur[1]}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(v) => updateSelective(1, v)}
              />
              <ResetSlider
                label="黄色"
                value={selectiveCur[2]}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(v) => updateSelective(2, v)}
              />
              <ResetSlider
                label="黑色"
                value={selectiveCur[3]}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(v) => updateSelective(3, v)}
              />
              <div className="flex items-center justify-center gap-6 pt-1 text-[11px] text-[#C4C4CE]">
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="radio"
                    name="selColorMode"
                    checked={!turingUi.selectiveColorRelative}
                    onChange={() => onUpdateTuringUi({ selectiveColorRelative: false })}
                    className="accent-[#EE2B5B]"
                  />
                  <span>绝对</span>
                </label>
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="radio"
                    name="selColorMode"
                    checked={turingUi.selectiveColorRelative}
                    onChange={() => onUpdateTuringUi({ selectiveColorRelative: true })}
                    className="accent-[#EE2B5B]"
                  />
                  <span>相对</span>
                </label>
              </div>
            </div>
          </AccordionSection>
          */}

          {/* 点颜色 (REAL PointColorPanel) —— 优先级低，暂时隐藏
          <AccordionSection
            title="点颜色 (吸管精准调色)"
            open={open.pointColor}
            onToggle={() => toggle('pointColor')}
            onReset={() =>
              onParamsChange(
                { ...params, pointCount: 0, pointColors: writeActivePointColors([]) },
                true,
                'pointColors',
              )
            }
          >
            <PointColorPanel
              params={params}
              picking={pointPicking}
              hasPhoto={hasPhoto}
              onTogglePicking={onTogglePointPicking}
              onChange={(next, commit) => onParamsChange(next, commit, 'pointColors')}
            />
          </AccordionSection>
          */}

          {/* 色彩扭曲器 (Turing UI) —— 优先级低，暂时隐藏
          <AccordionSection
            title="色彩扭曲器"
            open={open.warper}
            onToggle={() => toggle('warper')}
          >
            <div className="space-y-2 pt-1">
              <div className="relative aspect-square w-full rounded border border-[#2C2C34] overflow-hidden bg-[#161618]">
                <div
                  className="absolute inset-0 opacity-75"
                  style={{
                    background:
                      'conic-gradient(from 0deg, #ff3b3b, #ffd93b, #3be85e, #3be0e8, #3b6aff, #d63bff, #ff3b3b)',
                  }}
                />
                <div
                  className="absolute inset-0"
                  style={{
                    background: 'radial-gradient(circle, rgba(255,255,255,0.65) 0%, rgba(26,26,28,0.18) 65%)',
                  }}
                />
                <svg viewBox="0 0 100 100" className="relative w-full h-full">
                  {[0.18, 0.36, 0.54, 0.72].map((r, idx) => (
                    <polygon
                      key={idx}
                      points={Array.from({ length: 6 })
                        .map((_, i) => {
                          const a = (i * Math.PI) / 3 - Math.PI / 2;
                          return `${50 + Math.cos(a) * r * 50},${50 + Math.sin(a) * r * 50}`;
                        })
                        .join(' ')}
                      fill="none"
                      stroke="rgba(255,255,255,0.45)"
                      strokeWidth="0.6"
                    />
                  ))}
                  {turingUi.warperPoints.map((pt, i) => (
                    <g key={i}>
                      <line
                        x1="50"
                        y1="50"
                        x2={pt.x * 100}
                        y2={pt.y * 100}
                        stroke="rgba(255,255,255,0.45)"
                        strokeWidth="0.6"
                      />
                      <circle
                        cx={pt.x * 100}
                        cy={pt.y * 100}
                        r="2.2"
                        fill="#18181A"
                        stroke="#FFFFFF"
                        strokeWidth="1"
                      />
                    </g>
                  ))}
                  <circle cx="50" cy="50" r="2.2" fill="#18181A" stroke="#FFFFFF" strokeWidth="1" />
                </svg>
              </div>
              <div className="flex items-center justify-between text-[10px]">
                <div className="flex items-center gap-1">
                  <span className="px-2 py-0.5 rounded bg-[#232328] border border-[#2F2F37] text-[#D2D2DC]">
                    {turingUi.warperGridSize} 格
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateTuringUi({ warperSpace: turingUi.warperSpace === 'HSP' ? 'LAB' : 'HSP' })
                    }
                    className="px-2 py-0.5 rounded bg-[#232328] border border-[#2F2F37] text-[#D2D2DC]"
                  >
                    {turingUi.warperSpace}
                  </button>
                </div>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ warperTool: 'select' })}
                    className={`p-1 rounded border ${
                      turingUi.warperTool === 'select'
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#161618] text-[#9A9AA6]'
                    }`}
                    title="选择"
                  >
                    <MousePointer className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ warperTool: 'draw' })}
                    className={`p-1 rounded border ${
                      turingUi.warperTool === 'draw'
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#161618] text-[#9A9AA6]'
                    }`}
                    title="绘制"
                  >
                    <PenTool className="w-3 h-3" />
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateTuringUi({ warperTool: 'lock' })}
                    className={`p-1 rounded border ${
                      turingUi.warperTool === 'lock'
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#161618] text-[#9A9AA6]'
                    }`}
                    title="锁定"
                  >
                    <Lock className="w-3 h-3" />
                  </button>
                </div>
              </div>
              <div
                className="h-3 rounded border border-[#2C2C34]"
                style={{
                  background:
                    'linear-gradient(90deg, #ff3b3b, #ff993b, #e8e83b, #3be85e, #3be0e8, #3b6aff, #b83bff, #ff3b8c)',
                }}
              />
              <TuringSwitch
                label="自动锁定"
                checked={turingUi.warperAutoLock}
                onChange={(v) => onUpdateTuringUi({ warperAutoLock: v })}
              />
              <div className="grid grid-cols-3 gap-1.5 text-center text-[10px] text-[#8E8E98]">
                <div className="py-1 rounded bg-[#141416] border border-[#25252A]">色相 --</div>
                <div className="py-1 rounded bg-[#141416] border border-[#25252A]">饱和度 --</div>
                <div className="py-1 rounded bg-[#141416] border border-[#25252A]">亮度 --</div>
              </div>
            </div>
          </AccordionSection>
          */}

          {/* 一级校色轮 (REAL)
          <AccordionSection
            title="一级校色轮"
            open={open.wheel}
            onToggle={() => toggle('wheel')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  colorGrading: Array.from({ length: 4 }, () => [0, 0, 0]),
                  gradingBlending: 50,
                  gradingBalance: 0,
                },
                true,
                'colorGrading',
              )
            }
          >
            <ColorGradingPanel
              params={params}
              onChange={(n, c) => onParamsChange(n, c, 'colorGrading')}
            />
          </AccordionSection>
          */}

          {/* 细节 (REAL) */}
          <AccordionSection
            title="细节"
            open={open.detail}
            onToggle={() => toggle('detail')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  sharpen: 0,
                  sharpenRadius: 1,
                  sharpenDetail: 25,
                  sharpenMasking: 0,
                  texture: 0,
                  colorNoise: activeMeta?.isRaw ? 25 : 0,
                  colorNoiseDetail: 50,
                  colorNoiseSmoothness: 50,
                  noiseReduction: 0,
                  noiseReductionDetail: 50,
                  noiseReductionContrast: 0,
                  aiDenoiseAmount: 0,
                },
                true,
                'detail',
              )
            }
          >
            <ResetSlider
              label="锐化数量"
              value={params.sharpen}
              min={0}
              max={150}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, sharpen: v }, c, 'sharpen')}
            />
            <ResetSlider
              label="锐化半径"
              value={params.sharpenRadius}
              min={0.5}
              max={3.0}
              step={0.1}
              defaultValue={1.0}
              onChange={(v, c) => onParamsChange({ ...params, sharpenRadius: v }, c, 'sharpenRadius')}
            />
            <ResetSlider
              label="锐化细节"
              value={params.sharpenDetail}
              min={0}
              max={100}
              step={1}
              defaultValue={25}
              onChange={(v, c) => onParamsChange({ ...params, sharpenDetail: v }, c, 'sharpenDetail')}
            />
            <ResetSlider
              label="锐化蒙版"
              value={params.sharpenMasking}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, sharpenMasking: v }, c, 'sharpenMasking')}
            />
            <ResetSlider
              label="纹理"
              value={params.texture}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, texture: v }, c, 'texture')}
            />
            <ResetSlider
              label="祛颜色噪点"
              value={params.colorNoise}
              min={0}
              max={100}
              step={1}
              defaultValue={activeMeta?.isRaw ? 25 : 0}
              onChange={(v, c) => onParamsChange({ ...params, colorNoise: v }, c, 'colorNoise')}
            />
            <ResetSlider
              label="祛亮度噪点"
              value={params.noiseReduction}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, noiseReduction: v }, c, 'noiseReduction')}
            />
            {(activeMeta?.asShotWb != null || params.aiDenoiseAmount > 0) && (
              <ResetSlider
                label="AI 原生降噪"
                isAi
                value={params.aiDenoiseAmount}
                min={0}
                max={100}
                step={1}
                defaultValue={0}
                onChange={(v, c) => onParamsChange({ ...params, aiDenoiseAmount: v }, c, 'aiDenoiseAmount')}
              />
            )}
          </AccordionSection>

          {/* 颗粒 (REAL) */}
          <AccordionSection
            title="颗粒"
            open={open.grain}
            onToggle={() => toggle('grain')}
            onReset={() =>
              onParamsChange(
                { ...params, grainAmount: 0, grainSize: 1.0, grainRoughness: 50 },
                true,
                'grain',
              )
            }
          >
            <ResetSlider
              label="颗粒效果"
              value={params.grainAmount}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, grainAmount: v }, c, 'grainAmount')}
            />
            <ResetSlider
              label="大小"
              value={Math.round((params.grainSize ?? 1.0) * 25)}
              min={0}
              max={100}
              step={1}
              defaultValue={25}
              onChange={(v, c) => onParamsChange({ ...params, grainSize: v / 25 }, c, 'grainSize')}
            />
            <ResetSlider
              label="粗糙度"
              value={params.grainRoughness}
              min={0}
              max={100}
              step={1}
              defaultValue={50}
              onChange={(v, c) => onParamsChange({ ...params, grainRoughness: v }, c, 'grainRoughness')}
            />
          </AccordionSection>

          {/* 暗角 (REAL) */}
          <AccordionSection
            title="暗角"
            open={open.vignette}
            onToggle={() => toggle('vignette')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  vignette: 0,
                  vignetteRoundness: 0,
                  vignetteFeather: 50,
                  vignetteMid: 50,
                  vignetteHighlights: 0,
                  vignetteStyle: 0,
                },
                true,
                'vignette',
              )
            }
          >
            <div className="flex items-center justify-between py-1">
              <span className="text-[11px] text-[#C4C4CE]">暗角样式</span>
              <select
                value={Math.round(params.vignetteStyle ?? 0)}
                onChange={(e) =>
                  onParamsChange({ ...params, vignetteStyle: Number(e.target.value) }, true, 'vignetteStyle')
                }
                className="h-6 bg-[#121214] border border-[#2C2C34] rounded px-2 text-[11px] text-[#E6E6EB] outline-none"
              >
                <option value={0}>高光优先</option>
                <option value={1}>色彩优先</option>
                <option value={2}>叠加混合</option>
              </select>
            </div>
            <ResetSlider
              label="暗角大小"
              value={params.vignette}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, vignette: v }, c, 'vignette')}
            />
            <ResetSlider
              label="暗角圆度"
              value={params.vignetteRoundness}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, vignetteRoundness: v }, c, 'vignetteRoundness')}
            />
            <ResetSlider
              label="暗角羽化"
              value={params.vignetteFeather}
              min={0}
              max={100}
              step={1}
              defaultValue={50}
              onChange={(v, c) => onParamsChange({ ...params, vignetteFeather: v }, c, 'vignetteFeather')}
            />
            <ResetSlider
              label="暗角中点"
              value={params.vignetteMid}
              min={0}
              max={100}
              step={1}
              defaultValue={50}
              onChange={(v, c) => onParamsChange({ ...params, vignetteMid: v }, c, 'vignetteMid')}
            />
            <ResetSlider
              label="高光对比度"
              value={params.vignetteHighlights}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, vignetteHighlights: v }, c, 'vignetteHighlights')}
            />
          </AccordionSection>

          {/* 氛围光效 (REAL Halide FX) */}
          <AccordionSection
            title="氛围光效"
            open={open.fx}
            onToggle={() => toggle('fx')}
            onReset={() =>
              onParamsChange(
                { ...params, fade: 0, softGlow: 0, colorDispersion: 0, radialBlur: 0 },
                true,
                'fx',
              )
            }
          >
            <ResetSlider
              label="胶片褪色"
              value={params.fade}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, fade: v }, c, 'fade')}
            />
            <ResetSlider
              label="高光柔光"
              value={params.softGlow}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, softGlow: v }, c, 'softGlow')}
            />
            <ResetSlider
              label="光学色散"
              value={params.colorDispersion}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, colorDispersion: v }, c, 'colorDispersion')}
            />
            <ResetSlider
              label="径向模糊"
              value={params.radialBlur}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, radialBlur: v }, c, 'radialBlur')}
            />
          </AccordionSection>

          {/* 镜头几何与校正 (REAL) */}
          <AccordionSection
            title="镜头几何"
            open={open.lens}
            onToggle={() => toggle('lens')}
            onReset={() =>
              onParamsChange(
                { ...params, distortion: 0, chromaticAberration: 0, keystoneV: 0, keystoneH: 0 },
                true,
                'lens',
              )
            }
          >
            <ResetSlider
              label="镜头畸变"
              value={params.distortion}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, distortion: v }, c, 'distortion')}
            />
            <ResetSlider
              label="横向色差校正"
              value={params.chromaticAberration}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, chromaticAberration: v }, c, 'chromaticAberration')}
            />
            <ResetSlider
              label="垂直透视"
              value={params.keystoneV}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, keystoneV: v }, c, 'keystoneV')}
            />
            <ResetSlider
              label="水平透视"
              value={params.keystoneH}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, keystoneH: v }, c, 'keystoneH')}
            />
          </AccordionSection>

          {/* 校准 (REAL) */}
          <AccordionSection
            title="校准"
            open={open.calibration}
            onToggle={() => toggle('calibration')}
            onReset={() =>
              onParamsChange(
                { ...params, calibRh: 0, calibRs: 0, calibGh: 0, calibGs: 0, calibBh: 0, calibBs: 0 },
                true,
                'calibration',
              )
            }
          >
            <div className="space-y-1">
              <div className="text-[11px] font-medium text-[#E06C6A] pt-1">红原色</div>
              <ResetSlider
                label="色温"
                value={params.calibRh}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#C855D8', '#E05A5A', '#E88B44']}
                onChange={(v, c) => onParamsChange({ ...params, calibRh: v }, c, 'calibRh')}
              />
              <ResetSlider
                label="饱和度"
                value={params.calibRs}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#585860', '#E05A5A']}
                onChange={(v, c) => onParamsChange({ ...params, calibRs: v }, c, 'calibRs')}
              />
              <div className="text-[11px] font-medium text-[#7BC48B] pt-1.5">绿原色</div>
              <ResetSlider
                label="色温"
                value={params.calibGh}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#D8C848', '#61BD68', '#45B5AA']}
                onChange={(v, c) => onParamsChange({ ...params, calibGh: v }, c, 'calibGh')}
              />
              <ResetSlider
                label="饱和度"
                value={params.calibGs}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#585860', '#61BD68']}
                onChange={(v, c) => onParamsChange({ ...params, calibGs: v }, c, 'calibGs')}
              />
              <div className="text-[11px] font-medium text-[#74A2DE] pt-1.5">蓝原色</div>
              <ResetSlider
                label="色温"
                value={params.calibBh}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#45B5AA', '#4D8FE3', '#8C62D6']}
                onChange={(v, c) => onParamsChange({ ...params, calibBh: v }, c, 'calibBh')}
              />
              <ResetSlider
                label="饱和度"
                value={params.calibBs}
                min={-100}
                max={100}
                step={1}
                defaultValue={0}
                trackColors={['#585860', '#4D8FE3']}
                onChange={(v, c) => onParamsChange({ ...params, calibBs: v }, c, 'calibBs')}
              />
            </div>
          </AccordionSection>
        </div>
      )}
    </div>
  );
};
