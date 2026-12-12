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
  type EditorUiState,
} from '../../state/editorUiState';
import {
  listActiveAiMaskRecords,
  type CustomMaskComponent,
  type CustomMaskGeometry,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  LOCAL_FIELD_KEYS,
} from '../../state/customMasks';
import type { PersistMaskOptions } from '../../hooks/useLocalMasks';
import { ResetSlider, EditorSwitch } from '../ResetSlider';
import { HistogramPanel } from '../HistogramPanel';
import { CameraProfilePanel } from '../CameraProfilePanel';
import { CurveEditor } from '../CurveEditor';
import { HslGrid } from '../HslGrid';
// import { ColorGradingPanel } from '../ColorWheel';
// import { PointColorPanel, writeActivePointColors } from '../PointColorPanel';
import { AccordionSection } from './InspectorCommon';
import { LocalMaskSection } from './LocalMaskSection';
import { AdjustDetailAndEffects } from './AdjustDetailAndEffects';

interface AdjustTabProps {
  params: AdjustParams;
  activeMeta: LoadedPhotoInfo | null;
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  curves: CurveBank;
  localCurves: Record<string, CurveBank>;
  frame: RenderFrame | null;
  globalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  originalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  hasPhoto: boolean;
  pointPicking: boolean;
  subMode: AdjustSubMode;
  customMaskUi: CustomMaskUiState;
  dcpProfilePath: string | null;
  dcpProfiles: DcpProfileInfo[];
  dcpDirs: string[];
  dcpBusy: boolean;
  editorUi: EditorUiState;
  onSubModeChange: (mode: AdjustSubMode) => void;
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
  onResetLocalRecord: (record: number) => void;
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
  onLocalCurveRecordChange: (record: number, nextBank: CurveBank, commit: boolean) => void;
  onToggleMaskOverlay: (show: boolean) => void;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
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

export const AdjustTab: React.FC<AdjustTabProps> = React.memo(({
  params,
  activeMeta,
  aiSummary,
  aiBusy,
  faceThumbnails,
  curves,
  localCurves,
  frame,
  globalHist = null,
  originalHist,
  hasPhoto,
  pointPicking,
  subMode,
  customMaskUi,
  dcpProfilePath,
  dcpProfiles,
  dcpDirs,
  dcpBusy,
  editorUi,
  onSubModeChange,
  onRunAiAnalysis,
  onPreviewAiMaskOverlay,
  onPreviewCustomMaskOverlay,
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
  onUpdateCustomComponent,
  onDuplicateCustomSlot,
  onConvertAiToCustom,
  onRenameCustomSlot,
  onCommitDirectGeometry,
  onLocalCurveRecordChange,
  onToggleMaskOverlay,
  onUpdateEditorUi,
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
  /* const selectiveCur = editorUi.selectiveColorValues[editorUi.selectiveColorTarget] ?? [0, 0, 0, 0];

  const updateSelective = (compIdx: 0 | 1 | 2 | 3, val: number) => {
    const prev = editorUi.selectiveColorValues[editorUi.selectiveColorTarget] ?? [0, 0, 0, 0];
    const nextRow: [number, number, number, number] = [...prev] as [number, number, number, number];
    nextRow[compIdx] = val;
    onUpdateEditorUi({
      selectiveColorValues: {
        ...editorUi.selectiveColorValues,
        [editorUi.selectiveColorTarget]: nextRow,
      },
    });
  }; */

  return (
    <div data-acceptance-tab="adjust" className="flex flex-col">
      {/* Header + Histogram + Full/Local segmented switch */}
      <div className="p-3 space-y-2.5 border-b border-pm-border">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold text-pm-text-1">图像调整</h2>
          {frame && (
            <span className="text-[10px] font-mono text-pm-text-muted">{(frame.timings?.totalNativeMs ?? frame.gpuMs).toFixed(1)} ms</span>
          )}
        </div>

        <HistogramPanel
          histR={globalHist?.histR ?? frame?.histR ?? []}
          histG={globalHist?.histG ?? frame?.histG ?? []}
          histB={globalHist?.histB ?? frame?.histB ?? []}
          histLuma={globalHist?.histLuma ?? frame?.histLuma ?? []}
        />

        <div className="flex items-center gap-1.5">
          <div className="flex-1 grid grid-cols-2 bg-pm-stage border border-pm-border rounded p-0.5">
            <button
              type="button"
              onClick={() => {
                onSubModeChange('full');
                onUpdateCustomMaskUi((p) => ({ ...p, layersViewOpen: false, armedTool: 'none' }), false);
                if (customMaskUi.overlay) onToggleMaskOverlay(false);
              }}
              className={`py-1 rounded text-[11px] transition ${
                subMode === 'full'
                  ? 'bg-pm-hover text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
              }`}
            >
              全图调色
            </button>
            <button
              type="button"
              onClick={() => onSubModeChange('local')}
              className={`py-1 rounded text-[11px] transition ${
                subMode === 'local'
                  ? 'bg-pm-hover text-white font-medium'
                  : 'text-pm-text-3 hover:text-pm-text-1'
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
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-white'
                }`}
              >
                <Layers className="w-3.5 h-3.5" />
                {totalMasks > 0 && (
                  <span className="absolute -top-1.5 -right-1.5 min-w-[14px] h-[14px] px-0.5 rounded-full bg-pm-accent text-[9px] leading-[14px] text-white font-semibold text-center">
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
          onPreviewCustomMaskOverlay={onPreviewCustomMaskOverlay}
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
          onUpdateCustomComponent={onUpdateCustomComponent}
          onDuplicateCustomSlot={onDuplicateCustomSlot}
          onConvertAiToCustom={onConvertAiToCustom}
          onRenameCustomSlot={onRenameCustomSlot}
          onCommitDirectGeometry={onCommitDirectGeometry}
          onLocalCurveChange={onLocalCurveRecordChange}
          onToggleOverlay={onToggleMaskOverlay}
        />
      ) : (
        <div className="flex flex-col">
          {/* AI 智能调整（已暂时隐藏，详见根目录 ROADMAP.md）
          <div className="px-3 py-2.5 border-b border-pm-border space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-pm-text-1">AI 智能调整</span>
            </div>

            <EditorSwitch
              label="AI智能校色"
              hint="智能分析画面曝光与色温"
              expandable
              expanded={aiExpand}
              onToggleExpand={() => setAiExpand((v) => !v)}
              checked={editorUi.aiColorEnabled}
              onChange={(v) => onUpdateEditorUi({ aiColorEnabled: v })}
            />
            {aiExpand && (
              <div className="pl-3 space-y-1.5 pb-1">
                <div className="grid grid-cols-2 gap-1">
                  {(['original', 'standard'] as const).map((m) => (
                    <button
                      key={m}
                      type="button"
                      onClick={() => onUpdateEditorUi({ aiColorMode: m })}
                      className={`py-1 rounded text-[11px] border ${
                        editorUi.aiColorMode === m
                          ? 'border-pm-accent bg-pm-accent-soft text-white'
                          : 'border-pm-border bg-pm-surface-1 text-pm-text-2'
                      }`}
                    >
                      {m === 'original' ? '偏好原图' : '标准'}
                    </button>
                  ))}
                </div>
                <ResetSlider
                  label="程度"
                  value={editorUi.aiColorOpacity}
                  min={0}
                  max={100}
                  step={1}
                  defaultValue={75}
                  onChange={(v) => onUpdateEditorUi({ aiColorOpacity: v })}
                />
              </div>
            )}

            <div className="flex items-center justify-between pt-0.5">
              <div className="flex items-center gap-1.5">
                <span className="text-[11px] text-pm-text-2">AI对样追色</span>
              </div>
              <button
                type="button"
                onClick={() => setAiMatchModal((v) => !v)}
                className="h-6 px-3 rounded border border-pm-accent text-[11px] text-pm-text-1 hover:bg-pm-accent/15 transition"
              >
                立即体验
              </button>
            </div>
            {aiMatchModal && (
              <div className="rounded bg-pm-surface-1 border border-pm-accent/45 p-2 text-[10px] text-pm-text-2 space-y-1.5">
                <div className="flex items-center gap-1 text-white font-medium">
                  <Sparkles className="w-3 h-3 text-pm-accent" />
                  <span>AI 对样追色</span>
                </div>
                <p className="text-pm-text-3 leading-snug">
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

          {/* 滤镜 (Reference UI，已暂时隐藏，详见根目录 ROADMAP.md)
          <AccordionSection
            title="滤镜"
            open={open.filter}
            onToggle={() => toggle('filter')}
            onReset={() => onUpdateEditorUi({ filterId: 'none', filterIntensity: 80 })}
          >
            <div className="space-y-2 pt-1">
              <div className="grid grid-cols-2 bg-pm-stage border border-pm-border rounded p-0.5">
                {(['recommended', 'recent'] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => onUpdateEditorUi({ filterTab: t })}
                    className={`py-1 rounded text-[11px] ${
                      editorUi.filterTab === t ? 'bg-pm-hover text-white' : 'text-pm-text-3'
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
                    onClick={() => onUpdateEditorUi({ filterCategory: cat })}
                    className={`px-2 py-0.5 rounded text-[10px] border transition ${
                      editorUi.filterCategory === cat
                        ? 'border-pm-border-strong bg-pm-surface-3 text-white'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-white'
                    }`}
                  >
                    {cat}
                  </button>
                ))}
              </div>
              <div className="grid grid-cols-4 gap-1.5 max-h-52 overflow-y-auto pr-0.5">
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ filterId: 'none' })}
                  className={`rounded overflow-hidden border p-1 flex flex-col items-center gap-1 bg-pm-surface-1 ${
                    editorUi.filterId === 'none' ? 'border-pm-accent' : 'border-pm-border'
                  }`}
                >
                  <div className="w-full aspect-square rounded bg-pm-surface-2 flex items-center justify-center text-pm-text-muted text-sm">
                    ⊘
                  </div>
                  <span className="text-[10px] text-pm-text-2">无</span>
                </button>
                {(FILTER_PRESETS[editorUi.filterCategory] ?? []).map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onUpdateEditorUi({ filterId: item.id })}
                    className={`rounded overflow-hidden border p-1 flex flex-col items-center gap-1 bg-pm-surface-1 ${
                      editorUi.filterId === item.id ? 'border-pm-accent' : 'border-pm-border'
                    }`}
                  >
                    <div className="w-full aspect-square rounded" style={{ background: item.gradient }} />
                    <span className="text-[10px] text-pm-text-2 truncate w-full text-center">
                      {item.name}
                    </span>
                  </button>
                ))}
              </div>
              {editorUi.filterId !== 'none' && (
                <ResetSlider
                  label="滤镜强度"
                  value={editorUi.filterIntensity}
                  min={0}
                  max={100}
                  step={1}
                  defaultValue={80}
                  onChange={(v) => onUpdateEditorUi({ filterIntensity: v })}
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
                field="kelvin"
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
                field="temperature"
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
              field="tint"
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
              field="vibrance"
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
              field="saturation"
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
            <EditorSwitch
              field="hdrEnabled"
              label="HDR"
              checked={params.hdrEnabled}
              hint="保留高于 SDR 白色的亮部，用于 HDR 预览与 OpenEXR 导出"
              onChange={(hdrEnabled) => onParamsChange({ ...params, hdrEnabled }, true, 'hdrEnabled')}
            />
            {params.hdrEnabled && (
              <ResetSlider
                label="最大曝光范围"
                field="hdrMaxEv"
                value={params.hdrMaxEv}
                min={0}
                max={5}
                step={0.1}
                defaultValue={3}
                unit=" EV"
                onChange={(hdrMaxEv, commit) => onParamsChange({ ...params, hdrMaxEv }, commit, 'hdrMaxEv')}
              />
            )}
            <ResetSlider
              label="曝光"
              field="exposure"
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
              field="contrast"
              value={params.contrast}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, contrast: v }, c, 'contrast')}
            />
            <ResetSlider
              label="亮度"
              field="brightness"
              value={params.brightness}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, brightness: v }, c, 'brightness')}
            />
            <ResetSlider
              label="高光"
              field="highlights"
              value={params.highlights}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, highlights: v }, c, 'highlights')}
            />
            <ResetSlider
              label="阴影"
              field="shadows"
              value={params.shadows}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, shadows: v }, c, 'shadows')}
            />
            <ResetSlider
              label="白色"
              field="whites"
              value={params.whites}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, whites: v }, c, 'whites')}
            />
            <ResetSlider
              label="黑色"
              field="blacks"
              value={params.blacks}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, blacks: v }, c, 'blacks')}
            />
            <ResetSlider
              label="清晰度"
              field="clarity"
              value={params.clarity}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, clarity: v }, c, 'clarity')}
            />
            <ResetSlider
              label="去雾"
              field="dehaze"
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
              histR={originalHist?.histR ?? globalHist?.histR ?? frame?.histR}
              histG={originalHist?.histG ?? globalHist?.histG ?? frame?.histG}
              histB={originalHist?.histB ?? globalHist?.histB ?? frame?.histB}
              histLuma={originalHist?.histLuma ?? globalHist?.histLuma ?? frame?.histLuma}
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
              <div className="pt-1 border-t border-pm-border">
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
                      field={`parametricRegions.${r.idx}`}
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

          <AdjustDetailAndEffects
            params={params}
            activeMeta={activeMeta}
            open={open}
            toggle={toggle}
            onParamsChange={onParamsChange}
          />
        </div>
      )}
    </div>
  );
});
