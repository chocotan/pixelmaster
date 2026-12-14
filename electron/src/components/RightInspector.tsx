import React, { Suspense } from 'react';
import {
  ChevronRight,
  Clock,
  Crop,
  Image as ImageIcon,
  Shirt,
  SlidersHorizontal,
  Smile,
  Sparkles,
} from 'lucide-react';
import type {
  AdjustParams,
  AdjustSubMode,
  AiCreativeRuntimeState,
  AiCreativeSubMode,
  CurveBank,
  InspectorTab,
  RenderFrame,
} from '../types/editor';
import type { EditorHistoryState } from '../state/history';
import type {
  CustomMaskComponent,
  CustomMaskGeometry,
  CustomMaskToolKind,
  CustomMaskUiState,
  LOCAL_FIELD_KEYS,
} from '../state/customMasks';
import type { PersistMaskOptions } from '../hooks/useLocalMasks';
import { editorActions, useEditorStore } from '../store/editorStore';
import { AdjustTab } from './inspector/AdjustTab';
import { PortraitTab } from './inspector/PortraitTab';
import { BackgroundTab, ClothesTab, HistoryTab } from './inspector/ClothesAndBgTabs';
import { BottomPresetBar } from './inspector/InspectorCommon';

const CompositionTab = React.lazy(() =>
  import('./inspector/CompositionTab').then((m) => ({ default: m.CompositionTab })),
);
const AiCreativeTab = React.lazy(() =>
  import('./inspector/AiCreativeTab').then((m) => ({ default: m.AiCreativeTab })),
);

interface RightInspectorProps {
  params: AdjustParams;
  frame: RenderFrame | null;
  globalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  originalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  hasPhoto: boolean;
  history?: EditorHistoryState;
  onAdjustSubModeChange: (mode: AdjustSubMode) => void;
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
  onLocalFieldsReset?: (
    record: number,
    fields: Array<{ key: (typeof LOCAL_FIELD_KEYS)[number]; defaultValue: number }>,
    ltMask: number,
    ltSemantic: number,
    label: string,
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
  onTabChange: (tab: InspectorTab) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onCurvesChange: (next: CurveBank, commit: boolean) => void;
  onSelectBuiltinProfile: (profileId: number) => void;
  onSelectDcpProfile: (dcpPath: string) => void;
  onProfileAmountChange: (amount: number, commit: boolean) => void;
  onImportDcpFiles: () => void;
  onAddDcpDir: () => void;
  onRemoveDcpDir: (dir: string) => void;
  onRunAiAnalysis: () => void;
  onAutoStraighten: () => void;
  onAutoPerspective: (mode: 'auto' | 'vertical' | 'horizontal') => void;
  onResetComposition: () => void;
  onCancelComposition: () => void;
  onConfirmComposition: () => void;
  aiCreativeState: AiCreativeRuntimeState;
  onAiCreativeSelectMode: (mode: AiCreativeSubMode) => void;
  onAiCreativeEraseObject: () => void;
  onAiCreativeClearSelection: () => void;
  onAiCreativeInvertMask: () => void;
  onAiCreativeClearTargetMask: () => void;
  onAiCreativeDetectPassersby: () => void;
  onAiCreativeTogglePasserby: (id: number) => void;
  onAiCreativeSelectAllPassersby: (selectAll: boolean) => void;
  onAiCreativeErasePassersby: () => void;
  onAiCreativeCommitSession: () => void;
  onAiCreativeCancelSession: () => void;
  onRepairAction: (action: 'undo' | 'redo' | 'clear') => void;
  onCanvasToolChange?: (tool: import('../types/editor').CanvasToolMode) => void;
  onJumpHistory: (cursor: number) => void;
  onSavePreset: (name: string) => void;
  onSyncSelected: () => void;
}

const RAIL_ITEMS: Array<{
  id: InspectorTab;
  label: string;
  icon: React.ReactNode;
  dividerBefore?: boolean;
}> = [
  { id: 'adjust', label: '图像调整', icon: <SlidersHorizontal className="w-4 h-4" /> },
  { id: 'portrait', label: '人像美化', icon: <Smile className="w-4 h-4" /> },
  { id: 'clothes', label: '衣服调整', icon: <Shirt className="w-4 h-4" /> },
  { id: 'background', label: '背景调整', icon: <ImageIcon className="w-4 h-4" /> },
  { id: 'crop', label: '构图调整', icon: <Crop className="w-4 h-4" /> },
  { id: 'aiCreative', label: 'AI 创意', icon: <Sparkles className="w-4 h-4" /> },
  { id: 'history', label: '历史记录', icon: <Clock className="w-4 h-4" />, dividerBefore: true },
];

export const RightInspector: React.FC<RightInspectorProps> = React.memo(({
  params,
  frame,
  globalHist = null,
  originalHist,
  hasPhoto,
  history,
  onAdjustSubModeChange,
  onPreviewAiMaskOverlay,
  onPreviewCustomMaskOverlay,
  onUpdateCustomMaskUi,
  onLocalFieldChange,
  onLocalFieldsReset,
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
  onTabChange,
  onParamsChange,
  onCurvesChange,
  onSelectBuiltinProfile,
  onSelectDcpProfile,
  onProfileAmountChange,
  onImportDcpFiles,
  onAddDcpDir,
  onRemoveDcpDir,
  onRunAiAnalysis,
  onAutoStraighten,
  onAutoPerspective,
  onResetComposition,
  onCancelComposition,
  onConfirmComposition,
  aiCreativeState,
  onAiCreativeSelectMode,
  onAiCreativeEraseObject,
  onAiCreativeClearSelection,
  onAiCreativeInvertMask,
  onAiCreativeClearTargetMask,
  onAiCreativeDetectPassersby,
  onAiCreativeTogglePasserby,
  onAiCreativeSelectAllPassersby,
  onAiCreativeErasePassersby,
  onAiCreativeCommitSession,
  onAiCreativeCancelSession,
  onRepairAction,
  onCanvasToolChange,
  onJumpHistory,
  onSavePreset,
  onSyncSelected,
}) => {
  const tab = useEditorStore((s) => s.tab);
  const activeMeta = useEditorStore((s) => s.activeMeta);
  const curves = useEditorStore((s) => s.curves);
  const localCurves = useEditorStore((s) => s.localCurves);
  const aiSummary = useEditorStore((s) => s.aiSummary);
  const aiBusy = useEditorStore((s) => s.aiBusy);
  const faceThumbnails = useEditorStore((s) => s.faceThumbnails);
  const pointPicking = useEditorStore((s) => s.pointPicking);
  const adjustSubMode = useEditorStore((s) => s.adjustSubMode);
  const customMaskUi = useEditorStore((s) => s.customMaskUi);
  const dcpProfilePath = useEditorStore((s) => s.dcpProfilePath);
  const dcpProfiles = useEditorStore((s) => s.dcpProfiles);
  const dcpDirs = useEditorStore((s) => s.dcpDirs);
  const dcpBusy = useEditorStore((s) => s.dcpBusy);
  const editorUi = useEditorStore((s) => s.editorUi);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const onUpdateEditorUi = editorActions.updateEditorUi;
  const onTogglePointPicking = () => {
    if (!pointPicking) onCanvasToolChange?.('none');
    editorActions.setPointPicking((p) => !p);
  };
  const onActivateRepairTool = () => {
    if (onCanvasToolChange) onCanvasToolChange('remove');
    else editorActions.setCanvasTool('remove');
  };
  const [collapsed, setCollapsed] = React.useState(false);

  return (
    <div className="flex h-full shrink-0">
      {/* Main Inspector Body (316px) */}
      {!collapsed && (
        <aside className="w-[316px] bg-pm-surface-2 border-l border-pm-border flex flex-col shrink-0 min-h-0">
          <div className="flex-1 overflow-y-auto min-h-0">
            {tab === 'adjust' && (
              <AdjustTab
                params={params}
                activeMeta={activeMeta}
                aiSummary={aiSummary}
                aiBusy={aiBusy}
                faceThumbnails={faceThumbnails}
                curves={curves}
                localCurves={localCurves}
                frame={frame}
                globalHist={globalHist}
                originalHist={originalHist}
                hasPhoto={hasPhoto}
                pointPicking={pointPicking}
                subMode={adjustSubMode}
                customMaskUi={customMaskUi}
                dcpProfilePath={dcpProfilePath}
                dcpProfiles={dcpProfiles}
                dcpDirs={dcpDirs}
                dcpBusy={dcpBusy}
                editorUi={editorUi}
                onSubModeChange={(mode) => {
                  if (mode === 'local') {
                    onCanvasToolChange?.('none');
                    editorActions.setPointPicking(false);
                  }
                  onAdjustSubModeChange(mode);
                }}
                onRunAiAnalysis={onRunAiAnalysis}
                onPreviewAiMaskOverlay={onPreviewAiMaskOverlay}
                onPreviewCustomMaskOverlay={onPreviewCustomMaskOverlay}
                onUpdateCustomMaskUi={onUpdateCustomMaskUi}
                onLocalFieldChange={onLocalFieldChange}
                onLocalFieldsReset={onLocalFieldsReset}
                onLocalHslChange={onLocalHslChange}
                onResetLocalRecord={onResetLocalRecord}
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
                onLocalCurveRecordChange={onLocalCurveRecordChange}
                onToggleMaskOverlay={onToggleMaskOverlay}
                onUpdateEditorUi={onUpdateEditorUi}
                onTogglePointPicking={onTogglePointPicking}
                onParamsChange={onParamsChange}
                onCurvesChange={onCurvesChange}
                onSelectBuiltinProfile={onSelectBuiltinProfile}
                onSelectDcpProfile={onSelectDcpProfile}
                onProfileAmountChange={onProfileAmountChange}
                onImportDcpFiles={onImportDcpFiles}
                onAddDcpDir={onAddDcpDir}
                onRemoveDcpDir={onRemoveDcpDir}
              />
            )}

            {tab === 'portrait' && (
              <PortraitTab
                params={params}
                aiSummary={aiSummary}
                aiBusy={aiBusy}
                hasPhoto={hasPhoto}
                editorUi={editorUi}
                onUpdateEditorUi={onUpdateEditorUi}
                onParamsChange={onParamsChange}
                onRunAiAnalysis={onRunAiAnalysis}
              />
            )}

            {tab === 'clothes' && (
              <ClothesTab
                params={params}
                hasPhoto={hasPhoto}
                aiBusy={aiBusy}
                onParamsChange={onParamsChange}
              />
            )}

            {tab === 'background' && (
              <BackgroundTab
                editorUi={editorUi}
                onUpdateEditorUi={onUpdateEditorUi}
                onOpenBgBrush={onActivateRepairTool}
              />
            )}

            {tab === 'crop' && (
              <Suspense fallback={<div className="p-4 text-xs text-pm-text-muted">加载构图工具...</div>}>
                <CompositionTab
                  params={params}
                  activeMeta={activeMeta}
                  hasPhoto={hasPhoto}
                  editorUi={editorUi}
                  onUpdateEditorUi={onUpdateEditorUi}
                  onParamsChange={onParamsChange}
                  onAutoStraighten={onAutoStraighten}
                  onAutoPerspective={onAutoPerspective}
                  onResetComposition={onResetComposition}
                  onCancelComposition={onCancelComposition}
                  onConfirmComposition={onConfirmComposition}
                />
              </Suspense>
            )}

            {tab === 'aiCreative' && (
              <Suspense fallback={<div className="p-4 text-xs text-pm-text-muted">加载 AI 创意...</div>}>
                <AiCreativeTab
                  hasPhoto={hasPhoto}
                  editorUi={editorUi}
                  aiState={aiCreativeState}
                  repairStatus={repairStatus}
                  onUpdateEditorUi={onUpdateEditorUi}
                  onSelectMode={onAiCreativeSelectMode}
                  onEraseObject={onAiCreativeEraseObject}
                  onClearSelection={onAiCreativeClearSelection}
                  onInvertMask={onAiCreativeInvertMask}
                  onClearTargetMask={onAiCreativeClearTargetMask}
                  onDetectPassersby={onAiCreativeDetectPassersby}
                  onTogglePasserby={onAiCreativeTogglePasserby}
                  onSelectAllPassersby={onAiCreativeSelectAllPassersby}
                  onErasePassersby={onAiCreativeErasePassersby}
                  onCommitSession={onAiCreativeCommitSession}
                  onCancelSession={onAiCreativeCancelSession}
                  onRepairAction={onRepairAction}
                />
              </Suspense>
            )}

            {tab === 'history' && (
              <HistoryTab history={history} onJumpHistory={onJumpHistory} />
            )}
          </div>

          {tab !== 'crop' && tab !== 'history' && tab !== 'aiCreative' && (
            <BottomPresetBar
              hasPhoto={hasPhoto}
              onSavePreset={onSavePreset}
              onSyncSelected={onSyncSelected}
            />
          )}
        </aside>
      )}

      {/* Far-Right Vertical Icon Rail (42px) */}
      <nav className="w-[42px] bg-pm-surface-2 border-l border-pm-border py-2 flex flex-col items-center justify-between shrink-0 select-none">
        <div className="flex flex-col items-center gap-1.5 w-full px-1">
          {RAIL_ITEMS.map((item) => {
            const active = tab === item.id && !collapsed;
            return (
              <React.Fragment key={item.id}>
                {item.dividerBefore && <div className="w-5 h-px bg-pm-hover my-1" />}
                <button
                  type="button"
                  onClick={() => {
                    if (collapsed) setCollapsed(false);
                    onTabChange(item.id);
                  }}
                  title={item.label}
                  className={`w-9 h-9 rounded-md flex items-center justify-center transition ${
                    active
                      ? 'bg-pm-hover text-pm-text-1 font-medium shadow-sm'
                      : 'text-pm-text-3 hover:bg-pm-surface-3 hover:text-pm-text-1'
                  }`}
                >
                  {item.icon}
                  <span className="sr-only">{item.label}</span>
                </button>
              </React.Fragment>
            );
          })}
        </div>

        <button
          type="button"
          onClick={() => setCollapsed((v) => !v)}
          title={collapsed ? '展开右侧面板' : '收起右侧面板'}
          className="w-8 h-8 rounded hover:bg-pm-surface-3 text-pm-text-muted hover:text-pm-text-1 flex items-center justify-center transition"
        >
          <ChevronRight
            className={`w-4 h-4 transition-transform ${collapsed ? 'rotate-180' : ''}`}
          />
        </button>
      </nav>
    </div>
  );
});
