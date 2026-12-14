import React, { useState } from 'react';
import {
  Brush,
  Check,
  CheckCircle2,
  ChevronDown,
  Contrast,
  Eraser,
  Eye,
  EyeOff,
  MousePointerClick,
  Paintbrush2,
  Redo2,
  RotateCcw,
  ScanSearch,
  Shield,
  Sparkles,
  Trash2,
  Undo2,
  UserCheck,
  UserX,
  Users,
  Wand2,
  Zap,
} from 'lucide-react';
import type { AiCreativeRuntimeState, AiCreativeSubMode } from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import { ResetSlider } from '../ResetSlider';

interface AiCreativeTabProps {
  hasPhoto: boolean;
  editorUi: EditorUiState;
  aiState: AiCreativeRuntimeState;
  repairStatus: { count: number; canUndo: boolean; canRedo: boolean; active: boolean } | null;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onSelectMode: (mode: AiCreativeSubMode) => void;
  onEraseObject: () => void;
  onClearSelection: () => void;
  onInvertMask: () => void;
  onClearTargetMask: () => void;
  onDetectPassersby: () => void;
  onTogglePasserby: (id: number) => void;
  onSelectAllPassersby: (selectAll: boolean) => void;
  onErasePassersby: () => void;
  onCommitSession: () => void;
  onCancelSession: () => void;
  onRepairAction: (action: 'undo' | 'redo' | 'clear') => void;
}

export const AiCreativeTab: React.FC<AiCreativeTabProps> = ({
  hasPhoto,
  editorUi,
  aiState,
  repairStatus,
  onUpdateEditorUi,
  onSelectMode,
  onEraseObject,
  onClearSelection,
  onInvertMask,
  onClearTargetMask,
  onDetectPassersby,
  onTogglePasserby,
  onSelectAllPassersby,
  onErasePassersby,
  onCommitSession,
  onCancelSession,
  onRepairAction,
}) => {
  const [protectOpen, setProtectOpen] = useState(true);

  const activeMode = editorUi.aiCreativeMode;
  const selectedSet = new Set(aiState.selectedPasserbyIds);
  const protectedCount = aiState.passerbyCandidates.length - aiState.selectedPasserbyIds.length;
  const hasObjectSelection = Boolean(aiState.hasMask);
  const canErasePasserby = aiState.selectedPasserbyIds.length > 0 || aiState.hasMask;

  return (
    <div className="flex flex-col h-full bg-pm-surface-1">
      {/* Header */}
      <div className="px-3 py-2.5 border-b border-pm-border flex items-center justify-between shrink-0">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-4 h-4 text-pm-accent" />
          <h2 className="text-xs font-semibold text-pm-text-1">
            {activeMode === 'object' ? '智能消除' : 'AI 祛路人'}
          </h2>
        </div>
        <button
          type="button"
          onClick={() => onUpdateEditorUi({ aiShowMaskOverlay: !editorUi.aiShowMaskOverlay })}
          title={editorUi.aiShowMaskOverlay ? '隐藏选区高亮' : '显示选区高亮'}
          className={`h-7 px-2.5 rounded-md border text-[11px] flex items-center gap-1 transition ${
            editorUi.aiShowMaskOverlay
              ? 'bg-pm-surface-3 border-pm-border-strong text-pm-text-1 font-medium'
              : 'bg-pm-surface-0 border-pm-border text-pm-text-muted'
          }`}
        >
          {editorUi.aiShowMaskOverlay ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
          <span>选区显示</span>
        </button>
      </div>

      {/* Top Mode Switcher */}
      <div className="px-3 pt-2.5 pb-2 shrink-0">
        <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-pm-surface-0 border border-pm-border">
          <button
            type="button"
            disabled={!hasPhoto || aiState.busy}
            onClick={() => onSelectMode('object')}
            className={`h-8 rounded-lg text-xs font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
              activeMode === 'object'
                ? 'bg-pm-surface-3 text-pm-text-1 shadow-sm border border-pm-border-strong'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            <Eraser className="w-3.5 h-3.5 text-pm-accent" />
            <span>智能去杂物</span>
          </button>
          <button
            type="button"
            disabled={!hasPhoto || aiState.busy}
            onClick={() => onSelectMode('passerby')}
            className={`h-8 rounded-lg text-xs font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
              activeMode === 'passerby'
                ? 'bg-pm-surface-3 text-pm-text-1 shadow-sm border border-pm-border-strong'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            <Users className="w-3.5 h-3.5 text-pm-accent" />
            <span>AI 祛路人</span>
          </button>
        </div>
      </div>

      {/* Scrollable Card Content */}
      <div className="flex-1 overflow-y-auto px-3 pb-3 space-y-2.5">
        {aiState.hint && (
          <div className="rounded-xl bg-pm-accent/10 border border-pm-accent/35 px-3 py-2 text-[11px] text-pm-text-1 leading-snug">
            {aiState.hint}
          </div>
        )}

        {/* ==================== SMART ERASE (去杂物) ==================== */}
        {activeMode === 'object' && (
          <>
            {/* Card 1: Dual Engine Mode Cards + Auto-Erase Toggle */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2.5">
              <div className="text-[11px] font-medium text-pm-text-1">消除模式</div>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiEraseEngine: 'deep' })}
                  className={`p-2.5 rounded-lg border text-left transition space-y-1 ${
                    editorUi.aiEraseEngine === 'deep'
                      ? 'border-pm-accent bg-pm-accent/15 text-pm-text-1'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:border-pm-border-strong'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold flex items-center gap-1">
                      <Wand2 className="w-3.5 h-3.5 text-pm-accent" />
                      深度消除
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-pm-accent/20 text-pm-accent text-[9px] font-semibold">
                      AI
                    </span>
                  </div>
                  <div className="text-[10px] text-pm-text-3 leading-tight">
                    无缝纹理重建 · 复杂背景首选
                  </div>
                </button>

                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiEraseEngine: 'fast' })}
                  className={`p-2.5 rounded-lg border text-left transition space-y-1 ${
                    editorUi.aiEraseEngine === 'fast'
                      ? 'border-pm-accent bg-pm-accent/15 text-pm-text-1'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:border-pm-border-strong'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold flex items-center gap-1">
                      <Zap className="w-3.5 h-3.5 text-pm-gold" />
                      快速消除
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-pm-gold/20 text-pm-gold text-[9px] font-semibold">
                      极速
                    </span>
                  </div>
                  <div className="text-[10px] text-pm-text-3 leading-tight">
                    毫秒级修补 · 杂点细线即涂即消
                  </div>
                </button>
              </div>

              <label className="flex items-center justify-between pt-1.5 border-t border-pm-border cursor-pointer">
                <span className="text-[11px] text-pm-text-2">每次涂抹笔触后自动消除</span>
                <input
                  type="checkbox"
                  checked={editorUi.aiAutoEraseAfterStroke}
                  onChange={(e) =>
                    onUpdateEditorUi({ aiAutoEraseAfterStroke: e.target.checked })
                  }
                  className="accent-[#EE2B5B] w-3.5 h-3.5"
                />
              </label>
            </div>

            {/* Card 2: Smart Selection & Brush Range Editing */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-pm-text-1">选区与画笔范围</span>
                <div className="flex items-center gap-1">
                  <button
                    type="button"
                    disabled={aiState.busy || !hasObjectSelection}
                    onClick={onInvertMask}
                    title="反选蒙版"
                    className="h-6 px-2 rounded bg-pm-surface-1 hover:bg-pm-hover border border-pm-border disabled:opacity-35 text-[11px] text-pm-text-2 hover:text-pm-text-1 flex items-center gap-1"
                  >
                    <Contrast className="w-3 h-3" />
                    <span>反选</span>
                  </button>
                  <button
                    type="button"
                    disabled={
                      aiState.busy || (!hasObjectSelection && aiState.objectPoints.length === 0)
                    }
                    onClick={onClearTargetMask}
                    title="清空当前选区"
                    className="h-6 px-2 rounded bg-pm-surface-1 hover:bg-pm-hover border border-pm-border disabled:opacity-35 text-[11px] text-pm-text-2 hover:text-pm-text-1 flex items-center gap-1"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>清空</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiObjectTool: 'select' })}
                  className={`h-8 rounded-lg border text-[11px] flex items-center justify-center gap-1 transition ${
                    editorUi.aiObjectTool === 'select'
                      ? 'border-pm-accent bg-pm-accent/15 text-pm-text-1 font-medium'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                  }`}
                >
                  <MousePointerClick className="w-3.5 h-3.5" />
                  <span>智能选物</span>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiObjectTool: 'brush' })}
                  className={`h-8 rounded-lg border text-[11px] flex items-center justify-center gap-1 transition ${
                    editorUi.aiObjectTool === 'brush'
                      ? 'border-pm-accent bg-pm-accent/15 text-pm-text-1 font-medium'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                  }`}
                >
                  <Brush className="w-3.5 h-3.5" />
                  <span>添加画笔</span>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateEditorUi({ aiObjectTool: 'eraser' })}
                  className={`h-8 rounded-lg border text-[11px] flex items-center justify-center gap-1 transition ${
                    editorUi.aiObjectTool === 'eraser'
                      ? 'border-[#F59E0B] bg-[#F59E0B]/15 text-pm-text-1 font-medium'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                  }`}
                >
                  <Eraser className="w-3.5 h-3.5" />
                  <span>减去橡皮</span>
                </button>
              </div>

              <p className="text-[10px] text-pm-text-3 leading-relaxed">
                {editorUi.aiObjectTool === 'select'
                  ? '左键点选或拖拽框选杂物（SAM 2 吸附边缘），右键点击排除局部误选。'
                  : '在画布拖拽涂抹编辑范围；按住 Alt 临时切换加/减，按 [ / ] 调节画笔大小。'}
              </p>

              {editorUi.aiObjectTool !== 'select' && (
                <ResetSlider
                  label="画笔大小"
                  value={editorUi.aiBrushSize}
                  min={8}
                  max={140}
                  step={2}
                  defaultValue={36}
                  unit="px"
                  onChange={(v) => onUpdateEditorUi({ aiBrushSize: v })}
                />
              )}

              <ResetSlider
                label="边缘扩展（阴影覆盖）"
                value={editorUi.aiObjectDilatePx}
                min={0}
                max={32}
                step={1}
                defaultValue={14}
                unit="px"
                onChange={(v) => onUpdateEditorUi({ aiObjectDilatePx: v })}
              />

              <ResetSlider
                label="边缘羽化过渡"
                value={editorUi.aiObjectFeatherPx}
                min={1}
                max={24}
                step={1}
                defaultValue={8}
                unit="px"
                onChange={(v) => onUpdateEditorUi({ aiObjectFeatherPx: v })}
              />
            </div>

            {/* Card 3: Collapsible Subject Protection Card */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border overflow-hidden">
              <div className="px-3 py-2.5 flex items-center justify-between">
                <button
                  type="button"
                  onClick={() => setProtectOpen((v) => !v)}
                  className="flex items-center gap-1.5 text-[11px] font-medium text-pm-text-1"
                >
                  <Shield className="w-3.5 h-3.5 text-pm-success" />
                  <span>主体保护</span>
                  <ChevronDown
                    className={`w-3.5 h-3.5 text-pm-text-3 transition-transform ${
                      protectOpen ? '' : '-rotate-90'
                    }`}
                  />
                </button>
                <input
                  type="checkbox"
                  checked={editorUi.aiSubjectProtectEnabled}
                  onChange={(e) =>
                    onUpdateEditorUi({ aiSubjectProtectEnabled: e.target.checked })
                  }
                  className="accent-[#4EC978] w-3.5 h-3.5 cursor-pointer"
                />
              </div>

              {protectOpen && (
                <div className="px-3 pb-3 pt-1.5 border-t border-pm-border space-y-2.5">
                  <div className="space-y-1">
                    <div className="text-[10px] text-pm-text-3">保护范围</div>
                    <div className="grid grid-cols-2 gap-1.5">
                      <button
                        type="button"
                        disabled={!editorUi.aiSubjectProtectEnabled}
                        onClick={() => onUpdateEditorUi({ aiSubjectProtectScope: 'subject' })}
                        className={`h-7 rounded-md border text-[11px] transition disabled:opacity-40 ${
                          editorUi.aiSubjectProtectScope === 'subject'
                            ? 'border-pm-success/70 bg-pm-success/15 text-pm-success font-medium'
                            : 'border-pm-border bg-pm-surface-1 text-pm-text-2'
                        }`}
                      >
                        仅主体
                      </button>
                      <button
                        type="button"
                        disabled={!editorUi.aiSubjectProtectEnabled}
                        onClick={() =>
                          onUpdateEditorUi({ aiSubjectProtectScope: 'subjectRelated' })
                        }
                        className={`h-7 rounded-md border text-[11px] transition disabled:opacity-40 ${
                          editorUi.aiSubjectProtectScope === 'subjectRelated'
                            ? 'border-pm-success/70 bg-pm-success/15 text-pm-success font-medium'
                            : 'border-pm-border bg-pm-surface-1 text-pm-text-2'
                        }`}
                      >
                        主体及关联物品
                      </button>
                    </div>
                  </div>
                  <label className="flex items-center justify-between text-[11px] text-pm-text-2 cursor-pointer">
                    <span className={!editorUi.aiSubjectProtectEnabled ? 'opacity-45' : ''}>
                      外边缘优化（保护发丝/肩线）
                    </span>
                    <input
                      type="checkbox"
                      disabled={!editorUi.aiSubjectProtectEnabled}
                      checked={editorUi.aiSubjectOuterEdgeOpt}
                      onChange={(e) =>
                        onUpdateEditorUi({ aiSubjectOuterEdgeOpt: e.target.checked })
                      }
                      className="accent-[#4EC978] w-3.5 h-3.5"
                    />
                  </label>
                </div>
              )}
            </div>

            {/* Card 4: Selection Status & Primary Action */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-pm-text-3">当前选区</span>
                {hasObjectSelection ? (
                  <span className="text-pm-success flex items-center gap-1 font-medium">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    已就绪
                    {aiState.objectIou !== null && ` (${Math.round(aiState.objectIou * 100)}%)`}
                  </span>
                ) : (
                  <span className="text-pm-text-muted">请在画布点选或涂抹目标</span>
                )}
              </div>

              <button
                type="button"
                disabled={!hasPhoto || aiState.busy || !hasObjectSelection}
                onClick={onEraseObject}
                className="w-full h-9 rounded-lg bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition shadow-sm"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>
                  {aiState.busy
                    ? editorUi.aiEraseEngine === 'fast'
                      ? '极速消除中...'
                      : 'AI 深度重建中...'
                    : '开始消除'}
                </span>
              </button>
            </div>
          </>
        )}

        {/* ==================== AI PASSERBY REMOVAL (AI 祛路人) ==================== */}
        {activeMode === 'passerby' && (
          <>
            {/* Top Dual Actions: 智能识别 | 编辑选区 */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2.5">
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={!hasPhoto || aiState.busy}
                  onClick={onDetectPassersby}
                  className="h-9 rounded-lg bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-45 border border-pm-border-strong text-xs text-pm-text-1 font-medium flex items-center justify-center gap-1.5 transition"
                >
                  <ScanSearch className="w-3.5 h-3.5 text-pm-accent" />
                  <span>{aiState.busy ? '识别中...' : '智能识别'}</span>
                </button>
                <button
                  type="button"
                  disabled={!hasPhoto || aiState.busy}
                  onClick={() =>
                    onUpdateEditorUi({
                      aiPasserbyEditMask: !editorUi.aiPasserbyEditMask,
                      aiPasserbyEraseBack: false,
                    })
                  }
                  className={`h-9 rounded-lg border text-xs font-medium flex items-center justify-center gap-1.5 transition disabled:opacity-45 ${
                    editorUi.aiPasserbyEditMask
                      ? 'border-pm-accent bg-pm-accent/15 text-pm-text-1'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-1 hover:bg-pm-hover'
                  }`}
                >
                  <Brush className="w-3.5 h-3.5 text-pm-accent" />
                  <span>{editorUi.aiPasserbyEditMask ? '完成选区' : '编辑选区'}</span>
                </button>
              </div>

              {/* 3-State Guidance & Clickable Person Badges */}
              {!aiState.passerbyScanned && !aiState.busy && (
                <div className="rounded-lg bg-pm-surface-1 border border-pm-border px-2.5 py-2 text-[11px] text-pm-text-3 leading-relaxed">
                  点击「智能识别」自动区分主角与背景路人，或点击「编辑选区」直接在画布涂抹待祛除区域。
                </div>
              )}

              {aiState.passerbyScanned && aiState.passerbyCandidates.length === 0 && !aiState.busy && (
                <div className="rounded-lg bg-pm-surface-1 border border-pm-border px-2.5 py-2 text-[11px] text-pm-text-2 leading-relaxed">
                  {aiState.passerbyApplied
                    ? '已完成路人祛除。可开启下方「蒙版精修」擦回局部原图细节，或重新识别。'
                    : '未检测到明显背景路人，请点击「编辑选区」使用画笔手动涂抹需要祛除的路人。'}
                </div>
              )}

              {aiState.passerbyCandidates.length > 0 && (
                <div className="space-y-1.5 pt-1">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="text-pm-text-2">
                      共 {aiState.passerbyCandidates.length} 人 · 保护{' '}
                      <span className="text-pm-success">{protectedCount}</span> · 祛除{' '}
                      <span className="text-pm-accent">{aiState.selectedPasserbyIds.length}</span>
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => onSelectAllPassersby(true)}
                        className="text-[11px] text-pm-text-2 hover:text-pm-text-1 px-1"
                      >
                        全选
                      </button>
                      <span className="text-pm-text-muted">|</span>
                      <button
                        type="button"
                        onClick={() => onSelectAllPassersby(false)}
                        className="text-[11px] text-pm-text-2 hover:text-pm-text-1 px-1"
                      >
                        全保护
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1 max-h-44 overflow-y-auto pr-0.5">
                    {aiState.passerbyCandidates.map((cand, idx) => {
                      const willErase = selectedSet.has(cand.id);
                      return (
                        <button
                          key={cand.id}
                          type="button"
                          disabled={aiState.busy}
                          onClick={() => onTogglePasserby(cand.id)}
                          className={`w-full px-2.5 py-1.5 rounded-lg border text-left flex items-center justify-between transition ${
                            willErase
                              ? 'border-pm-accent/70 bg-pm-accent/15 text-pm-text-1'
                              : 'border-pm-success/45 bg-pm-success/10 text-pm-text-1'
                          }`}
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            {willErase ? (
                              <UserX className="w-3.5 h-3.5 text-pm-accent shrink-0" />
                            ) : (
                              <UserCheck className="w-3.5 h-3.5 text-pm-success shrink-0" />
                            )}
                            <div className="min-w-0">
                              <div className="text-[11px] font-medium truncate">
                                人物 #{idx + 1} · {willErase ? '路人（待祛除）' : '主角（已保护）'}
                              </div>
                              <div className="text-[10px] text-pm-text-3">
                                占比 {(cand.areaRatio * 100).toFixed(1)}% · 景深{' '}
                                {Math.round(cand.depthScore * 100)}
                              </div>
                            </div>
                          </div>
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded shrink-0 font-medium ${
                              willErase
                                ? 'bg-pm-accent/20 text-pm-accent'
                                : 'bg-pm-success/20 text-pm-success'
                            }`}
                          >
                            {willErase ? '祛除' : '保留'}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[10px] text-pm-text-3">
                    点击列表或画布中的红/绿人物框可即时切换保护状态。
                  </p>
                </div>
              )}
            </div>

            {/* Fine-tune Sliders Card */}
            <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2.5">
              <ResetSlider
                label="脚影与边缘扩展"
                value={editorUi.aiPasserbyDilatePx}
                min={0}
                max={32}
                step={1}
                defaultValue={14}
                unit="px"
                onChange={(v) => onUpdateEditorUi({ aiPasserbyDilatePx: v })}
              />
              <ResetSlider
                label="边缘羽化过渡"
                value={editorUi.aiPasserbyFeatherPx}
                min={1}
                max={24}
                step={1}
                defaultValue={8}
                unit="px"
                onChange={(v) => onUpdateEditorUi({ aiPasserbyFeatherPx: v })}
              />

              <button
                type="button"
                disabled={!hasPhoto || aiState.busy || !canErasePasserby}
                onClick={onErasePassersby}
                className="w-full h-9 rounded-lg bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-white text-xs font-semibold flex items-center justify-center gap-1.5 transition shadow-sm"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>
                  {aiState.busy
                    ? '正在祛除路人...'
                    : aiState.selectedPasserbyIds.length > 0
                      ? `开始祛除 (${aiState.selectedPasserbyIds.length} 人)`
                      : '开始祛除选区'}
                </span>
              </button>
            </div>

            {/* Post-Apply Mask Erase-Back Card (蒙版精修 / 擦回原图) */}
            {(aiState.passerbyApplied || (repairStatus?.count ?? 0) > 0) && (
              <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-1.5 text-[11px] font-medium text-pm-text-1">
                    <Paintbrush2 className="w-3.5 h-3.5 text-pm-success" />
                    <span>蒙版精修（擦回原图）</span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      onUpdateEditorUi({
                        aiPasserbyEraseBack: !editorUi.aiPasserbyEraseBack,
                        aiPasserbyEditMask: false,
                      })
                    }
                    className={`h-7 px-2.5 rounded-md text-[11px] font-medium transition ${
                      editorUi.aiPasserbyEraseBack
                        ? 'bg-pm-success/20 text-pm-success border border-pm-success/60'
                        : 'bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1 border border-pm-border'
                    }`}
                  >
                    {editorUi.aiPasserbyEraseBack ? '精修中' : '开启画笔'}
                  </button>
                </div>
                <p className="text-[10px] text-pm-text-3 leading-relaxed">
                  若误擦了前景衣服或局部细节，开启画笔在画布涂抹即可无损擦回原图（按 Alt 可恢复消除）。
                </p>
              </div>
            )}
          </>
        )}

        {/* Shared Undo / Redo / Clear Card */}
        <div className="rounded-xl bg-pm-surface-2 border border-pm-border p-3 space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-pm-text-1 font-medium">消除历史记录</span>
            <span className="text-[10px] text-pm-text-3">
              {repairStatus && repairStatus.count > 0
                ? `已应用 ${repairStatus.count} 处无损修补`
                : '当前无消除记录'}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              disabled={!repairStatus?.canUndo || aiState.busy}
              onClick={() => onRepairAction('undo')}
              className="h-7 rounded-lg bg-pm-surface-1 hover:bg-pm-hover disabled:opacity-35 border border-pm-border text-[11px] text-pm-text-1 flex items-center justify-center gap-1"
            >
              <Undo2 className="w-3.5 h-3.5" />
              <span>撤销</span>
            </button>
            <button
              type="button"
              disabled={!repairStatus?.canRedo || aiState.busy}
              onClick={() => onRepairAction('redo')}
              className="h-7 rounded-lg bg-pm-surface-1 hover:bg-pm-hover disabled:opacity-35 border border-pm-border text-[11px] text-pm-text-1 flex items-center justify-center gap-1"
            >
              <Redo2 className="w-3.5 h-3.5" />
              <span>重做</span>
            </button>
            <button
              type="button"
              disabled={!repairStatus?.active || aiState.busy}
              onClick={() => onRepairAction('clear')}
              className="h-7 rounded-lg bg-pm-surface-1 hover:bg-pm-hover disabled:opacity-35 border border-pm-border text-[11px] text-pm-text-1 flex items-center justify-center gap-1"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>清空</span>
            </button>
          </div>
        </div>
      </div>

      {/* Session Footer: 关闭返回 | 完成返回 */}
      <div className="px-3 py-2.5 border-t border-pm-border bg-pm-surface-2 grid grid-cols-2 gap-2 shrink-0">
        <button
          type="button"
          disabled={aiState.busy}
          onClick={() => {
            onClearSelection();
            onCancelSession();
          }}
          className="h-8 rounded-lg bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border-strong text-xs text-pm-text-1 font-medium transition"
        >
          关闭返回
        </button>
        <button
          type="button"
          disabled={aiState.busy}
          onClick={onCommitSession}
          className="h-8 rounded-lg bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-xs text-white font-semibold flex items-center justify-center gap-1 transition"
        >
          <Check className="w-3.5 h-3.5" />
          <span>完成返回</span>
        </button>
      </div>
    </div>
  );
};
