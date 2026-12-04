import React, { useState } from 'react';
import {
  CheckCircle2,
  Eraser,
  Eye,
  EyeOff,
  MousePointerClick,
  Redo2,
  RotateCcw,
  ScanSearch,
  Sparkles,
  SquareDashedMousePointer,
  Trash2,
  Undo2,
  UserCheck,
  UserX,
  Users,
} from 'lucide-react';
import type { AiCreativeRuntimeState, AiCreativeSubMode } from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import { ResetSlider } from '../ResetSlider';
import { AccordionSection } from './InspectorCommon';

interface AiCreativeTabProps {
  hasPhoto: boolean;
  turingUi: TuringUiState;
  aiState: AiCreativeRuntimeState;
  repairStatus: { count: number; canUndo: boolean; canRedo: boolean; active: boolean } | null;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onSelectMode: (mode: AiCreativeSubMode) => void;
  onEraseObject: () => void;
  onClearSelection: () => void;
  onDetectPassersby: () => void;
  onTogglePasserby: (id: number) => void;
  onSelectAllPassersby: (selectAll: boolean) => void;
  onErasePassersby: () => void;
  onRepairAction: (action: 'undo' | 'redo' | 'clear') => void;
}

export const AiCreativeTab: React.FC<AiCreativeTabProps> = ({
  hasPhoto,
  turingUi,
  aiState,
  repairStatus,
  onUpdateTuringUi,
  onSelectMode,
  onEraseObject,
  onClearSelection,
  onDetectPassersby,
  onTogglePasserby,
  onSelectAllPassersby,
  onErasePassersby,
  onRepairAction,
}) => {
  const [futureOpen, setFutureOpen] = useState(false);

  const activeMode = turingUi.aiCreativeMode;
  const selectedSet = new Set(aiState.selectedPasserbyIds);
  const protectedCount = aiState.passerbyCandidates.length - aiState.selectedPasserbyIds.length;

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="px-3 py-2.5 border-b border-[#25252A] flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Sparkles className="w-3.5 h-3.5 text-[#EE2B5B]" />
          <h2 className="text-xs font-semibold text-[#F2F2F5]">AI 创意</h2>
        </div>
        <button
          type="button"
          onClick={() => onUpdateTuringUi({ aiShowMaskOverlay: !turingUi.aiShowMaskOverlay })}
          title={turingUi.aiShowMaskOverlay ? '隐藏选区高亮' : '显示选区高亮'}
          className={`h-6 px-2 rounded border text-[10px] flex items-center gap-1 transition ${
            turingUi.aiShowMaskOverlay
              ? 'bg-[#25252B] border-[#383842] text-[#E4E4EA]'
              : 'bg-[#161618] border-[#282830] text-[#7E7E8A]'
          }`}
        >
          {turingUi.aiShowMaskOverlay ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
          <span>选区显示</span>
        </button>
      </div>

      {/* Mode Selector Cards */}
      <div className="p-3 border-b border-[#25252A] space-y-2">
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={!hasPhoto}
            onClick={() => onSelectMode('object')}
            className={`p-2 rounded-lg border text-left transition flex flex-col gap-1 disabled:opacity-40 ${
              activeMode === 'object'
                ? 'border-[#EE2B5B] bg-[#2A1820] text-white'
                : 'border-[#2A2A32] bg-[#141416] text-[#A6A6B2] hover:border-[#3E3E4A] hover:text-white'
            }`}
          >
            <div className="flex items-center gap-1.5 text-xs font-medium">
              <Eraser className="w-3.5 h-3.5 text-[#EE2B5B]" />
              <span>AI 去杂物</span>
            </div>
            <span className="text-[10px] text-[#8E8E98] leading-tight">
              点击/框选智能吸附消除
            </span>
          </button>

          <button
            type="button"
            disabled={!hasPhoto}
            onClick={() => onSelectMode('passerby')}
            className={`p-2 rounded-lg border text-left transition flex flex-col gap-1 disabled:opacity-40 ${
              activeMode === 'passerby'
                ? 'border-[#EE2B5B] bg-[#2A1820] text-white'
                : 'border-[#2A2A32] bg-[#141416] text-[#A6A6B2] hover:border-[#3E3E4A] hover:text-white'
            }`}
          >
            <div className="flex items-center gap-1.5 text-xs font-medium">
              <Users className="w-3.5 h-3.5 text-[#EE2B5B]" />
              <span>AI 去路人</span>
            </div>
            <span className="text-[10px] text-[#8E8E98] leading-tight">
              保护主角一键清除背景人
            </span>
          </button>
        </div>

        {aiState.hint && (
          <div className="rounded-md bg-[#141418] border border-[#2D2D38] px-2.5 py-1.5 text-[11px] text-[#F2A0B8] leading-snug">
            {aiState.hint}
          </div>
        )}
      </div>

      {/* Active Mode Controls */}
      <div className="flex-1 overflow-y-auto">
        {activeMode === 'object' && (
          <div className="p-3 space-y-3 border-b border-[#25252A]">
            <div className="space-y-1.5">
              <div className="text-[11px] font-medium text-[#D8D8E0]">选取方式</div>
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => onUpdateTuringUi({ aiObjectPromptMode: 'point' })}
                  className={`h-8 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition ${
                    turingUi.aiObjectPromptMode === 'point'
                      ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                      : 'border-[#2A2A32] bg-[#141416] text-[#9A9AA6] hover:text-white'
                  }`}
                >
                  <MousePointerClick className="w-3.5 h-3.5" />
                  <span>智能点选</span>
                </button>
                <button
                  type="button"
                  onClick={() => onUpdateTuringUi({ aiObjectPromptMode: 'box' })}
                  className={`h-8 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition ${
                    turingUi.aiObjectPromptMode === 'box'
                      ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                      : 'border-[#2A2A32] bg-[#141416] text-[#9A9AA6] hover:text-white'
                  }`}
                >
                  <SquareDashedMousePointer className="w-3.5 h-3.5" />
                  <span>框选识别</span>
                </button>
              </div>
              <p className="text-[10px] text-[#7E7E8A] leading-relaxed">
                {turingUi.aiObjectPromptMode === 'point'
                  ? '在画布上左键点击加选杂物、右键点击排除误选（也可直接拖拽拉框），SAM 2 自动吸附边缘。'
                  : '在画布上按住左键拖拽框住杂物，自动识别完整物体边界；右键可排除局部区域。'}
              </p>
            </div>

            <ResetSlider
              label="边缘扩展（阴影覆盖）"
              value={turingUi.aiObjectDilatePx}
              min={0}
              max={24}
              step={1}
              defaultValue={8}
              unit="px"
              onChange={(v) => onUpdateTuringUi({ aiObjectDilatePx: v })}
            />

            {/* Selection telemetry */}
            <div className="rounded-md bg-[#131316] border border-[#25252D] px-2.5 py-2 flex items-center justify-between text-[11px]">
              <span className="text-[#8E8E98]">当前选区状态</span>
              {aiState.overlayDataUrl ? (
                <span className="text-[#4EC978] flex items-center gap-1 font-medium">
                  <CheckCircle2 className="w-3 h-3" />
                  已就绪
                  {aiState.objectIou !== null && ` (${Math.round(aiState.objectIou * 100)}%)`}
                </span>
              ) : (
                <span className="text-[#6E6E78]">请在画布点选或框选目标</span>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={!hasPhoto || aiState.busy || !aiState.overlayDataUrl}
                onClick={onEraseObject}
                className="h-8 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] disabled:opacity-40 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition"
              >
                <Eraser className="w-3.5 h-3.5" />
                <span>{aiState.busy ? '消除中...' : '一键消除'}</span>
              </button>
              <button
                type="button"
                disabled={
                  aiState.busy || (!aiState.overlayDataUrl && aiState.objectPoints.length === 0)
                }
                onClick={onClearSelection}
                className="h-8 rounded-md bg-[#232329] hover:bg-[#2E2E36] disabled:opacity-40 border border-[#30303A] text-xs text-[#D8D8E0] flex items-center justify-center gap-1"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>清除选区</span>
              </button>
            </div>
          </div>
        )}

        {activeMode === 'passerby' && (
          <div className="p-3 space-y-3 border-b border-[#25252A]">
            <button
              type="button"
              disabled={!hasPhoto || aiState.busy}
              onClick={onDetectPassersby}
              className="w-full h-8 rounded-md bg-[#25252D] hover:bg-[#31313B] disabled:opacity-45 border border-[#363644] text-xs text-white font-medium flex items-center justify-center gap-1.5 transition"
            >
              <ScanSearch className="w-3.5 h-3.5 text-[#EE2B5B]" />
              <span>
                {aiState.busy
                  ? '正在识别主角与路人...'
                  : aiState.passerbyCandidates.length > 0
                    ? '重新智能识别路人'
                    : '一键智能识别路人'}
              </span>
            </button>

            <ResetSlider
              label="脚影与边缘扩展"
              value={turingUi.aiPasserbyDilatePx}
              min={0}
              max={28}
              step={1}
              defaultValue={12}
              unit="px"
              onChange={(v) => onUpdateTuringUi({ aiPasserbyDilatePx: v })}
            />

            {aiState.passerbyCandidates.length > 0 && (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#C8C8D2]">
                    共 {aiState.passerbyCandidates.length} 人 · 保护{' '}
                    <span className="text-[#4EC978]">{protectedCount}</span> · 待删{' '}
                    <span className="text-[#EE2B5B]">{aiState.selectedPasserbyIds.length}</span>
                  </span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => onSelectAllPassersby(true)}
                      className="text-[10px] text-[#9A9AA6] hover:text-white px-1"
                    >
                      全选
                    </button>
                    <span className="text-[#3C3C46]">|</span>
                    <button
                      type="button"
                      onClick={() => onSelectAllPassersby(false)}
                      className="text-[10px] text-[#9A9AA6] hover:text-white px-1"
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
                        className={`w-full px-2.5 py-1.5 rounded-md border text-left flex items-center justify-between transition ${
                          willErase
                            ? 'border-[#EE2B5B]/75 bg-[#2B1720] text-white'
                            : 'border-[#2ECC71]/45 bg-[#14231A] text-[#C6F3D6]'
                        }`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          {willErase ? (
                            <UserX className="w-3.5 h-3.5 text-[#EE2B5B] shrink-0" />
                          ) : (
                            <UserCheck className="w-3.5 h-3.5 text-[#4EC978] shrink-0" />
                          )}
                          <div className="min-w-0">
                            <div className="text-[11px] font-medium truncate">
                              人物 #{idx + 1} · {willErase ? '路人（待消除）' : '主角（已保护）'}
                            </div>
                            <div className="text-[9px] text-[#8E8E98]">
                              占比 {(cand.areaRatio * 100).toFixed(1)}% · 景深{' '}
                              {Math.round(cand.depthScore * 100)}
                            </div>
                          </div>
                        </div>
                        <span
                          className={`text-[10px] px-1.5 py-0.5 rounded shrink-0 ${
                            willErase
                              ? 'bg-[#EE2B5B]/25 text-[#FF8EAA]'
                              : 'bg-[#4EC978]/20 text-[#7CE5A5]'
                          }`}
                        >
                          {willErase ? '消除' : '保留'}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <p className="text-[10px] text-[#7E7E8A]">
                  提示：点击列表项或直接点击画布中的人物，即可在「保护主角 / 消除路人」间切换。
                </p>
              </div>
            )}

            <button
              type="button"
              disabled={!hasPhoto || aiState.busy || aiState.selectedPasserbyIds.length === 0}
              onClick={onErasePassersby}
              className="w-full h-8 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] disabled:opacity-40 text-white text-xs font-medium flex items-center justify-center gap-1.5 transition"
            >
              <Eraser className="w-3.5 h-3.5" />
              <span>
                {aiState.busy
                  ? '正在消除路人...'
                  : `一键消除选中路人 (${aiState.selectedPasserbyIds.length})`}
              </span>
            </button>
          </div>
        )}

        {/* Undo / Redo / Reset history for AI & Repair patches */}
        <div className="p-3 border-b border-[#25252A] space-y-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[#C8C8D2] font-medium">消除记录</span>
            <span className="text-[10px] text-[#8E8E98]">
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
              className="h-7 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-35 border border-[#2E2E38] text-[11px] text-[#D8D8E0] flex items-center justify-center gap-1"
            >
              <Undo2 className="w-3 h-3" />
              <span>撤销</span>
            </button>
            <button
              type="button"
              disabled={!repairStatus?.canRedo || aiState.busy}
              onClick={() => onRepairAction('redo')}
              className="h-7 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-35 border border-[#2E2E38] text-[11px] text-[#D8D8E0] flex items-center justify-center gap-1"
            >
              <Redo2 className="w-3 h-3" />
              <span>重做</span>
            </button>
            <button
              type="button"
              disabled={!repairStatus?.active || aiState.busy}
              onClick={() => onRepairAction('clear')}
              className="h-7 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-35 border border-[#2E2E38] text-[11px] text-[#D8D8E0] flex items-center justify-center gap-1"
            >
              <RotateCcw className="w-3 h-3" />
              <span>清空</span>
            </button>
          </div>
        </div>

        {/* Upcoming local creative capabilities */}
        <AccordionSection
          title="更多 AI 创意（规划中）"
          open={futureOpen}
          onToggle={() => setFutureOpen((v) => !v)}
        >
          <div className="space-y-1.5 pt-1 text-[11px] text-[#8E8E98]">
            <div className="rounded bg-[#141416] border border-[#25252C] px-2.5 py-1.5 flex items-center justify-between">
              <span>AI 仿色 / 样片迁移</span>
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-[#22222A] text-[#8E8E98]">
                规划中
              </span>
            </div>
            <div className="rounded bg-[#141416] border border-[#25252C] px-2.5 py-1.5 flex items-center justify-between">
              <span>AI 扩图 / 智能补边</span>
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-[#22222A] text-[#8E8E98]">
                规划中
              </span>
            </div>
            <div className="rounded bg-[#141416] border border-[#25252C] px-2.5 py-1.5 flex items-center justify-between">
              <span>高精度扩散消除扩展包</span>
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-[#22222A] text-[#8E8E98]">
                规划中
              </span>
            </div>
          </div>
        </AccordionSection>
      </div>
    </div>
  );
};
