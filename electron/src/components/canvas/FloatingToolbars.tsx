import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Droplet,
  Eraser,
  Eye,
  Maximize2,
  MoreHorizontal,
  Plus,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type { CanvasToolMode, PresetItem } from '../../types/editor';
import type { EditorUiState } from '../../state/editorUiState';
import type { LiquifyAction } from '../../hooks/useManualTools';
import { ResetSlider, EditorSwitch } from '../ResetSlider';
import { LIQUIFY_MODES } from './webglRenderer';

interface TopLeftToolbarsProps {
  canvasTool: CanvasToolMode;
  editorUi: EditorUiState;
  liquifyStatus?: { active: boolean; hasFreeze: boolean; canUndo: boolean; canRedo: boolean };
  repairStatus?: { active: boolean; count: number; canUndo: boolean; canRedo: boolean };
  repairSource?: [number, number] | null;
  hasAlignedOffset?: boolean;
  pickingRepairSource?: boolean;
  repairSourceHint: string | null;
  onClearRepairHint: () => void;
  onTogglePickRepairSource?: () => void;
  onResetRepairAligned?: () => void;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onLiquifyAction?: (action: LiquifyAction, arg?: boolean | number) => void;
  onRepairAction?: (action: 'undo' | 'redo' | 'clear') => void;
  onOpenAiCreativeTab?: () => void;
}

export const TopLeftToolbars: React.FC<TopLeftToolbarsProps> = React.memo(
  ({
    canvasTool,
    editorUi,
    liquifyStatus,
    repairStatus,
    repairSource = null,
    hasAlignedOffset = false,
    pickingRepairSource = false,
    repairSourceHint,
    onClearRepairHint,
    onTogglePickRepairSource,
    onResetRepairAligned,
    onCanvasToolChange,
    onUpdateEditorUi,
    onLiquifyAction,
    onRepairAction,
    onOpenAiCreativeTab,
  }) => (
    <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-2">
      <div
        onMouseDown={(e) => e.stopPropagation()}
        className="flex items-center bg-pm-surface-2/95 border border-pm-border rounded-lg p-1 gap-1 shadow-lg backdrop-blur"
      >
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
          title="手动液化 (支持推拉 / 向左推 / 重建 / 平滑 / 冻结)"
          className={`h-7 px-2.5 rounded flex items-center justify-center gap-1.5 text-[11px] font-medium transition ${
            canvasTool === 'liquify'
              ? 'bg-pm-accent text-white'
              : 'text-pm-text-2 hover:bg-pm-hover hover:text-pm-text-1'
          }`}
        >
          <Droplet className="w-3.5 h-3.5" />
          <span>液化</span>
        </button>
        <div className="w-px h-4 bg-pm-hover" />
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
          title="污点消除 / 修补画笔 / 仿制图章"
          className={`h-7 px-2.5 rounded flex items-center justify-center gap-1.5 text-[11px] font-medium transition ${
            canvasTool === 'remove'
              ? 'bg-pm-accent text-white'
              : 'text-pm-text-2 hover:bg-pm-hover hover:text-pm-text-1'
          }`}
        >
          <Eraser className="w-3.5 h-3.5" />
          <span>修补 / 图章</span>
        </button>
      </div>

      {canvasTool === 'liquify' && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="w-[272px] rounded-lg bg-pm-surface-2/95 border border-pm-border shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
        >
          <div className="flex items-center justify-between">
            <span className="font-medium text-pm-text-1">液化属性</span>
            <button
              type="button"
              onClick={() => onCanvasToolChange('none')}
              className="text-pm-text-muted hover:text-pm-text-1"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {LIQUIFY_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onUpdateEditorUi({ liquifyTool: m.id })}
                className={`py-1 rounded text-[10px] border transition ${
                  editorUi.liquifyTool === m.id
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <ResetSlider
            label="画笔大小"
            value={editorUi.liquifySize}
            min={5}
            max={240}
            step={1}
            defaultValue={40}
            onChange={(v) => onUpdateEditorUi({ liquifySize: v })}
          />
          <ResetSlider
            label="压力"
            value={editorUi.liquifyPressure}
            min={1}
            max={100}
            step={1}
            defaultValue={50}
            onChange={(v) => onUpdateEditorUi({ liquifyPressure: v })}
          />
          <ResetSlider
            label="速率"
            value={editorUi.liquifyRate}
            min={1}
            max={100}
            step={1}
            defaultValue={60}
            onChange={(v) => onUpdateEditorUi({ liquifyRate: v })}
          />
          <div className="space-y-1">
            <EditorSwitch
              label="固定边缘"
              checked={editorUi.liquifyPinEdges}
              onChange={(v) => {
                onUpdateEditorUi({ liquifyPinEdges: v });
                onLiquifyAction?.('pinEdges', v);
              }}
            />
            <EditorSwitch
              label="显示保护蒙版"
              checked={editorUi.liquifyShowMask}
              onChange={(v) => {
                onUpdateEditorUi({ liquifyShowMask: v });
                onLiquifyAction?.('showMask');
              }}
            />
            <EditorSwitch
              label="显示变形网格"
              checked={editorUi.liquifyShowMesh}
              onChange={(v) => onUpdateEditorUi({ liquifyShowMesh: v })}
            />
          </div>
          <div className="space-y-1 pt-0.5">
            <div className="text-[10px] text-pm-text-3">AI 一键保护 / 冻结蒙版</div>
            <div className="grid grid-cols-3 gap-1">
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezeFace')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[10px]"
              >
                保护人脸
              </button>
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezeOrgans')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[10px]"
              >
                保护五官
              </button>
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezePerson')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[10px]"
              >
                保护人物
              </button>
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezeBackground')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[10px]"
              >
                保护背景
              </button>
              <button
                type="button"
                onClick={() => onLiquifyAction?.('invertFreeze')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 text-[10px]"
              >
                反选冻结
              </button>
              <button
                type="button"
                disabled={!liquifyStatus?.hasFreeze}
                onClick={() => onLiquifyAction?.('clearFreeze')}
                className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[10px]"
              >
                清除冻结
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-1 pt-0.5">
            <button
              type="button"
              disabled={!liquifyStatus?.active}
              onClick={() => onLiquifyAction?.('scaleWarp', 0.5)}
              title="将当前全部液化变形幅度等比减弱 50%"
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[10px]"
            >
              全局减弱 50%
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.active}
              onPointerDown={(e) => {
                if (e.button !== 0) return;
                e.stopPropagation();
                onLiquifyAction?.('compareStart');
              }}
              onPointerUp={() => onLiquifyAction?.('compareEnd')}
              onPointerLeave={() => onLiquifyAction?.('compareEnd')}
              onPointerCancel={() => onLiquifyAction?.('compareEnd')}
              title="按住实时对比液化前原图（快捷键 \\）"
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 border border-pm-border text-pm-text-1 text-[10px] select-none"
            >
              按住对比
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            <button
              type="button"
              disabled={!liquifyStatus?.canUndo}
              onClick={() => onLiquifyAction?.('undo')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              撤销
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.canRedo}
              onClick={() => onLiquifyAction?.('redo')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              重做
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.active && !liquifyStatus?.hasFreeze}
              onClick={() => onLiquifyAction?.('reset')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              重置
            </button>
          </div>
          <p className="text-[10px] text-pm-text-muted leading-snug">
            [ / ] 调大小 · Shift+[ / ] 调压力 · Space 抓手 · \ 对比 · Ctrl+Z 撤销 · Alt 反向
          </p>
          <div className="grid grid-cols-2 gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={() => {
                onLiquifyAction?.('cancel');
                onCanvasToolChange('none');
              }}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover text-pm-text-1 text-[11px]"
            >
              取消
            </button>
            <button
              type="button"
              onClick={() => {
                onLiquifyAction?.('commit');
                onCanvasToolChange('none');
              }}
              className="py-1 rounded bg-pm-accent hover:bg-pm-accent-hover text-white font-medium text-[11px]"
            >
              确认
            </button>
          </div>
        </div>
      )}

      {canvasTool === 'remove' && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="w-[264px] rounded-lg bg-pm-surface-2/95 border border-pm-border shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
        >
          <div className="flex items-center justify-between">
            <span className="font-medium text-pm-text-1">
              {editorUi.repairMode === 'stamp'
                ? '仿制图章'
                : editorUi.repairMode === 'patch'
                  ? '修补画笔'
                  : '污点修复'}
              {repairStatus && repairStatus.count > 0 && (
                <span className="ml-1.5 text-[10px] text-pm-accent font-normal">
                  ({repairStatus.count})
                </span>
              )}
            </span>
            <button
              type="button"
              onClick={() => onCanvasToolChange('none')}
              className="text-pm-text-muted hover:text-pm-text-1"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                { id: 'spot', label: '污点修复' },
                { id: 'patch', label: '修补' },
                { id: 'stamp', label: '仿制图章' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onUpdateEditorUi({ repairMode: m.id });
                  onClearRepairHint();
                }}
                className={`py-1 rounded text-[10px] border transition ${
                  editorUi.repairMode === m.id
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                    : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          {(editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') && (
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => onTogglePickRepairSource?.()}
                className={`flex-1 py-1 px-2 rounded border text-[10px] flex items-center justify-center gap-1 transition ${
                  pickingRepairSource || (editorUi.repairMode === 'stamp' && !repairSource)
                    ? 'border-[#38D9F5] bg-[#38D9F5]/15 text-[#38D9F5] font-medium'
                    : 'border-pm-border bg-pm-surface-3 hover:bg-pm-hover text-pm-text-1'
                }`}
              >
                <Crosshair className="w-3 h-3" />
                <span>
                  {pickingRepairSource
                    ? '请在画布点击源点...'
                    : repairSource
                      ? '重设取样源 (Alt)'
                      : '吸取取样源 (Alt+点)'}
                </span>
              </button>
              {editorUi.repairAligned && hasAlignedOffset && (
                <button
                  type="button"
                  onClick={() => onResetRepairAligned?.()}
                  title="重置已锁定的对齐偏移，下一次涂抹从当前源点重新对齐"
                  className="py-1 px-1.5 rounded border border-pm-border bg-pm-surface-3 hover:bg-pm-hover text-pm-text-2 text-[10px] flex items-center gap-0.5 shrink-0"
                >
                  <RotateCcw className="w-2.5 h-2.5" />
                  <span>重置对齐</span>
                </button>
              )}
            </div>
          )}
          {editorUi.repairMode === 'stamp' && (
            <div className="space-y-1">
              <div className="text-[10px] text-pm-text-3">混合模式</div>
              <div className="grid grid-cols-5 gap-1">
                {(
                  [
                    { id: 'normal', label: '正常' },
                    { id: 'multiply', label: '叠底' },
                    { id: 'screen', label: '滤色' },
                    { id: 'darken', label: '变暗' },
                    { id: 'lighten', label: '变亮' },
                  ] as const
                ).map((b) => (
                  <button
                    key={b.id}
                    type="button"
                    onClick={() => onUpdateEditorUi({ repairBlendMode: b.id })}
                    className={`py-0.5 rounded text-[10px] border transition ${
                      editorUi.repairBlendMode === b.id
                        ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                        : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
                    }`}
                  >
                    {b.label}
                  </button>
                ))}
              </div>
            </div>
          )}
          <ResetSlider
            label="画笔大小"
            value={editorUi.repairSize}
            min={2}
            max={150}
            step={1}
            defaultValue={20}
            onChange={(v) => onUpdateEditorUi({ repairSize: v })}
          />
          <ResetSlider
            label="硬度"
            value={editorUi.repairDensity}
            min={0}
            max={100}
            step={1}
            defaultValue={65}
            onChange={(v) => onUpdateEditorUi({ repairDensity: v })}
          />
          <ResetSlider
            label="不透明度"
            value={editorUi.repairPressure}
            min={1}
            max={100}
            step={1}
            defaultValue={85}
            onChange={(v) => onUpdateEditorUi({ repairPressure: v })}
          />
          {(editorUi.repairMode === 'stamp' || editorUi.repairMode === 'patch') && (
            <>
              <EditorSwitch
                label="对齐取样"
                checked={editorUi.repairAligned}
                onChange={(v) => onUpdateEditorUi({ repairAligned: v })}
              />
              <EditorSwitch
                label="源纹理预览"
                checked={editorUi.repairShowOverlay}
                onChange={(v) => onUpdateEditorUi({ repairShowOverlay: v })}
              />
              {editorUi.repairShowOverlay && (
                <ResetSlider
                  label="预览透明度"
                  value={editorUi.repairOverlayOpacity}
                  min={15}
                  max={90}
                  step={5}
                  defaultValue={55}
                  onChange={(v) => onUpdateEditorUi({ repairOverlayOpacity: v })}
                />
              )}
            </>
          )}
          <EditorSwitch
            label="显示取样参考线"
            checked={editorUi.repairShowGuides}
            onChange={(v) => onUpdateEditorUi({ repairShowGuides: v })}
          />
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            <button
              type="button"
              disabled={!repairStatus?.canUndo}
              onClick={() => onRepairAction?.('undo')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              撤销
            </button>
            <button
              type="button"
              disabled={!repairStatus?.canRedo}
              onClick={() => onRepairAction?.('redo')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              重做
            </button>
            <button
              type="button"
              disabled={!repairStatus?.active}
              onClick={() => onRepairAction?.('clear')}
              className="py-1 rounded bg-pm-surface-3 hover:bg-pm-hover disabled:opacity-40 text-pm-text-1 text-[10px]"
            >
              清空
            </button>
          </div>
          {onOpenAiCreativeTab && (
            <button
              type="button"
              onClick={() => {
                onCanvasToolChange('none');
                onOpenAiCreativeTab();
              }}
              className="w-full py-1.5 rounded bg-pm-accent-soft hover:bg-pm-accent-soft border border-[#462332] text-[10px] text-[#F29CB5] flex items-center justify-center gap-1 transition"
            >
              <Sparkles className="w-3 h-3" />
              <span>大面积去杂物 / 去路人 → AI 创意</span>
            </button>
          )}
          {repairSourceHint ? (
            <p className="text-[10px] text-[#F5B041] leading-snug">{repairSourceHint}</p>
          ) : (
            <p className="text-[10px] text-pm-text-3 leading-snug">
              {editorUi.repairMode === 'spot'
                ? '点按或涂抹瑕疵自动匹配邻域并无痕融合 · [ / ] 调大小 · Space 抓手 · Ctrl+Z 撤销'
                : editorUi.repairMode === 'stamp'
                  ? '首次点击或 Alt+点击吸取源点，再涂抹目标区域 · Ctrl+Z 撤销 · [ / ] 调大小'
                  : 'Alt+点击自选源点（不选则自动匹配）并无痕融合 · Ctrl+Z 撤销 · Space 抓手'}
            </p>
          )}
        </div>
      )}
    </div>
  ),
);

interface TopRightPresetsProps {
  presets: PresetItem[];
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
}

export const TopRightPresets: React.FC<TopRightPresetsProps> = React.memo(
  ({ presets, onApplyPreset, onSavePreset, onDeletePreset }) => {
    const [presetOpen, setPresetOpen] = useState(false);
    const [presetName, setPresetName] = useState('');

    return (
      <div
        onMouseDown={(e) => e.stopPropagation()}
        className="absolute top-3 right-3 z-20 flex flex-col items-end"
      >
        <div className="h-8 px-2.5 rounded-md bg-pm-surface-2/95 border border-pm-border flex items-center gap-3 text-xs text-pm-text-1 shadow-lg">
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="hover:text-white font-medium"
          >
            预设
          </button>
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="text-pm-text-3 hover:text-white"
            title="管理预设"
          >
            <MoreHorizontal className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="text-pm-text-3 hover:text-white"
            title={presetOpen ? '收起预设面板' : '展开预设面板'}
          >
            {presetOpen ? (
              <ChevronRight className="w-3.5 h-3.5" />
            ) : (
              <ChevronLeft className="w-3.5 h-3.5" />
            )}
          </button>
        </div>

        {presetOpen && (
          <div className="mt-1.5 w-60 rounded-lg bg-pm-surface-2/95 border border-pm-border shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
            <form
              className="flex gap-1"
              onSubmit={(e) => {
                e.preventDefault();
                if (!presetName.trim()) return;
                onSavePreset(presetName.trim());
                setPresetName('');
              }}
            >
              <input
                type="text"
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                placeholder="新预设名称..."
                className="flex-1 min-w-0 bg-pm-surface-0 border border-pm-border focus:border-pm-accent rounded px-2 py-1 text-xs outline-none text-pm-text-1"
              />
              <button
                type="submit"
                className="px-2 py-1 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
              >
                <Plus className="w-3 h-3" />
                <span>保存</span>
              </button>
            </form>

            <div className="max-h-56 overflow-y-auto space-y-1">
              {presets.length === 0 ? (
                <div className="text-[11px] text-pm-text-muted text-center py-4">
                  暂无本地预设，可输入名称保存当前参数
                </div>
              ) : (
                presets.map((preset) => (
                  <div
                    key={preset.path}
                    className="flex items-center justify-between gap-1 bg-pm-surface-1 border border-pm-border hover:border-pm-accent/70 rounded px-2 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => onApplyPreset(preset.path)}
                      className="flex-1 text-left text-xs text-pm-text-1 hover:text-white truncate"
                    >
                      {preset.name}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeletePreset(preset.path)}
                      className="text-pm-text-muted hover:text-pm-accent p-0.5"
                      title="删除预设"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </div>
    );
  },
);

interface BottomZoomPillProps {
  zoom: number;
  onZoomFit: () => void;
  onZoomChange: (nextZoom: number) => void;
}

export const BottomZoomPill: React.FC<BottomZoomPillProps> = React.memo(
  ({ zoom, onZoomFit, onZoomChange }) => {
    const [zoomMenuOpen, setZoomMenuOpen] = useState(false);

    return (
      <div
        onMouseDown={(e) => e.stopPropagation()}
        className="absolute bottom-3 left-3 z-20"
      >
        <div className="h-7 px-2 rounded-md bg-pm-surface-2/95 border border-pm-border flex items-center gap-1.5 text-[11px] text-pm-text-1 shadow-lg">
          <button
            type="button"
            onClick={onZoomFit}
            title="适应窗口"
            className="text-pm-text-2 hover:text-white"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => setZoomMenuOpen((v) => !v)}
            className="flex items-center gap-1 font-mono tabular-nums hover:text-white"
          >
            <span>{Math.round(zoom * 100)}%</span>
            <ChevronDown className="w-3 h-3 text-pm-text-3" />
          </button>
        </div>

        {zoomMenuOpen && (
          <div
            className="absolute left-0 bottom-8 w-28 rounded-lg bg-pm-surface-2 border border-pm-border-strong shadow-2xl py-1 text-xs z-50"
            onMouseLeave={() => setZoomMenuOpen(false)}
          >
            {[
              { label: '适应窗口', action: onZoomFit },
              { label: '50%', action: () => onZoomChange(0.5) },
              { label: '100%', action: () => onZoomChange(1.0) },
              { label: '200%', action: () => onZoomChange(2.0) },
              { label: '400%', action: () => onZoomChange(4.0) },
            ].map((item) => (
              <button
                key={item.label}
                type="button"
                onClick={() => {
                  item.action();
                  setZoomMenuOpen(false);
                }}
                className="w-full px-3 py-1 text-left text-pm-text-1 hover:bg-pm-hover hover:text-white"
              >
                {item.label}
              </button>
            ))}
          </div>
        )}
      </div>
    );
  },
);

interface BottomCompareButtonProps {
  compareMode: 'none' | 'before' | 'split';
  onHoldStart: () => void;
  onHoldEnd: () => void;
}

export const BottomCompareButton: React.FC<BottomCompareButtonProps> = React.memo(
  ({ compareMode, onHoldStart, onHoldEnd }) => (
    <div
      onMouseDown={(e) => e.stopPropagation()}
      onPointerDown={(e) => e.stopPropagation()}
      className="absolute bottom-3 right-3 z-20 flex items-center gap-1.5"
    >
      <button
        type="button"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          onHoldStart();
        }}
        onMouseDown={(e) => {
          if (e.button !== 0) return;
          e.stopPropagation();
          onHoldStart();
        }}
        onPointerUp={(e) => {
          e.stopPropagation();
          onHoldEnd();
        }}
        onMouseUp={(e) => {
          e.stopPropagation();
          onHoldEnd();
        }}
        onPointerCancel={onHoldEnd}
        onKeyDown={(e) => {
          if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
            e.preventDefault();
            onHoldStart();
          }
        }}
        onKeyUp={(e) => {
          if (e.key === ' ' || e.key === 'Enter') {
            e.preventDefault();
            onHoldEnd();
          }
        }}
        title="按住查看原图，松开恢复效果图"
        className={`h-7 min-w-[78px] px-2.5 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition shadow-lg select-none ${
          compareMode === 'before'
            ? 'bg-pm-accent-soft border-pm-accent text-pm-accent'
            : 'bg-pm-surface-2/95 border-pm-border text-pm-text-1 hover:bg-pm-surface-3'
        }`}
      >
        {compareMode === 'before' ? (
          <Eye className="w-3 h-3" />
        ) : (
          <Square className="w-3 h-3 fill-current" />
        )}
        <span>{compareMode === 'before' ? '原图' : '按住原图'}</span>
      </button>
    </div>
  ),
);
