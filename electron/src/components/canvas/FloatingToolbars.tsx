import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Droplet,
  Eraser,
  Eye,
  Maximize2,
  MoreHorizontal,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type { CanvasToolMode, PresetItem } from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import type { LiquifyAction } from '../../hooks/useManualTools';
import { ResetSlider, TuringSwitch } from '../ResetSlider';
import { LIQUIFY_MODES } from './webglRenderer';

interface TopLeftToolbarsProps {
  canvasTool: CanvasToolMode;
  turingUi: TuringUiState;
  liquifyStatus?: { active: boolean; hasFreeze: boolean; canUndo: boolean; canRedo: boolean };
  repairStatus?: { active: boolean; count: number; canUndo: boolean; canRedo: boolean };
  repairSourceHint: string | null;
  onClearRepairHint: () => void;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onLiquifyAction?: (action: LiquifyAction, pinEdges?: boolean) => void;
  onRepairAction?: (action: 'undo' | 'redo' | 'clear') => void;
  onOpenAiCreativeTab?: () => void;
}

export const TopLeftToolbars: React.FC<TopLeftToolbarsProps> = React.memo(
  ({
    canvasTool,
    turingUi,
    liquifyStatus,
    repairStatus,
    repairSourceHint,
    onClearRepairHint,
    onCanvasToolChange,
    onUpdateTuringUi,
    onLiquifyAction,
    onRepairAction,
    onOpenAiCreativeTab,
  }) => (
    <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-2">
      <div className="flex items-center bg-[#1C1C20]/95 border border-[#2C2C34] rounded-lg p-1 gap-1 shadow-lg">
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
          title="液化工具"
          className={`w-7 h-7 rounded flex items-center justify-center transition ${
            canvasTool === 'liquify'
              ? 'bg-[#EE2B5B] text-white'
              : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
          }`}
        >
          <Droplet className="w-3.5 h-3.5" />
        </button>
        <div className="w-px h-4 bg-[#2E2E36]" />
        <button
          type="button"
          onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
          title="污点消除 / 修补画笔"
          className={`w-7 h-7 rounded flex items-center justify-center transition ${
            canvasTool === 'remove'
              ? 'bg-[#EE2B5B] text-white'
              : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
          }`}
        >
          <Eraser className="w-3.5 h-3.5" />
        </button>
      </div>

      {canvasTool === 'liquify' && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
        >
          <div className="flex items-center justify-between">
            <span className="font-medium text-white">液化</span>
            <button
              type="button"
              onClick={() => onCanvasToolChange('none')}
              className="text-[#7E7E8A] hover:text-white"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-4 gap-1">
            {LIQUIFY_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onUpdateTuringUi({ liquifyTool: m.id })}
                className={`py-1 rounded text-[10px] border transition ${
                  turingUi.liquifyTool === m.id
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                    : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6] hover:text-white'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <ResetSlider
            label="大小"
            value={turingUi.liquifySize}
            min={5}
            max={200}
            step={1}
            defaultValue={45}
            onChange={(v) => onUpdateTuringUi({ liquifySize: v })}
          />
          <ResetSlider
            label="压力"
            value={turingUi.liquifyPressure}
            min={1}
            max={100}
            step={1}
            defaultValue={50}
            onChange={(v) => onUpdateTuringUi({ liquifyPressure: v })}
          />
          <ResetSlider
            label="速率"
            value={turingUi.liquifyRate}
            min={1}
            max={100}
            step={1}
            defaultValue={60}
            onChange={(v) => onUpdateTuringUi({ liquifyRate: v })}
          />
          <TuringSwitch
            label="固定边缘"
            checked={turingUi.liquifyPinEdges}
            onChange={(v) => {
              onUpdateTuringUi({ liquifyPinEdges: v });
              onLiquifyAction?.('pinEdges', v);
            }}
          />
          <TuringSwitch
            label="显示网格"
            checked={turingUi.liquifyShowMesh}
            onChange={(v) => onUpdateTuringUi({ liquifyShowMesh: v })}
          />
          <div className="space-y-1 pt-0.5">
            <div className="text-[10px] text-[#8E8E98]">AI 一键保护</div>
            <div className="grid grid-cols-3 gap-1">
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezeFace')}
                className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] border border-[#2D2D36] text-[#D2D2DA] text-[10px]"
              >
                保护人脸
              </button>
              <button
                type="button"
                onClick={() => onLiquifyAction?.('freezeBackground')}
                className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] border border-[#2D2D36] text-[#D2D2DA] text-[10px]"
              >
                保护背景
              </button>
              <button
                type="button"
                disabled={!liquifyStatus?.hasFreeze}
                onClick={() => onLiquifyAction?.('clearFreeze')}
                className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#2D2D36] text-[#D2D2DA] text-[10px]"
              >
                清除冻结
              </button>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            <button
              type="button"
              disabled={!liquifyStatus?.canUndo}
              onClick={() => onLiquifyAction?.('undo')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
            >
              撤销
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.canRedo}
              onClick={() => onLiquifyAction?.('redo')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
            >
              重做
            </button>
            <button
              type="button"
              disabled={!liquifyStatus?.active && !liquifyStatus?.hasFreeze}
              onClick={() => onLiquifyAction?.('reset')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
            >
              重置
            </button>
          </div>
          <p className="text-[10px] text-[#7E7E8A] leading-snug">
            快捷键：[ / ] 调大小，按住 Alt 反向旋转/缩放。
          </p>
          <div className="grid grid-cols-2 gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={() => {
                onLiquifyAction?.('cancel');
                onCanvasToolChange('none');
              }}
              className="py-1 rounded bg-[#24242A] hover:bg-[#2F2F38] text-[#D2D2DA] text-[11px]"
            >
              取消
            </button>
            <button
              type="button"
              onClick={() => {
                onLiquifyAction?.('commit');
                onCanvasToolChange('none');
              }}
              className="py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white font-medium text-[11px]"
            >
              确认
            </button>
          </div>
        </div>
      )}

      {canvasTool === 'remove' && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2 text-xs backdrop-blur"
        >
          <div className="flex items-center justify-between">
            <span className="font-medium text-white">
              修补 / 仿制图章
              {repairStatus && repairStatus.count > 0 && (
                <span className="ml-1.5 text-[10px] text-[#EE2B5B] font-normal">
                  ({repairStatus.count})
                </span>
              )}
            </span>
            <button
              type="button"
              onClick={() => onCanvasToolChange('none')}
              className="text-[#7E7E8A] hover:text-white"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                { id: 'spot', label: '智能消除' },
                { id: 'patch', label: '修补' },
                { id: 'stamp', label: '仿制图章' },
              ] as const
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onUpdateTuringUi({ repairMode: m.id });
                  onClearRepairHint();
                }}
                className={`py-1 rounded text-[10px] border transition ${
                  turingUi.repairMode === m.id
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                    : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          {turingUi.repairMode === 'stamp' && (
            <div className="space-y-1">
              <div className="text-[10px] text-[#8E8E98]">混合模式</div>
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
                    onClick={() => onUpdateTuringUi({ repairBlendMode: b.id })}
                    className={`py-0.5 rounded text-[10px] border transition ${
                      turingUi.repairBlendMode === b.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                    }`}
                  >
                    {b.label}
                  </button>
                ))}
              </div>
            </div>
          )}
          <ResetSlider
            label="大小"
            value={turingUi.repairSize}
            min={5}
            max={120}
            step={1}
            defaultValue={28}
            onChange={(v) => onUpdateTuringUi({ repairSize: v })}
          />
          <ResetSlider
            label="硬度/密度"
            value={turingUi.repairDensity}
            min={0}
            max={100}
            step={1}
            defaultValue={65}
            onChange={(v) => onUpdateTuringUi({ repairDensity: v })}
          />
          <ResetSlider
            label="不透明度"
            value={turingUi.repairPressure}
            min={1}
            max={100}
            step={1}
            defaultValue={85}
            onChange={(v) => onUpdateTuringUi({ repairPressure: v })}
          />
          {(turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch') && (
            <>
              <TuringSwitch
                label="对齐取样"
                checked={turingUi.repairAligned}
                onChange={(v) => onUpdateTuringUi({ repairAligned: v })}
              />
              <TuringSwitch
                label="源纹理预览"
                checked={turingUi.repairShowOverlay}
                onChange={(v) => onUpdateTuringUi({ repairShowOverlay: v })}
              />
              {turingUi.repairShowOverlay && (
                <ResetSlider
                  label="预览透明度"
                  value={turingUi.repairOverlayOpacity}
                  min={15}
                  max={90}
                  step={5}
                  defaultValue={55}
                  onChange={(v) => onUpdateTuringUi({ repairOverlayOpacity: v })}
                />
              )}
            </>
          )}
          <TuringSwitch
            label="显示取样参考线"
            checked={turingUi.repairShowGuides}
            onChange={(v) => onUpdateTuringUi({ repairShowGuides: v })}
          />
          <div className="grid grid-cols-3 gap-1 pt-0.5">
            <button
              type="button"
              disabled={!repairStatus?.canUndo}
              onClick={() => onRepairAction?.('undo')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
            >
              撤销
            </button>
            <button
              type="button"
              disabled={!repairStatus?.canRedo}
              onClick={() => onRepairAction?.('redo')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
            >
              重做
            </button>
            <button
              type="button"
              disabled={!repairStatus?.active}
              onClick={() => onRepairAction?.('clear')}
              className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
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
              className="w-full py-1.5 rounded bg-[#23171D] hover:bg-[#311D27] border border-[#462332] text-[10px] text-[#F29CB5] flex items-center justify-center gap-1 transition"
            >
              <Sparkles className="w-3 h-3" />
              <span>大面积去杂物 / 去路人 → AI 创意</span>
            </button>
          )}
          {repairSourceHint ? (
            <p className="text-[10px] text-[#F5B041] leading-snug">{repairSourceHint}</p>
          ) : (
            <p className="text-[10px] text-[#8E8E98] leading-snug">
              {turingUi.repairMode === 'spot'
                ? '点按或涂抹瑕疵即可自动寻找最优纹理并无痕融合；[ / ] 调画笔大小。'
                : '按住 Alt + 点击设置取样源点，再涂抹目标区域（修补自动匹配光影，图章直接复制纹理）。'}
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
        <div className="h-8 px-2.5 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-3 text-xs text-[#E2E2EA] shadow-lg">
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
            className="text-[#8E8E98] hover:text-white"
            title="管理预设"
          >
            <MoreHorizontal className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setPresetOpen((v) => !v)}
            className="text-[#8E8E98] hover:text-white"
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
          <div className="mt-1.5 w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2E2E36] shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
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
                className="flex-1 min-w-0 bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2 py-1 text-xs outline-none text-white"
              />
              <button
                type="submit"
                className="px-2 py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
              >
                <Plus className="w-3 h-3" />
                <span>保存</span>
              </button>
            </form>

            <div className="max-h-56 overflow-y-auto space-y-1">
              {presets.length === 0 ? (
                <div className="text-[11px] text-[#6E6E78] text-center py-4">
                  暂无本地预设，可输入名称保存当前参数
                </div>
              ) : (
                presets.map((preset) => (
                  <div
                    key={preset.path}
                    className="flex items-center justify-between gap-1 bg-[#141416] border border-[#26262E] hover:border-[#EE2B5B]/70 rounded px-2 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => onApplyPreset(preset.path)}
                      className="flex-1 text-left text-xs text-[#E8E8EE] hover:text-white truncate"
                    >
                      {preset.name}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeletePreset(preset.path)}
                      className="text-[#787882] hover:text-[#EE2B5B] p-0.5"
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
        <div className="h-7 px-2 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-1.5 text-[11px] text-[#D8D8E0] shadow-lg">
          <button
            type="button"
            onClick={onZoomFit}
            title="适应窗口"
            className="text-[#A6A6B2] hover:text-white"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={() => setZoomMenuOpen((v) => !v)}
            className="flex items-center gap-1 font-mono tabular-nums hover:text-white"
          >
            <span>{Math.round(zoom * 100)}%</span>
            <ChevronDown className="w-3 h-3 text-[#8E8E98]" />
          </button>
        </div>

        {zoomMenuOpen && (
          <div
            className="absolute left-0 bottom-8 w-28 rounded-lg bg-[#1E1E22] border border-[#303038] shadow-2xl py-1 text-xs z-50"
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
                className="w-full px-3 py-1 text-left text-[#D8D8E0] hover:bg-[#2A2A32] hover:text-white"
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
            ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
            : 'bg-[#1C1C20]/95 border-[#2C2C34] text-[#D8D8E0] hover:bg-[#26262C]'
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
