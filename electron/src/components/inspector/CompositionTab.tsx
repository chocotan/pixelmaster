import React, { useMemo, useState } from 'react';
import {
  ArrowLeftRight,
  FlipHorizontal2,
  FlipVertical2,
  Grid3X3,
  MoveHorizontal,
  MoveVertical,
  RotateCcw,
  RotateCw,
  Ruler,
  Scan,
  Sparkles,
} from 'lucide-react';
import type {
  AdjustParams,
  CropAspect,
  CropOverlayGuide,
  LoadedPhotoInfo,
} from '../../types/editor';
import type { TuringUiState } from '../../state/turingUiState';
import { constrainCrop, fitCropToAspect } from '../../state/cropMath';
import { ResetSlider } from '../ResetSlider';
import { AccordionSection, ClearSectionIcon } from './InspectorCommon';

interface CompositionTabProps {
  params: AdjustParams;
  activeMeta: LoadedPhotoInfo | null;
  hasPhoto: boolean;
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
  onAutoStraighten: () => void;
  onAutoPerspective: (mode: 'auto' | 'vertical' | 'horizontal') => void;
  onResetComposition: () => void;
  onCancelComposition: () => void;
  onConfirmComposition: () => void;
}

const ASPECT_PRESETS: Array<{ id: string; label: string; aspect: CropAspect }> = [
  { id: 'original', label: '原图', aspect: { kind: 'original' } },
  { id: 'free', label: '自由', aspect: { kind: 'free' } },
  { id: 'square', label: '1:1', aspect: { kind: 'square' } },
  { id: '2x3', label: '2:3', aspect: { kind: 'custom', width: 2, height: 3 } },
  { id: 'threeTwo', label: '3:2', aspect: { kind: 'threeTwo' } },
  { id: '3x4', label: '3:4', aspect: { kind: 'custom', width: 3, height: 4 } },
  { id: 'fourThree', label: '4:3', aspect: { kind: 'fourThree' } },
  { id: 'fourFive', label: '4:5', aspect: { kind: 'fourFive' } },
  { id: 'fiveSeven', label: '5:7', aspect: { kind: 'fiveSeven' } },
  { id: '9x16', label: '9:16', aspect: { kind: 'custom', width: 9, height: 16 } },
  { id: 'sixteenNine', label: '16:9', aspect: { kind: 'sixteenNine' } },
  { id: 'sixteenTen', label: '16:10', aspect: { kind: 'sixteenTen' } },
];

const ID_PRINT_PRESETS: Array<{ id: string; label: string; width: number; height: number }> = [
  { id: 'id1', label: '1寸证件照 (25×35mm)', width: 25, height: 35 },
  { id: 'id2s', label: '小2寸证件照 (33×48mm)', width: 33, height: 48 },
  { id: 'id2', label: '2寸证件照 (35×49mm)', width: 35, height: 49 },
  { id: 'p5', label: '5寸冲印 (3.5×5)', width: 3.5, height: 5 },
  { id: 'p6', label: '6寸冲印 (4×6)', width: 4, height: 6 },
  { id: 'p7', label: '7寸冲印 (5×7)', width: 5, height: 7 },
];

const GUIDE_OPTIONS: Array<{ id: CropOverlayGuide; label: string }> = [
  { id: 'thirds', label: '三分线' },
  { id: 'grid', label: '网格' },
  { id: 'diagonal', label: '对角线' },
  { id: 'golden', label: '黄金比' },
  { id: 'none', label: '关闭' },
];

function aspectMatches(a: CropAspect, b: CropAspect): boolean {
  if (a.kind !== b.kind) return false;
  if (a.kind === 'custom' && b.kind === 'custom') {
    return Math.abs(a.width - b.width) < 1e-4 && Math.abs(a.height - b.height) < 1e-4;
  }
  return true;
}

export const CompositionTab: React.FC<CompositionTabProps> = ({
  params,
  activeMeta,
  hasPhoto,
  turingUi,
  onUpdateTuringUi,
  onParamsChange,
  onAutoStraighten,
  onAutoPerspective,
  onResetComposition,
  onCancelComposition,
  onConfirmComposition,
}) => {
  const [open, setOpen] = useState({
    crop: true,
    rotate: true,
    perspective: true,
    guide: false,
  });
  const [customW, setCustomW] = useState('');
  const [customH, setCustomH] = useState('');

  const srcW = activeMeta?.width ?? 1000;
  const srcH = activeMeta?.height ?? 1000;
  const turns = ((params.crop.quarterTurns % 4) + 4) % 4;
  const cropW = Math.max(
    1,
    Math.round(
      (turns % 2 === 1 ? srcH * params.crop.rect.height : srcW * params.crop.rect.width),
    ),
  );
  const cropH = Math.max(
    1,
    Math.round(
      (turns % 2 === 1 ? srcW * params.crop.rect.width : srcH * params.crop.rect.height),
    ),
  );

  const selectedIdPreset = useMemo(() => {
    const a = params.crop.aspect;
    if (a.kind !== 'custom') return '';
    const match = ID_PRINT_PRESETS.find(
      (p) => Math.abs(p.width - a.width) < 1e-4 && Math.abs(p.height - a.height) < 1e-4,
    );
    return match ? match.id : '';
  }, [params.crop.aspect]);

  const applyCropUpdate = (nextCrop: AdjustParams['crop'], commit: boolean) => {
    const safe = constrainCrop(nextCrop, srcW, srcH);
    onParamsChange({ ...params, crop: safe }, commit, 'crop');
  };

  const applyAspect = (aspect: CropAspect) => {
    const fitted = fitCropToAspect(params.crop, aspect, srcW, srcH);
    onParamsChange({ ...params, crop: fitted }, true, 'crop');
  };

  const applyCustomRatio = (wStr: string, hStr: string) => {
    const wVal = Number.parseFloat(wStr);
    const hVal = Number.parseFloat(hStr);
    if (!Number.isFinite(wVal) || !Number.isFinite(hVal) || wVal <= 0 || hVal <= 0) return;
    applyAspect({ kind: 'custom', width: wVal, height: hVal });
  };

  const swapOrientation = () => {
    const curRatio = cropW / Math.max(1, cropH);
    if (params.crop.aspect.kind === 'custom') {
      applyAspect({
        kind: 'custom',
        width: params.crop.aspect.height,
        height: params.crop.aspect.width,
      });
      return;
    }
    if (params.crop.aspect.kind === 'free') {
      const next = constrainCrop(
        {
          ...params.crop,
          rect: {
            x: params.crop.rect.x,
            y: params.crop.rect.y,
            width: Math.min(1, params.crop.rect.height),
            height: Math.min(1, params.crop.rect.width),
          },
        },
        srcW,
        srcH,
      );
      onParamsChange({ ...params, crop: next }, true, 'crop');
      return;
    }
    applyAspect({ kind: 'custom', width: 1, height: curRatio });
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="px-3 py-2.5 border-b border-[#25252A] flex items-center justify-between">
        <h2 className="text-xs font-semibold text-[#F2F2F5]">构图调整</h2>
        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onResetComposition}
          className="text-[11px] text-[#9A9AA6] hover:text-white disabled:opacity-40 transition"
        >
          全部重置
        </button>
      </div>

      <div className="flex-1 overflow-y-auto">
        {/* 1. 裁剪与比例 */}
        <AccordionSection
          title="裁剪比例"
          open={open.crop}
          onToggle={() => setOpen((p) => ({ ...p, crop: !p.crop }))}
        >
          <div className="space-y-2.5 pt-1">
            {/* Aspect Ratio Quick Grid */}
            <div className="grid grid-cols-4 gap-1">
              {ASPECT_PRESETS.map((preset) => {
                const active = aspectMatches(params.crop.aspect, preset.aspect);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={!hasPhoto}
                    onClick={() => applyAspect(preset.aspect)}
                    className={`h-7 rounded text-[11px] border transition disabled:opacity-40 ${
                      active
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white font-medium'
                        : 'border-[#2A2A32] bg-[#141416] text-[#A8A8B4] hover:border-[#3E3E4A] hover:text-white'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            {/* ID / Print Presets */}
            <select
              value={selectedIdPreset}
              disabled={!hasPhoto}
              onChange={(e) => {
                const found = ID_PRINT_PRESETS.find((p) => p.id === e.target.value);
                if (found) {
                  applyAspect({ kind: 'custom', width: found.width, height: found.height });
                }
              }}
              className="w-full h-7 bg-[#121214] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2 text-[11px] text-[#D8D8E0] outline-none disabled:opacity-40"
            >
              <option value="">证件照 / 冲印尺寸预设...</option>
              {ID_PRINT_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>

            {/* Custom Ratio / Live Pixel Dimensions + Swap */}
            <div className="flex items-end gap-1.5">
              <div className="flex-1">
                <div className="text-[10px] text-[#8E8E98] mb-1">
                  宽 ({activeMeta ? `${cropW}px` : '--'})
                </div>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  step="any"
                  disabled={!hasPhoto}
                  value={
                    customW !== ''
                      ? customW
                      : params.crop.aspect.kind === 'custom'
                        ? String(params.crop.aspect.width)
                        : String(cropW)
                  }
                  onChange={(e) => setCustomW(e.target.value)}
                  onBlur={() => {
                    if (customW !== '') {
                      applyCustomRatio(
                        customW,
                        customH !== ''
                          ? customH
                          : params.crop.aspect.kind === 'custom'
                            ? String(params.crop.aspect.height)
                            : String(cropH),
                      );
                      setCustomW('');
                      setCustomH('');
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
                  }}
                  className="w-full h-7 bg-[#121214] border border-[#2A2A32] focus:border-[#EE2B5B] rounded px-2 text-xs font-mono text-[#E4E4EA] outline-none"
                />
              </div>
              <div className="flex-1">
                <div className="text-[10px] text-[#8E8E98] mb-1">
                  高 ({activeMeta ? `${cropH}px` : '--'})
                </div>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  step="any"
                  disabled={!hasPhoto}
                  value={
                    customH !== ''
                      ? customH
                      : params.crop.aspect.kind === 'custom'
                        ? String(params.crop.aspect.height)
                        : String(cropH)
                  }
                  onChange={(e) => setCustomH(e.target.value)}
                  onBlur={() => {
                    if (customH !== '') {
                      applyCustomRatio(
                        customW !== ''
                          ? customW
                          : params.crop.aspect.kind === 'custom'
                            ? String(params.crop.aspect.width)
                            : String(cropW),
                        customH,
                      );
                      setCustomW('');
                      setCustomH('');
                    }
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') (e.target as HTMLInputElement).blur();
                  }}
                  className="w-full h-7 bg-[#121214] border border-[#2A2A32] focus:border-[#EE2B5B] rounded px-2 text-xs font-mono text-[#E4E4EA] outline-none"
                />
              </div>
              <button
                type="button"
                disabled={!hasPhoto}
                title="横竖比例互换"
                onClick={swapOrientation}
                className="w-7 h-7 rounded bg-[#222226] hover:bg-[#2C2C33] disabled:opacity-40 border border-[#2E2E36] text-[#B4B4C0] hover:text-white flex items-center justify-center shrink-0"
              >
                <ArrowLeftRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </AccordionSection>

        {/* 2. 旋转与翻转 */}
        <AccordionSection
          title="旋转与翻转"
          open={open.rotate}
          onToggle={() => setOpen((p) => ({ ...p, rotate: !p.rotate }))}
          rightSlot={
            <ClearSectionIcon
              onClick={() =>
                applyCropUpdate(
                  { ...params.crop, quarterTurns: 0, straighten: 0, flipH: false, flipV: false },
                  true,
                )
              }
            />
          }
        >
          <div className="space-y-2.5 pt-1">
            {/* Auto Level + Manual Straighten Ruler */}
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={onAutoStraighten}
                className="h-7 rounded bg-[#222227] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#30303A] text-[11px] text-[#E4E4EA] flex items-center justify-center gap-1.5 transition"
              >
                <Scan className="w-3.5 h-3.5 text-[#EE2B5B]" />
                <span>AI 水平校正</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() =>
                  onUpdateTuringUi({ cropStraightenTool: !turingUi.cropStraightenTool })
                }
                title="在画布沿地平线或竖直边拉一条直线自动拉直"
                className={`h-7 rounded border text-[11px] flex items-center justify-center gap-1.5 transition disabled:opacity-40 ${
                  turingUi.cropStraightenTool
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                    : 'border-[#30303A] bg-[#222227] hover:bg-[#2C2C34] text-[#E4E4EA]'
                }`}
              >
                <Ruler className="w-3.5 h-3.5" />
                <span>{turingUi.cropStraightenTool ? '拉线中...' : '画线拉直'}</span>
              </button>
            </div>

            {/* 90° rotate & flip buttons */}
            <div className="grid grid-cols-4 gap-1.5">
              <button
                type="button"
                disabled={!hasPhoto}
                title="逆时针旋转 90°"
                onClick={() =>
                  applyCropUpdate(
                    { ...params.crop, quarterTurns: (params.crop.quarterTurns + 3) % 4 },
                    true,
                  )
                }
                className="h-8 rounded bg-[#202024] hover:bg-[#2B2B31] disabled:opacity-40 border border-[#2C2C34] text-[#D8D8E0] flex items-center justify-center"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                title="顺时针旋转 90°"
                onClick={() =>
                  applyCropUpdate(
                    { ...params.crop, quarterTurns: (params.crop.quarterTurns + 1) % 4 },
                    true,
                  )
                }
                className="h-8 rounded bg-[#202024] hover:bg-[#2B2B31] disabled:opacity-40 border border-[#2C2C34] text-[#D8D8E0] flex items-center justify-center"
              >
                <RotateCw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                title="水平翻转"
                onClick={() =>
                  applyCropUpdate({ ...params.crop, flipH: !params.crop.flipH }, true)
                }
                className={`h-8 rounded border flex items-center justify-center disabled:opacity-40 ${
                  params.crop.flipH
                    ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                    : 'bg-[#202024] hover:bg-[#2B2B31] border-[#2C2C34] text-[#D8D8E0]'
                }`}
              >
                <FlipHorizontal2 className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                title="垂直翻转"
                onClick={() =>
                  applyCropUpdate({ ...params.crop, flipV: !params.crop.flipV }, true)
                }
                className={`h-8 rounded border flex items-center justify-center disabled:opacity-40 ${
                  params.crop.flipV
                    ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                    : 'bg-[#202024] hover:bg-[#2B2B31] border-[#2C2C34] text-[#D8D8E0]'
                }`}
              >
                <FlipVertical2 className="w-3.5 h-3.5" />
              </button>
            </div>

            <ResetSlider
              label="自由角度"
              value={params.crop.straighten}
              min={-45}
              max={45}
              step={0.1}
              defaultValue={0}
              unit="°"
              onChange={(val, commit) =>
                applyCropUpdate({ ...params.crop, straighten: val }, commit)
              }
            />
          </div>
        </AccordionSection>

        {/* 3. 透视与畸变矫正 */}
        <AccordionSection
          title="透视与畸变矫正"
          open={open.perspective}
          onToggle={() => setOpen((p) => ({ ...p, perspective: !p.perspective }))}
          rightSlot={
            <ClearSectionIcon
              onClick={() =>
                onParamsChange(
                  { ...params, keystoneV: 0, keystoneH: 0, distortion: 0 },
                  true,
                  'perspective',
                )
              }
            />
          }
        >
          <div className="space-y-2 pt-1">
            <div className="grid grid-cols-3 gap-1">
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => onAutoPerspective('auto')}
                title="智能平衡水平与竖向透视"
                className="h-7 rounded bg-[#222227] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#30303A] text-[10px] text-[#E4E4EA] flex items-center justify-center gap-1"
              >
                <Sparkles className="w-3 h-3 text-[#EE2B5B]" />
                <span>AI 智能</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => onAutoPerspective('vertical')}
                title="自动校正竖直建筑倒楼"
                className="h-7 rounded bg-[#222227] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#30303A] text-[10px] text-[#E4E4EA] flex items-center justify-center gap-1"
              >
                <MoveVertical className="w-3 h-3" />
                <span>竖向校正</span>
              </button>
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => onAutoPerspective('horizontal')}
                title="自动校正横向倾斜与透视"
                className="h-7 rounded bg-[#222227] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#30303A] text-[10px] text-[#E4E4EA] flex items-center justify-center gap-1"
              >
                <MoveHorizontal className="w-3 h-3" />
                <span>横向校正</span>
              </button>
            </div>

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
            <ResetSlider
              label="镜头畸变"
              value={params.distortion}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              onChange={(v, c) => onParamsChange({ ...params, distortion: v }, c, 'distortion')}
            />
          </div>
        </AccordionSection>

        {/* 4. 构图辅助线 */}
        <AccordionSection
          title="构图辅助线"
          open={open.guide}
          onToggle={() => setOpen((p) => ({ ...p, guide: !p.guide }))}
        >
          <div className="grid grid-cols-3 gap-1 pt-1">
            {GUIDE_OPTIONS.map((g) => (
              <button
                key={g.id}
                type="button"
                onClick={() => onUpdateTuringUi({ cropGuide: g.id })}
                className={`h-7 rounded text-[11px] border flex items-center justify-center gap-1 transition ${
                  turingUi.cropGuide === g.id
                    ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                    : 'border-[#2A2A32] bg-[#141416] text-[#9A9AA6] hover:text-white'
                }`}
              >
                {g.id !== 'none' && <Grid3X3 className="w-3 h-3" />}
                <span>{g.label}</span>
              </button>
            ))}
          </div>
        </AccordionSection>
      </div>

      {/* Bottom Reset / Cancel / Confirm Bar */}
      <div className="p-3 border-t border-[#25252A] bg-[#18181A] grid grid-cols-3 gap-1.5 shrink-0">
        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onResetComposition}
          className="h-8 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 border border-[#303038] text-xs text-[#C8C8D2]"
        >
          重置
        </button>
        <button
          type="button"
          onClick={onCancelComposition}
          className="h-8 rounded bg-[#26262C] hover:bg-[#32323A] text-xs text-[#D8D8E0]"
        >
          取消
        </button>
        <button
          type="button"
          onClick={onConfirmComposition}
          className="h-8 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-xs font-medium text-white"
        >
          确认
        </button>
      </div>
    </div>
  );
};
