import React from 'react';
import { Loader2, Paintbrush, Sparkles } from 'lucide-react';
import type { AdjustParams } from '../../types/editor';
import { ADJUSTMENT_GROUPS } from '../../schema/controls';
import { FACE_RESHAPE_TABS } from '../../schema/portrait/shape';
import { PORTRAIT_SECTIONS_TOP } from '../../schema/portrait/skin';
import { PORTRAIT_SECTIONS_BOTTOM, type PortraitControlDef } from '../../schema/portraitSchema';
import {
  checkHistoryCursorReachability,
  nativeDepthsFromStatus,
  type EditorHistoryState,
} from '../../state/history';
import type { EditorUiState } from '../../state/editorUiState';
import { selectActivePhoto, useEditorStore } from '../../store/editorStore';
import { ResetSlider } from '../ResetSlider';
import { ClearSectionIcon } from './InspectorCommon';

const STATIC_HISTORY_LABELS: Record<string, string> = {
  exposure: '曝光',
  contrast: '对比度',
  brightness: '亮度',
  highlights: '高光',
  shadows: '阴影',
  whites: '白色色阶',
  blacks: '黑色色阶',
  kelvin: '色温 (K)',
  temperature: '色温',
  temp: '色温',
  tint: '色调',
  vibrance: '自然饱和度',
  saturation: '饱和度',
  texture: '纹理',
  clarity: '清晰度',
  dehaze: '去朦胧',
  fade: '褪色',
  softGlow: '柔光',
  colorDispersion: '色散',
  radialBlur: '径向模糊',
  sharpen: '锐化',
  sharpenRadius: '锐化半径',
  sharpenDetail: '锐化细节',
  sharpenMasking: '锐化蒙版',
  noiseReduction: '明度降噪',
  colorNoise: '色彩降噪',
  denoise: '明度降噪',
  colorDenoise: '色彩降噪',
  grainAmount: '颗粒数量',
  grainSize: '颗粒大小',
  grainRoughness: '颗粒粗糙度',
  vignette: '暗角',
  vignetteMid: '暗角中点',
  vignetteAmount: '暗角数量',
  vignetteMidpoint: '暗角中点',
  vignetteRoundness: '暗角圆度',
  vignetteFeather: '暗角羽化',
  vignetteHighlights: '暗角高光保护',
  vignetteStyle: '暗角样式',
  distortion: '镜头畸变',
  chromaticAberration: '色差校正',
  keystoneV: '垂直透视',
  keystoneH: '水平透视',
  perspective: '重置透视矫正',
  profile: '相机配置',
  profileAmount: '配置强度',
  tone: '重置影调',
  color: '重置色彩',
  curves: '色调曲线',
  hsl: 'HSL 调色',
  colorGrading: '色彩分级',
  pointColors: '点颜色',
  detail: '重置细节',
  grain: '重置颗粒',
  fx: '重置效果',
  calibration: '重置校准',
  lens: '镜头校正',
  crop: '裁剪与构图',
  autoStraighten: '自动拉直',
  autoPerspective: '自动透视校正',
  resetComposition: '重置构图',
  clothes: '重置衣服调整',
  retouchClothesDetail: '衣物祛细褶皱',
  retouchClothesCoarse: '衣物祛粗褶皱',
  retouchClothesTopDetail: '上衣祛细褶皱',
  retouchClothesTopCoarse: '上衣祛粗褶皱',
  retouchClothesBottomDetail: '下装祛细褶皱',
  retouchClothesBottomCoarse: '下装祛粗褶皱',
  hdrEnabled: 'HDR 开关',
  hdrMaxEv: 'HDR 峰值动态范围',
  activeFace: '切换目标人物',
  facialPreset: '脸型预设',
  reshape: '重置面部重塑',
  skinTonePreset: '肤色预设',
  skinPicker: '吸管肤色统一',
  hairColorPreset: '发色预设',
  eyelightPreset: '眼神光预设',
  symLiquify: '对称液化',
  blemish: '重置祛除瑕疵',
  skin: '重置皮肤调整',
  makeup: '重置妆容调整',
  eye: '重置眼睛增强',
  teeth: '重置牙齿美化',
  expression: '重置表情调整',
  hair: '重置头发调整',
  hand: '重置手部美化',
  body: '重置全身美型',
};

const HISTORY_LABEL_MAP: Record<string, string> = (() => {
  const map: Record<string, string> = { ...STATIC_HISTORY_LABELS };
  for (const g of ADJUSTMENT_GROUPS) {
    for (const c of g.controls) {
      if (!map[c.id]) map[c.id] = c.label;
    }
  }
  const addControls = (controls: readonly PortraitControlDef[]) => {
    for (const c of controls) {
      if (!map[c.key]) map[c.key] = c.label;
      if (c.children) addControls(c.children);
    }
  };
  for (const sec of [...PORTRAIT_SECTIONS_TOP, ...PORTRAIT_SECTIONS_BOTTOM]) {
    if (sec.resetField && !map[sec.resetField]) map[sec.resetField] = `重置${sec.title}`;
    for (const grp of sec.subGroups) addControls(grp.controls);
  }
  for (const tab of FACE_RESHAPE_TABS) addControls(tab.controls);
  return map;
})();

function formatHistoryLabel(label: string): string {
  return HISTORY_LABEL_MAP[label] ?? label;
}

// ======================== 衣服调整 Tab ========================
export const ClothesTab: React.FC<{
  params: AdjustParams;
  hasPhoto?: boolean;
  aiBusy?: boolean;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
}> = ({ params, hasPhoto = true, aiBusy = false, onParamsChange }) => {
  const aiSummary = useEditorStore((s) => s.aiSummary);
  return (
  <div data-acceptance-tab="clothes" className="p-3 space-y-2.5">
    <div className="flex items-center justify-between pb-1">
      <div className="flex items-center gap-1.5">
        <h2 className="text-xs font-semibold text-pm-text-1">衣服调整</h2>
        {hasPhoto && aiBusy && (
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-pm-accent/15 text-[10px] text-pm-accent">
            <Loader2 className="w-3 h-3 animate-spin" />
            AI 分割中
          </span>
        )}
        {hasPhoto && !aiBusy && aiSummary?.hasMasks && (
          <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-pm-success/15 text-[10px] text-pm-success">
            <Sparkles className="w-3 h-3" />
            已识别衣物
          </span>
        )}
      </div>
      <ClearSectionIcon
        onClick={() =>
          onParamsChange(
            {
              ...params,
              retouchClothesDetail: 0,
              retouchClothesCoarse: 0,
              retouchClothesTopCoarse: 0,
              retouchClothesTopDetail: 0,
              retouchClothesBottomCoarse: 0,
              retouchClothesBottomDetail: 0,
            },
            true,
            'clothes',
          )
        }
      />
    </div>
    <div className="space-y-1.5">
      <div className="text-[10px] font-medium text-pm-text-3">整体衣物</div>
      <ResetSlider
        label="祛细褶皱"
        isAi
        field="retouchClothesDetail"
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
        field="retouchClothesCoarse"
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
    <div className="space-y-1.5 pt-1 border-t border-pm-border">
      <div className="text-[10px] font-medium text-pm-text-3">上衣独立去皱</div>
      <ResetSlider
        label="上衣祛细褶皱"
        isAi
        field="retouchClothesTopDetail"
        value={params.retouchClothesTopDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesTopDetail: v }, c, 'retouchClothesTopDetail')
        }
      />
      <ResetSlider
        label="上衣祛粗褶皱"
        isAi
        field="retouchClothesTopCoarse"
        value={params.retouchClothesTopCoarse}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesTopCoarse: v }, c, 'retouchClothesTopCoarse')
        }
      />
    </div>
    <div className="space-y-1.5 pt-1 border-t border-pm-border">
      <div className="text-[10px] font-medium text-pm-text-3">下装独立去皱</div>
      <ResetSlider
        label="下装祛细褶皱"
        isAi
        field="retouchClothesBottomDetail"
        value={params.retouchClothesBottomDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange(
            { ...params, retouchClothesBottomDetail: v },
            c,
            'retouchClothesBottomDetail',
          )
        }
      />
      <ResetSlider
        label="下装祛粗褶皱"
        isAi
        field="retouchClothesBottomCoarse"
        value={params.retouchClothesBottomCoarse}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange(
            { ...params, retouchClothesBottomCoarse: v },
            c,
            'retouchClothesBottomCoarse',
          )
        }
      />
    </div>
  </div>
  );
};

// ======================== 背景 Tab ========================
export const BackgroundTab: React.FC<{
  editorUi: EditorUiState;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onOpenBgBrush: () => void;
}> = ({ onOpenBgBrush }) => (
  <div className="flex flex-col">
    <div className="px-3 py-2.5 border-b border-pm-border flex items-center justify-between">
      <h2 className="text-xs font-semibold text-pm-text-1">背景</h2>
    </div>

    <div className="p-3 space-y-3">
      <div className="space-y-1.5">
        <div className="text-[11px] font-medium text-pm-text-1">背景修补工具</div>
        <button
          type="button"
          onClick={onOpenBgBrush}
          className="w-full h-8 px-3 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-xs text-pm-text-1 flex items-center justify-between transition"
        >
          <span className="flex items-center gap-2">
            <Paintbrush className="w-3.5 h-3.5 text-pm-text-1" />
            <span>背景修复笔</span>
          </span>
          <span className="text-pm-text-3">›</span>
        </button>
        <p className="text-[10px] leading-relaxed text-pm-text-muted">
          使用手动修复/仿制画笔擦除背景杂物、背景纸接缝与脚印；如需自动去除背景杂物或路人，请前往「AI 创意」面板。
        </p>
      </div>

      <div className="rounded-lg border border-pm-border bg-pm-surface-1 p-2.5 space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-pm-text-2">更多背景功能</span>
          <span className="px-1.5 py-0.5 rounded bg-pm-surface-3 border border-pm-border text-[9px] text-pm-text-3">
            规划中
          </span>
        </div>
        <p className="text-[10px] leading-relaxed text-pm-text-muted">
          纯色背景祛穿帮/祛瑕疵/平滑、证件照换背景、AI 换天空暂未接入渲染引擎，将在后续版本上线。
        </p>
      </div>
    </div>
  </div>
);

// ======================== 历史记录 Tab ========================
export const HistoryTab: React.FC<{
  history?: EditorHistoryState;
  onJumpHistory: (cursor: number) => void;
}> = ({ history, onJumpHistory }) => {
  const steps = history?.steps ?? [];
  const cursor = history?.cursor ?? 0;
  const liquifyStatus = useEditorStore((s) => s.liquifyStatus);
  const repairStatus = useEditorStore((s) => s.repairStatus);
  const activePhotoPath = useEditorStore((s) => selectActivePhoto(s)?.path ?? null);
  const desyncedReason = useEditorStore((s) => (activePhotoPath ? s.desyncedPhotos[activePhotoPath] : undefined));
  const nativeDepths = nativeDepthsFromStatus(liquifyStatus, repairStatus);

  return (
    <div className="flex flex-col h-full">
      <div className="px-3 py-2.5 border-b border-pm-border">
        <h2 className="text-xs font-semibold text-pm-text-1">历史记录</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
        {steps.length === 0 ? (
          <div className="px-2 py-2 text-xs text-pm-accent">原图</div>
        ) : (
          steps.map((step, idx) => {
            const active = idx === cursor;
            const reachability = desyncedReason
              ? { reachable: false, reason: desyncedReason }
              : checkHistoryCursorReachability(history, idx, nativeDepths);
            const disabled = !active && !reachability.reachable;
            return (
              <button
                key={`${idx}-${step.label}`}
                type="button"
                disabled={disabled}
                title={disabled ? reachability.reason : undefined}
                onClick={() => onJumpHistory(idx)}
                className={`w-full px-2.5 py-1.5 rounded text-left text-xs flex items-center justify-between transition ${
                  active
                    ? 'bg-pm-surface-2 text-pm-accent font-medium'
                    : disabled
                      ? 'text-pm-text-muted opacity-40 cursor-not-allowed'
                      : idx > cursor
                        ? 'text-pm-text-muted hover:bg-pm-surface-3'
                        : 'text-pm-text-2 hover:bg-pm-surface-3'
                }`}
              >
                <span className="truncate">{idx === 0 ? '原图' : formatHistoryLabel(step.label)}</span>
                {idx > 0 && (
                  <span className="text-[10px] text-pm-text-muted font-mono">
                    {disabled ? '不可达' : `#${idx}`}
                  </span>
                )}
              </button>
            );
          })
        )}
      </div>
    </div>
  );
};
