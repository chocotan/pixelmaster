import React from 'react';
import type { AdjustParams, LoadedPhotoInfo } from '../../types/editor';
import { ResetSlider } from '../ResetSlider';
import { AccordionSection } from './InspectorCommon';

interface AdjustDetailAndEffectsProps {
  params: AdjustParams;
  activeMeta: LoadedPhotoInfo | null;
  open: Record<string, boolean>;
  toggle: (key: string) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
}

export const AdjustDetailAndEffects: React.FC<AdjustDetailAndEffectsProps> = React.memo(({
  params,
  activeMeta,
  open,
  toggle,
  onParamsChange,
}) => (
  <>
    {/* 细节 */}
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
        field="sharpen"
        value={params.sharpen}
        min={0}
        max={150}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, sharpen: v }, c, 'sharpen')}
      />
      <ResetSlider
        label="锐化半径"
        field="sharpenRadius"
        value={params.sharpenRadius}
        min={0.5}
        max={3.0}
        step={0.1}
        defaultValue={1.0}
        onChange={(v, c) => onParamsChange({ ...params, sharpenRadius: v }, c, 'sharpenRadius')}
      />
      <ResetSlider
        label="锐化细节"
        field="sharpenDetail"
        value={params.sharpenDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={25}
        onChange={(v, c) => onParamsChange({ ...params, sharpenDetail: v }, c, 'sharpenDetail')}
      />
      <ResetSlider
        label="锐化蒙版"
        field="sharpenMasking"
        value={params.sharpenMasking}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, sharpenMasking: v }, c, 'sharpenMasking')}
      />
      <ResetSlider
        label="纹理"
        field="texture"
        value={params.texture}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, texture: v }, c, 'texture')}
      />
      <ResetSlider
        label="祛颜色噪点"
        field="colorNoise"
        value={params.colorNoise}
        min={0}
        max={100}
        step={1}
        defaultValue={activeMeta?.isRaw ? 25 : 0}
        onChange={(v, c) => onParamsChange({ ...params, colorNoise: v }, c, 'colorNoise')}
      />
      <ResetSlider
        label="祛亮度噪点"
        field="noiseReduction"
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
          disabled={activeMeta?.rawDenoiseReady !== true}
          hint={activeMeta?.rawDenoiseReady === true ? undefined
            : activeMeta?.rawDenoiseUnavailableReason ?? 'RAW 运行时物理 GPU 身份尚未验证'}
          isAi
          field="aiDenoiseAmount"
          value={params.aiDenoiseAmount}
          min={0}
          max={100}
          step={1}
          defaultValue={0}
          onChange={(v, c) => onParamsChange({ ...params, aiDenoiseAmount: v }, c, 'aiDenoiseAmount')}
        />
      )}
    </AccordionSection>

    {/* 颗粒 */}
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
        field="grainAmount"
        value={params.grainAmount}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, grainAmount: v }, c, 'grainAmount')}
      />
      <ResetSlider
        label="大小"
        field="grainSize"
        value={Math.round((params.grainSize ?? 1.0) * 25)}
        min={0}
        max={100}
        step={1}
        defaultValue={25}
        onChange={(v, c) => onParamsChange({ ...params, grainSize: v / 25 }, c, 'grainSize')}
      />
      <ResetSlider
        label="粗糙度"
        field="grainRoughness"
        value={params.grainRoughness}
        min={0}
        max={100}
        step={1}
        defaultValue={50}
        onChange={(v, c) => onParamsChange({ ...params, grainRoughness: v }, c, 'grainRoughness')}
      />
    </AccordionSection>

    {/* 暗角 */}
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
        <span className="text-[11px] text-pm-text-2">暗角样式</span>
        <select
          value={Math.round(params.vignetteStyle ?? 0)}
          onChange={(e) =>
            onParamsChange({ ...params, vignetteStyle: Number(e.target.value) }, true, 'vignetteStyle')
          }
          className="h-6 bg-pm-stage border border-pm-border rounded px-2 text-[11px] text-pm-text-1 outline-none"
        >
          <option value={0}>高光优先</option>
          <option value={1}>色彩优先</option>
          <option value={2}>叠加混合</option>
        </select>
      </div>
      <ResetSlider
        label="暗角大小"
        field="vignette"
        value={params.vignette}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, vignette: v }, c, 'vignette')}
      />
      <ResetSlider
        label="暗角圆度"
        field="vignetteRoundness"
        value={params.vignetteRoundness}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, vignetteRoundness: v }, c, 'vignetteRoundness')}
      />
      <ResetSlider
        label="暗角羽化"
        field="vignetteFeather"
        value={params.vignetteFeather}
        min={0}
        max={100}
        step={1}
        defaultValue={50}
        onChange={(v, c) => onParamsChange({ ...params, vignetteFeather: v }, c, 'vignetteFeather')}
      />
      <ResetSlider
        label="暗角中点"
        field="vignetteMid"
        value={params.vignetteMid}
        min={0}
        max={100}
        step={1}
        defaultValue={50}
        onChange={(v, c) => onParamsChange({ ...params, vignetteMid: v }, c, 'vignetteMid')}
      />
      <ResetSlider
        label="高光对比度"
        field="vignetteHighlights"
        value={params.vignetteHighlights}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, vignetteHighlights: v }, c, 'vignetteHighlights')}
      />
    </AccordionSection>

    {/* 氛围光效 */}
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
        field="fade"
        value={params.fade}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, fade: v }, c, 'fade')}
      />
      <ResetSlider
        label="高光柔光"
        field="softGlow"
        value={params.softGlow}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, softGlow: v }, c, 'softGlow')}
      />
      <ResetSlider
        label="光学色散"
        field="colorDispersion"
        value={params.colorDispersion}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, colorDispersion: v }, c, 'colorDispersion')}
      />
      <ResetSlider
        label="径向模糊"
        field="radialBlur"
        value={params.radialBlur}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, radialBlur: v }, c, 'radialBlur')}
      />
    </AccordionSection>

    {/* 镜头几何 */}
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
        field="distortion"
        value={params.distortion}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, distortion: v }, c, 'distortion')}
      />
      <ResetSlider
        label="横向色差校正"
        field="chromaticAberration"
        value={params.chromaticAberration}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, chromaticAberration: v }, c, 'chromaticAberration')
        }
      />
      <ResetSlider
        label="垂直透视"
        field="keystoneV"
        value={params.keystoneV}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, keystoneV: v }, c, 'keystoneV')}
      />
      <ResetSlider
        label="水平透视"
        field="keystoneH"
        value={params.keystoneH}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) => onParamsChange({ ...params, keystoneH: v }, c, 'keystoneH')}
      />
    </AccordionSection>

    {/* 校准 */}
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
          label="色相"
          field="calibRh"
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
          field="calibRs"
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
          label="色相"
          field="calibGh"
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
          field="calibGs"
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
          label="色相"
          field="calibBh"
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
          field="calibBs"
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
  </>
));
