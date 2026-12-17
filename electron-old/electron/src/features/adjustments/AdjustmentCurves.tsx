import { useState } from 'react';
import { CurveEditor } from '../../components/CurveEditor';
import { ResetSlider } from '../../components/ResetSlider';
import { AccordionSection } from '../../components/inspector/InspectorCommon';
import { defaultCurves } from '../../schema/controls';
import type { AdjustParams, CurveBank } from '../../types/editor';
import type { MaskPanelProps } from '../masks/panelTypes';
import type { HeaderProps } from './AdjustmentHeader';

export interface CurveProps extends Pick<HeaderProps, 'frame' | 'globalHist'>, Pick<MaskPanelProps, 'params' | 'originalHist'> {
  curves: CurveBank;
  onCurvesChange: (next: CurveBank, commit: boolean) => void;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
}

export function AdjustmentCurves({
  params, curves, originalHist, globalHist, frame, onCurvesChange, onParamsChange, open, onToggle, curveTab, setCurveTab,
}: CurveProps & {
  open: boolean;
  onToggle: () => void;
  curveTab: 'param' | number;
  setCurveTab: (tab: 'param' | number) => void;
}) {
  const [hoverParamRegion, setHoverParamRegion] = useState<number | null>(null);
  const resetParametric = () => onParamsChange(
    { ...params, parametricRegions: [0, 0, 0, 0], parametricSplits: [25, 50, 75] }, true, 'parametric',
  );
  return (
    <AccordionSection
      title="曲线"
      open={open}
      onToggle={onToggle}
      onReset={() => {
        onCurvesChange(defaultCurves(), true);
        resetParametric();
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
          onReset: resetParametric,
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
                  const next: AdjustParams['parametricRegions'] = [...params.parametricRegions];
                  next[r.idx] = v;
                  onParamsChange({ ...params, parametricRegions: next }, c, 'parametricRegions');
                }}
              />
            </div>
          ))}
        </div>
      )}
    </AccordionSection>
  );
}
