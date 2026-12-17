import React, { useState } from 'react';
import { AdjustmentHeader, type HeaderProps } from '../../features/adjustments/AdjustmentHeader';
import { AdjustmentCurves, type CurveProps } from '../../features/adjustments/AdjustmentCurves';
import type { MaskPanelProps } from '../../features/masks/panelTypes';
import type { ScalarKey } from '../../schema/controls';
import { listActiveAiMaskRecords } from '../../state/customMasks';
import type { EditorUiState } from '../../state/editorUiState';
import type { DcpProfileInfo, LoadedPhotoInfo } from '../../types/editor';
import { ResetSlider, EditorSwitch } from '../ResetSlider';
import { CameraProfilePanel } from '../CameraProfilePanel';
import { ColorGradingPanel } from '../ColorWheel';
import { HslGrid } from '../HslGrid';
import { PointColorPanel, writeActivePointColors } from '../PointColorPanel';
import { AccordionSection } from './InspectorCommon';
import { LocalMaskSection } from './LocalMaskSection';
import { AdjustDetailAndEffects } from './AdjustDetailAndEffects';

interface AdjustTabProps extends MaskPanelProps, HeaderProps, CurveProps {
  activeMeta: LoadedPhotoInfo | null;
  pointPicking: boolean;
  editorUi: EditorUiState;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onTogglePointPicking: () => void;
  dcpProfilePath: string | null;
  dcpProfiles: DcpProfileInfo[];
  dcpDirs: string[];
  dcpBusy: boolean;
  onSelectBuiltinProfile: (profileId: number) => void;
  onSelectDcpProfile: (dcpPath: string) => void;
  onProfileAmountChange: (amount: number, commit: boolean) => void;
  onImportDcpFiles: () => void;
  onAddDcpDir: () => void;
  onRemoveDcpDir: (dir: string) => void;
}

export const AdjustTab: React.FC<AdjustTabProps> = React.memo((props) => {
  const {
    params, activeMeta, localCurves, subMode, customMaskUi, onSubModeChange, onParamsChange,
    dcpProfilePath, dcpProfiles, dcpDirs, dcpBusy, onSelectBuiltinProfile, onSelectDcpProfile,
    onProfileAmountChange, onImportDcpFiles, onAddDcpDir, onRemoveDcpDir,
  } = props;
  const [curveTab, setCurveTab] = useState<'param' | number>(0);
  const [open, setOpen] = useState<Record<string, boolean>>({
    profile: false, color: true, tone: true, curves: false, hsl: false,
    grading: false, pointColor: false,
    detail: false, grain: false, vignette: false, fx: false, lens: false, calibration: false,
  });
  const toggle = (key: string) => setOpen((p) => ({ ...p, [key]: !p[key] }));
  const activeAiRecords = listActiveAiMaskRecords(params, localCurves, customMaskUi.addedAiRecords);
  const activeCustomSlots = customMaskUi.active.flatMap((active, slot) => active ? [slot] : []);
  const slider = (field: ScalarKey) => ({
    min: -100, max: 100, step: 1, defaultValue: 0,
    value: params[field],
    onChange: (value: number, commit: boolean) => onParamsChange({ ...params, [field]: value }, commit, field),
  });

  return (
    <div data-acceptance-tab="adjust" className="flex flex-col">
      <AdjustmentHeader {...props} totalMasks={activeAiRecords.length + activeCustomSlots.length} />
      {subMode === 'local' ? (
        <LocalMaskSection
          {...props}
          activeAiRecords={activeAiRecords}
          activeCustomSlots={activeCustomSlots}
          onBackToFull={() => onSubModeChange('full')}
        />
      ) : (
        <div className="flex flex-col">
          <AccordionSection
            title="相机配置文件"
            open={open.profile}
            onToggle={() => toggle('profile')}
            onReset={() => {
              onSelectBuiltinProfile(0);
              onProfileAmountChange(100, true);
            }}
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
              <ResetSlider label="色温" field="temperature" {...slider('temperature')} trackColors={['#4B7BE5', '#8C8C96', '#F5A623']} />
            )}
            <ResetSlider label="色调" field="tint" {...slider('tint')} trackColors={['#4EC978', '#8C8C96', '#E064C8']} />
            <ResetSlider label="自然饱和度" field="vibrance" {...slider('vibrance')} trackColors={['#6A6A74', '#50A8E8', '#E59C3C']} />
            <ResetSlider label="饱和度" field="saturation" {...slider('saturation')} trackColors={['#6A6A74', '#E05A5A', '#F5B841']} />
          </AccordionSection>

          <AccordionSection
            title="影调"
            open={open.tone}
            onToggle={() => toggle('tone')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  hdrEnabled: false,
                  hdrMaxEv: 3,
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
            <ResetSlider label="对比度" field="contrast" {...slider('contrast')} />
            <ResetSlider label="亮度" field="brightness" {...slider('brightness')} />
            <ResetSlider label="高光" field="highlights" {...slider('highlights')} />
            <ResetSlider label="阴影" field="shadows" {...slider('shadows')} />
            <ResetSlider label="白色" field="whites" {...slider('whites')} />
            <ResetSlider label="黑色" field="blacks" {...slider('blacks')} />
            <ResetSlider label="清晰度" field="clarity" {...slider('clarity')} />
            <ResetSlider label="去雾" field="dehaze" {...slider('dehaze')} />
          </AccordionSection>

          <AdjustmentCurves
            {...props}
            open={open.curves}
            onToggle={() => toggle('curves')}
            curveTab={curveTab}
            setCurveTab={setCurveTab}
          />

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

          <AccordionSection
            title="色彩分级"
            open={open.grading}
            onToggle={() => toggle('grading')}
            onReset={() =>
              onParamsChange(
                {
                  ...params,
                  colorGrading: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                  gradingBlending: 50,
                  gradingBalance: 0,
                },
                true,
                'colorGrading',
              )
            }
          >
            <ColorGradingPanel
              params={params}
              onChange={(n, c) => onParamsChange(n, c, 'colorGrading')}
            />
          </AccordionSection>

          <AccordionSection
            title="点颜色"
            open={open.pointColor}
            onToggle={() => toggle('pointColor')}
            onReset={() =>
              onParamsChange(
                { ...params, pointCount: 0, pointColors: writeActivePointColors([]) },
                true,
                'pointColors',
              )
            }
          >
            <PointColorPanel
              params={params}
              picking={props.pointPicking}
              hasPhoto={props.hasPhoto}
              onTogglePicking={props.onTogglePointPicking}
              onChange={(n, c) => onParamsChange(n, c, 'pointColors')}
            />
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
