import React, { useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { AdjustParams, CurveBank } from '../../types/editor';
import { defaultCurves, LOCAL_CONTROLS } from '../../schema/controls';
import {
  describeRecordName,
  LOCAL_FIELD_KEYS,
  readRecordHslRows,
  writeRecordHslRows,
} from '../../state/customMasks';
import { CurveEditor } from '../CurveEditor';
import { HslGrid } from '../HslGrid';
import { ResetSlider } from '../ResetSlider';
import { AccordionSection } from './InspectorCommon';

interface LocalMaskAdjustPanelProps {
  record: number;
  name?: string;
  ltMask: number;
  ltSemantic: number;
  params: AdjustParams;
  activeValues: Record<string, number>;
  localCurves: Record<string, CurveBank>;
  originalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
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
  onLocalCurveChange: (record: number, nextBank: CurveBank, commit: boolean) => void;
  onResetRecord: (record: number) => void;
}

export const LocalMaskAdjustPanel: React.FC<LocalMaskAdjustPanelProps> = React.memo(({
  record,
  name,
  ltMask,
  ltSemantic,
  params,
  activeValues,
  localCurves,
  originalHist,
  onLocalFieldChange,
  onLocalFieldsReset,
  onLocalHslChange,
  onLocalCurveChange,
  onResetRecord,
}) => {
  const hist = originalHist ?? null;
  const [localOpen, setLocalOpen] = useState<Record<string, boolean>>({
    color: true,
    tone: true,
    curves: false,
    hsl: false,
  });
  const toggleLocalSection = (key: string) =>
    setLocalOpen((prev) => ({ ...prev, [key]: !prev[key] }));

  const colorIds = new Set(['ltVibrance', 'ltSaturation']);
  const colorControls = LOCAL_CONTROLS.filter((c) => colorIds.has(c.id));
  const toneControls = LOCAL_CONTROLS.filter((c) => !colorIds.has(c.id));
  const hslRows = readRecordHslRows(params, record);

  const renderControlRow = (ctrl: (typeof LOCAL_CONTROLS)[number]) => {
    const key = ctrl.id as (typeof LOCAL_FIELD_KEYS)[number];
    return (
      <ResetSlider
        key={ctrl.id}
        field={ctrl.id}
        label={ctrl.label}
        value={activeValues[key] ?? ctrl.defaultValue}
        min={ctrl.min}
        max={ctrl.max}
        step={ctrl.step}
        defaultValue={ctrl.defaultValue}
        unit={ctrl.unit}
        onChange={(val, commit) =>
          onLocalFieldChange(record, key, val, commit, ltMask, ltSemantic)
        }
      />
    );
  };

  return (
    <div data-acceptance-tab="local" data-local-record={record} className="pt-2 border-t border-pm-border -mx-3">
      <div className="flex items-center justify-between px-3 pb-2 border-b border-pm-border">
        <span title={name} className="text-[11px] font-medium text-pm-text-1 truncate">
          局部调节 · {name ?? describeRecordName(record)}
        </span>
        <button
          type="button"
          onClick={() => onResetRecord(record)}
          title="重置当前蒙版局部参数"
          className="shrink-0 text-pm-text-2 hover:text-pm-accent p-0.5 flex items-center gap-1 text-[10px]"
        >
          <RotateCcw className="w-3 h-3" />
          <span>重置</span>
        </button>
      </div>

      <AccordionSection
        title="颜色"
        open={localOpen.color}
        onToggle={() => toggleLocalSection('color')}
        onReset={() => {
          if (onLocalFieldsReset) {
            onLocalFieldsReset(
              record,
              colorControls.map((c) => ({
                key: c.id as (typeof LOCAL_FIELD_KEYS)[number],
                defaultValue: c.defaultValue,
              })),
              ltMask,
              ltSemantic,
              '重置局部颜色',
            );
            return;
          }
          for (const ctrl of colorControls) {
            onLocalFieldChange(
              record,
              ctrl.id as (typeof LOCAL_FIELD_KEYS)[number],
              ctrl.defaultValue,
              true,
              ltMask,
              ltSemantic,
            );
          }
        }}
      >
        {colorControls.map(renderControlRow)}
      </AccordionSection>

      <AccordionSection
        title="影调"
        open={localOpen.tone}
        onToggle={() => toggleLocalSection('tone')}
        onReset={() => {
          if (onLocalFieldsReset) {
            onLocalFieldsReset(
              record,
              toneControls.map((c) => ({
                key: c.id as (typeof LOCAL_FIELD_KEYS)[number],
                defaultValue: c.defaultValue,
              })),
              ltMask,
              ltSemantic,
              '重置局部影调',
            );
            return;
          }
          for (const ctrl of toneControls) {
            onLocalFieldChange(
              record,
              ctrl.id as (typeof LOCAL_FIELD_KEYS)[number],
              ctrl.defaultValue,
              true,
              ltMask,
              ltSemantic,
            );
          }
        }}
      >
        {toneControls.map(renderControlRow)}
      </AccordionSection>

      <AccordionSection
        title="曲线"
        open={localOpen.curves}
        onToggle={() => toggleLocalSection('curves')}
        onReset={() => onLocalCurveChange(record, defaultCurves(), true)}
      >
        <CurveEditor
          curves={localCurves[String(record)] ?? defaultCurves()}
          histR={hist?.histR}
          histG={hist?.histG}
          histB={hist?.histB}
          histLuma={hist?.histLuma}
          onChange={(nextBank, commit) => onLocalCurveChange(record, nextBank, commit)}
        />
      </AccordionSection>

      <AccordionSection
        title="HSL"
        open={localOpen.hsl}
        onToggle={() => toggleLocalSection('hsl')}
        onReset={() => {
          const zeroRows = Array.from({ length: 8 }, () => [0, 0, 0]);
          onLocalHslChange(record, writeRecordHslRows(params, record, zeroRows), true);
        }}
      >
        <HslGrid
          hslRows={hslRows}
          onHslChange={(nextRows, commit) =>
            onLocalHslChange(record, writeRecordHslRows(params, record, nextRows), commit)
          }
        />
      </AccordionSection>
    </div>
  );
});
