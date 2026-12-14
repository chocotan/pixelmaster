import { useState } from 'react';
import { Layers } from 'lucide-react';
import { ActiveMaskBar } from '../../features/masks/ActiveMaskBar';
import { CustomMaskEditor } from '../../features/masks/CustomMaskEditor';
import { PeopleTargets, RegionTargets } from '../../features/masks/MaskTargets';
import type { ActiveMasks, MaskPanelProps } from '../../features/masks/panelTypes';
import { readRecordValues, resolveActiveLocalRecord, type MaskScopeMode } from '../../state/customMasks';
import { LocalMaskLayersView } from './LocalMaskLayersView';
import { LocalMaskAdjustPanel } from './LocalMaskAdjustPanel';

type LocalMaskSectionProps = MaskPanelProps & ActiveMasks & {
  globalHist?: { histR: number[]; histG: number[]; histB: number[]; histLuma: number[] } | null;
  onBackToFull: () => void;
};

export function LocalMaskSection(props: LocalMaskSectionProps) {
  const { params, customMaskUi, activeCustomSlots, onUpdateCustomMaskUi } = props;
  const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(customMaskUi);
  // Keep the semantic draft across scope changes and visits to the layer list.
  const [person, setPerson] = useState(0);
  const [part, setPart] = useState(3);

  if (customMaskUi.layersViewOpen) {
    return (
      <LocalMaskLayersView
        record={record}
        selectedSlot={customMaskUi.selectedSlot}
        activeAiRecords={props.activeAiRecords}
        activeCustomSlots={activeCustomSlots}
        customMaskUi={customMaskUi}
        onBackToFull={props.onBackToFull}
        onPreviewAiMaskOverlay={props.onPreviewAiMaskOverlay}
        onPreviewCustomMaskOverlay={props.onPreviewCustomMaskOverlay}
        onUpdateCustomMaskUi={onUpdateCustomMaskUi}
        onToggleOverlay={props.onToggleMaskOverlay}
        onResetRecord={props.onResetLocalRecord}
        onDeleteAllMasks={props.onDeleteAllMasks}
        onSelectAiScope={props.onSelectAiScope}
        onSelectOtherTarget={props.onSelectOtherTarget}
        onDeleteCustomSlot={props.onDeleteCustomSlot}
        onDuplicateCustomSlot={props.onDuplicateCustomSlot}
        onConvertAiToCustom={props.onConvertAiToCustom}
        onRenameCustomSlot={props.onRenameCustomSlot}
      />
    );
  }

  const selectScope = (scope: MaskScopeMode) => {
    if (scope === 'main') props.onSelectAiScope(customMaskUi.personSlot, customMaskUi.semanticId);
    else if (scope === 'other') props.onSelectOtherTarget(customMaskUi.otherTarget);
    else onUpdateCustomMaskUi((ui) => ({
      ...ui,
      areaScope: 'custom',
      selectedSlot: ui.selectedSlot !== null && ui.active[ui.selectedSlot] ? ui.selectedSlot : activeCustomSlots[0] ?? null,
    }));
  };
  const openLayers = () => onUpdateCustomMaskUi((ui) => ({ ...ui, layersViewOpen: true }));

  return (
    <div className="p-3 space-y-3">
      <div className="grid grid-cols-3 gap-1 bg-pm-stage p-0.5 rounded border border-pm-border">
        {([['main', '主体'], ['other', '其他'], ['custom', '自定义']] as const).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => selectScope(id)}
            aria-pressed={customMaskUi.areaScope === id}
            className={`py-1 rounded text-[11px] transition ${
              customMaskUi.areaScope === id ? 'bg-pm-surface-3 text-pm-text-1 font-medium shadow-sm' : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
      {customMaskUi.areaScope === 'main' && <PeopleTargets {...props} />}
      {customMaskUi.areaScope === 'other' && <RegionTargets {...props} />}
      {customMaskUi.areaScope === 'custom' && (
        <CustomMaskEditor {...props} semantic={{ person, part, setPerson, setPart }} />
      )}
      <ActiveMaskBar {...props} record={record} openLayers={openLayers} />
      {record !== null && (
        <LocalMaskAdjustPanel
          record={record}
          ltMask={ltMask}
          ltSemantic={ltSemantic}
          params={params}
          activeValues={readRecordValues(params, record)}
          localCurves={props.localCurves}
          originalHist={props.originalHist ?? props.globalHist}
          onLocalFieldChange={props.onLocalFieldChange}
          onLocalFieldsReset={props.onLocalFieldsReset}
          onLocalHslChange={props.onLocalHslChange}
          onLocalCurveChange={props.onLocalCurveRecordChange}
          onResetRecord={props.onResetLocalRecord}
        />
      )}
      <div className="pt-1 flex justify-end">
        <button type="button" onClick={openLayers} className="text-[11px] text-pm-text-2 hover:text-pm-text-1 flex items-center gap-1">
          <Layers className="w-3.5 h-3.5" />
          <span>打开蒙板列表</span>
        </button>
      </div>
    </div>
  );
}
