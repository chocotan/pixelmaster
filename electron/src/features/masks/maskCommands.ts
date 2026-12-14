import {
  clearRecord,
  createDefaultCustomMaskUiState,
  EDITOR_OTHER_TARGETS,
  emptySlot,
  ensureLocalAdjustmentBank,
  ensureLocalCurveActive,
  ensureLocalHslBank,
  resolveActiveLocalRecord,
  syncLegacyFieldsForRecord,
  type CustomMaskSlot,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  type OtherMaskTarget,
} from '../../state/customMasks';
import type { AdjustParams, CurveBank } from '../../types/editor';

export interface MaskState {
  ui: CustomMaskUiState;
  params: AdjustParams;
  localCurves: Record<string, CurveBank>;
}

export function selectRecord(params: AdjustParams, ui: CustomMaskUiState) {
  const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(ui);
  return syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic);
}

export function selectAiMask(ui: CustomMaskUiState, params: AdjustParams) {
  const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(ui);
  const adding = record !== null && !ui.addedAiRecords.includes(record);
  return {
    ui: {
      ...ui,
      armedTool: 'none' as const,
      overlay: true,
      addedAiRecords: adding ? [...ui.addedAiRecords, record] : ui.addedAiRecords,
    },
    params: syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic),
    historyLabel: adding ? (ui.areaScope === 'main' ? '添加 AI 蒙版' : '添加背景蒙版') : undefined,
  };
}

export function patchSlot(ui: CustomMaskUiState, index: number, patch: Partial<CustomMaskSlot>) {
  const slots: typeof ui.document.slots = [...ui.document.slots];
  slots[index] = { ...slots[index], ...patch };
  return { ...ui, document: { ...ui.document, slots } };
}

function activateSlot(ui: CustomMaskUiState, index: number, name: string, slot: CustomMaskSlot) {
  const active: typeof ui.active = [...ui.active];
  const names: typeof ui.names = [...ui.names];
  active[index] = true;
  names[index] = name;
  return { ...patchSlot(ui, index, slot), selectedSlot: index, active, names };
}

export function selectLuminanceMask({ ui, params }: MaskState, target: Exclude<OtherMaskTarget, 'bg'>) {
  const definition = EDITOR_OTHER_TARGETS.find((item) => item.id === target);
  const { label = '亮度区域', lower = 0, upper = 0.35 } = definition ?? {};
  const existing = ui.active.findIndex((active, i) => active && ui.names[i] === label);
  const index = existing < 0 ? ui.active.indexOf(false) : existing;
  if (index < 0) return null;
  const selected: CustomMaskUiState = {
    ...ui, areaScope: 'other', otherTarget: target, selectedSlot: index, armedTool: 'none', overlay: true,
  };
  const next = existing >= 0 ? selected : activateSlot(selected, index, label, {
    ...emptySlot(),
    components: [{
      operation: 'add',
      geometry: { kind: 'luminance-range', lower, upper, feather: 0.35, density: 1 },
    }],
  });
  return {
    ui: next,
    params: selectRecord(params, next),
    historyLabel: existing < 0 ? `新建${label}蒙版` : undefined,
  };
}

function clearSlotRecord({ params, localCurves }: MaskState, record: number) {
  const nextLocal = { ...localCurves };
  delete nextLocal[record];
  return { params: clearRecord(params, record), localCurves: nextLocal };
}

export function resetRecord(state: MaskState, record: number) {
  const { params, localCurves } = clearSlotRecord(state, record);
  const ui = { ...state.ui, addedAiRecords: state.ui.addedAiRecords.filter((r) => r !== record) };
  const active = resolveActiveLocalRecord(ui);
  return {
    ui,
    params: active.record === record ? syncLegacyFieldsForRecord(params, record, active.ltMask, active.ltSemantic) : params,
    localCurves,
    historyLabel: '重置局部蒙版',
  };
}

export function createMaskSlot(state: MaskState, armedTool: CustomMaskToolKind) {
  const index = state.ui.active.indexOf(false);
  if (index < 0) return null;
  const name = `蒙版 ${index + 1}`;
  const ui = activateSlot({
    ...state.ui, areaScope: 'custom', armedTool, operation: 'add', overlay: true, layersViewOpen: false,
  }, index, name, emptySlot());
  const { params, localCurves } = clearSlotRecord(state, 102 + index);
  return { ui, params: selectRecord(params, ui), localCurves, historyLabel: `新建${name}` };
}

export function deleteMaskSlot(state: MaskState, index: number) {
  const { ui } = state;
  const active: typeof ui.active = [...ui.active];
  active[index] = false;
  const fallback = active.indexOf(true);
  const next: CustomMaskUiState = {
    ...patchSlot(ui, index, emptySlot()),
    active,
    selectedSlot: ui.selectedSlot === index ? (fallback < 0 ? null : fallback) : ui.selectedSlot,
    armedTool: 'none',
  };
  const { params, localCurves } = clearSlotRecord(state, 102 + index);
  return { ui: next, params: selectRecord(params, next), localCurves, historyLabel: `删除${ui.names[index]}` };
}

export function clearMasks({ ui, params }: MaskState) {
  const cleared = {
    ...params,
    ltAdjustmentBank: ensureLocalAdjustmentBank([]),
    ltHslBank: ensureLocalHslBank([]),
    ltCurveActive: ensureLocalCurveActive([]),
  };
  return {
    ui: { ...createDefaultCustomMaskUiState(), areaScope: ui.areaScope },
    params: syncLegacyFieldsForRecord(cleared, null, 0, 0),
    localCurves: {},
    historyLabel: '清空所有蒙版',
  };
}
