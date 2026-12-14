import type { AdjustParams, CropSettings, CurveBank } from '../types/editor';
import {
  croppedCanvasSize,
  displayNormToSourceNorm,
  sourceNormToDisplayNorm,
  type PixelSize,
} from '../viewport/viewMath';

export type CustomMaskOperation = 'add' | 'subtract' | 'intersect';

export type CustomMaskGeometry =
  | { kind: 'brush'; points: Array<[number, number]>; radius: number; feather: number; density: number }
  | { kind: 'linear'; start: [number, number]; end: [number, number]; feather: number; density: number }
  | { kind: 'radial'; center: [number, number]; radii: [number, number]; feather: number; density: number }
  | { kind: 'luminance-range'; lower: number; upper: number; feather: number; density: number }
  | { kind: 'color-range'; colorSpace: 'linear-srgb'; rgb: [number, number, number]; tolerance: number; feather: number; density: number }
  | { kind: 'semantic'; mask: number; semantic: number }
  | { kind: 'invert-previous' };

export interface CustomMaskComponent {
  operation: CustomMaskOperation;
  geometry: CustomMaskGeometry;
}

export interface CustomMaskSlot {
  visible: boolean;
  invert: boolean;
  amount: number;
  components: CustomMaskComponent[];
}

export interface CustomMaskDocument {
  version: 1;
  slots: [
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
    CustomMaskSlot,
  ];
}

export type MaskScopeMode = 'main' | 'other' | 'custom';
export type OtherMaskTarget = 'bg' | 'shadows' | 'midtones' | 'highlights';
export type CustomMaskToolKind =
  | 'none'
  | 'brush'
  | 'linear'
  | 'radial'
  | 'luminance-range'
  | 'color-range'
  | 'semantic';

export interface CustomMaskUiState {
  document: CustomMaskDocument;
  names: [string, string, string, string, string, string, string, string];
  active: [boolean, boolean, boolean, boolean, boolean, boolean, boolean, boolean];
  selectedSlot: number | null;
  addedAiRecords: number[];
  areaScope: MaskScopeMode;
  otherTarget: OtherMaskTarget;
  personSlot: number; // 0 = 所有人, 1..4 = 人物 1..4
  semanticId: number; // 0..16
  armedTool: CustomMaskToolKind;
  operation: CustomMaskOperation;
  brushRadius: number;
  feather: number;
  density: number;
  lumLower: number;
  lumUpper: number;
  colorTolerance: number;
  layersViewOpen: boolean;
  overlay: boolean;
  pickedRgb?: [number, number, number] | null;
}

export const LOCAL_RECORDS_COUNT = 110;
export const LOCAL_VALUE_COUNT = 12;

export function emptySlot(): CustomMaskSlot {
  return { visible: true, invert: false, amount: 1.0, components: [] };
}

export function createEmptyCustomMaskDocument(): CustomMaskDocument {
  return {
    version: 1,
    slots: [
      emptySlot(),
      emptySlot(),
      emptySlot(),
      emptySlot(),
      emptySlot(),
      emptySlot(),
      emptySlot(),
      emptySlot(),
    ],
  };
}

export function createDefaultCustomMaskUiState(): CustomMaskUiState {
  return {
    document: createEmptyCustomMaskDocument(),
    names: ['蒙版 1', '蒙版 2', '蒙版 3', '蒙版 4', '蒙版 5', '蒙版 6', '蒙版 7', '蒙版 8'],
    active: [false, false, false, false, false, false, false, false],
    selectedSlot: null,
    addedAiRecords: [],
    areaScope: 'main',
    otherTarget: 'bg',
    personSlot: 0,
    semanticId: 0,
    armedTool: 'none',
    operation: 'add',
    brushRadius: 0.04,
    feather: 0.5,
    density: 1.0,
    lumLower: 0.0,
    lumUpper: 0.35,
    colorTolerance: 0.25,
    layersViewOpen: false,
    overlay: false,
    pickedRgb: null,
  };
}

export const EDITOR_ALL_PEOPLE_SEMANTICS: ReadonlyArray<{ semantic: number; label: string }> = [
  { semantic: 0, label: '所有人' },
  { semantic: 2, label: '所有皮肤' },
  { semantic: 12, label: '所有面部' },
  { semantic: 3, label: '所有面部皮肤' },
  { semantic: 4, label: '所有身体' },
  { semantic: 6, label: '所有眉毛' },
  { semantic: 15, label: '所有眼白' },
  { semantic: 16, label: '所有眼瞳' },
  { semantic: 8, label: '所有嘴唇' },
  { semantic: 9, label: '所有牙齿' },
  { semantic: 14, label: '所有口腔' },
  { semantic: 5, label: '所有头发' },
  { semantic: 1, label: '所有衣服' },
];

export const EDITOR_SINGLE_FACE_SEMANTICS: ReadonlyArray<{ semantic: number; label: string }> = [
  { semantic: 0, label: '整个人' },
  { semantic: 12, label: '面部' },
  { semantic: 3, label: '面部皮肤' },
  { semantic: 4, label: '身体皮肤' },
  { semantic: 6, label: '眉毛' },
  { semantic: 15, label: '眼白' },
  { semantic: 16, label: '眼瞳' },
  { semantic: 8, label: '嘴唇' },
  { semantic: 9, label: '牙齿' },
  { semantic: 14, label: '口腔' },
  { semantic: 5, label: '头发' },
  { semantic: 1, label: '衣服' },
];

export const EDITOR_OTHER_TARGETS: ReadonlyArray<{ id: OtherMaskTarget; label: string; lower?: number; upper?: number }> = [
  { id: 'bg', label: '背景' },
  { id: 'shadows', label: '暗部区域', lower: 0.0, upper: 0.32 },
  { id: 'midtones', label: '中灰区域', lower: 0.25, upper: 0.72 },
  { id: 'highlights', label: '亮部区域', lower: 0.65, upper: 1.0 },
];

/** Map UI selection to engine record index (0..109) and legacy (ltMask, ltSemantic). */
export function resolveActiveLocalRecord(state: CustomMaskUiState): {
  record: number | null;
  ltMask: number;
  ltSemantic: number;
} {
  if (state.areaScope === 'main') {
    const mask = state.personSlot === 0 ? 1 : 2 + state.personSlot; // 1 or 3..6
    const semantic = Math.max(0, Math.min(16, state.semanticId));
    return {
      record: (mask - 1) * 17 + semantic,
      ltMask: mask,
      ltSemantic: semantic,
    };
  }
  if (state.areaScope === 'other') {
    if (state.otherTarget === 'bg') {
      return { record: 17, ltMask: 2, ltSemantic: 0 };
    }
    if (state.selectedSlot !== null && state.active[state.selectedSlot]) {
      return { record: 102 + state.selectedSlot, ltMask: 7 + state.selectedSlot, ltSemantic: 0 };
    }
    return { record: null, ltMask: 0, ltSemantic: 0 };
  }
  if (state.selectedSlot !== null && state.active[state.selectedSlot]) {
    return { record: 102 + state.selectedSlot, ltMask: 7 + state.selectedSlot, ltSemantic: 0 };
  }
  return { record: null, ltMask: 0, ltSemantic: 0 };
}

export function ensureLocalAdjustmentBank(bank: number[]): number[] {
  const needed = LOCAL_RECORDS_COUNT * LOCAL_VALUE_COUNT;
  if (bank.length >= needed) return [...bank];
  const out = new Array<number>(needed).fill(0);
  for (let i = 0; i < bank.length; i += 1) out[i] = bank[i];
  return out;
}

export function ensureLocalCurveActive(arr: number[]): number[] {
  if (arr.length >= LOCAL_RECORDS_COUNT) return [...arr];
  const out = new Array<number>(LOCAL_RECORDS_COUNT).fill(0);
  for (let i = 0; i < arr.length; i += 1) out[i] = arr[i];
  return out;
}

export const LOCAL_FIELD_KEYS = [
  'ltExposure',
  'ltContrast',
  'ltBrightness',
  'ltHighlights',
  'ltShadows',
  'ltWhites',
  'ltBlacks',
  'ltTexture',
  'ltClarity',
  'ltDehaze',
  'ltVibrance',
  'ltSaturation',
] as const;

export function readRecordValues(params: AdjustParams, record: number): Record<(typeof LOCAL_FIELD_KEYS)[number], number> {
  const base = record * LOCAL_VALUE_COUNT;
  const bank = params.ltAdjustmentBank ?? [];
  const out = {} as Record<(typeof LOCAL_FIELD_KEYS)[number], number>;
  LOCAL_FIELD_KEYS.forEach((k, idx) => {
    const bankVal = bank[base + idx];
    out[k] = Number.isFinite(bankVal) ? bankVal : 0;
  });
  return out;
}

export function writeRecordValue(
  params: AdjustParams,
  record: number,
  key: (typeof LOCAL_FIELD_KEYS)[number],
  value: number,
  ltMask: number,
  ltSemantic: number,
): AdjustParams {
  const fieldIdx = LOCAL_FIELD_KEYS.indexOf(key);
  if (fieldIdx < 0) return params;
  const bank = ensureLocalAdjustmentBank(params.ltAdjustmentBank ?? []);
  bank[record * LOCAL_VALUE_COUNT + fieldIdx] = value;

  const isLegacySemantic = ltMask >= 1 && ltMask <= 6;
  return {
    ...params,
    ltMask: isLegacySemantic ? ltMask : 0,
    ltSemantic: isLegacySemantic ? ltSemantic : 0,
    ...(isLegacySemantic ? { [key]: value } : {}),
    ltAdjustmentBank: bank,
  };
}

export function syncLegacyFieldsForRecord(
  params: AdjustParams,
  record: number | null,
  ltMask: number,
  ltSemantic: number,
): AdjustParams {
  const values = record !== null ? readRecordValues(params, record) : null;
  const patch: Partial<AdjustParams> = {
    ltMask: ltMask >= 1 && ltMask <= 6 ? ltMask : 0,
    ltSemantic: ltMask >= 1 && ltMask <= 6 ? ltSemantic : 0,
  };
  for (const key of LOCAL_FIELD_KEYS) {
    patch[key] = values ? values[key] : 0;
  }
  return { ...params, ...patch };
}

export const LOCAL_HSL_STRIDE = 24; // 8 sectors * 3 (hue, sat, lum)

export function ensureLocalHslBank(bank: number[]): number[] {
  const needed = LOCAL_RECORDS_COUNT * LOCAL_HSL_STRIDE;
  if (bank.length >= needed) return [...bank];
  const out = new Array<number>(needed).fill(0);
  for (let i = 0; i < bank.length; i += 1) out[i] = bank[i];
  return out;
}

export function readRecordHslRows(params: AdjustParams, record: number): number[][] {
  const bank = params.ltHslBank ?? [];
  const base = record * LOCAL_HSL_STRIDE;
  return Array.from({ length: 8 }, (_, sector) => [
    Number.isFinite(bank[base + sector * 3]) ? bank[base + sector * 3] : 0,
    Number.isFinite(bank[base + sector * 3 + 1]) ? bank[base + sector * 3 + 1] : 0,
    Number.isFinite(bank[base + sector * 3 + 2]) ? bank[base + sector * 3 + 2] : 0,
  ]);
}

export function writeRecordHslRows(params: AdjustParams, record: number, rows: number[][]): number[] {
  const bank = ensureLocalHslBank(params.ltHslBank ?? []);
  const base = record * LOCAL_HSL_STRIDE;
  for (let sector = 0; sector < 8; sector += 1) {
    const row = rows[sector] ?? [0, 0, 0];
    bank[base + sector * 3] = row[0] ?? 0;
    bank[base + sector * 3 + 1] = row[1] ?? 0;
    bank[base + sector * 3 + 2] = row[2] ?? 0;
  }
  return bank;
}

export function clearRecord(params: AdjustParams, record: number): AdjustParams {
  const bank = ensureLocalAdjustmentBank(params.ltAdjustmentBank ?? []);
  const base = record * LOCAL_VALUE_COUNT;
  for (let i = 0; i < LOCAL_VALUE_COUNT; i += 1) bank[base + i] = 0;
  const hslBank = ensureLocalHslBank(params.ltHslBank ?? []);
  const hslBase = record * LOCAL_HSL_STRIDE;
  for (let i = 0; i < LOCAL_HSL_STRIDE; i += 1) hslBank[hslBase + i] = 0;
  const curveActive = ensureLocalCurveActive(params.ltCurveActive ?? []);
  curveActive[record] = 0;
  return {
    ...params,
    ltAdjustmentBank: bank,
    ltHslBank: hslBank,
    ltCurveActive: curveActive,
  };
}

export function describeRecordName(record: number): string {
  if (record >= 102 && record < 110) {
    return `自定义蒙版 ${record - 101}`;
  }
  if (record === 17) return '背景';
  const mask = Math.floor(record / 17) + 1;
  const semantic = record % 17;
  const who = mask === 1 ? '所有人' : `人物 ${mask - 2}`;
  const part =
    (mask === 1 ? EDITOR_ALL_PEOPLE_SEMANTICS : EDITOR_SINGLE_FACE_SEMANTICS).find(
      (s) => s.semantic === semantic,
    )?.label ?? `部位 ${semantic}`;
  return `${who} · ${part}`;
}

export function listActiveAiMaskRecords(
  params: AdjustParams,
  localCurves: Record<string, CurveBank>,
  addedAiRecords: number[] = [],
): number[] {
  const bank = params.ltAdjustmentBank ?? [];
  const hslBank = params.ltHslBank ?? [];
  const curveActive = params.ltCurveActive ?? [];
  const seen = new Set<number>();
  const res: number[] = [];
  for (const rec of addedAiRecords) {
    if (rec >= 0 && rec < 102 && !seen.has(rec)) {
      seen.add(rec);
      res.push(rec);
    }
  }
  for (let rec = 0; rec < 102; rec += 1) {
    if (seen.has(rec)) continue;
    const base = rec * LOCAL_VALUE_COUNT;
    const hslBase = rec * LOCAL_HSL_STRIDE;
    let hasAdj = false;
    for (let i = 0; i < LOCAL_VALUE_COUNT; i += 1) {
      if (Math.abs(bank[base + i] ?? 0) > 1e-4) {
        hasAdj = true;
        break;
      }
    }
    if (!hasAdj) {
      for (let i = 0; i < LOCAL_HSL_STRIDE; i += 1) {
        if (Math.abs(hslBank[hslBase + i] ?? 0) > 1e-4) {
          hasAdj = true;
          break;
        }
      }
    }
    const hasCurve = Boolean(curveActive[rec]) || Boolean(localCurves[String(rec)]);
    if (hasAdj || hasCurve) {
      seen.add(rec);
      res.push(rec);
    }
  }
  return res;
}

export function describeComponent(comp: CustomMaskComponent): string {
  const op = comp.operation === 'add' ? '+' : comp.operation === 'subtract' ? '-' : '∩';
  switch (comp.geometry.kind) {
    case 'brush':
      return `${op} 画笔 (${comp.geometry.points.length}点)`;
    case 'linear':
      return `${op} 线性渐变`;
    case 'radial':
      return `${op} 径向渐变`;
    case 'luminance-range':
      return `${op} 亮度范围 (${Math.round(comp.geometry.lower * 100)}%-${Math.round(comp.geometry.upper * 100)}%)`;
    case 'color-range':
      return `${op} 颜色范围`;
    case 'semantic': {
      const m = comp.geometry.mask;
      const s = comp.geometry.semantic;
      const who = m === 0 ? '所有人' : m === 1 ? '背景' : `人物 ${m - 1}`;
      const part =
        EDITOR_ALL_PEOPLE_SEMANTICS.find((x) => x.semantic === s)?.label ?? `部位 ${s}`;
      return `${op} AI: ${who}·${part}`;
    }
    case 'invert-previous':
      return `${op} 反相前置`;
  }
}

export function serializeCustomMaskDocumentForCrop(
  doc: CustomMaskDocument,
  crop: CropSettings | null,
): { docJson: string; cropJson: string | null } {
  const wireDoc = {
    version: 1,
    slots: doc.slots.map((s) => ({
      visible: s.visible,
      invert: s.invert,
      amount: s.amount,
      components: s.components.map((c) => {
        if (c.geometry.kind === 'color-range') {
          return {
            operation: c.operation,
            geometry: {
              kind: 'color-range',
              color_space: 'linear-srgb',
              rgb: c.geometry.rgb,
              tolerance: c.geometry.tolerance,
              feather: c.geometry.feather,
              density: c.geometry.density,
            },
          };
        }
        return c;
      }),
    })),
  };
  return {
    docJson: JSON.stringify(wireDoc),
    cropJson: crop ? JSON.stringify(crop) : null,
  };
}

export function cloneRecordAdjustments(
  params: AdjustParams,
  srcRecord: number,
  dstRecord: number,
  dstLtMask: number,
  dstLtSemantic: number,
  clearSource = false,
): AdjustParams {
  const bank = ensureLocalAdjustmentBank(params.ltAdjustmentBank ?? []);
  const srcBase = srcRecord * LOCAL_VALUE_COUNT;
  const dstBase = dstRecord * LOCAL_VALUE_COUNT;
  for (let i = 0; i < LOCAL_VALUE_COUNT; i += 1) {
    bank[dstBase + i] = Number.isFinite(bank[srcBase + i]) ? bank[srcBase + i] : 0;
  }
  const hslBank = ensureLocalHslBank(params.ltHslBank ?? []);
  const srcHsl = srcRecord * LOCAL_HSL_STRIDE;
  const dstHsl = dstRecord * LOCAL_HSL_STRIDE;
  for (let i = 0; i < LOCAL_HSL_STRIDE; i += 1) {
    hslBank[dstHsl + i] = Number.isFinite(hslBank[srcHsl + i]) ? hslBank[srcHsl + i] : 0;
  }
  const curveActive = ensureLocalCurveActive(params.ltCurveActive ?? []);
  curveActive[dstRecord] = curveActive[srcRecord] ?? 0;
  let next: AdjustParams = {
    ...params,
    ltAdjustmentBank: bank,
    ltHslBank: hslBank,
    ltCurveActive: curveActive,
  };
  if (clearSource) {
    next = clearRecord(next, srcRecord);
  }
  return syncLegacyFieldsForRecord(next, dstRecord, dstLtMask, dstLtSemantic);
}

export function duplicateCustomSlot(
  ui: CustomMaskUiState,
  params: AdjustParams,
  localCurves: Record<string, CurveBank>,
  srcSlot: number,
  invertCopy = false,
): { ui: CustomMaskUiState; params: AdjustParams; localCurves: Record<string, CurveBank> } | null {
  if (srcSlot < 0 || srcSlot >= 8 || !ui.active[srcSlot]) return null;
  const freeIdx = ui.active.findIndex((a) => !a);
  if (freeIdx < 0) return null;
  const srcComp = ui.document.slots[srcSlot];
  const nextSlots = [...ui.document.slots] as CustomMaskDocument['slots'];
  nextSlots[freeIdx] = {
    ...structuredClone(srcComp),
    invert: invertCopy ? !srcComp.invert : srcComp.invert,
  };
  const nextActive = [...ui.active] as CustomMaskUiState['active'];
  nextActive[freeIdx] = true;
  const nextNames = [...ui.names] as CustomMaskUiState['names'];
  nextNames[freeIdx] = `${ui.names[srcSlot]}${invertCopy ? ' (反相)' : ' 副本'}`;
  const nextUi: CustomMaskUiState = {
    ...ui,
    areaScope: 'custom',
    selectedSlot: freeIdx,
    active: nextActive,
    names: nextNames,
    armedTool: 'none',
    overlay: true,
    document: { version: 1, slots: nextSlots },
  };
  const srcRecord = 102 + srcSlot;
  const dstRecord = 102 + freeIdx;
  const nextParams = cloneRecordAdjustments(params, srcRecord, dstRecord, 7 + freeIdx, 0, false);
  const nextLocalCurves = { ...localCurves };
  if (localCurves[String(srcRecord)]) {
    nextLocalCurves[String(dstRecord)] = structuredClone(localCurves[String(srcRecord)]);
  } else {
    delete nextLocalCurves[String(dstRecord)];
  }
  return { ui: nextUi, params: nextParams, localCurves: nextLocalCurves };
}

export function convertAiRecordToCustomSlot(
  ui: CustomMaskUiState,
  params: AdjustParams,
  localCurves: Record<string, CurveBank>,
  aiRecord: number,
): { ui: CustomMaskUiState; params: AdjustParams; localCurves: Record<string, CurveBank> } | null {
  if (aiRecord < 0 || aiRecord >= 102) return null;
  const freeIdx = ui.active.findIndex((a) => !a);
  if (freeIdx < 0) return null;
  const isBg = aiRecord === 17;
  const mask = isBg ? 1 : Math.floor(aiRecord / 17);
  const semantic = isBg ? 11 : aiRecord % 17;
  const nextSlots = [...ui.document.slots] as CustomMaskDocument['slots'];
  nextSlots[freeIdx] = {
    visible: true,
    invert: false,
    amount: 1.0,
    components: [
      {
        operation: 'add',
        geometry: { kind: 'semantic', mask, semantic },
      },
    ],
  };
  const nextActive = [...ui.active] as CustomMaskUiState['active'];
  nextActive[freeIdx] = true;
  const nextNames = [...ui.names] as CustomMaskUiState['names'];
  nextNames[freeIdx] = describeRecordName(aiRecord);
  const nextUi: CustomMaskUiState = {
    ...ui,
    areaScope: 'custom',
    selectedSlot: freeIdx,
    active: nextActive,
    names: nextNames,
    addedAiRecords: ui.addedAiRecords.filter((r) => r !== aiRecord),
    armedTool: 'none',
    overlay: true,
    document: { version: 1, slots: nextSlots },
  };
  const dstRecord = 102 + freeIdx;
  const nextParams = cloneRecordAdjustments(params, aiRecord, dstRecord, 7 + freeIdx, 0, true);
  const nextLocalCurves = { ...localCurves };
  if (localCurves[String(aiRecord)]) {
    nextLocalCurves[String(dstRecord)] = structuredClone(localCurves[String(aiRecord)]);
    delete nextLocalCurves[String(aiRecord)];
  }
  return { ui: nextUi, params: nextParams, localCurves: nextLocalCurves };
}

export function displayStrokePointsToSource(
  points: ReadonlyArray<[number, number]>,
  sourceSize: PixelSize,
  crop: CropSettings,
): Array<[number, number]> {
  return points.map(([x, y]) => displayNormToSourceNorm(x, y, sourceSize, crop));
}

export function sourceStrokePointsToDisplay(
  points: ReadonlyArray<[number, number]>,
  sourceSize: PixelSize,
  crop: CropSettings,
): Array<[number, number]> {
  return points.map(([x, y]) => sourceNormToDisplayNorm(x, y, sourceSize, crop));
}

export function displayBrushRadiusToSource(
  radiusDisp: number,
  sourceSize: PixelSize,
  crop: CropSettings,
): number {
  const sw = Math.max(1, sourceSize.width);
  const sh = Math.max(1, sourceSize.height);
  const cs = croppedCanvasSize(sourceSize, crop);
  const cw = Math.max(1, cs.width);
  const ch = Math.max(1, cs.height);
  const dispPx = radiusDisp * Math.min(cw, ch);
  const cSrc = displayNormToSourceNorm(0.5, 0.5, sourceSize, crop);
  const xSrc = displayNormToSourceNorm(0.5 + dispPx / cw, 0.5, sourceSize, crop);
  const srcPx = Math.hypot((xSrc[0] - cSrc[0]) * sw, (xSrc[1] - cSrc[1]) * sh);
  return Math.max(0.002, srcPx / Math.min(sw, sh));
}

export function sourceBrushRadiusToDisplay(
  radiusSrc: number,
  sourceSize: PixelSize,
  crop: CropSettings,
): number {
  const sw = Math.max(1, sourceSize.width);
  const sh = Math.max(1, sourceSize.height);
  const cs = croppedCanvasSize(sourceSize, crop);
  const cw = Math.max(1, cs.width);
  const ch = Math.max(1, cs.height);
  const srcPx = radiusSrc * Math.min(sw, sh);
  const cDisp = sourceNormToDisplayNorm(0.5, 0.5, sourceSize, crop);
  const xDisp = sourceNormToDisplayNorm(0.5 + srcPx / sw, 0.5, sourceSize, crop);
  const dispPx = Math.hypot((xDisp[0] - cDisp[0]) * cw, (xDisp[1] - cDisp[1]) * ch);
  return Math.max(0.002, dispPx / Math.min(cw, ch));
}

export function displayLinearToSource(
  start: [number, number],
  end: [number, number],
  sourceSize: PixelSize,
  crop: CropSettings,
): { start: [number, number]; end: [number, number] } {
  return {
    start: displayNormToSourceNorm(start[0], start[1], sourceSize, crop),
    end: displayNormToSourceNorm(end[0], end[1], sourceSize, crop),
  };
}

export function sourceLinearToDisplay(
  start: [number, number],
  end: [number, number],
  sourceSize: PixelSize,
  crop: CropSettings,
): { start: [number, number]; end: [number, number] } {
  return {
    start: sourceNormToDisplayNorm(start[0], start[1], sourceSize, crop),
    end: sourceNormToDisplayNorm(end[0], end[1], sourceSize, crop),
  };
}

export function displayRadialToSource(
  centerDisp: [number, number],
  rxDisp: number,
  ryDisp: number,
  sourceSize: PixelSize,
  crop: CropSettings,
): { center: [number, number]; radii: [number, number] } {
  const center = displayNormToSourceNorm(centerDisp[0], centerDisp[1], sourceSize, crop);
  const edgeX = displayNormToSourceNorm(centerDisp[0] + rxDisp, centerDisp[1], sourceSize, crop);
  const edgeY = displayNormToSourceNorm(centerDisp[0], centerDisp[1] + ryDisp, sourceSize, crop);
  const rx = Math.max(0.01, Math.min(1, Math.hypot(edgeX[0] - center[0], edgeY[0] - center[0])));
  const ry = Math.max(0.01, Math.min(1, Math.hypot(edgeX[1] - center[1], edgeY[1] - center[1])));
  return { center, radii: [rx, ry] };
}

export function sourceRadialToDisplay(
  centerSrc: [number, number],
  radiiSrc: [number, number],
  sourceSize: PixelSize,
  crop: CropSettings,
): { center: [number, number]; radii: [number, number] } {
  const center = sourceNormToDisplayNorm(centerSrc[0], centerSrc[1], sourceSize, crop);
  const edgeX = sourceNormToDisplayNorm(centerSrc[0] + radiiSrc[0], centerSrc[1], sourceSize, crop);
  const edgeY = sourceNormToDisplayNorm(centerSrc[0], centerSrc[1] + radiiSrc[1], sourceSize, crop);
  const rx = Math.max(0.01, Math.hypot(edgeX[0] - center[0], edgeY[0] - center[0]));
  const ry = Math.max(0.01, Math.hypot(edgeX[1] - center[1], edgeY[1] - center[1]));
  return { center, radii: [rx, ry] };
}

function simplifyPolylineRdp(points: ReadonlyArray<[number, number]>, eps: number): Array<[number, number]> {
  if (points.length <= 2) return points.map((p) => [p[0], p[1]]);
  let maxDist = 0;
  let splitIdx = 0;
  const [ax, ay] = points[0];
  const [bx, by] = points[points.length - 1];
  const dx = bx - ax;
  const dy = by - ay;
  const lenSq = dx * dx + dy * dy;
  for (let i = 1; i < points.length - 1; i++) {
    const [px, py] = points[i];
    let dist: number;
    if (lenSq <= 1e-12) {
      dist = Math.hypot(px - ax, py - ay);
    } else {
      const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lenSq));
      dist = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
    }
    if (dist > maxDist) {
      maxDist = dist;
      splitIdx = i;
    }
  }
  if (maxDist > eps) {
    const left = simplifyPolylineRdp(points.slice(0, splitIdx + 1), eps);
    const right = simplifyPolylineRdp(points.slice(splitIdx), eps);
    return [...left.slice(0, -1), ...right];
  }
  return [
    [ax, ay],
    [bx, by],
  ];
}

export function splitBrushGeometryChunks(
  pointsSrc: ReadonlyArray<[number, number]>,
  radiusSrc: number,
  feather: number,
  density: number,
  maxPoints = 220,
): CustomMaskGeometry[] {
  if (pointsSrc.length === 0) return [];
  const simplified = pointsSrc.length > 3
    ? simplifyPolylineRdp(pointsSrc, Math.max(0.0012, radiusSrc * 0.08))
    : pointsSrc.map((p): [number, number] => [p[0], p[1]]);
  const stepLimit = Math.max(2, maxPoints);
  if (simplified.length <= stepLimit) {
    return [{ kind: 'brush', points: simplified, radius: radiusSrc, feather, density }];
  }
  const chunks: CustomMaskGeometry[] = [];
  const stride = stepLimit - 1;
  for (let i = 0; i < simplified.length; i += stride) {
    const slice = simplified.slice(i, i + stepLimit);
    if (slice.length > 0) {
      chunks.push({ kind: 'brush', points: slice, radius: radiusSrc, feather, density });
    }
    if (i + stepLimit >= simplified.length) break;
  }
  return chunks;
}

export function linearRgbToCss(rgb: readonly [number, number, number]): string {
  const ch = (v: number) => Math.round(Math.pow(Math.max(0, Math.min(1, v)), 1 / 2.2) * 255);
  return `rgb(${ch(rgb[0])}, ${ch(rgb[1])}, ${ch(rgb[2])})`;
}
