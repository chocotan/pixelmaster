import { useCallback, useMemo } from 'react';
import type { RenderVersion } from '../../shared/renderProtocol';
import {
  clearMasks, createMaskSlot, deleteMaskSlot, resetRecord, selectAiMask, selectLuminanceMask,
  selectRecord, type MaskState,
} from '../features/masks/maskCommands';
import { useMaskDrawing } from '../features/masks/useMaskDrawing';
import { useMaskEdits, type MaskEdit } from '../features/masks/useMaskEdits';
import { useMaskPreview } from '../features/masks/useMaskPreview';
import {
  convertAiRecordToCustomSlot, duplicateCustomSlot, ensureLocalCurveActive, writeRecordValue,
  type CustomMaskToolKind, type CustomMaskUiState, type LOCAL_FIELD_KEYS, type OtherMaskTarget,
} from '../state/customMasks';
import { editorActions, editorStore, selectActivePhoto } from '../store/editorStore';
import type { AdjustParams, AdjustSubMode, CurveBank, RenderFrame } from '../types/editor';

export type PersistMaskOptions = boolean | Pick<MaskEdit, 'sync' | 'historyLabel' | 'mergeField'>;

export interface UseLocalMasksOptions {
  afterFrame: RenderFrame | null;
  compareMode: 'none' | 'before' | 'split';
  compareModeRef: React.MutableRefObject<UseLocalMasksOptions['compareMode']>;
  photoEpoch: React.MutableRefObject<number>;
  getOverlayVersion: () => RenderVersion;
  hoverPreviewSeqRef: React.MutableRefObject<number>;
  runAiRef: React.MutableRefObject<(() => Promise<void>) | null>;
  /** Optional legacy test compatibility refs; production reads authoritative `editorStore`. */
  localCurvesRef?: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef?: React.MutableRefObject<CustomMaskUiState>;
  setCustomMaskUi?: (updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState)) => void;
  runPhotoEdit?: (work: (isCurrent: () => boolean) => Promise<void>) => Promise<void>;
  hasPendingBarrier?: () => boolean;
  commitState: (params: AdjustParams, curves: CurveBank, commit: boolean, field?: string) => void;
  scheduleRender: (
    params: AdjustParams,
    curves: CurveBank,
    mode: UseLocalMasksOptions['compareMode'],
    localCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
}

function isIdentityCurveBank(bank: CurveBank): boolean {
  return bank.every((ch) =>
    ch.length === 2 &&
    Math.abs(ch[0][0]) < 1e-4 &&
    Math.abs(ch[0][1]) < 1e-4 &&
    Math.abs(ch[1][0] - 1) < 1e-4 &&
    Math.abs(ch[1][1] - 1) < 1e-4,
  );
}

export function useLocalMasks(options: UseLocalMasksOptions) {
  const { runAiRef, commitState } = options;
  const { refreshOverlay, setOverlaySuppressed, ...preview } = useMaskPreview(options);
  const edit = useMaskEdits(options, refreshOverlay);
  const drawing = useMaskDrawing(options, edit);

  const run = useCallback((command: (state: MaskState) => MaskEdit | null) => {
    const { params, customMaskUi, localCurves } = editorStore.getState();
    if (!params) return;
    const change = command({ ui: customMaskUi, params, localCurves });
    if (change) edit(change);
    else editorActions.setErrorMsg('最多支持 8 个自定义蒙版图层');
  }, [edit]);

  const commands = useMemo(() => ({
    handleUpdateCustomMaskUi(
      update: (prev: CustomMaskUiState) => CustomMaskUiState,
      applyToEngine = false,
      persist: PersistMaskOptions = applyToEngine,
    ) {
      const ui = update(editorStore.getState().customMaskUi);
      edit({
        ui,
        applyToEngine,
        commit: persist !== false,
        ...(typeof persist === 'boolean'
          ? { sync: persist, historyLabel: persist ? '编辑蒙版' : undefined }
          : persist),
      });
    },
    handleSelectAiScope(personSlot: number, semanticId: number) {
      run(({ ui, params }) => selectAiMask({ ...ui, areaScope: 'main', personSlot, semanticId }, params));
    },
    handleSelectOtherTarget(target: OtherMaskTarget) {
      run((state) => target === 'bg'
        ? selectAiMask({ ...state.ui, areaScope: 'other', otherTarget: target }, state.params)
        : selectLuminanceMask(state, target));
    },
    handleCreateCustomSlot(tool: CustomMaskToolKind) {
      run((state) => createMaskSlot(state, tool));
    },
    handleDeleteCustomSlot(slot: number) {
      if (editorStore.getState().customMaskUi.active[slot]) run((state) => deleteMaskSlot(state, slot));
    },
    handleDuplicateCustomSlot(slot: number, invert = false) {
      run(({ ui, params, localCurves }) => {
        const copy = duplicateCustomSlot(ui, params, localCurves, slot, invert);
        return copy && { ...copy, historyLabel: invert ? '复制并反转蒙版' : '复制蒙版图层' };
      });
    },
    handleConvertAiToCustom(record: number) {
      run(({ ui, params, localCurves }) => {
        const converted = convertAiRecordToCustomSlot(ui, params, localCurves, record);
        return converted && { ...converted, historyLabel: '转为自定义蒙版' };
      });
    },
    handleRenameCustomSlot(slot: number, rawName: string) {
      const ui = editorStore.getState().customMaskUi;
      const name = rawName.trim() || `蒙版 ${slot + 1}`;
      if (!ui.active[slot] || name === ui.names[slot]) return;
      const names: typeof ui.names = [...ui.names];
      names[slot] = name;
      edit({ ui: { ...ui, names }, historyLabel: '重命名蒙版' });
    },
    handleDeleteAllMasks() {
      run(clearMasks);
    },
    handleResetLocalRecord(record: number) {
      run((state) => resetRecord(state, record));
    },
    handleLocalCurveRecordChange(record: number, bank: CurveBank, commit: boolean) {
      setOverlaySuppressed(!commit);
      run(({ params, localCurves }) => {
        const identity = isIdentityCurveBank(bank);
        const ltCurveActive = ensureLocalCurveActive(params.ltCurveActive ?? []);
        ltCurveActive[record] = identity ? 0 : 1;
        const nextLocalCurves = { ...localCurves };
        if (identity) delete nextLocalCurves[record];
        else nextLocalCurves[record] = bank;
        return {
          params: { ...params, ltCurveActive },
          localCurves: nextLocalCurves,
          commit,
          historyLabel: identity ? '重置局部曲线' : '局部曲线',
          mergeField: 'localCurves',
        };
      });
    },
    handleLocalFieldChange(
      record: number, key: (typeof LOCAL_FIELD_KEYS)[number], value: number,
      commit: boolean, ltMask: number, ltSemantic: number,
    ) {
      setOverlaySuppressed(!commit);
      const { params, curves } = editorStore.getState();
      if (!params) return;
      const next = writeRecordValue(params, record, key, value, ltMask, ltSemantic);
      commitState(next, curves, commit, `局部调色:${key}`);
    },
    handleLocalFieldsReset(
      record: number,
      fields: Array<{ key: (typeof LOCAL_FIELD_KEYS)[number]; defaultValue: number }>,
      ltMask: number,
      ltSemantic: number,
      label: string,
    ) {
      setOverlaySuppressed(false);
      const { params, curves } = editorStore.getState();
      if (!params) return;
      let next = params;
      for (const { key, defaultValue } of fields) {
        next = writeRecordValue(next, record, key, defaultValue, ltMask, ltSemantic);
      }
      commitState(next, curves, true, label);
    },
    handleLocalHslChange(_record: number, ltHslBank: number[], commit: boolean) {
      setOverlaySuppressed(!commit);
      const { params, curves } = editorStore.getState();
      if (params) commitState({ ...params, ltHslBank }, curves, commit, '局部调色:HSL');
    },
    handleAdjustSubModeChange(mode: AdjustSubMode) {
      setOverlaySuppressed(false);
      editorActions.setAdjustSubMode(mode);
      const ui = editorStore.getState().customMaskUi;
      if (mode === 'full') {
        const next = { ...ui, overlay: false, armedTool: 'none' as const, layersViewOpen: false };
        edit({ ui: next, commit: false });
        if (!ui.overlay) refreshOverlay(next);
        return;
      }
      const s = editorStore.getState();
      if (s.params) editorActions.setParams(selectRecord(s.params, ui));
      if (selectActivePhoto(s) && !s.aiSummary && !s.aiBusy) void runAiRef.current?.();
    },
  }), [commitState, edit, refreshOverlay, run, runAiRef, setOverlaySuppressed]);

  return { ...preview, ...drawing, ...commands };
}
