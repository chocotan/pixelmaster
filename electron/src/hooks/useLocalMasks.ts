import { useCallback, useEffect } from 'react';
import type { RenderVersion } from '../../electron-src/renderProtocol';
import type { AdjustParams, AdjustSubMode, CurveBank, RenderFrame } from '../types/editor';
import { nativeClient } from '../services/nativeClient';
import { geometryChanged, warpParamsJson } from '../state/liveGpuPreview';
import {
  clearRecord,
  convertAiRecordToCustomSlot,
  createDefaultCustomMaskUiState,
  duplicateCustomSlot,
  emptySlot,
  ensureLocalCurveActive,
  LOCAL_FIELD_KEYS,
  resolveActiveLocalRecord,
  serializeCustomMaskDocumentForCrop,
  syncLegacyFieldsForRecord,
  EDITOR_OTHER_TARGETS,
  writeRecordValue,
  type CustomMaskComponent,
  type CustomMaskDocument,
  type CustomMaskGeometry,
  type CustomMaskOperation,
  type CustomMaskToolKind,
  type CustomMaskUiState,
  type OtherMaskTarget,
} from '../state/customMasks';
import { createInitialHistory, pushHistoryStep } from '../state/history';
import { updateActivePhotoWithSync } from '../state/photoSyncMutation';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../store/editorStore';

export type PersistMaskOptions =
  | boolean
  | {
      sync?: boolean;
      historyLabel?: string;
      mergeField?: string;
    };

export interface UseLocalMasksOptions {
  afterFrame: RenderFrame | null;
  compareMode: 'none' | 'before' | 'split';
  compareModeRef: React.MutableRefObject<'none' | 'before' | 'split'>;
  photoEpoch: React.MutableRefObject<number>;
  getOverlayVersion: () => RenderVersion;
  localCurvesRef: React.MutableRefObject<Record<string, CurveBank>>;
  customMaskUiRef: React.MutableRefObject<CustomMaskUiState>;
  hoverPreviewSeqRef: React.MutableRefObject<number>;
  runAiRef: React.MutableRefObject<(() => Promise<void>) | null>;
  setCustomMaskUi: (
    updater: CustomMaskUiState | ((prev: CustomMaskUiState) => CustomMaskUiState),
  ) => void;
  commitState: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    commit: boolean,
    field?: string,
  ) => void;
  scheduleRender: (
    nextParams: AdjustParams,
    nextCurves: CurveBank,
    mode: 'none' | 'before' | 'split',
    nextLocalCurves?: Record<string, CurveBank>,
    settled?: boolean,
  ) => void;
}

export function useLocalMasks({
  afterFrame,
  compareMode,
  compareModeRef,
  photoEpoch,
  getOverlayVersion,
  localCurvesRef,
  customMaskUiRef,
  hoverPreviewSeqRef,
  runAiRef,
  setCustomMaskUi,
  commitState,
  scheduleRender,
}: UseLocalMasksOptions) {
  const activePhoto = useEditorStore(selectActivePhoto);
  const activeIndex = useEditorStore((s) => s.activeIndex);
  const params = useEditorStore((s) => s.params);
  const curves = useEditorStore((s) => s.curves);
  const aiSummary = useEditorStore((s) => s.aiSummary);
  const aiBusy = useEditorStore((s) => s.aiBusy);
  const { setParams, setPhotos, setLocalCurves, setAdjustSubMode, setOverlayFrame, setErrorMsg } =
    editorActions;

  const commitLocalCurves = useCallback(
    (nextLocal: Record<string, CurveBank>, commit: boolean) => {
      setLocalCurves(nextLocal);
      localCurvesRef.current = nextLocal;
      if (activePhoto && params) {
        if (commit) {
          const s = editorStore.getState();
          setPhotos((prev) =>
            updateActivePhotoWithSync(
              prev,
              activeIndex,
              { localCurves: nextLocal },
              {
                autoSync: s.autoSync,
                syncScope: s.syncScope,
                syncGroups: s.syncGroups,
                selectedIndices: s.selectedPhotoIndices,
              },
              {
                requiredGroup: 'localMasks',
                groupsOverride: {
                  ...s.syncGroups,
                  color: false,
                  retouch: false,
                  geometry: false,
                  crop: false,
                  manual: false,
                  localMasks: true,
                },
              },
            ),
          );
          editorActions.setHistoryByPhoto((prev) => {
            const cur =
              prev[activePhoto.path] ??
              createInitialHistory(params, curves, s.customMaskUi, nextLocal);
            return {
              ...prev,
              [activePhoto.path]: pushHistoryStep(
                cur,
                {
                  label: '局部曲线',
                  field: 'localCurves',
                  params,
                  curves,
                  customMasks: structuredClone(s.customMaskUi),
                  localCurves: structuredClone(nextLocal),
                },
                true,
              ),
            };
          });
        }
        void scheduleRender(params, curves, compareMode, nextLocal, commit);
      }
    },
    [
      activePhoto,
      activeIndex,
      params,
      curves,
      compareMode,
      scheduleRender,
      setLocalCurves,
      localCurvesRef,
      setPhotos,
    ],
  );

  const persistPhotoMaskState = useCallback(
    (
      nextUi: CustomMaskUiState,
      nextParams?: AdjustParams,
      nextLocal?: Record<string, CurveBank>,
      persistOpts?: PersistMaskOptions,
    ) => {
      if (!activePhoto) return;
      const opts =
        typeof persistOpts === 'boolean'
          ? { sync: persistOpts, historyLabel: persistOpts ? '编辑蒙版' : undefined }
          : (persistOpts ?? {});
      const s = editorStore.getState();
      const targetParams = nextParams ?? s.params;
      const targetLocal = nextLocal ?? localCurvesRef.current;
      const patch = {
        customMasks: nextUi,
        ...(nextParams ? { params: nextParams } : {}),
        ...(nextLocal ? { localCurves: nextLocal } : {}),
      };
      if (opts.sync) {
        setPhotos((prev) =>
          updateActivePhotoWithSync(
            prev,
            activeIndex,
            patch,
            {
              autoSync: s.autoSync,
              syncScope: s.syncScope,
              syncGroups: s.syncGroups,
              selectedIndices: s.selectedPhotoIndices,
            },
            {
              requiredGroup: 'localMasks',
              groupsOverride: {
                ...s.syncGroups,
                color: false,
                retouch: false,
                geometry: false,
                crop: false,
                manual: false,
                localMasks: true,
              },
            },
          ),
        );
      } else {
        setPhotos((prev) =>
          prev.map((item, i) => (i === activeIndex ? { ...item, ...patch } : item)),
        );
      }
      if (opts.historyLabel && targetParams) {
        editorActions.setHistoryByPhoto((prev) => {
          const cur =
            prev[activePhoto.path] ??
            createInitialHistory(targetParams, s.curves, nextUi, targetLocal);
          return {
            ...prev,
            [activePhoto.path]: pushHistoryStep(
              cur,
              {
                label: opts.historyLabel!,
                field: opts.mergeField,
                params: targetParams,
                curves: s.curves,
                customMasks: structuredClone(nextUi),
                localCurves: structuredClone(targetLocal),
              },
              Boolean(opts.mergeField),
            ),
          };
        });
      }
    },
    [activePhoto, activeIndex, localCurvesRef, setPhotos],
  );

  const requestCustomOverlay = useCallback(
    async (doc: CustomMaskDocument, slot: number, overrideParams?: AdjustParams) => {
      const seq = ++hoverPreviewSeqRef.current;
      const state = editorStore.getState();
      const sourcePath = state.photos[state.activeIndex]?.path;
      const capturedParams = overrideParams ?? state.params;
      if (!capturedParams || !sourcePath) return;
      const version = { ...getOverlayVersion(), photoEpoch: photoEpoch.current };
      const isCurrent = () => {
        const current = editorStore.getState();
        const liveVersion = getOverlayVersion();
        return (
          seq === hoverPreviewSeqRef.current &&
          version.photoEpoch === photoEpoch.current &&
          version.geometryRevision === liveVersion.geometryRevision &&
          current.photos[current.activeIndex]?.path === sourcePath &&
          current.params !== null &&
          !geometryChanged(capturedParams, current.params)
        );
      };
      try {
        const { docJson } = serializeCustomMaskDocumentForCrop(doc, capturedParams.crop);
        const res = await nativeClient.getCustomMaskOverlay(
          docJson,
          slot,
          capturedParams,
          version,
          sourcePath,
        );
        if (isCurrent()) setOverlayFrame(res);
      } catch {
        if (isCurrent()) setOverlayFrame(null);
      }
    },
    [getOverlayVersion, photoEpoch, hoverPreviewSeqRef, setOverlayFrame],
  );

  const applyCustomDocAndRender = useCallback(
    async (
      doc: CustomMaskDocument,
      nextParams?: AdjustParams,
      nextLocal?: Record<string, CurveBank>,
      commit = true,
    ) => {
      const targetParams = nextParams ?? params;
      if (!activePhoto || !targetParams) return;
      const epoch = photoEpoch.current;
      const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(doc, targetParams.crop);
      try {
        await window.pixelmaster.applyCustomMasks(docJson, cropJson);
        if (epoch !== photoEpoch.current) return;
        void scheduleRender(
          targetParams,
          curves,
          compareModeRef.current,
          nextLocal ?? localCurvesRef.current,
          commit,
        );
        const ui = customMaskUiRef.current;
        if (
          ui.overlay &&
          ui.selectedSlot !== null &&
          (ui.areaScope === 'custom' || (ui.areaScope === 'other' && ui.otherTarget !== 'bg'))
        ) {
          void requestCustomOverlay(doc, ui.selectedSlot, targetParams);
        }
      } catch (err) {
        if (epoch === photoEpoch.current) setErrorMsg(String(err));
      }
    },
    [
      activePhoto,
      params,
      curves,
      scheduleRender,
      photoEpoch,
      compareModeRef,
      localCurvesRef,
      customMaskUiRef,
      requestCustomOverlay,
      setErrorMsg,
    ],
  );

  const requestOverlay = useCallback(
    async (mask: number, semantic: number) => {
      const seq = ++hoverPreviewSeqRef.current;
      const state = editorStore.getState();
      const sourcePath = state.photos[state.activeIndex]?.path;
      if (!state.params || !sourcePath) return;
      const capturedParams = state.params;
      const version = { ...getOverlayVersion(), photoEpoch: photoEpoch.current };
      const isCurrent = () => {
        const current = editorStore.getState();
        const liveVersion = getOverlayVersion();
        return seq === hoverPreviewSeqRef.current && version.photoEpoch === photoEpoch.current &&
          version.geometryRevision === liveVersion.geometryRevision &&
          current.photos[current.activeIndex]?.path === sourcePath && current.params !== null &&
          !geometryChanged(capturedParams, current.params);
      };
      try {
        const res = await nativeClient.getLocalOverlay(mask, semantic, capturedParams, version, sourcePath);
        if (isCurrent()) setOverlayFrame(res);
      } catch {
        if (isCurrent()) setOverlayFrame(null);
      }
    },
    [getOverlayVersion, photoEpoch, hoverPreviewSeqRef, setOverlayFrame],
  );

  const refreshOverlayForUi = useCallback(
    async (ui: CustomMaskUiState) => {
      if (ui.overlay && ui.areaScope === 'main') {
        await requestOverlay(ui.personSlot === 0 ? 0 : 1 + ui.personSlot, ui.semanticId);
      } else if (ui.overlay && ui.areaScope === 'other' && ui.otherTarget === 'bg') {
        await requestOverlay(1, 11);
      } else if (
        ui.overlay &&
        (ui.areaScope === 'custom' || (ui.areaScope === 'other' && ui.otherTarget !== 'bg')) &&
        ui.selectedSlot !== null
      ) {
        await requestCustomOverlay(ui.document, ui.selectedSlot);
      } else {
        hoverPreviewSeqRef.current += 1;
        setOverlayFrame(null);
      }
    },
    [requestOverlay, requestCustomOverlay, hoverPreviewSeqRef, setOverlayFrame],
  );

  const overlayGeometryKey = params ? warpParamsJson(params) : null;
  useEffect(() => {
    if (customMaskUiRef.current.overlay) void refreshOverlayForUi(customMaskUiRef.current);
  }, [overlayGeometryKey, aiSummary, activePhoto?.path, customMaskUiRef, refreshOverlayForUi]);

  const handlePreviewAiMaskOverlay = useCallback(
    (target: { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' } | null) => {
      if (!target || !activePhoto) {
        void refreshOverlayForUi(customMaskUiRef.current);
        return;
      }
      const maskZero = target.kind === 'bg' ? 1 : target.personSlot === 0 ? 0 : 1 + target.personSlot;
      void requestOverlay(maskZero, target.kind === 'bg' ? 11 : target.semanticId);
    },
    [activePhoto, requestOverlay, refreshOverlayForUi, customMaskUiRef],
  );

  const handlePreviewCustomMaskOverlay = useCallback(
    (slotIdx: number | null) => {
      if (slotIdx === null || !activePhoto || !customMaskUiRef.current.active[slotIdx]) {
        void refreshOverlayForUi(customMaskUiRef.current);
        return;
      }
      void requestCustomOverlay(customMaskUiRef.current.document, slotIdx);
    },
    [activePhoto, requestCustomOverlay, refreshOverlayForUi, customMaskUiRef],
  );

  const handleToggleMaskOverlay = useCallback(
    (show: boolean) => {
      hoverPreviewSeqRef.current += 1;
      const nextUi = { ...customMaskUiRef.current, overlay: show };
      setCustomMaskUi(nextUi);
      void refreshOverlayForUi(nextUi);
    },
    [refreshOverlayForUi, setCustomMaskUi, hoverPreviewSeqRef, customMaskUiRef],
  );

  const handleUpdateCustomMaskUi = useCallback(
    (
      updater: (prev: CustomMaskUiState) => CustomMaskUiState,
      applyToEngine = false,
      persistOpts?: PersistMaskOptions,
    ) => {
      const nextUi = updater(customMaskUiRef.current);
      setCustomMaskUi(nextUi);
      const persist = persistOpts !== undefined ? persistOpts : applyToEngine;
      persistPhotoMaskState(nextUi, undefined, undefined, persist);
      if (applyToEngine) {
        void applyCustomDocAndRender(nextUi.document, undefined, undefined, persist !== false);
      }
      if (nextUi.overlay) {
        void refreshOverlayForUi(nextUi);
      } else {
        setOverlayFrame(null);
      }
    },
    [
      applyCustomDocAndRender,
      persistPhotoMaskState,
      refreshOverlayForUi,
      setCustomMaskUi,
      customMaskUiRef,
      setOverlayFrame,
    ],
  );

  const handleSelectAiScope = useCallback(
    (personSlot: number, semanticId: number) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      const draftUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'main',
        personSlot,
        semanticId,
        armedTool: 'none',
      };
      const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(draftUi);
      const nextAdded =
        record !== null && !prev.addedAiRecords.includes(record)
          ? [...prev.addedAiRecords, record]
          : prev.addedAiRecords;
      const nextUi: CustomMaskUiState = {
        ...draftUi,
        addedAiRecords: nextAdded,
      };
      setCustomMaskUi(nextUi);
      const nextParams = syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic);
      setParams(nextParams);
      persistPhotoMaskState(
        nextUi,
        nextParams,
        undefined,
        record !== null && !prev.addedAiRecords.includes(record)
          ? { sync: true, historyLabel: '添加 AI 蒙版' }
          : undefined,
      );
      void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
      if (nextUi.overlay) void refreshOverlayForUi(nextUi);
    },
    [
      params,
      curves,
      scheduleRender,
      persistPhotoMaskState,
      refreshOverlayForUi,
      setCustomMaskUi,
      customMaskUiRef,
      setParams,
      compareModeRef,
      localCurvesRef,
    ],
  );

  const handleSelectOtherTarget = useCallback(
    (target: OtherMaskTarget) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      if (target === 'bg') {
        const nextAdded = prev.addedAiRecords.includes(17)
          ? prev.addedAiRecords
          : [...prev.addedAiRecords, 17];
        const nextUi: CustomMaskUiState = {
          ...prev,
          areaScope: 'other',
          otherTarget: 'bg',
          addedAiRecords: nextAdded,
          armedTool: 'none',
        };
        setCustomMaskUi(nextUi);
        const nextParams = syncLegacyFieldsForRecord(params, 17, 2, 0);
        setParams(nextParams);
        persistPhotoMaskState(
          nextUi,
          nextParams,
          undefined,
          !prev.addedAiRecords.includes(17)
            ? { sync: true, historyLabel: '添加背景蒙版' }
            : undefined,
        );
        void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
        if (nextUi.overlay) void refreshOverlayForUi(nextUi);
        return;
      }

      const targetDef = EDITOR_OTHER_TARGETS.find((t) => t.id === target);
      const targetLabel = targetDef?.label ?? '亮度区域';
      const lower = targetDef?.lower ?? 0;
      const upper = targetDef?.upper ?? 0.35;

      const existingIdx = prev.active.findIndex((isActive, idx) => isActive && prev.names[idx] === targetLabel);
      const freeIdx = prev.active.findIndex((a) => !a);
      if (existingIdx < 0 && freeIdx < 0) {
        setErrorMsg('最多支持 8 个自定义蒙版图层');
        return;
      }
      const slotIdx: number = existingIdx >= 0 ? existingIdx : freeIdx;

      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      if (existingIdx < 0) {
        nextSlots[slotIdx] = {
          ...emptySlot(),
          components: [
            {
              operation: 'add',
              geometry: {
                kind: 'luminance-range',
                lower,
                upper,
                feather: 0.35,
                density: 1.0,
              },
            },
          ],
        };
      }
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[slotIdx] = true;
      const nextNames = [...prev.names] as CustomMaskUiState['names'];
      nextNames[slotIdx] = targetLabel;

      const nextUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'other',
        otherTarget: target,
        selectedSlot: slotIdx,
        active: nextActive,
        names: nextNames,
        armedTool: 'none',
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      const record = 102 + slotIdx;
      const nextParams = syncLegacyFieldsForRecord(params, record, 7 + slotIdx, 0);
      setParams(nextParams);
      persistPhotoMaskState(nextUi, nextParams, undefined, {
        sync: existingIdx < 0,
        historyLabel: existingIdx < 0 ? `新建${targetLabel}蒙版` : undefined,
      });
      if (existingIdx < 0) {
        void applyCustomDocAndRender(nextUi.document, nextParams, undefined, true);
      } else {
        void scheduleRender(nextParams, curves, compareModeRef.current, localCurvesRef.current, true);
      }
      if (nextUi.overlay) void refreshOverlayForUi(nextUi);
    },
    [
      params,
      curves,
      scheduleRender,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      refreshOverlayForUi,
      setCustomMaskUi,
      customMaskUiRef,
      setErrorMsg,
      setParams,
      compareModeRef,
      localCurvesRef,
    ],
  );

  const handleCreateCustomSlot = useCallback(
    (initialTool: CustomMaskToolKind) => {
      if (!params) return;
      const prev = customMaskUiRef.current;
      const freeIdx = prev.active.findIndex((a) => !a);
      if (freeIdx < 0) {
        setErrorMsg('最多支持 8 个自定义蒙版图层');
        return;
      }
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[freeIdx] = emptySlot();
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[freeIdx] = true;
      const nextNames = [...prev.names] as CustomMaskUiState['names'];
      nextNames[freeIdx] = `蒙版 ${freeIdx + 1}`;

      const nextUi: CustomMaskUiState = {
        ...prev,
        areaScope: 'custom',
        selectedSlot: freeIdx,
        active: nextActive,
        names: nextNames,
        armedTool: initialTool,
        layersViewOpen: false,
        document: { version: 1, slots: nextSlots },
      };
      const record = 102 + freeIdx;
      const clearedParams = clearRecord(params, record);
      const syncedParams = syncLegacyFieldsForRecord(clearedParams, record, 7 + freeIdx, 0);
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(record)];
      setCustomMaskUi(nextUi);
      setParams(syncedParams);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, syncedParams, nextLocal, {
        sync: true,
        historyLabel: `新建${nextNames[freeIdx]}`,
      });
      void applyCustomDocAndRender(nextUi.document, syncedParams, nextLocal, true);
    },
    [
      params,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      setCustomMaskUi,
      customMaskUiRef,
      setErrorMsg,
      localCurvesRef,
      setParams,
      setLocalCurves,
    ],
  );

  const handleDeleteCustomSlot = useCallback(
    (slotIdx: number) => {
      if (!params || slotIdx < 0 || slotIdx >= 8) return;
      const prev = customMaskUiRef.current;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[slotIdx] = emptySlot();
      const nextActive = [...prev.active] as CustomMaskUiState['active'];
      nextActive[slotIdx] = false;
      const fallbackIdx = nextActive.findIndex((a) => a);
      const nextSelected =
        prev.selectedSlot === slotIdx ? (fallbackIdx >= 0 ? fallbackIdx : null) : prev.selectedSlot;

      const nextUi: CustomMaskUiState = {
        ...prev,
        selectedSlot: nextSelected,
        active: nextActive,
        armedTool: 'none',
        document: { version: 1, slots: nextSlots },
      };
      const deletedRecord = 102 + slotIdx;
      const cleared = clearRecord(params, deletedRecord);
      const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(nextUi);
      const synced = syncLegacyFieldsForRecord(cleared, record, ltMask, ltSemantic);
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(deletedRecord)];

      setCustomMaskUi(nextUi);
      setParams(synced);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, synced, nextLocal, {
        sync: true,
        historyLabel: `删除${prev.names[slotIdx]}`,
      });
      void applyCustomDocAndRender(nextUi.document, synced, nextLocal, true);
    },
    [
      params,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      setCustomMaskUi,
      customMaskUiRef,
      localCurvesRef,
      setParams,
      setLocalCurves,
    ],
  );

  const handleDeleteCustomComponent = useCallback(
    (slotIdx: number, compIdx: number) => {
      const prev = customMaskUiRef.current;
      if (slotIdx < 0 || slotIdx >= 8) return;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      const slot = nextSlots[slotIdx];
      nextSlots[slotIdx] = {
        ...slot,
        components: slot.components.filter((_, idx) => idx !== compIdx),
      };
      const nextUi: CustomMaskUiState = {
        ...prev,
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi, undefined, undefined, {
        sync: true,
        historyLabel: '移除蒙版组件',
      });
      void applyCustomDocAndRender(nextUi.document, undefined, undefined, true);
    },
    [applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi, customMaskUiRef],
  );

  const appendGeometriesToSlot = useCallback(
    (
      slotIdx: number,
      geometries: CustomMaskGeometry[],
      disarmTool = false,
      operationOverride?: CustomMaskOperation,
      extraUiPatch?: Partial<CustomMaskUiState>,
      historyLabel = '绘制自定义蒙版',
    ) => {
      const prev = customMaskUiRef.current;
      if (slotIdx < 0 || slotIdx >= 8 || !prev.active[slotIdx] || geometries.length === 0) return;
      const op = operationOverride ?? prev.operation;
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[slotIdx] = {
        ...nextSlots[slotIdx],
        components: [
          ...nextSlots[slotIdx].components,
          ...geometries.map((geometry) => ({ operation: op, geometry })),
        ],
      };
      const nextUi: CustomMaskUiState = {
        ...prev,
        ...extraUiPatch,
        ...(disarmTool ? { armedTool: 'none' } : {}),
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi, undefined, undefined, {
        sync: true,
        historyLabel,
      });
      void applyCustomDocAndRender(nextUi.document, undefined, undefined, true);
    },
    [applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi, customMaskUiRef],
  );

  const handleCommitCanvasMaskGeometries = useCallback(
    (geometries: CustomMaskGeometry[], operationOverride?: CustomMaskOperation) => {
      const slotIdx = customMaskUiRef.current.selectedSlot;
      if (slotIdx === null || geometries.length === 0) return;
      appendGeometriesToSlot(slotIdx, geometries, false, operationOverride);
    },
    [appendGeometriesToSlot, customMaskUiRef],
  );

  const handleCommitCanvasMaskGeometry = useCallback(
    (geometry: CustomMaskGeometry, operationOverride?: CustomMaskOperation) => {
      handleCommitCanvasMaskGeometries([geometry], operationOverride);
    },
    [handleCommitCanvasMaskGeometries],
  );

  const handleCommitDirectGeometry = useCallback(
    (slotIdx: number, geometry: CustomMaskGeometry) => {
      appendGeometriesToSlot(slotIdx, [geometry], false);
    },
    [appendGeometriesToSlot],
  );

  const handleUpdateCustomComponent = useCallback(
    (
      slotIdx: number,
      compIdx: number,
      updater: (comp: CustomMaskComponent) => CustomMaskComponent,
      commit = true,
    ) => {
      const prev = customMaskUiRef.current;
      if (slotIdx < 0 || slotIdx >= 8 || !prev.active[slotIdx]) return;
      const slot = prev.document.slots[slotIdx];
      if (!slot || compIdx < 0 || compIdx >= slot.components.length) return;
      const nextComponents = slot.components.map((c, idx) => (idx === compIdx ? updater(c) : c));
      const nextSlots = [...prev.document.slots] as CustomMaskDocument['slots'];
      nextSlots[slotIdx] = { ...slot, components: nextComponents };
      const nextUi: CustomMaskUiState = {
        ...prev,
        document: { version: 1, slots: nextSlots },
      };
      setCustomMaskUi(nextUi);
      if (commit) {
        persistPhotoMaskState(nextUi, undefined, undefined, {
          sync: true,
          historyLabel: '调整蒙版区域',
          mergeField: 'customMaskComponent',
        });
      }
      void applyCustomDocAndRender(nextUi.document, undefined, undefined, commit);
    },
    [applyCustomDocAndRender, persistPhotoMaskState, setCustomMaskUi, customMaskUiRef],
  );

  const handleDuplicateCustomSlot = useCallback(
    (slotIdx: number, invertCopy = false) => {
      if (!params) return;
      const res = duplicateCustomSlot(
        customMaskUiRef.current,
        params,
        localCurvesRef.current,
        slotIdx,
        invertCopy,
      );
      if (!res) {
        setErrorMsg('最多支持 8 个自定义蒙版图层');
        return;
      }
      setCustomMaskUi(res.ui);
      setParams(res.params);
      localCurvesRef.current = res.localCurves;
      setLocalCurves(res.localCurves);
      persistPhotoMaskState(res.ui, res.params, res.localCurves, {
        sync: true,
        historyLabel: invertCopy ? '复制并反转蒙版' : '复制蒙版图层',
      });
      void applyCustomDocAndRender(res.ui.document, res.params, res.localCurves, true);
    },
    [
      params,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      setCustomMaskUi,
      customMaskUiRef,
      localCurvesRef,
      setParams,
      setLocalCurves,
      setErrorMsg,
    ],
  );

  const handleConvertAiToCustom = useCallback(
    (aiRecord: number) => {
      if (!params) return;
      const res = convertAiRecordToCustomSlot(
        customMaskUiRef.current,
        params,
        localCurvesRef.current,
        aiRecord,
      );
      if (!res) {
        setErrorMsg('最多支持 8 个自定义蒙版图层');
        return;
      }
      setCustomMaskUi(res.ui);
      setParams(res.params);
      localCurvesRef.current = res.localCurves;
      setLocalCurves(res.localCurves);
      persistPhotoMaskState(res.ui, res.params, res.localCurves, {
        sync: true,
        historyLabel: '转为自定义蒙版',
      });
      void applyCustomDocAndRender(res.ui.document, res.params, res.localCurves, true);
    },
    [
      params,
      persistPhotoMaskState,
      applyCustomDocAndRender,
      setCustomMaskUi,
      customMaskUiRef,
      localCurvesRef,
      setParams,
      setLocalCurves,
      setErrorMsg,
    ],
  );

  const handleRenameCustomSlot = useCallback(
    (slotIdx: number, rawName: string) => {
      if (slotIdx < 0 || slotIdx >= 8) return;
      const prev = customMaskUiRef.current;
      if (!prev.active[slotIdx]) return;
      const trimmed = rawName.trim() || `蒙版 ${slotIdx + 1}`;
      if (trimmed === prev.names[slotIdx]) return;
      const nextNames = [...prev.names] as CustomMaskUiState['names'];
      nextNames[slotIdx] = trimmed;
      const nextUi: CustomMaskUiState = { ...prev, names: nextNames };
      setCustomMaskUi(nextUi);
      persistPhotoMaskState(nextUi, undefined, undefined, {
        sync: true,
        historyLabel: '重命名蒙版',
      });
    },
    [persistPhotoMaskState, setCustomMaskUi, customMaskUiRef],
  );

  const handleMaskColorPick = useCallback(
    async (nx: number, ny: number) => {
      const initUi = customMaskUiRef.current;
      const targetParams = editorStore.getState().params ?? params;
      if (initUi.selectedSlot === null || !targetParams) return;
      const epoch = photoEpoch.current;
      let sample: [number, number, number, number] | null = null;
      try {
        sample = await nativeClient.pickCustomMaskSample(nx, ny, targetParams);
      } catch {
        sample = null;
      }
      if (epoch !== photoEpoch.current) return;
      const ui = customMaskUiRef.current;
      if (ui.selectedSlot === null) return;
      let rgb: [number, number, number] = [0.5, 0.5, 0.5];
      if (sample) {
        rgb = [sample[0], sample[1], sample[2]];
      } else if (afterFrame && afterFrame.width > 0 && afterFrame.height > 0) {
        const px = Math.max(0, Math.min(afterFrame.width - 1, Math.round(nx * (afterFrame.width - 1))));
        const py = Math.max(0, Math.min(afterFrame.height - 1, Math.round(ny * (afterFrame.height - 1))));
        const off = (py * afterFrame.width + px) * 4;
        const srgbToLin = (b: number) => Math.pow(Math.max(0, Math.min(255, b)) / 255, 2.2);
        rgb = [
          srgbToLin(afterFrame.rgba[off]),
          srgbToLin(afterFrame.rgba[off + 1]),
          srgbToLin(afterFrame.rgba[off + 2]),
        ];
      }
      if (ui.armedTool === 'luminance-range') {
        const luma = sample
          ? sample[3]
          : Math.max(0, Math.min(1, 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]));
        const span = Math.max(0.08, ui.lumUpper - ui.lumLower || 0.25);
        const lower = Math.max(0, Math.min(0.95, luma - span * 0.5));
        const upper = Math.min(1, Math.max(lower + 0.04, luma + span * 0.5));
        appendGeometriesToSlot(
          ui.selectedSlot,
          [
            {
              kind: 'luminance-range',
              lower,
              upper,
              feather: ui.feather,
              density: ui.density,
            },
          ],
          false,
          undefined,
          { lumLower: lower, lumUpper: upper, pickedRgb: rgb },
          '吸取亮度范围',
        );
        return;
      }
      appendGeometriesToSlot(
        ui.selectedSlot,
        [
          {
            kind: 'color-range',
            colorSpace: 'linear-srgb',
            rgb,
            tolerance: ui.colorTolerance,
            feather: ui.feather,
            density: ui.density,
          },
        ],
        false,
        undefined,
        { pickedRgb: rgb },
        '吸取颜色范围',
      );
    },
    [afterFrame, appendGeometriesToSlot, customMaskUiRef, params, photoEpoch],
  );

  const handleLocalFieldChange = useCallback(
    (
      record: number,
      key: (typeof LOCAL_FIELD_KEYS)[number],
      val: number,
      commit: boolean,
      ltMask: number,
      ltSemantic: number,
    ) => {
      if (!params) return;
      const nextParams = writeRecordValue(params, record, key, val, ltMask, ltSemantic);
      commitState(nextParams, curves, commit, `局部调色:${key}`);
    },
    [params, curves, commitState],
  );

  const handleLocalHslChange = useCallback(
    (_record: number, nextBank: number[], commit: boolean) => {
      if (!params) return;
      commitState({ ...params, ltHslBank: nextBank }, curves, commit, '局部调色:HSL');
    },
    [params, curves, commitState],
  );

  const handleResetLocalRecord = useCallback(
    (record: number) => {
      if (!params) return;
      const cleared = clearRecord(params, record);
      const prevUi = customMaskUiRef.current;
      const nextUi: CustomMaskUiState = {
        ...prevUi,
        addedAiRecords: prevUi.addedAiRecords.filter((r) => r !== record),
      };
      setCustomMaskUi(nextUi);
      const { record: activeRec, ltMask, ltSemantic } = resolveActiveLocalRecord(nextUi);
      const nextParams =
        activeRec === record
          ? syncLegacyFieldsForRecord(cleared, activeRec, ltMask, ltSemantic)
          : cleared;
      const nextLocal = { ...localCurvesRef.current };
      delete nextLocal[String(record)];
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      persistPhotoMaskState(nextUi, nextParams, nextLocal);
      commitState(nextParams, curves, true, '重置局部蒙版');
    },
    [
      params,
      curves,
      commitState,
      persistPhotoMaskState,
      setCustomMaskUi,
      customMaskUiRef,
      localCurvesRef,
      setLocalCurves,
    ],
  );

  const handleDeleteAllMasks = useCallback(() => {
    if (!params) return;
    let cleared = { ...params };
    for (let r = 0; r < 110; r += 1) {
      cleared = clearRecord(cleared, r);
    }
    const zeroLegacy: Partial<AdjustParams> = { ltMask: 0, ltSemantic: 0 };
    for (const key of LOCAL_FIELD_KEYS) zeroLegacy[key] = 0;
    const nextParams: AdjustParams = { ...cleared, ...zeroLegacy };
    const prevUi = customMaskUiRef.current;
    const nextUi: CustomMaskUiState = {
      ...createDefaultCustomMaskUiState(),
      areaScope: prevUi.areaScope,
    };
    setCustomMaskUi(nextUi);
    localCurvesRef.current = {};
    setLocalCurves({});
    setOverlayFrame(null);
    setParams(nextParams);
    persistPhotoMaskState(nextUi, nextParams, {}, { sync: true, historyLabel: '清空所有蒙版' });
    void applyCustomDocAndRender(nextUi.document, nextParams, {}, true);
  }, [
    params,
    applyCustomDocAndRender,
    persistPhotoMaskState,
    setCustomMaskUi,
    customMaskUiRef,
    localCurvesRef,
    setLocalCurves,
    setOverlayFrame,
    setParams,
  ]);

  const handleLocalCurveRecordChange = useCallback(
    (record: number, nextBank: CurveBank, commit: boolean) => {
      if (!params) return;
      const nextLocal = { ...localCurvesRef.current, [String(record)]: nextBank };
      const curveActive = ensureLocalCurveActive(params.ltCurveActive ?? []);
      curveActive[record] = 1;
      const nextParams = { ...params, ltCurveActive: curveActive };
      setParams(nextParams);
      localCurvesRef.current = nextLocal;
      setLocalCurves(nextLocal);
      if (commit) {
        persistPhotoMaskState(customMaskUiRef.current, nextParams, nextLocal, {
          sync: true,
          historyLabel: '局部曲线',
          mergeField: 'localCurves',
        });
      }
      void scheduleRender(nextParams, curves, compareModeRef.current, nextLocal, commit);
    },
    [
      params,
      curves,
      scheduleRender,
      persistPhotoMaskState,
      localCurvesRef,
      setParams,
      setLocalCurves,
      customMaskUiRef,
      compareModeRef,
    ],
  );

  const handleAdjustSubModeChange = useCallback(
    (nextMode: AdjustSubMode) => {
      setAdjustSubMode(nextMode);
      if (nextMode === 'full') {
        const nextUi = {
          ...customMaskUiRef.current,
          overlay: false,
          armedTool: 'none' as const,
          layersViewOpen: false,
        };
        setCustomMaskUi(nextUi);
        setOverlayFrame(null);
        return;
      }
      if (params) {
        const { record, ltMask, ltSemantic } = resolveActiveLocalRecord(customMaskUiRef.current);
        const synced = syncLegacyFieldsForRecord(params, record, ltMask, ltSemantic);
        setParams(synced);
      }
      if (activePhoto && !aiSummary && !aiBusy) {
        void runAiRef.current?.();
      }
    },
    [
      activePhoto,
      aiSummary,
      aiBusy,
      params,
      setAdjustSubMode,
      setCustomMaskUi,
      setOverlayFrame,
      setParams,
      customMaskUiRef,
      runAiRef,
    ],
  );

  return {
    commitLocalCurves,
    handlePreviewAiMaskOverlay,
    handlePreviewCustomMaskOverlay,
    handleToggleMaskOverlay,
    handleUpdateCustomMaskUi,
    handleSelectAiScope,
    handleSelectOtherTarget,
    handleCreateCustomSlot,
    handleDeleteCustomSlot,
    handleDeleteCustomComponent,
    handleUpdateCustomComponent,
    handleDuplicateCustomSlot,
    handleConvertAiToCustom,
    handleRenameCustomSlot,
    handleCommitCanvasMaskGeometry,
    handleCommitCanvasMaskGeometries,
    handleCommitDirectGeometry,
    handleMaskColorPick,
    handleLocalFieldChange,
    handleLocalHslChange,
    handleResetLocalRecord,
    handleDeleteAllMasks,
    handleLocalCurveRecordChange,
    handleAdjustSubModeChange,
  };
}
