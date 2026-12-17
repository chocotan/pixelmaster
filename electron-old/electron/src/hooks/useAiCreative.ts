import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AiCreativeRuntimeState,
  AiCreativeSubMode,
  PasserbyCandidate,
} from '../types/editor';
import type { EditorUiState } from '../state/editorUiState';

export function createEmptyAiCreativeState(): AiCreativeRuntimeState {
  return {
    busy: false,
    hint: null,
    overlayDataUrl: null,
    hasMask: false,
    objectBox: null,
    objectPoints: [],
    objectIou: null,
    passerbyScanned: false,
    passerbyApplied: false,
    passerbyCandidates: [],
    selectedPasserbyIds: [],
  };
}

interface UseAiCreativeOptions {
  activePhotoPath: string | null;
  editorUi: EditorUiState;
  updateEditorUi: (patch: Partial<EditorUiState>) => void;
  runAiRemoveCmd: (cmd: Record<string, unknown>) => Promise<Record<string, unknown> | null>;
}

export function useAiCreative({
  activePhotoPath,
  editorUi,
  updateEditorUi,
  runAiRemoveCmd,
}: UseAiCreativeOptions) {
  const [aiCreativeState, setAiCreativeState] = useState<AiCreativeRuntimeState>(
    createEmptyAiCreativeState,
  );
  const stateRef = useRef(aiCreativeState);
  stateRef.current = aiCreativeState;
  const uiRef = useRef(editorUi);
  uiRef.current = editorUi;
  const reqSeqRef = useRef(0);

  useEffect(() => {
    reqSeqRef.current += 1;
    setAiCreativeState(createEmptyAiCreativeState());
    updateEditorUi({ aiPasserbyEditMask: false, aiPasserbyEraseBack: false });
  }, [activePhotoPath, updateEditorUi]);

  const currentSubjectProtect = () =>
    uiRef.current.aiSubjectProtectEnabled
      ? uiRef.current.aiSubjectProtectScope === 'subjectRelated'
        ? 'subject_related'
        : 'subject'
      : 'none';

  const clearSelection = useCallback(() => {
    reqSeqRef.current += 1;
    setAiCreativeState((prev) => ({
      ...createEmptyAiCreativeState(),
      passerbyScanned: prev.passerbyScanned,
      passerbyApplied: prev.passerbyApplied,
    }));
    updateEditorUi({ aiPasserbyEditMask: false, aiPasserbyEraseBack: false });
    void runAiRemoveCmd({ action: 'clearSelection' });
  }, [runAiRemoveCmd, updateEditorUi]);

  const refreshMaskPreview = useCallback(
    async (overrides?: {
      dilatePx?: number;
      subjectProtect?: string;
      outerEdgeOptimize?: boolean;
    }) => {
      const ui = uiRef.current;
      const st = stateRef.current;
      const target = ui.aiCreativeMode;
      const hasAnything =
        target === 'object'
          ? st.hasMask || st.overlayDataUrl !== null || ui.aiSubjectProtectEnabled
          : st.hasMask || st.passerbyCandidates.length > 0;
      if (!hasAnything) return;
      const seq = reqSeqRef.current;
      const res = await runAiRemoveCmd({
        action: 'previewMask',
        target,
        candidateIds: st.selectedPasserbyIds,
        dilatePx:
          overrides?.dilatePx ??
          (target === 'object' ? ui.aiObjectDilatePx : ui.aiPasserbyDilatePx),
        subjectProtect: overrides?.subjectProtect ?? currentSubjectProtect(),
        outerEdgeOptimize: overrides?.outerEdgeOptimize ?? ui.aiSubjectOuterEdgeOpt,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
          hasMask: typeof res.hasMask === 'boolean' ? res.hasMask : prev.hasMask,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  // Live WYSIWYG overlay refresh when dilation or subject-protection controls change
  useEffect(() => {
    if (
      aiCreativeState.hasMask ||
      (editorUi.aiCreativeMode === 'object' && editorUi.aiSubjectProtectEnabled)
    ) {
      const timer = window.setTimeout(() => {
        void refreshMaskPreview();
      }, 60);
      return () => window.clearTimeout(timer);
    }
  }, [
    editorUi.aiCreativeMode,
    editorUi.aiObjectDilatePx,
    editorUi.aiPasserbyDilatePx,
    editorUi.aiSubjectProtectEnabled,
    editorUi.aiSubjectProtectScope,
    editorUi.aiSubjectOuterEdgeOpt,
    aiCreativeState.hasMask,
    refreshMaskPreview,
  ]);

  const detectPassersby = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    updateEditorUi({ aiPasserbyEditMask: false, aiPasserbyEraseBack: false });
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: '正在识别前景主角与背景路人 (Depth + SAM 2)...',
    }));
    try {
      const res = await runAiRemoveCmd({ action: 'detectPassersby' });
      if (seq !== reqSeqRef.current) return;
      if (!res) {
        setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
        return;
      }
      const cands = (Array.isArray(res.candidates) ? res.candidates : []) as PasserbyCandidate[];
      const initSelected = cands.filter((c) => c.isPasserby).map((c) => c.id);
      const overlayDataUrl = typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null;
      const hint =
        cands.length === 0
          ? '未自动检测到路人，可点击「编辑选区」手动涂抹待祛除区域'
          : initSelected.length === 0
            ? `检测到 ${cands.length} 位人物（均保护为主角），可点击人物切换或点「编辑选区」涂抹`
            : `已自动标记 ${initSelected.length} 位背景路人（红框），保护 ${cands.length - initSelected.length} 位主角（绿框）`;
      setAiCreativeState({
        busy: false,
        hint,
        overlayDataUrl,
        hasMask: initSelected.length > 0,
        objectBox: null,
        objectPoints: [],
        objectIou: null,
        passerbyScanned: true,
        passerbyApplied: false,
        passerbyCandidates: cands,
        selectedPasserbyIds: initSelected,
      });
    } finally {
      if (seq === reqSeqRef.current) {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    }
  }, [runAiRemoveCmd, updateEditorUi]);

  const selectMode = useCallback(
    (mode: AiCreativeSubMode) => {
      reqSeqRef.current += 1;
      updateEditorUi({
        aiCreativeMode: mode,
        aiPasserbyEditMask: false,
        aiPasserbyEraseBack: false,
      });
      setAiCreativeState(createEmptyAiCreativeState());
      void runAiRemoveCmd({ action: 'clearSelection' });
    },
    [updateEditorUi, runAiRemoveCmd],
  );

  const addObjectPoint = useCallback(
    async (nx: number, ny: number, positive: boolean) => {
      const seq = ++reqSeqRef.current;
      const nextPts = [...stateRef.current.objectPoints, { x: nx, y: ny, positive }];
      // Preserve prior bounding box so +/- refinement points refine inside the box instead of losing it!
      const preservedBox = stateRef.current.objectBox;
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectPoints: nextPts,
        hint: positive ? '正在吸附杂物边缘...' : '正在排除点击区域...',
      }));
      try {
        const res = await runAiRemoveCmd({
          action: 'segmentObject',
          points: nextPts,
          box: preservedBox,
          dilatePx: uiRef.current.aiObjectDilatePx,
          subjectProtect: currentSubjectProtect(),
          outerEdgeOptimize: uiRef.current.aiSubjectOuterEdgeOpt,
        });
        if (seq !== reqSeqRef.current) return;
        if (res) {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
            hasMask: Boolean(res.hasMask ?? res.overlayDataUrl),
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: positive
              ? '已吸附目标边缘；可继续左键加选、右键排除，或切换到画笔精修'
              : '已排除误选区域；点击「开始消除」执行无痕擦除',
          }));
        } else {
          setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
        }
      } finally {
        if (seq === reqSeqRef.current) {
          setAiCreativeState((prev) => ({ ...prev, busy: false }));
        }
      }
    },
    [runAiRemoveCmd],
  );

  const selectObjectBox = useCallback(
    async (box: [number, number, number, number]) => {
      const seq = ++reqSeqRef.current;
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectBox: box,
        objectPoints: [],
        hint: '正在框选识别目标物体...',
      }));
      try {
        const res = await runAiRemoveCmd({
          action: 'segmentObject',
          points: [],
          box,
          dilatePx: uiRef.current.aiObjectDilatePx,
          subjectProtect: currentSubjectProtect(),
          outerEdgeOptimize: uiRef.current.aiSubjectOuterEdgeOpt,
        });
        if (seq !== reqSeqRef.current) return;
        if (res) {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
            hasMask: Boolean(res.hasMask ?? res.overlayDataUrl),
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: '已框选吸附目标边缘；可左/右键微调选区，或点击「开始消除」',
          }));
        } else {
          setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
        }
      } finally {
        if (seq === reqSeqRef.current) {
          setAiCreativeState((prev) => ({ ...prev, busy: false }));
        }
      }
    },
    [runAiRemoveCmd],
  );

  const eraseObject = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    const ui = uiRef.current;
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint:
        ui.aiEraseEngine === 'fast'
          ? '正在极速修补涂抹区域...'
          : '正在使用深度 AI 引擎无痕重建背景...',
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'eraseObject',
        dilatePx: ui.aiObjectDilatePx,
        featherPx: ui.aiObjectFeatherPx,
        engine: ui.aiEraseEngine,
        subjectProtect: currentSubjectProtect(),
        outerEdgeOptimize: ui.aiSubjectOuterEdgeOpt,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          hint: '已无痕消除杂物（支持撤销或继续涂抹/点选）',
        });
      } else {
        setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
      }
    } finally {
      if (seq === reqSeqRef.current) {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    }
  }, [runAiRemoveCmd]);

  const brushMaskStroke = useCallback(
    async (points: Array<[number, number]>, add: boolean) => {
      if (points.length === 0) return;
      const seq = reqSeqRef.current;
      const ui = uiRef.current;
      const target = ui.aiCreativeMode;
      const sizePx = target === 'object' ? ui.aiBrushSize : ui.aiPasserbyBrushSize;
      const radiusNorm = Math.max(0.005, Math.min(0.22, sizePx / 1000));
      const res = await runAiRemoveCmd({
        action: 'brushMaskStroke',
        target,
        points,
        radius: radiusNorm,
        add,
        candidateIds: stateRef.current.selectedPasserbyIds,
        dilatePx: target === 'object' ? ui.aiObjectDilatePx : ui.aiPasserbyDilatePx,
        subjectProtect: currentSubjectProtect(),
        outerEdgeOptimize: ui.aiSubjectOuterEdgeOpt,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        const hasMask = Boolean(res.hasMask);
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
          hasMask,
          hint: hasMask
            ? target === 'object'
              ? ui.aiAutoEraseAfterStroke && add
                ? '正在自动消除涂抹区域...'
                : '选区已更新，可继续涂抹或点击「开始消除」'
              : '路人选区已更新，完成后点击「开始祛除」'
            : '当前选区为空',
        }));
        if (target === 'object' && add && hasMask && ui.aiAutoEraseAfterStroke) {
          await eraseObject();
        }
      }
    },
    [runAiRemoveCmd, eraseObject],
  );

  const invertMask = useCallback(async () => {
    const seq = reqSeqRef.current;
    const ui = uiRef.current;
    const target = ui.aiCreativeMode;
    const res = await runAiRemoveCmd({
      action: 'invertMask',
      target,
      candidateIds: stateRef.current.selectedPasserbyIds,
      dilatePx: target === 'object' ? ui.aiObjectDilatePx : ui.aiPasserbyDilatePx,
      subjectProtect: currentSubjectProtect(),
      outerEdgeOptimize: ui.aiSubjectOuterEdgeOpt,
    });
    if (seq !== reqSeqRef.current) return;
    if (res) {
      setAiCreativeState((prev) => ({
        ...prev,
        overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
        hasMask: Boolean(res.hasMask),
        hint: '已反选当前蒙版区域',
      }));
    }
  }, [runAiRemoveCmd]);

  const clearTargetMask = useCallback(async () => {
    const seq = ++reqSeqRef.current;
    const target = uiRef.current.aiCreativeMode;
    await runAiRemoveCmd({ action: 'clearMask', target });
    if (seq !== reqSeqRef.current) return;
    if (target === 'object') {
      setAiCreativeState((prev) => ({
        ...prev,
        overlayDataUrl: null,
        hasMask: false,
        objectBox: null,
        objectPoints: [],
        objectIou: null,
        hint: '已清空选区',
      }));
    } else {
      setAiCreativeState((prev) => ({
        ...prev,
        selectedPasserbyIds: [],
        overlayDataUrl: null,
        hasMask: false,
        hint: '已清空路人选区',
      }));
    }
  }, [runAiRemoveCmd]);

  const formatPasserbyHint = (total: number, selectedCount: number): string => {
    if (total === 0) return '未自动检测到路人，可点击「编辑选区」手动涂抹待祛除区域';
    if (selectedCount === 0) {
      return `检测到 ${total} 位人物（当前均保护为主角），可点击切换为待消除`;
    }
    return `已标记 ${selectedCount} 位待消除路人（红框），保护 ${total - selectedCount} 位主角（绿框）`;
  };

  const togglePasserby = useCallback(
    async (id: number) => {
      const seq = reqSeqRef.current;
      const cur = stateRef.current.selectedPasserbyIds;
      const total = stateRef.current.passerbyCandidates.length;
      const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
      setAiCreativeState((prev) => ({
        ...prev,
        selectedPasserbyIds: next,
        hasMask: next.length > 0,
        hint: formatPasserbyHint(total, next.length),
      }));
      const res = await runAiRemoveCmd({
        action: 'previewPasserbySelection',
        candidateIds: next,
        dilatePx: uiRef.current.aiPasserbyDilatePx,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
          hasMask: typeof res.hasMask === 'boolean' ? res.hasMask : next.length > 0,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const selectAllPassersby = useCallback(
    async (selectAll: boolean) => {
      const seq = reqSeqRef.current;
      const total = stateRef.current.passerbyCandidates.length;
      const next = selectAll ? stateRef.current.passerbyCandidates.map((c) => c.id) : [];
      setAiCreativeState((prev) => ({
        ...prev,
        selectedPasserbyIds: next,
        hasMask: next.length > 0,
        hint: formatPasserbyHint(total, next.length),
      }));
      const res = await runAiRemoveCmd({
        action: 'previewPasserbySelection',
        candidateIds: next,
        dilatePx: uiRef.current.aiPasserbyDilatePx,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null,
          hasMask: typeof res.hasMask === 'boolean' ? res.hasMask : next.length > 0,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const erasePassersby = useCallback(async () => {
    const ids = stateRef.current.selectedPasserbyIds;
    if (ids.length === 0 && !stateRef.current.hasMask) return;
    const seq = ++reqSeqRef.current;
    const ui = uiRef.current;
    updateEditorUi({ aiPasserbyEditMask: false });
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint:
        ids.length > 0
          ? `正在祛除 ${ids.length} 位路人并严格保护前景主角...`
          : '正在祛除涂抹选区内的路人...',
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'erasePassersby',
        candidateIds: ids,
        dilatePx: ui.aiPasserbyDilatePx,
        featherPx: ui.aiPasserbyFeatherPx,
      });
      if (seq !== reqSeqRef.current) return;
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          passerbyScanned: true,
          passerbyApplied: true,
          hint: '路人已无痕祛除！如需还原局部细节可开启「蒙版精修」擦回原图',
        });
      } else {
        setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
      }
    } finally {
      if (seq === reqSeqRef.current) {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    }
  }, [runAiRemoveCmd, updateEditorUi]);

  const eraseBackStroke = useCallback(
    async (points: Array<[number, number]>, restore: boolean) => {
      if (points.length === 0) return;
      const ui = uiRef.current;
      const radiusNorm = Math.max(0.005, Math.min(0.22, ui.aiPasserbyEraseBackSize / 1000));
      await runAiRemoveCmd({
        action: 'eraseBackStroke',
        points,
        radius: radiusNorm,
        feather: ui.aiPasserbyEraseBackFeather / 100,
        opacity: ui.aiPasserbyEraseBackOpacity / 100,
        restore,
      });
    },
    [runAiRemoveCmd],
  );

  const commitSession = useCallback(async () => {
    await runAiRemoveCmd({ action: 'commitSession' });
    updateEditorUi({ aiPasserbyEditMask: false, aiPasserbyEraseBack: false });
    setAiCreativeState(createEmptyAiCreativeState());
  }, [runAiRemoveCmd, updateEditorUi]);

  return {
    aiCreativeState,
    clearSelection,
    detectPassersby,
    selectMode,
    addObjectPoint,
    selectObjectBox,
    eraseObject,
    brushMaskStroke,
    invertMask,
    clearTargetMask,
    togglePasserby,
    selectAllPassersby,
    erasePassersby,
    eraseBackStroke,
    commitSession,
  };
}
