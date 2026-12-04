import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  AiCreativeRuntimeState,
  AiCreativeSubMode,
  PasserbyCandidate,
} from '../types/editor';
import type { TuringUiState } from '../state/turingUiState';

export function createEmptyAiCreativeState(): AiCreativeRuntimeState {
  return {
    busy: false,
    hint: null,
    overlayDataUrl: null,
    objectPoints: [],
    objectIou: null,
    passerbyCandidates: [],
    selectedPasserbyIds: [],
  };
}

interface UseAiCreativeOptions {
  activePhotoPath: string | null;
  turingUi: TuringUiState;
  updateTuringUi: (patch: Partial<TuringUiState>) => void;
  runAiRemoveCmd: (cmd: Record<string, unknown>) => Promise<Record<string, unknown> | null>;
}

export function useAiCreative({
  activePhotoPath,
  turingUi,
  updateTuringUi,
  runAiRemoveCmd,
}: UseAiCreativeOptions) {
  const [aiCreativeState, setAiCreativeState] = useState<AiCreativeRuntimeState>(
    createEmptyAiCreativeState,
  );
  const stateRef = useRef(aiCreativeState);
  stateRef.current = aiCreativeState;

  useEffect(() => {
    setAiCreativeState(createEmptyAiCreativeState());
  }, [activePhotoPath]);

  const clearSelection = useCallback(() => {
    setAiCreativeState(createEmptyAiCreativeState());
    void runAiRemoveCmd({ action: 'clearSelection' });
  }, [runAiRemoveCmd]);

  const detectPassersby = useCallback(async () => {
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: '正在识别前景主角与背景路人 (Depth + SAM 2)...',
    }));
    try {
      const res = await runAiRemoveCmd({ action: 'detectPassersby' });
      if (!res) {
        setAiCreativeState((prev) => ({ ...prev, busy: false, hint: null }));
        return;
      }
      const cands = (Array.isArray(res.candidates) ? res.candidates : []) as PasserbyCandidate[];
      const initSelected = cands.filter((c) => c.isPasserby).map((c) => c.id);
      const overlayDataUrl = typeof res.overlayDataUrl === 'string' ? res.overlayDataUrl : null;
      const hint =
        cands.length === 0
          ? '未在画面中检测到人物'
          : initSelected.length === 0
            ? `检测到 ${cands.length} 位人物（均判定为主角），可点击切换为待消除`
            : `已自动标记 ${initSelected.length} 位背景路人（红框），保护 ${cands.length - initSelected.length} 位主角（绿框）`;
      setAiCreativeState({
        busy: false,
        hint,
        overlayDataUrl,
        objectPoints: [],
        objectIou: null,
        passerbyCandidates: cands,
        selectedPasserbyIds: initSelected,
      });
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd]);

  const selectMode = useCallback(
    (mode: AiCreativeSubMode) => {
      updateTuringUi({ aiCreativeMode: mode });
      setAiCreativeState(createEmptyAiCreativeState());
      void runAiRemoveCmd({ action: 'clearSelection' });
      if (mode === 'passerby') {
        void detectPassersby();
      }
    },
    [updateTuringUi, runAiRemoveCmd, detectPassersby],
  );

  const addObjectPoint = useCallback(
    async (nx: number, ny: number, positive: boolean) => {
      const nextPts = [...stateRef.current.objectPoints, { x: nx, y: ny, positive }];
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectPoints: nextPts,
        hint: positive ? '正在吸附杂物边缘...' : '正在排除点击区域...',
      }));
      try {
        const res = await runAiRemoveCmd({ action: 'segmentObject', points: nextPts });
        if (res && typeof res.overlayDataUrl === 'string') {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: res.overlayDataUrl as string,
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: positive
              ? '已吸附目标边缘；可继续左键加选、右键排除，或点击「一键消除」'
              : '已排除误选区域；点击「一键消除」执行无痕擦除',
          }));
        }
      } finally {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    },
    [runAiRemoveCmd],
  );

  const selectObjectBox = useCallback(
    async (box: [number, number, number, number]) => {
      setAiCreativeState((prev) => ({
        ...prev,
        busy: true,
        objectPoints: [],
        hint: '正在框选识别目标物体...',
      }));
      try {
        const res = await runAiRemoveCmd({ action: 'segmentObject', points: [], box });
        if (res && typeof res.overlayDataUrl === 'string') {
          setAiCreativeState((prev) => ({
            ...prev,
            busy: false,
            overlayDataUrl: res.overlayDataUrl as string,
            objectIou: typeof res.iou === 'number' ? res.iou : prev.objectIou,
            hint: '已框选吸附目标边缘；可左/右键微调选区，或点击「一键消除」',
          }));
        }
      } finally {
        setAiCreativeState((prev) => ({ ...prev, busy: false }));
      }
    },
    [runAiRemoveCmd],
  );

  const eraseObject = useCallback(async () => {
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: '正在使用自适应 AI 引擎重建背景...',
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'eraseObject',
        dilatePx: turingUi.aiObjectDilatePx,
      });
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          hint: '已无痕消除杂物（可在下方撤销或继续点选）',
        });
      }
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd, turingUi.aiObjectDilatePx]);

  const togglePasserby = useCallback(
    async (id: number) => {
      const cur = stateRef.current.selectedPasserbyIds;
      const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
      setAiCreativeState((prev) => ({ ...prev, selectedPasserbyIds: next }));
      const res = await runAiRemoveCmd({ action: 'previewPasserbySelection', candidateIds: next });
      if (res && typeof res.overlayDataUrl === 'string') {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: res.overlayDataUrl as string,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const selectAllPassersby = useCallback(
    async (selectAll: boolean) => {
      const next = selectAll ? stateRef.current.passerbyCandidates.map((c) => c.id) : [];
      setAiCreativeState((prev) => ({ ...prev, selectedPasserbyIds: next }));
      const res = await runAiRemoveCmd({ action: 'previewPasserbySelection', candidateIds: next });
      if (res && typeof res.overlayDataUrl === 'string') {
        setAiCreativeState((prev) => ({
          ...prev,
          overlayDataUrl: res.overlayDataUrl as string,
        }));
      }
    },
    [runAiRemoveCmd],
  );

  const erasePassersby = useCallback(async () => {
    const ids = stateRef.current.selectedPasserbyIds;
    if (ids.length === 0) return;
    setAiCreativeState((prev) => ({
      ...prev,
      busy: true,
      hint: `正在消除 ${ids.length} 位路人并严格保护前景主角...`,
    }));
    try {
      const res = await runAiRemoveCmd({
        action: 'erasePassersby',
        candidateIds: ids,
        dilatePx: turingUi.aiPasserbyDilatePx,
      });
      if (res) {
        setAiCreativeState({
          ...createEmptyAiCreativeState(),
          hint: `已一键消除 ${ids.length} 位路人（支持随时撤销）`,
        });
      }
    } finally {
      setAiCreativeState((prev) => ({ ...prev, busy: false }));
    }
  }, [runAiRemoveCmd, turingUi.aiPasserbyDilatePx]);

  return {
    aiCreativeState,
    clearSelection,
    detectPassersby,
    selectMode,
    addObjectPoint,
    selectObjectBox,
    eraseObject,
    togglePasserby,
    selectAllPassersby,
    erasePassersby,
  };
}
