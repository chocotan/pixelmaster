import { useCallback, useEffect, useRef } from 'react';
import type { UseLocalMasksOptions } from '../../hooks/useLocalMasks';
import { nativeClient } from '../../services/nativeClient';
import { serializeCustomMaskDocumentForCrop, type CustomMaskUiState } from '../../state/customMasks';
import { geometryChanged, warpParamsJson } from '../../state/liveGpuPreview';
import { editorActions, editorStore, selectActivePhoto, useEditorStore } from '../../store/editorStore';

export type AiPreviewTarget = { kind: 'ai'; personSlot: number; semanticId: number } | { kind: 'bg' };
type OverlayTarget = AiPreviewTarget | { kind: 'custom'; slot: number };

function selectedTarget(ui: CustomMaskUiState): OverlayTarget | null {
  if (!ui.overlay) return null;
  if (ui.areaScope === 'main') {
    return { kind: 'ai', personSlot: ui.personSlot, semanticId: ui.semanticId };
  }
  if (ui.areaScope === 'other' && ui.otherTarget === 'bg') return { kind: 'bg' };
  return ui.selectedSlot !== null && ui.active[ui.selectedSlot]
    ? { kind: 'custom', slot: ui.selectedSlot }
    : null;
}

export function useMaskPreview({
  getOverlayVersion, photoEpoch, hoverPreviewSeqRef,
}: Pick<UseLocalMasksOptions, 'getOverlayVersion' | 'photoEpoch' | 'hoverPreviewSeqRef'>) {
  const photoPath = useEditorStore((s) => selectActivePhoto(s)?.path);
  const aiSummary = useEditorStore((s) => s.aiSummary);
  const geometry = useEditorStore((s) => s.params && warpParamsJson(s.params));
  const customMaskUi = useEditorStore((s) => s.customMaskUi);
  const tab = useEditorStore((s) => s.tab);
  const adjustSubMode = useEditorStore((s) => s.adjustSubMode);
  const canvasTool = useEditorStore((s) => s.canvasTool);
  const suppressedRef = useRef(false);

  const request = useCallback(async (ui: CustomMaskUiState, hover?: OverlayTarget | null) => {
    const seq = ++hoverPreviewSeqRef.current;
    const state = editorStore.getState();
    const sourcePath = selectActivePhoto(state)?.path;
    const params = state.params;
    const target = hover ?? (suppressedRef.current ? null : selectedTarget(ui));
    if (!target || !params || !sourcePath) {
      if (state.canvasTool !== 'liquify') editorActions.setOverlayFrame(null);
      return;
    }

    const version = { ...getOverlayVersion(), photoEpoch: photoEpoch.current };
    // Color edits can reuse a projection, but a geometry round trip cannot.
    const isCurrent = () => {
      const current = editorStore.getState();
      return seq === hoverPreviewSeqRef.current && version.photoEpoch === photoEpoch.current &&
        version.geometryRevision === getOverlayVersion().geometryRevision &&
        selectActivePhoto(current)?.path === sourcePath && current.params !== null &&
        !geometryChanged(params, current.params);
    };
    try {
      const frame = target.kind === 'custom'
        ? await nativeClient.getCustomMaskOverlay(
            serializeCustomMaskDocumentForCrop(ui.document, params.crop).docJson,
            target.slot, params, version, sourcePath,
          )
        : await nativeClient.getLocalOverlay(
            target.kind === 'bg' ? 1 : target.personSlot === 0 ? 0 : 1 + target.personSlot,
            target.kind === 'bg' ? 11 : target.semanticId,
            params, version, sourcePath,
          );
      if (isCurrent()) editorActions.setOverlayFrame(frame);
    } catch {
      if (isCurrent()) editorActions.setOverlayFrame(null);
    }
  }, [getOverlayVersion, hoverPreviewSeqRef, photoEpoch]);

  useEffect(() => {
    const localActive = tab === 'adjust' && adjustSubMode === 'local' && canvasTool === 'none';
    if (!localActive) {
      if (canvasTool !== 'liquify' && editorStore.getState().overlayFrame !== null) {
        hoverPreviewSeqRef.current += 1;
        editorActions.setOverlayFrame(null);
      }
      return;
    }
    if (customMaskUi.overlay && !suppressedRef.current) {
      void request(customMaskUi);
    } else if (!customMaskUi.overlay && editorStore.getState().overlayFrame !== null) {
      hoverPreviewSeqRef.current += 1;
      editorActions.setOverlayFrame(null);
    }
  }, [
    geometry,
    aiSummary,
    photoPath,
    tab,
    adjustSubMode,
    canvasTool,
    customMaskUi.document,
    customMaskUi.overlay,
    customMaskUi.areaScope,
    customMaskUi.selectedSlot,
    customMaskUi.otherTarget,
    customMaskUi.personSlot,
    customMaskUi.semanticId,
    customMaskUi.active,
    request,
    hoverPreviewSeqRef,
  ]);

  const setOverlaySuppressed = useCallback((suppressed: boolean) => {
    if (suppressedRef.current === suppressed) return;
    suppressedRef.current = suppressed;
    const s = editorStore.getState();
    if (s.canvasTool === 'liquify') return;
    if (suppressed) {
      if (s.overlayFrame !== null) {
        hoverPreviewSeqRef.current += 1;
        editorActions.setOverlayFrame(null);
      }
    } else if (s.tab === 'adjust' && s.adjustSubMode === 'local' && s.customMaskUi.overlay) {
      void request(s.customMaskUi);
    }
  }, [hoverPreviewSeqRef, request]);

  const handlePreviewAiMaskOverlay = useCallback((target: AiPreviewTarget | null) => {
    void request(editorStore.getState().customMaskUi, target);
  }, [request]);

  const handlePreviewCustomMaskOverlay = useCallback((slot: number | null) => {
    const ui = editorStore.getState().customMaskUi;
    void request(ui, slot !== null && ui.active[slot] ? { kind: 'custom', slot } : null);
  }, [request]);

  const handleToggleMaskOverlay = useCallback((overlay: boolean) => {
    suppressedRef.current = false;
    const ui = { ...editorStore.getState().customMaskUi, overlay };
    editorActions.setCustomMaskUi(ui);
    void request(ui);
  }, [request]);

  return {
    refreshOverlay: request,
    setOverlaySuppressed,
    handlePreviewAiMaskOverlay,
    handlePreviewCustomMaskOverlay,
    handleToggleMaskOverlay,
  };
}
