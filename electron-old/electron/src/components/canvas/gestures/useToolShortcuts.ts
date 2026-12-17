import { useEffect, useRef, useState } from 'react';
import type { CustomMaskUiState } from '../../../state/customMasks';
import type { EditorUiState } from '../../../state/editorUiState';
import { editorActions, editorStore } from '../../../store/editorStore';
import type { CanvasToolMode } from '../../../types/editor';
import type { CanvasViewportProps } from '../viewportProps';
import type { useAiGestures } from '../tools/useAiGestures';

interface ShortcutState {
  canvasTool: CanvasToolMode;
  editorUi: EditorUiState;
  customMaskUi: CustomMaskUiState;
  localModeActive?: boolean;
  maskActive: boolean;
  escapeMask: () => void;
  brushSizeKey: ReturnType<typeof useAiGestures>['brushSizeKey'];
  escapeRepair: () => void;
}

type ShortcutActions = Pick<CanvasViewportProps, 'onRepairAction' | 'onLiquifyAction' | 'onCanvasToolChange' |
  'onUpdateCustomMaskUi' | 'onToggleMaskOverlay' | 'onDeleteCustomComponent'>;

function isTextEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  if (target instanceof HTMLInputElement) {
    return !['range', 'checkbox', 'radio', 'button', 'submit', 'reset'].includes(target.type);
  }
  return false;
}

export function useToolShortcuts(state: ShortcutState, actions: ShortcutActions) {
  const [spacePanning, setSpacePanning] = useState(false);
  const [altPressed, setAltPressed] = useState(false);
  const spaceHeld = useRef(false);
  const latest = useRef({ state, actions });
  latest.current = { state, actions };
  const { canvasTool } = state;
  const enabled = canvasTool === 'liquify' || canvasTool === 'remove' || state.maskActive || Boolean(state.localModeActive) || !!state.brushSizeKey;

  useEffect(() => {
    if (!enabled) return;
    let comparing = false;
    const releaseCompare = () => {
      if (!comparing) return;
      comparing = false;
      latest.current.actions.onLiquifyAction('compareEnd');
    };
    const onKeyDown = (e: KeyboardEvent) => {
      const { syncOpen, exportOpen } = editorStore.getState();
      if (syncOpen || exportOpen || isTextEditableTarget(e.target) || e.defaultPrevented) return;
      if (e.key === 'Alt') {
        e.preventDefault();
        setAltPressed(true);
      }
      if (e.key === 'Enter' && e.target instanceof HTMLButtonElement) return;
      if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        spaceHeld.current = true;
        setSpacePanning(true);
        return;
      }
      const { state, actions } = latest.current;
      const { editorUi: ui, customMaskUi: mask, maskActive, localModeActive, brushSizeKey } = state;
      const { updateEditorUi } = editorActions;
      if (e.key === '[' || e.key === ']') {
        e.preventDefault();
        const dir = e.key === ']' ? 1 : -1;
        if (canvasTool === 'liquify') {
          updateEditorUi({ liquifySize: Math.max(5, Math.min(240, ui.liquifySize + dir * 6)) });
        } else if (canvasTool === 'remove') {
          const step = ui.repairSize <= 12 ? 1 : ui.repairSize <= 30 ? 2 : 5;
          updateEditorUi({ repairSize: Math.max(1, Math.min(180, ui.repairSize + dir * step)) });
        } else if (maskActive && mask.armedTool === 'brush') {
          actions.onUpdateCustomMaskUi(p => ({
            ...p, brushRadius: Math.max(0.005, Math.min(0.15, p.brushRadius + dir * 0.005)),
          }), false);
        } else if (brushSizeKey) {
          updateEditorUi({ [brushSizeKey]: Math.max(8, Math.min(140, ui[brushSizeKey] + dir * 6)) });
        }
        return;
      }
      if ((maskActive || localModeActive) && canvasTool === 'none') {
        if (e.key.toLowerCase() === 'o' && !e.ctrlKey && !e.metaKey && !e.altKey) {
          e.preventDefault();
          actions.onToggleMaskOverlay(!mask.overlay);
          return;
        }
        if (maskActive) {
          if ((e.key === '{' || e.key === '}') && mask.armedTool !== 'none' && mask.armedTool !== 'semantic') {
            e.preventDefault();
            const dir = e.key === '}' ? 1 : -1;
            actions.onUpdateCustomMaskUi(p => ({
              ...p, feather: Math.max(0, Math.min(1, Number((p.feather + dir * 0.05).toFixed(2)))),
            }), false);
          } else if ((e.key === 'Backspace' || e.key === 'Delete') && mask.selectedSlot !== null) {
            const slot = mask.document.slots[mask.selectedSlot];
            if (slot?.components.length) {
              e.preventDefault();
              actions.onDeleteCustomComponent(mask.selectedSlot, slot.components.length - 1);
            }
          } else if (e.key === 'Escape') {
            e.preventDefault();
            state.escapeMask();
          }
          return;
        }
      }
      if (canvasTool !== 'liquify' && canvasTool !== 'remove') return;
      const key = e.key.toLowerCase();
      // Repair mode uses the unified global Undo/Redo stack in useHistoryAndSync (avoid double-undo).
      if (canvasTool === 'liquify' && (e.ctrlKey || e.metaKey) && (key === 'z' || key === 'y')) {
        e.preventDefault();
        actions.onLiquifyAction(key === 'y' || e.shiftKey ? 'redo' : 'undo');
        return;
      }
      if (canvasTool === 'remove') {
        if (e.key === 'Escape') {
          e.preventDefault();
          state.escapeRepair();
        }
        return;
      }
      if (e.key === '{' || e.key === '}') {
        e.preventDefault();
        const delta = e.key === '}' ? 5 : -5;
        updateEditorUi({ liquifyPressure: Math.max(1, Math.min(100, ui.liquifyPressure + delta)) });
      } else if (e.key === '\\' && !e.repeat) {
        e.preventDefault();
        if (!comparing) {
          comparing = true;
          actions.onLiquifyAction('compareStart');
        }
      } else if (e.key === 'Escape' || e.key === 'Enter') {
        e.preventDefault();
        actions.onLiquifyAction(e.key === 'Escape' ? 'cancel' : 'commit');
        actions.onCanvasToolChange('none');
      }
    };
    const releaseSpace = () => {
      spaceHeld.current = false;
      setSpacePanning(false);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === 'Alt') setAltPressed(false);
      if (e.code === 'Space' || e.key === ' ') releaseSpace();
      if (e.key === '\\') releaseCompare();
    };
    const onBlur = () => {
      setAltPressed(false);
      releaseSpace();
      releaseCompare();
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
      onBlur();
    };
  }, [enabled, canvasTool]);
  return { spaceHeld, spacePanning, altPressed, setAltPressed };
}
