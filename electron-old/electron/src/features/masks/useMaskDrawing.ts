import { useCallback } from 'react';
import type { UseLocalMasksOptions } from '../../hooks/useLocalMasks';
import { nativeClient } from '../../services/nativeClient';
import type {
  CustomMaskComponent, CustomMaskGeometry, CustomMaskOperation, CustomMaskUiState,
} from '../../state/customMasks';
import { editorStore } from '../../store/editorStore';
import type { RenderFrame } from '../../types/editor';
import { patchSlot } from './maskCommands';
import type { MaskEdit } from './useMaskEdits';

function sampleFrame(frame: RenderFrame | null, nx: number, ny: number): [number, number, number] {
  if (!frame || frame.width <= 0 || frame.height <= 0) return [0.5, 0.5, 0.5];
  const pixel = (pos: number, size: number) => Math.max(0, Math.min(size - 1, Math.round(pos * (size - 1))));
  const offset = (pixel(ny, frame.height) * frame.width + pixel(nx, frame.width)) * 4;
  const linear = (i: number) => Math.pow(Math.max(0, Math.min(255, frame.rgba[offset + i])) / 255, 2.2);
  return [linear(0), linear(1), linear(2)];
}

export function useMaskDrawing(
  { afterFrame, photoEpoch, runAiRef }: Pick<UseLocalMasksOptions, 'afterFrame' | 'photoEpoch' | 'runAiRef'>,
  edit: (change: MaskEdit) => void,
) {
  const changeComponent = useCallback((
    slot: number,
    index: number,
    update: ((component: CustomMaskComponent) => CustomMaskComponent) | null,
    commit = true,
  ) => {
    const ui = editorStore.getState().customMaskUi;
    if (!ui.active[slot]) return;
    const components = [...ui.document.slots[slot].components];
    if (!components[index]) return;
    if (update) components[index] = update(components[index]);
    else components.splice(index, 1);
    edit({
      ui: patchSlot(ui, slot, { components }),
      commit,
      historyLabel: update ? '调整蒙版区域' : '移除蒙版组件',
      mergeField: update ? 'customMaskComponent' : undefined,
    });
  }, [edit]);

  const handleDeleteCustomComponent = useCallback((slot: number, index: number) => {
    changeComponent(slot, index, null);
  }, [changeComponent]);

  const append = useCallback((
    slot: number | null,
    geometries: CustomMaskGeometry[],
    operation?: CustomMaskOperation,
    patch?: Partial<CustomMaskUiState>,
    historyLabel = '绘制自定义蒙版',
  ) => {
    const ui = editorStore.getState().customMaskUi;
    if (slot === null || !ui.active[slot] || !geometries.length) return;
    if (geometries.some((g) => g.kind === 'semantic')) {
      const s = editorStore.getState();
      if (!s.aiSummary && !s.aiBusy) void runAiRef.current?.();
    }
    const components = [
      ...ui.document.slots[slot].components,
      ...geometries.map((geometry) => ({ operation: operation ?? ui.operation, geometry })),
    ];
    edit({ ui: { ...patchSlot(ui, slot, { components }), ...patch }, historyLabel });
  }, [edit, runAiRef]);

  const handleCommitCanvasMaskGeometries = useCallback((
    geometries: CustomMaskGeometry[], operation?: CustomMaskOperation,
  ) => append(editorStore.getState().customMaskUi.selectedSlot, geometries, operation), [append]);

  const handleCommitDirectGeometry = useCallback((slot: number, geometry: CustomMaskGeometry) => {
    append(slot, [geometry]);
  }, [append]);

  const handleMaskColorPick = useCallback(async (nx: number, ny: number) => {
    const { customMaskUi, params } = editorStore.getState();
    const { selectedSlot, armedTool } = customMaskUi;
    if (selectedSlot === null || !params) return;
    const epoch = photoEpoch.current;
    const sample = await nativeClient.pickCustomMaskSample(nx, ny, params).catch(() => null);
    const ui = editorStore.getState().customMaskUi;
    if (epoch !== photoEpoch.current || ui.selectedSlot !== selectedSlot || ui.armedTool !== armedTool ||
        ui.layersViewOpen || !ui.document.slots[selectedSlot].visible || editorStore.getState().canvasTool !== 'none') return;
    const rgb: [number, number, number] = sample
      ? [sample[0], sample[1], sample[2]]
      : sampleFrame(afterFrame, nx, ny);
    const { feather, density } = ui;
    if (armedTool === 'luminance-range') {
      const luma = sample ? sample[3] : Math.max(0, Math.min(1, 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]));
      const span = Math.max(0.08, ui.lumUpper - ui.lumLower || 0.25);
      const lower = Math.max(0, Math.min(0.95, luma - span * 0.5));
      const upper = Math.min(1, Math.max(lower + 0.04, luma + span * 0.5));
      append(selectedSlot, [{ kind: 'luminance-range', lower, upper, feather, density }],
        ui.operation, { lumLower: lower, lumUpper: upper }, '吸取亮度范围');
    } else {
      append(selectedSlot, [{
        kind: 'color-range', colorSpace: 'linear-srgb', rgb, tolerance: ui.colorTolerance, feather, density,
      }], ui.operation, undefined, '吸取颜色范围');
    }
  }, [afterFrame, append, photoEpoch]);

  return {
    handleDeleteCustomComponent,
    handleUpdateCustomComponent: changeComponent,
    handleCommitCanvasMaskGeometries,
    handleCommitDirectGeometry,
    handleMaskColorPick,
  };
}
