import { useEffect, useRef, useState, type MouseEvent } from 'react';
import { selectActivePhoto, useEditorStore } from '../../store/editorStore';
import { imagePointer, type ImagePointer, type Point } from './gestures/coordinates';
import { useCameraGestures } from './gestures/useCameraGestures';
import { useToolShortcuts } from './gestures/useToolShortcuts';
import type { CanvasLayout } from './presentation/useCanvasLayout';
import { useAiGestures } from './tools/useAiGestures';
import { useCropGestures } from './tools/useCropGestures';
import { useLiquifyStroke } from './tools/useLiquifyStroke';
import { useMaskGestures } from './tools/useMaskGestures';
import { useRepairStroke } from './tools/useRepairStroke';
import type { CanvasViewportProps } from './viewportProps';

export function useCanvasInteractions(props: CanvasViewportProps, layout: CanvasLayout) {
  const { activeTab, sourceSize } = layout;
  const canvasTool = useEditorStore(s => s.canvasTool);
  const editorUi = useEditorStore(s => s.editorUi);
  const pointPicking = useEditorStore(s => s.pointPicking);
  const localModeActive = useEditorStore(s => s.tab === 'adjust' && s.adjustSubMode === 'local');
  const activePhotoPath = useEditorStore(s => selectActivePhoto(s)?.path ?? null);
  const customMaskUi = useEditorStore(s => s.customMaskUi);
  const imageBoxRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<Point | null>(null);
  const manual = canvasTool === 'liquify' || canvasTool === 'remove';
  const aiActive = activeTab === 'aiCreative' && canvasTool === 'none';
  const straighten = activeTab === 'crop' && editorUi.cropStraightenTool;
  const camera = useCameraGestures(layout, props);
  const crop = useCropGestures(props, sourceSize, imageBoxRef);
  const ai = useAiGestures(aiActive, editorUi, props);
  const mask = useMaskGestures(props, localModeActive && canvasTool === 'none' && activeTab !== 'crop',
    customMaskUi, sourceSize, imageBoxRef);
  const keys = useToolShortcuts({
    canvasTool, editorUi, customMaskUi, localModeActive, maskActive: mask.active, escapeMask: mask.escape,
    brushSizeKey: ai.brushSizeKey,
    escapeRepair: () => {
      if (repair.pickingSource) repair.setPickingSource(false);
      else props.onCanvasToolChange('none');
    },
  }, props);
  const panning = keys.spacePanning || camera.panning;
  const before = props.compareMode === 'before';
  const [splitCursor, setSplitCursor] = useState<string | null>(null);
  const compareCursor = (pointer: ImagePointer | null) => {
    if (props.compareMode !== 'split' || !pointer?.inside) return null;
    const dx = (pointer.point[0] - camera.splitPos) * pointer.box.width;
    return Math.abs(dx) < 12 ? 'col-resize' : dx < 0 ? 'grab' : null;
  };
  const toolHover = panning || before || camera.splitting ? null : hover;
  const repair = useRepairStroke(
    canvasTool === 'remove',
    editorUi,
    props.onRepairStroke,
    toolHover,
    keys.altPressed,
    activePhotoPath,
  );
  const liquify = useLiquifyStroke(canvasTool === 'liquify', editorUi, props);

  const hasActiveDrag = () => Boolean(
    liquify.dragging() || repair.drag || mask.dragging || crop.dragging || crop.line ||
    ai.boxDrag || ai.brushDrag || camera.panning || camera.splitting,
  );

  const onContextMenu = (e: MouseEvent) => {
    if ((activeTab === 'aiCreative' && editorUi.aiCreativeMode === 'object') || repair.pickingSource) e.preventDefault();
  };

  const onMouseDown = (e: MouseEvent) => {
    if (e.button === 1 || (e.button === 0 && (keys.spaceHeld.current || before))) {
      e.preventDefault();
      camera.begin(e);
      return;
    }
    const pointer = imagePointer(imageBoxRef.current, e);
    if (pointer?.inside) {
      const { point, box } = pointer;
      if (e.button === 0 && compareCursor(pointer)) {
        camera.begin(e, box);
        return;
      }
      if (straighten && e.button === 0) {
        crop.setLine({ start: point, end: point });
        return;
      }
      if (aiActive && ai.begin(e, point)) return;
      if (mask.armed && e.button === 0) return mask.begin(point, e.altKey);
      if (canvasTool === 'liquify' && e.button === 0) {
        liquify.begin(point, e.altKey);
        setHover(point);
        return;
      }
      if (canvasTool === 'remove') {
        repair.begin(e, point);
        if (e.button === 0) setHover(point);
        return;
      }
      if (pointPicking && e.button === 0) return props.onPointColorPick(...point);
    }
    if (e.button === 0) camera.begin(e, pointer?.box);
  };

  const onMouseMove = (e: MouseEvent) => {
    const needsPoint = manual || ai.brushSizeKey || ai.boxDrag || mask.armed || mask.dragging ||
      crop.line || crop.dragging || props.compareMode === 'split';
    const pointer = needsPoint ? imagePointer(imageBoxRef.current, e) : null;
    const cursor = compareCursor(pointer);
    if (cursor !== splitCursor) setSplitCursor(cursor);
    if (cursor && !hasActiveDrag()) {
      clearHover();
      return;
    }
    if (crop.line && pointer) {
      crop.setLine({ ...crop.line, end: pointer.point });
      return;
    }
    if (ai.move(pointer, e.altKey) || mask.move(pointer)) return;
    if (manual && pointer) {
      keys.setAltPressed(e.altKey);
      const draggingManual = canvasTool === 'liquify' ? liquify.dragging() : Boolean(repair.drag);
      if (pointer.inside || draggingManual) {
        setHover(pointer.point);
        if (canvasTool === 'liquify' ? liquify.move(pointer.point, e.altKey) : repair.move(pointer.point)) return;
      } else if (hover) {
        setHover(null);
      }
    } else if (hover) setHover(null);
    if (crop.dragging && !camera.splitting) crop.update(e, pointer?.box, false);
    else camera.move(e, pointer?.box);
  };

  const onMouseUp = (e: MouseEvent) => {
    liquify.finish();
    const pointer = imagePointer(imageBoxRef.current, e);
    if (crop.line && pointer) return crop.finishLine(pointer.box);
    if (ai.finish()) return;
    repair.finish();
    mask.finish(pointer);
    if (!pointer?.inside) {
      setHover(null);
      mask.clearHover();
    }
    crop.update(e, pointer?.box, true);
    crop.reset();
    camera.finish();
  };

  const clearHover = () => {
    if (hasActiveDrag()) return;
    setHover(null);
    ai.leave();
    mask.clearHover();
  };

  const onMouseLeave = () => {
    clearHover();
  };

  const handlersRef = useRef({ onMouseMove, onMouseUp, hasActiveDrag });
  handlersRef.current = { onMouseMove, onMouseUp, hasActiveDrag };
  useEffect(() => {
    const outsideCanvas = (ev: globalThis.MouseEvent) =>
      !(ev.target instanceof Node && layout.containerRef.current?.contains(ev.target));
    const onWindowMove = (ev: globalThis.MouseEvent) => {
      if (!outsideCanvas(ev) || !handlersRef.current.hasActiveDrag()) return;
      handlersRef.current.onMouseMove(ev as unknown as MouseEvent);
    };
    const onWindowUp = (ev: globalThis.MouseEvent) => {
      if (!outsideCanvas(ev) || !handlersRef.current.hasActiveDrag()) return;
      handlersRef.current.onMouseUp(ev as unknown as MouseEvent);
    };
    window.addEventListener('mousemove', onWindowMove);
    window.addEventListener('mouseup', onWindowUp);
    return () => {
      window.removeEventListener('mousemove', onWindowMove);
      window.removeEventListener('mouseup', onWindowUp);
    };
  }, [layout.containerRef]);

  const cursor = () => {
    const panCursor = camera.panning ? 'grabbing' : 'grab';
    if (camera.splitting) return 'col-resize';
    if (panning || before) return panCursor;
    if (props.compareMode === 'split' && splitCursor && !hasActiveDrag()) return splitCursor;
    if (manual) return toolHover ? 'none' : 'crosshair';
    if (ai.brushSizeKey) return ai.hover ? 'none' : 'crosshair';
    if (straighten) return 'crosshair';
    if (aiActive) return editorUi.aiCreativeMode === 'passerby' ? 'pointer' : 'crosshair';
    if (mask.armed) return customMaskUi.armedTool === 'brush' ? (mask.maskHover ? 'none' : 'crosshair') : 'crosshair';
    if (pointPicking) return 'crosshair';
    return panCursor;
  };

  return {
    handlers: { onContextMenu, onMouseDown, onMouseMove, onMouseUp, onMouseLeave },
    clearHover,
    imageBoxRef, cursor: cursor(), splitPos: camera.splitPos, spacePanning: panning, altPressed: keys.altPressed,
    editorUi, canvasTool, customMaskUi, toolHover, ai, mask, crop, liquify, repair,
  };
}
