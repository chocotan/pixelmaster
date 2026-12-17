import { beforeEach, describe, expect, it, vi } from 'vitest';
import {
  editorActions,
  editorStore,
  selectActivePhoto,
} from '../store/editorStore';
import { defaultCurves } from '../schema/controls';
import type { AdjustParams, PhotoRecord } from '../types/editor';

describe('editorStore', () => {
  beforeEach(() => {
    editorStore.reset();
  });

  it('notifies subscribers only when a field actually changes', () => {
    const listener = vi.fn();
    const unsub = editorStore.subscribe(listener);

    editorActions.setZoom(1); // unchanged default
    expect(listener).not.toHaveBeenCalled();

    editorActions.setZoom(2);
    expect(listener).toHaveBeenCalledTimes(1);
    expect(editorStore.getState().zoom).toBe(2);

    editorActions.setZoom((z) => z * 1.5);
    expect(listener).toHaveBeenCalledTimes(2);
    expect(editorStore.getState().zoom).toBe(3);

    unsub();
    editorActions.setZoom(4);
    expect(listener).toHaveBeenCalledTimes(2);
  });

  it('supports partial tool UI updates and activePhoto selection', () => {
    const photo: PhotoRecord = {
      path: '/demo.arw',
      params: { exposure: 0.5 } as AdjustParams,
      curves: defaultCurves(),
    };
    editorActions.setPhotos([photo]);
    editorActions.setActiveIndex(0);
    expect(selectActivePhoto(editorStore.getState())?.path).toBe('/demo.arw');

    editorActions.updateEditorUi({ liquifyShowMesh: true, repairAligned: false });
    const ui = editorStore.getState().editorUi;
    expect(ui.liquifyShowMesh).toBe(true);
    expect(ui.repairAligned).toBe(false);
    expect(ui.liquifyTool).toBe('push');
  });
});
