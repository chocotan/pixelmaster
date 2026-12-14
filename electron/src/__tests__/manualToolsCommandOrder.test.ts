import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useManualTools, type UseManualToolsOptions } from '../hooks/useManualTools';
import { editorStore } from '../store/editorStore';
import type { LiquifyCommand, LiquifyDabPayload } from '../services/nativeClient';
import type { AdjustParams, LocalOverlayFrame, LocalOverlayRequest } from '../types/editor';

const params = (): AdjustParams => ({ crop: { rect: { x: 0, y: 0, width: 1, height: 1 },
  aspect: { kind: 'original' }, quarterTurns: 0, straighten: 0, flipH: false, flipV: false },
  longLegs: 0, distortion: 0, keystoneV: 0, keystoneH: 0, exposure: 0 } as AdjustParams);
const dab = (x = 0.5): LiquifyDabPayload => ({ mode: 'push', x, y: 0.5, dx: 0.05, dy: 0,
  radius: 0.2, pressure: 0.8, rate: 0.6, direction: 1, pinEdges: false });
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(res => { resolve = res; });
  return { promise, resolve };
}
async function drain() { for (let i = 0; i < 200; i++) await Promise.resolve(); }
const status = { active: true, hasFreeze: false, canUndo: true, canRedo: false, revision: 1 };
const command = vi.fn();
const overlay = vi.fn();
const grid = vi.fn();
let options: UseManualToolsOptions;
let tools: ReturnType<typeof useManualTools>;
let geometryRevision: number;
let rafs: Map<number, FrameRequestCallback>;
let applied: LiquifyDabPayload[];
let baseline: LiquifyDabPayload[];
const actions = () => command.mock.calls.map(([raw]) => (JSON.parse(raw) as LiquifyCommand).action);
function reply(request: LocalOverlayRequest): LocalOverlayFrame {
  return { width: 1, height: 1, rgba: new Uint8Array([238, 43, 91, 120]),
    paramsJson: request.paramsJson, photoEpoch: request.photoEpoch,
    recipeRevision: request.recipeRevision, geometryRevision: request.geometryRevision };
}

beforeEach(() => {
  editorStore.reset(); command.mockReset(); overlay.mockReset(); grid.mockReset();
  geometryRevision = 3; rafs = new Map(); applied = []; baseline = [];
  const p = params();
  editorStore.setState({ params: p, photos: [{ path: 'source.jpg', params: p, curves: editorStore.getState().curves }], activeIndex: 0 });
  command.mockImplementation(async (raw: string) => {
    const cmd = JSON.parse(raw) as LiquifyCommand;
    if (cmd.action === 'beginSession') baseline = [...applied];
    if (cmd.action === 'dabs') applied.push(...cmd.dabs);
    if (cmd.action === 'cancelSession') applied = [...baseline];
    return JSON.stringify({ ...status, ...(cmd.action === 'exportState' ? { state: JSON.stringify(applied) } : {}) });
  });
  grid.mockResolvedValue(null);
  overlay.mockImplementation(async (request: LocalOverlayRequest) => reply(request));
  let rafSeq = 0;
  vi.stubGlobal('window', { pixelmaster: { liquifyCommand: command, liquifyFreezeOverlay: overlay, liquifyWarpGrid: grid },
    requestAnimationFrame: (fn: FrameRequestCallback) => { rafs.set(++rafSeq, fn); return rafSeq; },
    cancelAnimationFrame: (id: number) => rafs.delete(id) });
  options = { photoEpoch: { current: 4 }, compareModeRef: { current: 'none' },
    getOverlayVersion: () => ({ photoEpoch: options.photoEpoch.current, recipeRevision: 7, geometryRevision }),
    invalidateRecipeCaches: vi.fn(), scheduleRender: vi.fn() };
  renderToStaticMarkup(React.createElement(() => { tools = useManualTools(options); return null; }));
});
afterEach(() => { vi.unstubAllGlobals(); editorStore.reset(); });

describe('manual liquify backend command order', () => {
  it('accepts drawing immediately on open and flushes the final dab before exporting the stroke', async () => {
    const begin = deferred<string>(); command.mockReturnValueOnce(begin.promise);
    tools.handleCanvasToolChange('liquify');
    tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab(0.4)], true);
    tools.handleLiquifyDabs([dab(0.6)], false);
    await drain(); expect(actions()).toEqual(['beginSession']);
    begin.resolve(JSON.stringify(status)); await drain();
    expect(actions()).toEqual(['beginSession', 'beginStroke', 'dabs', 'exportState']);
    expect(applied.map(d => d.x)).toEqual([0.4, 0.6]);
    expect(JSON.parse(editorStore.getState().photos[0].manualLiquify!)).toEqual(applied);
    expect(rafs.size).toBe(0);
    expect(options.scheduleRender).toHaveBeenLastCalledWith(editorStore.getState().params,
      editorStore.getState().curves, 'none', {}, true, expect.any(Function));
  });

  it('flushes the previous stroke before a second beginStroke without dropping its pending RAF', async () => {
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab(0.3)], true);
    tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab(0.7)], false);
    await drain();
    expect(actions()).toEqual(['beginSession', 'beginStroke', 'dabs', 'beginStroke', 'dabs', 'exportState']);
    expect(applied.map(d => d.x)).toEqual([0.3, 0.7]); expect(rafs.size).toBe(0);
  });

  it.each(['close', 'commit', 'cancel'] as const)('%s finalizes once before rapid reentry, including its export', async action => {
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab(0.3)], true);
    if (action !== 'close') tools.handleLiquifyAction(action);
    tools.handleCanvasToolChange('none');
    tools.handleLiquifyAction('compareEnd'); tools.handleLiquifyDabs([dab(0.9)], false);
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab(0.7)], false); await drain();
    const finish = action === 'cancel' ? 'cancelSession' : 'commitSession';
    expect(actions()).toEqual(['beginSession', 'beginStroke', 'dabs', finish, 'exportState',
      'beginSession', 'beginStroke', 'dabs', 'exportState']);
    expect(applied.map(d => d.x)).toEqual(action === 'cancel' ? [0.7] : [0.3, 0.7]);
    expect(JSON.parse(editorStore.getState().photos[0].manualLiquify!)).toEqual(applied);
  });

  it('does not let old finalization erase a new session pending dab or overtake its export', async () => {
    tools.handleCanvasToolChange('liquify'); await drain();
    const finish = deferred<string>(); command.mockReturnValueOnce(finish.promise);
    tools.handleLiquifyAction('commit'); tools.handleCanvasToolChange('none'); await drain();
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab()], true);
    finish.resolve(JSON.stringify(status)); await drain();
    expect(rafs.size).toBe(1);
    tools.handleLiquifyDabs([], false); await drain();
    expect(actions()).toEqual(['beginSession', 'commitSession', 'exportState', 'beginSession', 'beginStroke', 'dabs', 'exportState']);
    expect(applied).toEqual([dab()]);
  });

  it('queues compare start/end without persisting comparison or sending duplicate release commands', async () => {
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([dab()], true);
    tools.handleLiquifyAction('compareStart'); tools.handleLiquifyAction('compareStart');
    tools.handleLiquifyAction('compareEnd'); tools.handleLiquifyAction('compareEnd'); await drain();
    expect(actions()).toEqual(['beginSession', 'beginStroke', 'dabs', 'setCompare', 'setCompare']);
    expect(command.mock.calls.filter(([raw]) => JSON.parse(raw).action === 'setCompare').map(([raw]) => JSON.parse(raw).held)).toEqual([true, false]);
  });

  it('keeps the held comparison control enabled until release even when backend active is false', async () => {
    tools.handleCanvasToolChange('liquify'); await drain();
    command.mockResolvedValueOnce(JSON.stringify({ ...status, active: false }));
    tools.handleLiquifyAction('compareStart'); await drain();
    expect(editorStore.getState().liquifyStatus.active).toBe(true);
    tools.handleLiquifyAction('compareEnd'); await drain();
    expect(actions()).toEqual(['beginSession', 'setCompare', 'setCompare']);
    expect(editorStore.getState().liquifyStatus.active).toBe(true);
  });

  it('preserves undo/redo, freeze/thaw, pinning and automatic freeze with explicit recipe/source', async () => {
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin();
    tools.handleLiquifyDabs([{ ...dab(), mode: 'freeze' }, { ...dab(), mode: 'thaw' }], true);
    for (const action of ['undo', 'redo', 'freezeFace', 'freezeOrgans', 'freezePerson', 'freezeBackground', 'invertFreeze', 'clearFreeze', 'scaleWarp', 'reset'] as const) tools.handleLiquifyAction(action);
    tools.handleLiquifyAction('pinEdges', true); await drain();
    expect(actions().filter(a => a !== 'exportState')).toEqual(['beginSession', 'beginStroke', 'dabs', 'undo', 'redo', 'freezeFace', 'freezeOrgans', 'freezePerson', 'freezeBackground', 'invertFreeze', 'clearFreeze', 'scaleWarp', 'reset', 'setPinEdges']);
    const cmds = command.mock.calls.map(([raw]) => JSON.parse(raw));
    expect(cmds.find(c => c.action === 'dabs').dabs.map((d: LiquifyDabPayload) => d.mode)).toEqual(['freeze', 'thaw']);
    for (const action of ['freezeFace', 'freezeOrgans', 'freezePerson', 'freezeBackground']) expect(cmds.find(c => c.action === action)).toEqual({ action, params: editorStore.getState().params, sourcePath: 'source.jpg' });
    expect(cmds.at(-2)).toEqual({ action: 'setPinEdges', pinEdges: true });
  });

  it('invalidates queued commands and old responses when changing photos, then accepts the new session', async () => {
    const old = deferred<string>(); command.mockReturnValueOnce(old.promise);
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab(0.2)], false);
    await drain(); options.photoEpoch.current++;
    tools.resetManualToolsState(); editorStore.setState({ canvasTool: 'none', photos: [{ ...editorStore.getState().photos[0], path: 'next.jpg' }] });
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab(0.8)], false);
    old.resolve(JSON.stringify(status)); await drain();
    expect(actions()).toEqual(['beginSession', 'beginSession', 'beginStroke', 'dabs', 'exportState']);
    expect(applied).toEqual([dab(0.8)]);
    expect(JSON.parse(editorStore.getState().photos[0].manualLiquify!)).toEqual(applied);
  });
});

describe('manual freeze overlay identity', () => {
  it.each(['params', 'revision', 'source', 'epoch', 'close'] as const)('rejects an in-flight overlay after %s changes', async change => {
    editorStore.setState({ editorUi: { ...editorStore.getState().editorUi, liquifyShowMask: true } });
    const pending = deferred<LocalOverlayFrame>(); overlay.mockReturnValueOnce(pending.promise);
    tools.handleCanvasToolChange('liquify'); await drain();
    const request = overlay.mock.calls[0][0] as LocalOverlayRequest;
    if (change === 'params') editorStore.setState({ params: { ...params(), distortion: 50 } });
    if (change === 'revision') geometryRevision++;
    if (change === 'source') editorStore.setState({ photos: [{ ...editorStore.getState().photos[0], path: 'next.jpg' }] });
    if (change === 'epoch') options.photoEpoch.current++;
    if (change === 'close') tools.handleCanvasToolChange('none');
    pending.resolve(reply(request)); await drain();
    expect(editorStore.getState().overlayFrame).toBeNull();
  });

  it('keeps matching output-space pixels with their base geometry across a color edit', async () => {
    editorStore.setState({ editorUi: { ...editorStore.getState().editorUi, liquifyShowMask: true } });
    const pending = deferred<LocalOverlayFrame>(); overlay.mockReturnValueOnce(pending.promise);
    tools.handleCanvasToolChange('liquify'); await drain();
    const request = overlay.mock.calls[0][0] as LocalOverlayRequest;
    editorStore.setState({ params: { ...params(), exposure: 2 } });
    const frame = reply(request); pending.resolve(frame); await drain();
    expect(request).toMatchObject({ sourcePath: 'source.jpg', photoEpoch: 4, geometryRevision: 3 });
    expect(editorStore.getState().overlayFrame).toMatchObject({ ...frame, paramsGeometry: params() });
    expect(editorStore.getState().overlayFrame!.rgba).toBe(frame.rgba);
  });

  it('rejects a backend response that did not confirm projection parameters', async () => {
    editorStore.setState({ editorUi: { ...editorStore.getState().editorUi, liquifyShowMask: true } });
    overlay.mockImplementationOnce(async (request: LocalOverlayRequest) => ({ ...reply(request), paramsJson: '{}' }));
    tools.handleCanvasToolChange('liquify'); await drain();
    expect(editorStore.getState().overlayFrame).toBeNull();
    expect(editorStore.getState().errorMsg).toContain('identity mismatch');
  });
});
