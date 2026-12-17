import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { PhotoController } from '../../electron-src/controllers/PhotoController';
import { BackgroundController } from '../../electron-src/controllers/BackgroundController';
import type { NativeBridge } from '../../electron-src/controllers/ControllerPorts';
import type { WorkerBridge } from '../../electron-src/exportQueue';

vi.mock('../../electron-src/nativeBridge', () => ({
  bufferToUint8Array: (b: Buffer) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
}));
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

describe('photo controller state and cancellation', () => {
  it.each(['loadPhoto', 'analyzePhoto'] as const)('%s invalidates dedup before native failure without allowing stale finalizers to delete a newer request', async (method) => {
    const bridge = {
      probeBackend: vi.fn(), loadPhoto: vi.fn(), analyzeCurrentPhoto: vi.fn(), readThumbnailCached: vi.fn(),
      computeWarpGrid: vi.fn<NativeBridge['computeWarpGrid']>(),
    };
    const reset = vi.fn();
    const controller = new PhotoController({
      getBridge: () => bridge, withBridgeReset: (run) => { reset(); return run(bridge); },
      defaultParamsJson: () => '{}', traceOp: async (_category, _action, run) => run(),
      logger: { setBackendSummary: vi.fn() }, argv: () => [], projectDirectory: () => undefined,
    });
    const req = { baseParamsJson: '{}', liveParamsJson: '{"bodySlimInc":2}' };
    type NativeWarp = Awaited<ReturnType<NativeBridge['computeWarpGrid']>>;
    const old = deferred<NativeWarp>(); const current = deferred<NativeWarp>();
    bridge.computeWarpGrid.mockReturnValueOnce(old.promise).mockReturnValueOnce(current.promise).mockResolvedValue(null);
    const first = controller.computeWarpGrid(req);
    expect(controller.computeWarpGrid(req)).toBe(first);
    expect(bridge.computeWarpGrid).toHaveBeenCalledExactlyOnceWith('{}', req.liveParamsJson, 96, 96);
    const failure = new Error('source failed');
    if (method === 'loadPhoto') {
      bridge.loadPhoto.mockRejectedValueOnce(failure);
      await expect(controller.loadPhoto('/new/photo')).rejects.toBe(failure);
      expect(bridge.loadPhoto).toHaveBeenCalledWith('/new/photo');
    } else {
      bridge.analyzeCurrentPhoto.mockRejectedValueOnce(failure);
      await expect(controller.analyzePhoto()).rejects.toBe(failure);
      expect(bridge.analyzeCurrentPhoto).toHaveBeenCalledWith(false);
    }
    expect(reset).toHaveBeenCalledOnce();
    const second = controller.computeWarpGrid(req);
    expect(second).not.toBe(first);
    old.resolve(null); await first;
    expect(controller.computeWarpGrid(req)).toBe(second);
    const cancellation = Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
    current.reject(cancellation); await expect(second).rejects.toBe(cancellation);
    expect(await controller.computeWarpGrid(req)).toBeNull();
    expect(bridge.computeWarpGrid).toHaveBeenCalledTimes(3);
  });
});

function background() {
  const bridge = {
    planSyncPrebake: vi.fn<NativeBridge['planSyncPrebake']>().mockResolvedValue({
      kind: 'fullPortrait', needsAnalysis: true, activeStageCount: 1, hasShapeWarp: false,
      hasPersonOrLocalMask: false, hasAiDenoise: false, heavyGpuConcurrency: 1,
    }),
    loadProjectPrepState: vi.fn<NativeBridge['loadProjectPrepState']>().mockResolvedValue(null),
    prewarmStartupModels: vi.fn<NativeBridge['prewarmStartupModels']>().mockResolvedValue(true),
    scheduleRawWindow: vi.fn<NativeBridge['scheduleRawWindow']>().mockReturnValue(true),
    cancelRawWindow: vi.fn<NativeBridge['cancelRawWindow']>().mockReturnValue(true),
    loadEffectPyramidPreview: vi.fn<NativeBridge['loadEffectPyramidPreview']>().mockResolvedValue(null),
  };
  const worker = {
    prebakeTargetPhoto: vi.fn<WorkerBridge['prebakeTargetPhoto']>().mockResolvedValue(true),
    prepareSinglePhoto: vi.fn<WorkerBridge['prepareSinglePhoto']>().mockResolvedValue(true),
  };
  const workerTask = vi.fn();
  const queue = {
    hasPendingExportWork: vi.fn().mockReturnValue(false),
    runBackgroundWorkerTask<T>(run: (native: WorkerBridge) => Promise<T>) {
      workerTask(); return run(worker as unknown as WorkerBridge);
    },
  };
  const send = vi.fn(); const staleSend = vi.fn();
  const windows = () => [
    { isDestroyed: () => false, webContents: { send } },
    { isDestroyed: () => true, webContents: { send: staleSend } },
  ] as unknown as Pick<Electron.BrowserWindow, 'isDestroyed' | 'webContents'>[];
  const controller = new BackgroundController({ getBridge: () => bridge, queue, windows,
    traceOp: async (_category, _action, run) => run() });
  return { controller, bridge, worker, queue, workerTask, send, staleSend };
}

describe('background controller service boundary', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => { vi.clearAllTimers(); vi.useRealTimers(); });

  it('keeps native warmup/raw-window/pyramid contracts and propagates native errors', async () => {
    const s = background();
    expect(await s.controller.prewarmStartupModels()).toBe(true);
    expect(s.controller.scheduleRawWindow(['a', 'b'], 1)).toBe(true);
    expect(s.bridge.scheduleRawWindow).toHaveBeenCalledExactlyOnceWith(['a', 'b'], 1);
    expect(s.controller.cancelRawWindow()).toBe(true);
    const req = { photoPath: 'photo', paramsJson: 'params', curvesJson: null, localCurvesJson: null,
      dcpProfilePath: null, targetEpoch: 7, maxEdge: 128 };
    expect(await s.controller.loadEffectPyramidPreview(req)).toBeNull();
    expect(s.bridge.loadEffectPyramidPreview).toHaveBeenCalledWith('photo', 'params', null, null, null, null, 7, 128, false);
    const bytes = Buffer.from([99, 1, 2, 3, 4, 99]).subarray(1, 5);
    s.bridge.loadEffectPyramidPreview.mockResolvedValueOnce({ maxEdge: 128, width: 1, height: 1, rgba: bytes });
    expect(await s.controller.loadEffectPyramidPreview({ ...req, customMaskDigestHex: 'digest' })).toEqual({
      maxEdge: 128, width: 1, height: 1, rgba: new Uint8Array([1, 2, 3, 4]),
    });
    const failure = new Error('source version changed');
    s.bridge.loadEffectPyramidPreview.mockRejectedValueOnce(failure);
    await expect(s.controller.loadEffectPyramidPreview(req)).rejects.toBe(failure);
    expect(s.workerTask).not.toHaveBeenCalled();
  });

  it('keeps export priority and cancels a waiting prep without scheduling worker work', async () => {
    const s = background(); s.queue.hasPendingExportWork.mockReturnValue(true);
    await s.controller.startPrepareProject({ projectEpoch: 4, photoPaths: ['photo'], includeAnalysis: false });
    expect(s.bridge.loadProjectPrepState).not.toHaveBeenCalled();
    expect(s.workerTask).not.toHaveBeenCalled();
    expect(s.controller.cancelPrepareProject()).toMatchObject({ running: false, currentPhoto: null });
    await vi.runAllTimersAsync();
    expect(s.workerTask).not.toHaveBeenCalled();
    expect(s.staleSend).not.toHaveBeenCalled();
    expect(s.send).toHaveBeenCalledWith('pm:prep:event', expect.any(Object));
    expect(vi.getTimerCount()).toBe(0);
  });

  it('reuses saved preparation without worker work, then sends incomplete preparation to the shared worker with the original analysis flag', async () => {
    const s = background();
    s.bridge.loadProjectPrepState.mockResolvedValue({ targetEpoch: 1,
      stateJson: '{"rawReady":true,"thumbReady":true,"analysisReady":false}' });
    await s.controller.startPrepareProject({ projectEpoch: 4, photoPaths: ['photo'], includeAnalysis: false });
    await vi.runAllTimersAsync();
    expect(s.controller.getPrepSnapshot()).toMatchObject({ running: false, completed: 1, skipped: 1 });
    expect(s.workerTask).not.toHaveBeenCalled();
    await s.controller.startPrepareProject({ projectEpoch: 4, photoPaths: ['photo'], includeAnalysis: true });
    await vi.runAllTimersAsync();
    expect(s.bridge.loadProjectPrepState).toHaveBeenLastCalledWith(4, 'photo');
    expect(s.worker.prepareSinglePhoto).toHaveBeenCalledExactlyOnceWith('photo', true, 4, 1);
    expect(s.controller.getPrepSnapshot()).toMatchObject({ completed: 1, skipped: 0, failed: 0 });
    expect(s.staleSend).not.toHaveBeenCalled();
  });

  it('uses foreground planning and worker execution for sync, retaining epochs, serialized state and non-fatal cancellation', async () => {
    const s = background();
    s.worker.prebakeTargetPhoto.mockRejectedValueOnce(new Error('SDK operation cancelled'));
    const req = { projectEpoch: 9, sourceParamsJson: 'source', sourceCurvesJson: 'curves',
      sourceLocalCurvesJson: null, sourceDcpProfilePath: null, hasCustomMasks: true, hasManualTools: true,
      targets: [{ photoPath: 'target', targetEpoch: 3, paramsJson: 'target-params', curvesJson: null,
        localCurvesJson: 'local', dcpProfilePath: 'dcp', customMaskDigestHex: 'digest' }] };
    await s.controller.enqueueSyncPrebake(req); await vi.runAllTimersAsync();
    expect(s.bridge.planSyncPrebake).toHaveBeenCalledExactlyOnceWith('source', 'curves', null, null, true, true);
    expect(s.worker.prebakeTargetPhoto).toHaveBeenCalledExactlyOnceWith('target', 'target-params', null, 'local', 'dcp', 'digest', 3, true);
    expect(s.controller.getSyncSnapshot()).toMatchObject({ projectEpoch: 9, running: false, mode: 'idle' });
    expect(s.controller.invalidateTargets(['target'])).toBe(1);
    expect(s.controller.invalidateProject()).toBe(10);
    expect(s.send).toHaveBeenCalledWith('pm:syncPrebake:event', expect.any(Object));
    expect(s.staleSend).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);
  });
});
