import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { ExportJobInput, ExportQueueSnapshot } from '../../electron-src/exportQueue';
import type { NativeAddon, NativeProgressSnapshot } from '../../electron-src/nativeBridge';
import { createDefaultCustomMaskUiState, serializeCustomMaskDocumentForCrop } from '../state/customMasks';

const mocks = vi.hoisted(() => ({ createBridgeInstance: vi.fn(), send: vi.fn() }));
vi.mock('electron', () => ({ BrowserWindow: {
  getAllWindows: () => [{ isDestroyed: () => false, webContents: { send: mocks.send } }],
} }));
vi.mock('../../electron-src/nativeBridge', () => ({ createBridgeInstance: mocks.createBridgeInstance }));

type NativeBridge = InstanceType<NativeAddon['PixelMasterBridge']>;
const qaDir = path.resolve(import.meta.dirname, '../../../ml/qa/wgpu-phase4/export-replay');
const exportResult = { width: 4000, height: 3000, ms: 250, bytesWritten: 1024 * 1024 };
const replayMethods = ['loadPhoto', 'setDcpProfile', 'applyCustomMasks', 'liquifyCommand', 'repairCommand'] as const;
function input(overrides: Partial<ExportJobInput> = {}): ExportJobInput {
  const ui = createDefaultCustomMaskUiState();
  ui.document.slots[0].components.push({ operation: 'add', geometry: {
    kind: 'color-range', colorSpace: 'linear-srgb', rgb: [0.4, 0.2, 0.1],
    tolerance: 0.25, feather: 0.5, density: 1,
  } });
  const { docJson, cropJson } = serializeCustomMaskDocumentForCrop(ui.document, {
    rect: { x: 0, y: 0, width: 1, height: 1 }, aspect: { kind: 'free' },
    quarterTurns: 0, straighten: 2, flipH: false, flipV: false,
  });
  return {
    photoPath: path.join(qaDir, 'fixtures/portrait.raw'), outDir: path.join(qaDir, 'outputs'),
    format: 'jpg', quality: 93, paramsJson: '{"exposure":0.5,"profileAmount":65}',
    curvesJson: '{"rgb":[[0,0],[1,1]]}', localCurvesJson: '{"102":{"rgb":[[0,0],[1,1]]}}',
    dcpProfilePath: path.join(qaDir, 'fixtures/camera.dcp'),
    customMasksDocJson: docJson, customMasksCropJson: cropJson,
    manualLiquify: '{"version":1,"pinEdges":true,"dabs":[]}',
    manualRepair: '{"version":2,"ops":[]}', ...overrides,
  };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function makeBridge() {
  return {
    cancel: vi.fn<NativeBridge['cancel']>(), resetCancellation: vi.fn<NativeBridge['resetCancellation']>(),
    clearProgress: vi.fn<NativeBridge['clearProgress']>(),
    getProgress: vi.fn<NativeBridge['getProgress']>().mockReturnValue(null),
    close: vi.fn<NativeBridge['close']>().mockResolvedValue(true),
    loadPhoto: vi.fn<NativeBridge['loadPhoto']>().mockResolvedValue(null),
    setDcpProfile: vi.fn<NativeBridge['setDcpProfile']>().mockResolvedValue(true),
    applyCustomMasks: vi.fn<NativeBridge['applyCustomMasks']>().mockResolvedValue(true),
    liquifyCommand: vi.fn<NativeBridge['liquifyCommand']>().mockResolvedValue('{}'),
    repairCommand: vi.fn<NativeBridge['repairCommand']>().mockResolvedValue('{}'),
    exportPhoto: vi.fn<NativeBridge['exportPhoto']>().mockImplementation(async (outPath) => ({ outPath, ...exportResult })),
    trimIdleResources: vi.fn<NativeBridge['trimIdleResources']>().mockResolvedValue(true),
    gpuBudgetSnapshotJson: vi.fn<NativeBridge['gpuBudgetSnapshotJson']>().mockResolvedValue('{"pressureTrimRequested":false}'),
    scheduleRawWindow: vi.fn<NativeBridge['scheduleRawWindow']>().mockReturnValue(true),
  };
}
let queue: typeof import('../../electron-src/exportQueue').exportQueue;
let bridge: ReturnType<typeof makeBridge>;
let second: ReturnType<typeof makeBridge>;
let tempDir: string | undefined;
function nextBatch() {
  return new Promise<ExportQueueSnapshot>((resolve) => {
    mocks.send.mockImplementation((channel: string, snapshot: ExportQueueSnapshot) => {
      if (channel === 'pm:export:event' && snapshot.batchCompleted) resolve(snapshot);
    });
  });
}
beforeEach(async () => {
  fs.mkdirSync(qaDir, { recursive: true });
  vi.useFakeTimers(); vi.resetModules(); mocks.send.mockReset(); mocks.createBridgeInstance.mockReset();
  bridge = makeBridge(); second = makeBridge();
  mocks.createBridgeInstance.mockReturnValueOnce(bridge).mockReturnValueOnce(second);
  ({ exportQueue: queue } = await import('../../electron-src/exportQueue'));
});
afterEach(async () => {
  try {
    await queue?.shutdown();
    expect(vi.getTimerCount()).toBe(0);
  } finally {
    vi.useRealTimers();
    if (tempDir) fs.rmSync(tempDir, { recursive: true, force: true });
    tempDir = undefined;
  }
});

describe('background export snapshot replay (mock native, not GUI acceptance)', () => {
  it('replays DCP, masks and manual state on a single persistent worker Bridge until shutdown', async () => {
    const job = input(); const completed = nextBatch();
    expect(queue.enqueue([job]).items[0]).toMatchObject({ status: 'running', progress: 0.04 });
    const final = await completed; const item = final.items[0];
    expect(mocks.createBridgeInstance).toHaveBeenCalledExactlyOnceWith({ pipelineCacheSlot: 'worker' });
    expect(bridge.loadPhoto).toHaveBeenCalledExactlyOnceWith(job.photoPath);
    expect(bridge.setDcpProfile).toHaveBeenCalledExactlyOnceWith(job.dcpProfilePath, 65);
    expect(bridge.applyCustomMasks).toHaveBeenCalledExactlyOnceWith(job.customMasksDocJson, job.customMasksCropJson);
    expect(bridge.liquifyCommand).toHaveBeenCalledExactlyOnceWith(JSON.stringify({ action: 'importState', state: job.manualLiquify }));
    expect(bridge.repairCommand).toHaveBeenCalledExactlyOnceWith(JSON.stringify({ action: 'importState', state: job.manualRepair }));
    expect(bridge.exportPhoto).toHaveBeenCalledExactlyOnceWith(item.outPath, job.paramsJson, job.curvesJson,
      job.localCurvesJson, job.format, job.quality, job.dcpProfilePath);
    const methods = ['resetCancellation', 'clearProgress', ...replayMethods, 'exportPhoto'] as const;
    const order = methods.map((m) => bridge[m].mock.invocationCallOrder[0]);
    expect(order).toEqual([...order].sort((a, b) => a - b));
    expect(item).toMatchObject({ status: 'done', progress: 1, stage: '已完成', ...exportResult });
    expect(final.batchCompleted).toEqual({ succeeded: 1, failed: 0, canceled: 0, lastOutDir: job.outDir });
    expect(queue.getSnapshot().batchCompleted).toBeNull();
    expect(bridge.close).not.toHaveBeenCalled();
    expect(queue.getWorkerState()).toBe('Ready');

    await queue.shutdown();
    expect(bridge.close).toHaveBeenCalledOnce();
    expect(queue.getWorkerState()).toBe('Closed');
  });

  it('reuses the persistent worker Bridge in FIFO order and isolates two simultaneously submitted snapshots', async () => {
    const gate = deferred<unknown>(); bridge.loadPhoto.mockReturnValueOnce(gate.promise);
    const a = input(); const b = input({ format: 'exr', paramsJson: '{"hdrEnabled":true,"hdrMaxEv":3,"exposure":2}',
      curvesJson: '[[[0,0],[1,0.8]]]', localCurvesJson: null, dcpProfilePath: null,
      customMasksDocJson: null, customMasksCropJson: null, manualLiquify: null, manualRepair: null });
    const originalA = { ...a }; const originalB = { ...b }; const completed = nextBatch();
    queue.enqueue([a, b]); a.paramsJson = '{"exposure":99}'; b.manualRepair = 'bad mutation';
    expect(bridge.loadPhoto).toHaveBeenCalledExactlyOnceWith(originalA.photoPath);
    expect(second.loadPhoto).not.toHaveBeenCalled(); gate.resolve(null);
    const final = await completed;
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(1);
    expect(bridge.loadPhoto).toHaveBeenNthCalledWith(1, originalA.photoPath);
    expect(bridge.loadPhoto).toHaveBeenNthCalledWith(2, originalB.photoPath);
    expect(bridge.applyCustomMasks).toHaveBeenCalledTimes(1);
    expect(bridge.setDcpProfile).toHaveBeenNthCalledWith(2, null, 100);
    expect(bridge.liquifyCommand).toHaveBeenNthCalledWith(2, '{"action":"importState","state":null}');
    expect(bridge.repairCommand).toHaveBeenNthCalledWith(2, '{"action":"importState","state":null}');
    for (const job of [originalA, originalB]) {
      const item = final.items.find((i) => i.format === job.format)!;
      expect(item.status).toBe('done'); expect(path.extname(item.outPath)).toBe(`.${job.format}`);
      expect(bridge.exportPhoto).toHaveBeenCalledWith(item.outPath, job.paramsJson, job.curvesJson,
        job.localCurvesJson, job.format, job.quality, job.dcpProfilePath);
    }
    expect(bridge.close).not.toHaveBeenCalled();
  });

  it.each([...replayMethods, 'exportPhoto'] as const)('%s rejection blocks that job and preserves unknown error and old target', async (method) => {
    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'pm-queue-'));
    const sentinel = path.join(tempDir, 'portrait_pm.exr'); fs.writeFileSync(sentinel, 'old destination sentinel');
    bridge[method].mockRejectedValueOnce(new Error('unknown native failure: exact detail'));
    const completed = nextBatch();
    queue.enqueue([input({ outDir: tempDir, format: 'exr', paramsJson: '{"hdrEnabled":true,"hdrMaxEv":3}' }), input()]);
    const final = await completed; const failed = final.items.find((i) => i.status === 'error')!;
    expect(failed.detail).toBe('unknown native failure: exact detail');
    expect(failed.outPath).toBe(path.join(tempDir, 'portrait_pm_2.exr'));
    expect(failed.bytesWritten).toBeUndefined(); expect(fs.readFileSync(sentinel, 'utf8')).toBe('old destination sentinel');
    expect(fs.existsSync(failed.outPath)).toBe(false);
    if (method === 'exportPhoto') {
      expect(bridge.exportPhoto).toHaveBeenCalledTimes(2);
    } else {
      expect(bridge.exportPhoto).toHaveBeenCalledTimes(1);
    }
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(1);
    expect(bridge.close).not.toHaveBeenCalled();
    expect(final.batchCompleted).toMatchObject({ succeeded: 1, failed: 1, canceled: 0 });
  });

  it.each([
    { hdrEnabled: false, hdrMaxEv: 0 },
    { hdrEnabled: true, hdrMaxEv: -0.1 },
    { hdrEnabled: true, hdrMaxEv: 5.1 },
  ])('EXR rejects invalid HDR %j without changing recipe or writing', async (params) => {
    const job = input({ format: 'exr', paramsJson: JSON.stringify(params) });
    const completed = nextBatch(); queue.enqueue([job]); const final = await completed;
    expect(final.items[0]).toMatchObject({ status: 'error', detail: expect.stringContaining('HDR') });
    expect(bridge.exportPhoto).not.toHaveBeenCalled();
    expect(job.paramsJson).toBe(JSON.stringify(params));
  });

  it('exports enabled HDR at valid 0 EV into a missing default directory without changing the recipe', async () => {
    tempDir = fs.mkdtempSync(path.join(qaDir, 'default-output-'));
    const paramsJson = '{"hdrEnabled":true,"hdrMaxEv":0}';
    const job = input({ photoPath: path.join(tempDir, 'portrait.raw'), outDir: '', format: 'exr', paramsJson });
    const outDir = path.join(tempDir, 'pixelmaster_export');
    expect(fs.existsSync(outDir)).toBe(false);
    bridge.exportPhoto.mockImplementationOnce(async (outPath) => {
      fs.writeFileSync(outPath, 'mock export');
      return { outPath, ...exportResult };
    });
    const completed = nextBatch(); queue.enqueue([job]);
    const final = await completed;
    expect(final.items[0]).toMatchObject({ status: 'done', outDir, outPath: path.join(outDir, 'portrait_pm.exr') });
    expect(fs.readFileSync(final.items[0].outPath, 'utf8')).toBe('mock export');
    expect(bridge.exportPhoto).toHaveBeenCalledExactlyOnceWith(final.items[0].outPath, paramsJson, job.curvesJson,
      job.localCurvesJson, job.format, job.quality, job.dcpProfilePath);
    expect(bridge.close).not.toHaveBeenCalled();
  });

  it('reports directory creation failure, preserves the blocking file and continues FIFO export', async () => {
    tempDir = fs.mkdtempSync(path.join(qaDir, 'blocked-output-'));
    const outDir = path.join(tempDir, 'pixelmaster_export');
    fs.writeFileSync(outDir, 'old destination sentinel');
    const completed = nextBatch(); queue.enqueue([input({ outDir }), input()]);
    const final = await completed; const failed = final.items.find((i) => i.status === 'error')!;
    expect(failed.detail).toContain('EEXIST'); expect(failed.bytesWritten).toBeUndefined();
    expect(failed.detail).toContain(outDir);
    expect(fs.readFileSync(outDir, 'utf8')).toBe('old destination sentinel');
    expect(bridge.exportPhoto).toHaveBeenCalledTimes(1);
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(1);
    expect(final.batchCompleted).toMatchObject({ succeeded: 1, failed: 1, canceled: 0 });
  });

  it('keeps the default directory absent when canceled before export', async () => {
    tempDir = fs.mkdtempSync(path.join(qaDir, 'canceled-output-'));
    const started = deferred<void>(); const pending = deferred<string>();
    bridge.repairCommand.mockImplementationOnce(() => { started.resolve(); return pending.promise; });
    const completed = nextBatch();
    const id = queue.enqueue([input({ photoPath: path.join(tempDir, 'portrait.raw'), outDir: '' })]).items[0].id;
    await started.promise; queue.cancel(id); pending.resolve('{}');
    const final = await completed;
    expect(final.items[0].status).toBe('canceled');
    expect(fs.existsSync(path.join(tempDir, 'pixelmaster_export'))).toBe(false);
    expect(bridge.exportPhoto).not.toHaveBeenCalled();
    expect(bridge.close).not.toHaveBeenCalled();
    expect(final.batchCompleted).toMatchObject({ succeeded: 0, failed: 0, canceled: 1 });
  });

  it('rejects malformed recipe before native export', async () => {
    const completed = nextBatch(); queue.enqueue([input({ paramsJson: '{bad' })]);
    const final = await completed;
    expect(final.items[0].status).toBe('error'); expect(bridge.exportPhoto).not.toHaveBeenCalled();
  });

  it('keeps cancellation visible while native progress arrives and waits for native rejection', async () => {
    const started = deferred<void>(); const pending = deferred<unknown>();
    bridge.exportPhoto.mockImplementationOnce(() => { started.resolve(); return pending.promise; });
    const completed = nextBatch(); const initial = queue.enqueue([input(), input({ format: 'png' })]);
    const running = initial.items.find((i) => i.status === 'running')!;
    const queued = initial.items.find((i) => i.status === 'queued')!;
    await started.promise;
    bridge.getProgress.mockReturnValue({ operation: 'export', stage: 'render', fraction: 0.5, seq: 1 } satisfies NativeProgressSnapshot);
    vi.advanceTimersByTime(120); const progress = queue.getSnapshot().items.find((i) => i.id === running.id)!.progress;
    queue.cancel(running.id); queue.cancel(queued.id);
    bridge.getProgress.mockReturnValue({ operation: 'export', stage: 'encode', fraction: 0.9, seq: 2 });
    vi.advanceTimersByTime(120);
    expect(queue.getSnapshot().items.find((i) => i.id === running.id)).toMatchObject({ status: 'running', stage: '正在取消...', progress });
    pending.reject(new Error('SDK operation cancelled'));
    const final = await completed;
    expect(final.items.every((i) => i.status === 'canceled')).toBe(true);
    expect(bridge.loadPhoto).toHaveBeenCalledTimes(1);
    expect(final.batchCompleted).toMatchObject({ succeeded: 0, failed: 0, canceled: 2 });
  });

  it.each([
    Object.assign(new Error('  SDK operation cancelled  '), { code: 'GenericFailure' }),
    Object.assign(new Error('generation-specific cancellation detail'), { code: 'Cancelled' }),
  ])('recognizes exact legacy or typed cancellation: %s', async (error) => {
    bridge.exportPhoto.mockRejectedValueOnce(error);
    const completed = nextBatch(); queue.enqueue([input()]);
    expect((await completed).items[0]).toMatchObject({ status: 'canceled', detail: '已取消导出' });
    expect(bridge.close).not.toHaveBeenCalled();
  });

  it('keeps codec errors containing SDK operation cancelled as errors with the original detail', async () => {
    const detail = 'codec failed: SDK operation cancelled text inside image metadata';
    bridge.exportPhoto.mockRejectedValueOnce(Object.assign(new Error(detail), { code: 'GenericFailure' }));
    const completed = nextBatch(); queue.enqueue([input()]);
    expect((await completed).items[0]).toMatchObject({ status: 'error', detail });
    expect(bridge.close).not.toHaveBeenCalled();
  });

  it('reports committed native success even if cancellation arrived too late', async () => {
    const started = deferred<void>(); const pending = deferred<unknown>();
    bridge.exportPhoto.mockImplementationOnce(() => { started.resolve(); return pending.promise; });
    const completed = nextBatch(); const id = queue.enqueue([input()]).items[0].id;
    await started.promise; queue.cancel(id); pending.resolve(exportResult);
    expect((await completed).items[0]).toMatchObject({ status: 'done', progress: 1 });
  });

  it('does not disguise unrelated native failure as a canceled result', async () => {
    const started = deferred<void>(); const pending = deferred<string>();
    bridge.repairCommand.mockImplementationOnce(() => { started.resolve(); return pending.promise; });
    const completed = nextBatch(); const id = queue.enqueue([input()]).items[0].id;
    await started.promise; queue.cancel(id); pending.reject(new Error('invalid saved repair state'));
    expect((await completed).items[0]).toMatchObject({ status: 'error', detail: 'invalid saved repair state' });
  });

  it('transitions Ready -> IdleTrimmed at 30s idle and immediately trims under GPU pressure', async () => {
    const completed = nextBatch();
    queue.enqueue([input()]);
    await completed;
    expect(queue.getWorkerState()).toBe('Ready');
    expect(bridge.trimIdleResources).not.toHaveBeenCalled();

    vi.advanceTimersByTime(29_999);
    await vi.runAllTicks();
    expect(queue.getWorkerState()).toBe('Ready');

    vi.advanceTimersByTime(1);
    await Promise.resolve();
    await Promise.resolve();
    expect(bridge.trimIdleResources).toHaveBeenCalledExactlyOnceWith(true);
    expect(queue.getWorkerState()).toBe('IdleTrimmed');

    // Next batch with GPU pressure trims immediately without waiting 30s
    bridge.gpuBudgetSnapshotJson.mockResolvedValueOnce('{"pressureTrimRequested":true}');
    const secondDone = nextBatch();
    queue.enqueue([input({ format: 'png' })]);
    await secondDone;
    expect(bridge.trimIdleResources).toHaveBeenCalledTimes(2);
    expect(queue.getWorkerState()).toBe('IdleTrimmed');
  });

  it('prioritizes Export over SyncPrebake and prefetches at most 1 distinct next source', async () => {
    const gate = deferred<unknown>();
    const order: string[] = [];
    bridge.exportPhoto.mockImplementationOnce(async () => {
      await gate.promise;
      order.push('export_p1');
      return { outPath: 'p1.jpg', ...exportResult };
    });

    const firstDone = nextBatch();
    queue.enqueue([
      input({ photoPath: path.join(qaDir, 'fixtures/p1.raw') }),
      input({ photoPath: path.join(qaDir, 'fixtures/p2.raw') }),
    ]);

    const bgPromise = queue.runBackgroundWorkerTask(async () => {
      order.push('syncPrebake');
      return true;
    });
    expect(bridge.scheduleRawWindow).toHaveBeenCalledExactlyOnceWith(
      [path.join(qaDir, 'fixtures/p2.raw')],
      0,
    );

    bridge.exportPhoto.mockImplementationOnce(async (outPath) => {
      order.push('export_p2');
      return { outPath, ...exportResult };
    });
    gate.resolve({ outPath: 'p1.jpg', ...exportResult });
    await firstDone;
    await bgPromise;
    expect(order).toEqual(['export_p1', 'export_p2', 'syncPrebake']);
  });

  it('rebuilds worker Bridge at most once on pre-commit DeviceLost and never retries CUDA errors', async () => {
    bridge.exportPhoto.mockRejectedValueOnce(new Error('GpuDeviceLost: surface lost'));
    const done1 = nextBatch();
    queue.enqueue([input()]);
    const snap1 = await done1;
    expect(snap1.items[0].status).toBe('done');
    expect(bridge.close).toHaveBeenCalledOnce();
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(2);
    expect(second.exportPhoto).toHaveBeenCalledOnce();

    // Non-device-lost CUDA error is NOT retried
    second.exportPhoto.mockRejectedValueOnce(new Error('Cuda execution provider OOM'));
    const done2 = nextBatch();
    queue.enqueue([input()]);
    const snap2 = await done2;
    expect(snap2.items[0]).toMatchObject({ status: 'error', detail: 'Cuda execution provider OOM' });
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(2);

    // Exhausting max 1 DeviceLost retry transitions to Failed cleanly
    const third = makeBridge();
    mocks.createBridgeInstance.mockReturnValueOnce(third);
    second.exportPhoto.mockRejectedValueOnce(new Error('GpuDeviceLost: device is lost'));
    third.exportPhoto.mockRejectedValueOnce(new Error('GpuDeviceLost: device is lost'));
    const done3 = nextBatch();
    queue.enqueue([input()]);
    const snap3 = await done3;
    expect(snap3.items[0].status).toBe('error');
    expect(queue.getWorkerState()).toBe('Failed');
    expect(mocks.createBridgeInstance).toHaveBeenCalledTimes(3);
  });
});
