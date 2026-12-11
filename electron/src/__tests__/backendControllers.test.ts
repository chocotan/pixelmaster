import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ExportJobInput } from '../../electron-src/exportQueue';
import type { RenderViewportRequest } from '../../electron-src/renderProtocol';
import { ExportController } from '../../electron-src/controllers/ExportController';
import { RenderController } from '../../electron-src/controllers/RenderController';
import type { TraceOperation } from '../../electron-src/controllers/ControllerPorts';

const mocks = vi.hoisted(() => ({
  handle: vi.fn(),
  bridge: {
    renderViewport: vi.fn(), renderPreview: vi.fn(), renderRegion: vi.fn(), renderCropPreview: vi.fn(),
    computeGlobalHistogram: vi.fn(), cancel: vi.fn(), exportPhoto: vi.fn(),
  },
  queue: {
    enqueue: vi.fn(), cancel: vi.fn(), cancelAll: vi.fn(), clearFinished: vi.fn(), getSnapshot: vi.fn(),
  },
  logger: { info: vi.fn(), warn: vi.fn() },
  traces: [] as { category: string; action: string; detail: unknown; threshold?: number }[],
}));
vi.mock('electron', () => ({ ipcMain: { handle: mocks.handle, on: vi.fn() }, dialog: {}, shell: {} }));
vi.mock('../../electron-src/nativeBridge', () => ({
  ensureBridge: () => ({ bridge: mocks.bridge }),
  bufferToUint8Array: (b: Buffer) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
}));
vi.mock('../../electron-src/exportQueue', () => ({ exportQueue: mocks.queue }));
vi.mock('../../electron-src/appLogger', () => ({
  appLogger: mocks.logger,
  traceOp: (async (category, action, run, meta, threshold) => {
    const result = await run();
    mocks.traces.push({ category, action, detail: meta?.(result, 20), threshold });
    return result;
  }) satisfies TraceOperation,
}));
import { traceOp } from '../../electron-src/appLogger';
import { registerIpc } from '../../electron-src/ipcHandlers';

const version = { traceId: 7, photoEpoch: 2, recipeRevision: 3, geometryRevision: 4 };
const recipe = { paramsJson: '{"exposure":0.3}', curvesJson: '[1]', localCurvesJson: '[2]' };
const timings = { backendWallMs: 4, totalNativeMs: 8, lockWaitMs: 3, schedulerWaitMs: 2 };
function route(channel: string) {
  return mocks.handle.mock.calls.find(([name]) => name === channel)![1] as (...args: unknown[]) => unknown;
}
function job(): ExportJobInput {
  return {
    photoPath: '/photos/a.jpg', outDir: '/exports', format: 'jpg', quality: 95, ...recipe,
    dcpProfilePath: '/profiles/a.dcp', customMasksDocJson: '{"slots":[]}', customMasksCropJson: '{}',
    manualLiquify: 'saved-liquify', manualRepair: 'saved-repair',
  };
}
beforeEach(() => {
  vi.resetAllMocks();
  mocks.traces.length = 0;
  registerIpc();
});

describe('backend render controllers and legacy IPC delegates', () => {
  it('passes legacy preview arguments and all trace/result fields without receiving the IPC event', async () => {
    const bytes = Buffer.from([99, 1, 2, 3, 4, 99]).subarray(1, 5);
    mocks.bridge.renderPreview.mockResolvedValue({ width: 1, height: 1, rgba: bytes, gpuMs: 4, timings,
      histR: [1], histG: [2], histB: [3], histLuma: [4] });
    const output = await route('pm:renderPreview')({ sender: 'must not be forwarded' }, {
      ...version, ...recipe, maxWidth: 300, maxHeight: 200, neutralCompare: true, interactive: true,
    });
    expect(mocks.bridge.renderPreview).toHaveBeenCalledExactlyOnceWith(
      recipe.paramsJson, recipe.curvesJson, recipe.localCurvesJson, 300, 200, true, true, undefined,
    );
    expect(output).toEqual({ ...version, width: 1, height: 1, rgba: new Uint8Array([1, 2, 3, 4]),
      gpuMs: 4, timings, histR: [1], histG: [2], histB: [3], histLuma: [4] });
    expect(mocks.traces).toEqual([{ category: 'RENDER', action: 'preview_draft', threshold: 35,
      detail: { ...version, req: '300x200', out: '1x1', backendWallMs: 4, nativeTimings: timings,
        overheadMs: 7, neutral: true } }]);
  });

  it('preserves region argument defaults, explicit output dimensions, and result geometry', async () => {
    mocks.bridge.renderRegion.mockResolvedValue({ originX: 3, originY: 4, width: 30, height: 40,
      fullWidth: 300, fullHeight: 400, rgba: Buffer.alloc(4), gpuMs: 4, timings });
    const req = { ...version, ...recipe, originX: 3, originY: 4, width: 30, height: 40, neutralCompare: false };
    expect(await route('pm:renderRegion')(null, req)).toMatchObject({
      ...version, originX: 3, originY: 4, width: 30, height: 40, pixelWidth: 30, pixelHeight: 40,
      fullWidth: 300, fullHeight: 400, timings,
    });
    expect(mocks.bridge.renderRegion).toHaveBeenLastCalledWith(
      recipe.paramsJson, recipe.curvesJson, recipe.localCurvesJson, 3, 4, 30, 40, false, false, null, null,
    );
    expect(mocks.traces[0]).toEqual({ category: 'RENDER', action: 'region_settled', threshold: 180,
      detail: { ...version, rect: '3,4,30x40', backendWallMs: 4, nativeTimings: timings, overheadMs: 7 } });
    await route('pm:renderRegion')(null, { ...req, interactive: true, outputWidth: 15, outputHeight: 20 });
    expect(mocks.bridge.renderRegion).toHaveBeenLastCalledWith(
      recipe.paramsJson, recipe.curvesJson, recipe.localCurvesJson, 3, 4, 30, 40, false, true, 15, 20,
    );
    expect(mocks.traces[1]).toMatchObject({ action: 'region_draft', threshold: 40 });
  });

  it('validates identities before acquiring an injected native service and preserves native failures', async () => {
    const acquire = vi.fn();
    const controller = new RenderController({
      withBridgeReset: (run) => { acquire(); return run(mocks.bridge); }, traceOp, logger: mocks.logger,
    });
    const viewport: RenderViewportRequest = { ...recipe, neutralCompare: false, outputWidth: 10, outputHeight: 20 };
    await expect(controller.renderViewport({ ...viewport, viewportSeq: -1 })).rejects.toThrow('invalid render viewportSeq');
    await expect(controller.computeGlobalHistogram({ ...recipe, intentSeq: 0.5 })).rejects.toThrow('invalid render intentSeq');
    await expect(controller.renderPreview({ ...recipe, traceId: -1, maxWidth: 10, maxHeight: 20, neutralCompare: false })).rejects.toThrow('invalid render traceId');
    await expect(controller.renderRegion({ ...recipe, photoEpoch: NaN, originX: 0, originY: 0, width: 10, height: 20, neutralCompare: false })).rejects.toThrow('invalid render photoEpoch');
    expect(acquire).not.toHaveBeenCalled();
    const failure = Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
    mocks.bridge.renderViewport.mockRejectedValueOnce(failure);
    await expect(controller.renderViewport(viewport)).rejects.toBe(failure);
    mocks.bridge.computeGlobalHistogram.mockRejectedValueOnce(failure);
    await expect(controller.computeGlobalHistogram(recipe)).rejects.toBe(failure);
    expect(route('pm:cancelRender')(null)).toBe(true);
    expect(mocks.bridge.cancel).toHaveBeenCalledOnce();
    expect(mocks.logger.info).toHaveBeenCalledWith('RENDER', 'cancel_requested');
  });

  it('retains viewport trace identity, quality, default role, and independent histogram result mapping', async () => {
    mocks.bridge.renderCropPreview.mockResolvedValue({ originX: 0, originY: 0, width: 100, height: 200,
      fullWidth: 100, fullHeight: 200, pixelWidth: 10, pixelHeight: 20,
      rgba: Buffer.alloc(4), gpuMs: 4, timings });
    const identities = { ...version, intentSeq: 5, viewportSeq: 6 };
    const output = await route('pm:renderViewport')(null, { ...identities, ...recipe,
      neutralCompare: false, uncropped: true, outputWidth: 10, outputHeight: 20, fullWidth: 100, fullHeight: 200 });
    expect(output).toMatchObject({ ...identities, role: 'uncropped', quality: 'exact' });
    expect(mocks.bridge.renderCropPreview).toHaveBeenCalledExactlyOnceWith(recipe.paramsJson, recipe.curvesJson, recipe.localCurvesJson, 10, 20, false);
    expect(mocks.bridge.renderViewport).not.toHaveBeenCalled();
    expect(mocks.traces[0]).toEqual({ category: 'RENDER', action: 'viewport_settled', threshold: 150,
      detail: { ...identities, role: 'uncropped', quality: 'exact', rect: '0,0,100x200', out: '10x20',
        backendWallMs: 4, overheadMs: 7 } });
    const hist = { histR: [1], histG: [2], histB: [3], histLuma: [4], gpuMs: 4, timings };
    mocks.bridge.computeGlobalHistogram.mockResolvedValueOnce(hist);
    expect(await route('pm:computeGlobalHistogram')(null, { ...identities, ...recipe })).toEqual({ ...identities, ...hist });
    expect(mocks.bridge.computeGlobalHistogram).toHaveBeenCalledWith(recipe.paramsJson, '[1]', '[2]', 512);
    expect(mocks.traces[1]).toEqual({ category: 'RENDER', action: 'global_histogram', threshold: 120,
      detail: { ...identities, bins: 1, neutral: false } });
  });
});

describe('backend export controller and legacy IPC delegates', () => {
  it('keeps single-export arguments, trace callback and native error identity', async () => {
    const req = { ...recipe, outPath: '/exports/a.jpg', format: 'jpg', quality: 88 };
    const result = { bytesWritten: 42 };
    mocks.bridge.exportPhoto.mockResolvedValueOnce(result);
    expect(await route('pm:exportPhoto')(null, req)).toBe(result);
    expect(mocks.bridge.exportPhoto).toHaveBeenCalledExactlyOnceWith('/exports/a.jpg', recipe.paramsJson, '[1]', '[2]', 'jpg', 88, null);
    expect(mocks.traces).toEqual([{ category: 'EXPORT', action: 'export_photo', threshold: undefined,
      detail: { file: 'a.jpg', format: 'jpg', quality: 88 } }]);
    const failure = new Error('ENOSPC');
    mocks.bridge.exportPhoto.mockRejectedValueOnce(failure);
    await expect(route('pm:exportPhoto')(null, { ...req, dcpProfilePath: '/profiles/a.dcp' })).rejects.toBe(failure);
    expect(mocks.bridge.exportPhoto).toHaveBeenLastCalledWith('/exports/a.jpg', recipe.paramsJson, '[1]', '[2]', 'jpg', 88, '/profiles/a.dcp');
  });

  it('freezes a separate recipe for each queued job before any later edits', () => {
    const first = job();
    const second = { ...job(), paramsJson: '{"exposure":1}', manualRepair: 'other-repair' };
    const jobs = [first, second];
    route('pm:export:enqueue')(null, jobs);
    const snapshots = mocks.queue.enqueue.mock.calls[0][0] as ExportJobInput[];
    expect(snapshots).not.toBe(jobs);
    expect(snapshots).toEqual(jobs);
    expect(snapshots.every(Object.isFrozen)).toBe(true);
    Object.assign(first, { paramsJson: '{"exposure":99}', curvesJson: 'edited-curves',
      customMasksDocJson: 'edited-mask', dcpProfilePath: 'edited-dcp', manualLiquify: 'edited-liquify' });
    jobs.reverse();
    expect(snapshots[0]).toEqual(job());
    expect(snapshots[1]).toMatchObject({ paramsJson: '{"exposure":1}', manualRepair: 'other-repair' });
    expect(mocks.bridge.exportPhoto).not.toHaveBeenCalled();
  });

  it('delegates all queue state/cancel calls and preserves queue validation errors', () => {
    const state = { items: [], activeCount: 1, doneCount: 2, errorCount: 3 };
    for (const method of Object.values(mocks.queue)) method.mockReturnValue(state);
    expect(route('pm:export:enqueue')(null, [job()])).toBe(state);
    expect(route('pm:export:cancel')(null, 'exp-1')).toBe(state);
    expect(mocks.queue.cancel).toHaveBeenCalledExactlyOnceWith('exp-1');
    expect(route('pm:export:cancelAll')(null)).toBe(state);
    expect(mocks.queue.cancelAll).toHaveBeenCalledExactlyOnceWith();
    expect(route('pm:export:clearFinished')(null)).toBe(state);
    expect(mocks.queue.clearFinished).toHaveBeenCalledExactlyOnceWith();
    expect(route('pm:export:getState')(null)).toBe(state);
    expect(mocks.queue.getSnapshot).toHaveBeenCalledExactlyOnceWith();
    const failure = new Error('无效的导出任务：请检查文件、格式和保存参数。');
    mocks.queue.enqueue.mockImplementation(() => { throw failure; });
    const controller = new ExportController({ withBridgeReset: (run) => run(mocks.bridge), traceOp, queue: mocks.queue });
    for (const invalid of [null, {}, [null], [{ ...job(), quality: 0 }]]) {
      expect(() => controller.enqueue(invalid as ExportJobInput[])).toThrow(failure);
    }
  });
});
