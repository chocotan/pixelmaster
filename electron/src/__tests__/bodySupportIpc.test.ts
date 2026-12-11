import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { NativeAddon } from '../../electron-src/nativeBridge';
import type { BodySupportReport, WarpGridOutput } from '../../electron-src/renderProtocol';

const mocks = vi.hoisted(() => ({ handle: vi.fn(), computeWarpGrid: vi.fn(), liquifyWarpGrid: vi.fn() }));
vi.mock('electron', () => ({ ipcMain: { handle: mocks.handle, on: vi.fn() }, dialog: {}, shell: {} }));
vi.mock('../../electron-src/appLogger', () => ({ appLogger: {}, traceOp: (_category: string, _action: string, run: () => unknown) => run() }));
vi.mock('../../electron-src/exportQueue', () => ({ exportQueue: {} }));
vi.mock('../../electron-src/nativeBridge', () => ({
  ensureBridge: () => ({ bridge: { computeWarpGrid: mocks.computeWarpGrid, liquifyWarpGrid: mocks.liquifyWarpGrid } }),
  bufferToUint8Array: (buffer: Buffer) => new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength),
}));
import { registerIpc } from '../../electron-src/ipcHandlers';
type NativeWarp = Awaited<ReturnType<InstanceType<NativeAddon['PixelMasterBridge']>['computeWarpGrid']>>;
const bodySupport: BodySupportReport = { features: [{ featureKey: 'bodySlimInc', status: 'notApplicable',
  applied: false, reason: 'exact selected scope has no real RGB feedback fields', requestedValue: 61.5 }] };
function handler(channel: string) {
  return mocks.handle.mock.calls.find(([name]) => name === channel)![1] as (...args: unknown[]) => Promise<WarpGridOutput | null>;
}
beforeEach(() => { vi.clearAllMocks(); registerIpc(); });
describe('existing warp IPC responses', () => {
  it('preserves optional support and raw requests while copying native grid bytes', async () => {
    const native: NativeWarp = { width: 16, height: 16, data: Buffer.from([0, 1, 2, 3]), bodySupport };
    mocks.computeWarpGrid.mockResolvedValue(native);
    const output = await handler('pm:computeWarpGrid')(null, { baseParamsJson: '{}', liveParamsJson: '{"bodySlimInc":61.5}', gridW: 16, gridH: 16 });
    expect(output?.bodySupport).toEqual(bodySupport);
    expect(output?.data).toEqual(new Uint8Array([0, 1, 2, 3]));
    expect(mocks.computeWarpGrid).toHaveBeenCalledExactlyOnceWith('{}', '{"bodySlimInc":61.5}', 16, 16);
  });
  it('accepts an older backend without support', async () => {
    const native: NativeWarp = { width: 16, height: 16, data: Buffer.alloc(4) };
    mocks.computeWarpGrid.mockResolvedValue(native);
    expect((await handler('pm:computeWarpGrid')(null, { baseParamsJson: '{}', liveParamsJson: '{}' }))?.bodySupport).toBeUndefined();
  });
  it('keeps the shared manual liquify grid output valid without a body report', async () => {
    mocks.liquifyWarpGrid.mockResolvedValue({ width: 16, height: 16, data: Buffer.alloc(4) });
    expect(await handler('pm:liquifyWarpGrid')(null, 128)).toEqual({ width: 16, height: 16, data: new Uint8Array(4) });
    expect(mocks.computeWarpGrid).not.toHaveBeenCalled();
  });
});
