import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { RenderViewportFrame, RenderViewportRequest } from '../../electron-src/renderProtocol';
import { nativeRequestPolicy } from '../../electron-src/renderScheduler';

const mocks = vi.hoisted(() => ({
  handle: vi.fn(),
  on: vi.fn(),
  port1PostMessage: vi.fn(),
  port2: { id: 'port2' },
  postMessage: vi.fn(),
  renderViewport: vi.fn(),
  computeGlobalHistogram: vi.fn(),
  renderRegion: vi.fn(),
  renderPreview: vi.fn(),
  computeWarpGrid: vi.fn(),
  loadPhoto: vi.fn(),
  analyzeCurrentPhoto: vi.fn(),
}));

vi.mock('electron', () => ({
  ipcMain: { handle: mocks.handle, on: mocks.on },
  MessageChannelMain: vi.fn().mockImplementation(() => ({
    port1: {
      on: vi.fn(),
      start: vi.fn(),
      close: vi.fn(),
      postMessage: mocks.port1PostMessage,
    },
    port2: mocks.port2,
  })),
  BrowserWindow: { fromWebContents: vi.fn() },
  dialog: {},
  shell: {},
}));
vi.mock('../../electron-src/appLogger', () => ({
  appLogger: { info: vi.fn(), setBackendSummary: vi.fn() },
  traceOp: (_cat: string, _act: string, run: () => unknown) => run(),
}));
vi.mock('../../electron-src/exportQueue', () => ({ exportQueue: {} }));
vi.mock('../../electron-src/nativeBridge', () => ({
  ensureBridge: () => ({
    bridge: {
      renderViewport: mocks.renderViewport,
      computeGlobalHistogram: mocks.computeGlobalHistogram,
      renderRegion: mocks.renderRegion,
      renderPreview: mocks.renderPreview,
      computeWarpGrid: mocks.computeWarpGrid,
      loadPhoto: mocks.loadPhoto,
      analyzeCurrentPhoto: mocks.analyzeCurrentPhoto,
      cancel: vi.fn(),
    },
    addon: { defaultAdjustParamsJson: () => '{}' },
  }),
  bufferToUint8Array: (b: Buffer) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
}));

import {
  executeNativeGlobalHistogram,
  executeNativeViewportRender,
  registerIpc,
} from '../../electron-src/ipcHandlers';
import { requestViewportRender } from '../viewport/viewportTransport';

function getHandle(channel: string) {
  return mocks.handle.mock.calls.find(([c]) => c === channel)?.[1] as (...args: unknown[]) => Promise<unknown>;
}

beforeEach(() => {
  vi.clearAllMocks();
  registerIpc();
});

describe('viewport IPC, MessagePort transfer, native fallback, and warp dedup', () => {
  it('dispatches pm:renderViewport through bridge.renderViewport when available and falls back cleanly when omitted', async () => {
    const req: RenderViewportRequest = {
      photoEpoch: 4,
      intentSeq: 9,
      geometryRevision: 2,
      viewportSeq: 3,
      paramsJson: '{}',
      curvesJson: null,
      localCurvesJson: null,
      role: 'after',
      neutralCompare: false,
      interactive: false,
      roi: { originX: 100, originY: 100, width: 800, height: 600 },
      outputWidth: 800,
      outputHeight: 600,
      fullWidth: 4000,
      fullHeight: 3000,
    };

    mocks.renderViewport.mockResolvedValueOnce({
      originX: 100,
      originY: 100,
      width: 800,
      height: 600,
      pixelWidth: 800,
      pixelHeight: 600,
      fullWidth: 4000,
      fullHeight: 3000,
      rgba: Buffer.alloc(800 * 600 * 4, 55),
      gpuMs: 2.5,
      timings: { totalNativeMs: 2.5 },
    });

    const res = (await getHandle('pm:renderViewport')(null, req)) as RenderViewportFrame;
    expect(mocks.renderViewport).toHaveBeenCalledOnce();
    expect(res.rgba).toHaveLength(800 * 600 * 4);
    expect(res.rgba[0]).toBe(55);
    expect(res.role).toBe('after');
    expect(res.quality).toBe('exact');

    // Legacy fallback bridge without `renderViewport` delegates to `renderRegion`
    const legacyBridge = {
      renderRegion: vi.fn(async () => ({
        originX: 100,
        originY: 100,
        width: 800,
        height: 600,
        pixelWidth: 800,
        pixelHeight: 600,
        fullWidth: 4000,
        fullHeight: 3000,
        rgba: Buffer.alloc(800 * 600 * 4, 88),
        gpuMs: 3.1,
      })),
      renderPreview: vi.fn(),
    } as unknown as Parameters<typeof executeNativeViewportRender>[0];
    const fallbackRes = await executeNativeViewportRender(legacyBridge, req);
    expect(fallbackRes.rgba[0]).toBe(88);
    expect(fallbackRes.photoEpoch).toBe(4);
    expect(fallbackRes.viewportSeq).toBe(3);
  });

  it.each([false, true])('renders complete Crop scenes through the exact native preview API (neutral=%s)', async (neutralCompare) => {
    const renderCropPreview = vi.fn(async () => ({ originX: 0, originY: 0, width: 600, height: 400,
      fullWidth: 600, fullHeight: 400, pixelWidth: 60, pixelHeight: 40, rgba: Buffer.alloc(60 * 40 * 4, 91), gpuMs: 1 }));
    const bridge = { renderCropPreview, renderViewport: vi.fn(), renderRegion: vi.fn(), renderPreview: vi.fn() } as unknown as Parameters<typeof executeNativeViewportRender>[0];
    const req: RenderViewportRequest = { photoEpoch: 1, intentSeq: 2, geometryRevision: 3, viewportSeq: 4,
      paramsJson: '{"crop":{"straighten":17}}', curvesJson: 'curves', localCurvesJson: 'locals',
      role: neutralCompare ? 'neutral' : 'uncropped', neutralCompare, uncropped: true,
      outputWidth: 60, outputHeight: 40, fullWidth: 600, fullHeight: 400, quality: 'exact' };
    const frame = await executeNativeViewportRender(bridge, req);
    expect(renderCropPreview).toHaveBeenCalledWith(req.paramsJson, 'curves', 'locals', 60, 40, neutralCompare);
    expect(bridge.renderViewport).not.toHaveBeenCalled();
    expect(frame).toMatchObject({ role: req.role, quality: 'exact', viewportSeq: 4, fullWidth: 600 });
    expect(frame.rgba[0]).toBe(91);
    await expect(executeNativeViewportRender({ ...bridge, renderCropPreview: undefined }, req)).rejects.toThrow('unavailable');
    await expect(executeNativeViewportRender(bridge, { ...req, roi: { originX: 1, originY: 0, width: 50, height: 40 } })).rejects.toThrow('complete uncropped');
    expect(nativeRequestPolicy('renderCropPreview', ['', null, null, 60, 40, neutralCompare]))
      .toMatchObject({ key: neutralCompare ? 'viewport-neutral' : 'viewport-settled', preemptible: true });
  });

  it('computes global histogram independently and falls back to skipHistogram=false renderPreview when absent', async () => {
    mocks.computeGlobalHistogram.mockResolvedValueOnce({
      histR: [1, 2],
      histG: [3, 4],
      histB: [5, 6],
      histLuma: [7, 8],
      gpuMs: 1.2,
    });
    const out = await getHandle('pm:computeGlobalHistogram')(null, {
      photoEpoch: 2,
      intentSeq: 5,
      geometryRevision: 1,
      paramsJson: '{}',
      curvesJson: null,
      localCurvesJson: null,
      neutralCompare: false,
      maxEdge: 512,
    });
    expect(out).toMatchObject({ histR: [1, 2], histLuma: [7, 8] });

    const legacyBridge = {
      renderPreview: vi.fn(async () => ({
        width: 256,
        height: 256,
        data: Buffer.alloc(4),
        gpuMs: 2,
        histR: [10],
        histG: [20],
        histB: [30],
        histLuma: [40],
      })),
    } as unknown as Parameters<typeof executeNativeGlobalHistogram>[0];
    const fallbackHist = await executeNativeGlobalHistogram(legacyBridge, {
      photoEpoch: 2,
      intentSeq: 5,
      geometryRevision: 1,
      paramsJson: '{}',
      curvesJson: null,
      localCurvesJson: null,
      maxEdge: 512,
    });
    expect(fallbackHist.histLuma).toEqual([40]);
    expect(legacyBridge.renderPreview).toHaveBeenCalledWith('{}', null, null, 512, 512, false, false, false);
  });

  it('posts an ArrayBuffer payload via viewportPort MessageChannelMain -> window.postMessage and falls back to invoke when unattached', async () => {
    const connectCall = mocks.on.mock.calls.find(([c]) => c === 'pm:viewportPort:connect');
    expect(connectCall).toBeDefined();
    const onConnect = connectCall![1] as (e: { sender: { id: number; postMessage: typeof mocks.postMessage } }) => void;

    let portMessageHandler: ((ev: { data: { type?: string; requestId: number; req: RenderViewportRequest } }) => Promise<void> | void) | null = null;
    const fakeMainPort = {
      on: vi.fn((evt: string, fn: (ev: { data: { type?: string; requestId: number; req: RenderViewportRequest } }) => Promise<void> | void) => {
        if (evt === 'message') portMessageHandler = fn;
      }),
      start: vi.fn(),
      close: vi.fn(),
      postMessage: mocks.port1PostMessage,
    };
    const MessageChannelCtor = (await import('electron')).MessageChannelMain as unknown as ReturnType<typeof vi.fn>;
    MessageChannelCtor.mockImplementationOnce(() => ({ port1: fakeMainPort, port2: mocks.port2 }));
    registerIpc();

    const updatedConnect = mocks.on.mock.calls.filter(([c]) => c === 'pm:viewportPort:connect').pop()![1] as (
      e: { sender: { id: number; once: ReturnType<typeof vi.fn>; postMessage: typeof mocks.postMessage } },
    ) => void;
    updatedConnect({ sender: { id: 101, once: vi.fn(), postMessage: mocks.postMessage } });
    expect(mocks.postMessage).toHaveBeenCalledWith('pm:viewportPort:attach', null, [mocks.port2]);

    mocks.renderViewport.mockResolvedValueOnce({
      originX: 0,
      originY: 0,
      width: 64,
      height: 64,
      pixelWidth: 64,
      pixelHeight: 64,
      fullWidth: 64,
      fullHeight: 64,
      rgba: Buffer.alloc(64 * 64 * 4, 144),
      gpuMs: 1.5,
    });
    await portMessageHandler!({
      data: {
        type: 'renderViewport',
        requestId: 77,
        req: {
          photoEpoch: 1,
          intentSeq: 1,
          geometryRevision: 0,
          viewportSeq: 1,
          paramsJson: '{}',
          curvesJson: null,
          localCurvesJson: null,
          neutralCompare: false,
          outputWidth: 64,
          outputHeight: 64,
        },
      },
    });
    expect(mocks.port1PostMessage).toHaveBeenCalledOnce();
    const sentMsg = mocks.port1PostMessage.mock.calls[0][0] as {
      ok: boolean;
      requestId: number;
      buffer: ArrayBuffer;
      meta: { pixelWidth: number };
    };
    expect(sentMsg.ok).toBe(true);
    expect(sentMsg.requestId).toBe(77);
    expect(sentMsg.buffer).toBeInstanceOf(ArrayBuffer);
    expect(new Uint8Array(sentMsg.buffer)[0]).toBe(144);

    // Renderer transport path when MessagePort is unattached falls back to renderViewport invoke cleanly
    const mockInvokeViewport = vi.fn(async (req: RenderViewportRequest): Promise<RenderViewportFrame> => ({
      ...req,
      role: 'after',
      quality: 'exact',
      originX: 0,
      originY: 0,
      width: 32,
      height: 32,
      pixelWidth: 32,
      pixelHeight: 32,
      fullWidth: 32,
      fullHeight: 32,
      rgba: new Uint8Array(32 * 32 * 4).fill(99),
      gpuMs: 1,
    }));
    vi.stubGlobal('window', {
      pixelmaster: {
        requestViewportTransfer: () => false,
        renderViewport: mockInvokeViewport,
      },
    });
    const transported = await requestViewportRender({
      photoEpoch: 1,
      intentSeq: 1,
      geometryRevision: 0,
      viewportSeq: 1,
      paramsJson: '{}',
      curvesJson: null,
      localCurvesJson: null,
      neutralCompare: false,
      outputWidth: 32,
      outputHeight: 32,
    });
    expect(mockInvokeViewport).toHaveBeenCalledOnce();
    expect(transported.rgba[0]).toBe(99);
    vi.unstubAllGlobals();
  });

  it('deduplicates concurrent pm:computeWarpGrid calls and clears cache on pm:loadPhoto', async () => {
    mocks.computeWarpGrid.mockImplementation(async () => ({
      width: 16,
      height: 16,
      data: Buffer.alloc(16 * 16 * 2 * 4, 3),
    }));
    const h = getHandle('pm:computeWarpGrid');
    const [r1, r2] = await Promise.all([
      h(null, { baseParamsJson: '{}', liveParamsJson: '{"faceSlim":10}', gridW: 16, gridH: 16 }),
      h(null, { baseParamsJson: '{}', liveParamsJson: '{"faceSlim":10}', gridW: 16, gridH: 16 }),
    ]);
    expect(mocks.computeWarpGrid).toHaveBeenCalledTimes(1);
    expect(r1).toEqual(r2);

    mocks.loadPhoto.mockResolvedValue({ width: 100, height: 100, isRaw: false, format: 'JPG' });
    await getHandle('pm:loadPhoto')(null, '/tmp/next.jpg');
    await h(null, { baseParamsJson: '{}', liveParamsJson: '{"faceSlim":10}', gridW: 16, gridH: 16 });
    expect(mocks.computeWarpGrid).toHaveBeenCalledTimes(2);
  });

  it('applies exact scheduler policies for renderViewport and computeGlobalHistogram', () => {
    expect(nativeRequestPolicy('renderViewport', ['{}', null, null, 0, 0, 100, 100, 100, 100, false, true])).toEqual({
      key: 'viewport-draft',
      priority: 0,
    });
    expect(nativeRequestPolicy('renderViewport', ['{}', null, null, 0, 0, 100, 100, 100, 100, true, false])).toEqual({
      key: 'viewport-neutral',
      priority: 55,
      preemptible: true,
    });
    expect(nativeRequestPolicy('renderViewport', ['{}', null, null, 0, 0, 100, 100, 100, 100, true, true])).toEqual({
      key: 'viewport-neutral',
      priority: 5,
    });
    expect(nativeRequestPolicy('renderViewport', ['{}', null, null, 0, 0, 100, 100, 100, 100, false, false])).toEqual({
      key: 'viewport-settled',
      priority: 25,
      preemptible: true,
    });
    expect(nativeRequestPolicy('computeGlobalHistogram', [{}])).toEqual({
      key: 'global-histogram',
      priority: 65,
      preemptible: true,
    });
  });
});
