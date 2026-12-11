import { describe, expect, it, vi } from 'vitest';
import { RenderController } from '../../electron-src/controllers/RenderController';
import type { RenderBridge } from '../../electron-src/controllers/renderAdapter';
import type { RenderViewportRequest } from '../../electron-src/renderProtocol';

vi.mock('../../electron-src/nativeBridge', () => ({
  bufferToUint8Array: (b: Buffer) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
}));
const req: RenderViewportRequest = {
  traceId: 7, photoEpoch: 2, intentSeq: 3, geometryRevision: 4, viewportSeq: 5,
  paramsJson: '{}', curvesJson: null, localCurvesJson: null,
  neutralCompare: false, outputWidth: 1, outputHeight: 1,
};
const nativeFrame = {
  originX: 0, originY: 0, width: 1, height: 1, fullWidth: 1, fullHeight: 1,
  rgba: Buffer.from([99, 1, 2, 3, 4, 99]).subarray(1, 5), gpuMs: 2,
};
function channel() {
  let receive!: (event: { data: unknown }) => Promise<void>;
  const port = {
    on: vi.fn((_name: string, callback: typeof receive) => { receive = callback; }),
    start: vi.fn(), close: vi.fn(), postMessage: vi.fn(),
  };
  return {
    port, port1: port as unknown as Electron.MessagePortMain, port2: {} as Electron.MessagePortMain,
    send: (data: unknown) => receive({ data }),
  };
}
function setup() {
  const channels = [channel(), channel(), channel()];
  const createChannel = vi.fn();
  channels.forEach((value) => createChannel.mockReturnValueOnce(value));
  const bridge = { renderViewport: vi.fn().mockResolvedValue(nativeFrame) };
  const logger = { info: vi.fn(), warn: vi.fn() };
  const controller = new RenderController({
    withBridgeReset: (run) => run(bridge as unknown as RenderBridge),
    traceOp: async (_category, _action, run) => run(),
    logger, createViewportChannel: createChannel,
  });
  const sender = { id: 101, once: vi.fn(), postMessage: vi.fn() };
  const connect = () => controller.connectViewportPort({ sender } as unknown as Electron.IpcMainEvent);
  return { channels, bridge, logger, sender, connect };
}

describe('viewport port handler lifecycle through RenderController', () => {
  it('ignores malformed envelopes, attaches the transferred port and posts a cloned buffer payload', async () => {
    const s = setup(); s.connect();
    const ch = s.channels[0];
    expect(s.sender.postMessage).toHaveBeenCalledExactlyOnceWith('pm:viewportPort:attach', null, [ch.port2]);
    expect(ch.port.start).toHaveBeenCalledOnce();
    for (const data of [undefined, {}, { type: 'other', requestId: 1, req },
      { type: 'renderViewport', requestId: '1', req }, { type: 'renderViewport', requestId: 1 }]) {
      await ch.send(data);
    }
    expect(s.bridge.renderViewport).not.toHaveBeenCalled();
    await ch.send({ type: 'renderViewport', requestId: 11, req });
    const [message, ...transfer] = ch.port.postMessage.mock.calls[0];
    expect(transfer).toEqual([]);
    expect(message).toMatchObject({ type: 'viewportFrame', ok: true, requestId: 11,
      meta: { traceId: 7, photoEpoch: 2, intentSeq: 3, geometryRevision: 4, viewportSeq: 5,
        role: 'after', quality: 'exact', pixelWidth: 1, pixelHeight: 1 } });
    expect(message.meta).not.toHaveProperty('rgba');
    expect(new Uint8Array(message.buffer)).toEqual(new Uint8Array([1, 2, 3, 4]));
    expect(s.logger.info).toHaveBeenCalledWith('RENDER', 'viewport_port_done', expect.any(Object));
  });

  it.each([undefined, null, { features: [{ featureKey: 'longLegs', status: 'notApplicable',
    applied: false, reason: 'legs unavailable', requestedValue: 50 }] }])(
    'carries optional exact support through native viewport and port metadata: %j', async (bodySupport) => {
      const s = setup(); s.connect();
      s.bridge.renderViewport.mockResolvedValueOnce({ ...nativeFrame, bodySupport });
      await s.channels[0].send({ type: 'renderViewport', requestId: 18, req });
      const [message] = s.channels[0].port.postMessage.mock.calls[0];
      expect(message.meta.bodySupport).toEqual(bodySupport ?? null);
      expect(message.meta.role).toBe('after');
    });

  it('returns validation and native failures with the original request id and error text', async () => {
    const s = setup(); s.connect();
    const ch = s.channels[0];
    await ch.send({ type: 'renderViewport', requestId: 12, req: { ...req, intentSeq: -1 } });
    expect(s.bridge.renderViewport).not.toHaveBeenCalled();
    expect(ch.port.postMessage).toHaveBeenLastCalledWith({ type: 'viewportFrame', requestId: 12,
      ok: false, error: 'invalid render intentSeq' });
    s.bridge.renderViewport.mockRejectedValueOnce(new Error('SDK operation cancelled'));
    await ch.send({ type: 'renderViewport', requestId: 13, req });
    expect(ch.port.postMessage).toHaveBeenLastCalledWith({ type: 'viewportFrame', requestId: 13,
      ok: false, error: 'SDK operation cancelled' });
    s.bridge.renderViewport.mockRejectedValueOnce('native error text');
    await ch.send({ type: 'renderViewport', requestId: 14, req });
    expect(ch.port.postMessage).toHaveBeenLastCalledWith({ type: 'viewportFrame', requestId: 14,
      ok: false, error: 'native error text' });
    expect(s.logger.warn).toHaveBeenCalledTimes(3);
  });

  it.each(['success', 'error'] as const)('closes replaced ports and drops late %s replies without closing the replacement', async (outcome) => {
    const s = setup(); s.connect();
    const [first, second] = s.channels;
    let complete!: (value: typeof nativeFrame) => void;
    let fail!: (error: unknown) => void;
    s.bridge.renderViewport.mockImplementationOnce(() => new Promise((resolve, reject) => { complete = resolve; fail = reject; }));
    const pending = first.send({ type: 'renderViewport', requestId: 15, req });
    first.port.close.mockImplementationOnce(() => { throw new Error('stale port'); });
    s.connect();
    expect(first.port.close).toHaveBeenCalledOnce();
    const oldDestroyed = s.sender.once.mock.calls[0][1] as () => void;
    oldDestroyed();
    expect(second.port.close).not.toHaveBeenCalled();
    if (outcome === 'success') complete(nativeFrame);
    else fail(new Error('late failure'));
    await pending;
    expect(first.port.postMessage).not.toHaveBeenCalled();
    await second.send({ type: 'renderViewport', requestId: 16, req });
    expect(second.port.postMessage).toHaveBeenCalledOnce();
  });

  it('closes a destroyed sender port even if close throws and suppresses its pending response', async () => {
    const s = setup(); s.connect();
    const first = s.channels[0];
    let complete!: (value: typeof nativeFrame) => void;
    s.bridge.renderViewport.mockImplementationOnce(() => new Promise((resolve) => { complete = resolve; }));
    const pending = first.send({ type: 'renderViewport', requestId: 17, req });
    first.port.close.mockImplementationOnce(() => { throw new Error('already closed'); });
    const destroyed = s.sender.once.mock.calls[0][1] as () => void;
    expect(destroyed).not.toThrow();
    complete(nativeFrame); await pending;
    expect(first.port.close).toHaveBeenCalledOnce();
    expect(first.port.postMessage).not.toHaveBeenCalled();
  });
});
