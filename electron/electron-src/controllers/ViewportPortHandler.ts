import type { RenderViewportFrame, RenderViewportRequest } from '../../shared/renderProtocol';
import type { ControllerLogger } from './ControllerPorts';

export type CreateViewportChannel = () => Pick<Electron.MessageChannelMain, 'port1' | 'port2'>;

function messageBuffer(bytes: Uint8Array): ArrayBuffer {
  if (
    bytes.buffer instanceof ArrayBuffer &&
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength
  ) {
    return bytes.buffer;
  }
  const copy = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(copy).set(bytes);
  return copy;
}

/** Owns transport leases only; request validation and execution belong to RenderController. */
export class ViewportPortHandler {
  private readonly activePorts = new Map<number, Electron.MessagePortMain>();

  constructor(private readonly ports: {
    createChannel: CreateViewportChannel;
    render: (req: RenderViewportRequest) => Promise<RenderViewportFrame>;
    logger: ControllerLogger;
  }) {}

  connect(event: Electron.IpcMainEvent): void {
    const { activePorts } = this;
    const senderId = event.sender.id;
    const prev = activePorts.get(senderId);
    if (prev) {
      try {
        prev.close();
      } catch {
        // ignore close on stale port
      }
      activePorts.delete(senderId);
    }
    const { port1, port2 } = this.ports.createChannel();
    activePorts.set(senderId, port1);
    event.sender.once('destroyed', () => {
      const cur = activePorts.get(senderId);
      if (cur === port1) {
        activePorts.delete(senderId);
        try {
          port1.close();
        } catch {
          // ignore
        }
      }
    });
    port1.on('message', async (msgEvent) => {
      const data = msgEvent.data as { type?: string; requestId?: number; req?: RenderViewportRequest } | undefined;
      if (!data || data.type !== 'renderViewport' || typeof data.requestId !== 'number' || !data.req) {
        return;
      }
      const { requestId, req } = data;
      const startedAt = performance.now();
      try {
        const out = await this.ports.render(req);
        if (activePorts.get(senderId) !== port1) return;
        const mainWallMs = performance.now() - startedAt;
        this.ports.logger.info('RENDER', 'viewport_port_done', {
          requestId,
          traceId: req.traceId,
          photoEpoch: req.photoEpoch,
          intentSeq: req.intentSeq,
          role: out.role,
          quality: out.quality,
          out: `${out.pixelWidth}x${out.pixelHeight}`,
          durMs: +mainWallMs.toFixed(2),
          retouch: true,
        });
        const buffer = messageBuffer(out.rgba);
        const { rgba: _drop, ...meta } = out;
        // MessagePortMain clones this payload; its transfer list supports ports, not ArrayBuffers.
        port1.postMessage({
          type: 'viewportFrame',
          requestId,
          ok: true,
          meta: { ...meta, mainProcess: { requestId, wallMs: mainWallMs } },
          buffer,
        });
      } catch (err) {
        this.ports.logger.warn('RENDER', 'viewport_port_error', {
          requestId,
          traceId: req.traceId,
          photoEpoch: req.photoEpoch,
          intentSeq: req.intentSeq,
          role: req.role,
          quality: req.quality,
          durMs: +(performance.now() - startedAt).toFixed(2),
          error: err instanceof Error ? err.message : String(err),
        });
        if (activePorts.get(senderId) !== port1) return;
        port1.postMessage({
          type: 'viewportFrame',
          requestId,
          ok: false,
          error: err instanceof Error ? err.message : String(err),
        });
      }
    });
    port1.start();
    event.sender.postMessage('pm:viewportPort:attach', null, [port2]);
  }
}
