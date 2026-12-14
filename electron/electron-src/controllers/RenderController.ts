import {
  renderVersion,
  viewportVersion,
  type GlobalHistogramRequest,
  type RenderViewportRequest,
} from '../../shared/renderProtocol';
import type { ControllerLogger, TraceOperation, WithBridgeReset } from './ControllerPorts';
import {
  executeNativeGlobalHistogram,
  executeNativeViewportRender,
  previewFrame,
  regionFrame,
  type RenderBridge,
  type RenderPreviewRequest,
  type RenderRegionRequest,
} from './renderAdapter';
import { ViewportPortHandler, type CreateViewportChannel } from './ViewportPortHandler';

export type { RenderPreviewRequest, RenderRegionRequest } from './renderAdapter';

export interface RenderControllerPorts {
  withBridgeReset: WithBridgeReset<RenderBridge>;
  traceOp: TraceOperation;
  logger: ControllerLogger;
  createViewportChannel?: CreateViewportChannel;
}

export class RenderController {
  private readonly viewportPort?: ViewportPortHandler;

  constructor(private readonly ports: RenderControllerPorts) {
    if (ports.createViewportChannel) {
      this.viewportPort = new ViewportPortHandler({
        createChannel: ports.createViewportChannel,
        render: (req) => ports.withBridgeReset((b) => executeNativeViewportRender(b, req)),
        logger: ports.logger,
      });
    }
  }

  connectViewportPort(event: Electron.IpcMainEvent): void {
    this.viewportPort?.connect(event);
  }

  cancel(): boolean {
    this.ports.logger.info('RENDER', 'cancel_requested');
    this.ports.withBridgeReset((b) => b.cancel());
    return true;
  }

  async renderViewport(req: RenderViewportRequest) {
    const interactive = req.interactive ?? false;
    const version = viewportVersion(req);
    return this.ports.traceOp(
      'RENDER',
      interactive ? 'viewport_draft' : 'viewport_settled',
      () => this.ports.withBridgeReset((b) => executeNativeViewportRender(b, req)),
      (out, durMs) => ({
        ...version,
        role: out.role,
        quality: out.quality,
        rect: `${out.originX},${out.originY},${out.width}x${out.height}`,
        out: `${out.pixelWidth}x${out.pixelHeight}`,
        backendWallMs: +Number(out.timings?.backendWallMs ?? out.gpuMs).toFixed(2),
        overheadMs: +Math.max(
          0,
          durMs -
            Number(out.timings?.totalNativeMs ?? out.gpuMs) -
            Number(out.timings?.lockWaitMs ?? 0) -
            Number(out.timings?.schedulerWaitMs ?? 0),
        ).toFixed(2),
      }),
      interactive ? 35 : 150,
    );
  }

  async computeGlobalHistogram(req: GlobalHistogramRequest) {
    const version = viewportVersion(req);
    return this.ports.traceOp(
      'RENDER',
      'global_histogram',
      () => this.ports.withBridgeReset((b) => executeNativeGlobalHistogram(b, req)),
      (out) => ({
        ...version,
        bins: out.histLuma.length,
        neutral: Boolean(req.neutralCompare),
      }),
      120,
    );
  }

  async renderPreview(req: RenderPreviewRequest) {
    const interactive = req.interactive ?? false;
    const version = renderVersion(req);
    return this.ports.traceOp(
      'RENDER',
      interactive ? 'preview_draft' : 'preview_settled',
      async () => {
        const out = await this.ports.withBridgeReset((b) =>
          typeof b.renderPreviewRequest === 'function'
            ? b.renderPreviewRequest(req)
            : b.renderPreview(
              req.paramsJson,
              req.curvesJson,
              req.localCurvesJson,
              req.maxWidth,
              req.maxHeight,
              req.neutralCompare,
              interactive,
              req.skipHistogram,
            ),
        );
        return { ...version, ...previewFrame(out) };
      },
      (out, durMs) => ({
        ...version,
        req: `${req.maxWidth}x${req.maxHeight}`,
        out: `${out.width}x${out.height}`,
        backendWallMs: +Number(out.timings?.backendWallMs ?? out.gpuMs).toFixed(2),
        nativeTimings: out.timings,
        overheadMs: +Math.max(0, durMs - Number(out.timings?.totalNativeMs ?? out.gpuMs) - Number(out.timings?.lockWaitMs ?? 0) - Number(out.timings?.schedulerWaitMs ?? 0)).toFixed(2),
        neutral: req.neutralCompare,
      }),
      interactive ? 35 : 150,
    );
  }

  async renderRegion(req: RenderRegionRequest) {
    const interactive = req.interactive ?? false;
    const version = renderVersion(req);
    return this.ports.traceOp(
      'RENDER',
      interactive ? 'region_draft' : 'region_settled',
      async () => {
        const out = await this.ports.withBridgeReset((b) =>
          typeof b.renderRegionRequest === 'function'
            ? b.renderRegionRequest(req)
            : b.renderRegion(
              req.paramsJson,
              req.curvesJson,
              req.localCurvesJson,
              req.originX,
              req.originY,
              req.width,
              req.height,
              req.neutralCompare,
              interactive,
              req.outputWidth ?? null,
              req.outputHeight ?? null,
            ),
        );
        return { ...version, ...regionFrame(out) };
      },
      (out, durMs) => ({
        ...version,
        rect: `${out.originX},${out.originY},${out.width}x${out.height}`,
        backendWallMs: +Number(out.timings?.backendWallMs ?? out.gpuMs).toFixed(2),
        nativeTimings: out.timings,
        overheadMs: +Math.max(0, durMs - Number(out.timings?.totalNativeMs ?? out.gpuMs) - Number(out.timings?.lockWaitMs ?? 0) - Number(out.timings?.schedulerWaitMs ?? 0)).toFixed(2),
      }),
      interactive ? 40 : 180,
    );
  }
}
