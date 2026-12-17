import type { WarpGridRequest } from "../../shared/renderProtocol";
import fs from 'node:fs/promises';
import path from 'node:path';
import type { appLogger } from '../appLogger';
import { bufferToUint8Array } from '../nativeBridge';
import type { WarpGridOutput } from '../../shared/renderProtocol';
import type { NativeBridge, TraceOperation, WithBridgeReset } from './ControllerPorts';
import { collectPhotoFiles, PHOTO_EXTENSIONS } from './photoFiles';

type PhotoBridge = Pick<NativeBridge,
  'probeBackend' | 'loadPhoto' | 'analyzeCurrentPhoto' | 'computeWarpGrid' | 'readThumbnailCached'>;
export interface PhotoControllerPorts {
  withBridgeReset: WithBridgeReset<PhotoBridge>;
  getBridge: () => PhotoBridge;
  defaultParamsJson: () => string;
  traceOp: TraceOperation;
  logger: Pick<typeof appLogger, 'setBackendSummary'>;
  argv: () => string[];
  projectDirectory: () => string | undefined;
}

export class PhotoController {
  private readonly pendingWarpGridRequests = new Map<string, Promise<WarpGridOutput | null>>();

  constructor(private readonly ports: PhotoControllerPorts) {}

  private invalidatePendingWarpGridRequests() {
    this.pendingWarpGridRequests.clear();
  }

  async getStartupPhoto() {
    const argv = this.ports.argv();
    const arg = argv.find((a) => a.startsWith('--open='));
    if (arg) return arg.slice('--open='.length);
    for (const a of argv.slice(1)) {
      if (a.startsWith('-') || !PHOTO_EXTENSIONS.has(path.extname(a).toLowerCase())) continue;
      const stat = await fs.stat(a).catch(() => null);
      if (stat?.isFile()) return a;
    }
    return null;
  }

  async getStartupPhotos() {
    const argv = this.ports.argv();
    const eqArg = argv.find((a) => a.startsWith('--open-dir='));
    const idx = argv.indexOf('--open-dir');
    const dir = (eqArg ? eqArg.slice('--open-dir='.length) : idx >= 0 ? argv[idx + 1] : null)
      || this.ports.projectDirectory();
    if (!dir) return [];
    try {
      return await collectPhotoFiles(path.resolve(dir));
    } catch {
      return [];
    }
  }

  probeBackend() {
    return this.ports.traceOp(
      'BACKEND',
      'probe',
      () => this.ports.withBridgeReset((b) => b.probeBackend()),
      (res) => {
        const info = res as { backend?: string; deviceName?: string } | null;
        if (info) {
          this.ports.logger.setBackendSummary(`${info.backend ?? 'unknown'} (${info.deviceName ?? 'unknown'})`);
        }
        return { backend: info?.backend, device: info?.deviceName };
      },
    );
  }

  defaultParamsJson() {
    return this.ports.defaultParamsJson();
  }

  loadPhoto(photoPath: string) {
    return this.ports.traceOp(
      'PHOTO',
      'load',
      () => {
        this.invalidatePendingWarpGridRequests();
        return this.ports.withBridgeReset((b) => b.loadPhoto(photoPath));
      },
      (res) => {
        const m = res as { width?: number; height?: number; isRaw?: boolean; format?: string } | null;
        return {
          file: path.basename(photoPath),
          size: m ? `${m.width}x${m.height}` : undefined,
          isRaw: m?.isRaw,
          format: m?.format,
        };
      },
      2500,
    );
  }

  analyzePhoto(force?: boolean) {
    return this.ports.traceOp(
      'AI',
      'analyze_photo',
      () => {
        this.invalidatePendingWarpGridRequests();
        return this.ports.withBridgeReset((b) => b.analyzeCurrentPhoto(force ?? false));
      },
      (res) => {
        const a = res as { faceCount?: number; poseCount?: number; fromCache?: boolean } | null;
        return { force: Boolean(force), faces: a?.faceCount, poses: a?.poseCount, cached: a?.fromCache };
      },
    );
  }

  computeWarpGrid(req: WarpGridRequest) {
    const gridW = req.gridW ?? 96;
    const gridH = req.gridH ?? 96;
    const cacheKey = `${gridW}x${gridH}\0${req.baseParamsJson}\0${req.liveParamsJson}`;
    const existing = this.pendingWarpGridRequests.get(cacheKey);
    if (existing) return existing;
    const promise = this.ports.traceOp(
      'WARP',
      'compute_warp_grid',
      async () => {
        const out = await this.ports.getBridge().computeWarpGrid(
          req.baseParamsJson,
          req.liveParamsJson,
          gridW,
          gridH,
        );
        return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data), bodySupport: out.bodySupport } : null;
      },
      () => ({ grid: `${gridW}x${gridH}` }),
      25,
    ).finally(() => {
      if (this.pendingWarpGridRequests.get(cacheKey) === promise) {
        this.pendingWarpGridRequests.delete(cacheKey);
      }
    });
    this.pendingWarpGridRequests.set(cacheKey, promise);
    return promise;
  }

  async readThumbnail(photoPath: string, maxEdge: number) {
    const buf = await this.ports.getBridge().readThumbnailCached(photoPath, maxEdge);
    return `data:image/jpeg;base64,${buf.toString('base64')}`;
  }
}
