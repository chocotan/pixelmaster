import {
  BackgroundCoordinator,
  type PrepareProjectRequest,
  type SyncPrebakeRequest,
} from '../backgroundCoordinator';
import type { exportQueue } from '../exportQueue';
import { bufferToUint8Array } from '../nativeBridge';
import type { NativeBridge, TraceOperation } from './ControllerPorts';

type BackgroundBridge = Pick<NativeBridge,
  'planSyncPrebake' | 'loadProjectPrepState' | 'prewarmStartupModels' |
  'scheduleRawWindow' | 'cancelRawWindow' | 'loadEffectPyramidPreview'>;
export interface BackgroundControllerPorts {
  getBridge: () => BackgroundBridge;
  queue: Pick<typeof exportQueue, 'runBackgroundWorkerTask' | 'hasPendingExportWork'>;
  windows: () => Pick<Electron.BrowserWindow, 'isDestroyed' | 'webContents'>[];
  traceOp: TraceOperation;
}

export interface EffectPyramidRequest {
  photoPath: string;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMaskDigestHex?: string | null;
  targetEpoch: number;
  maxEdge: number;
  hasAuxiliaryState?: boolean;
}

/** Adapts the existing coordinator to its native planning and shared worker services. */
export class BackgroundController {
  private readonly coordinator: BackgroundCoordinator;

  constructor(private readonly ports: BackgroundControllerPorts) {
    this.coordinator = new BackgroundCoordinator({
      planSyncPrebake: (
        paramsJson, curvesJson, localCurvesJson, dcpProfilePath, hasCustomMasks, hasManualTools,
      ) => ports.getBridge().planSyncPrebake(
        paramsJson, curvesJson, localCurvesJson, dcpProfilePath, hasCustomMasks, hasManualTools,
      ),
      prebakeTargetPhoto: (
        photoPath, paramsJson, curvesJson, localCurvesJson, dcpProfilePath, customMaskDigestHex, targetEpoch, hasAuxiliaryState,
      ) => ports.queue.runBackgroundWorkerTask((workerBridge) => workerBridge.prebakeTargetPhoto(
        photoPath, paramsJson, curvesJson, localCurvesJson, dcpProfilePath, customMaskDigestHex, targetEpoch, hasAuxiliaryState,
      )),
      prepareSinglePhoto: (photoPath, includeAnalysis, projectEpoch, targetEpoch) =>
        ports.queue.runBackgroundWorkerTask((workerBridge) => workerBridge.prepareSinglePhoto(
          photoPath, includeAnalysis, projectEpoch, targetEpoch,
        )),
      loadProjectPrepState: (projectEpoch, photoPath) =>
        ports.getBridge().loadProjectPrepState(projectEpoch, photoPath),
      isForegroundBusy: () => ports.queue.hasPendingExportWork(),
    });
    this.coordinator.onPrepEvent((snap) => this.broadcastBgEvent('pm:prep:event', snap));
    this.coordinator.onSyncEvent((snap) => this.broadcastBgEvent('pm:syncPrebake:event', snap));
  }

  private broadcastBgEvent(channel: string, payload: unknown) {
    for (const win of this.ports.windows()) {
      if (!win.isDestroyed()) {
        win.webContents.send(channel, payload);
      }
    }
  }

  prewarmStartupModels() {
    return this.ports.traceOp('WARMUP', 'startup_models', () => this.ports.getBridge().prewarmStartupModels());
  }

  scheduleRawWindow(libraryPaths: string[], activeIndex: number) {
    return this.ports.getBridge().scheduleRawWindow(libraryPaths, activeIndex);
  }

  cancelRawWindow() {
    return this.ports.getBridge().cancelRawWindow();
  }

  async loadEffectPyramidPreview(req: EffectPyramidRequest) {
    const hit = await this.ports.getBridge().loadEffectPyramidPreview(
      req.photoPath,
      req.paramsJson,
      req.curvesJson,
      req.localCurvesJson,
      req.dcpProfilePath,
      req.customMaskDigestHex ?? null,
      req.targetEpoch,
      req.maxEdge,
      req.hasAuxiliaryState ?? false,
    );
    if (!hit) return null;
    return {
      maxEdge: hit.maxEdge,
      width: hit.width,
      height: hit.height,
      rgba: bufferToUint8Array(hit.rgba),
    };
  }

  enqueueSyncPrebake(req: SyncPrebakeRequest) { return this.coordinator.enqueueSyncPrebake(req); }
  invalidateTargets(photoPaths: string[]) { return this.coordinator.invalidateTargets(photoPaths); }
  invalidateProject() { return this.coordinator.invalidateProject(); }
  getSyncSnapshot() { return this.coordinator.getSyncSnapshot(); }
  startPrepareProject(req: PrepareProjectRequest) { return this.coordinator.startPrepareProject(req); }
  cancelPrepareProject() { return this.coordinator.cancelPrepareProject(); }
  getPrepSnapshot() { return this.coordinator.getPrepSnapshot(); }
}
