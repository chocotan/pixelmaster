import path from 'node:path';
import type { exportQueue, ExportJobInput } from '../exportQueue';
import type { NativeBridge, TraceOperation, WithBridgeReset } from './ControllerPorts';

export interface ExportPhotoRequest {
  outPath: string;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  format: string;
  quality: number;
  dcpProfilePath?: string | null;
}

export interface ExportControllerPorts {
  withBridgeReset: WithBridgeReset<Pick<NativeBridge, 'exportPhoto'>>;
  traceOp: TraceOperation;
  queue: Pick<typeof exportQueue, 'enqueue' | 'cancel' | 'cancelAll' | 'clearFinished' | 'getSnapshot'>;
}

/** The existing queue owns validation, worker isolation, progress, cancellation and recovery. */
export class ExportController {
  constructor(private readonly ports: ExportControllerPorts) {}

  exportPhoto(req: ExportPhotoRequest) {
    return this.ports.traceOp(
      'EXPORT',
      'export_photo',
      () => this.ports.withBridgeReset((b) => b.exportPhoto(
        req.outPath,
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        req.format,
        req.quality,
        req.dcpProfilePath ?? null,
      )),
      () => ({ file: path.basename(req.outPath), format: req.format, quality: req.quality }),
    );
  }

  enqueue(jobs: ExportJobInput[]) {
    // All recipe fields are serialized strings/scalars; retain no mutable caller-owned job objects.
    const snapshots = Array.isArray(jobs)
      ? jobs.map((job) => job && typeof job === 'object' ? Object.freeze({ ...job }) : job)
      : jobs;
    return this.ports.queue.enqueue(snapshots);
  }

  cancel(id: string) {
    return this.ports.queue.cancel(id);
  }

  cancelAll() {
    return this.ports.queue.cancelAll();
  }

  clearFinished() {
    return this.ports.queue.clearFinished();
  }

  getState() {
    return this.ports.queue.getSnapshot();
  }
}
