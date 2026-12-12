import type {
  GlobalHistogramRequest,
  GlobalHistogramResult,
  RenderVersion,
  RenderViewportFrame,
  RenderViewportRequest,
  WarpGridOutput,
} from './renderProtocol';
import type { LocalOverlayRequest } from './renderProtocol';
import { contextBridge, ipcRenderer } from 'electron';

interface ViewportMessagePort {
  onmessage: ((event: { data: unknown }) => void) | null;
  postMessage(message: unknown): void;
  start?: () => void;
  close?: () => void;
}

interface ViewportPortMessage {
  type?: string;
  requestId?: number;
  ok?: boolean;
  meta?: Omit<RenderViewportFrame, 'rgba'>;
  buffer?: ArrayBuffer;
  error?: string;
}

const mainWorldWindow = globalThis as unknown as {
  postMessage?: (message: unknown, targetOrigin: string, transfer?: ArrayBuffer[]) => void;
};

let viewportPort: ViewportMessagePort | null = null;
let nextViewportRequestId = 1;
const pendingPortCalls = new Map<
  number,
  {
    resolve: (value: RenderViewportFrame) => void;
    reject: (reason: Error) => void;
  }
>();
const pendingTransferRequests = new Set<number>();

function toTransferableBuffer(bytes: Uint8Array): ArrayBuffer {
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

function handleViewportPortMessage(raw: unknown) {
  const msg = raw as ViewportPortMessage | undefined;
  if (!msg || msg.type !== 'viewportFrame' || typeof msg.requestId !== 'number') return;
  const { requestId } = msg;

  if (pendingTransferRequests.delete(requestId)) {
    const transfer = msg.buffer instanceof ArrayBuffer ? [msg.buffer] : [];
    mainWorldWindow.postMessage?.(
      {
        __pmViewportFrame: true,
        requestId,
        ok: Boolean(msg.ok),
        meta: msg.meta,
        buffer: msg.buffer,
        error: msg.error,
      },
      '*',
      transfer,
    );
    return;
  }

  const pending = pendingPortCalls.get(requestId);
  if (!pending) return;
  pendingPortCalls.delete(requestId);
  if (!msg.ok || !msg.meta) {
    pending.reject(new Error(msg.error ?? 'Viewport port render failed'));
    return;
  }
  const rgba = msg.buffer instanceof ArrayBuffer ? new Uint8Array(msg.buffer) : new Uint8Array(0);
  pending.resolve({ ...msg.meta, rgba });
}

function attachViewportPort() {
  if (typeof ipcRenderer?.on !== 'function' || typeof ipcRenderer?.send !== 'function') return;
  ipcRenderer.on('pm:viewportPort:attach', (event) => {
    const port = (event.ports?.[0] as unknown as ViewportMessagePort | undefined) ?? null;
    if (!port) return;
    if (viewportPort && viewportPort !== port) {
      try {
        viewportPort.close?.();
      } catch {
        // ignore stale port close error
      }
    }
    viewportPort = port;
    port.onmessage = (ev) => handleViewportPortMessage(ev.data);
    port.start?.();
  });
  ipcRenderer.send('pm:viewportPort:connect');
}

attachViewportPort();

export const api = {
  getStartupPhoto: () => ipcRenderer.invoke('pm:getStartupPhoto'),
  getStartupPhotos: () => ipcRenderer.invoke('pm:getStartupPhotos'),
  probeBackend: () => ipcRenderer.invoke('pm:probeBackend'),
  defaultParamsJson: () => ipcRenderer.invoke('pm:defaultParamsJson'),
  loadPhoto: (photoPath: string) => ipcRenderer.invoke('pm:loadPhoto', photoPath),
  analyzePhoto: (force?: boolean) => ipcRenderer.invoke('pm:analyzePhoto', force ?? false),
  isViewportPortAttached: () => Boolean(viewportPort),
  requestViewportTransfer: (requestId: number, req: RenderViewportRequest): boolean => {
    if (!viewportPort || typeof mainWorldWindow.postMessage !== 'function') return false;
    pendingTransferRequests.add(requestId);
    try {
      viewportPort.postMessage({ type: 'renderViewport', requestId, req });
      return true;
    } catch {
      pendingTransferRequests.delete(requestId);
      viewportPort = null;
      return false;
    }
  },
  renderViewport: (req: RenderViewportRequest): Promise<RenderViewportFrame> => {
    if (viewportPort) {
      const requestId = nextViewportRequestId++;
      return new Promise<RenderViewportFrame>((resolve, reject) => {
        pendingPortCalls.set(requestId, { resolve, reject });
        try {
          viewportPort!.postMessage({ type: 'renderViewport', requestId, req });
        } catch {
          pendingPortCalls.delete(requestId);
          viewportPort = null;
          ipcRenderer.invoke('pm:renderViewport', req).then(resolve, reject);
        }
      });
    }
    return ipcRenderer.invoke('pm:renderViewport', req);
  },
  computeGlobalHistogram: (req: GlobalHistogramRequest): Promise<GlobalHistogramResult> =>
    ipcRenderer.invoke('pm:computeGlobalHistogram', req),
  renderPreview: (req: RenderVersion & {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    maxWidth: number;
    maxHeight: number;
    neutralCompare: boolean;
    interactive?: boolean;
    skipHistogram?: boolean;
  }) => ipcRenderer.invoke('pm:renderPreview', req),
  renderRegion: (req: RenderVersion & {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    originX: number;
    originY: number;
    width: number;
    height: number;
    outputWidth?: number;
    outputHeight?: number;
    neutralCompare: boolean;
    interactive?: boolean;
  }) => ipcRenderer.invoke('pm:renderRegion', req),
  getLocalOverlay: (mask: number, semantic: number, request?: LocalOverlayRequest) =>
    ipcRenderer.invoke('pm:getLocalOverlay', mask, semantic, request),
  getCustomMaskOverlay: (docJson: string, slot: number, request: LocalOverlayRequest) =>
    ipcRenderer.invoke('pm:getCustomMaskOverlay', docJson, slot, request),
  applyCustomMasks: (docJson: string, cropJson: string | null) =>
    ipcRenderer.invoke('pm:applyCustomMasks', docJson, cropJson),
  pickCustomMaskSample: (nx: number, ny: number, paramsJson: string) =>
    ipcRenderer.invoke('pm:pickCustomMaskSample', nx, ny, paramsJson),
  applyRemove: (opJson: string) => ipcRenderer.invoke('pm:applyRemove', opJson),
  liquifyCommand: (cmdJson: string) => ipcRenderer.invoke('pm:liquifyCommand', cmdJson),
  liquifyFreezeOverlay: (request: LocalOverlayRequest) => ipcRenderer.invoke('pm:liquifyFreezeOverlay', request),
  liquifyWarpGrid: (maxEdge?: number) => ipcRenderer.invoke('pm:liquifyWarpGrid', maxEdge ?? 128),
  computeWarpGrid: (req: {
    baseParamsJson: string;
    liveParamsJson: string;
    gridW?: number;
    gridH?: number;
  }): Promise<WarpGridOutput | null> => ipcRenderer.invoke('pm:computeWarpGrid', req),
  repairCommand: (cmdJson: string) => ipcRenderer.invoke('pm:repairCommand', cmdJson),
  aiRemoveCommand: (cmdJson: string) => ipcRenderer.invoke('pm:aiRemoveCommand', cmdJson),
  autoStraighten: (paramsJson: string) => ipcRenderer.invoke('pm:autoStraighten', paramsJson),
  autoPerspective: (paramsJson: string, mode: string) =>
    ipcRenderer.invoke('pm:autoPerspective', paramsJson, mode),
  pickPointColor: (nx: number, ny: number, paramsJson: string) =>
    ipcRenderer.invoke('pm:pickPointColor', nx, ny, paramsJson),
  exportPhoto: (req: {
    outPath: string;
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    format: string;
    quality: number;
    dcpProfilePath?: string | null;
  }) => ipcRenderer.invoke('pm:exportPhoto', req),
  listDcpProfiles: (cameraMake?: string | null, cameraModel?: string | null) =>
    ipcRenderer.invoke('pm:profiles:list', cameraMake ?? null, cameraModel ?? null),
  listDcpProfileDirs: () => ipcRenderer.invoke('pm:profiles:dirs'),
  addDcpProfileDir: (dir: string) => ipcRenderer.invoke('pm:profiles:addDir', dir),
  removeDcpProfileDir: (dir: string) => ipcRenderer.invoke('pm:profiles:removeDir', dir),
  importDcpProfileFiles: (paths: string[]) => ipcRenderer.invoke('pm:profiles:importFiles', paths),
  setDcpProfile: (dcpPath: string | null, amount: number) =>
    ipcRenderer.invoke('pm:profiles:setDcp', dcpPath, amount),
  readThumbnail: (photoPath: string, maxEdge = 240) =>
    ipcRenderer.invoke('pm:readThumbnail', photoPath, maxEdge),
  prewarmStartupModels: () => ipcRenderer.invoke('pm:prewarmStartupModels'),
  scheduleRawWindow: (libraryPaths: string[], activeIndex: number) =>
    ipcRenderer.invoke('pm:scheduleRawWindow', libraryPaths, activeIndex),
  cancelRawWindow: () => ipcRenderer.invoke('pm:cancelRawWindow'),
  loadEffectPyramidPreview: (req: {
    photoPath: string;
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    dcpProfilePath: string | null;
    customMaskDigestHex?: string | null;
    targetEpoch: number;
    maxEdge: number;
    hasAuxiliaryState?: boolean;
  }) => ipcRenderer.invoke('pm:loadEffectPyramidPreview', req),
  syncPrebakeEnqueue: (req: unknown) => ipcRenderer.invoke('pm:syncPrebake:enqueue', req),
  syncPrebakeInvalidate: (photoPaths: string[]) =>
    ipcRenderer.invoke('pm:syncPrebake:invalidate', photoPaths),
  syncPrebakeInvalidateProject: () => ipcRenderer.invoke('pm:syncPrebake:invalidateProject'),
  syncPrebakeGetState: () => ipcRenderer.invoke('pm:syncPrebake:getState'),
  prepStartProject: (req: unknown) => ipcRenderer.invoke('pm:prep:startProject', req),
  prepCancelProject: () => ipcRenderer.invoke('pm:prep:cancelProject'),
  prepGetState: () => ipcRenderer.invoke('pm:prep:getState'),
  onPrepEvent: (cb: (snapshot: unknown) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, snapshot: unknown) => cb(snapshot);
    ipcRenderer.on('pm:prep:event', listener);
    return () => {
      ipcRenderer.removeListener('pm:prep:event', listener);
    };
  },
  onSyncPrebakeEvent: (cb: (snapshot: unknown) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, snapshot: unknown) => cb(snapshot);
    ipcRenderer.on('pm:syncPrebake:event', listener);
    return () => {
      ipcRenderer.removeListener('pm:syncPrebake:event', listener);
    };
  },
  listProjects: () => ipcRenderer.invoke('pm:projects:list'),
  createProject: (name: string) => ipcRenderer.invoke('pm:projects:create', name),
  loadProject: (projectPath: string) => ipcRenderer.invoke('pm:projects:load', projectPath),
  saveProject: (projectPath: string, projectJson: string) =>
    ipcRenderer.invoke('pm:projects:save', projectPath, projectJson),
  appendPhotos: (projectPath: string, photoPaths: string[]) =>
    ipcRenderer.invoke('pm:projects:append', projectPath, photoPaths),
  renameProject: (projectPath: string, newName: string) =>
    ipcRenderer.invoke('pm:projects:rename', projectPath, newName),
  deleteProject: (projectPath: string) => ipcRenderer.invoke('pm:projects:delete', projectPath),
  listPresets: () => ipcRenderer.invoke('pm:presets:list'),
  savePreset: (name: string, paramsJson: string, curvesJson: string | null) =>
    ipcRenderer.invoke('pm:presets:save', name, paramsJson, curvesJson),
  applyPreset: (presetPath: string, currentParamsJson: string) =>
    ipcRenderer.invoke('pm:presets:apply', presetPath, currentParamsJson),
  deletePreset: (presetPath: string) => ipcRenderer.invoke('pm:presets:delete', presetPath),
  openPhotosDialog: () => ipcRenderer.invoke('pm:dialog:openPhotos'),
  openPhotosFolderDialog: () => ipcRenderer.invoke('pm:dialog:openPhotosFolder'),
  pickFolderPhotos: () => ipcRenderer.invoke('pm:dialog:pickFolderPhotos'),
  openDcpFilesDialog: () => ipcRenderer.invoke('pm:dialog:openDcpFiles'),
  cancelRender: () => ipcRenderer.invoke('pm:cancelRender'),
  exportEnqueue: (jobs: unknown[]) => ipcRenderer.invoke('pm:export:enqueue', jobs),
  exportCancel: (id: string) => ipcRenderer.invoke('pm:export:cancel', id),
  exportCancelAll: () => ipcRenderer.invoke('pm:export:cancelAll'),
  exportClearFinished: () => ipcRenderer.invoke('pm:export:clearFinished'),
  exportGetState: () => ipcRenderer.invoke('pm:export:getState'),
  onExportEvent: (cb: (snapshot: unknown) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, snapshot: unknown) => cb(snapshot);
    ipcRenderer.on('pm:export:event', listener);
    return () => {
      ipcRenderer.removeListener('pm:export:event', listener);
    };
  },
  openPath: (targetPath: string) => ipcRenderer.invoke('pm:shell:openPath', targetPath),
  showItemInFolder: (targetPath: string) => ipcRenderer.invoke('pm:shell:showItemInFolder', targetPath),
  pickFolderDialog: (defaultPath?: string) => ipcRenderer.invoke('pm:dialog:pickFolder', defaultPath),
  logEvent: (payload: {
    level?: 'INFO' | 'WARN' | 'ERROR';
    category: string;
    action: string;
    detail?: Record<string, unknown> | string;
    timestampMs?: number;
  }) => ipcRenderer.send('pm:logEvent', payload),
  getLogsInfo: () => ipcRenderer.invoke('pm:logs:getInfo'),
  openLogsDir: () => ipcRenderer.invoke('pm:logs:openDir'),
  exportDiagnosticLogs: () => ipcRenderer.invoke('pm:logs:export'),
};

if (typeof contextBridge?.exposeInMainWorld === 'function') {
  contextBridge.exposeInMainWorld('pixelmaster', api);
}

export { toTransferableBuffer };
