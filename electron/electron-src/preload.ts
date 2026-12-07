import { contextBridge, ipcRenderer } from 'electron';

export const api = {
  getStartupPhoto: () => ipcRenderer.invoke('pm:getStartupPhoto'),
  probeBackend: () => ipcRenderer.invoke('pm:probeBackend'),
  defaultParamsJson: () => ipcRenderer.invoke('pm:defaultParamsJson'),
  loadPhoto: (photoPath: string) => ipcRenderer.invoke('pm:loadPhoto', photoPath),
  analyzePhoto: (force?: boolean) => ipcRenderer.invoke('pm:analyzePhoto', force ?? false),
  renderPreview: (req: {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    maxWidth: number;
    maxHeight: number;
    neutralCompare: boolean;
    interactive?: boolean;
  }) => ipcRenderer.invoke('pm:renderPreview', req),
  renderRegion: (req: {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    originX: number;
    originY: number;
    width: number;
    height: number;
    neutralCompare: boolean;
    interactive?: boolean;
  }) => ipcRenderer.invoke('pm:renderRegion', req),
  getLocalOverlay: (mask: number, semantic: number) =>
    ipcRenderer.invoke('pm:getLocalOverlay', mask, semantic),
  applyCustomMasks: (docJson: string, cropJson: string | null) =>
    ipcRenderer.invoke('pm:applyCustomMasks', docJson, cropJson),
  applyRemove: (opJson: string) => ipcRenderer.invoke('pm:applyRemove', opJson),
  liquifyCommand: (cmdJson: string) => ipcRenderer.invoke('pm:liquifyCommand', cmdJson),
  liquifyFreezeOverlay: () => ipcRenderer.invoke('pm:liquifyFreezeOverlay'),
  liquifyWarpGrid: (maxEdge?: number) => ipcRenderer.invoke('pm:liquifyWarpGrid', maxEdge ?? 128),
  liquifyBaseFrame: () => ipcRenderer.invoke('pm:liquifyBaseFrame'),
  computeWarpGrid: (req: {
    baseParamsJson: string;
    liveParamsJson: string;
    gridW?: number;
    gridH?: number;
  }) => ipcRenderer.invoke('pm:computeWarpGrid', req),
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

contextBridge.exposeInMainWorld('pixelmaster', api);
