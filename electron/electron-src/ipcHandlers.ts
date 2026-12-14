import type { WarpGridRequest } from "../shared/renderProtocol";
import type { ExportPhotoRequest } from "../shared/exportTypes";
import type { SyncPrebakeRequest, PrepareProjectRequest, EffectPyramidRequest } from "../shared/tasks";
import * as electron from 'electron';
import { appLogger, traceOp } from './appLogger';
import { exportQueue, type ExportJobInput } from './exportQueue';
import { ensureBridge } from './nativeBridge';
import type { GlobalHistogramRequest, RenderViewportRequest } from '../shared/renderProtocol';
import { AppController, type LogEventPayload } from './controllers/AppController';
import { BackgroundController } from './controllers/BackgroundController';
import type { NativeBridge } from './controllers/ControllerPorts';
import { ExportController } from './controllers/ExportController';
import { PhotoController } from './controllers/PhotoController';
import { ProjectController } from './controllers/ProjectController';
import { RenderController, type RenderPreviewRequest, type RenderRegionRequest } from './controllers/RenderController';
import type { LocalOverlayRequest } from '../shared/renderProtocol';
import { ToolsController } from './controllers/ToolsController';
import { windowCloseCoordinator, type CloseConfirmResponse } from './windowCloseCoordinator';
export { executeNativeViewportRender, executeNativeGlobalHistogram } from './controllers/renderAdapter';

const { ipcMain, dialog, shell } = electron;
const BrowserWindow = 'BrowserWindow' in electron
  ? (electron as { BrowserWindow?: typeof Electron.BrowserWindow }).BrowserWindow : undefined;
const MessageChannelMain = 'MessageChannelMain' in electron
  ? (electron as { MessageChannelMain?: typeof Electron.MessageChannelMain }).MessageChannelMain : undefined;

/** All Session calls enter the native priority scheduler before cancellation is reset. */
function withBridgeReset<T>(fn: (bridge: NativeBridge) => T): T {
  return fn(ensureBridge().bridge);
}

// Photo dedup and background coordinator retain their original application lifetime.
const photo = new PhotoController({
  withBridgeReset, getBridge: () => ensureBridge().bridge,
  defaultParamsJson: () => ensureBridge().addon.defaultAdjustParamsJson(),
  traceOp, logger: appLogger, argv: () => process.argv,
  projectDirectory: () => process.env.PM_E2E_PROJECT_DIR,
});
const background = new BackgroundController({
  getBridge: () => ensureBridge().bridge, queue: exportQueue,
  windows: () => BrowserWindow?.getAllWindows() ?? [], traceOp,
});

export function registerIpc() {
  const app = new AppController({ dialog, shell, logger: appLogger });
  const tools = new ToolsController({ withBridgeReset, traceOp });
  const project = new ProjectController({ getAddon: () => ensureBridge().addon, withBridgeReset });
  const render = new RenderController({
    withBridgeReset, traceOp, logger: appLogger,
    createViewportChannel: typeof MessageChannelMain === 'function' ? () => new MessageChannelMain() : undefined,
  });
  const exports = new ExportController({ withBridgeReset, traceOp, queue: exportQueue });

  ipcMain.on('pm:logEvent', (_e, payload: LogEventPayload) => app.logEvent(payload));
  ipcMain.handle('pm:logs:getInfo', () => app.getLogInfo());
  ipcMain.handle('pm:logs:openDir', () => app.openLogsDir());
  ipcMain.handle('pm:logs:export', () => app.exportLogs());
  ipcMain.handle('pm:getStartupPhoto', () => photo.getStartupPhoto());
  ipcMain.handle('pm:getStartupPhotos', () => photo.getStartupPhotos());
  ipcMain.handle('pm:probeBackend', () => photo.probeBackend());
  ipcMain.handle('pm:defaultParamsJson', () => photo.defaultParamsJson());
  ipcMain.handle('pm:loadPhoto', (_e, p: string) => photo.loadPhoto(p));
  ipcMain.handle('pm:analyzePhoto', (_e, force?: boolean) => photo.analyzePhoto(force));
  ipcMain.handle('pm:cancelRender', () => render.cancel());
  ipcMain.handle('pm:renderViewport', (_e, req: RenderViewportRequest) => render.renderViewport(req));
  ipcMain.handle('pm:computeGlobalHistogram', (_e, req: GlobalHistogramRequest) => render.computeGlobalHistogram(req));
  if (typeof MessageChannelMain === 'function' && typeof ipcMain.on === 'function') {
    ipcMain.on('pm:viewportPort:connect', (event) => render.connectViewportPort(event));
  }
  ipcMain.handle('pm:renderPreview', (_e, req: RenderPreviewRequest) => render.renderPreview(req));
  ipcMain.handle('pm:renderRegion', (_e, req: RenderRegionRequest) => render.renderRegion(req));
  ipcMain.handle('pm:getLocalOverlay', (_e, mask: number, semantic: number, request?: LocalOverlayRequest) => tools.getLocalOverlay(mask, semantic, request));
  ipcMain.handle('pm:getCustomMaskOverlay', (_e, docJson: string, slot: number, request: LocalOverlayRequest) => tools.getCustomMaskOverlay(docJson, slot, request));
  ipcMain.handle('pm:applyCustomMasks', (_e, docJson: string, cropJson: string | null) => tools.applyCustomMasks(docJson, cropJson));
  ipcMain.handle('pm:pickCustomMaskSample', (_e, nx: number, ny: number, paramsJson: string) => tools.pickCustomMaskSample(nx, ny, paramsJson));
  ipcMain.handle('pm:exportPhoto', (_e, req: ExportPhotoRequest) => exports.exportPhoto(req));
  ipcMain.handle('pm:export:enqueue', (_e, jobs: ExportJobInput[]) => exports.enqueue(jobs));
  ipcMain.handle('pm:export:cancel', (_e, id: string) => exports.cancel(id));
  ipcMain.handle('pm:export:cancelAll', () => exports.cancelAll());
  ipcMain.handle('pm:export:clearFinished', () => exports.clearFinished());
  ipcMain.handle('pm:export:getState', () => exports.getState());
  ipcMain.handle('pm:shell:openPath', (_e, p: string) => app.openPath(p));
  ipcMain.handle('pm:shell:showItemInFolder', (_e, p: string) => app.showItemInFolder(p));
  ipcMain.handle('pm:applyRemove', (_e, opJson: string) => tools.applyRemove(opJson));
  ipcMain.handle('pm:liquifyCommand', (_e, cmdJson: string) => tools.liquifyCommand(cmdJson));
  ipcMain.handle('pm:liquifyFreezeOverlay', (_e, request: LocalOverlayRequest) => tools.liquifyFreezeOverlay(request));
  ipcMain.handle('pm:liquifyWarpGrid', (_e, maxEdge?: number) => tools.liquifyWarpGrid(maxEdge));
  ipcMain.handle('pm:computeWarpGrid', (_e, req: WarpGridRequest) => photo.computeWarpGrid(req));
  ipcMain.handle('pm:repairCommand', (_e, cmdJson: string) => tools.repairCommand(cmdJson));
  ipcMain.handle('pm:aiRemoveCommand', (_e, cmdJson: string) => tools.aiRemoveCommand(cmdJson));
  ipcMain.handle('pm:autoStraighten', (_e, paramsJson: string) => tools.autoStraighten(paramsJson));
  ipcMain.handle('pm:autoPerspective', (_e, paramsJson: string, mode: string) => tools.autoPerspective(paramsJson, mode));
  ipcMain.handle('pm:pickPointColor', (_e, nx: number, ny: number, paramsJson: string) => tools.pickPointColor(nx, ny, paramsJson));
  ipcMain.handle('pm:profiles:list', (_e, make: string | null, model: string | null) => project.listProfiles(make, model));
  ipcMain.handle('pm:profiles:dirs', () => project.profileDirs());
  ipcMain.handle('pm:profiles:addDir', (_e, dir: string) => project.addProfileDir(dir));
  ipcMain.handle('pm:profiles:removeDir', (_e, dir: string) => project.removeProfileDir(dir));
  ipcMain.handle('pm:profiles:importFiles', (_e, paths: string[]) => project.importProfileFiles(paths));
  ipcMain.handle('pm:profiles:setDcp', (_e, p: string | null, amount: number) => project.setDcp(p, amount));
  ipcMain.handle('pm:profiles:evidence', (_e, p: string) => project.getDcpEvidence(p));
  ipcMain.handle('pm:readThumbnail', (_e, p: string, maxEdge: number) => photo.readThumbnail(p, maxEdge));
  ipcMain.handle('pm:projects:list', () => project.listProjects());
  ipcMain.handle('pm:projects:create', (_e, name: string) => project.createProject(name));
  ipcMain.handle('pm:projects:load', (_e, p: string) => project.loadProject(p));
  ipcMain.handle('pm:projects:save', (_e, p: string, json: string) => project.saveProject(p, json));
  ipcMain.handle('pm:projects:append', (_e, p: string, photos: string[]) => project.appendPhotos(p, photos));
  ipcMain.handle('pm:projects:rename', (_e, p: string, name: string) => project.renameProject(p, name));
  ipcMain.handle('pm:projects:delete', (_e, p: string) => project.deleteProject(p));
  ipcMain.handle('pm:presets:list', () => project.listPresets());
  ipcMain.handle('pm:presets:save', (_e, name: string, pJson: string, cJson: string | null) => project.savePreset(name, pJson, cJson));
  ipcMain.handle('pm:presets:apply', (_e, p: string, currentParamsJson: string) => project.applyPreset(p, currentParamsJson));
  ipcMain.handle('pm:presets:delete', (_e, p: string) => project.deletePreset(p));
  ipcMain.handle('pm:prewarmStartupModels', () => background.prewarmStartupModels());
  ipcMain.handle('pm:scheduleRawWindow', (_e, paths: string[], index: number) => background.scheduleRawWindow(paths, index));
  ipcMain.handle('pm:cancelRawWindow', () => background.cancelRawWindow());
  ipcMain.handle('pm:loadEffectPyramidPreview', (_e, req: EffectPyramidRequest) => background.loadEffectPyramidPreview(req));
  ipcMain.handle('pm:syncPrebake:enqueue', (_e, req: SyncPrebakeRequest) => background.enqueueSyncPrebake(req));
  ipcMain.handle('pm:syncPrebake:invalidate', (_e, paths: string[]) => background.invalidateTargets(paths));
  ipcMain.handle('pm:syncPrebake:invalidateProject', () => background.invalidateProject());
  ipcMain.handle('pm:syncPrebake:getState', () => background.getSyncSnapshot());
  ipcMain.handle('pm:prep:startProject', (_e, req: PrepareProjectRequest) => background.startPrepareProject(req));
  ipcMain.handle('pm:prep:cancelProject', () => background.cancelPrepareProject());
  ipcMain.handle('pm:prep:getState', () => background.getPrepSnapshot());
  ipcMain.handle('pm:dialog:openPhotos', () => app.openPhotos());
  ipcMain.handle('pm:dialog:openPhotosFolder', () => app.openPhotosFolder());
  ipcMain.handle('pm:dialog:pickFolderPhotos', () => app.pickFolderPhotos());
  ipcMain.handle('pm:dialog:openDcpFiles', () => app.openDcpFiles());
  ipcMain.handle('pm:dialog:pickFolder', (_e, defaultPath?: string) => app.pickFolder(defaultPath));
  if (typeof ipcMain.on === 'function') {
    ipcMain.on('pm:app:closeResponse', (_e, requestId: number, result: CloseConfirmResponse) => {
      windowCloseCoordinator.handleCloseResponse(requestId, result);
    });
  }
  ipcMain.handle('pm:dialog:unsavedClose', (event) => {
    const win = BrowserWindow?.fromWebContents?.(event.sender) ?? BrowserWindow?.getFocusedWindow() ?? undefined;
    return windowCloseCoordinator.promptUnsavedCloseDialog(win, dialog);
  });
}
