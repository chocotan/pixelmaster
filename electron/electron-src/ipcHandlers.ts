import { dialog, ipcMain } from 'electron';
import fs from 'node:fs';
import path from 'node:path';
import { bufferToUint8Array, ensureBridge } from './nativeBridge';

const PHOTO_EXTENSIONS = new Set([
  '.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2',
  '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp',
]);

const PHOTO_FILTER_EXTENSIONS = [
  'arw', 'nef', 'cr2', 'cr3', 'dng', 'raf', 'orf', 'rw2',
  'jpg', 'jpeg', 'png', 'tif', 'tiff', 'webp',
];

function collectPhotoFiles(dir: string): string[] {
  const results: string[] = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const fullPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
      } else if (entry.isFile() && PHOTO_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
        results.push(fullPath);
      }
    }
  }
  return results.sort();
}

function registerRenderIpc() {
  ipcMain.handle('pm:getStartupPhoto', () => {
    const arg = process.argv.find((a) => a.startsWith('--open='));
    if (arg) return arg.slice('--open='.length);
    const bare = process.argv.slice(1).find((a) => {
      if (a.startsWith('-')) return false;
      if (!PHOTO_EXTENSIONS.has(path.extname(a).toLowerCase())) return false;
      try {
        return fs.statSync(a).isFile();
      } catch {
        return false;
      }
    });
    return bare ?? null;
  });

  ipcMain.handle('pm:probeBackend', () => ensureBridge().bridge.probeBackend());
  ipcMain.handle('pm:defaultParamsJson', () => ensureBridge().addon.defaultAdjustParamsJson());
  ipcMain.handle('pm:loadPhoto', (_e, photoPath: string) => ensureBridge().bridge.loadPhoto(photoPath));
  ipcMain.handle('pm:analyzePhoto', (_e, force?: boolean) =>
    ensureBridge().bridge.analyzeCurrentPhoto(force ?? false),
  );

  ipcMain.handle(
    'pm:renderPreview',
    async (
      _e,
      req: {
        paramsJson: string;
        curvesJson: string | null;
        localCurvesJson: string | null;
        maxWidth: number;
        maxHeight: number;
        neutralCompare: boolean;
        interactive?: boolean;
      },
    ) => {
      const out = await ensureBridge().bridge.renderPreview(
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        req.maxWidth,
        req.maxHeight,
        req.neutralCompare,
        req.interactive ?? false,
      );
      return {
        width: out.width,
        height: out.height,
        rgba: bufferToUint8Array(out.rgba),
        gpuMs: out.gpuMs,
        histR: out.histR,
        histG: out.histG,
        histB: out.histB,
        histLuma: out.histLuma,
      };
    },
  );

  ipcMain.handle(
    'pm:renderRegion',
    async (
      _e,
      req: {
        paramsJson: string;
        curvesJson: string | null;
        localCurvesJson: string | null;
        originX: number;
        originY: number;
        width: number;
        height: number;
        neutralCompare: boolean;
        interactive?: boolean;
      },
    ) => {
      const out = await ensureBridge().bridge.renderRegion(
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        req.originX,
        req.originY,
        req.width,
        req.height,
        req.neutralCompare,
        req.interactive ?? false,
      );
      return {
        originX: out.originX,
        originY: out.originY,
        width: out.width,
        height: out.height,
        fullWidth: out.fullWidth,
        fullHeight: out.fullHeight,
        rgba: bufferToUint8Array(out.rgba),
        gpuMs: out.gpuMs,
      };
    },
  );

  ipcMain.handle('pm:getLocalOverlay', async (_e, mask: number, semantic: number) => {
    const out = await ensureBridge().bridge.getLocalOverlay(mask, semantic);
    return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
  });

  ipcMain.handle('pm:applyCustomMasks', (_e, docJson: string, cropJson: string | null) =>
    ensureBridge().bridge.applyCustomMasks(docJson, cropJson),
  );

  ipcMain.handle(
    'pm:exportPhoto',
    (
      _e,
      req: {
        outPath: string;
        paramsJson: string;
        curvesJson: string | null;
        localCurvesJson: string | null;
        format: string;
        quality: number;
        dcpProfilePath?: string | null;
      },
    ) =>
      ensureBridge().bridge.exportPhoto(
        req.outPath,
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        req.format,
        req.quality,
        req.dcpProfilePath ?? null,
      ),
  );
}

function registerManualToolsIpc() {
  ipcMain.handle('pm:applyRemove', (_e, opJson: string) =>
    ensureBridge().bridge.applyRemoveOperation(opJson),
  );
  ipcMain.handle('pm:liquifyCommand', (_e, cmdJson: string) =>
    ensureBridge().bridge.liquifyCommand(cmdJson),
  );
  ipcMain.handle('pm:liquifyFreezeOverlay', async () => {
    const out = await ensureBridge().bridge.liquifyFreezeOverlay();
    return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
  });
  ipcMain.handle('pm:liquifyWarpGrid', async (_e, maxEdge?: number) => {
    const out = await ensureBridge().bridge.liquifyWarpGrid(maxEdge ?? 128);
    return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data) } : null;
  });
  ipcMain.handle('pm:liquifyBaseFrame', async () => {
    const out = await ensureBridge().bridge.liquifyBaseFrame();
    return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
  });
  ipcMain.handle(
    'pm:computeWarpGrid',
    async (_e, req: { baseParamsJson: string; liveParamsJson: string; gridW?: number; gridH?: number }) => {
      const out = await ensureBridge().bridge.computeWarpGrid(
        req.baseParamsJson,
        req.liveParamsJson,
        req.gridW ?? 96,
        req.gridH ?? 96,
      );
      return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data) } : null;
    },
  );
  ipcMain.handle('pm:repairCommand', (_e, cmdJson: string) =>
    ensureBridge().bridge.repairCommand(cmdJson),
  );
  ipcMain.handle('pm:aiRemoveCommand', (_e, cmdJson: string) =>
    ensureBridge().bridge.aiRemoveCommand(cmdJson),
  );
  ipcMain.handle('pm:autoStraighten', (_e, paramsJson: string) =>
    ensureBridge().bridge.autoStraighten(paramsJson),
  );
  ipcMain.handle('pm:autoPerspective', async (_e, paramsJson: string, mode: string) => {
    const raw = await ensureBridge().bridge.autoPerspective(paramsJson, mode);
    return JSON.parse(raw) as { straighten: number; keystoneV: number; keystoneH: number };
  });
  ipcMain.handle('pm:pickPointColor', (_e, nx: number, ny: number, paramsJson: string) =>
    ensureBridge().bridge.pickPointColor(nx, ny, paramsJson),
  );
}

function registerProjectPresetIpc() {
  ipcMain.handle('pm:profiles:list', (_e, cameraMake: string | null, cameraModel: string | null) =>
    ensureBridge().addon.listDcpProfiles(cameraMake ?? null, cameraModel ?? null),
  );
  ipcMain.handle('pm:profiles:dirs', () => ensureBridge().addon.listDcpProfileDirs());
  ipcMain.handle('pm:profiles:addDir', (_e, dir: string) => ensureBridge().addon.addDcpProfileDir(dir));
  ipcMain.handle('pm:profiles:removeDir', (_e, dir: string) =>
    ensureBridge().addon.removeDcpProfileDir(dir),
  );
  ipcMain.handle('pm:profiles:importFiles', (_e, paths: string[]) =>
    ensureBridge().addon.importDcpProfileFiles(paths),
  );
  ipcMain.handle('pm:profiles:setDcp', (_e, dcpPath: string | null, amount: number) =>
    ensureBridge().bridge.setDcpProfile(dcpPath ?? null, amount),
  );

  ipcMain.handle('pm:readThumbnail', async (_e, photoPath: string, maxEdge: number) => {
    const buf = await ensureBridge().addon.readThumbnailJpeg(photoPath, maxEdge);
    return `data:image/jpeg;base64,${buf.toString('base64')}`;
  });

  ipcMain.handle('pm:projects:list', () => ensureBridge().addon.listProjectsSummary());
  ipcMain.handle('pm:projects:create', (_e, name: string) => ensureBridge().addon.createProjectFile(name));
  ipcMain.handle('pm:projects:load', (_e, p: string) => ensureBridge().addon.loadProjectJson(p));
  ipcMain.handle('pm:projects:save', (_e, p: string, json: string) => ensureBridge().addon.saveProjectJson(p, json));
  ipcMain.handle('pm:projects:append', (_e, p: string, photos: string[]) =>
    ensureBridge().addon.appendPhotosToProject(p, photos),
  );
  ipcMain.handle('pm:projects:rename', (_e, p: string, name: string) =>
    ensureBridge().addon.renameProjectFile(p, name),
  );
  ipcMain.handle('pm:projects:delete', (_e, p: string) => ensureBridge().addon.deleteProjectFile(p));

  ipcMain.handle('pm:presets:list', () => ensureBridge().addon.listPresetsAll());
  ipcMain.handle('pm:presets:save', (_e, name: string, pJson: string, cJson: string | null) =>
    ensureBridge().addon.savePresetFile(name, pJson, cJson),
  );
  ipcMain.handle('pm:presets:apply', (_e, presetPath: string, currentParamsJson: string) =>
    ensureBridge().addon.applyPresetFile(presetPath, currentParamsJson),
  );
  ipcMain.handle('pm:presets:delete', (_e, presetPath: string) =>
    ensureBridge().addon.deletePresetFile(presetPath),
  );
}

function registerDialogIpc() {
  ipcMain.handle('pm:dialog:openPhotos', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择照片或 RAW 文件',
      properties: ['openFile', 'multiSelections'],
      filters: [{ name: 'Images & RAW', extensions: PHOTO_FILTER_EXTENSIONS }],
    });
    return res.canceled ? [] : res.filePaths;
  });

  ipcMain.handle('pm:dialog:openPhotosFolder', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择图片文件夹',
      properties: ['openDirectory'],
    });
    return res.canceled || !res.filePaths[0] ? [] : collectPhotoFiles(res.filePaths[0]);
  });

  ipcMain.handle('pm:dialog:pickFolderPhotos', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择图片文件夹',
      properties: ['openDirectory'],
    });
    if (res.canceled || !res.filePaths[0]) return null;
    const dir = res.filePaths[0];
    return {
      folderName: path.basename(dir) || '未命名项目',
      filePaths: collectPhotoFiles(dir),
    };
  });

  ipcMain.handle('pm:dialog:openDcpFiles', async () => {
    const res = await dialog.showOpenDialog({
      title: '导入 DNG 相机配置文件 (.dcp)',
      properties: ['openFile', 'multiSelections'],
      filters: [{ name: 'DNG Camera Profiles', extensions: ['dcp'] }],
    });
    return res.canceled ? [] : res.filePaths;
  });

  ipcMain.handle('pm:dialog:pickFolder', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择目录',
      properties: ['openDirectory', 'createDirectory'],
    });
    return res.canceled ? null : (res.filePaths[0] ?? null);
  });
}

export function registerIpc() {
  registerRenderIpc();
  registerManualToolsIpc();
  registerProjectPresetIpc();
  registerDialogIpc();
}
