import { dialog, ipcMain, shell } from 'electron';
import fs from 'node:fs';
import path from 'node:path';
import { appLogger, traceOp, type LogLevel } from './appLogger';
import { exportQueue, type ExportJobInput } from './exportQueue';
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

  ipcMain.handle('pm:probeBackend', () =>
    traceOp(
      'BACKEND',
      'probe',
      () => ensureBridge().bridge.probeBackend(),
      (res) => {
        const info = res as { backend?: string; deviceName?: string } | null;
        if (info) {
          appLogger.setBackendSummary(`${info.backend ?? 'unknown'} (${info.deviceName ?? 'unknown'})`);
        }
        return { backend: info?.backend, device: info?.deviceName };
      },
    ),
  );
  ipcMain.handle('pm:defaultParamsJson', () => ensureBridge().addon.defaultAdjustParamsJson());
  ipcMain.handle('pm:loadPhoto', (_e, photoPath: string) =>
    traceOp(
      'PHOTO',
      'load',
      () => ensureBridge().bridge.loadPhoto(photoPath),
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
    ),
  );
  ipcMain.handle('pm:analyzePhoto', (_e, force?: boolean) =>
    traceOp(
      'AI',
      'analyze_photo',
      () => ensureBridge().bridge.analyzeCurrentPhoto(force ?? false),
      (res) => {
        const a = res as { faceCount?: number; poseCount?: number; fromCache?: boolean } | null;
        return { force: Boolean(force), faces: a?.faceCount, poses: a?.poseCount, cached: a?.fromCache };
      },
    ),
  );

  ipcMain.handle('pm:cancelRender', () => {
    appLogger.info('RENDER', 'cancel_requested');
    ensureBridge().bridge.cancel();
    return true;
  });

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
      const interactive = req.interactive ?? false;
      return traceOp(
        'RENDER',
        interactive ? 'preview_draft' : 'preview_settled',
        async () => {
          const { bridge } = ensureBridge();
          bridge.resetCancellation();
          const out = await bridge.renderPreview(
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            req.maxWidth,
            req.maxHeight,
            req.neutralCompare,
            interactive,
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
        (out, durMs) => ({
          req: `${req.maxWidth}x${req.maxHeight}`,
          out: `${out.width}x${out.height}`,
          gpuMs: +out.gpuMs.toFixed(2),
          overheadMs: +(durMs - out.gpuMs).toFixed(2),
          neutral: req.neutralCompare,
        }),
        interactive ? 35 : 150,
      );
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
      const interactive = req.interactive ?? false;
      return traceOp(
        'RENDER',
        interactive ? 'region_draft' : 'region_settled',
        async () => {
          const { bridge } = ensureBridge();
          bridge.resetCancellation();
          const out = await bridge.renderRegion(
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            req.originX,
            req.originY,
            req.width,
            req.height,
            req.neutralCompare,
            interactive,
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
        (out, durMs) => ({
          rect: `${out.originX},${out.originY},${out.width}x${out.height}`,
          gpuMs: +out.gpuMs.toFixed(2),
          overheadMs: +(durMs - out.gpuMs).toFixed(2),
        }),
        interactive ? 40 : 180,
      );
    },
  );

  ipcMain.handle('pm:getLocalOverlay', (_e, mask: number, semantic: number) =>
    traceOp(
      'MASK',
      'get_local_overlay',
      async () => {
        const out = await ensureBridge().bridge.getLocalOverlay(mask, semantic);
        return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
      },
      () => ({ mask, semantic }),
    ),
  );

  ipcMain.handle('pm:applyCustomMasks', (_e, docJson: string, cropJson: string | null) =>
    traceOp('MASK', 'apply_custom_masks', () =>
      ensureBridge().bridge.applyCustomMasks(docJson, cropJson),
    ),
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
      traceOp(
        'EXPORT',
        'export_photo',
        () =>
          ensureBridge().bridge.exportPhoto(
            req.outPath,
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            req.format,
            req.quality,
            req.dcpProfilePath ?? null,
          ),
        () => ({ file: path.basename(req.outPath), format: req.format, quality: req.quality }),
      ),
  );

  ipcMain.handle('pm:export:enqueue', (_e, jobs: ExportJobInput[]) => exportQueue.enqueue(jobs));
  ipcMain.handle('pm:export:cancel', (_e, id: string) => exportQueue.cancel(id));
  ipcMain.handle('pm:export:cancelAll', () => exportQueue.cancelAll());
  ipcMain.handle('pm:export:clearFinished', () => exportQueue.clearFinished());
  ipcMain.handle('pm:export:getState', () => exportQueue.getSnapshot());
  ipcMain.handle('pm:shell:openPath', async (_e, targetPath: string) => {
    if (!targetPath) return '';
    return shell.openPath(targetPath);
  });
  ipcMain.handle('pm:shell:showItemInFolder', (_e, targetPath: string) => {
    if (!targetPath) return false;
    shell.showItemInFolder(targetPath);
    return true;
  });
}

function registerManualToolsIpc() {
  ipcMain.handle('pm:applyRemove', (_e, opJson: string) =>
    traceOp('TOOL', 'apply_remove', () => ensureBridge().bridge.applyRemoveOperation(opJson)),
  );
  ipcMain.handle('pm:liquifyCommand', (_e, cmdJson: string) =>
    traceOp('TOOL', 'liquify_cmd', () => ensureBridge().bridge.liquifyCommand(cmdJson)),
  );
  ipcMain.handle('pm:liquifyFreezeOverlay', () =>
    traceOp('TOOL', 'liquify_freeze_overlay', async () => {
      const out = await ensureBridge().bridge.liquifyFreezeOverlay();
      return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
    }),
  );
  ipcMain.handle('pm:liquifyWarpGrid', (_e, maxEdge?: number) =>
    traceOp('TOOL', 'liquify_warp_grid', async () => {
      const out = await ensureBridge().bridge.liquifyWarpGrid(maxEdge ?? 128);
      return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data) } : null;
    }),
  );
  ipcMain.handle('pm:liquifyBaseFrame', () =>
    traceOp('TOOL', 'liquify_base_frame', async () => {
      const out = await ensureBridge().bridge.liquifyBaseFrame();
      return out ? { width: out.width, height: out.height, rgba: bufferToUint8Array(out.rgba) } : null;
    }),
  );
  ipcMain.handle(
    'pm:computeWarpGrid',
    (_e, req: { baseParamsJson: string; liveParamsJson: string; gridW?: number; gridH?: number }) =>
      traceOp(
        'WARP',
        'compute_warp_grid',
        async () => {
          const out = await ensureBridge().bridge.computeWarpGrid(
            req.baseParamsJson,
            req.liveParamsJson,
            req.gridW ?? 96,
            req.gridH ?? 96,
          );
          return out ? { width: out.width, height: out.height, data: bufferToUint8Array(out.data) } : null;
        },
        () => ({ grid: `${req.gridW ?? 96}x${req.gridH ?? 96}` }),
        25,
      ),
  );
  ipcMain.handle('pm:repairCommand', (_e, cmdJson: string) =>
    traceOp('TOOL', 'repair_cmd', () => ensureBridge().bridge.repairCommand(cmdJson)),
  );
  ipcMain.handle('pm:aiRemoveCommand', (_e, cmdJson: string) =>
    traceOp('TOOL', 'ai_remove_cmd', () => ensureBridge().bridge.aiRemoveCommand(cmdJson)),
  );
  ipcMain.handle('pm:autoStraighten', (_e, paramsJson: string) =>
    traceOp('TOOL', 'auto_straighten', () => ensureBridge().bridge.autoStraighten(paramsJson)),
  );
  ipcMain.handle('pm:autoPerspective', (_e, paramsJson: string, mode: string) =>
    traceOp(
      'TOOL',
      'auto_perspective',
      async () => {
        const raw = await ensureBridge().bridge.autoPerspective(paramsJson, mode);
        return JSON.parse(raw) as { straighten: number; keystoneV: number; keystoneH: number };
      },
      () => ({ mode }),
    ),
  );
  ipcMain.handle('pm:pickPointColor', (_e, nx: number, ny: number, paramsJson: string) =>
    traceOp('TOOL', 'pick_point_color', () =>
      ensureBridge().bridge.pickPointColor(nx, ny, paramsJson),
    ),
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

  ipcMain.handle('pm:dialog:pickFolder', async (_e, defaultPath?: string) => {
    const res = await dialog.showOpenDialog({
      title: '选择目录',
      defaultPath: defaultPath && fs.existsSync(defaultPath) ? defaultPath : undefined,
      properties: ['openDirectory', 'createDirectory'],
    });
    return res.canceled ? null : (res.filePaths[0] ?? null);
  });
}

function registerLoggingIpc() {
  ipcMain.on(
    'pm:logEvent',
    (
      _e,
      payload: {
        level?: LogLevel;
        category: string;
        action: string;
        detail?: Record<string, unknown> | string;
        timestampMs?: number;
      },
    ) => {
      if (!payload || !payload.category || !payload.action) return;
      appLogger.write(
        payload.level ?? 'INFO',
        payload.category,
        payload.action,
        payload.detail,
        payload.timestampMs,
      );
    },
  );

  ipcMain.handle('pm:logs:getInfo', () => ({
    logsDir: appLogger.getLogsDir(),
    currentLogFile: appLogger.getCurrentLogFile(),
  }));

  ipcMain.handle('pm:logs:openDir', async () => {
    appLogger.flushSync();
    const dir = appLogger.getLogsDir();
    await shell.openPath(dir);
    return dir;
  });

  ipcMain.handle('pm:logs:export', async () => {
    appLogger.flushSync();
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const res = await dialog.showSaveDialog({
      title: '导出诊断日志（用于性能分析与问题排查）',
      defaultPath: `pixelmaster-diagnostic-${stamp}.log`,
      filters: [{ name: 'Diagnostic Log', extensions: ['log', 'txt'] }],
    });
    if (res.canceled || !res.filePath) return null;
    const exported = appLogger.exportBundleTo(res.filePath);
    appLogger.info('LOGS', 'export_bundle', { path: exported.path, bytes: exported.bytes });
    shell.showItemInFolder(exported.path);
    return exported;
  });
}

export function registerIpc() {
  registerLoggingIpc();
  registerRenderIpc();
  registerManualToolsIpc();
  registerProjectPresetIpc();
  registerDialogIpc();
}
