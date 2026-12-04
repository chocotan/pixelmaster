import { app, BrowserWindow, dialog, ipcMain } from 'electron';
import fs from 'node:fs';
import path from 'node:path';

interface NativeAddon {
  PixelMasterBridge: new (configJson?: string) => {
    probeBackend(): Promise<unknown>;
    loadPhoto(photoPath: string): Promise<unknown>;
    analyzeCurrentPhoto(force?: boolean): Promise<unknown>;
    renderPreview(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      maxWidth: number,
      maxHeight: number,
      neutralCompare: boolean | null,
      interactive?: boolean | null,
    ): Promise<{
      width: number;
      height: number;
      rgba: Buffer;
      gpuMs: number;
      histR: number[];
      histG: number[];
      histB: number[];
      histLuma: number[];
    }>;
    renderRegion(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      originX: number,
      originY: number,
      width: number,
      height: number,
      neutralCompare: boolean | null,
      interactive?: boolean | null,
    ): Promise<{
      originX: number;
      originY: number;
      width: number;
      height: number;
      fullWidth: number;
      fullHeight: number;
      rgba: Buffer;
      gpuMs: number;
    }>;
    getLocalOverlay(mask: number, semantic: number): Promise<{ width: number; height: number; rgba: Buffer } | null>;
    applyCustomMasks(documentJson: string, cropJson: string | null): Promise<boolean>;
    applyRemoveOperation(operationJson: string): Promise<number>;
    liquifyCommand(commandJson: string): Promise<string>;
    liquifyFreezeOverlay(): Promise<{ width: number; height: number; rgba: Buffer } | null>;
    liquifyWarpGrid(maxEdge?: number | null): Promise<{ width: number; height: number; data: Buffer } | null>;
    liquifyBaseFrame(): Promise<{ width: number; height: number; rgba: Buffer } | null>;
    computeWarpGrid(
      baseParamsJson: string,
      liveParamsJson: string,
      gridW: number,
      gridH: number,
    ): Promise<{ width: number; height: number; data: Buffer } | null>;
    repairCommand(commandJson: string): Promise<string>;
    aiRemoveCommand(commandJson: string): Promise<string>;
    autoStraighten(paramsJson: string): Promise<number>;
    autoPerspective(paramsJson: string, mode: string): Promise<string>;
    pickPointColor(nx: number, ny: number, paramsJson: string): Promise<number[]>;
    exportPhoto(
      outPath: string,
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      format: string,
      quality: number,
      dcpProfilePath?: string | null,
    ): Promise<unknown>;
    setDcpProfile(dcpPath: string | null, amount: number): Promise<boolean>;
  };
  defaultAdjustParamsJson(): string;
  readThumbnailJpeg(photoPath: string, maxEdge: number): Promise<Buffer>;
  listProjectsSummary(): unknown[];
  createProjectFile(name: string): string;
  loadProjectJson(projectPath: string): string;
  saveProjectJson(projectPath: string, projectJson: string): boolean;
  appendPhotosToProject(projectPath: string, photoPaths: string[]): string;
  renameProjectFile(projectPath: string, newName: string): string;
  deleteProjectFile(projectPath: string): boolean;
  listPresetsAll(): unknown[];
  savePresetFile(name: string, paramsJson: string, curvesJson: string | null): unknown;
  applyPresetFile(presetPath: string, currentParamsJson: string): unknown;
  deletePresetFile(presetPath: string): boolean;
  listDcpProfileDirs(): string[];
  addDcpProfileDir(dir: string): string[];
  removeDcpProfileDir(dir: string): string[];
  importDcpProfileFiles(paths: string[]): unknown[];
  listDcpProfiles(cameraMake: string | null, cameraModel: string | null): unknown[];
}

function loadNativeAddon(): NativeAddon {
  const candidates = [
    path.resolve(__dirname, '../native/pm_napi.node'),
    ...(process.resourcesPath
      ? [
          path.resolve(process.resourcesPath, 'native/pm_napi.node'),
          path.resolve(process.resourcesPath, 'app.asar.unpacked/native/pm_napi.node'),
        ]
      : []),
    path.resolve(process.cwd(), 'native/pm_napi.node'),
    path.resolve(process.cwd(), 'electron/native/pm_napi.node'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      // eslint-disable-next-line @typescript-eslint/no-require-imports
      return require(candidate) as NativeAddon;
    }
  }
  throw new Error(`Unable to find pm_napi.node in: ${candidates.join(', ')}`);
}

let addon: NativeAddon | null = null;
let bridge: InstanceType<NativeAddon['PixelMasterBridge']> | null = null;

function configureRuntimeEnv() {
  const roots = [
    ...(process.resourcesPath ? [process.resourcesPath] : []),
    process.cwd(),
    path.resolve(__dirname, '..'),
    path.resolve(__dirname, '../..'),
  ];
  if (!process.env.ORT_DYLIB_PATH) {
    const ortCandidates =
      process.platform === 'darwin'
        ? [
            'build/onnxruntime/lib/libonnxruntime.dylib',
            'native/libonnxruntime.dylib',
          ]
        : process.platform === 'win32'
          ? [
              'build/onnxruntime/lib/onnxruntime.dll',
              'native/onnxruntime.dll',
            ]
          : [
              'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0',
              'build/onnxruntime-gpu/lib/libonnxruntime.so',
              'build/qt-build/onnxruntime-gpu/lib/libonnxruntime.so',
              'native/libonnxruntime.so',
            ];
    for (const r of roots) {
      for (const rel of ortCandidates) {
        const cand = path.resolve(r, rel);
        if (fs.existsSync(cand)) {
          process.env.ORT_DYLIB_PATH = cand;
          break;
        }
      }
      if (process.env.ORT_DYLIB_PATH) break;
    }
  }
  if (!process.env.PM_RUNTIME_DIR && !process.env.PM_HALIDE_WORKER) {
    const exe = process.platform === 'win32' ? '.exe' : '';
    for (const r of roots) {
      const candidates = [
        path.resolve(r, 'runtime'),
        path.resolve(r, 'build/backend-workers-v50'),
        path.resolve(r, 'build/backend-workers-v49'),
        path.resolve(r, 'build/halide-workers'),
      ];
      const backends =
        process.platform === 'darwin'
          ? ['metal', 'opencl', 'cpu']
          : ['cuda', 'opencl', 'cpu'];
      const runtime = candidates.find((dir) =>
        backends.some((backend) =>
          fs.existsSync(path.join(dir, `pm-halide-worker-${backend}${exe}`)) ||
          fs.existsSync(path.join(dir, 'workers', `pm-halide-worker-${backend}${exe}`)),
        ),
      );
      if (runtime) {
        process.env.PM_RUNTIME_DIR = runtime;
        break;
      }
    }
  }
  if (!process.env.PM_RETOUCH_MODELS) {
    for (const r of roots) {
      const exportsDir = path.resolve(r, 'ml/exports');
      if (fs.existsSync(path.join(exportsDir, 'retouch/textured.onnx'))) {
        process.env.PM_RETOUCH_MODELS = exportsDir;
        break;
      }
    }
  }
  if (!process.env.PM_MODELS) {
    for (const r of roots) {
      const cand = path.resolve(r, 'models');
      if (
        fs.existsSync(path.join(cand, 'pretrained/face/scrfd_2.5g_bnkps.onnx')) ||
        fs.existsSync(path.join(cand, 'scrfd_2.5g_bnkps.onnx'))
      ) {
        process.env.PM_MODELS = cand;
        break;
      }
    }
  }
}

function ensureBridge() {
  configureRuntimeEnv();
  if (!addon) {
    addon = loadNativeAddon();
  }
  if (!bridge) {
    bridge = new addon.PixelMasterBridge();
  }
  return { addon, bridge };
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1560,
    height: 980,
    minWidth: 1120,
    minHeight: 720,
    backgroundColor: '#121215',
    title: 'PixelMaster Studio',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  if (process.env.VITE_DEV_SERVER_URL) {
    void win.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else {
    void win.loadFile(path.resolve(__dirname, '../dist/index.html'));
  }
}

export function registerIpc() {
  const imageExts = new Set([
    '.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2',
    '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp',
  ]);
  ipcMain.handle('pm:getStartupPhoto', () => {
    const arg = process.argv.find((a) => a.startsWith('--open='));
    if (arg) return arg.slice('--open='.length);
    const bare = process.argv.slice(1).find((a) => {
      if (a.startsWith('-')) return false;
      const ext = path.extname(a).toLowerCase();
      if (!imageExts.has(ext)) return false;
      try {
        return fs.statSync(a).isFile();
      } catch {
        return false;
      }
    });
    return bare ?? null;
  });

  ipcMain.handle('pm:probeBackend', async () => {
    const { bridge: b } = ensureBridge();
    return b.probeBackend();
  });

  ipcMain.handle('pm:defaultParamsJson', () => {
    const { addon: a } = ensureBridge();
    return a.defaultAdjustParamsJson();
  });

  ipcMain.handle('pm:loadPhoto', async (_e, photoPath: string) => {
    const { bridge: b } = ensureBridge();
    return b.loadPhoto(photoPath);
  });

  ipcMain.handle('pm:analyzePhoto', async (_e, force?: boolean) => {
    const { bridge: b } = ensureBridge();
    return b.analyzeCurrentPhoto(force ?? false);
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
      const { bridge: b } = ensureBridge();
      const out = await b.renderPreview(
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
        rgba: new Uint8Array(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength),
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
      const { bridge: b } = ensureBridge();
      const out = await b.renderRegion(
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
        rgba: new Uint8Array(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength),
        gpuMs: out.gpuMs,
      };
    },
  );

  ipcMain.handle('pm:getLocalOverlay', async (_e, mask: number, semantic: number) => {
    const { bridge: b } = ensureBridge();
    const out = await b.getLocalOverlay(mask, semantic);
    if (!out) return null;
    return {
      width: out.width,
      height: out.height,
      rgba: new Uint8Array(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength),
    };
  });

  ipcMain.handle('pm:applyCustomMasks', async (_e, docJson: string, cropJson: string | null) => {
    const { bridge: b } = ensureBridge();
    return b.applyCustomMasks(docJson, cropJson);
  });

  ipcMain.handle('pm:applyRemove', async (_e, opJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.applyRemoveOperation(opJson);
  });

  ipcMain.handle('pm:liquifyCommand', async (_e, cmdJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.liquifyCommand(cmdJson);
  });

  ipcMain.handle('pm:liquifyFreezeOverlay', async () => {
    const { bridge: b } = ensureBridge();
    const out = await b.liquifyFreezeOverlay();
    if (!out) return null;
    return {
      width: out.width,
      height: out.height,
      rgba: new Uint8Array(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength),
    };
  });

  ipcMain.handle('pm:liquifyWarpGrid', async (_e, maxEdge?: number) => {
    const { bridge: b } = ensureBridge();
    const out = await b.liquifyWarpGrid(maxEdge ?? 128);
    if (!out) return null;
    return {
      width: out.width,
      height: out.height,
      data: new Uint8Array(out.data.buffer, out.data.byteOffset, out.data.byteLength),
    };
  });

  ipcMain.handle('pm:liquifyBaseFrame', async () => {
    const { bridge: b } = ensureBridge();
    const out = await b.liquifyBaseFrame();
    if (!out) return null;
    return {
      width: out.width,
      height: out.height,
      rgba: new Uint8Array(out.rgba.buffer, out.rgba.byteOffset, out.rgba.byteLength),
    };
  });

  ipcMain.handle(
    'pm:computeWarpGrid',
    async (
      _e,
      req: { baseParamsJson: string; liveParamsJson: string; gridW?: number; gridH?: number },
    ) => {
      const { bridge: b } = ensureBridge();
      const out = await b.computeWarpGrid(
        req.baseParamsJson,
        req.liveParamsJson,
        req.gridW ?? 96,
        req.gridH ?? 96,
      );
      if (!out) return null;
      return {
        width: out.width,
        height: out.height,
        data: new Uint8Array(out.data.buffer, out.data.byteOffset, out.data.byteLength),
      };
    },
  );

  ipcMain.handle('pm:repairCommand', async (_e, cmdJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.repairCommand(cmdJson);
  });

  ipcMain.handle('pm:aiRemoveCommand', async (_e, cmdJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.aiRemoveCommand(cmdJson);
  });

  ipcMain.handle('pm:autoStraighten', async (_e, paramsJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.autoStraighten(paramsJson);
  });

  ipcMain.handle('pm:autoPerspective', async (_e, paramsJson: string, mode: string) => {
    const { bridge: b } = ensureBridge();
    const raw = await b.autoPerspective(paramsJson, mode);
    return JSON.parse(raw) as { straighten: number; keystoneV: number; keystoneH: number };
  });

  ipcMain.handle('pm:pickPointColor', async (_e, nx: number, ny: number, paramsJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.pickPointColor(nx, ny, paramsJson);
  });

  ipcMain.handle(
    'pm:exportPhoto',
    async (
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
    ) => {
      const { bridge: b } = ensureBridge();
      return b.exportPhoto(
        req.outPath,
        req.paramsJson,
        req.curvesJson,
        req.localCurvesJson,
        req.format,
        req.quality,
        req.dcpProfilePath ?? null,
      );
    },
  );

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
  ipcMain.handle('pm:profiles:setDcp', async (_e, dcpPath: string | null, amount: number) => {
    const { bridge: b } = ensureBridge();
    return b.setDcpProfile(dcpPath ?? null, amount);
  });

  ipcMain.handle('pm:readThumbnail', async (_e, photoPath: string, maxEdge: number) => {
    const { addon: a } = ensureBridge();
    const buf = await a.readThumbnailJpeg(photoPath, maxEdge);
    return `data:image/jpeg;base64,${buf.toString('base64')}`;
  });

  ipcMain.handle('pm:projects:list', () => ensureBridge().addon.listProjectsSummary());
  ipcMain.handle('pm:projects:create', (_e, name: string) => ensureBridge().addon.createProjectFile(name));
  ipcMain.handle('pm:projects:load', (_e, p: string) => ensureBridge().addon.loadProjectJson(p));
  ipcMain.handle('pm:projects:save', (_e, p: string, json: string) => ensureBridge().addon.saveProjectJson(p, json));
  ipcMain.handle('pm:projects:append', (_e, p: string, photos: string[]) =>
    ensureBridge().addon.appendPhotosToProject(p, photos),
  );
  ipcMain.handle('pm:projects:rename', (_e, p: string, name: string) => ensureBridge().addon.renameProjectFile(p, name));
  ipcMain.handle('pm:projects:delete', (_e, p: string) => ensureBridge().addon.deleteProjectFile(p));

  ipcMain.handle('pm:presets:list', () => ensureBridge().addon.listPresetsAll());
  ipcMain.handle('pm:presets:save', (_e, name: string, pJson: string, cJson: string | null) =>
    ensureBridge().addon.savePresetFile(name, pJson, cJson),
  );
  ipcMain.handle('pm:presets:apply', (_e, presetPath: string, currentParamsJson: string) =>
    ensureBridge().addon.applyPresetFile(presetPath, currentParamsJson),
  );
  ipcMain.handle('pm:presets:delete', (_e, presetPath: string) => ensureBridge().addon.deletePresetFile(presetPath));

  ipcMain.handle('pm:dialog:openPhotos', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择照片或 RAW 文件',
      properties: ['openFile', 'multiSelections'],
      filters: [
        {
          name: 'Images & RAW',
          extensions: ['arw', 'nef', 'cr2', 'cr3', 'dng', 'raf', 'orf', 'rw2', 'jpg', 'jpeg', 'png', 'tif', 'tiff', 'webp'],
        },
      ],
    });
    return res.canceled ? [] : res.filePaths;
  });

const PHOTO_EXTENSIONS = new Set([
  '.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2',
  '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp',
]);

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

  ipcMain.handle('pm:dialog:openPhotosFolder', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择图片文件夹',
      properties: ['openDirectory'],
    });
    if (res.canceled || !res.filePaths[0]) return [];
    return collectPhotoFiles(res.filePaths[0]);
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
      filters: [
        {
          name: 'DNG Camera Profiles',
          extensions: ['dcp'],
        },
      ],
    });
    return res.canceled ? [] : res.filePaths;
  });

  ipcMain.handle('pm:dialog:pickFolder', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择目录',
      properties: ['openDirectory', 'createDirectory'],
    });
    return res.canceled ? null : res.filePaths[0] ?? null;
  });
}

if (process.env.PM_ELECTRON_LIBRARY_ONLY !== '1') {
  void app.whenReady().then(() => {
    registerIpc();
    createWindow();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
      }
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });
}
