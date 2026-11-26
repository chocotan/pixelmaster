import { app, BrowserWindow, dialog, ipcMain } from 'electron';
import fs from 'node:fs';
import path from 'node:path';

interface NativeAddon {
  PixelMasterBridge: new () => {
    probeBackend(): Promise<unknown>;
    loadPhoto(photoPath: string): Promise<unknown>;
    analyzeCurrentPhoto(): Promise<unknown>;
    renderPreview(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      maxWidth: number,
      maxHeight: number,
      neutralCompare: boolean | null,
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
    getLocalOverlay(mask: number, semantic: number): Promise<{ width: number; height: number; rgba: Buffer } | null>;
    applyCustomMasks(documentJson: string, cropJson: string | null): Promise<boolean>;
    applyRemoveOperation(operationJson: string): Promise<number>;
    autoStraighten(paramsJson: string): Promise<number>;
    pickPointColor(nx: number, ny: number, paramsJson: string): Promise<number[]>;
    exportPhoto(
      outPath: string,
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      format: string,
      quality: number,
    ): Promise<unknown>;
  };
  defaultAdjustParamsJson(): string;
  readThumbnailJpeg(photoPath: string, maxEdge: number): Buffer;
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
}

function loadNativeAddon(): NativeAddon {
  const candidates = [
    path.resolve(__dirname, '../native/pm_napi.node'),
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
    process.cwd(),
    path.resolve(__dirname, '..'),
    path.resolve(__dirname, '../..'),
  ];
  if (!process.env.ORT_DYLIB_PATH) {
    for (const r of roots) {
      for (const rel of [
        'build/onnxruntime-gpu/lib/libonnxruntime.so.1.29.0',
        'build/onnxruntime-gpu/lib/libonnxruntime.so',
        'build/qt-build/onnxruntime-gpu/lib/libonnxruntime.so',
      ]) {
        const cand = path.resolve(r, rel);
        if (fs.existsSync(cand)) {
          process.env.ORT_DYLIB_PATH = cand;
          break;
        }
      }
      if (process.env.ORT_DYLIB_PATH) break;
    }
  }
  if (!process.env.PM_MODELS) {
    for (const r of roots) {
      const cand = path.resolve(r, 'models');
      if (fs.existsSync(path.join(cand, 'scrfd_2.5g_bnkps.onnx'))) {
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

  ipcMain.handle('pm:analyzePhoto', async () => {
    const { bridge: b } = ensureBridge();
    return b.analyzeCurrentPhoto();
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

  ipcMain.handle('pm:autoStraighten', async (_e, paramsJson: string) => {
    const { bridge: b } = ensureBridge();
    return b.autoStraighten(paramsJson);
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
      );
    },
  );

  ipcMain.handle('pm:readThumbnail', (_e, photoPath: string, maxEdge: number) => {
    const { addon: a } = ensureBridge();
    const buf = a.readThumbnailJpeg(photoPath, maxEdge);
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

  ipcMain.handle('pm:dialog:pickFolder', async () => {
    const res = await dialog.showOpenDialog({
      title: '选择导出目录',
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
