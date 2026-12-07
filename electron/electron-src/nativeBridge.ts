import fs from 'node:fs';
import path from 'node:path';

export interface NativeProgressSnapshot {
  operation: string;
  stage: string;
  fraction: number;
  seq: number;
}

export interface NativeAddon {
  PixelMasterBridge: new (configJson?: string) => {
    cancel(): void;
    resetCancellation(): void;
    getProgress(): NativeProgressSnapshot | null;
    clearProgress(): void;
    close(): Promise<boolean>;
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

export function bufferToUint8Array(buf: Buffer): Uint8Array {
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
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
        ? ['build/onnxruntime/lib/libonnxruntime.dylib', 'native/libonnxruntime.dylib']
        : process.platform === 'win32'
          ? ['build/onnxruntime/lib/onnxruntime.dll', 'native/onnxruntime.dll']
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
        process.platform === 'darwin' ? ['metal', 'opencl', 'cpu'] : ['cuda', 'opencl', 'cpu'];
      const runtime = candidates.find((dir) =>
        backends.some(
          (backend) =>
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

let addon: NativeAddon | null = null;
let bridge: InstanceType<NativeAddon['PixelMasterBridge']> | null = null;

export function ensureBridge() {
  configureRuntimeEnv();
  if (!addon) {
    addon = loadNativeAddon();
  }
  if (!bridge) {
    bridge = new addon.PixelMasterBridge();
  }
  return { addon, bridge };
}

/** Spawn an isolated native Session (used by the background export queue). */
export function createBridgeInstance() {
  configureRuntimeEnv();
  if (!addon) {
    addon = loadNativeAddon();
  }
  return new addon.PixelMasterBridge();
}
