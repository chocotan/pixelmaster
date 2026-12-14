import type {
  BodySupportReport,
  GlobalHistogramRequest,
  NativeOperationIntent,
  RenderPreviewRequest,
  RenderRegionRequest,
  RenderViewportRequest,
} from '../shared/renderProtocol';
import {
  createNativeRenderScheduler,
  intentFromNativeCall,
  policyForOperationIntent,
} from './renderScheduler';
import { app } from 'electron';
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
    cancelModelWork?(): void;
    resetCancellation(): void;
    getProgress(): NativeProgressSnapshot | null;
    clearProgress(): void;
    close(): Promise<boolean>;
    probeBackend(): Promise<unknown>;
    loadPhoto(photoPath: string, deferAnalysis?: boolean): Promise<unknown>;
    analyzeCurrentPhoto(force?: boolean): Promise<unknown>;
    renderPreview(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      maxWidth: number,
      maxHeight: number,
      neutralCompare: boolean | null,
      interactive?: boolean | null,
      skipHistogram?: boolean | null,
    ): Promise<{
      width: number;
      height: number;
      rgba: Buffer;
      gpuMs: number;
      histR: number[];
      timings?: Record<string, unknown>;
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
      outputWidth?: number | null,
      outputHeight?: number | null,
    ): Promise<{
      originX: number;
      originY: number;
      width: number;
      height: number;
      pixelWidth?: number;
      pixelHeight?: number;
      fullWidth: number;
      fullHeight: number;
      rgba: Buffer;
      gpuMs: number;
      timings?: Record<string, unknown>;
      bodySupport?: BodySupportReport | null;
    }>;
    renderViewport?(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      originX: number,
      originY: number,
      width: number,
      height: number,
      outputWidth: number,
      outputHeight: number,
      neutralCompare: boolean | null,
      interactive?: boolean | null,
      targetEpoch?: number,
    ): Promise<{
      originX: number;
      originY: number;
      width: number;
      height: number;
      pixelWidth?: number;
      pixelHeight?: number;
      fullWidth: number;
      fullHeight: number;
      rgba: Buffer;
      gpuMs: number;
      timings?: Record<string, unknown>;
      bodySupport?: BodySupportReport | null;
    }>;
    renderCropPreview?(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      outputWidth: number,
      outputHeight: number,
      neutralCompare: boolean,
    ): Promise<{
      originX: number;
      originY: number;
      width: number;
      height: number;
      pixelWidth?: number;
      pixelHeight?: number;
      fullWidth: number;
      fullHeight: number;
      rgba: Buffer;
      gpuMs: number;
      timings?: Record<string, unknown>;
      bodySupport?: BodySupportReport | null;
    }>;
    computeGlobalHistogram?(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      maxEdge?: number | null,
    ): Promise<{
      histR: number[];
      histG: number[];
      histB: number[];
      histLuma: number[];
      gpuMs?: number;
      timings?: Record<string, unknown>;
    }>;
    getLocalOverlay(mask: number, semantic: number, paramsJson?: string, sourcePath?: string): Promise<{ width: number; height: number; rgba: Buffer; paramsJson?: string | null } | null>;
    getCustomMaskOverlay?(documentJson: string, slot: number, paramsJson: string, sourcePath?: string): Promise<{ width: number; height: number; rgba: Buffer; paramsJson?: string | null } | null>;
    applyCustomMasks(documentJson: string, cropJson: string | null): Promise<boolean>;
    pickCustomMaskSample?(nx: number, ny: number, paramsJson: string): Promise<number[]>;
    applyRemoveOperation(operationJson: string): Promise<number>;
    liquifyCommand(commandJson: string): Promise<string>;
    liquifyFreezeOverlay(paramsJson: string, sourcePath: string): Promise<{ width: number; height: number; rgba: Buffer; paramsJson?: string | null } | null>;
    liquifyWarpGrid(maxEdge?: number | null): Promise<{ width: number; height: number; data: Buffer } | null>;
    computeWarpGrid(
      baseParamsJson: string,
      liveParamsJson: string,
      gridW: number,
      gridH: number,
    ): Promise<{ width: number; height: number; data: Buffer; bodySupport?: BodySupportReport | null } | null>;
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
    readThumbnailCached(path: string, maxEdge: number): Promise<Buffer>;
    prewarmStartupModels(): Promise<boolean>;
    scheduleRawWindow(libraryPaths: string[], activeIndex: number): boolean;
    cancelRawWindow(): boolean;
    planSyncPrebake(
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      dcpProfilePath: string | null,
      hasCustomMasks: boolean,
      hasManualTools: boolean,
    ): Promise<{
      kind: 'fastPalette' | 'fullPortrait';
      needsAnalysis: boolean;
      activeStageCount: number;
      hasShapeWarp: boolean;
      hasPersonOrLocalMask: boolean;
      hasAiDenoise: boolean;
      heavyGpuConcurrency: number;
    }>;
    loadEffectPyramidPreview(
      photoPath: string,
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      dcpProfilePath: string | null,
      customMaskDigestHex: string | null,
      targetEpoch: number,
      maxEdge: number,
      hasAuxiliaryState?: boolean,
    ): Promise<{ maxEdge: number; width: number; height: number; rgba: Buffer } | null>;
    prepareSinglePhoto(
      photoPath: string,
      includeAnalysis: boolean,
      projectEpoch: number,
      targetEpoch: number,
    ): Promise<boolean>;
    loadProjectPrepState(
      projectEpoch: number,
      photoPath: string,
    ): Promise<{ targetEpoch: number; stateJson: string } | null>;
    prebakeTargetPhoto(
      photoPath: string,
      paramsJson: string,
      curvesJson: string | null,
      localCurvesJson: string | null,
      dcpProfilePath: string | null,
      customMaskDigestHex: string | null,
      targetEpoch: number,
      hasAuxiliaryState?: boolean,
    ): Promise<boolean>;
    gpuBudgetSnapshotJson(): Promise<string>;
    trimIdleResources(aggressive?: boolean): Promise<boolean>;
  };
  defaultAdjustParamsJson(): string;
  readThumbnailJpeg(photoPath: string, maxEdge: number): Promise<Buffer>;
  ProjectFileIo?: new () => {
    drainWrites(): void;
    listProjectsSummary(): Promise<unknown[]>;
    createProjectFile(name: string): Promise<string>;
    loadProjectJson(projectPath: string): Promise<string>;
    saveProjectJson(projectPath: string, projectJson: string): Promise<boolean>;
    appendPhotosToProject(projectPath: string, photoPaths: string[]): Promise<string>;
    renameProjectFile(projectPath: string, newName: string): Promise<string>;
    deleteProjectFile(projectPath: string): Promise<boolean>;
    listPresetsAll(): Promise<unknown[]>;
    savePresetFile(name: string, paramsJson: string, curvesJson: string | null): Promise<unknown>;
    applyPresetFile(presetPath: string, currentParamsJson: string): Promise<unknown>;
    deletePresetFile(presetPath: string): Promise<boolean>;
    listDcpProfileDirs(): Promise<string[]>;
    addDcpProfileDir(dir: string): Promise<string[]>;
    removeDcpProfileDir(dir: string): Promise<string[]>;
    importDcpProfileFiles(paths: string[]): Promise<unknown[]>;
    listDcpProfiles(cameraMake: string | null, cameraModel: string | null): Promise<unknown[]>;
  };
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

export function resolveQaNativeAddon(override: string | undefined, packaged: boolean): string | null {
  if (!override) return null;
  if (packaged) throw new Error('PM_QA_NATIVE_ADDON is only available in unpackaged development/QA runs');
  if (!path.isAbsolute(override) || path.extname(override) !== '.node' || !fs.statSync(override).isFile()) {
    throw new Error('PM_QA_NATIVE_ADDON must be an existing absolute .node file');
  }
  return fs.realpathSync(override);
}

function loadNativeAddon(): NativeAddon {
  const qaAddon = resolveQaNativeAddon(process.env.PM_QA_NATIVE_ADDON, app.isPackaged);
  if (qaAddon) {
    console.info(`[PixelMaster QA] native addon: ${qaAddon}`);
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    return require(qaAddon) as NativeAddon;
  }
  const candidates = [
    path.resolve(__dirname, '../../native/pm_napi.node'),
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
      try {
        // eslint-disable-next-line @typescript-eslint/no-require-imports
        return require(candidate) as NativeAddon;
      } catch (error) {
        if (process.platform !== 'win32') throw error;
        throw new Error(
          `无法加载原生模块 ${candidate}。请检查同目录的依赖 DLL 是否完整，以及 Microsoft Visual C++ 运行库（${process.arch}）是否已安装。\n${String(error)}`,
          { cause: error },
        );
      }
    }
  }
  if (process.platform === 'win32') {
    throw new Error(`找不到原生模块 pm_napi.node，请完整解压或重新安装应用。\n已检查：\n${candidates.join('\n')}`);
  }
  throw new Error(`Unable to find pm_napi.node in: ${candidates.join(', ')}`);
}

function configureRuntimeEnv() {
  // Windows lacks renderer/CUDA UUID matching. Cover both bridge slots and models that read the env directly.
  if (process.platform === 'win32') process.env.PM_AI_CPU ??= '1';
  const roots = [
    ...(process.resourcesPath ? [process.resourcesPath] : []),
    process.cwd(),
    path.resolve(__dirname, '../..'),
    path.resolve(__dirname, '../../..'),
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

type RawNativeBridge = InstanceType<NativeAddon['PixelMasterBridge']>;

export type NativeRegionRawOutput = Awaited<ReturnType<RawNativeBridge['renderRegion']>>;
export type NativePreviewRawOutput = Awaited<ReturnType<RawNativeBridge['renderPreview']>>;
export type NativeHistogramRawOutput = {
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
  gpuMs?: number;
  timings?: Record<string, unknown>;
};

export interface TypedNativeRequestDispatch {
  renderViewportRequest?(
    req: RenderViewportRequest,
  ): Promise<
    | { kind: 'region'; out: NativeRegionRawOutput }
    | { kind: 'preview'; out: NativePreviewRawOutput }
  >;
  computeGlobalHistogramRequest?(req: GlobalHistogramRequest): Promise<NativeHistogramRawOutput>;
  renderPreviewRequest?(req: RenderPreviewRequest): Promise<NativePreviewRawOutput>;
  renderRegionRequest?(req: RenderRegionRequest): Promise<NativeRegionRawOutput>;
}

export type ScheduledNativeBridge = RawNativeBridge & TypedNativeRequestDispatch;

let addon: NativeAddon | null = null;
let bridge: ScheduledNativeBridge | null = null;

function getAddon(): NativeAddon {
  if (!addon) {
    configureRuntimeEnv();
    addon = loadNativeAddon();
  }
  return addon;
}

function defaultBridgeConfigJson(pipelineCacheSlot: 'ui' | 'worker'): string {
  const cfg: Record<string, string> = {
    backend: process.env.PM_AI_CPU === '1' ? 'cpu' : 'auto',
    pipelineCacheSlot,
  };
  if (process.env.PM_MODELS) cfg.modelsDir = process.env.PM_MODELS;
  if (process.env.PM_RETOUCH_MODELS) cfg.retouchModelsDir = process.env.PM_RETOUCH_MODELS;
  if (process.env.PM_AI_CACHE_DIR) cfg.cacheDir = process.env.PM_AI_CACHE_DIR;
  if (process.env.ORT_DYLIB_PATH) cfg.ortLibrary = process.env.ORT_DYLIB_PATH;
  return JSON.stringify(cfg);
}

function scheduledBridge(native: RawNativeBridge): ScheduledNativeBridge {
  const scheduler = createNativeRenderScheduler(() => native.cancel());
  let idleTimer: NodeJS.Timeout | undefined;
  let activeCalls = 0;
  let closing = false;

  async function trackActivity<T>(run: () => Promise<T>): Promise<T> {
    clearTimeout(idleTimer);
    activeCalls++;
    try {
      return await run();
    } finally {
      if (--activeCalls === 0 && !closing) {
        idleTimer = setTimeout(() => {
          void proxy.trimIdleResources(false).catch((error) => {
            if (!/cancelled/i.test(String(error))) console.warn('[PixelMaster] idle trim failed', error);
          });
        }, 30_000);
        idleTimer.unref();
      }
    }
  }

  function dispatchWithIntent<T>(intent: NativeOperationIntent, invoke: () => Promise<T>): Promise<T> {
    const policy = policyForOperationIntent(intent);
    if (policy.mode === 'independent') return invoke();
    if (policy.mode === 'tracked') return trackActivity(invoke);
    if (policy.boundary === 'close') {
      closing = true;
      native.cancelModelWork?.();
    }
    if (policy.boundary) scheduler.invalidate();
    // Reclamation must neither revive cancelled work nor schedule another trim.
    if (policy.idleTrim) return scheduler.submit(policy, invoke);

    const queuedAt = performance.now();
    return trackActivity(() => scheduler.submit(policy, async () => {
      const schedulerWaitMs = performance.now() - queuedAt;
      native.resetCancellation();
      const result = await invoke();
      if (result && typeof result === 'object' && 'timings' in result &&
          result.timings && typeof result.timings === 'object') {
        Object.assign(result.timings, { schedulerWaitMs });
      }
      return result;
    }));
  }

  // Sole production converter from typed desktop request objects to positional N-API addon calls.
  const typedMethods: Required<TypedNativeRequestDispatch> = {
    async renderViewportRequest(req: RenderViewportRequest) {
      const interactive = req.interactive ?? false;
      const roi = req.roi ?? null;
      const fullW = req.fullWidth && req.fullWidth > 0 ? req.fullWidth : (roi?.width ?? req.outputWidth);
      const fullH = req.fullHeight && req.fullHeight > 0 ? req.fullHeight : (roi?.height ?? req.outputHeight);

      if (req.uncropped) {
        if (roi) throw new Error('Crop preview requires a complete uncropped source');
        if (!native.renderCropPreview) throw new Error('Native crop preview renderer is unavailable');
        const out = await dispatchWithIntent(
          { kind: 'renderCropPreview', neutralCompare: req.neutralCompare },
          () => native.renderCropPreview!(
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            req.outputWidth,
            req.outputHeight,
            req.neutralCompare,
          ),
        );
        return { kind: 'region', out };
      }

      if (typeof native.renderViewport === 'function') {
        const out = await dispatchWithIntent(
          { kind: 'renderViewport', neutralCompare: req.neutralCompare, interactive, cameraOverview: req.cameraOverview },
          () => native.renderViewport!(
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            roi ? roi.originX : 0,
            roi ? roi.originY : 0,
            roi ? roi.width : fullW,
            roi ? roi.height : fullH,
            req.outputWidth,
            req.outputHeight,
            req.neutralCompare,
            interactive,
            req.targetEpoch,
          ),
        );
        return { kind: 'region', out };
      }

      const isSubRegion = Boolean(
        roi &&
          fullW > 0 &&
          fullH > 0 &&
          (roi.originX > 0 || roi.originY > 0 || roi.width < fullW || roi.height < fullH),
      );
      if (isSubRegion && roi) {
        const out = await dispatchWithIntent(
          { kind: 'renderRegion', interactive },
          () => native.renderRegion(
            req.paramsJson,
            req.curvesJson,
            req.localCurvesJson,
            roi.originX,
            roi.originY,
            roi.width,
            roi.height,
            req.neutralCompare,
            interactive,
            req.outputWidth,
            req.outputHeight,
          ),
        );
        return { kind: 'region', out };
      }

      const out = await dispatchWithIntent(
        {
          kind: 'renderPreview',
          neutralCompare: req.neutralCompare,
          interactive,
          skipHistogram: true,
          blendKey: req.paramsJson,
        },
        () => native.renderPreview(
          req.paramsJson,
          req.curvesJson,
          req.localCurvesJson,
          req.outputWidth,
          req.outputHeight,
          req.neutralCompare,
          interactive,
          true,
        ),
      );
      return { kind: 'preview', out };
    },

    computeGlobalHistogramRequest(req: GlobalHistogramRequest) {
      const maxEdge = req.maxEdge ?? 512;
      if (typeof native.computeGlobalHistogram === 'function') {
        return dispatchWithIntent(
          { kind: 'computeGlobalHistogram' },
          () => native.computeGlobalHistogram!(req.paramsJson, req.curvesJson, req.localCurvesJson, maxEdge),
        );
      }
      return dispatchWithIntent(
        {
          kind: 'renderPreview',
          neutralCompare: req.neutralCompare ?? false,
          interactive: false,
          skipHistogram: false,
          blendKey: req.paramsJson,
        },
        () => native.renderPreview(
          req.paramsJson,
          req.curvesJson,
          req.localCurvesJson,
          maxEdge,
          maxEdge,
          req.neutralCompare ?? false,
          false,
          false,
        ),
      );
    },

    renderPreviewRequest(req: RenderPreviewRequest) {
      const interactive = req.interactive ?? false;
      const skipHistogram = req.skipHistogram ?? false;
      return dispatchWithIntent(
        {
          kind: 'renderPreview',
          neutralCompare: req.neutralCompare,
          interactive,
          skipHistogram,
          blendKey: req.paramsJson,
        },
        () => native.renderPreview(
          req.paramsJson,
          req.curvesJson,
          req.localCurvesJson,
          req.maxWidth,
          req.maxHeight,
          req.neutralCompare,
          interactive,
          req.skipHistogram,
        ),
      );
    },

    renderRegionRequest(req: RenderRegionRequest) {
      const interactive = req.interactive ?? false;
      return dispatchWithIntent(
        { kind: 'renderRegion', interactive },
        () => native.renderRegion(
          req.paramsJson,
          req.curvesJson,
          req.localCurvesJson,
          req.originX,
          req.originY,
          req.width,
          req.height,
          req.neutralCompare,
          interactive,
          req.outputWidth ?? null,
          req.outputHeight ?? null,
        ),
      );
    },
  };

  const proxy = new Proxy(native as ScheduledNativeBridge, {
    get(target, property) {
      if (typeof property === 'string' && property in typedMethods) {
        return typedMethods[property as keyof typeof typedMethods];
      }
      const method = Reflect.get(target, property);
      if (typeof method !== 'function') return method;
      return (...args: unknown[]) => {
        const intent = intentFromNativeCall(String(property), args);
        const policy = policyForOperationIntent(intent);
        if (policy.mode === 'independent') return Reflect.apply(method, target, args);
        const finalArgs = intent.kind === 'loadPhoto' ? [args[0], true] : args;
        return dispatchWithIntent(intent, async () => Reflect.apply(method, target, finalArgs));
      };
    },
  });
  return proxy;
}

export function ensureBridge() {
  const addon = getAddon();
  bridge ??= scheduledBridge(new addon.PixelMasterBridge(defaultBridgeConfigJson('ui')));
  return { addon, bridge };
}

/** The persistent export worker owns its own queue and cancellation generation. */
export function createBridgeInstance() {
  const addon = getAddon();
  return new addon.PixelMasterBridge(defaultBridgeConfigJson('worker'));
}
