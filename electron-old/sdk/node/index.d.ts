export interface SdkConfig {
  modelsDir?: string;
  retouchModelsDir?: string;
  /** Omit or pass null to disable persistent analysis caching, even with PM_AI_CACHE_DIR set. */
  cacheDir?: string | null;
  /** ONNX Runtime is initialized once per process. */
  ortLibrary?: string;
  /** Defaults to cpu for analysis/retouch/RawNIND; rendering remains wgpu. Explicit auto is preserved; other values are retired and rejected. */
  backend?: 'auto' | 'cuda' | 'metal' | 'opencl' | 'cpu';
  /** Defaults to wgpu (compiled by default); explicit value overrides PM_RENDER_BACKEND. halide is retired and rejected. */
  renderBackend?: 'halide' | 'wgpu';
  nativeAddonPath?: string;
}
export interface AnalysisSummary {
  sourceWidth: number; sourceHeight: number; proxyWidth: number; proxyHeight: number;
  facesCount: number; posesCount: number; hasMasks: boolean; fromCache: boolean;
  hasRetouchPatches: boolean; warnings: string[];
}
export type CurveBank = [Array<[number,number]>,Array<[number,number]>,Array<[number,number]>,Array<[number,number]>];
/** Adjustment names and units are the same as pixelmaster defaults -> params. */
export interface Adjustments {
  exposure?: number; contrast?: number; saturation?: number; kelvin?: number;
  blemish?: number; skinSmooth?: number; neutralGrayStereoscopic?: number;
  retouchTextured?: number; retouchNeutralGray?: number; retouchBlemish?: number; retouchBlemishLegacy?: number;
  retouchFlw?: number; retouchFaceSkinUnify?: number; retouchBodyHLSmooth?: number;
  retouchBodyNeutralGray?: number; retouchEyeHxs?: number;
  retouchBodyBlemish?: number; retouchBodyBlemishDeep?: number; retouchQuzhi?: number;
  makeupProtect?: number; retouchTtw?: number; retouchYzw?: number;
  retouchQyd?: number; retouchWocanKeep?: number; retouchCw?: number;
  retouchJw?: number; retouchSxb?: number; retouchSxbCd?: number; retouchSxbYy?: number;
  retouchHuxu?: number; retouchQhq?: number; retouchQhz?: number;
  retouchMow?: number; retouchCzw?: number; retouchFuru?: number;
  retouchWg?: number; retouchLk?: number; retouchYcxc?: number; retouchYcby?: number;
  retouchQsf?: number; retouchHairSmooth?: number; retouchHairGloss?: number;
  retouchHairGray?: number; retouchHairPart?: number; retouchHairStrand?: number;
  retouchHairColorUnify?: number; retouchClothesDetail?: number; retouchClothesCoarse?: number;
  retouchHandVeins?: number; retouchHandNeutral?: number;
  skinWhiten?: number; skinTemperature?: number; skinTint?: number;
  faceSlim?: number; activeFace?: number;
  [name: string]: unknown;
}
export interface Recipe {
  version: 1; params: Adjustments; curves?: CurveBank;
  localCurves?: Record<string,CurveBank>; dcpProfilePath?: string | null;
}
export interface PreviewOptions { maxWidth?: number; maxHeight?: number; neutralCompare?: boolean; }
/** Actual host measurements inside one RAW prepare. Child intervals are included in their parent wall time. */
export interface RawModelTiming { attempts: number; completed: number; wallMs: number; }
export interface RawRunStats extends RawModelTiming {
  inputCopyMs: number; runMs: number; outputCopyMs: number;
  runAttempts: number; runCompleted: number;
}
export interface RawProfileCounters {
  wallMs: number; success: boolean;
  modelLoad: RawModelTiming;
  calibration: { measurement: RawModelTiming; runs: RawRunStats };
  inference: RawRunStats;
  windows: { prepareMs: number; inputReadbackMs: number; outputUploadMs: number; developMs: number; spoolWriteMs: number };
  replay: { operation: RawModelTiming; sourceReadMs: number; dcpPrepareMs: number; dcpEncodeMs: number;
    blendReadbackMs: number; spoolWriteMs: number };
  sourceBuild: RawModelTiming; publication: RawModelTiming;
  provider: { model: string; weightsSha256: string; loadSessionId: number; graphProviders: string[];
    selectedCudaDeviceId: number | null; gpuUuid: string | null } | null;
}
export interface RenderStageTimings {
  /** ORT totals include actual calibration + image runs; rawPrepare separates them. */
  ortLoadMs?: number; ortRunMs?: number;
  rawPrepare?: RawProfileCounters[];
  lockWaitMs: number; prepareMs: number; l1Ms: number; ortMs: number;
  cpuComposeMs: number; backendWallMs: number; l3TransferMs: number; histogramMs: number;
  /** Host wgpu preparation/encoding; device execution wait belongs to readbackMs. */
  wgpuMs?: number | null;
  /** Submission, GPU wait, mapping and bit-preserving copy wall time. */
  readbackMs?: number | null;
  totalNativeMs: number; cacheStatus: string; provider?: string | null; deviceName?: string | null;
}
export interface Frame {
  timings?: RenderStageTimings;
  width: number; height: number; rgba: Uint8Array; gpuMs: number;
  rowStride: number; pixelFormat: 'rgba8'; colorSpace: 'srgb'; alphaMode: 'straight';
  histR: number[]; histG: number[]; histB: number[]; histLuma: number[];
}
export interface RegionFrame {
  timings?: RenderStageTimings;
  originX: number; originY: number; width: number; height: number;
  fullWidth: number; fullHeight: number; rgba: Uint8Array; gpuMs: number;
}
export interface ExportOptions { path: string; format?: 'jpg'|'jpeg'|'png'|'tif'|'tiff'|'exr'; quality?: number; }
export interface HdrColorMetadata {
  primaries: [[number, number], [number, number], [number, number]];
  whiteXy: [number, number]; referenceWhiteNits: number; peakLinear: number; transfer: string;
}
export interface ExportResult {
  outPath: string; width: number; height: number; ms: number; bytesWritten: number;
  /** Actual encoded HDR frame metadata; absent for SDR exports and older addons. */
  hdrColorMetadata?: HdrColorMetadata | null;
}
export interface PhotoInfo { path: string; width: number; height: number; isRaw: boolean; format: string; rawDenoiseReady?: boolean; rawDenoiseUnavailableReason?: string | null; aiAnalysis?: AnalysisSummary; [name: string]: unknown; }
/** Native backend identity uses the render contract's existing snake_case keys. */
export interface RendererIdentity {
  backend: string; device_index: number; name: string; uuid: string;
  compute_capability_major: number; compute_capability_minor: number;
  cuda_driver_api_version: number; nvidia_kernel_driver: string; halide_target: string;
  ptx_target: string; platform_name: string; platform_vendor: string; device_vendor: string; device_type: string;
}
export interface HdrExportCapabilities {
  pixelFormat: 'rgba-f32'; colorSpace: 'linear-rec709-d65'; referenceWhiteNits: number;
  alphaMode: 'straight'; sourceDecodePixelFormat: 'rgba-f16'; preview: false;
  supportedScopes: string[]; limitations: string[];
}
export interface RenderBackendCapability {
  backend: 'halide' | 'wgpu';
  /** Build availability only; reading capabilities never probes hardware. */
  compiled: boolean; supportedScopes: string[]; limitations: string[];
}
export interface Capabilities {
  sdkVersion: string; sdkAbiVersion: number; recipeVersion: number;
  renderSchemaRevision?: number; aotPipelineRevision?: number; analysisRevision?: string;
  /** Existing preview fields retain their original meaning. */
  pixelFormat: string; colorSpace: string; cacheEnabled: boolean; modelsConfigured: boolean; missingModels: string[];
  /** Additive fields may be absent when using an older native addon. */
  exportFormats?: Array<'jpg' | 'png' | 'tiff' | 'exr'>;
  hdrExport?: HdrExportCapabilities;
  rendererIdentity?: RendererIdentity | null;
  renderBackends?: RenderBackendCapability[];
}
/** Native snapshot integers are exact decimal strings, including u64 keys above 2^53. */
export type SnapshotInteger = string;
export interface CancellationState { generation: SnapshotInteger; cancelled: boolean; }
export interface AcceptedRevisionSnapshot {
  source_id: SnapshotInteger; source_revision: SnapshotInteger; source_analysis_revision: SnapshotInteger;
  ai_revision: SnapshotInteger; geometry_revision: SnapshotInteger; curve_revision: SnapshotInteger;
  sidecars: Record<string, SnapshotInteger>; schema_revision: SnapshotInteger; aot_revision: SnapshotInteger;
  params_revision: SnapshotInteger; generation: SnapshotInteger;
}
export interface WgpuRevisionSnapshot {
  backend: 'wgpu'; source_content: [SnapshotInteger, SnapshotInteger, SnapshotInteger];
  sidecars: {
    source: [SnapshotInteger, SnapshotInteger]; mask_bank: SnapshotInteger; ai_mask: SnapshotInteger;
    portrait_mask: SnapshotInteger; active_face: SnapshotInteger; geometry: SnapshotInteger;
    local_curve: SnapshotInteger; repair: SnapshotInteger; repair_strength_bits: SnapshotInteger;
    analysis_key: SnapshotInteger | null; statistics_key: SnapshotInteger[] | null;
    custom_key: SnapshotInteger[] | null; local_data_key: SnapshotInteger | null;
  };
  accepted_graph: Array<{node: SnapshotInteger; upstream: SnapshotInteger; parameters: SnapshotInteger;
    sidecars: SnapshotInteger; roi: SnapshotInteger[]}>;
  curves: CurveBank; local_curves: CurveBank[]; raw_amount: number | null;
}
export interface OwnedRawSnapshot {
  scope: 'sdk-owned-raw-accepted-lineage'; transaction: {
    model: string; request_id: SnapshotInteger; source_id: SnapshotInteger; source_revision: SnapshotInteger;
    source_analysis_revision: SnapshotInteger; tensor_revision: SnapshotInteger; ai_revision: SnapshotInteger;
    auxiliary_revision: SnapshotInteger; transform: Record<string, unknown>;
  };
  raw: Record<string, unknown>; metadata: Record<string, unknown>; modelIdentity: Record<string, unknown>;
  modelSession: SnapshotInteger; weightsSha256: SnapshotInteger[];
  acceptedContent: [SnapshotInteger, SnapshotInteger, SnapshotInteger]; acceptedAuxiliary: SnapshotInteger;
  amount: number; dcpKey: string;
}
/** A scoped readout, not a global epoch. Missing/nonparticipating producers stay null.
 * Payload keys denote content identities; Rust capture/verify additionally retains the exact analysis Arc.
 * No source returns null without GPU/worker/model initialization. */
export interface SessionRevisionSnapshot {
  backend: {backend: 'halide'; accepted: AcceptedRevisionSnapshot} | WgpuRevisionSnapshot | null;
  sdk: {
    scope: 'sdk-session-owned'; sourcePath: string | null; sourceStamp: unknown;
    analysisPayloadKey: string | null; retouchRevision: SnapshotInteger;
    manualRepairRevision: SnapshotInteger; manualLiquifyRevision: SnapshotInteger;
    retouch: {cachePayloadKey: string; models: Array<{id: string; weightsSha256: string;
      reportSha256: string; provider: string | null; sessionLoaded: boolean}>};
    raw: OwnedRawSnapshot | null;
  };
}
export interface Progress { operation: string; stage: string; fraction: number; /** Notification order only, never a source/AI/tensor/aux epoch. */ seq: number; /** Captured native operation generation, absent on older addons. */ cancellationGeneration?: SnapshotInteger | null; }
export type ProgressCallback = (error: Error | null, progress?: Progress) => void;
export class PixelMaster {
  static create(config: SdkConfig): Promise<PixelMaster>;
  readonly version: string;
  capabilities(): Promise<Capabilities>;
  open(file: string): Promise<Photo>;
  close(): Promise<void>;
}
export interface Photo {
  readonly info: PhotoInfo;
  /** Read this photo's observed renderer identity without creating another session. */
  capabilities(): Promise<Capabilities>;
  revisionSnapshot(): Promise<SessionRevisionSnapshot | null>;
  cancellationState(): CancellationState;
  /** Error-first, nonblocking native notifications; null clears, close also clears. Older addons throw unsupported. */
  onProgress(callback: ProgressCallback | null): void;
  analyze(options?: {force?: boolean}): Promise<AnalysisSummary>;
  setAdjustments(params: Adjustments): void;
  setRecipe(recipe: Recipe): void;
  getRecipe(): Recipe;
  renderPreview(options?: PreviewOptions): Promise<Frame>;
  renderRegion(options: {x:number;y:number;width:number;height:number;neutralCompare?:boolean}): Promise<RegionFrame>;
  export(options: ExportOptions): Promise<ExportResult>;
  applyCustomMasks(document: unknown, crop?: unknown): Promise<boolean>;
  applyRemoveOperation(operation: unknown): Promise<number>;
  cancel(): void;
  resetCancellation(): void;
  close(): Promise<void>;
}
