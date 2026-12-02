export interface SdkConfig {
  /** Directory containing pm-halide-worker-{cuda,opencl,cpu}, or its workers/ child. */
  runtimeDir?: string;
  workerPath?: string;
  modelsDir?: string;
  retouchModelsDir?: string;
  /** Omit to disable persistent analysis caching. */
  cacheDir?: string;
  /** ONNX Runtime is initialized once per process. */
  ortLibrary?: string;
  backend?: 'auto' | 'cuda' | 'opencl' | 'cpu';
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
  retouchTextured?: number; retouchNeutralGray?: number; retouchBlemish?: number;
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
export interface Frame {
  width: number; height: number; rgba: Uint8Array; gpuMs: number;
  rowStride: number; pixelFormat: 'rgba8'; colorSpace: 'srgb'; alphaMode: 'straight';
  histR: number[]; histG: number[]; histB: number[]; histLuma: number[];
}
export interface RegionFrame {
  originX: number; originY: number; width: number; height: number;
  fullWidth: number; fullHeight: number; rgba: Uint8Array; gpuMs: number;
}
export interface ExportOptions { path: string; format?: 'jpg'|'jpeg'|'png'|'tif'|'tiff'; quality?: number; }
export interface ExportResult { outPath: string; width: number; height: number; ms: number; bytesWritten: number; }
export interface PhotoInfo { path: string; width: number; height: number; isRaw: boolean; format: string; aiAnalysis?: AnalysisSummary; [name: string]: unknown; }
export interface Capabilities { sdkVersion: string; sdkAbiVersion: number; recipeVersion: number; pixelFormat: string; colorSpace: string; cacheEnabled: boolean; modelsConfigured: boolean; missingModels: string[]; }
export class PixelMaster {
  static create(config: SdkConfig): Promise<PixelMaster>;
  readonly version: string;
  capabilities(): Promise<Capabilities>;
  open(file: string): Promise<Photo>;
  close(): Promise<void>;
}
export interface Photo {
  readonly info: PhotoInfo;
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
