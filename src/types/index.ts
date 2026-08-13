export type RendererProcessState =
  | "starting"
  | "ready"
  | "rendering"
  | "restarting"
  | "unavailable";

export interface RendererStatus {
  state: RendererProcessState;
}

/** Shared IPC <-> engine types (must mirror pm_engine structs, camelCase). */

export interface ExifInfo {
  camera: string;
  lens: string;
  iso: string;
  aperture: string;
  shutter: string;
  focal: string;
}

export interface SourceRgbStatistics {
  rgb: [number, number, number];
  samples: number;
}

export interface SourceInfo {
  width: number;
  height: number;
  format: string;
  exif: ExifInfo;
  asShotWb: { kelvin: number; tint: number } | null;
  mipLevels: number;
}

export type CurvePoints = [number, number][];

/** Mirrors pm_engine::AdjustParams (serde camelCase). */
export interface RenderParams {
  exposure: number;
  contrast: number;
  saturation: number;
  vibrance: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  kelvin: number;
  temperature: number;
  tint: number;
  levelsInBlack: number;
  levelsInWhite: number;
  levelsGamma: number;
  levelsOutBlack: number;
  levelsOutWhite: number;
  brightness: number;
  texture: number;
  clarity: number;
  dehaze: number;
  /** 色彩编辑器：4 选区槽 × 12 字段 [active,hue,sat,light,hueWidth,hueSmooth,lightWidth,lightSmooth,shiftH,shiftS,shiftL,uniform] */
  ceSelections: number[][];
  ceShowMask: number;
  /** 颜色分级三轮：阴影/中间调/高光 色相/饱和/明度 + 混合/平衡 */
  cgShH: number;
  cgShS: number;
  cgShL: number;
  cgMidH: number;
  cgMidS: number;
  cgMidL: number;
  cgHiH: number;
  cgHiS: number;
  cgHiL: number;
  cgBlend: number;
  cgBalance: number;
  /** 校准：红/绿/蓝原色 色相/饱和度（-100..100） */
  calibRH: number;
  calibRS: number;
  calibGH: number;
  calibGS: number;
  calibBH: number;
  calibBS: number;
  /** 一级蒙版：0=off 1=全部人物 2=背景 3..6=人物槽 0..3 */
  ltMask: number;
  /** 二级语义：0=整个人物 1=脸部皮肤 2=全部皮肤 3=服饰 4=头发 */
  ltSemantic: number;
  ltExposure: number;
  ltContrast: number;
  ltBrightness: number;
  ltHighlights: number;
  ltShadows: number;
  ltWhites: number;
  ltBlacks: number;
  ltTexture: number;
  ltClarity: number;
  ltDehaze: number;
  ltVibrance: number;
  ltSaturation: number;
  /** 分通道色阶 [R,G,B] × [inBlack, inWhite, gamma, outBlack, outWhite]，恒等值 0/1/1/0/1 */
  levelsRgb: number[][];
  sharpen: number;
  noiseReduction: number;
  /** 锐化半径 0.5-3 */
  sharpenRadius: number;
  /** 细节 0-100（低 = 只锐化强边缘） */
  sharpenDetail: number;
  /** 减少杂色（色度降噪）0-100 */
  colorNoise: number;
  grainAmount: number;
  grainSize: number;
  vignette: number;
  vignetteMid: number;
  distortion: number;
  chromaticAberration: number;
  keystoneV: number;
  keystoneH: number;
  rotate: number;
  zoom: number;
  panX: number;
  panY: number;
  applyCurve: number;
  skinSmooth: number;
  activeFace: number;
  blemish: number;
  keepTexture: number;
  deoil: number;
  skinTexture: number;
  skinGlow: number;
  skinWhiten: number;
  skinRuddy: number;
  faceBright: number;
  faceSkinUniform: number;
  bodySkinUniform: number;
  darkCircle: number;
  teethWhite: number;
  eyeBright: number;
  eyeRed: number;
  faceSlim: number;
  faceSmall: number;
  vFace: number;
  chinLen: number;
  chinSharp: number;
  eyeSize: number;
  eyeDist: number;
  noseSize: number;
  mouthSize: number;
  mouthWidth: number;
  hsl: number[][];
}

export const defaultParams = (): RenderParams => ({
  exposure: 0,
  contrast: 0,
  saturation: 0,
  vibrance: 0,
  highlights: 0,
  shadows: 0,
  whites: 0,
  blacks: 0,
  kelvin: 0,
  temperature: 0,
  tint: 0,
  levelsInBlack: 0,
  levelsInWhite: 1,
  levelsGamma: 1,
  levelsOutBlack: 0,
  levelsOutWhite: 1,
  brightness: 0,
  texture: 0,
  clarity: 0,
  dehaze: 0,
  ceSelections: [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  ],
  ceShowMask: 0,
  cgShH: 220,
  cgShS: 0,
  cgShL: 0,
  cgMidH: 0,
  cgMidS: 0,
  cgMidL: 0,
  cgHiH: 40,
  cgHiS: 0,
  cgHiL: 0,
  cgBlend: 50,
  cgBalance: 0,
  calibRH: 0,
  calibRS: 0,
  calibGH: 0,
  calibGS: 0,
  calibBH: 0,
  calibBS: 0,
  ltMask: 0,
  ltSemantic: 0,
  ltExposure: 0,
  ltContrast: 0,
  ltBrightness: 0,
  ltHighlights: 0,
  ltShadows: 0,
  ltWhites: 0,
  ltBlacks: 0,
  ltTexture: 0,
  ltClarity: 0,
  ltDehaze: 0,
  ltVibrance: 0,
  ltSaturation: 0,
  levelsRgb: [
    [0, 1, 1, 0, 1],
    [0, 1, 1, 0, 1],
    [0, 1, 1, 0, 1],
  ],
  sharpen: 0,
  noiseReduction: 0,
  sharpenRadius: 1,
  sharpenDetail: 25,
  colorNoise: 0,
  grainAmount: 0,
  grainSize: 1,
  vignette: 0,
  vignetteMid: 50,
  distortion: 0,
  chromaticAberration: 0,
  keystoneV: 0,
  keystoneH: 0,
  rotate: 0,
  zoom: 1,
  panX: 0,
  panY: 0,
  applyCurve: 1,
  skinSmooth: 0,
  activeFace: -1,
  blemish: 0,
  keepTexture: 50,
  deoil: 0,
  skinTexture: 0,
  skinGlow: 0,
  skinWhiten: 0,
  skinRuddy: 0,
  faceBright: 0,
  faceSkinUniform: 0,
  bodySkinUniform: 0,
  darkCircle: 0,
  teethWhite: 0,
  eyeBright: 0,
  eyeRed: 0,
  faceSlim: 0,
  faceSmall: 0,
  vFace: 0,
  chinLen: 0,
  chinSharp: 0,
  eyeSize: 0,
  eyeDist: 0,
  noseSize: 0,
  mouthSize: 0,
  mouthWidth: 0,
  hsl: Array.from({ length: 8 }, () => [0, 0, 0]),
});

export const isRawSource = (s: SourceInfo | null) => s?.format.startsWith("RAW") ?? false;

export interface PhotoMeta {
  index: number;
  path: string;
  name: string;
}

export interface FaceRegions {
  eyeL: [number, number, number];
  eyeR: [number, number, number];
  mouth: [number, number, number, number];
}

export interface Face {
  bbox: [number, number, number, number];
  score: number;
  kps: [number, number][];
  regions?: FaceRegions | null;
  /** Runtime-only compatibility slot from the current pose detector; never persistent. */
  personId?: number | null;
  /** Persistent entity identity assigned by single-photo reconciliation. */
  instanceId?: string | null;
}

/** Mirrors pm_ai::pose::PoseInstance (serde camelCase); UI 只读。 */
export interface PoseInstance {
  personId: number;
  instanceId?: string | null;
  bbox: [number, number, number, number];
  score: number;
  keypoints: [number, number, number][];
  faceIndex?: number | null;
  reliability: number;
}

/** Mirrors pm_domain::InstanceState (serde tag=status, camelCase). */
export type InstanceState =
  | { status: "active" }
  | { status: "retired"; reason: "notDetected" | "userDeleted" };

/** Mirrors pm_ai::reconcile::IdentityObservation (serde camelCase); UI 只读。 */
export interface IdentityObservation {
  face?: {
    bbox: [number, number, number, number];
    keypoints: [number, number][];
    landmarks?: [number, number][];
  } | null;
  pose?: {
    bbox: [number, number, number, number];
    keypoints: [number, number, number][];
    reliability: number;
  } | null;
}

/** Mirrors pm_ai::reconcile::IdentityRecord (serde camelCase); UI 只读。 */
export interface IdentityRecord {
  id: string;
  state: InstanceState;
  observation: IdentityObservation;
}

export interface AIContext {
  faces: Face[];
  model: string;
  poses?: PoseInstance[];
  /** Content identity boundary; reconciliation never crosses source keys. */
  sourceKey?: string | null;
  identityLedger?: IdentityRecord[];
}

export interface InpaintPoint {
  x: number;
  y: number;
}

export interface InpaintStroke {
  mode: "add" | "erase";
  radius: number;
  points: InpaintPoint[];
}

export interface InpaintRequest {
  /** Absolute path captured when the operation was started. */
  photoPath: string;
  /** Source-image pixel coordinates: x, y, width, height. */
  roi: [number, number, number, number];
  strokes: InpaintStroke[];
}

export interface InpaintSummary {
  id: string;
  roi: [number, number, number, number];
  strokeCount: number;
  bytes: number;
  elapsedMs: number;
}

export interface SelectResult {
  index: number;
  info: SourceInfo;
  params: RenderParams;
  /** 0=master(RGB) 1=R 2=G 3=B */
  curves: CurvePoints[];
  sourceKey: string;
  regionRevision: number;
  /** Stable selection target, independent of the current detector order. */
  activeInstanceId: string | null;
  ai: AIContext | null;
}

export type SelectionFailureKind = "source-file" | "renderer-unavailable" | "selection-runtime";

export interface SelectionFailure {
  index: number;
  kind: SelectionFailureKind;
  message: string;
}

export type SelectPhotoOutcome =
  | { status: "selected"; result: SelectResult }
  | { status: "failed"; failure: SelectionFailure };

/** Mirrors delete_face DeleteFaceResult (serde camelCase). */
export interface DeleteFaceResult {
  revision: number;
  ai: AIContext;
  activeInstanceId: string | null;
}

export interface LoadProjectResult {
  photos: PhotoMeta[];
  select: SelectResult | null;
  failure: SelectionFailure | null;
}

export interface ProjectSummary {
  path: string;
  name: string;
  photoCount: number;
  mtimeMs: number;
  coverPath: string | null;
}
