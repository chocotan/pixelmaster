/** Shared IPC <-> engine types (must mirror pm_engine structs, camelCase). */

export interface ExifInfo {
  camera: string;
  lens: string;
  iso: string;
  aperture: string;
  shutter: string;
  focal: string;
}

export interface SourceInfo {
  width: number;
  height: number;
  format: string;
  exif: ExifInfo;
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
  sharpen: number;
  noiseReduction: number;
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
  sharpen: 0,
  noiseReduction: 0,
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

/** Mirrors delete_face DeleteFaceResult (serde camelCase). */
export interface DeleteFaceResult {
  revision: number;
  ai: AIContext;
  activeInstanceId: string | null;
}

export interface LoadProjectResult {
  photos: PhotoMeta[];
  select: SelectResult | null;
  failedIndex: number | null;
}

export interface ProjectSummary {
  path: string;
  name: string;
  photoCount: number;
  mtimeMs: number;
  coverPath: string | null;
}
