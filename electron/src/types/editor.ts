export type CurvePoint = [number, number];
export type CurveBank = [CurvePoint[], CurvePoint[], CurvePoint[], CurvePoint[]];

export interface PointColorSelection {
  lum: number;
  chroma: number;
  hue: number;
  hueShift: number;
  satShift: number;
  lumShift: number;
  variance: number;
  range: number;
  hueRange: number;
  satRange: number;
  lumRange: number;
}

export type CropAspect =
  | {
      kind:
        | 'original'
        | 'free'
        | 'square'
        | 'fourThree'
        | 'fourFive'
        | 'eightFiveEleven'
        | 'fiveSeven'
        | 'threeTwo'
        | 'sixteenNine'
        | 'sixteenTen';
    }
  | {
      kind: 'custom';
      width: number;
      height: number;
    };

export interface CropSettings {
  rect: { x: number; y: number; width: number; height: number };
  aspect: CropAspect;
  quarterTurns: number;
  straighten: number;
  flipH: boolean;
  flipV: boolean;
}

export interface AdjustParams {
  crop: CropSettings;
  exposure: number;
  hdrEnabled: boolean;
  hdrMaxEv: number;
  sdrBrightness: number;
  sdrContrast: number;
  sdrHighlights: number;
  sdrShadows: number;
  sdrWhites: number;
  sdrClarity: number;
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
  calibRh: number;
  calibRs: number;
  calibGh: number;
  calibGs: number;
  calibBh: number;
  calibBs: number;
  ltMask: number;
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
  ltAdjustmentBank: number[];
  ltHslBank: number[];
  ltCurveActive: number[];
  sharpen: number;
  noiseReduction: number;
  sharpenRadius: number;
  sharpenDetail: number;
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
  neutralGrayStereoscopic: number;
  retouchTextured: number;
  retouchNeutralGray: number;
  retouchBlemish: number;
  retouchFlw: number;
  retouchFaceSkinUnify: number;
  retouchBodyHLSmooth: number;
  retouchBodyNeutralGray: number;
  retouchEyeHxs: number;
  retouchBodyBlemish: number;
  retouchBodyBlemishDeep: number;
  retouchQuzhi: number;
  makeupProtect: number;
  retouchTtw: number;
  retouchYzw: number;
  retouchQyd: number;
  retouchWocanKeep: number;
  retouchCw: number;
  retouchJw: number;
  retouchSxb: number;
  retouchSxbCd: number;
  retouchSxbYy: number;
  retouchHuxu: number;
  retouchQhq: number;
  retouchQhz: number;
  retouchMow: number;
  retouchCzw: number;
  retouchFuru: number;
  retouchWg: number;
  retouchLk: number;
  retouchYcxc: number;
  retouchYcby: number;
  retouchQsf: number;
  retouchHairSmooth: number;
  retouchHairGloss: number;
  retouchHairGray: number;
  retouchHairPart: number;
  retouchHairStrand: number;
  retouchHairColorUnify: number;
  retouchClothesDetail: number;
  retouchClothesCoarse: number;
  retouchHandVeins: number;
  retouchHandNeutral: number;
  deoil: number;
  skinTexture: number;
  skinGlow: number;
  skinWhiten: number;
  skinRuddy: number;
  skinTemperature: number;
  skinTint: number;
  faceBright: number;
  faceSkinUniform: number;
  bodySkinUniform: number;
  darkCircle: number;
  teethWhite: number;
  teethBrightness: number;
  teethDesaturation: number;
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
  quangu: number;
  hegu: number;
  faceWidth: number;
  temple: number;
  dianxiaba: number;
  shouxiaba: number;
  eyeWidth: number;
  eyeHeight: number;
  eyeTilt: number;
  eyeCornerIn: number;
  eyeCornerOut: number;
  eyeLidDown: number;
  noseLen: number;
  noseTip: number;
  noseWing: number;
  noseBridge: number;
  noseRoot: number;
  mouthPos: number;
  upperLip: number;
  lowerLip: number;
  browHeight: number;
  browThick: number;
  browLen: number;
  browTilt: number;
  browTail: number;
  hairline: number;
  hairCrown: number;
  symLiquify: number;
  smile: number;
  bodySlimInc: number;
  bodyHeight: number;
  littleHead: number;
  neckLen: number;
  slimNeck: number;
  swanNeck: number;
  rightShoulder: number;
  slimArm: number;
  slimWaist: number;
  hips: number;
  thigh: number;
  calf: number;
  pregnantProtect: number;
  hsl: number[][];
  bwEnabled: number;
  bwMix: number[];
  colorGrading: number[][];
  gradingBlending: number;
  gradingBalance: number;
  profileId: number;
  profileAmount: number;
  pointCount: number;
  pointColors: PointColorSelection[];
  vignetteStyle: number;
  vignetteFeather: number;
  vignetteRoundness: number;
  vignetteHighlights: number;
  grainRoughness: number;
  parametricRegions: [number, number, number, number];
  parametricSplits: [number, number, number];
  noiseReductionDetail: number;
  noiseReductionContrast: number;
  colorNoiseDetail: number;
  colorNoiseSmoothness: number;
  sharpenMasking: number;
  aiDenoiseAmount: number;
  silkworm: number;
  bodySlim: number;
  longLegs: number;
  fade: number;
  softGlow: number;
  portraitBlur: number;
  colorDispersion: number;
  radialBlur: number;
}

export interface BackendInfo {
  backend: string;
  deviceName: string;
  workerPath: string;
  ptxTarget: string;
}

export interface LoadedPhotoInfo {
  path: string;
  width: number;
  height: number;
  format: string;
  camera: string;
  cameraMake: string;
  cameraModel: string;
  isRaw: boolean;
  lens: string;
  iso: string;
  aperture: string;
  shutter: string;
  focal: string;
  exposureBias: number;
  asShotWb: number[] | null;
  /** Analysis restored from the persistent cache for this photo, if any. */
  aiAnalysis?: AiAnalysisSummary | null;
}

export interface DcpProfileInfo {
  id: string;
  name: string;
  cameraModel: string;
  path: string;
  matched: boolean;
  dualIlluminant: boolean;
  hasHueSat: boolean;
  hasLookTable: boolean;
  hasToneCurve: boolean;
}

export interface AiAnalysisSummary {
  sourceWidth: number;
  sourceHeight: number;
  proxyWidth: number;
  proxyHeight: number;
  facesCount: number;
  posesCount: number;
  hasMasks: boolean;
  /** True when no model ran and the result came from the persistent cache. */
  fromCache: boolean;
  warnings: string[];
}

export interface RenderFrame {
  width: number;
  height: number;
  rgba: Uint8Array;
  gpuMs: number;
  histR: number[];
  histG: number[];
  histB: number[];
  histLuma: number[];
}

export interface RegionFrame {
  originX: number;
  originY: number;
  width: number;
  height: number;
  fullWidth: number;
  fullHeight: number;
  rgba: Uint8Array;
  gpuMs: number;
}

export interface ProjectSummary {
  path: string;
  name: string;
  photoCount: number;
  coverPath?: string | null;
}

export interface PresetItem {
  path: string;
  name: string;
  paramsJson: string;
  curvesJson: string;
}

export interface PhotoRecord {
  path: string;
  params: AdjustParams;
  curves: CurveBank;
  localCurves?: Record<string, CurveBank>;
  dcpProfilePath?: string | null;
  customMasks?: unknown;
  manualLiquify?: string | null;
  manualRepair?: string | null;
}

export type InspectorTab =
  | 'adjust'
  | 'portrait'
  | 'clothes'
  | 'background'
  | 'crop'
  | 'aiCreative'
  | 'history';
export type AdjustSubMode = 'full' | 'local';
export type CanvasToolMode = 'none' | 'liquify' | 'remove';
export type WorkspaceMode = 'library' | 'retouch';
export type PhotoPickFlag = 'pending' | 'picked' | 'rejected';
export type CropOverlayGuide = 'thirds' | 'grid' | 'diagonal' | 'golden' | 'none';
export type AiCreativeSubMode = 'object' | 'passerby';

export interface PasserbyCandidate {
  id: number;
  bboxNorm: [number, number, number, number];
  subjectScore: number;
  isPasserby: boolean;
  depthScore: number;
  areaRatio: number;
  hasFace: boolean;
}

export interface AiCreativeRuntimeState {
  busy: boolean;
  hint: string | null;
  overlayDataUrl: string | null;
  objectPoints: Array<{ x: number; y: number; positive: boolean }>;
  objectIou: number | null;
  passerbyCandidates: PasserbyCandidate[];
  selectedPasserbyIds: number[];
}

export interface PhotoMetaState {
  rating: number;
  flag: PhotoPickFlag;
}

export interface ExportTaskRecord {
  id: string;
  fileName: string;
  status: 'running' | 'done' | 'error';
  detail: string;
}

export interface PixelMasterElectronApi {
  getStartupPhoto(): Promise<string | null>;
  probeBackend(): Promise<BackendInfo>;
  defaultParamsJson(): Promise<string>;
  loadPhoto(photoPath: string): Promise<LoadedPhotoInfo>;
  /** `force` re-runs the models and overwrites the cached analysis. */
  analyzePhoto(force?: boolean): Promise<AiAnalysisSummary>;
  renderPreview(req: {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    maxWidth: number;
    maxHeight: number;
    neutralCompare: boolean;
    interactive?: boolean;
  }): Promise<RenderFrame>;
  renderRegion(req: {
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    originX: number;
    originY: number;
    width: number;
    height: number;
    neutralCompare: boolean;
    interactive?: boolean;
  }): Promise<RegionFrame>;
  getLocalOverlay(mask: number, semantic: number): Promise<{ width: number; height: number; rgba: Uint8Array } | null>;
  applyCustomMasks(docJson: string, cropJson: string | null): Promise<boolean>;
  applyRemove(opJson: string): Promise<number>;
  liquifyCommand(cmdJson: string): Promise<string>;
  liquifyFreezeOverlay(): Promise<{ width: number; height: number; rgba: Uint8Array } | null>;
  liquifyWarpGrid(maxEdge?: number): Promise<{ width: number; height: number; data: Uint8Array } | null>;
  liquifyBaseFrame(): Promise<{ width: number; height: number; rgba: Uint8Array } | null>;
  computeWarpGrid(req: {
    baseParamsJson: string;
    liveParamsJson: string;
    gridW?: number;
    gridH?: number;
  }): Promise<{ width: number; height: number; data: Uint8Array } | null>;
  repairCommand(cmdJson: string): Promise<string>;
  aiRemoveCommand(cmdJson: string): Promise<string>;
  autoStraighten(paramsJson: string): Promise<number>;
  autoPerspective(
    paramsJson: string,
    mode: 'auto' | 'vertical' | 'horizontal',
  ): Promise<{ straighten: number; keystoneV: number; keystoneH: number }>;
  pickPointColor(nx: number, ny: number, paramsJson: string): Promise<number[]>;
  exportPhoto(req: {
    outPath: string;
    paramsJson: string;
    curvesJson: string | null;
    localCurvesJson: string | null;
    format: string;
    quality: number;
    dcpProfilePath?: string | null;
  }): Promise<{ outPath: string; width: number; height: number; ms: number; bytesWritten: number }>;
  listDcpProfiles(cameraMake?: string | null, cameraModel?: string | null): Promise<DcpProfileInfo[]>;
  listDcpProfileDirs(): Promise<string[]>;
  addDcpProfileDir(dir: string): Promise<string[]>;
  removeDcpProfileDir(dir: string): Promise<string[]>;
  importDcpProfileFiles(paths: string[]): Promise<DcpProfileInfo[]>;
  setDcpProfile(dcpPath: string | null, amount: number): Promise<boolean>;
  readThumbnail(photoPath: string, maxEdge?: number): Promise<string>;
  listProjects(): Promise<ProjectSummary[]>;
  createProject(name: string): Promise<string>;
  loadProject(projectPath: string): Promise<string>;
  saveProject(projectPath: string, projectJson: string): Promise<boolean>;
  appendPhotos(projectPath: string, photoPaths: string[]): Promise<string>;
  renameProject(projectPath: string, newName: string): Promise<string>;
  deleteProject(projectPath: string): Promise<boolean>;
  listPresets(): Promise<PresetItem[]>;
  savePreset(name: string, paramsJson: string, curvesJson: string | null): Promise<PresetItem>;
  applyPreset(presetPath: string, currentParamsJson: string): Promise<PresetItem>;
  deletePreset(presetPath: string): Promise<boolean>;
  openPhotosDialog(): Promise<string[]>;
  openPhotosFolderDialog(): Promise<string[]>;
  pickFolderPhotos(): Promise<{ folderName: string; filePaths: string[] } | null>;
  openDcpFilesDialog(): Promise<string[]>;
  pickFolderDialog(): Promise<string | null>;
}

declare global {
  interface Window {
    pixelmaster: PixelMasterElectronApi;
  }
}
