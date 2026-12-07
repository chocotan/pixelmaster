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
  retouchAcne: number;
  retouchSpot: number;
  retouchBlemishTexture: number;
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
  faceSlimLeft: number;
  faceSlimRight: number;
  faceFluency: number;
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
  // Track A: Skin, Eye & Makeup Halide extensions
  skinClarity: number;
  skinTranslucency: number;
  skinTonePreset: number;
  skinTonePresetAmount: number;
  faceHlSmooth: number;
  faceHlHigh: number;
  faceHlLow: number;
  faceMoisturize: number;
  bodyMoisturize: number;
  stereoHighlight: number;
  stereoShadow: number;
  browEnhance: number;
  eyeMakeupEnhance: number;
  eyeMakeupSat: number;
  eyeMakeupLuma: number;
  eyeMakeupStereo: number;
  lipEnhance: number;
  lipSat: number;
  lipLuma: number;
  lipStereo: number;
  eyeBrightWhite: number;
  eyeBrightHighlight: number;
  eyeBrightPupil: number;
  // Track B: Face left/right splits & extended face/body warps
  vFaceLeft: number;
  vFaceRight: number;
  templeLeft: number;
  templeRight: number;
  faceWidthLeft: number;
  faceWidthRight: number;
  quanguLeft: number;
  quanguRight: number;
  heguLeft: number;
  heguRight: number;
  chinSharpLeft: number;
  chinSharpRight: number;
  shortFace: number;
  chinTuck: number;
  philtrum: number;
  midFace: number;
  lowerFace: number;
  foreheadWidth: number;
  foreheadHeight: number;
  pupilSize: number;
  eyePos: number;
  noseShift: number;
  mouthShift: number;
  mouthM: number;
  mouthTilt: number;
  browDist: number;
  browShape: number;
  bodyFluency: number;
  chestEnlarge: number;
  chestLift: number;
  shoulderWidth: number;
  waistLen: number;
  upperBodyLen: number;
  longLegsThigh: number;
  longLegsCalf: number;
  // Track C: AI Retouch Batch-4
  retouchBbw: number;
  retouchLjw: number;
  retouchZzw: number;
  retouchYjfg: number;
  retouchSypt: number;
  // Track D: Body HLF sub-sliders, Retouch L/R splits & Beard protection, Eye/Brow L/R splits
  bodyHlHigh: number;
  bodyHlLow: number;
  retouchFlwLeft: number;
  retouchFlwRight: number;
  retouchSyptLeft: number;
  retouchSyptRight: number;
  retouchHuxuProtect: number;
  eyeSizeLeft: number;
  eyeSizeRight: number;
  pupilSizeLeft: number;
  pupilSizeRight: number;
  eyeHeightLeft: number;
  eyeHeightRight: number;
  eyeWidthLeft: number;
  eyeWidthRight: number;
  eyePosLeft: number;
  eyePosRight: number;
  eyeCornerInLeft: number;
  eyeCornerInRight: number;
  eyeCornerOutLeft: number;
  eyeCornerOutRight: number;
  eyeLidDownLeft: number;
  eyeLidDownRight: number;
  eyeTiltLeft: number;
  eyeTiltRight: number;
  browThickLeft: number;
  browThickRight: number;
  browTiltLeft: number;
  browTiltRight: number;
  browHeightLeft: number;
  browHeightRight: number;
  browShapeLeft: number;
  browShapeRight: number;
  browLenLeft: number;
  browLenRight: number;
  browTailLeft: number;
  browTailRight: number;
  // Track E (#84a): Upper/lower garment independent crease removal
  retouchClothesTopCoarse: number;
  retouchClothesTopDetail: number;
  retouchClothesBottomCoarse: number;
  retouchClothesBottomDetail: number;
  // Track F (#76a): Lateral Hair Volume (master + L/R)
  hairVolume: number;
  hairVolumeLeft: number;
  hairVolumeRight: number;
  // Track G (#58b/#68a): Gum Reduction L/R & Eye Symmetry
  gumReduce: number;
  gumReduceLeft: number;
  gumReduceRight: number;
  eyeSym: number;
  eyeSymHori: number;
  eyeSymSize: number;
  eyeSymRef: number;
  // Track H (#76b/#68d/#37c): Hair Color 13 presets, Catchlight 12 overlays, Skin Picker
  hairColorPreset: number;
  hairColorAmount: number;
  eyelightPreset: number;
  eyelightAmount: number;
  eyelightLeft: number;
  eyelightRight: number;
  eyelightRotation: number;
  eyelightOffsetX: number;
  eyelightOffsetY: number;
  eyelightFlip: number;
  skinPickerAmount: number;
  skinPickerR: number;
  skinPickerG: number;
  skinPickerB: number;
  // Track I (#58c/#62d/#42a): 3D Face Reshape, 3D Smile & Cosmetic Makeup Library
  face3dPitch: number;
  face3dYaw: number;
  face3dRoll: number;
  smile3d: number;
  makeupLipColor: number;
  makeupLipAmount: number;
  makeupBlushColor: number;
  makeupBlushAmount: number;
  makeupContactPreset: number;
  makeupContactAmount: number;
  makeupTheme: number;
  makeupThemeAmount: number;
  // Track J (Phase 2 AI Models)
  retouchFootVeins: number;
  retouchStretchMarks: number;
  retouchToothRepair: number;
  retouchEyelid: number;
  retouchMakeupRemoval: number;
  retouchClavicle: number;
  retouchPlump: number;
  retouchJawline: number;
  retouchTattooRemove: number;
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
  hasMask: boolean;
  objectBox: [number, number, number, number] | null;
  objectPoints: Array<{ x: number; y: number; positive: boolean }>;
  objectIou: number | null;
  passerbyScanned: boolean;
  passerbyApplied: boolean;
  passerbyCandidates: PasserbyCandidate[];
  selectedPasserbyIds: number[];
}

export interface PhotoMetaState {
  rating: number;
  flag: PhotoPickFlag;
}

export interface ExportJobInput {
  photoPath: string;
  outDir: string;
  format: 'jpg' | 'png' | 'tiff';
  quality: number;
  paramsJson: string;
  curvesJson: string | null;
  localCurvesJson: string | null;
  dcpProfilePath: string | null;
  customMasksDocJson: string | null;
  customMasksCropJson: string | null;
  manualLiquify: string | null;
  manualRepair: string | null;
}

export interface ExportTaskRecord {
  id: string;
  photoPath?: string;
  fileName: string;
  outDir?: string;
  outPath?: string;
  format?: 'jpg' | 'png' | 'tiff';
  status: 'queued' | 'running' | 'done' | 'error' | 'canceled';
  progress?: number;
  stage?: string;
  detail: string;
  width?: number;
  height?: number;
  ms?: number;
  bytesWritten?: number;
  createdAt?: number;
}

export interface ExportQueueSnapshot {
  items: ExportTaskRecord[];
  activeCount: number;
  doneCount: number;
  errorCount: number;
  batchCompleted?: {
    succeeded: number;
    failed: number;
    canceled: number;
    lastOutDir: string | null;
  } | null;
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
  pickFolderDialog(defaultPath?: string): Promise<string | null>;
  cancelRender(): Promise<boolean>;
  exportEnqueue(jobs: ExportJobInput[]): Promise<ExportQueueSnapshot>;
  exportCancel(id: string): Promise<ExportQueueSnapshot>;
  exportCancelAll(): Promise<ExportQueueSnapshot>;
  exportClearFinished(): Promise<ExportQueueSnapshot>;
  exportGetState(): Promise<ExportQueueSnapshot>;
  onExportEvent(cb: (snapshot: ExportQueueSnapshot) => void): () => void;
  openPath(targetPath: string): Promise<string>;
  showItemInFolder(targetPath: string): Promise<boolean>;
  logEvent?: (payload: {
    level?: 'INFO' | 'WARN' | 'ERROR';
    category: string;
    action: string;
    detail?: Record<string, unknown> | string;
    timestampMs?: number;
  }) => void;
  getLogsInfo?: () => Promise<{ logsDir: string; currentLogFile: string }>;
  openLogsDir?: () => Promise<string>;
  exportDiagnosticLogs?: () => Promise<{ path: string; bytes: number } | null>;
}

declare global {
  interface Window {
    pixelmaster: PixelMasterElectronApi;
  }
}
