import type { AdjustParams, CurveBank } from '../types/editor';

export type ScalarKey = {
  [K in keyof AdjustParams]: AdjustParams[K] extends number ? K : never;
}[keyof AdjustParams];

export interface ControlDef {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  unit?: string;
  isAi?: boolean;
  trackColors?: string[];
  get: (p: AdjustParams) => number;
  set: (p: AdjustParams, value: number) => AdjustParams;
}

export interface ControlGroupDef {
  id: string;
  title: string;
  defaultOpen?: boolean;
  controls: ControlDef[];
}

function scalar(
  key: ScalarKey,
  label: string,
  min: number,
  max: number,
  step: number,
  defaultValue = 0,
  opts?: { unit?: string; isAi?: boolean; trackColors?: string[] },
): ControlDef {
  return {
    id: String(key),
    label,
    min,
    max,
    step,
    defaultValue,
    unit: opts?.unit,
    isAi: opts?.isAi,
    trackColors: opts?.trackColors,
    get: (p) => (p[key] as number) ?? defaultValue,
    set: (p, value) => ({ ...p, [key]: value }),
  };
}

function arrayElem(
  id: string,
  field: 'parametricRegions' | 'parametricSplits' | 'bwMix',
  index: number,
  label: string,
  min: number,
  max: number,
  step: number,
  defaultValue: number,
): ControlDef {
  return {
    id,
    label,
    min,
    max,
    step,
    defaultValue,
    get: (p) => p[field][index] ?? defaultValue,
    set: (p, value) => {
      const next = [...p[field]] as AdjustParams[typeof field];
      (next as number[])[index] = value;
      return { ...p, [field]: next };
    },
  };
}

export function defaultCurves(): CurveBank {
  return [
    [
      [0, 0],
      [1, 1],
    ],
    [
      [0, 0],
      [1, 1],
    ],
    [
      [0, 0],
      [1, 1],
    ],
    [
      [0, 0],
      [1, 1],
    ],
  ];
}

export const ADJUSTMENT_GROUPS: ControlGroupDef[] = [
  {
    id: 'basic',
    title: '基本影调与白平衡',
    defaultOpen: true,
    controls: [
      scalar('kelvin', '色温', 2000, 12500, 50, 5500, {
        unit: 'K',
        trackColors: ['#4B7BE5', '#ECECEF', '#F5A623'],
      }),
      scalar('tint', '色调', -100, 100, 1, 0, {
        trackColors: ['#4EC978', '#ECECEF', '#E064C8'],
      }),
      scalar('exposure', '曝光', -5, 5, 0.05, 0, { unit: 'EV' }),
      scalar('contrast', '对比度', -100, 100, 1, 0),
      scalar('brightness', '亮度', -100, 100, 1, 0),
      scalar('highlights', '高光', -100, 100, 1, 0),
      scalar('shadows', '阴影', -100, 100, 1, 0),
      scalar('whites', '白色色阶', -100, 100, 1, 0),
      scalar('blacks', '黑色色阶', -100, 100, 1, 0),
    ],
  },
  {
    id: 'presence',
    title: '偏好与色彩表现',
    defaultOpen: true,
    controls: [
      scalar('texture', '纹理', -100, 100, 1, 0),
      scalar('clarity', '清晰度', -100, 100, 1, 0),
      scalar('dehaze', '去朦胧', -100, 100, 1, 0),
      scalar('vibrance', '鲜艳度', -100, 100, 1, 0),
      scalar('saturation', '饱和度', -100, 100, 1, 0),
      scalar('profileAmount', '配置文件强度', 0, 200, 1, 100),
    ],
  },
  {
    id: 'parametric',
    title: '参数分区影调',
    defaultOpen: false,
    controls: [
      arrayElem('paramHighlights', 'parametricRegions', 3, '高光区域', -100, 100, 1, 0),
      arrayElem('paramLights', 'parametricRegions', 2, '亮调区域', -100, 100, 1, 0),
      arrayElem('paramDarks', 'parametricRegions', 1, '暗调区域', -100, 100, 1, 0),
      arrayElem('paramShadows', 'parametricRegions', 0, '阴影区域', -100, 100, 1, 0),
    ],
  },
  {
    id: 'detail',
    title: '锐化与 AI/传统降噪',
    defaultOpen: false,
    controls: [
      scalar('sharpen', '锐化数量', 0, 150, 1, 0),
      scalar('sharpenRadius', '锐化半径', 0.5, 3.0, 0.1, 1.0),
      scalar('sharpenDetail', '锐化细节', 0, 100, 1, 25),
      scalar('sharpenMasking', '锐化蒙版', 0, 100, 1, 0),
      scalar('noiseReduction', '明度降噪', 0, 100, 1, 0),
      scalar('noiseReductionDetail', '降噪细节', 0, 100, 1, 50),
      scalar('noiseReductionContrast', '降噪对比', 0, 100, 1, 0),
      scalar('colorNoise', '减少杂色', 0, 100, 1, 0),
      scalar('colorNoiseDetail', '杂色细节', 0, 100, 1, 50),
      scalar('colorNoiseSmoothness', '杂色平滑', 0, 100, 1, 50),
      scalar('aiDenoiseAmount', 'AI 原生降噪', 0, 100, 1, 0, { isAi: true }),
    ],
  },
  {
    id: 'fx',
    title: '氛围、光效与胶片质感',
    defaultOpen: true,
    controls: [
      scalar('fade', '胶片褪色', 0, 100, 1, 0),
      scalar('softGlow', '高光柔光', 0, 100, 1, 0),
      scalar('portraitBlur', '人像光学虚化', 0, 100, 1, 0, { isAi: true }),
      scalar('colorDispersion', '光学色散', 0, 100, 1, 0),
      scalar('radialBlur', '径向模糊', 0, 100, 1, 0),
      scalar('vignette', '暗角数量', -100, 100, 1, 0),
      scalar('vignetteMid', '暗角中点', 0, 100, 1, 50),
      scalar('vignetteFeather', '暗角羽化', 0, 100, 1, 50),
      scalar('vignetteRoundness', '暗角圆度', -100, 100, 1, 0),
      scalar('vignetteHighlights', '暗角高光保护', 0, 100, 1, 0),
      scalar('grainAmount', '颗粒数量', 0, 100, 1, 0),
      scalar('grainSize', '颗粒大小', 0.2, 4.0, 0.1, 1.0),
      scalar('grainRoughness', '颗粒粗糙度', 0, 100, 1, 50),
    ],
  },
  {
    id: 'bw',
    title: '黑白混合器',
    defaultOpen: false,
    controls: [
      scalar('bwEnabled', '黑白开关 (0/1)', 0, 1, 1, 0),
      arrayElem('bwRed', 'bwMix', 0, '黑白 · 红', -100, 100, 1, 0),
      arrayElem('bwOrange', 'bwMix', 1, '黑白 · 橙', -100, 100, 1, 0),
      arrayElem('bwYellow', 'bwMix', 2, '黑白 · 黄', -100, 100, 1, 0),
      arrayElem('bwGreen', 'bwMix', 3, '黑白 · 绿', -100, 100, 1, 0),
      arrayElem('bwAqua', 'bwMix', 4, '黑白 · 浅绿', -100, 100, 1, 0),
      arrayElem('bwBlue', 'bwMix', 5, '黑白 · 蓝', -100, 100, 1, 0),
      arrayElem('bwPurple', 'bwMix', 6, '黑白 · 紫', -100, 100, 1, 0),
      arrayElem('bwMagenta', 'bwMix', 7, '黑白 · 洋红', -100, 100, 1, 0),
    ],
  },
  {
    id: 'lens',
    title: '镜头几何与校正',
    defaultOpen: false,
    controls: [
      scalar('distortion', '镜头畸变', -100, 100, 1, 0),
      scalar('chromaticAberration', '横向色差校正', -100, 100, 1, 0),
      scalar('keystoneV', '垂直透视', -100, 100, 1, 0),
      scalar('keystoneH', '水平透视', -100, 100, 1, 0),
      scalar('rotate', '视图旋转', -45, 45, 0.5, 0, { unit: '°' }),
      scalar('zoom', '画面缩放', 0.5, 4.0, 0.05, 1.0, { unit: 'x' }),
    ],
  },
  {
    id: 'calibration',
    title: '相机校准三原色',
    defaultOpen: false,
    controls: [
      scalar('calibRh', '红原色色相', -100, 100, 1, 0),
      scalar('calibRs', '红原色饱和', -100, 100, 1, 0),
      scalar('calibGh', '绿原色色相', -100, 100, 1, 0),
      scalar('calibGs', '绿原色饱和', -100, 100, 1, 0),
      scalar('calibBh', '蓝原色色相', -100, 100, 1, 0),
      scalar('calibBs', '蓝原色饱和', -100, 100, 1, 0),
    ],
  },
  {
    id: 'hdr',
    title: 'HDR / SDR 动态范围映射',
    defaultOpen: false,
    controls: [
      scalar('hdrMaxEv', 'HDR 峰值动态范围', 1, 5, 0.1, 3.0, { unit: 'EV' }),
      scalar('sdrBrightness', 'SDR 映射亮度', -100, 100, 1, 0),
      scalar('sdrContrast', 'SDR 映射对比', -100, 100, 1, 0),
      scalar('sdrHighlights', 'SDR 映射高光', -100, 100, 1, 0),
      scalar('sdrShadows', 'SDR 映射阴影', -100, 100, 1, 0),
      scalar('sdrWhites', 'SDR 映射白色', -100, 100, 1, 0),
      scalar('sdrClarity', 'SDR 映射清晰', -100, 100, 1, 0),
    ],
  },
];

export const PORTRAIT_GROUPS: ControlGroupDef[] = [
  {
    id: 'beauty',
    title: '人像皮肤精修（中性灰 / 频分磨皮）',
    defaultOpen: true,
    controls: [
      scalar('blemish', '祛斑祛痘', 0, 100, 1, 0, { isAi: true }),
      scalar('darkCircle', '祛黑眼圈', 0, 100, 1, 0, { isAi: true }),
      scalar('silkworm', '卧蚕提亮', 0, 100, 1, 0, { isAi: true }),
      scalar('skinSmooth', '磨皮程度', 0, 100, 1, 0, { isAi: true }),
      scalar('keepTexture', '质感保留', 0, 100, 1, 50, { isAi: true }),
      scalar('neutralGrayStereoscopic', '中性灰立体', 0, 100, 1, 0, { isAi: true }),
      scalar('deoil', '面部祛油光', 0, 100, 1, 0, { isAi: true }),
      scalar('skinTexture', '皮肤纹理度', -100, 100, 1, 0, { isAi: true }),
      scalar('skinGlow', '水光质感', 0, 100, 1, 0, { isAi: true }),
    ],
  },
  {
    id: 'skinTone',
    title: '肤色通透与均匀',
    defaultOpen: true,
    controls: [
      scalar('skinWhiten', '肤色美白', 0, 100, 1, 0, { isAi: true }),
      scalar('skinRuddy', '肤色红润', 0, 100, 1, 0, { isAi: true }),
      scalar('skinTemperature', '皮肤冷暖', -100, 100, 1, 0, {
        isAi: true,
        trackColors: ['#5E9DF5', '#E8D9CF', '#F28E5C'],
      }),
      scalar('skinTint', '皮肤色调', -100, 100, 1, 0, {
        isAi: true,
        trackColors: ['#70D493', '#E8D9CF', '#E878BA'],
      }),
      scalar('faceBright', '面部立体提亮', 0, 100, 1, 0, { isAi: true }),
      scalar('faceSkinUniform', '面部肤色统一', 0, 100, 1, 0, { isAi: true }),
      scalar('bodySkinUniform', '全身肤色统一', 0, 100, 1, 0, { isAi: true }),
    ],
  },
  {
    id: 'makeup',
    title: '明眸美牙',
    defaultOpen: true,
    controls: [
      scalar('eyeBright', '自然亮眼', 0, 100, 1, 0, { isAi: true }),
      scalar('eyeRed', '祛红血丝', 0, 100, 1, 0, { isAi: true }),
      scalar('teethWhite', '牙齿美白', 0, 100, 1, 0, { isAi: true }),
      scalar('teethBrightness', '牙齿明度', 0, 100, 1, 70, { isAi: true }),
      scalar('teethDesaturation', '牙齿祛黄', 0, 100, 1, 70, { isAi: true }),
    ],
  },
  {
    id: 'reshape',
    title: '面部重塑与美体塑形',
    defaultOpen: true,
    controls: [
      scalar('faceSlim', '自然瘦脸', -100, 100, 1, 0, { isAi: true }),
      scalar('faceSmall', '精致小脸', -100, 100, 1, 0, { isAi: true }),
      scalar('vFace', 'V 脸塑形', -100, 100, 1, 0, { isAi: true }),
      scalar('chinLen', '下巴长度', -100, 100, 1, 0, { isAi: true }),
      scalar('chinSharp', '下巴尖锐', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeSize', '明亮大眼', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeDist', '眼距微调', -100, 100, 1, 0, { isAi: true }),
      scalar('noseSize', '鼻型精修', -100, 100, 1, 0, { isAi: true }),
      scalar('mouthSize', '嘴型大小', -100, 100, 1, 0, { isAi: true }),
      scalar('mouthWidth', '嘴角宽窄', -100, 100, 1, 0, { isAi: true }),
      scalar('bodySlim', 'AI 全身瘦身', -100, 100, 1, 0, { isAi: true }),
      scalar('longLegs', '大长腿', -100, 100, 1, 0),
    ],
  },
];

export const LOCAL_CONTROLS: ControlDef[] = [
  scalar('ltExposure', '局部曝光', -5, 5, 0.05, 0, { unit: 'EV' }),
  scalar('ltContrast', '局部对比度', -100, 100, 1, 0),
  scalar('ltBrightness', '局部亮度', -100, 100, 1, 0),
  scalar('ltHighlights', '局部高光', -100, 100, 1, 0),
  scalar('ltShadows', '局部阴影', -100, 100, 1, 0),
  scalar('ltWhites', '局部白场', -100, 100, 1, 0),
  scalar('ltBlacks', '局部黑场', -100, 100, 1, 0),
  scalar('ltTexture', '局部纹理', -100, 100, 1, 0),
  scalar('ltClarity', '局部清晰度', -100, 100, 1, 0),
  scalar('ltDehaze', '局部去朦胧', -100, 100, 1, 0),
  scalar('ltVibrance', '局部鲜艳度', -100, 100, 1, 0),
  scalar('ltSaturation', '局部饱和度', -100, 100, 1, 0),
];

export const HSL_SECTORS = [
  { id: 0, label: '红', color: '#E05A5A' },
  { id: 1, label: '橙', color: '#E88B44' },
  { id: 2, label: '黄', color: '#E3C94B' },
  { id: 3, label: '绿', color: '#61BD68' },
  { id: 4, label: '青', color: '#45B5AA' },
  { id: 5, label: '蓝', color: '#4D8FE3' },
  { id: 6, label: '紫', color: '#8C62D6' },
  { id: 7, label: '洋红', color: '#D45B9E' },
] as const;

export const LOCAL_MASK_TARGETS = [
  { value: 0, label: '关闭局部选区' },
  { value: 1, label: '全部人物' },
  { value: 2, label: '背景区域' },
  { value: 3, label: '人物 1' },
  { value: 4, label: '人物 2' },
  { value: 5, label: '人物 3' },
  { value: 6, label: '人物 4' },
];

export const LOCAL_SEMANTICS = [
  { value: 0, label: '整体人物' },
  { value: 1, label: '面部皮肤' },
  { value: 2, label: '全身皮肤' },
  { value: 3, label: '服装服饰' },
  { value: 4, label: '头发' },
];

export function resetGroupDefaults(p: AdjustParams, group: ControlGroupDef): AdjustParams {
  let next = p;
  for (const c of group.controls) {
    next = c.set(next, c.defaultValue);
  }
  return next;
}
