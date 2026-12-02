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
      scalar('kelvin', '色温 (RAW 绝对)', 2000, 12500, 50, 0, {
        unit: 'K',
        trackColors: ['#4B7BE5', '#ECECEF', '#F5A623'],
      }),
      scalar('temperature', '相对色温', -100, 100, 1, 0, {
        trackColors: ['#4B7BE5', '#ECECEF', '#F5A623'],
      }),
      scalar('tint', '色调', -100, 100, 1, 0, {
        trackColors: ['#4EC978', '#ECECEF', '#E064C8'],
      }),
      scalar('exposure', '曝光', -5, 5, 0.01, 0, { unit: 'EV' }),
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
      scalar('vibrance', '自然饱和度', -100, 100, 1, 0),
      scalar('saturation', '饱和度', -100, 100, 1, 0),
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
      scalar('colorDispersion', '光学色散', 0, 100, 1, 0),
      scalar('radialBlur', '径向模糊', 0, 100, 1, 0),
      scalar('vignette', '暗角数量', -100, 100, 1, 0),
      scalar('vignetteMid', '暗角中点', 0, 100, 1, 50),
      scalar('vignetteFeather', '暗角羽化', 0, 100, 1, 50),
      scalar('vignetteRoundness', '暗角圆度', -100, 100, 1, 0),
      scalar('vignetteHighlights', '暗角高光保护', 0, 100, 1, 0),
      scalar('grainAmount', '颗粒数量', 0, 100, 1, 0),
      {
        id: 'grainSize',
        label: '颗粒大小',
        min: 0,
        max: 100,
        step: 1,
        defaultValue: 25,
        get: (p) => Math.round((p.grainSize ?? 1.0) * 25),
        set: (p, value) => ({ ...p, grainSize: value / 25 }),
      },
      scalar('grainRoughness', '颗粒粗糙度', 0, 100, 1, 50),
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
    ],
  },
];

export const PORTRAIT_GROUPS: ControlGroupDef[] = [
  {
    id: 'beauty',
    title: '人像皮肤精修（中性灰 / 频分磨皮）',
    defaultOpen: true,
    controls: [
      {
        id: 'faceRetouch',
        label: '脸部修图',
        min: 0,
        max: 100,
        step: 1,
        defaultValue: 0,
        isAi: true,
        get: (p) => Math.round(p.blemish ?? 0),
        set: (p, value) => ({ ...p, blemish: value }),
      },
      scalar('skinSmooth', '中性灰平整', 0, 100, 1, 0, { isAi: true }),
      scalar('neutralGrayStereoscopic', '中性灰立体', 0, 100, 1, 0, { isAi: true }),
      scalar('darkCircle', '祛黑眼圈', 0, 100, 1, 0, { isAi: true }),
      scalar('silkworm', '卧蚕提亮', 0, 100, 1, 0, { isAi: true }),
      scalar('keepTexture', '质感保留', 0, 100, 1, 50, { isAi: true }),
      scalar('deoil', '面部祛油光', 0, 100, 1, 0, { isAi: true }),
      scalar('skinTexture', '皮肤纹理度', -100, 100, 1, 0, { isAi: true }),
      scalar('skinGlow', '水光质感', 0, 100, 1, 0, { isAi: true }),
    ],
  },
  {
    id: 'retouchSkin',
    title: 'AI 皮肤精修',
    defaultOpen: true,
    controls: [
      scalar('retouchBlemish', '祛斑祛痘', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchTextured', '质感磨皮', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchNeutralGray', '面部中性灰', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchFlw', '祛法令纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchFaceSkinUnify', '面部肤色统一', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchBodyHLSmooth', '身体高低频磨皮', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchBodyNeutralGray', '身体中性灰', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchEyeHxs', '祛眼睛红血丝', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchBodyBlemish', '身体祛瑕疵', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchBodyBlemishDeep', '深度身体祛瑕疵', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchQuzhi', '祛痣', 0, 100, 100, 0, { isAi: true }),
      scalar('makeupProtect', '妆容保护', 0, 100, 100, 0, { isAi: true }),
      scalar('retouchTtw', '祛抬头纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchYzw', '祛眼周纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchQyd', '祛眼袋', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchWocanKeep', '卧蚕保留', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchCw', '唇纹修整', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchJw', '祛颈纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchSxb', '祛双下巴', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchSxbCd', '双下巴祛除程度', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchSxbYy', '双下巴阴影程度', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHuxu', '祛胡须', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchQhq', '祛胡青', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchQhz', '祛胡渣', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchMow', '祛木偶纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchCzw', '祛川字纹', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchFuru', '祛副乳', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchWg', '五官光影', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchLk', '轮廓光影', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchYcxc', '牙齿祛瑕疵', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchYcby', '牙齿边缘补齐', 0, 100, 100, 0, { isAi: true }),
      scalar('retouchQsf', '祛背景碎发', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairSmooth', '头发柔顺', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairGloss', '头发光泽', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairGray', '祛白发', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairPart', '发缝填充', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairStrand', '祛人物碎发', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHairColorUnify', '发色统一', -100, 100, 1, 0, { isAi: true }),
      scalar('retouchClothesDetail', '衣服祛细褶皱', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchClothesCoarse', '衣服祛粗褶皱', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHandVeins', '手部祛青筋', 0, 100, 1, 0, { isAi: true }),
      scalar('retouchHandNeutral', '手部中性灰', 0, 100, 1, 0, { isAi: true }),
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
      scalar('quangu', '颧骨', -100, 100, 1, 0, { isAi: true }),
      scalar('hegu', '颌骨', -100, 100, 1, 0, { isAi: true }),
      scalar('faceWidth', '脸宽', -100, 100, 1, 0, { isAi: true }),
      scalar('temple', '太阳穴', -100, 100, 1, 0, { isAi: true }),
      scalar('dianxiaba', '垫下巴', -100, 100, 1, 0, { isAi: true }),
      scalar('shouxiaba', '瘦下巴', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeWidth', '眼宽', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeHeight', '眼高', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeTilt', '眼倾斜', -100, 100, 1, 0, { isAi: true }),
      scalar('eyeCornerIn', '开眼角', 0, 100, 1, 0, { isAi: true }),
      scalar('eyeCornerOut', '开眼尾', 0, 100, 1, 0, { isAi: true }),
      scalar('eyeLidDown', '眼睑下至', 0, 100, 1, 0, { isAi: true }),
      scalar('noseLen', '鼻长短', -100, 100, 1, 0, { isAi: true }),
      scalar('noseTip', '鼻尖大小', -100, 100, 1, 0, { isAi: true }),
      scalar('noseWing', '鼻翼宽度', -100, 100, 1, 0, { isAi: true }),
      scalar('noseBridge', '鼻梁宽度', -100, 100, 1, 0, { isAi: true }),
      scalar('noseRoot', '瘦山根', -100, 100, 1, 0, { isAi: true }),
      scalar('mouthPos', '嘴高低', -100, 100, 1, 0, { isAi: true }),
      scalar('upperLip', '丰上唇', -100, 100, 1, 0, { isAi: true }),
      scalar('lowerLip', '丰下唇', -100, 100, 1, 0, { isAi: true }),
      scalar('browHeight', '眉高度', -100, 100, 1, 0, { isAi: true }),
      scalar('browThick', '眉粗细', -100, 100, 1, 0, { isAi: true }),
      scalar('browLen', '眉长短', -100, 100, 1, 0, { isAi: true }),
      scalar('browTilt', '眉倾斜', -100, 100, 1, 0, { isAi: true }),
      scalar('browTail', '提眉尾', -100, 100, 1, 0, { isAi: true }),
      scalar('hairline', '发际线', -100, 100, 1, 0, { isAi: true }),
      scalar('hairCrown', '颅顶', 0, 100, 1, 0, { isAi: true }),
      scalar('symLiquify', '对称液化', 0, 100, 1, 0, { isAi: true }),
      scalar('smile', '微笑嘴角', 0, 100, 1, 0, { isAi: true }),
      scalar('bodySlim', 'AI 全身瘦身', -100, 100, 1, 0, { isAi: true }),
      scalar('bodySlimInc', '程度增强', 0, 100, 1, 0, { isAi: true }),
      scalar('bodyHeight', '身高', 0, 100, 1, 0),
      scalar('littleHead', '小头', -100, 100, 1, 0, { isAi: true }),
      scalar('neckLen', '脖子长度', -100, 100, 1, 0, { isAi: true }),
      scalar('slimNeck', '瘦脖子', 0, 100, 1, 0, { isAi: true }),
      scalar('swanNeck', '天鹅颈', 0, 100, 1, 0, { isAi: true }),
      scalar('rightShoulder', '直角肩', 0, 100, 1, 0, { isAi: true }),
      scalar('slimArm', '瘦手臂', -100, 100, 1, 0, { isAi: true }),
      scalar('slimWaist', '瘦腰', 0, 100, 1, 0, { isAi: true }),
      scalar('hips', '美臀', 0, 100, 1, 0, { isAi: true }),
      scalar('thigh', '大腿', 0, 100, 1, 0, { isAi: true }),
      scalar('calf', '小腿', 0, 100, 1, 0, { isAi: true }),
      scalar('pregnantProtect', '孕肚保护', 0, 100, 1, 0, { isAi: true }),
      scalar('longLegs', '大长腿', -100, 100, 1, 0),
    ],
  },
];

export const LOCAL_CONTROLS: ControlDef[] = [
  scalar('ltExposure', '曝光', -5, 5, 0.05, 0, { unit: 'EV' }),
  scalar('ltContrast', '对比度', -100, 100, 1, 0),
  scalar('ltBrightness', '亮度', -100, 100, 1, 0),
  scalar('ltHighlights', '高光', -100, 100, 1, 0),
  scalar('ltShadows', '阴影', -100, 100, 1, 0),
  scalar('ltWhites', '白场', -100, 100, 1, 0),
  scalar('ltBlacks', '黑场', -100, 100, 1, 0),
  scalar('ltTexture', '纹理', -100, 100, 1, 0),
  scalar('ltClarity', '清晰度', -100, 100, 1, 0),
  scalar('ltDehaze', '去朦胧', -100, 100, 1, 0),
  scalar('ltVibrance', '鲜艳度', -100, 100, 1, 0),
  scalar('ltSaturation', '饱和度', -100, 100, 1, 0),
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
