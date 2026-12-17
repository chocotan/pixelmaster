import type { AdjustParams } from '../types/editor';

export type NumericParamKey = {
  [K in keyof AdjustParams]: AdjustParams[K] extends number ? K : never;
}[keyof AdjustParams];

export interface PortraitControlDef {
  kind:
    | 'slider'
    | 'linked'
    | 'switch'
    | 'skinPreset'
    | 'hairColorPreset'
    | 'eyelightPreset'
    | 'skinPicker'
    | 'makeupSwatch';
  key: NumericParamKey;
  amountKey?: NumericParamKey;
  swatches?: ReadonlyArray<{ id: number; label: string; swatch: string }>;
  label: string;
  hint?: string;
  isAi?: boolean;
  min?: number;
  max?: number;
  step?: number;
  defaultValue?: number;
  trackColors?: [string, string, string];
  subKey?: string;
  children?: PortraitControlDef[];
}

export interface PortraitSubGroupDef {
  title?: string;
  controls: PortraitControlDef[];
}

export interface PortraitSectionDef {
  id: string;
  title: string;
  resetField: string;
  defaultOpen?: boolean;
  extraResetKeys?: Array<[NumericParamKey, number]>;
  subGroups: PortraitSubGroupDef[];
}

export const SKIN_TONE_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '原色', swatch: 'transparent' },
  { id: 1, label: '粉白皮', swatch: '#FADCD6' },
  { id: 2, label: '暖白皮', swatch: '#F7E0C8' },
  { id: 3, label: '红润', swatch: '#F0BFB4' },
  { id: 4, label: '冷白皮', swatch: '#EFE0E8' },
  { id: 5, label: '浅古铜黄', swatch: '#D6A474' },
  { id: 6, label: '浅古铜红', swatch: '#CE9276' },
  { id: 7, label: '深古铜', swatch: '#A66F48' },
  { id: 8, label: '冷棕古铜', swatch: '#9E7B6A' },
];

export const HAIR_COLOR_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '原色', swatch: 'transparent' },
  { id: 1, label: '乌黑', swatch: '#1D1B18' },
  { id: 2, label: '蓝黑', swatch: '#262C44' },
  { id: 3, label: '蓝紫', swatch: '#4E3E5C' },
  { id: 4, label: '清冷灰', swatch: '#66645A' },
  { id: 5, label: '冷棕', swatch: '#564234' },
  { id: 6, label: '葡萄紫', swatch: '#602E44' },
  { id: 7, label: '亚麻蓝', swatch: '#484A3E' },
  { id: 8, label: '橘棕', swatch: '#86401E' },
  { id: 9, label: '粉棕', swatch: '#764A48' },
  { id: 10, label: '藤粉', swatch: '#A26668' },
  { id: 11, label: '酒红', swatch: '#802626' },
  { id: 12, label: '红棕', swatch: '#582828' },
  { id: 13, label: '茶棕', swatch: '#6C4228' },
];

export const EYELIGHT_PRESETS: ReadonlyArray<{ id: number; label: string }> = [
  { id: 0, label: '无' },
  { id: 1, label: '柔光圆' },
  { id: 2, label: '椭圆窗' },
  { id: 3, label: '双灯条' },
  { id: 4, label: '四格窗' },
  { id: 5, label: '环形灯' },
  { id: 6, label: '月牙光' },
  { id: 7, label: '星芒点' },
  { id: 8, label: '蝴蝶光' },
  { id: 9, label: '柔方灯' },
  { id: 10, label: '自然天光' },
  { id: 11, label: '八角伞' },
  { id: 12, label: '双珍珠' },
];

export const MAKEUP_THEME_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '无', swatch: 'transparent' },
  { id: 1, label: '清新裸妆', swatch: '#DCA090' },
  { id: 2, label: '日杂蜜桃', swatch: '#E88C84' },
  { id: 3, label: '复古港风', swatch: '#C4222C' },
  { id: 4, label: '纯欲微醺', swatch: '#D66080' },
  { id: 5, label: '轻欧美', swatch: '#923634' },
  { id: 6, label: '清冷白开', swatch: '#C87886' },
  { id: 7, label: '氛围红唇', swatch: '#AC3A30' },
];

export const MAKEUP_LIP_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '原色', swatch: 'transparent' },
  { id: 1, label: '豆沙', swatch: '#C06C72' },
  { id: 2, label: '正红', swatch: '#C4222C' },
  { id: 3, label: '烂番茄', swatch: '#CE3E2E' },
  { id: 4, label: '奶茶', swatch: '#BA7A66' },
  { id: 5, label: '梅子', swatch: '#983458' },
  { id: 6, label: '珊瑚橘', swatch: '#E06652' },
  { id: 7, label: '玫瑰粉', swatch: '#D66080' },
  { id: 8, label: '红棕', swatch: '#923634' },
  { id: 9, label: '蜜桃', swatch: '#E4807A' },
  { id: 10, label: '砖红', swatch: '#AC3A30' },
];

export const MAKEUP_BLUSH_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '无', swatch: 'transparent' },
  { id: 1, label: '蜜桃粉', swatch: '#EC9298' },
  { id: 2, label: '杏橘', swatch: '#EA9C7E' },
  { id: 3, label: '玫瑰豆沙', swatch: '#D67C88' },
  { id: 4, label: '微醺莓果', swatch: '#C65C7E' },
  { id: 5, label: '日杂奶橘', swatch: '#EEA686' },
  { id: 6, label: '晒伤红', swatch: '#D86660' },
  { id: 7, label: '紫粉膨胀', swatch: '#E298BC' },
  { id: 8, label: '修容裸棕', swatch: '#BA8672' },
];

export const MAKEUP_CONTACT_PRESETS: ReadonlyArray<{ id: number; label: string; swatch: string }> = [
  { id: 0, label: '无', swatch: 'transparent' },
  { id: 1, label: '琥珀棕', swatch: '#926238' },
  { id: 2, label: '混血灰', swatch: '#7A8692' },
  { id: 3, label: '深邃黑', swatch: '#202024' },
  { id: 4, label: '橄榄绿', swatch: '#627E56' },
  { id: 5, label: '雾霾蓝', swatch: '#587CA6' },
  { id: 6, label: '玫瑰粉', swatch: '#9C6676' },
  { id: 7, label: '焦糖金', swatch: '#A87A40' },
  { id: 8, label: '紫罗兰', swatch: '#7E609E' },
];

export const PORTRAIT_SECTIONS_BOTTOM: PortraitSectionDef[] = [
  {
    id: 'makeup',
    title: '妆容调整',
    resetField: 'makeup',
    subGroups: [
      {
        title: '主题彩妆与素材库',
        controls: [
          { kind: 'slider', key: 'retouchMakeupRemoval', label: 'AI 妆容减淡', isAi: true },
          {
            kind: 'makeupSwatch',
            key: 'makeupTheme',
            amountKey: 'makeupThemeAmount',
            label: '主题妆容',
            isAi: true,
            swatches: MAKEUP_THEME_PRESETS,
          },
          { kind: 'slider', key: 'makeupThemeAmount', label: '主题妆容程度', isAi: true },
          {
            kind: 'makeupSwatch',
            key: 'makeupLipColor',
            amountKey: 'makeupLipAmount',
            label: '口红色号',
            isAi: true,
            swatches: MAKEUP_LIP_PRESETS,
          },
          { kind: 'slider', key: 'makeupLipAmount', label: '口红浓度', isAi: true },
          {
            kind: 'makeupSwatch',
            key: 'makeupBlushColor',
            amountKey: 'makeupBlushAmount',
            label: '腮红色号',
            isAi: true,
            swatches: MAKEUP_BLUSH_PRESETS,
          },
          { kind: 'slider', key: 'makeupBlushAmount', label: '腮红浓度', isAi: true },
          {
            kind: 'makeupSwatch',
            key: 'makeupContactPreset',
            amountKey: 'makeupContactAmount',
            label: '美瞳色号',
            isAi: true,
            swatches: MAKEUP_CONTACT_PRESETS,
          },
          { kind: 'slider', key: 'makeupContactAmount', label: '美瞳浓度', isAi: true },
        ],
      },
      {
        title: '立体修容',
        controls: [
          { kind: 'slider', key: 'retouchPlump', label: 'AI 面部丰盈', isAi: true },
          { kind: 'slider', key: 'stereoHighlight', label: '高光立体', isAi: true },
          { kind: 'slider', key: 'stereoShadow', label: '阴影立体', isAi: true },
          { kind: 'slider', key: 'silkworm', label: '卧蚕', isAi: true },
        ],
      },
      {
        title: '眉眼妆容',
        controls: [
          { kind: 'slider', key: 'browEnhance', label: '眉毛增强', isAi: true },
          {
            kind: 'slider',
            key: 'eyeMakeupEnhance',
            label: '眼妆增强',
            isAi: true,
            subKey: 'eyeMakeup',
            children: [
              { kind: 'slider', key: 'eyeMakeupSat', label: '饱和度', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'eyeMakeupLuma', label: '明度', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'eyeMakeupStereo', label: '立体', isAi: true },
            ],
          },
        ],
      },
      {
        title: '唇妆调整',
        controls: [
          {
            kind: 'slider',
            key: 'lipEnhance',
            label: '唇妆增强',
            isAi: true,
            subKey: 'lipMakeup',
            children: [
              { kind: 'slider', key: 'lipSat', label: '饱和度', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'lipLuma', label: '明度', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'lipStereo', label: '立体', isAi: true },
            ],
          },
        ],
      },
    ],
  },
  {
    id: 'eye',
    title: '眼睛增强',
    resetField: 'eye',
    subGroups: [
      {
        controls: [
          {
            kind: 'linked',
            key: 'eyeBright',
            label: '亮眼',
            isAi: true,
            subKey: 'eyeBright',
            children: [
              { kind: 'slider', key: 'eyeBrightWhite', label: '眼白提亮', isAi: true, defaultValue: 80 },
              { kind: 'slider', key: 'eyeBrightHighlight', label: '眼神光', isAi: true, defaultValue: 80 },
              { kind: 'slider', key: 'eyeBrightPupil', label: '瞳孔增强', isAi: true, defaultValue: 100 },
            ],
          },
          { kind: 'linked', key: 'eyeRed', label: '眼白净化', isAi: true },
          { kind: 'linked', key: 'retouchEyeHxs', label: '祛红血丝', isAi: true },
          {
            kind: 'eyelightPreset',
            key: 'eyelightPreset',
            label: '眼神光样式',
            isAi: true,
            subKey: 'eyelightAdjust',
            children: [
              { kind: 'slider', key: 'eyelightAmount', label: '眼神光强度', isAi: true },
              { kind: 'slider', key: 'eyelightLeft', label: '左眼强度', isAi: true, defaultValue: 100 },
              { kind: 'slider', key: 'eyelightRight', label: '右眼强度', isAi: true, defaultValue: 100 },
              { kind: 'slider', key: 'eyelightRotation', label: '旋转角度', isAi: true, min: -90, max: 90 },
              { kind: 'slider', key: 'eyelightOffsetX', label: '水平位置', isAi: true, min: -50, max: 50 },
              { kind: 'slider', key: 'eyelightOffsetY', label: '垂直位置', isAi: true, min: -50, max: 50 },
              { kind: 'switch', key: 'eyelightFlip', label: '水平翻转' },
            ],
          },
          {
            kind: 'slider',
            key: 'eyeSym',
            label: '眼睛对称',
            isAi: true,
            min: 0,
            max: 100,
            subKey: 'eyeSymSplit',
            children: [
              { kind: 'slider', key: 'eyeSymHori', label: '水平对称', isAi: true, defaultValue: 100 },
              { kind: 'slider', key: 'eyeSymSize', label: '大小对称', isAi: true, defaultValue: 100 },
            ],
          },
          { kind: 'slider', key: 'retouchEyelid', label: 'AI 双眼皮', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'expression',
    title: '表情管理',
    resetField: 'expression',
    subGroups: [
      {
        controls: [
          { kind: 'slider', key: 'smile', label: '微笑嘴角', isAi: true },
          { kind: 'slider', key: 'smile3d', label: '3D 微笑嘴角', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'teeth',
    title: '牙齿美化',
    resetField: 'teeth',
    subGroups: [
      {
        controls: [
          { kind: 'slider', key: 'retouchToothRepair', label: 'AI 牙齿修复', isAi: true },
          {
            kind: 'slider',
            key: 'retouchYcxc',
            label: '牙齿祛瑕疵',
            isAi: true,
            subKey: 'teethFix',
            children: [
              {
                kind: 'switch',
                key: 'retouchYcby',
                label: '边缘补齐',
                hint: '修复门牙边缘缺口与参差轮廓',
              },
            ],
          },
          {
            kind: 'slider',
            key: 'teethWhite',
            label: '牙齿美白',
            isAi: true,
            subKey: 'teethWhite',
            children: [
              { kind: 'slider', key: 'teethBrightness', label: '明度', isAi: true, defaultValue: 70 },
              { kind: 'slider', key: 'teethDesaturation', label: '祛黄', isAi: true, defaultValue: 70 },
            ],
          },
        ],
      },
    ],
  },
  {
    id: 'hair',
    title: '头发调整',
    resetField: 'hair',
    subGroups: [
      {
        title: '发缝与碎发',
        controls: [
          { kind: 'slider', key: 'retouchHairPart', label: '发缝填充', isAi: true },
          { kind: 'slider', key: 'hairCrown', label: '颅顶调整', isAi: true },
          {
            kind: 'slider',
            key: 'hairVolume',
            label: '发量调整',
            isAi: true,
            min: -100,
            max: 100,
            subKey: 'hairVolumeSplit',
            children: [
              { kind: 'slider', key: 'hairVolumeLeft', label: '发量-左', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'hairVolumeRight', label: '发量-右', isAi: true, min: -100, max: 100 },
            ],
          },
          {
            kind: 'slider',
            key: 'retouchHairStrand',
            label: '祛碎发-人物区域',
            hint: '祛除人物主体（面部、颈部及衣物前景）上的散落碎发',
            isAi: true,
          },
          {
            kind: 'slider',
            key: 'retouchQsf',
            label: '祛碎发-背景区域',
            hint: '祛除人物轮廓外背景区域中的飞散碎发',
            isAi: true,
          },
        ],
      },
      {
        title: '发质与发色',
        controls: [
          { kind: 'slider', key: 'retouchHairSmooth', label: '头发柔顺', isAi: true },
          { kind: 'slider', key: 'retouchHairGloss', label: '头发光泽', isAi: true },
          { kind: 'slider', key: 'retouchHairGray', label: '祛白发', isAi: true },
          { kind: 'slider', key: 'retouchHairColorUnify', label: '发色统一', isAi: true, min: -100, max: 100 },
          { kind: 'hairColorPreset', key: 'hairColorPreset', label: '发色选择', isAi: true },
          { kind: 'slider', key: 'hairColorAmount', label: '发色浓度', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'hand',
    title: '手部美化',
    resetField: 'hand',
    subGroups: [
      {
        controls: [
          { kind: 'slider', key: 'retouchHandVeins', label: '祛青筋', isAi: true },
          { kind: 'slider', key: 'retouchHandNeutral', label: '手部中性灰', isAi: true },
          { kind: 'slider', key: 'retouchFootVeins', label: '脚部祛青筋', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'body',
    title: '全身美型',
    resetField: 'body',
    extraResetKeys: [
      ['pregnantProtect', 0],
    ],
    subGroups: [
      {
        title: '全身比例',
        controls: [
          { kind: 'slider', key: 'bodySlim', label: 'AI 塑形', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'bodySlimInc', label: '程度增强', isAi: true },
          { kind: 'slider', key: 'bodyFluency', label: '体态流畅', isAi: true },
          { kind: 'slider', key: 'bodyHeight', label: '增高' },
          { kind: 'slider', key: 'upperBodyLen', label: '上半身长', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'waistLen', label: '腰长', isAi: true, min: -100, max: 100 },
          {
            kind: 'slider',
            key: 'longLegs',
            label: '长腿',
            min: -100,
            max: 100,
            subKey: 'longLegsSplit',
            children: [
              { kind: 'slider', key: 'longLegsThigh', label: '拉大腿', isAi: true, min: -100, max: 100 },
              { kind: 'slider', key: 'longLegsCalf', label: '拉小腿', isAi: true, min: -100, max: 100 },
            ],
          },
        ],
      },
      {
        title: '瘦腿',
        controls: [
          { kind: 'slider', key: 'thigh', label: '瘦腿-大腿', isAi: true },
          { kind: 'slider', key: 'calf', label: '瘦腿-小腿', isAi: true },
        ],
      },
      {
        title: '头颈肩胸与局部塑形',
        controls: [
          { kind: 'slider', key: 'littleHead', label: '小头', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'neckLen', label: '脖子长度', isAi: true, min: -100, max: 100 },
          { kind: 'linked', key: 'slimNeck', label: '瘦脖子', isAi: true },
          { kind: 'linked', key: 'swanNeck', label: '天鹅颈', isAi: true },
          { kind: 'slider', key: 'retouchClavicle', label: 'AI 锁骨增强', isAi: true },
          { kind: 'linked', key: 'rightShoulder', label: '直角肩', isAi: true },
          { kind: 'slider', key: 'shoulderWidth', label: '肩宽', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'slimArm', label: '瘦手臂', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'chestEnlarge', label: '丰胸', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'chestLift', label: '挺胸', isAi: true },
          { kind: 'slider', key: 'slimWaist', label: '瘦腰', isAi: true },
          { kind: 'slider', key: 'hips', label: '美臀', isAi: true },
        ],
      },
    ],
  },
];

export function collectControlDefaults(controls: PortraitControlDef[]): Array<[NumericParamKey, number]> {
  const out: Array<[NumericParamKey, number]> = [];
  for (const c of controls) {
    out.push([c.key, c.defaultValue ?? 0]);
    if (c.children) out.push(...collectControlDefaults(c.children));
  }
  return out;
}

export function collectSectionDefaults(section: PortraitSectionDef): Array<[NumericParamKey, number]> {
  const out: Array<[NumericParamKey, number]> = [];
  for (const g of section.subGroups) {
    out.push(...collectControlDefaults(g.controls));
  }
  if (section.extraResetKeys) out.push(...section.extraResetKeys);
  return out;
}
