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

export const FACE_RESHAPE_TABS: Array<{
  id: 'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow';
  label: string;
  controls: PortraitControlDef[];
}> = [
  {
    id: 'face',
    label: '脸型',
    controls: [
      { kind: 'slider', key: 'faceFluency', label: 'AI 面部流畅', isAi: true, min: 0, max: 100 },
      { kind: 'slider', key: 'faceSmall', label: '小脸', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'shortFace', label: '短脸', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'faceSlim',
        label: '瘦脸',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'faceSlimSplit',
        children: [
          { kind: 'slider', key: 'faceSlimLeft', label: '瘦脸-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'faceSlimRight', label: '瘦脸-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'vFace',
        label: 'V 脸',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'vFaceSplit',
        children: [
          { kind: 'slider', key: 'vFaceLeft', label: 'V 脸-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'vFaceRight', label: 'V 脸-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'temple',
        label: '丰太阳穴',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'templeSplit',
        children: [
          { kind: 'slider', key: 'templeLeft', label: '太阳穴-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'templeRight', label: '太阳穴-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'faceWidth',
        label: '脸宽',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'faceWidthSplit',
        children: [
          { kind: 'slider', key: 'faceWidthLeft', label: '脸宽-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'faceWidthRight', label: '脸宽-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'quangu',
        label: '颧骨',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'quanguSplit',
        children: [
          { kind: 'slider', key: 'quanguLeft', label: '颧骨-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'quanguRight', label: '颧骨-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider',
        key: 'hegu',
        label: '下颌',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'heguSplit',
        children: [
          { kind: 'slider', key: 'heguLeft', label: '下颌-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'heguRight', label: '下颌-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'chinTuck', label: '收下巴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'chinLen', label: '下巴长短', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'dianxiaba', label: '垫下巴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'shouxiaba', label: '瘦下巴', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'chinSharp',
        label: '下巴尖度',
        isAi: true,
        min: -100,
        max: 100,
        subKey: 'chinSharpSplit',
        children: [
          { kind: 'slider', key: 'chinSharpLeft', label: '下巴尖度-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'chinSharpRight', label: '下巴尖度-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'philtrum', label: '人中', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'midFace', label: '中庭', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'lowerFace', label: '下庭', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'hairline', label: '发际线', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'foreheadWidth', label: '额宽', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'foreheadHeight', label: '额高', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dPitch', label: '3D 塑颜-上下', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dYaw', label: '3D 塑颜-左右', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'face3dRoll', label: '3D 塑颜-倾斜', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'eyes',
    label: '眼睛',
    controls: [
      {
        kind: 'slider', key: 'eyeSize', label: '整体大小', isAi: true, min: -100, max: 100, subKey: 'eyeSizeSplit',
        children: [
          { kind: 'slider', key: 'eyeSizeLeft', label: '整体大小-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeSizeRight', label: '整体大小-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'pupilSize', label: '放大瞳孔', isAi: true, min: 0, max: 100, subKey: 'pupilSizeSplit',
        children: [
          { kind: 'slider', key: 'pupilSizeLeft', label: '放大瞳孔-左', isAi: true, min: 0, max: 100 },
          { kind: 'slider', key: 'pupilSizeRight', label: '放大瞳孔-右', isAi: true, min: 0, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeHeight', label: '眼高', isAi: true, min: -100, max: 100, subKey: 'eyeHeightSplit',
        children: [
          { kind: 'slider', key: 'eyeHeightLeft', label: '眼高-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeHeightRight', label: '眼高-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeWidth', label: '眼宽', isAi: true, min: -100, max: 100, subKey: 'eyeWidthSplit',
        children: [
          { kind: 'slider', key: 'eyeWidthLeft', label: '眼宽-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeWidthRight', label: '眼宽-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'eyeDist', label: '眼距', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider', key: 'eyePos', label: '眼高低', isAi: true, min: -100, max: 100, subKey: 'eyePosSplit',
        children: [
          { kind: 'slider', key: 'eyePosLeft', label: '眼高低-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyePosRight', label: '眼高低-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeCornerIn', label: '内眼角', isAi: true, min: -100, max: 100, subKey: 'eyeCornerInSplit',
        children: [
          { kind: 'slider', key: 'eyeCornerInLeft', label: '内眼角-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeCornerInRight', label: '内眼角-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeCornerOut', label: '外眼角', isAi: true, min: -100, max: 100, subKey: 'eyeCornerOutSplit',
        children: [
          { kind: 'slider', key: 'eyeCornerOutLeft', label: '外眼角-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeCornerOutRight', label: '外眼角-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeLidDown', label: '眼睑下至', isAi: true, min: -100, max: 100, subKey: 'eyeLidDownSplit',
        children: [
          { kind: 'slider', key: 'eyeLidDownLeft', label: '眼睑下至-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeLidDownRight', label: '眼睑下至-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'eyeTilt', label: '倾斜', isAi: true, min: -100, max: 100, subKey: 'eyeTiltSplit',
        children: [
          { kind: 'slider', key: 'eyeTiltLeft', label: '倾斜-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'eyeTiltRight', label: '倾斜-右', isAi: true, min: -100, max: 100 },
        ],
      },
    ],
  },
  {
    id: 'nose',
    label: '鼻子',
    controls: [
      { kind: 'slider', key: 'noseSize', label: '大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseLen', label: '鼻高', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseWing', label: '鼻翼', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseBridge', label: '鼻梁', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseRoot', label: '瘦山根', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseTip', label: '鼻尖', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseShift', label: '鼻子偏移', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'mouth',
    label: '嘴巴',
    controls: [
      { kind: 'slider', key: 'mouthSize', label: '大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthWidth', label: '嘴宽', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthPos', label: '上下', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthShift', label: '嘴部偏移', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'upperLip', label: '丰上唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'lowerLip', label: '丰下唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthM', label: 'M 唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthTilt', label: '嘴部倾斜', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider',
        key: 'gumReduce',
        label: '露龈调整',
        isAi: true,
        min: 0,
        max: 100,
        subKey: 'gumReduceSplit',
        children: [
          { kind: 'slider', key: 'gumReduceLeft', label: '露龈调整-左', isAi: true, min: 0, max: 100 },
          { kind: 'slider', key: 'gumReduceRight', label: '露龈调整-右', isAi: true, min: 0, max: 100 },
        ],
      },
    ],
  },
  {
    id: 'eyebrow',
    label: '眉毛',
    controls: [
      {
        kind: 'slider', key: 'browThick', label: '粗细', isAi: true, min: -100, max: 100, subKey: 'browThickSplit',
        children: [
          { kind: 'slider', key: 'browThickLeft', label: '粗细-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browThickRight', label: '粗细-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browTilt', label: '倾斜', isAi: true, min: -100, max: 100, subKey: 'browTiltSplit',
        children: [
          { kind: 'slider', key: 'browTiltLeft', label: '倾斜-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browTiltRight', label: '倾斜-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browHeight', label: '位置', isAi: true, min: -100, max: 100, subKey: 'browHeightSplit',
        children: [
          { kind: 'slider', key: 'browHeightLeft', label: '位置-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browHeightRight', label: '位置-右', isAi: true, min: -100, max: 100 },
        ],
      },
      { kind: 'slider', key: 'browDist', label: '眉间距', isAi: true, min: -100, max: 100 },
      {
        kind: 'slider', key: 'browShape', label: '眉型', isAi: true, min: -100, max: 100, subKey: 'browShapeSplit',
        children: [
          { kind: 'slider', key: 'browShapeLeft', label: '眉型-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browShapeRight', label: '眉型-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browLen', label: '眉头长短', isAi: true, min: -100, max: 100, subKey: 'browLenSplit',
        children: [
          { kind: 'slider', key: 'browLenLeft', label: '眉头长短-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browLenRight', label: '眉头长短-右', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        kind: 'slider', key: 'browTail', label: '眉尾长短', isAi: true, min: -100, max: 100, subKey: 'browTailSplit',
        children: [
          { kind: 'slider', key: 'browTailLeft', label: '眉尾长短-左', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'browTailRight', label: '眉尾长短-右', isAi: true, min: -100, max: 100 },
        ],
      },
    ],
  },
];

export const PORTRAIT_SECTIONS_TOP: PortraitSectionDef[] = [
  {
    id: 'blemish',
    title: '祛除瑕疵',
    resetField: 'blemish',
    defaultOpen: true,
    extraResetKeys: [
      ['blemish', 0],
      ['retouchBodyBlemishDeep', 0],
    ],
    subGroups: [
      {
        title: '痘印与体表瑕疵',
        controls: [
          {
            kind: 'slider',
            key: 'retouchBlemish',
            label: '祛斑祛痘',
            isAi: true,
            subKey: 'blemish_sub',
            children: [
              { kind: 'slider', key: 'retouchAcne', label: '祛痘', isAi: true, defaultValue: 100 },
              { kind: 'slider', key: 'retouchSpot', label: '祛斑', isAi: true, defaultValue: 100 },
              { kind: 'slider', key: 'retouchBlemishTexture', label: '质感保留', isAi: true },
            ],
          },
          { kind: 'slider', key: 'retouchBlemishLegacy', label: '祛斑祛痘(老)', isAi: true },
          { kind: 'slider', key: 'retouchBodyBlemish', label: '身体祛瑕疵', isAi: true },
          { kind: 'switch', key: 'retouchQuzhi', label: '祛痣' },
          { kind: 'slider', key: 'deoil', label: '祛油光（脸部）', isAi: true },
          { kind: 'slider', key: 'retouchYjfg', label: '眼镜祛反光', isAi: true },
          {
            kind: 'slider',
            key: 'retouchSypt',
            label: '祛双眼皮贴',
            isAi: true,
            subKey: 'syptSplit',
            children: [
              { kind: 'slider', key: 'retouchSyptLeft', label: '祛双眼皮贴-左', isAi: true },
              { kind: 'slider', key: 'retouchSyptRight', label: '祛双眼皮贴-右', isAi: true },
            ],
          },
          { kind: 'slider', key: 'retouchFuru', label: '祛副乳', isAi: true },
          {
            kind: 'switch',
            key: 'makeupProtect',
            label: '妆容保护',
            hint: '祛瑕疵时自动保护眼影、腮红与口红等彩妆区域',
          },
        ],
      },
      {
        title: '眼周与面部纹路',
        controls: [
          { kind: 'slider', key: 'darkCircle', label: '祛黑眼圈', isAi: true },
          {
            kind: 'slider',
            key: 'retouchQyd',
            label: '祛眼袋',
            isAi: true,
            subKey: 'yandai',
            children: [{ kind: 'slider', key: 'retouchWocanKeep', label: '卧蚕保留', isAi: true }],
          },
          {
            kind: 'slider',
            key: 'retouchFlw',
            label: '祛法令纹',
            isAi: true,
            subKey: 'flwSplit',
            children: [
              { kind: 'slider', key: 'retouchFlwLeft', label: '祛法令纹-左', isAi: true },
              { kind: 'slider', key: 'retouchFlwRight', label: '祛法令纹-右', isAi: true },
            ],
          },
          { kind: 'slider', key: 'retouchYzw', label: '祛眼周纹', isAi: true },
          { kind: 'slider', key: 'retouchCzw', label: '祛川字纹', isAi: true },
          { kind: 'slider', key: 'retouchBbw', label: '祛鼻背纹', isAi: true },
          { kind: 'slider', key: 'retouchLjw', label: '祛脸颊纹', isAi: true },
          { kind: 'slider', key: 'retouchZzw', label: '祛嘴周纹', isAi: true },
          { kind: 'slider', key: 'retouchMow', label: '祛木偶纹', isAi: true },
          { kind: 'slider', key: 'retouchTtw', label: '祛抬头纹', isAi: true },
          { kind: 'slider', key: 'retouchCw', label: '唇纹修整', isAi: true },
        ],
      },
      {
        title: '颈部、下颌与胡须',
        controls: [
          { kind: 'slider', key: 'retouchJw', label: '祛颈纹', isAi: true },
          { kind: 'slider', key: 'retouchJawline', label: 'AI 下颌线增强', isAi: true },
          { kind: 'slider', key: 'retouchStretchMarks', label: '祛妊娠纹', isAi: true },
          { kind: 'slider', key: 'retouchTattooRemove', label: 'AI 祛纹身', isAi: true },
          {
            kind: 'slider',
            key: 'retouchSxb',
            label: '祛双下巴',
            isAi: true,
            subKey: 'sxb',
            children: [
              { kind: 'slider', key: 'retouchSxbCd', label: '祛除程度', isAi: true },
              { kind: 'slider', key: 'retouchSxbYy', label: '阴影程度', isAi: true },
            ],
          },
          {
            kind: 'slider',
            key: 'retouchHuxu',
            label: '祛胡须',
            isAi: true,
            subKey: 'huxu',
            children: [
              { kind: 'slider', key: 'retouchQhq', label: '祛胡青', isAi: true },
              { kind: 'slider', key: 'retouchQhz', label: '祛胡渣', isAi: true },
              {
                kind: 'switch',
                key: 'retouchHuxuProtect',
                label: '胡型保护',
                hint: '祛除杂乱胡渣/胡青时自动保留原有造型胡须',
              },
            ],
          },
        ],
      },
    ],
  },
  {
    id: 'skin',
    title: '皮肤调整',
    resetField: 'skin',
    defaultOpen: true,
    extraResetKeys: [
      ['retouchTextured', 0],
      ['retouchBodyNeutralGray', 0],
      ['keepTexture', 50],
      ['faceSkinUniform', 0],
    ],
    subGroups: [
      {
        title: '磨皮',
        controls: [
          {
            kind: 'slider',
            key: 'retouchNeutralGray',
            label: '质感磨皮',
            isAi: true,
            subKey: 'neutralGray',
            children: [
              { kind: 'slider', key: 'skinSmooth', label: '中性灰平整', isAi: true },
              { kind: 'slider', key: 'neutralGrayStereoscopic', label: '中性灰立体', isAi: true },
              { kind: 'slider', key: 'retouchWg', label: '五官', isAi: true },
              { kind: 'slider', key: 'retouchLk', label: '轮廓', isAi: true },
            ],
          },
          {
            kind: 'slider',
            key: 'faceHlSmooth',
            label: '高低频磨皮（脸部）',
            isAi: true,
            subKey: 'faceHlSmooth',
            children: [
              { kind: 'slider', key: 'faceHlHigh', label: '高频', isAi: true, defaultValue: 55 },
              { kind: 'slider', key: 'faceHlLow', label: '低频', isAi: true, defaultValue: 50 },
            ],
          },
          {
            kind: 'slider',
            key: 'retouchBodyHLSmooth',
            label: '高低频磨皮（身体）',
            isAi: true,
            subKey: 'bodyHlSmooth',
            children: [
              { kind: 'slider', key: 'bodyHlHigh', label: '高频', isAi: true, defaultValue: 55 },
              { kind: 'slider', key: 'bodyHlLow', label: '低频', isAi: true, defaultValue: 50 },
            ],
          },
          { kind: 'slider', key: 'faceMoisturize', label: '水润磨皮（脸部）', isAi: true },
          { kind: 'slider', key: 'bodyMoisturize', label: '水润磨皮（身体）', isAi: true },
        ],
      },
      {
        title: '皮肤质感',
        controls: [
          { kind: 'slider', key: 'skinGlow', label: '光泽度', isAi: true },
          { kind: 'slider', key: 'skinTexture', label: '纹理度', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'skinClarity', label: '清晰度', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        title: '皮肤颜色',
        controls: [
          { kind: 'skinPreset', key: 'skinTonePreset', label: '肤色选择', isAi: true },
          { kind: 'slider', key: 'skinTonePresetAmount', label: '肤色选择程度', isAi: true },
          { kind: 'skinPicker', key: 'skinPickerAmount', label: '吸管目标肤色', isAi: true },
          { kind: 'slider', key: 'retouchFaceSkinUnify', label: 'AI 肤色统一（脸部）', isAi: true },
          { kind: 'slider', key: 'bodySkinUniform', label: '肤色统一（身体）', isAi: true },
          { kind: 'slider', key: 'skinWhiten', label: '肤色美白', isAi: true },
          { kind: 'slider', key: 'skinTranslucency', label: '肤色透亮', isAi: true },
          { kind: 'slider', key: 'skinRuddy', label: '皮肤红润', isAi: true },
          {
            kind: 'slider',
            key: 'skinTemperature',
            label: '肤色色温',
            isAi: true,
            min: -100,
            max: 100,
            trackColors: ['#5E9DF5', '#E8D9CF', '#F28E5C'],
          },
          {
            kind: 'slider',
            key: 'skinTint',
            label: '肤色色调',
            isAi: true,
            min: -100,
            max: 100,
            trackColors: ['#70D493', '#E8D9CF', '#E878BA'],
          },
          { kind: 'slider', key: 'faceBright', label: '皮肤明度', isAi: true },
        ],
      },
    ],
  },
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
