import type { AdjustParams } from '../types/editor';

export type NumericParamKey = {
  [K in keyof AdjustParams]: AdjustParams[K] extends number ? K : never;
}[keyof AdjustParams];

export interface PortraitControlDef {
  kind: 'slider' | 'linked' | 'switch';
  key: NumericParamKey;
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

export const FACE_RESHAPE_TABS: Array<{
  id: 'face' | 'eyes' | 'nose' | 'mouth' | 'eyebrow';
  label: string;
  controls: PortraitControlDef[];
}> = [
  {
    id: 'face',
    label: '脸型',
    controls: [
      { kind: 'linked', key: 'faceSlim', label: '自然瘦脸', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'quangu', label: '颧骨', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'hegu', label: '颌骨', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'faceSmall', label: '精致小脸', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'vFace', label: 'V 脸塑形', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'faceWidth', label: '脸宽', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'temple', label: '太阳穴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'chinLen', label: '下巴长度', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'chinSharp', label: '下巴尖锐', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'dianxiaba', label: '垫下巴', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'shouxiaba', label: '瘦下巴', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'eyes',
    label: '眼睛',
    controls: [
      { kind: 'linked', key: 'eyeSize', label: '明亮大眼', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'eyeDist', label: '眼距微调', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'eyeWidth', label: '眼宽', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'eyeHeight', label: '眼高', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'eyeTilt', label: '眼倾斜', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'eyeCornerIn', label: '开眼角', isAi: true, min: 0, max: 100 },
      { kind: 'linked', key: 'eyeCornerOut', label: '开眼尾', isAi: true, min: 0, max: 100 },
      { kind: 'linked', key: 'eyeLidDown', label: '眼睑下至', isAi: true, min: 0, max: 100 },
    ],
  },
  {
    id: 'nose',
    label: '鼻子',
    controls: [
      { kind: 'slider', key: 'noseSize', label: '鼻型精修', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseLen', label: '鼻长短', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseTip', label: '鼻尖大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseWing', label: '鼻翼宽度', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseBridge', label: '鼻梁宽度', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'noseRoot', label: '瘦山根', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'mouth',
    label: '嘴巴',
    controls: [
      { kind: 'slider', key: 'mouthSize', label: '嘴型大小', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthWidth', label: '嘴角宽窄', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'mouthPos', label: '嘴高低', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'upperLip', label: '丰上唇', isAi: true, min: -100, max: 100 },
      { kind: 'slider', key: 'lowerLip', label: '丰下唇', isAi: true, min: -100, max: 100 },
    ],
  },
  {
    id: 'eyebrow',
    label: '眉毛',
    controls: [
      { kind: 'linked', key: 'browHeight', label: '眉高度', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'browThick', label: '眉粗细', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'browLen', label: '眉长短', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'browTilt', label: '眉倾斜', isAi: true, min: -100, max: 100 },
      { kind: 'linked', key: 'browTail', label: '提眉尾', isAi: true, min: -100, max: 100 },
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
      ['silkworm', 0],
      ['blemish', 0],
    ],
    subGroups: [
      {
        title: '痘印与体表瑕疵',
        controls: [
          { kind: 'slider', key: 'retouchBlemish', label: '祛斑祛痘', isAi: true },
          { kind: 'switch', key: 'retouchQuzhi', label: '祛痣' },
          {
            kind: 'switch',
            key: 'makeupProtect',
            label: '妆容保护',
            hint: '祛瑕疵时自动保护眼影、腮红与口红等彩妆区域',
          },
          {
            kind: 'slider',
            key: 'retouchBodyBlemish',
            label: '身体祛瑕疵',
            isAi: true,
            subKey: 'bodyBlemish',
            children: [
              { kind: 'slider', key: 'retouchBodyBlemishDeep', label: '深度身体祛瑕疵', isAi: true },
            ],
          },
          { kind: 'slider', key: 'retouchFuru', label: '祛副乳', isAi: true },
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
          { kind: 'slider', key: 'retouchYzw', label: '祛眼周纹', isAi: true },
          { kind: 'slider', key: 'retouchTtw', label: '祛抬头纹', isAi: true },
          { kind: 'slider', key: 'retouchCzw', label: '祛川字纹', isAi: true },
          { kind: 'slider', key: 'retouchFlw', label: '祛法令纹', isAi: true },
          { kind: 'slider', key: 'retouchMow', label: '祛木偶纹', isAi: true },
          { kind: 'slider', key: 'retouchCw', label: '唇纹修整', isAi: true },
        ],
      },
      {
        title: '颈部、下颌与胡须',
        controls: [
          { kind: 'slider', key: 'retouchJw', label: '祛颈纹', isAi: true },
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
    subGroups: [
      {
        title: '磨皮与光影重塑',
        controls: [
          { kind: 'slider', key: 'retouchTextured', label: '质感磨皮（面部）', isAi: true },
          {
            kind: 'slider',
            key: 'retouchNeutralGray',
            label: '中性灰磨皮（面部）',
            isAi: true,
            subKey: 'neutralGray',
            children: [
              { kind: 'slider', key: 'skinSmooth', label: '光影平整', isAi: true },
              { kind: 'slider', key: 'keepTexture', label: '质感保留', isAi: true, defaultValue: 50 },
              { kind: 'slider', key: 'neutralGrayStereoscopic', label: '中性灰立体', isAi: true },
            ],
          },
          { kind: 'slider', key: 'retouchWg', label: '五官光影', isAi: true },
          { kind: 'slider', key: 'retouchLk', label: '轮廓光影', isAi: true },
          { kind: 'slider', key: 'retouchBodyHLSmooth', label: '身体高低频磨皮', isAi: true },
          { kind: 'slider', key: 'retouchBodyNeutralGray', label: '身体中性灰', isAi: true },
        ],
      },
      {
        title: '皮肤质感',
        controls: [
          { kind: 'slider', key: 'deoil', label: '面部祛油光', isAi: true },
          { kind: 'slider', key: 'skinTexture', label: '皮肤纹理度', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'skinGlow', label: '水光质感', isAi: true },
        ],
      },
      {
        title: '肤色调整与统一',
        controls: [
          { kind: 'slider', key: 'skinWhiten', label: '皮肤美白', isAi: true },
          { kind: 'slider', key: 'skinRuddy', label: '皮肤红润', isAi: true },
          {
            kind: 'slider',
            key: 'skinTemperature',
            label: '皮肤冷暖',
            isAi: true,
            min: -100,
            max: 100,
            trackColors: ['#5E9DF5', '#E8D9CF', '#F28E5C'],
          },
          {
            kind: 'slider',
            key: 'skinTint',
            label: '皮肤色调',
            isAi: true,
            min: -100,
            max: 100,
            trackColors: ['#70D493', '#E8D9CF', '#E878BA'],
          },
          { kind: 'slider', key: 'faceBright', label: '面部立体提亮', isAi: true },
          { kind: 'slider', key: 'retouchFaceSkinUnify', label: '面部肤色统一', isAi: true },
          { kind: 'slider', key: 'faceSkinUniform', label: '面部匀肤提亮', isAi: true },
          { kind: 'slider', key: 'bodySkinUniform', label: '全身肤色统一', isAi: true },
        ],
      },
    ],
  },
];

export const PORTRAIT_SECTIONS_BOTTOM: PortraitSectionDef[] = [
  {
    id: 'eye',
    title: '眼睛增强',
    resetField: 'eye',
    extraResetKeys: [['eyeRed', 0]],
    subGroups: [
      {
        controls: [
          { kind: 'linked', key: 'eyeBright', label: '自然亮眼', isAi: true },
          { kind: 'linked', key: 'retouchEyeHxs', label: '祛眼睛红血丝', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'teethExpr',
    title: '牙齿与表情',
    resetField: 'teeth',
    subGroups: [
      {
        controls: [
          { kind: 'slider', key: 'smile', label: '微笑嘴角', isAi: true },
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
              { kind: 'slider', key: 'teethBrightness', label: '牙齿明度', isAi: true, defaultValue: 70 },
              { kind: 'slider', key: 'teethDesaturation', label: '牙齿祛黄', isAi: true, defaultValue: 70 },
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
        title: '碎发与发缝',
        controls: [
          { kind: 'slider', key: 'retouchHairPart', label: '发缝填充', isAi: true },
          { kind: 'slider', key: 'retouchHairStrand', label: '祛人物碎发', isAi: true },
          { kind: 'slider', key: 'retouchQsf', label: '祛背景碎发', isAi: true },
        ],
      },
      {
        title: '发质与发色',
        controls: [
          { kind: 'slider', key: 'retouchHairSmooth', label: '头发柔顺', isAi: true },
          { kind: 'slider', key: 'retouchHairGloss', label: '头发光泽', isAi: true },
          { kind: 'slider', key: 'retouchHairGray', label: '祛白发', isAi: true },
          { kind: 'slider', key: 'retouchHairColorUnify', label: '发色统一', isAi: true, min: -100, max: 100 },
        ],
      },
      {
        title: '发型轮廓',
        controls: [
          { kind: 'slider', key: 'hairline', label: '发际线', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'hairCrown', label: '颅顶增高', isAi: true },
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
          { kind: 'slider', key: 'retouchHandNeutral', label: '手部中性灰', isAi: true },
          { kind: 'slider', key: 'retouchHandVeins', label: '手部祛青筋', isAi: true },
        ],
      },
    ],
  },
  {
    id: 'body',
    title: '全身美型',
    resetField: 'body',
    subGroups: [
      {
        controls: [
          {
            kind: 'switch',
            key: 'pregnantProtect',
            label: '孕肚保护',
            hint: '开启后自动跳过腹部与瘦腰液化，保护孕肚轮廓',
          },
        ],
      },
      {
        title: '全身比例',
        controls: [
          {
            kind: 'slider',
            key: 'bodySlim',
            label: 'AI 全身瘦身',
            isAi: true,
            min: -100,
            max: 100,
            subKey: 'bodySlim',
            children: [{ kind: 'slider', key: 'bodySlimInc', label: '程度增强', isAi: true }],
          },
          { kind: 'slider', key: 'bodyHeight', label: '增高' },
          {
            kind: 'slider',
            key: 'longLegs',
            label: '大长腿',
            min: -100,
            max: 100,
            subKey: 'longLegs',
            children: [
              { kind: 'slider', key: 'thigh', label: '瘦大腿', isAi: true },
              { kind: 'slider', key: 'calf', label: '瘦小腿', isAi: true },
            ],
          },
        ],
      },
      {
        title: '头颈肩与局部塑形',
        controls: [
          { kind: 'slider', key: 'littleHead', label: '小头', isAi: true, min: -100, max: 100 },
          { kind: 'slider', key: 'neckLen', label: '脖子长度', isAi: true, min: -100, max: 100 },
          { kind: 'linked', key: 'slimNeck', label: '瘦脖子', isAi: true },
          { kind: 'linked', key: 'swanNeck', label: '天鹅颈', isAi: true },
          { kind: 'linked', key: 'rightShoulder', label: '直角肩', isAi: true },
          { kind: 'slider', key: 'slimArm', label: '瘦手臂', isAi: true, min: -100, max: 100 },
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
