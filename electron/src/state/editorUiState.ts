export type RoleCategory = 'female' | 'male' | 'child' | 'elderFemale' | 'elderMale' | 'single' | 'all';

export interface EditorUiState {
  // AI 智能调整
  aiColorEnabled: boolean;
  aiColorMode: 'original' | 'standard';
  aiColorOpacity: number;
  // 滤镜
  filterTab: 'recommended' | 'recent';
  filterCategory: string;
  filterId: string;
  filterIntensity: number;
  // 可选颜色 (9 swatches: 红黄绿青蓝洋黑白中)
  selectiveColorTarget: number;
  selectiveColorRelative: boolean;
  selectiveColorValues: Record<number, [number, number, number, number]>;
  // 色彩扭曲器
  warperGridSize: number;
  warperSpace: 'HSP' | 'LAB';
  warperTool: 'select' | 'draw' | 'lock' | 'pull' | 'push';
  warperAutoLock: boolean;
  warperPoints: Array<{ x: number; y: number }>;
  // 人像角色与额外 UI 状态
  roleCategory: RoleCategory;
  roleLinked: boolean;
  skinColorSwatch: string | null;
  catchlightCategory: 'universal' | 'studio';
  catchlightId: string;
  makeupCategory: string;
  makeupItemId: string;
  makeupIntensity: number;
  lipTexture: string;
  // 衣服调整 (暂未接入引擎)
  clothesFineWrinkle: number;
  clothesCoarseWrinkle: number;
  // 背景调整 (暂未接入引擎)
  bgSolidLeak: boolean;
  bgSolidBlemish: boolean;
  bgSolidBlemishStrength: number;
  bgSolidSmooth: boolean;
  bgIdTab: 'recommended' | 'mine';
  bgIdColor: string;
  bgIdMattingScope: string;
  bgIdEdge: number;
  bgIdOpacity: number;
  bgSkyTab: 'recommended' | 'mine';
  bgSkyCategory: string;
  bgSkyId: string;
  bgSkyPosX: number;
  bgSkyPosY: number;
  bgSkyFlipH: boolean;
  bgSkyEdge: number;
  bgSkyTemp: number;
  bgSkySat: number;
  bgSkyBright: number;
  bgSkyBlur: number;
  bgSkyOpacity: number;
  bgSkyFgColor: number;
  bgSkySubjColor: number;
  // 液化与修补工具参数
  liquifyTool: 'push' | 'pushLeft' | 'reconstruct' | 'smooth' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
  liquifySize: number;
  liquifyPressure: number;
  liquifyRate: number;
  liquifyPinEdges: boolean;
  liquifyShowMesh: boolean;
  liquifyShowMask: boolean;
  repairMode: 'patch' | 'stamp' | 'spot';
  repairBlendMode: 'normal' | 'multiply' | 'screen' | 'darken' | 'lighten';
  repairSize: number;
  repairDensity: number;
  repairPressure: number;
  repairShowGuides: boolean;
  repairAligned: boolean;
  repairShowOverlay: boolean;
  repairOverlayOpacity: number;
  // AI 创意右侧面板参数
  aiCreativeMode: 'object' | 'passerby';
  aiEraseEngine: 'deep' | 'fast';
  aiAutoEraseAfterStroke: boolean;
  aiObjectTool: 'select' | 'brush' | 'eraser';
  aiObjectPromptMode: 'point' | 'box';
  aiBrushSize: number;
  aiObjectDilatePx: number;
  aiObjectFeatherPx: number;
  aiSubjectProtectEnabled: boolean;
  aiSubjectProtectScope: 'subject' | 'subjectRelated';
  aiSubjectOuterEdgeOpt: boolean;
  aiPasserbyDilatePx: number;
  aiPasserbyFeatherPx: number;
  aiPasserbyEditMask: boolean;
  aiPasserbyBrushMode: 'add' | 'sub';
  aiPasserbyBrushSize: number;
  aiPasserbyEraseBack: boolean;
  aiPasserbyEraseBackRestore: boolean;
  aiPasserbyEraseBackSize: number;
  aiPasserbyEraseBackFeather: number;
  aiPasserbyEraseBackOpacity: number;
  aiShowMaskOverlay: boolean;
  // 构图调整辅助状态
  cropGuide: 'thirds' | 'grid' | 'diagonal' | 'golden' | 'none';
  cropStraightenTool: boolean;
  // 额外人像仅 UI 滑杆/开关映射
  extraValues: Record<string, number>;
  extraSwitches: Record<string, boolean>;
}

export function createDefaultEditorUiState(): EditorUiState {
  return {
    aiColorEnabled: false,
    aiColorMode: 'standard',
    aiColorOpacity: 75,
    filterTab: 'recommended',
    filterCategory: '人像-儿童',
    filterId: 'none',
    filterIntensity: 80,
    selectiveColorTarget: 0,
    selectiveColorRelative: true,
    selectiveColorValues: {},
    warperGridSize: 6,
    warperSpace: 'HSP',
    warperTool: 'select',
    warperAutoLock: false,
    warperPoints: [
      { x: 0.5, y: 0.22 },
      { x: 0.74, y: 0.36 },
      { x: 0.74, y: 0.64 },
      { x: 0.5, y: 0.78 },
      { x: 0.26, y: 0.64 },
      { x: 0.26, y: 0.36 },
    ],
    roleCategory: 'female',
    roleLinked: false,
    skinColorSwatch: null,
    catchlightCategory: 'universal',
    catchlightId: 'none',
    makeupCategory: '主题妆容',
    makeupItemId: 'none',
    makeupIntensity: 65,
    lipTexture: '水润',
    clothesFineWrinkle: 0,
    clothesCoarseWrinkle: 0,
    bgSolidLeak: false,
    bgSolidBlemish: false,
    bgSolidBlemishStrength: 50,
    bgSolidSmooth: false,
    bgIdTab: 'recommended',
    bgIdColor: 'none',
    bgIdMattingScope: '主体+关联物品',
    bgIdEdge: 100,
    bgIdOpacity: 100,
    bgSkyTab: 'recommended',
    bgSkyCategory: '云霞',
    bgSkyId: 'none',
    bgSkyPosX: 0,
    bgSkyPosY: 0,
    bgSkyFlipH: false,
    bgSkyEdge: 0,
    bgSkyTemp: 0,
    bgSkySat: 0,
    bgSkyBright: 0,
    bgSkyBlur: 0,
    bgSkyOpacity: 100,
    bgSkyFgColor: 0,
    bgSkySubjColor: 0,
    liquifyTool: 'push',
    liquifySize: 40,
    liquifyPressure: 50,
    liquifyRate: 60,
    liquifyPinEdges: false,
    liquifyShowMesh: false,
    liquifyShowMask: true,
    repairMode: 'spot',
    repairBlendMode: 'normal',
    repairSize: 20,
    repairDensity: 65,
    repairPressure: 85,
    repairShowGuides: true,
    repairAligned: true,
    repairShowOverlay: true,
    repairOverlayOpacity: 55,
    aiCreativeMode: 'object',
    aiEraseEngine: 'deep',
    aiAutoEraseAfterStroke: false,
    aiObjectTool: 'select',
    aiObjectPromptMode: 'point',
    aiBrushSize: 36,
    aiObjectDilatePx: 14,
    aiObjectFeatherPx: 8,
    aiSubjectProtectEnabled: false,
    aiSubjectProtectScope: 'subject',
    aiSubjectOuterEdgeOpt: true,
    aiPasserbyDilatePx: 14,
    aiPasserbyFeatherPx: 8,
    aiPasserbyEditMask: false,
    aiPasserbyBrushMode: 'add',
    aiPasserbyBrushSize: 40,
    aiPasserbyEraseBack: false,
    aiPasserbyEraseBackRestore: false,
    aiPasserbyEraseBackSize: 36,
    aiPasserbyEraseBackFeather: 40,
    aiPasserbyEraseBackOpacity: 100,
    aiShowMaskOverlay: true,
    cropGuide: 'thirds',
    cropStraightenTool: false,
    extraValues: {},
    extraSwitches: {},
  };
}

export const FILTER_CATEGORIES = ['人像-儿童', '人像-日系', '人像-自然', '质感', '复古', '清新'] as const;

export const FILTER_PRESETS: Record<string, Array<{ id: string; name: string; gradient: string }>> = {
  '人像-儿童': [
    { id: 'c1', name: '外景清新', gradient: 'linear-gradient(135deg, #f3e5d8 0%, #c8dfc8 100%)' },
    { id: 'c2', name: '室内自然01', gradient: 'linear-gradient(135deg, #f5ebe0 0%, #e3d5ca 100%)' },
    { id: 'c3', name: '室内自然02', gradient: 'linear-gradient(135deg, #ede0d4 0%, #ddb892 100%)' },
    { id: 'c4', name: '室内通透', gradient: 'linear-gradient(135deg, #e8f1f5 0%, #f6e7cb 100%)' },
    { id: 'c5', name: '成长纪实01', gradient: 'linear-gradient(135deg, #e9edc9 0%, #ccd5ae 100%)' },
    { id: 'c6', name: '成长纪实02', gradient: 'linear-gradient(135deg, #faedcd 0%, #d4a373 100%)' },
    { id: 'c7', name: '柔和暖调', gradient: 'linear-gradient(135deg, #ffd6ba 0%, #f4acb7 100%)' },
    { id: 'c8', name: '活力糖果', gradient: 'linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%)' },
    { id: 'c9', name: '美式杂志', gradient: 'linear-gradient(135deg, #d7d2cc 0%, #304352 100%)' },
    { id: 'c10', name: '胶片纪实01', gradient: 'linear-gradient(135deg, #cbb4d4 0%, #20002c 100%)' },
    { id: 'c11', name: '奶杏日系', gradient: 'linear-gradient(135deg, #fdfcfb 0%, #e2d1c3 100%)' },
  ],
  '人像-日系': [
    { id: 'j1', name: '滨田清透', gradient: 'linear-gradient(135deg, #d4e4f7 0%, #eef5db 100%)' },
    { id: 'j2', name: '空气海风', gradient: 'linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%)' },
    { id: 'j3', name: '午后富士', gradient: 'linear-gradient(135deg, #d4fc79 0%, #96e6a1 100%)' },
    { id: 'j4', name: '日杂淡颜', gradient: 'linear-gradient(135deg, #f6d365 0%, #fda085 100%)' },
    { id: 'j5', name: '京都秋意', gradient: 'linear-gradient(135deg, #f093fb 0%, #f5576c 100%)' },
  ],
  '人像-自然': [
    { id: 'n1', name: '原片通透', gradient: 'linear-gradient(135deg, #e0eafc 0%, #cfdef3 100%)' },
    { id: 'n2', name: '质感肤色', gradient: 'linear-gradient(135deg, #f3d5b5 0%, #bc8a5f 100%)' },
    { id: 'n3', name: '柔光奶油', gradient: 'linear-gradient(135deg, #fff1eb 0%, #ace0f9 100%)' },
  ],
  质感: [
    { id: 'q1', name: '高级灰调', gradient: 'linear-gradient(135deg, #bdc3c7 0%, #2c3e50 100%)' },
    { id: 'q2', name: '黑金电影', gradient: 'linear-gradient(135deg, #3c3b3f 0%, #605c3c 100%)' },
    { id: 'q3', name: '杂志冷锐', gradient: 'linear-gradient(135deg, #4b6cb7 0%, #182848 100%)' },
  ],
  复古: [
    { id: 'v1', name: '柯达 2383', gradient: 'linear-gradient(135deg, #ba8b02 0%, #181818 100%)' },
    { id: 'v2', name: '港风霓虹', gradient: 'linear-gradient(135deg, #8e2de2 0%, #4a00e0 100%)' },
    { id: 'v3', name: '老电影暖棕', gradient: 'linear-gradient(135deg, #c79081 0%, #dfa579 100%)' },
  ],
  清新: [
    { id: 'f1', name: '初夏薄荷', gradient: 'linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%)' },
    { id: 'f2', name: '森系氧气', gradient: 'linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)' },
    { id: 'f3', name: '棉花糖', gradient: 'linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%)' },
  ],
};

export const MAKEUP_CATEGORIES = [
  '主题妆容', '修容', '美瞳', '腮红', '睫毛', '眼影', '眉毛', '口红', '粉底',
] as const;

export const MAKEUP_ITEMS: Record<string, Array<{ id: string; name: string; color: string }>> = {
  主题妆容: [
    { id: 'm1', name: '春日', color: 'linear-gradient(135deg, #f8cdda, #1d2b64)' },
    { id: 'm2', name: '淡颜', color: 'linear-gradient(135deg, #f5e6e8, #d5c6e0)' },
    { id: 'm3', name: '枫叶', color: 'linear-gradient(135deg, #dd6b20, #742a2a)' },
    { id: 'm4', name: '韩系原生', color: 'linear-gradient(135deg, #fbe4d8, #dfb6b2)' },
    { id: 'm5', name: '蜜桃', color: 'linear-gradient(135deg, #ff9a9e, #fecfef)' },
    { id: 'm6', name: '奶杏', color: 'linear-gradient(135deg, #f6d365, #fda085)' },
    { id: 'm7', name: '女神', color: 'linear-gradient(135deg, #c94b4b, #4b134f)' },
    { id: 'm8', name: '清冷', color: 'linear-gradient(135deg, #89f7fe, #66a6ff)' },
    { id: 'm9', name: '日杂浓', color: 'linear-gradient(135deg, #d9a7c7, #fffcdc)' },
    { id: 'm10', name: '松果棕', color: 'linear-gradient(135deg, #b79891, #94716b)' },
    { id: 'm11', name: '杏粉', color: 'linear-gradient(135deg, #fbc2eb, #f6d365)' },
  ],
  修容: [
    { id: 'c1', name: '立体骨相', color: 'linear-gradient(135deg, #c7a98d, #7f5a3e)' },
    { id: 'c2', name: '自然鼻影', color: 'linear-gradient(135deg, #e0c3a8, #9c7a5f)' },
    { id: 'c3', name: '妈生高光', color: 'linear-gradient(135deg, #fff5eb, #e8cbb1)' },
  ],
  美瞳: [
    { id: 'e1', name: '黑糖茶棕', color: 'radial-gradient(circle, #3a2314, #1b0f08)' },
    { id: 'e2', name: '雾感灰蓝', color: 'radial-gradient(circle, #6f8ca8, #2b3e50)' },
    { id: 'e3', name: '琥珀玻璃', color: 'radial-gradient(circle, #c8963e, #5a3c12)' },
  ],
  腮红: [
    { id: 'b1', name: '微醺杏桃', color: 'radial-gradient(circle, #f6a08c, #d96b59)' },
    { id: 'b2', name: '白桃牛奶', color: 'radial-gradient(circle, #f8b4c4, #e38298)' },
    { id: 'b3', name: '日晒红棕', color: 'radial-gradient(circle, #cf6c5b, #8f3c31)' },
  ],
  睫毛: [
    { id: 'l1', name: '太阳花', color: 'linear-gradient(135deg, #3c3c44, #18181c)' },
    { id: 'l2', name: '自然根根分明', color: 'linear-gradient(135deg, #52525c, #24242a)' },
  ],
  眼影: [
    { id: 's1', name: '大地消肿', color: 'linear-gradient(135deg, #c9a78e, #6d4c3d)' },
    { id: 's2', name: '玫瑰烟粉', color: 'linear-gradient(135deg, #d89b9d, #8d4951)' },
  ],
  眉毛: [
    { id: 'br1', name: '野生眉', color: 'linear-gradient(135deg, #594b42, #2d2520)' },
    { id: 'br2', name: '温柔弯眉', color: 'linear-gradient(135deg, #6e5a4f, #3a2e28)' },
  ],
  口红: [
    { id: 'lp1', name: '丝绒正红', color: 'linear-gradient(135deg, #c92a3e, #7d1120)' },
    { id: 'lp2', name: '肉桂奶茶', color: 'linear-gradient(135deg, #d18275, #9c4d41)' },
    { id: 'lp3', name: '冰透西柚', color: 'linear-gradient(135deg, #f37970, #c94038)' },
  ],
  粉底: [
    { id: 'fd1', name: '柔雾瓷肌', color: 'linear-gradient(135deg, #f8e4d8, #ecd0be)' },
    { id: 'fd2', name: '清透水光', color: 'linear-gradient(135deg, #faeee4, #f0d7c7)' },
  ],
};

export const SKY_CATEGORIES = [
  '云霞', '明亮蓝天', '星空', '烟花', '祈愿灯火', '蓝天', '阴云', '雪山',
] as const;

export const SKY_PRESETS: Record<string, Array<{ id: string; name: string; gradient: string }>> = {
  云霞: [
    { id: 'sky1', name: '云霞01', gradient: 'linear-gradient(180deg, #ff7e5f 0%, #feb47b 100%)' },
    { id: 'sky2', name: '云霞02', gradient: 'linear-gradient(180deg, #ee9ca7 0%, #ffdde1 100%)' },
    { id: 'sky3', name: '云霞03', gradient: 'linear-gradient(180deg, #667db6 0%, #f09819 100%)' },
    { id: 'sky4', name: '云霞04', gradient: 'linear-gradient(180deg, #2980b9 0%, #f8b500 100%)' },
    { id: 'sky5', name: '云霞05', gradient: 'linear-gradient(180deg, #4b6cb7 0%, #f2994a 100%)' },
    { id: 'sky6', name: '云霞06', gradient: 'linear-gradient(180deg, #473b7b 0%, #ff758c 100%)' },
    { id: 'sky7', name: '云霞07', gradient: 'linear-gradient(180deg, #3b41c5 0%, #ffc837 100%)' },
    { id: 'sky8', name: '云霞08', gradient: 'linear-gradient(180deg, #8e9eab 0%, #f5af19 100%)' },
  ],
  明亮蓝天: [
    { id: 'b1', name: '晴空01', gradient: 'linear-gradient(180deg, #2193b0 0%, #6dd5ed 100%)' },
    { id: 'b2', name: '晴空02', gradient: 'linear-gradient(180deg, #396afc 0%, #a8c0ff 100%)' },
    { id: 'b3', name: '积云03', gradient: 'linear-gradient(180deg, #0082c8 0%, #dff6ff 100%)' },
  ],
  星空: [
    { id: 'st1', name: '银河01', gradient: 'linear-gradient(180deg, #0f2027 0%, #2c5364 100%)' },
    { id: 'st2', name: '极光夜空', gradient: 'linear-gradient(180deg, #16222a 0%, #3a6073 100%)' },
  ],
  烟花: [
    { id: 'fw1', name: '璀璨夜火', gradient: 'linear-gradient(180deg, #141e30 0%, #6a3093 100%)' },
  ],
  祈愿灯火: [
    { id: 'lt1', name: '孔明灯夜', gradient: 'linear-gradient(180deg, #1f1c2c 0%, #b76e3a 100%)' },
  ],
  蓝天: [
    { id: 'bs1', name: '澄澈蓝', gradient: 'linear-gradient(180deg, #1e3c72 0%, #74ebd5 100%)' },
  ],
  阴云: [
    { id: 'cl1', name: '情绪阴天', gradient: 'linear-gradient(180deg, #606c88 0%, #99a6b9 100%)' },
  ],
  雪山: [
    { id: 'sn1', name: '日照金山', gradient: 'linear-gradient(180deg, #3a7bd5 0%, #f6d365 100%)' },
  ],
};

export const ID_BG_COLORS = [
  { id: 'none', label: '无', bg: 'var(--pm-surface-2)', isNone: true },
  { id: 'white', label: '白色', bg: '#FFFFFF' },
  { id: 'judicialBlue', label: '司法蓝', bg: '#0D8CE0' },
  { id: 'regRed', label: '登记红', bg: '#A60C0C' },
  { id: 'classicRed', label: '经典红', bg: '#F22A22' },
  { id: 'classicBlue', label: '经典蓝', bg: '#4E82D6' },
  { id: 'gradBlue', label: '蓝白渐变', bg: 'linear-gradient(180deg, #52A2F2 0%, #DCEEFF 100%)' },
  { id: 'more', label: '更多', bg: 'conic-gradient(#e8b5b5, #d5d0e8, #b5d5e8, #e8d5b5)' },
] as const;
