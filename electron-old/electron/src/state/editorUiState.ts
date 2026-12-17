export type RoleCategory = 'female' | 'male' | 'child' | 'elderFemale' | 'elderMale' | 'single' | 'all';

export interface EditorUiState {
  // 人像角色与额外 UI 状态
  roleCategory: RoleCategory;
  roleLinked: boolean;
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
}

export function createDefaultEditorUiState(): EditorUiState {
  return {
    roleCategory: 'female',
    roleLinked: false,
    liquifyTool: 'push',
    liquifySize: 32,
    liquifyPressure: 65,
    liquifyRate: 60,
    liquifyPinEdges: false,
    liquifyShowMesh: false,
    liquifyShowMask: true,
    repairMode: 'spot',
    repairBlendMode: 'normal',
    repairSize: 16,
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
  };
}
