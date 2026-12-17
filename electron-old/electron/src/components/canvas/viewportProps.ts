import type { RenderVersion } from '../../../shared/renderProtocol';
import type { PersistMaskOptions } from '../../hooks/useLocalMasks';
import type { LiquifyAction } from '../../hooks/useManualTools';
import type { LiquifyDabPayload, RepairStrokePayload } from '../../services/nativeClient';
import type { CustomMaskComponent, CustomMaskGeometry, CustomMaskOperation, CustomMaskUiState } from '../../state/customMasks';
import type { AiCreativeRuntimeState, CanvasToolMode, CropSettings, RenderFrame } from '../../types/editor';
import type { AtomicPresenter, PresentationView } from '../../viewport/AtomicPresenter';
import type { PixelSize } from '../../viewport/viewMath';
import type { LiveGpuWarpGrid } from './webglRenderer';

export interface CanvasViewportProps {
  presenter: AtomicPresenter;
  afterFrame: RenderFrame | null;
  targetVersion?: RenderVersion;
  compareMode: PresentationView['compareMode'];
  crop: CropSettings;
  photoExtent?: PixelSize | null;
  sourceDimensions?: PixelSize | null;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onCycleCompare: (mode: PresentationView['compareMode']) => void;
  onZoomFit: () => void;
  onViewportSize?: (size: PixelSize) => void;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onConfirmComposition?: () => void;
  onPointColorPick: (nx: number, ny: number) => void;

  onOpenAiCreativeTab?: () => void;
  aiCreativeState?: AiCreativeRuntimeState;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
  onAiBrushStroke?: (points: Array<[number, number]>, add: boolean) => void;
  onAiEraseBackStroke?: (points: Array<[number, number]>, restore: boolean) => void;
  onAiInvertMask?: () => void;
  onAiClearTargetMask?: () => void;
  onAiPasserbyToggle?: (id: number) => void;

  onLiquifyStrokeBegin: () => void;
  onLiquifyDabs: (dabs: LiquifyDabPayload[], interactive: boolean) => void;
  onLiquifyAction: (action: LiquifyAction, arg?: boolean | number) => void;
  onRepairStroke: (stroke: RepairStrokePayload) => void;
  onRepairAction: (action: 'undo' | 'redo' | 'clear') => void;
  pendingRepairStroke?: RepairStrokePayload | null;
  liquifyDeltaGrid?: LiveGpuWarpGrid | null;

  onCommitMaskGeometries: (geometries: CustomMaskGeometry[], operationOverride?: CustomMaskOperation) => void;
  onUpdateCustomComponent: (
    slotIdx: number,
    compIdx: number,
    updater: (comp: CustomMaskComponent) => CustomMaskComponent,
    commit?: boolean,
  ) => void;
  onUpdateCustomMaskUi: (
    updater: (prev: CustomMaskUiState) => CustomMaskUiState,
    applyToEngine?: boolean,
    persistOpts?: PersistMaskOptions,
  ) => void;
  onDeleteCustomComponent: (slotIdx: number, compIdx: number) => void;
  onToggleMaskOverlay: (show: boolean) => void;
  onMaskColorPick: (nx: number, ny: number) => void;

  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
}
