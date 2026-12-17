import type { ComponentProps } from 'react';
import type { LocalMaskAdjustPanel } from '../../components/inspector/LocalMaskAdjustPanel';
import type { LocalMaskLayersView } from '../../components/inspector/LocalMaskLayersView';
import type { AiAnalysisSummary } from '../../types/editor';
import type { CustomMaskComponent, CustomMaskGeometry, CustomMaskToolKind } from '../../state/customMasks';

type LayerProps = ComponentProps<typeof LocalMaskLayersView>;
type AdjustmentProps = ComponentProps<typeof LocalMaskAdjustPanel>;
export type ActiveMasks = Pick<LayerProps, 'activeAiRecords' | 'activeCustomSlots'>;

export interface MaskPanelProps extends Omit<LayerProps, keyof ActiveMasks | 'record' | 'selectedSlot' | 'onResetRecord' | 'onToggleOverlay' | 'onBackToFull'>,
  Pick<AdjustmentProps, 'params' | 'localCurves' | 'originalHist' | 'onLocalFieldChange' | 'onLocalFieldsReset' | 'onLocalHslChange'> {
  aiSummary: AiAnalysisSummary | null;
  aiBusy: boolean;
  faceThumbnails: Record<number, string>;
  hasPhoto: boolean;
  onRunAiAnalysis: () => void;
  onToggleMaskOverlay: LayerProps['onToggleOverlay'];
  onResetLocalRecord: LayerProps['onResetRecord'];
  onLocalCurveRecordChange: AdjustmentProps['onLocalCurveChange'];
  onCreateCustomSlot: (initialTool: CustomMaskToolKind) => void;
  onUpdateCustomComponent: (
    slot: number,
    compIdx: number,
    updater: (comp: CustomMaskComponent) => CustomMaskComponent,
    commit?: boolean,
  ) => void;
  onDeleteCustomComponent: (slot: number, compIdx: number) => void;
  onCommitDirectGeometry: (slot: number, geometry: CustomMaskGeometry) => void;
}
