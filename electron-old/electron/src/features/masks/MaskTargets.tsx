import { Eye, Users, User } from 'lucide-react';
import { EDITOR_ALL_PEOPLE_SEMANTICS, EDITOR_OTHER_TARGETS, EDITOR_SINGLE_FACE_SEMANTICS } from '../../state/customMasks';
import type { MaskPanelProps } from './panelTypes';

export function OverlayToggle({ show, onToggle, compact }: {
  show: boolean;
  onToggle: (show: boolean) => void;
  compact?: boolean;
}) {
  return (
    <button
      type="button"
      aria-pressed={show}
      onClick={() => onToggle(!show)}
      title="切换红色蒙版范围显示 (快捷键 O)"
      className={`h-7 px-2.5 rounded-md text-[11px] border flex items-center gap-1.5 whitespace-nowrap shrink-0 transition ${
        show ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
          : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
      }`}
    >
      <Eye className="w-3.5 h-3.5" />
      <span>{compact ? (show ? '红膜开 (O)' : '显示红膜 (O)') : show ? '隐藏红膜 (O)' : '显示红膜 (O)'}</span>
    </button>
  );
}

type TargetProps = Pick<MaskPanelProps, 'customMaskUi' | 'onPreviewAiMaskOverlay' | 'onToggleMaskOverlay'>;

export function PeopleTargets({
  customMaskUi, aiSummary, aiBusy, hasPhoto, faceThumbnails, activeAiRecords,
  onRunAiAnalysis, onPreviewAiMaskOverlay, onSelectAiScope, onToggleMaskOverlay,
}: TargetProps & Pick<MaskPanelProps, 'aiSummary' | 'aiBusy' | 'hasPhoto' | 'faceThumbnails' | 'onRunAiAnalysis' | 'onSelectAiScope'> & {
  activeAiRecords: number[];
}) {
  const semanticOptions =
    customMaskUi.personSlot === 0 ? EDITOR_ALL_PEOPLE_SEMANTICS : EDITOR_SINGLE_FACE_SEMANTICS;
  const detectedCount = aiSummary ? Math.min(4, Math.max(0, aiSummary.facesCount)) : 1;
  const personButtons = [
    { slot: 0, label: '所有人', icon: <Users className="w-4 h-4" /> },
    ...Array.from({ length: detectedCount }, (_, idx) => ({
      slot: idx + 1,
      label: `人物 ${idx + 1}`,
      icon: <User className="w-4 h-4" />,
    })),
  ];
  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between gap-1">
        <span className="text-[10px] text-pm-text-3">
          {aiBusy
            ? 'AI 识别人物与部位中...'
            : aiSummary
              ? `AI 已识别 ${aiSummary.facesCount} 位人物 · 点击部位自动添加蒙版`
              : '点击主体或部位自动识别并添加蒙版'}
        </span>
        {hasPhoto && (
          <button
            type="button"
            disabled={aiBusy}
            onClick={onRunAiAnalysis}
            className="text-[10px] text-pm-gold hover:text-white disabled:opacity-40 shrink-0"
          >
            {aiBusy ? '识别中' : aiSummary ? '重识别' : 'AI识别'}
          </button>
        )}
      </div>

      <div className="flex items-center gap-1.5 overflow-x-auto pb-1">
        {personButtons.map((p) => {
          const active = customMaskUi.personSlot === p.slot;
          const thumb = p.slot > 0 ? faceThumbnails[p.slot] : undefined;
          const targetSem = p.slot !== 0 && customMaskUi.semanticId === 2 ? 0 : customMaskUi.semanticId;
          return (
            <button
              key={p.slot}
              type="button"
              onMouseEnter={() =>
                onPreviewAiMaskOverlay({ kind: 'ai', personSlot: p.slot, semanticId: targetSem })
              }
              onMouseLeave={() => onPreviewAiMaskOverlay(null)}
              onClick={() => onSelectAiScope(p.slot, targetSem)}
              className={`flex flex-col items-center gap-1 px-2 py-1.5 rounded-md border shrink-0 transition ${
                active
                  ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                  : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
              }`}
            >
              <div
                className={`w-7 h-7 rounded-full overflow-hidden flex items-center justify-center border ${
                  active ? 'border-pm-accent bg-pm-accent-soft' : 'border-pm-border-strong bg-pm-surface-2'
                }`}
              >
                {thumb ? (
                  <img src={thumb} alt={p.label} className="w-full h-full object-cover" />
                ) : (
                  p.icon
                )}
              </div>
              <span className="text-[10px] leading-none">{p.label}</span>
            </button>
          );
        })}
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-pm-text-2">选择部位（悬停预览 / 点击添加蒙版）</span>
          <OverlayToggle show={customMaskUi.overlay} onToggle={onToggleMaskOverlay} />
        </div>

        <div className="flex flex-wrap gap-1 pt-0.5">
          {semanticOptions.map((opt) => {
            const baseMask = customMaskUi.personSlot === 0 ? 1 : 2 + customMaskUi.personSlot;
            const optRecord = (baseMask - 1) * 17 + opt.semantic;
            const isAdded = activeAiRecords.includes(optRecord);
            const isSelected = customMaskUi.semanticId === opt.semantic;
            return (
              <button
                key={opt.semantic}
                type="button"
                onMouseEnter={() =>
                  onPreviewAiMaskOverlay({
                    kind: 'ai',
                    personSlot: customMaskUi.personSlot,
                    semanticId: opt.semantic,
                  })
                }
                onMouseLeave={() => onPreviewAiMaskOverlay(null)}
                onClick={() => onSelectAiScope(customMaskUi.personSlot, opt.semantic)}
                className={`px-2 py-0.5 rounded text-[10px] border flex items-center gap-1 transition ${
                  isSelected
                    ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                    : isAdded
                      ? 'border-pm-accent/45 bg-pm-surface-2 text-pm-text-1 hover:border-pm-accent'
                      : 'border-pm-border bg-pm-surface-1 text-pm-text-3 hover:text-pm-text-1'
                }`}
              >
                {isAdded && <span className="w-1.5 h-1.5 rounded-full bg-pm-accent shrink-0" />}
                <span>{opt.label}</span>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

export function RegionTargets({ customMaskUi, onPreviewAiMaskOverlay, onSelectOtherTarget, onToggleMaskOverlay }:
  TargetProps & Pick<MaskPanelProps, 'onSelectOtherTarget'>) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-[11px] text-pm-text-2">选择区域（点击自动添加蒙版）</span>
        <OverlayToggle show={customMaskUi.overlay} onToggle={onToggleMaskOverlay} />
      </div>
      <div className="grid grid-cols-2 gap-1.5">
        {EDITOR_OTHER_TARGETS.map((item) => (
          <button
            key={item.id}
            type="button"
            onMouseEnter={() => {
              if (item.id === 'bg') onPreviewAiMaskOverlay({ kind: 'bg' });
            }}
            onMouseLeave={() => {
              if (item.id === 'bg') onPreviewAiMaskOverlay(null);
            }}
            onClick={() => onSelectOtherTarget(item.id)}
            className={`py-2 px-2.5 rounded border text-xs text-left transition ${
              customMaskUi.otherTarget === item.id
                ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                : 'border-pm-border bg-pm-surface-1 text-pm-text-2 hover:text-pm-text-1'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>
    </div>
  );
}
