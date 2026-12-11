import React from 'react';
import { Paintbrush } from 'lucide-react';
import type { AdjustParams } from '../../types/editor';
import type { EditorHistoryState } from '../../state/history';
import type { EditorUiState } from '../../state/editorUiState';
import { ResetSlider } from '../ResetSlider';
import { ClearSectionIcon } from './InspectorCommon';

// ======================== 衣服调整 Tab ========================
export const ClothesTab: React.FC<{
  params: AdjustParams;
  onParamsChange: (next: AdjustParams, commit: boolean, field?: string) => void;
}> = ({ params, onParamsChange }) => (
  <div data-acceptance-tab="clothes" className="p-3 space-y-2.5">
    <div className="flex items-center justify-between pb-1">
      <h2 className="text-xs font-semibold text-pm-text-1">衣服调整</h2>
      <ClearSectionIcon
        onClick={() =>
          onParamsChange(
            {
              ...params,
              retouchClothesDetail: 0,
              retouchClothesCoarse: 0,
              retouchClothesTopCoarse: 0,
              retouchClothesTopDetail: 0,
              retouchClothesBottomCoarse: 0,
              retouchClothesBottomDetail: 0,
            },
            true,
            'clothes',
          )
        }
      />
    </div>
    <div className="space-y-1.5">
      <div className="text-[10px] font-medium text-pm-text-3">整体衣物</div>
      <ResetSlider
        label="祛细褶皱"
        isAi
        field="retouchClothesDetail"
        value={params.retouchClothesDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesDetail: v }, c, 'retouchClothesDetail')
        }
      />
      <ResetSlider
        label="祛粗褶皱"
        isAi
        field="retouchClothesCoarse"
        value={params.retouchClothesCoarse}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesCoarse: v }, c, 'retouchClothesCoarse')
        }
      />
    </div>
    <div className="space-y-1.5 pt-1 border-t border-pm-border">
      <div className="text-[10px] font-medium text-pm-text-3">上衣独立去皱</div>
      <ResetSlider
        label="上衣祛细褶皱"
        isAi
        field="retouchClothesTopDetail"
        value={params.retouchClothesTopDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesTopDetail: v }, c, 'retouchClothesTopDetail')
        }
      />
      <ResetSlider
        label="上衣祛粗褶皱"
        isAi
        field="retouchClothesTopCoarse"
        value={params.retouchClothesTopCoarse}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange({ ...params, retouchClothesTopCoarse: v }, c, 'retouchClothesTopCoarse')
        }
      />
    </div>
    <div className="space-y-1.5 pt-1 border-t border-pm-border">
      <div className="text-[10px] font-medium text-pm-text-3">下装独立去皱</div>
      <ResetSlider
        label="下装祛细褶皱"
        isAi
        field="retouchClothesBottomDetail"
        value={params.retouchClothesBottomDetail}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange(
            { ...params, retouchClothesBottomDetail: v },
            c,
            'retouchClothesBottomDetail',
          )
        }
      />
      <ResetSlider
        label="下装祛粗褶皱"
        isAi
        field="retouchClothesBottomCoarse"
        value={params.retouchClothesBottomCoarse}
        min={0}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, c) =>
          onParamsChange(
            { ...params, retouchClothesBottomCoarse: v },
            c,
            'retouchClothesBottomCoarse',
          )
        }
      />
    </div>
  </div>
);

// ======================== 背景 Tab ========================
export const BackgroundTab: React.FC<{
  editorUi: EditorUiState;
  onUpdateEditorUi: (patch: Partial<EditorUiState>) => void;
  onOpenBgBrush: () => void;
}> = ({ onOpenBgBrush }) => (
  <div className="flex flex-col">
    <div className="px-3 py-2.5 border-b border-pm-border flex items-center justify-between">
      <h2 className="text-xs font-semibold text-pm-text-1">背景</h2>
    </div>

    <div className="p-3 space-y-3">
      <div className="space-y-1.5">
        <div className="text-[11px] font-medium text-pm-text-1">背景修补工具</div>
        <button
          type="button"
          onClick={onOpenBgBrush}
          className="w-full h-8 px-3 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-xs text-pm-text-1 flex items-center justify-between transition"
        >
          <span className="flex items-center gap-2">
            <Paintbrush className="w-3.5 h-3.5 text-pm-text-1" />
            <span>背景修复笔</span>
          </span>
          <span className="text-pm-text-3">›</span>
        </button>
        <p className="text-[10px] leading-relaxed text-pm-text-muted">
          使用手动修复/仿制画笔擦除背景杂物、背景纸接缝与脚印；如需自动去除背景杂物或路人，请前往「AI 创意」面板。
        </p>
      </div>

      <div className="rounded-lg border border-pm-border bg-pm-surface-1 p-2.5 space-y-1.5">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-medium text-pm-text-2">更多背景功能</span>
          <span className="px-1.5 py-0.5 rounded bg-pm-surface-3 border border-pm-border text-[9px] text-pm-text-3">
            规划中
          </span>
        </div>
        <p className="text-[10px] leading-relaxed text-pm-text-muted">
          纯色背景祛穿帮/祛瑕疵/平滑、证件照换背景、AI 换天空暂未接入渲染引擎，将在后续版本上线。
        </p>
      </div>
    </div>
  </div>
);

// ======================== 历史记录 Tab ========================
export const HistoryTab: React.FC<{
  history?: EditorHistoryState;
  onJumpHistory: (cursor: number) => void;
}> = ({ history, onJumpHistory }) => {
  const steps = history?.steps ?? [];
  const cursor = history?.cursor ?? 0;

  return (
    <div className="flex flex-col h-full">
      <div className="px-3 py-2.5 border-b border-pm-border">
        <h2 className="text-xs font-semibold text-pm-text-1">历史记录</h2>
      </div>
      <div className="flex-1 overflow-y-auto p-2 space-y-0.5">
        {steps.length === 0 ? (
          <div className="px-2 py-2 text-xs text-pm-accent">原图</div>
        ) : (
          steps.map((step, idx) => {
            const active = idx === cursor;
            return (
              <button
                key={`${idx}-${step.label}`}
                type="button"
                onClick={() => onJumpHistory(idx)}
                className={`w-full px-2.5 py-1.5 rounded text-left text-xs flex items-center justify-between transition ${
                  active
                    ? 'bg-pm-surface-2 text-pm-accent font-medium'
                    : idx > cursor
                      ? 'text-pm-text-muted hover:bg-pm-surface-3'
                      : 'text-pm-text-2 hover:bg-pm-surface-3'
                }`}
              >
                <span className="truncate">{idx === 0 ? '原图' : step.label}</span>
                {idx > 0 && <span className="text-[10px] text-pm-text-muted font-mono">#{idx}</span>}
              </button>
            );
          })
        )}
      </div>
    </div>
  );
};
