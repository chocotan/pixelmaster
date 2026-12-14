import { Brush, Circle, Pipette, Sliders, Sparkles, SquareSplitHorizontal } from 'lucide-react';
import { ResetSlider } from '../../components/ResetSlider';
import {
  EDITOR_ALL_PEOPLE_SEMANTICS, linearRgbToCss, type CustomMaskToolKind, type CustomMaskComponent,
} from '../../state/customMasks';
import type { MaskPanelProps } from './panelTypes';

const TOOL_ITEMS: Array<{ id: CustomMaskToolKind; label: string; icon: React.ReactNode }> = [
  { id: 'brush', label: '画笔', icon: <Brush className="w-3 h-3" /> },
  { id: 'linear', label: '线性', icon: <SquareSplitHorizontal className="w-3 h-3" /> },
  { id: 'radial', label: '径向', icon: <Circle className="w-3 h-3" /> },
  { id: 'luminance-range', label: '亮度', icon: <Sliders className="w-3 h-3" /> },
  { id: 'color-range', label: '颜色', icon: <Pipette className="w-3 h-3" /> },
  { id: 'semantic', label: 'AI语义', icon: <Sparkles className="w-3 h-3" /> },
];

export function ToolPicker({ selected, onSelect, disabled }: {
  selected?: CustomMaskToolKind;
  onSelect: (tool: CustomMaskToolKind) => void;
  disabled?: boolean;
}) {
  return (
    <div className="grid grid-cols-3 gap-1 w-full">
      {TOOL_ITEMS.map(({ id, label, icon }) => (
        <button
          key={id}
          type="button"
          disabled={disabled}
          aria-pressed={selected === undefined ? undefined : selected === id}
          onClick={() => onSelect(selected === id ? 'none' : id)}
          className={`rounded text-[10px] border flex items-center justify-center gap-1 transition ${
            selected === undefined
              ? 'py-1.5 px-1 bg-pm-surface-2 hover:bg-pm-surface-3 disabled:opacity-40 border-pm-border text-pm-text-2 hover:text-pm-text-1'
              : selected === id
                ? 'py-1 border-pm-accent bg-pm-accent text-white font-medium'
                : 'py-1 border-pm-border bg-pm-surface-2 text-pm-text-2 hover:text-pm-text-1'
          }`}
        >
          {icon}
          <span>{label}</span>
        </button>
      ))}
    </div>
  );
}

function ColorSample({ components, pickedRgb }: {
  components: CustomMaskComponent[];
  pickedRgb?: [number, number, number] | null;
}) {
  const latest = [...components].reverse().find((c) => c.geometry.kind === 'color-range')?.geometry;
  const swatchRgb = pickedRgb ?? (latest?.kind === 'color-range' ? latest.rgb : null);
  if (!swatchRgb) return null;
  return (
    <div className="flex items-center justify-between text-[10px] text-pm-text-2 px-1 py-0.5 rounded bg-pm-surface-2 border border-pm-border">
      <span>已取样目标色</span>
      <div className="flex items-center gap-1.5">
        <span
          className="inline-block w-5 h-3.5 rounded border border-white/40"
          style={{ backgroundColor: linearRgbToCss(swatchRgb) }}
        />
        <span className="tabular-nums text-[9px] text-pm-text-muted">
          {swatchRgb.map((c) => c.toFixed(2)).join(', ')}
        </span>
      </div>
    </div>
  );
}

export interface SemanticSelection {
  person: number;
  part: number;
  setPerson: (value: number) => void;
  setPart: (value: number) => void;
}

type ToolProps = Pick<MaskPanelProps, 'customMaskUi' | 'onUpdateCustomMaskUi' | 'onCommitDirectGeometry'> & {
  selectedSlot: number;
  semantic: SemanticSelection;
};

export function MaskTools({ customMaskUi, selectedSlot, semantic, onUpdateCustomMaskUi, onCommitDirectGeometry }: ToolProps) {
  const { armedTool, feather, density, brushRadius, colorTolerance, pickedRgb } = customMaskUi;
  const draw = armedTool === 'brush' || armedTool === 'linear' || armedTool === 'radial';
  const range = armedTool === 'luminance-range' || armedTool === 'color-range';
  return (
    <>
      <div className="grid grid-cols-3 gap-1 pt-0.5">
        {(
          [
            { op: 'add', label: '+ 添加' },
            { op: 'subtract', label: '- 减去' },
            { op: 'intersect', label: '∩ 交集' },
          ] as const
        ).map((item) => (
          <button
            key={item.op}
            type="button"
            onClick={() => onUpdateCustomMaskUi((p) => ({ ...p, operation: item.op }), false)}
            className={`py-1 rounded text-[10px] border transition ${
              customMaskUi.operation === item.op
                ? 'border-pm-accent bg-pm-accent-soft text-pm-accent font-medium'
                : 'border-pm-border bg-pm-surface-2 text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>
      <ToolPicker
        selected={armedTool}
        onSelect={(tool) =>
          onUpdateCustomMaskUi(
            (p) => ({ ...p, armedTool: tool, overlay: tool !== 'none' ? true : p.overlay }),
            false,
            false,
          )
        }
      />
      {(draw || range) && (
        <div className={`pt-1 border-t border-pm-border ${draw ? 'space-y-0.5' : 'space-y-1'}`}>
          {armedTool === 'brush' && (
            <ResetSlider
              label="画笔大小" value={Math.round(brushRadius * 1000)} min={5} max={150} step={1} defaultValue={40}
              onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, brushRadius: v / 1000 }), false, false)}
            />
          )}
          {armedTool === 'luminance-range' && (
            <>
              <ResetSlider
                label="亮度下限"
                value={Math.round(customMaskUi.lumLower * 100)}
                min={0}
                max={100}
                step={1}
                defaultValue={0}
                unit="%"
                onChange={(v) =>
                  onUpdateCustomMaskUi((p) => ({
                    ...p,
                    lumLower: Math.min(p.lumUpper, v / 100),
                  }), false, false)
                }
              />
              <ResetSlider
                label="亮度上限"
                value={Math.round(customMaskUi.lumUpper * 100)}
                min={0}
                max={100}
                step={1}
                defaultValue={35}
                unit="%"
                onChange={(v) =>
                  onUpdateCustomMaskUi((p) => ({
                    ...p,
                    lumUpper: Math.max(p.lumLower, v / 100),
                  }), false, false)
                }
              />
            </>
          )}
          {armedTool === 'color-range' && (
            <>
              <ColorSample components={customMaskUi.document.slots[selectedSlot].components} pickedRgb={pickedRgb} />
              <ResetSlider
                label="颜色容差" value={Math.round(colorTolerance * 100)} min={1} max={100} step={1} defaultValue={25}
                onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, colorTolerance: v / 100 }), false, false)}
              />
            </>
          )}
          <ResetSlider
            label="羽化" value={Math.round(feather * 100)} min={0} max={100} step={1} defaultValue={50}
            onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, feather: v / 100 }), false, false)}
          />
          {draw && (
            <>
              <ResetSlider
                label="密度" value={Math.round(density * 100)} min={1} max={100} step={1} defaultValue={100}
                onChange={(v) => onUpdateCustomMaskUi((p) => ({ ...p, density: v / 100 }), false, false)}
              />
              <div className="text-[10px] text-pm-text-muted">
                {armedTool === 'brush' ? '在左侧照片画布上涂抹以添加画笔区域'
                  : armedTool === 'linear' ? '在左侧照片上按住拖拽绘制线性渐变'
                    : '在左侧照片上按住拖拽绘制椭圆径向蒙版'}
              </div>
            </>
          )}
          {armedTool === 'luminance-range' && (
            <>
              <div className="text-[10px] text-pm-accent">
                点击左侧照片吸取目标亮度范围，或滑块微调后添加
              </div>
              <button
                type="button"
                onClick={() =>
                  onCommitDirectGeometry(selectedSlot, {
                    kind: 'luminance-range',
                    lower: customMaskUi.lumLower,
                    upper: customMaskUi.lumUpper,
                    feather: customMaskUi.feather,
                    density: customMaskUi.density,
                  })
                }
                className="w-full py-1.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-[11px] font-medium"
              >
                添加到当前蒙版
              </button>
            </>
          )}
          {armedTool === 'color-range' && (
            <div className="text-[10px] text-pm-accent">点击左侧照片画布吸取线性目标颜色范围</div>
          )}
        </div>
      )}
      {customMaskUi.armedTool === 'semantic' && (
        <div className="pt-1 border-t border-pm-border space-y-1.5">
          <div className="grid grid-cols-2 gap-1.5">
            <select
              value={semantic.person}
              onChange={(e) => semantic.setPerson(Number.parseInt(e.target.value, 10))}
              className="h-7 bg-pm-surface-2 border border-pm-border rounded px-1.5 text-[11px] text-pm-text-1 outline-none"
            >
              <option value={0}>所有人</option>
              <option value={1}>背景</option>
              <option value={2}>人物 1</option>
              <option value={3}>人物 2</option>
              <option value={4}>人物 3</option>
              <option value={5}>人物 4</option>
            </select>
            <select
              value={semantic.person === 1 ? 11 : semantic.part}
              disabled={semantic.person === 1}
              onChange={(e) => semantic.setPart(Number.parseInt(e.target.value, 10))}
              title={semantic.person === 1 ? '背景选区默认覆盖整张背景区域' : undefined}
              className="h-7 bg-pm-surface-2 border border-pm-border rounded px-1.5 text-[11px] text-pm-text-1 outline-none disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {semantic.person === 1 ? (
                <option value={11}>整体背景</option>
              ) : (
                EDITOR_ALL_PEOPLE_SEMANTICS.map((s) => (
                  <option key={s.semantic} value={s.semantic}>
                    {s.label}
                  </option>
                ))
              )}
            </select>
          </div>
          <button
            type="button"
            onClick={() =>
              onCommitDirectGeometry(selectedSlot, {
                kind: 'semantic',
                mask: semantic.person,
                semantic: semantic.person === 1 ? 11 : semantic.part,
              })
            }
            className="w-full py-1.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-[11px] font-medium"
          >
            叠加 AI 语义组件
          </button>
        </div>
      )}
    </>
  );
}
