import React, { useState } from 'react';
import type { AdjustParams } from '../types/editor';
import { HSL_SECTORS } from '../schema/controls';
import { ResetSlider } from './ResetSlider';

interface HslGridProps {
  params: AdjustParams;
  onChange: (next: AdjustParams, commit: boolean) => void;
}

export const HslGrid: React.FC<HslGridProps> = ({ params, onChange }) => {
  const [sector, setSector] = useState(0);
  const current = params.hsl[sector] ?? [0, 0, 0];

  const update = (compIdx: 0 | 1 | 2, val: number, commit: boolean) => {
    const nextHsl = params.hsl.map((row, i) =>
      i === sector ? row.map((v, c) => (c === compIdx ? val : v)) : row,
    );
    onChange({ ...params, hsl: nextHsl }, commit);
  };

  return (
    <div className="bg-[#141418] border border-[#2A2A34] rounded-lg p-2.5">
      <div className="grid grid-cols-8 gap-1 mb-2.5">
        {HSL_SECTORS.map((s) => {
          const active = sector === s.id;
          const modified = (params.hsl[s.id] ?? [0, 0, 0]).some((v) => Math.abs(v) > 0.1);
          return (
            <button
              key={s.id}
              type="button"
              onClick={() => setSector(s.id)}
              title={s.label}
              className={`h-6 rounded flex flex-col items-center justify-center border text-[10px] transition ${
                active
                  ? 'border-[#FFDD4C] bg-[#252530]'
                  : 'border-[#2A2A34] bg-[#18181E] hover:border-[#424252]'
              }`}
            >
              <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: s.color }} />
              {modified && <span className="w-1 h-0.5 rounded bg-[#FFDD4C] mt-0.5" />}
            </button>
          );
        })}
      </div>
      <ResetSlider
        label={`${HSL_SECTORS[sector].label} · 色相`}
        value={current[0] ?? 0}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, commit) => update(0, v, commit)}
      />
      <ResetSlider
        label={`${HSL_SECTORS[sector].label} · 饱和度`}
        value={current[1] ?? 0}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, commit) => update(1, v, commit)}
      />
      <ResetSlider
        label={`${HSL_SECTORS[sector].label} · 明亮度`}
        value={current[2] ?? 0}
        min={-100}
        max={100}
        step={1}
        defaultValue={0}
        onChange={(v, commit) => update(2, v, commit)}
      />
    </div>
  );
};
