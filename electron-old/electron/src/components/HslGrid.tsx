import React, { useState } from 'react';
import type { AdjustParams } from '../types/editor';
import { HSL_SECTORS } from '../schema/controls';
import { ResetSlider } from './ResetSlider';

interface HslGridProps {
  params?: AdjustParams;
  hslRows?: number[][];
  onChange?: (next: AdjustParams, commit: boolean) => void;
  onHslChange?: (nextRows: number[][], commit: boolean) => void;
}

const CHANNEL_TRACKS: Record<number, { hue: string[]; sat: string[]; lum: string[] }> = {
  0: {
    hue: ['#D94DF0', '#E05A5A', '#E88B44'],
    sat: ['#68686E', '#E05A5A'],
    lum: ['#2A1818', '#964040', '#F0B8B8'],
  },
  1: {
    hue: ['#E05A5A', '#E88B44', '#E3C94B'],
    sat: ['#68686E', '#E88B44'],
    lum: ['#2B1E14', '#A2622E', '#F5CAA0'],
  },
  2: {
    hue: ['#E88B44', '#E3C94B', '#72C258'],
    sat: ['#68686E', '#E3C94B'],
    lum: ['#292512', '#9D8C2E', '#F4EA9C'],
  },
  3: {
    hue: ['#C6C948', '#61BD68', '#45B5AA'],
    sat: ['#68686E', '#61BD68'],
    lum: ['#152818', '#3F8645', '#A9E6AF'],
  },
  4: {
    hue: ['#61BD68', '#45B5AA', '#4D8FE3'],
    sat: ['#68686E', '#45B5AA'],
    lum: ['#122625', '#32857D', '#A3EAE3'],
  },
  5: {
    hue: ['#45B5AA', '#4D8FE3', '#7E64E0'],
    sat: ['#68686E', '#4D8FE3'],
    lum: ['#131F30', '#3767A6', '#A7CCFA'],
  },
  6: {
    hue: ['#4D8FE3', '#8C62D6', '#D45B9E'],
    sat: ['#68686E', '#8C62D6'],
    lum: ['#1E162D', '#66469E', '#CAB2F4'],
  },
  7: {
    hue: ['#8C62D6', '#D45B9E', '#E05A5A'],
    sat: ['#68686E', '#D45B9E'],
    lum: ['#2B1522', '#9A3F71', '#F2AFD3'],
  },
};

const COMP_TABS = [
  { idx: 0 as const, label: '色相' },
  { idx: 1 as const, label: '饱和度' },
  { idx: 2 as const, label: '明亮度' },
];

export const HslGrid: React.FC<HslGridProps> = ({ params, hslRows, onChange, onHslChange }) => {
  const [compIdx, setCompIdx] = useState<0 | 1 | 2>(0);
  const rows = hslRows ?? params?.hsl ?? Array.from({ length: 8 }, () => [0, 0, 0]);

  const updateSector = (sectorId: number, val: number, commit: boolean) => {
    const nextHsl = Array.from({ length: 8 }, (_, i) => {
      const row = rows[i] ?? [0, 0, 0];
      return i === sectorId ? row.map((v, c) => (c === compIdx ? val : v)) : [...row];
    });
    if (onHslChange) {
      onHslChange(nextHsl, commit);
    } else if (params && onChange) {
      onChange({ ...params, hsl: nextHsl }, commit);
    }
  };

  return (
    <div data-feature-parent="hsl" className="space-y-1.5">
      <div className="grid grid-cols-3 gap-1 bg-pm-stage p-0.5 rounded border border-pm-border">
        {COMP_TABS.map((t) => {
          const active = compIdx === t.idx;
          return (
            <button
              key={t.idx}
              type="button"
              data-acceptance-hsl-axis={t.idx}
              aria-pressed={active}
              onClick={() => setCompIdx(t.idx)}
              className={`py-1 rounded text-[11px] transition ${
                active
                  ? 'bg-pm-hover text-white font-medium border border-pm-border-strong'
                  : 'text-pm-text-3 hover:text-pm-text-1 border border-transparent'
              }`}
            >
              {t.label}
            </button>
          );
        })}
      </div>

      <div className="space-y-0.5">
        {HSL_SECTORS.map((s) => {
          const row = rows[s.id] ?? [0, 0, 0];
          const val = row[compIdx] ?? 0;
          const track = CHANNEL_TRACKS[s.id];
          const trackColors = compIdx === 0 ? track.hue : compIdx === 1 ? track.sat : track.lum;
          return (
            <ResetSlider
              key={s.id}
              field={`hsl.${s.id}.${compIdx}`}
              label={`${s.label}色`}
              value={val}
              min={-100}
              max={100}
              step={1}
              defaultValue={0}
              trackColors={trackColors}
              onChange={(v, commit) => updateSector(s.id, v, commit)}
            />
          );
        })}
      </div>
    </div>
  );
};
