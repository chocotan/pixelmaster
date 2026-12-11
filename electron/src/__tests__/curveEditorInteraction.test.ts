import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ReactElement, SVGProps } from 'react';
import type { CurveBank } from '../types/editor';

// Exercise mouse handlers without a browser, following the adapter tests' hook stubs.
const hooks = vi.hoisted(() => ({ states: [] as unknown[], cursor: 0 }));
vi.mock('react', async (original) => ({
  ...await original<typeof import('react')>(),
  useId: () => 'curve-test',
  useMemo: <T,>(create: () => T) => create(),
  useRef: () => ({ current: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 255, height: 255 }) } }),
  useState: <T,>(initial: T) => {
    const idx = hooks.cursor++;
    if (!(idx in hooks.states)) hooks.states[idx] = initial;
    return [hooks.states[idx] as T, (next: T) => { hooks.states[idx] = next; }];
  },
}));

import { CurveEditor } from '../components/CurveEditor';

afterEach(() => { hooks.states = []; hooks.cursor = 0; });

describe('CurveEditor endpoint mouse drags', () => {
  it.each([0, 1, 2, 3])('moves and commits the white point for channel %i', (channel) => {
    let curves: CurveBank = [[[0, 0], [1, 1]], [[0, 0], [1, 1]], [[0, 0], [1, 1]], [[0, 0], [1, 1]]];
    const original = curves;
    const onChange = vi.fn((next: CurveBank) => { curves = next; });
    const render = () => {
      hooks.cursor = 0;
      const root = CurveEditor({ curves, onChange, tab: channel }) as ReactElement<{ children: ReactElement[] }>;
      const plot = root.props.children[1] as ReactElement<{ children: ReactElement[] }>;
      return plot.props.children[0].props as SVGProps<SVGSVGElement>;
    };
    const mouse = (clientX: number, clientY: number) => ({ clientX, clientY, button: 0, detail: 1 }) as Parameters<NonNullable<SVGProps<SVGSVGElement>['onMouseDown']>>[0];
    render().onMouseDown!(mouse(255, 0));
    render().onMouseMove!(mouse(192, 0));
    expect(curves[channel]).toEqual([[0, 0], [192 / 255, 1]]);
    expect(onChange).toHaveBeenLastCalledWith(curves, false);
    render().onMouseUp!(mouse(192, 0));
    expect(onChange).toHaveBeenLastCalledWith(curves, true);
    original.forEach((points, idx) => {
      if (idx !== channel) expect(curves[idx]).toBe(points);
    });
  });
});
