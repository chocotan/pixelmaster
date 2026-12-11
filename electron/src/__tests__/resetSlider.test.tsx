import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LinkedPairSlider, ResetSlider } from '../components/ResetSlider';

function renderTrack(value: number, min: number, max: number, defaultValue: number) {
  return renderToStaticMarkup(
    <ResetSlider label="预设程度" value={value} min={min} max={max} step={1}
      defaultValue={defaultValue} onChange={() => {}} />,
  );
}

describe('ResetSlider track direction', () => {
  it.each([0, 50, 100])('fills a 0..100 amount from the left at %s, independently of reset=100', value => {
    const markup = renderTrack(value, 0, 100, 100);
    expect(markup).toContain(`style="left:0%;width:${value}%"`);
    expect(markup).toContain(`value="${value}"`);
    if (value !== 100) expect(markup).toContain('title="重置"');
  });

  it.each([
    [-50, 25, 25],
    [0, 50, 0],
    [50, 50, 25],
  ])('keeps a bipolar amount anchored at zero for %s', (value, left, width) => {
    expect(renderTrack(value, -100, 100, 0)).toContain(`style="left:${left}%;width:${width}%"`);
  });
});

describe('LinkedPairSlider shared props', () => {
  const props: React.ComponentProps<typeof ResetSlider> = {
    field: 'eyeBright', label: '亮眼', value: 50, min: 0, max: 100, step: 1,
    defaultValue: 0, onChange: () => {},
  };

  it.each([false, true])('renders the child-panel button with open=%s', subPanelOpen => {
    const markup = renderToStaticMarkup(
      <LinkedPairSlider {...props} hasSubPanel subPanelOpen={subPanelOpen}
        onToggleSubPanel={() => {}} />,
    );
    expect(markup).toMatch(new RegExp(`<button[^>]*title="${subPanelOpen ? '收起子项' : '展开子项'}"`));
    expect(markup).toContain(subPanelOpen ? 'lucide-chevron-down' : 'lucide-chevron-right');
  });

  it.each([false, true])('preserves disabled=%s and slider metadata', disabled => {
    const sharedProps = {
      ...props, disabled, badge: 'AI', hint: '亮眼提示', unit: '%',
      trackColors: ['#000000', '#ffffff'], isModified: false,
    };
    const markup = renderToStaticMarkup(<LinkedPairSlider {...sharedProps} />);
    expect(markup).toBe(renderToStaticMarkup(<ResetSlider {...sharedProps} />));
    expect(markup).toContain('data-feature-key="eyeBright"');
    expect(markup).toContain('data-feature-kind="slider"');
    expect(markup).toContain('data-feature-label="亮眼"');
    expect(markup).toContain('data-feature-default="0"');
    expect(markup).toContain('aria-label="亮眼"');
    expect(markup).toContain('title="亮眼提示"');
    expect(markup).toContain('>AI</span>');
    expect(markup).toContain('>50%</button>');
    expect(markup).toContain('linear-gradient(90deg, #000000, #ffffff)');
    expect(markup).not.toContain('title="重置"');
    const range = markup.match(/<input[^>]*type="range"[^>]*>/)?.[0];
    expect(range).toBeDefined();
    expect(range).toContain('value="50"');
    expect(range?.includes('disabled=""')).toBe(disabled);
  });
});
