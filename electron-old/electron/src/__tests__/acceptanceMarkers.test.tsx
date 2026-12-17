import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { CurveEditor } from '../components/CurveEditor';
import { HslGrid } from '../components/HslGrid';
import { EditorSwitch, ResetSlider } from '../components/ResetSlider';
import { ClothesTab } from '../components/inspector/ClothesAndBgTabs';
import { AccordionSection } from '../components/inspector/InspectorCommon';
import { defaultCurves } from '../schema/controls';
import type { AdjustParams } from '../types/editor';

describe('acceptance identities in actual rendered markup', () => {
  it('keeps duplicate display labels distinct by native field', () => {
    const markup = renderToStaticMarkup(<>
      <ResetSlider field="faceHlHigh" label="高频" min={0} max={100} step={1} value={55} defaultValue={55} onChange={() => {}} />
      <ResetSlider field="bodyHlHigh" label="高频" min={0} max={100} step={1} value={55} defaultValue={55} onChange={() => {}} />
      <EditorSwitch field="retouchHuxuProtect" label="胡型保护" checked onChange={() => {}} />
    </>);
    expect(markup).toContain('data-feature-key="faceHlHigh"');
    expect(markup).toContain('data-feature-key="bodyHlHigh"');
    expect(markup).toContain('data-feature-default="55"');
    expect(markup).toContain('data-feature-key="retouchHuxuProtect"');
    expect(markup).toContain('aria-checked="true"');
  });

  it('exposes real conditional sections and HSL axis/sector identity', () => {
    const markup = renderToStaticMarkup(<AccordionSection title="HSL" open onToggle={() => {}}>
      <HslGrid hslRows={Array.from({ length: 8 }, () => [0, 0, 0])} onHslChange={() => {}} />
    </AccordionSection>);
    expect(markup).toContain('data-acceptance-section="HSL" data-acceptance-open="true"');
    expect(markup).toContain('data-acceptance-hsl-axis="2"');
    expect(markup).toContain('data-feature-parent="hsl"');
    expect(markup).toContain('data-feature-key="hsl.7.0"');
    const closed = renderToStaticMarkup(<AccordionSection title="HSL" open={false} onToggle={() => {}}><span>child</span></AccordionSection>);
    expect(closed).toContain('data-acceptance-open="false"');
    expect(closed).not.toContain('child');
  });

  it.each([0, 1, 2, 3])('exposes curve channel %s and its actual point coordinates', (tab) => {
    const markup = renderToStaticMarkup(<CurveEditor curves={defaultCurves()} tab={tab} onChange={() => {}} />);
    expect(markup).toContain(`data-feature-key="curves.${tab}"`);
    expect(markup).toContain('data-feature-parent="curves"');
    expect(markup).toContain('data-curve-points="[[0,0],[1,1]]"');
  });

  it('renders all six clothes feature keys inside the correct inspector tab', () => {
    const params = { retouchClothesDetail: 0, retouchClothesCoarse: 0, retouchClothesTopDetail: 0,
      retouchClothesTopCoarse: 0, retouchClothesBottomDetail: 0, retouchClothesBottomCoarse: 0 } as AdjustParams;
    const markup = renderToStaticMarkup(<ClothesTab params={params} onParamsChange={() => {}} />);
    expect(markup).toContain('data-acceptance-tab="clothes"');
    expect((markup.match(/data-feature-key=/g) ?? []).length).toBe(6);
    expect(markup).toContain('data-feature-key="retouchClothesBottomCoarse"');
  });
});
