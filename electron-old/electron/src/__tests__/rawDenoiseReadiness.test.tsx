import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { AdjustDetailAndEffects } from '../components/inspector/AdjustDetailAndEffects';
import type { AdjustParams, LoadedPhotoInfo } from '../types/editor';

function rawSlider(meta: Partial<LoadedPhotoInfo>) {
  const html = renderToStaticMarkup(
    <AdjustDetailAndEffects params={{ aiDenoiseAmount: 0, sharpen: 0, sharpenRadius: 1,
      sharpenDetail: 25, sharpenMasking: 0, texture: 0, colorNoise: 25, noiseReduction: 0 } as AdjustParams}
      activeMeta={{ isRaw: true, asShotWb: [5500, 0], ...meta } as LoadedPhotoInfo}
      open={{ detail: true }} toggle={() => {}} onParamsChange={() => {}} />,
  );
  return html.slice(html.indexOf('AI 原生降噪'));
}

describe('RAW native identity readiness', () => {
  it('keeps a RAW white-balance source disabled without verified runtime identity', () => {
    expect(rawSlider({})).toMatch(/<input[^>]*type="range"[^>]*disabled=""/);
  });
  it('shows the exact unavailable reason and prevents input', () => {
    const slider = rawSlider({ rawDenoiseReady: false, rawDenoiseUnavailableReason: 'physical UUID differs' });
    expect(slider).toContain('title="physical UUID differs"');
    expect(slider).toMatch(/<input[^>]*type="range"[^>]*disabled=""/);
  });
  it('enables RAW input only with explicit backend readiness', () => {
    const slider = rawSlider({ rawDenoiseReady: true });
    const range = slider.match(/<input[^>]*type="range"[^>]*>/)?.[0];
    expect(range).toBeDefined();
    expect(range).not.toContain('disabled');
  });
});
