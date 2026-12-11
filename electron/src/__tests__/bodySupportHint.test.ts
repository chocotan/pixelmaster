import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { BodySupportHint } from '../components/inspector/BodySupportHint';
import type { BodyFeatureSupport } from '../types/editor';
import { PORTRAIT_SECTIONS_BOTTOM, collectSectionDefaults } from '../schema/portraitSchema';

function feature(patch: Partial<BodyFeatureSupport> = {}): BodyFeatureSupport {
  return { featureKey: 'slimWaist', status: 'notApplicable', applied: false,
    requestedValue: -41.5, reason: 'requires valid scene WholePerson bank', ...patch };
}
function hint(value?: BodyFeatureSupport) {
  return renderToStaticMarkup(React.createElement(BodySupportHint, { feature: value }));
}
describe('portrait body support feedback', () => {
  it('only shows an unavailable hint for a nonzero requested feature', () => {
    expect(hint()).toBe('');
    expect(hint(feature({ requestedValue: 0 }))).toBe('');
    expect(hint(feature({ status: 'inactive' }))).toBe('');
    expect(hint(feature({ status: 'applied', applied: true }))).toBe('');
    expect(hint(feature())).toContain('当前照片无法应用');
    expect(hint(feature())).toContain('role="status"');
  });
  it.each([
    ['no selected pose/new-model materials', '塑形分析结果'],
    ['exact selected scope has no real RGB feedback fields', '增强分析结果'],
    ['increment requires base approximately 100 and positive increment', 'AI 塑形'],
    ['waist disabled by requested pregnant protection', '孕肚保护'],
    ['head crown is cropped or has ambiguous ownership', '头顶被裁切'],
    ['face bbox edge strictly inside ankle-to-hip interval', '保护区域'],
    ['height original margins unavailable', '边缘空间不足'],
    ['long-leg bottom margin unavailable for positive extension', '边缘空间不足'],
    ['torso contour includes a limb protrusion', '手臂与躯干轮廓重叠'],
    ['torso silhouette is too close to an arm', '手臂与躯干轮廓重叠'],
    ['mask cross-section misses the anatomical axis', '与该部位的姿态位置对应'],
    ['no real reliable shoulder/hip/knee/ankle candidate', '人体姿态'],
    ['zero parent disables child offsets', '整体强度'],
    ['ONNX shape/hash error /home/user/private/model.onnx', '识别信息不足'],
  ])('provides a brief Chinese explanation for %s', (reason, expected) => {
    const html = hint(feature({ reason }));
    expect(html).toContain(expected);
    expect(html).not.toContain(reason);
    expect(html).not.toMatch(/ONNX|shape|hash|\/home\/|global_note|bilinear-rgb8/);
  });
  it('distinguishes visible neck contour from torso recognition and reports neutral leg combinations', () => {
    const neck = hint(feature({ featureKey: 'neckLen', reason: 'mask cross-section misses the anatomical axis' }));
    expect(neck).toContain('颈部轮廓不足以与头颈位置对应');
    expect(neck).not.toContain('未能可靠识别该部位的轮廓');
    const neutral = feature({ featureKey: 'longLegs', requestedValue: 50, status: 'inactive', reason: 'zero effective long-leg displacement' });
    expect(hint(neutral)).toContain('有效强度为 0');
    expect(hint({ ...neutral, requestedValue: 0 })).toBe('');
  });
  it('keeps all body controls including enhancement available for resetting their requested value', () => {
    const body = PORTRAIT_SECTIONS_BOTTOM.find((section) => section.id === 'body')!;
    const controls = body.subGroups.flatMap((group) => group.controls);
    const enhancement = controls.find((control) => control.key === 'bodySlimInc');
    expect(enhancement?.kind).toBe('slider');
    expect(enhancement?.defaultValue ?? 0).toBe(0);
    expect(collectSectionDefaults(body).filter(([key]) => key === 'bodySlimInc')).toEqual([['bodySlimInc', 0]]);
    const requested = feature(); hint(requested);
    expect(requested.requestedValue).toBe(-41.5);
  });
});
