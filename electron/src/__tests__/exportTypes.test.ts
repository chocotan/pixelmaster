import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { EXR_HDR_REQUIREMENT, hasActiveHdr, isExportFormat } from '../../electron-src/exportTypes';
import { BatchExportModal } from '../components/BatchExportModal';
vi.mock('electron', () => ({ app: { isPackaged: false } }));
import { resolveQaNativeAddon } from '../../electron-src/nativeBridge';

afterEach(() => vi.unstubAllGlobals());
function modal(prefs: unknown, hdr = false) {
  vi.stubGlobal('window', { localStorage: { getItem: () => JSON.stringify(prefs) } });
  return renderToStaticMarkup(React.createElement(BatchExportModal, {
    open: true, activePhotoPath: '/photos/a.jpg', photoCount: 2, selectedCount: 2,
    hdrReady: { current: hdr, selected: hdr, all: hdr }, exporting: false,
    progressText: '', tasks: [], onClose: () => {}, onExport: () => {},
  }));
}
describe('EXR export format UI contract', () => {
  it('keeps JPG default and reads existing or EXR preferences without changing quality', () => {
    expect(modal({})).toContain('<option value="jpg" selected="">');
    for (const format of ['jpg', 'png', 'tiff', 'exr']) {
      const html = modal({ format, quality: 83 });
      expect(html).toContain(`<option value="${format}" selected="">`);
      expect(html).toContain('83');
    }
    expect(modal({ format: 'future-format' })).toContain('<option value="jpg" selected="">');
    expect(isExportFormat('exr')).toBe(true); expect(isExportFormat('../exr')).toBe(false);
  });
  it('explains inactive HDR beside format and allows active HDR without editing recipe', () => {
    expect(modal({ format: 'exr' })).toContain(EXR_HDR_REQUIREMENT);
    expect(modal({ format: 'exr' })).toContain('aria-invalid="true"');
    expect(modal({ format: 'exr' }, true)).not.toContain(EXR_HDR_REQUIREMENT);
    expect(modal({ format: 'png' })).not.toContain(EXR_HDR_REQUIREMENT);
    for (const params of [{}, { hdrEnabled: false, hdrMaxEv: 3 }, { hdrEnabled: true, hdrMaxEv: -0.1 },
      { hdrEnabled: true, hdrMaxEv: 5.1 }, { hdrEnabled: true, hdrMaxEv: Number.NaN },
      { hdrEnabled: true, hdrMaxEv: Number.POSITIVE_INFINITY }]) expect(hasActiveHdr(params)).toBe(false);
    for (const hdrMaxEv of [0, 0.5, 3, 5]) expect(hasActiveHdr({ hdrEnabled: true, hdrMaxEv })).toBe(true);
  });
});
describe('development-only QA addon override', () => {
  it('leaves production resolution unchanged by default and fails closed for invalid or packaged overrides', () => {
    expect(resolveQaNativeAddon(undefined, false)).toBeNull();
    expect(resolveQaNativeAddon(undefined, true)).toBeNull();
    expect(() => resolveQaNativeAddon('/qa/pm.node', true)).toThrow('unpackaged');
    expect(() => resolveQaNativeAddon('pm.node', false)).toThrow('absolute');
    expect(() => resolveQaNativeAddon('/missing/pm.node', false)).toThrow();
    const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'pm-addon-'));
    try {
      const file = path.join(temp, 'qa.node'); fs.writeFileSync(file, 'test path resolution only');
      expect(resolveQaNativeAddon(file, false)).toBe(fs.realpathSync(file));
    } finally { fs.rmSync(temp, { recursive: true, force: true }); }
  });
});
