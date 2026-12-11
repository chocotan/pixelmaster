import fs from 'node:fs';
import Module from 'node:module';
import { afterEach, expect, it, vi } from 'vitest';

vi.mock('electron', () => ({ app: { isPackaged: false } }));
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllEnvs(); vi.resetModules(); });

it.each([true, false])('cancels owner work before close waits for the active request (owner API: %s)', async (hasOwnerApi) => {
  vi.stubEnv('PM_QA_NATIVE_ADDON', '');
  const events: string[] = [];
  let release!: (value: object) => void;
  const active = new Promise<object>((resolve) => { release = resolve; });
  const native = {
    cancel: () => { events.push('ui-cancel'); },
    resetCancellation: () => {},
    renderPreview: () => { events.push('render'); return active; },
    close: async () => { events.push('close'); return true; },
    ...(hasOwnerApi ? { cancelModelWork: () => { events.push('owner-cancel'); } } : {}),
  };
  const existsSync = fs.existsSync;
  vi.spyOn(fs, 'existsSync').mockImplementation((file) => String(file).endsWith('pm_napi.node') || existsSync(file));
  const loader = Module as unknown as { _load: (id: string, ...args: unknown[]) => unknown };
  const load = loader._load;
  vi.spyOn(loader, '_load').mockImplementation(function (id, ...args) {
    if (id.endsWith('pm_napi.node')) return { PixelMasterBridge: function () { return native; } };
    return load.call(loader, id, ...args);
  });
  const { ensureBridge } = await import('../../electron-src/nativeBridge');
  const { bridge } = ensureBridge();
  const rendering = bridge.renderPreview('{}', null, null, 2, 2, false, false);
  expect(events).toEqual(['render']);
  bridge.cancel();
  expect(events).toEqual(['render', 'ui-cancel']);
  const closing = bridge.close();
  expect(events).toEqual(['render', 'ui-cancel', ...(hasOwnerApi ? ['owner-cancel'] : []), 'ui-cancel']);
  release({});
  await rendering;
  await expect(closing).resolves.toBe(true);
  expect(events.at(-1)).toBe('close');
});
