import fs from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { TraceOperation } from '../../electron-src/controllers/ControllerPorts';

const mocks = vi.hoisted(() => ({
  handle: vi.fn(), on: vi.fn(), acquire: vi.fn(),
  bridge: Object.fromEntries(['probeBackend', 'loadPhoto', 'analyzeCurrentPhoto', 'computeWarpGrid', 'readThumbnailCached',
    'setDcpProfile', 'getLocalOverlay', 'applyCustomMasks', 'applyRemoveOperation', 'liquifyCommand',
    'liquifyFreezeOverlay', 'liquifyWarpGrid', 'repairCommand', 'aiRemoveCommand',
    'autoStraighten', 'autoPerspective', 'pickPointColor'].map((name) => [name, vi.fn()])),
  addon: Object.fromEntries(['defaultAdjustParamsJson', 'listDcpProfiles', 'listDcpProfileDirs', 'addDcpProfileDir',
    'removeDcpProfileDir', 'importDcpProfileFiles', 'listProjectsSummary', 'createProjectFile', 'loadProjectJson',
    'saveProjectJson', 'appendPhotosToProject', 'renameProjectFile', 'deleteProjectFile', 'listPresetsAll',
    'savePresetFile', 'applyPresetFile', 'deletePresetFile'].map((name) => [name, vi.fn()])),
  logger: { info: vi.fn(), warn: vi.fn(), write: vi.fn(), setBackendSummary: vi.fn(),
    flushSync: vi.fn(), getLogsDir: vi.fn(), getCurrentLogFile: vi.fn(), exportBundleTo: vi.fn() },
  dialog: { showOpenDialog: vi.fn(), showSaveDialog: vi.fn() },
  shell: { openPath: vi.fn(), showItemInFolder: vi.fn() },
}));
vi.mock('electron', () => ({ ipcMain: { handle: mocks.handle, on: mocks.on }, dialog: mocks.dialog, shell: mocks.shell }));
vi.mock('../../electron-src/nativeBridge', () => ({
  ensureBridge: () => { mocks.acquire(); return { bridge: mocks.bridge, addon: mocks.addon }; },
  bufferToUint8Array: (b: Buffer) => new Uint8Array(b.buffer, b.byteOffset, b.byteLength),
}));
vi.mock('../../electron-src/exportQueue', () => ({ exportQueue: {} }));
vi.mock('../../electron-src/appLogger', () => ({
  appLogger: mocks.logger,
  traceOp: (async (_category, _action, run, meta) => {
    const result = await run(); meta?.(result, 20); return result;
  }) satisfies TraceOperation,
}));
import { registerIpc } from '../../electron-src/ipcHandlers';

function route(name: string) {
  return mocks.handle.mock.calls.find(([channel]) => channel === name)![1] as (...args: unknown[]) => unknown;
}
const qaDir = path.resolve(import.meta.dirname, '../../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/controllers');
let directory: string | undefined;
const originalArgv = process.argv;
beforeEach(() => { vi.resetAllMocks(); registerIpc(); });
afterEach(() => {
  process.argv = originalArgv; vi.unstubAllEnvs(); vi.restoreAllMocks();
  if (directory) fs.rmSync(directory, { recursive: true, force: true });
  directory = undefined;
});

describe('application controller IPC boundary', () => {
  it('initializes no native bridge during route registration and delegates all project/profile operations without rewriting input', () => {
    expect(mocks.acquire).not.toHaveBeenCalled();
    const cases: [string, string, unknown[]][] = [
      ['pm:defaultParamsJson', 'defaultAdjustParamsJson', []],
      ['pm:profiles:list', 'listDcpProfiles', ['camera', 'model']], ['pm:profiles:dirs', 'listDcpProfileDirs', []],
      ['pm:profiles:addDir', 'addDcpProfileDir', ['profile-dir']], ['pm:profiles:removeDir', 'removeDcpProfileDir', ['profile-dir']],
      ['pm:profiles:importFiles', 'importDcpProfileFiles', [['a.dcp', 'b.dcp']]],
      ['pm:projects:list', 'listProjectsSummary', []], ['pm:projects:create', 'createProjectFile', ['name']],
      ['pm:projects:load', 'loadProjectJson', ['file']], ['pm:projects:save', 'saveProjectJson', ['file', 'raw-json']],
      ['pm:projects:append', 'appendPhotosToProject', ['file', ['a', 'b']]],
      ['pm:projects:rename', 'renameProjectFile', ['file', 'name']], ['pm:projects:delete', 'deleteProjectFile', ['file']],
      ['pm:presets:list', 'listPresetsAll', []], ['pm:presets:save', 'savePresetFile', ['name', 'params', null]],
      ['pm:presets:apply', 'applyPresetFile', ['preset', 'current']], ['pm:presets:delete', 'deletePresetFile', ['preset']],
    ];
    for (const [channel, method, args] of cases) {
      const result = { method }; mocks.addon[method].mockReturnValueOnce(result);
      expect(route(channel)({ unexpectedIpcEvent: true }, ...args)).toBe(result);
      expect(mocks.addon[method]).toHaveBeenLastCalledWith(...args);
    }
    route('pm:profiles:list')(null, undefined, undefined);
    expect(mocks.addon.listDcpProfiles).toHaveBeenLastCalledWith(null, null);
    const result = Promise.resolve(true); mocks.bridge.setDcpProfile.mockReturnValueOnce(result);
    expect(route('pm:profiles:setDcp')(null, undefined, 37)).toBe(result);
    expect(mocks.bridge.setDcpProfile).toHaveBeenCalledExactlyOnceWith(null, 37);
    const failure = new Error('project file denied');
    mocks.addon.deleteProjectFile.mockImplementationOnce(() => { throw failure; });
    expect(() => route('pm:projects:delete')(null, 'file')).toThrow(failure);
  });

  it('preserves tool arguments, promise rejection identity, null overlays and native byte ranges', async () => {
    const cases: [string, string, unknown[]][] = [
      ['pm:applyCustomMasks', 'applyCustomMasks', ['document', null]], ['pm:applyRemove', 'applyRemoveOperation', ['op']],
      ['pm:liquifyCommand', 'liquifyCommand', ['command']], ['pm:repairCommand', 'repairCommand', ['repair']],
      ['pm:aiRemoveCommand', 'aiRemoveCommand', ['remove']], ['pm:autoStraighten', 'autoStraighten', ['params']],
      ['pm:pickPointColor', 'pickPointColor', [0.2, 0.8, 'params']],
    ];
    for (const [channel, method, args] of cases) {
      const result = { method }; mocks.bridge[method].mockResolvedValueOnce(result);
      expect(await route(channel)(null, ...args)).toBe(result);
      expect(mocks.bridge[method]).toHaveBeenLastCalledWith(...args);
    }
    const bytes = Buffer.from([99, 1, 2, 3, 4, 99]).subarray(1, 5);
    for (const [channel, method, field, args] of [
      ['pm:getLocalOverlay', 'getLocalOverlay', 'rgba', [2, 4]],
      ['pm:liquifyWarpGrid', 'liquifyWarpGrid', 'data', []],
    ] as const) {
      mocks.bridge[method].mockResolvedValueOnce({ width: 1, height: 1, [field]: bytes });
      expect(await route(channel)(null, ...args)).toEqual({ width: 1, height: 1, [field]: new Uint8Array([1, 2, 3, 4]) });
      mocks.bridge[method].mockResolvedValueOnce(null);
      expect(await route(channel)(null, ...args)).toBeNull();
    }
    expect(mocks.bridge.getLocalOverlay).toHaveBeenLastCalledWith(2, 4);
    expect(mocks.bridge.liquifyWarpGrid).toHaveBeenLastCalledWith(128);
    expect(mocks.handle.mock.calls.some(([channel]) => channel === 'pm:liquifyBaseFrame')).toBe(false);
    const overlayRequest = { paramsJson: '{"longLegs":50}', sourcePath: 'photo.jpg',
      photoEpoch: 3, recipeRevision: 5, geometryRevision: 7 };
    mocks.bridge.liquifyFreezeOverlay.mockResolvedValueOnce({ width: 1, height: 1, rgba: bytes, paramsJson: overlayRequest.paramsJson });
    expect(await route('pm:liquifyFreezeOverlay')(null, overlayRequest)).toEqual({ width: 1, height: 1,
      rgba: new Uint8Array([1, 2, 3, 4]), photoEpoch: 3, recipeRevision: 5, geometryRevision: 7, paramsJson: overlayRequest.paramsJson });
    expect(mocks.bridge.liquifyFreezeOverlay).toHaveBeenLastCalledWith(overlayRequest.paramsJson, overlayRequest.sourcePath);
    mocks.bridge.liquifyFreezeOverlay.mockResolvedValueOnce(null);
    expect(await route('pm:liquifyFreezeOverlay')(null, overlayRequest)).toBeNull();
    mocks.bridge.liquifyFreezeOverlay.mockResolvedValueOnce({ width: 1, height: 1, rgba: bytes, paramsJson: '{}' });
    await expect(route('pm:liquifyFreezeOverlay')(null, overlayRequest)).rejects.toThrow('projection mismatch');
    mocks.bridge.autoPerspective.mockResolvedValueOnce('{"straighten":2,"keystoneV":3,"keystoneH":4}');
    expect(await route('pm:autoPerspective')(null, 'params', 'vertical')).toEqual({ straighten: 2, keystoneV: 3, keystoneH: 4 });
    expect(mocks.bridge.autoPerspective).toHaveBeenCalledWith('params', 'vertical');
    mocks.bridge.autoPerspective.mockResolvedValueOnce('invalid-json');
    await expect(route('pm:autoPerspective')(null, 'params', 'vertical')).rejects.toBeInstanceOf(SyntaxError);
    const failure = Object.assign(new Error('SDK operation cancelled'), { code: 'Cancelled' });
    mocks.bridge.repairCommand.mockRejectedValueOnce(failure);
    await expect(route('pm:repairCommand')(null, 'repair')).rejects.toBe(failure);
    mocks.bridge.readThumbnailCached.mockResolvedValueOnce(Buffer.from([1, 2, 3]));
    expect(await route('pm:readThumbnail')(null, 'photo', 321)).toBe('data:image/jpeg;base64,AQID');
    expect(mocks.bridge.readThumbnailCached).toHaveBeenCalledExactlyOnceWith('photo', 321);
  });

  it('forwards explicit overlay geometry and only echoes identity after native confirmation', async () => {
    const request = { paramsJson: '{"longLegs":50,"distortion":50}', sourcePath: 'photo.jpg',
      photoEpoch: 12, recipeRevision: 18, geometryRevision: 9 };
    mocks.bridge.getLocalOverlay.mockResolvedValueOnce({ width: 1, height: 1,
      rgba: Buffer.from([1, 2, 3, 4]), paramsJson: request.paramsJson });
    const result = await route('pm:getLocalOverlay')(null, 2, 4, request);
    expect(mocks.bridge.getLocalOverlay).toHaveBeenCalledExactlyOnceWith(2, 4, request.paramsJson, request.sourcePath);
    expect(result).toEqual({ width: 1, height: 1, rgba: new Uint8Array([1, 2, 3, 4]),
      photoEpoch: 12, recipeRevision: 18, geometryRevision: 9, paramsJson: request.paramsJson });
    mocks.bridge.getLocalOverlay.mockResolvedValueOnce({ width: 1, height: 1, rgba: Buffer.alloc(4) });
    await expect(route('pm:getLocalOverlay')(null, 2, 4, request)).rejects.toThrow('did not confirm');
  });

  it('keeps startup path precedence, recursive discovery, hidden/symlink exclusion and invalid-folder fallback', async () => {
    fs.mkdirSync(qaDir, { recursive: true }); directory = fs.mkdtempSync(path.join(qaDir, 'task29-files-'));
    fs.mkdirSync(path.join(directory, 'nested')); fs.mkdirSync(path.join(directory, '.hidden'));
    for (const file of ['a.JPG', 'ignore.txt', '.hidden.jpg', 'nested/b.NEF', '.hidden/c.png']) fs.writeFileSync(path.join(directory, file), '');
    if (process.platform !== 'win32') fs.symlinkSync(path.join(directory, 'a.JPG'), path.join(directory, 'linked.jpg'));
    const expected = [path.join(directory, 'a.JPG'), path.join(directory, 'nested/b.NEF')].sort();
    process.argv = ['electron', '--open=explicit.raw', expected[0]];
    expect(await route('pm:getStartupPhoto')()).toBe('explicit.raw');
    process.argv = ['electron', '--flag', path.join(directory, 'missing.jpg'), expected[0]];
    expect(await route('pm:getStartupPhoto')()).toBe(expected[0]);
    process.argv = ['electron', `--open-dir=${directory}`];
    expect(await route('pm:getStartupPhotos')()).toEqual(expected);
    process.argv = ['electron', '--open-dir', directory];
    expect(await route('pm:getStartupPhotos')()).toEqual(expected);
    process.argv = ['electron']; vi.stubEnv('PM_E2E_PROJECT_DIR', directory);
    expect(await route('pm:getStartupPhotos')()).toEqual(expected);
    process.argv = ['electron', `--open-dir=${expected[0]}`];
    expect(await route('pm:getStartupPhotos')()).toEqual([]);
    mocks.dialog.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [directory] });
    expect(await route('pm:dialog:pickFolderPhotos')()).toEqual({ folderName: path.basename(directory), filePaths: expected });
    mocks.dialog.showOpenDialog.mockResolvedValueOnce({ canceled: false, filePaths: [directory] });
    vi.spyOn(fs.promises, 'readdir').mockRejectedValueOnce(new Error('unreadable folder'));
    expect(await route('pm:dialog:openPhotosFolder')()).toEqual([]);
  });

  it('preserves dialog cancellation shapes, missing defaults and shell trust-boundary guards', async () => {
    for (const [channel, expected] of [
      ['pm:dialog:openPhotos', []], ['pm:dialog:openPhotosFolder', []], ['pm:dialog:pickFolderPhotos', null],
      ['pm:dialog:openDcpFiles', []], ['pm:dialog:pickFolder', null],
    ] as const) {
      mocks.dialog.showOpenDialog.mockResolvedValueOnce({ canceled: true, filePaths: ['must-not-be-used'] });
      expect(await route(channel)(null, '/missing/default')).toEqual(expected);
    }
    expect(mocks.dialog.showOpenDialog).toHaveBeenLastCalledWith({ title: '选择目录', defaultPath: undefined,
      properties: ['openDirectory', 'createDirectory'] });
    expect(await route('pm:shell:openPath')(null, '')).toBe('');
    expect(route('pm:shell:showItemInFolder')(null, '')).toBe(false);
    expect(mocks.shell.openPath).not.toHaveBeenCalled(); expect(mocks.shell.showItemInFolder).not.toHaveBeenCalled();
    mocks.shell.openPath.mockResolvedValueOnce('OS error');
    expect(await route('pm:shell:openPath')(null, '/selected/path')).toBe('OS error');
    expect(route('pm:shell:showItemInFolder')(null, '/selected/path')).toBe(true);
    expect(mocks.shell.showItemInFolder).toHaveBeenCalledWith('/selected/path');
    const failure = new Error('dialog unavailable'); mocks.dialog.showOpenDialog.mockRejectedValueOnce(failure);
    await expect(route('pm:dialog:openPhotos')()).rejects.toBe(failure);
  });

  it('retains log envelope filtering, timestamp/default level, flush ordering and export failure behavior', async () => {
    const log = mocks.on.mock.calls.find(([name]) => name === 'pm:logEvent')![1] as (...args: unknown[]) => void;
    for (const invalid of [null, {}, { category: 'UI' }, { action: 'drag' }]) log(null, invalid);
    expect(mocks.logger.write).not.toHaveBeenCalled();
    log(null, { category: 'UI', action: 'drag', detail: { value: 3 }, timestampMs: 42 });
    expect(mocks.logger.write).toHaveBeenCalledExactlyOnceWith('INFO', 'UI', 'drag', { value: 3 }, 42);
    mocks.logger.getLogsDir.mockReturnValue('/logs'); mocks.logger.getCurrentLogFile.mockReturnValue('/logs/current');
    expect(route('pm:logs:getInfo')()).toEqual({ logsDir: '/logs', currentLogFile: '/logs/current' });
    mocks.shell.openPath.mockResolvedValueOnce('');
    expect(await route('pm:logs:openDir')()).toBe('/logs');
    expect(mocks.logger.flushSync.mock.invocationCallOrder[0]).toBeLessThan(mocks.shell.openPath.mock.invocationCallOrder[0]);
    mocks.dialog.showSaveDialog.mockResolvedValueOnce({ canceled: true, filePath: '/unused' });
    expect(await route('pm:logs:export')()).toBeNull(); expect(mocks.logger.exportBundleTo).not.toHaveBeenCalled();
    const result = { path: '/selected/log', bytes: 123 };
    mocks.dialog.showSaveDialog.mockResolvedValueOnce({ canceled: false, filePath: '/selected/log' });
    mocks.logger.exportBundleTo.mockReturnValueOnce(result);
    expect(await route('pm:logs:export')()).toBe(result);
    expect(mocks.logger.exportBundleTo).toHaveBeenCalledWith('/selected/log');
    expect(mocks.logger.info).toHaveBeenCalledWith('LOGS', 'export_bundle', result);
    expect(mocks.shell.showItemInFolder).toHaveBeenCalledExactlyOnceWith('/selected/log');
    const failure = new Error('bundle write denied');
    mocks.dialog.showSaveDialog.mockResolvedValueOnce({ canceled: false, filePath: '/denied/log' });
    mocks.logger.exportBundleTo.mockImplementationOnce(() => { throw failure; });
    await expect(route('pm:logs:export')()).rejects.toBe(failure);
    expect(mocks.shell.showItemInFolder).toHaveBeenCalledOnce();
  });
});
