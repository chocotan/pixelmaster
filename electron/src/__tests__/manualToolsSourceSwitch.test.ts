import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useManualTools, type UseManualToolsOptions } from '../hooks/useManualTools';
import { usePhotoSession, type UsePhotoSessionOptions } from '../hooks/usePhotoSession';
import { useProjectsAndPresets } from '../hooks/useProjectsAndPresets';
import { editorActions, editorStore } from '../store/editorStore';
import { defaultCurves } from '../schema/controls';
import { createDefaultCustomMaskUiState } from '../state/customMasks';
import type { AdjustParams, LoadedPhotoInfo, PhotoRecord } from '../types/editor';
import type { LiquifyCommand, LiquifyDabPayload, RepairCommand, RepairStrokePayload } from '../services/nativeClient';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}
async function drain() { for (let i = 0; i < 250; i++) await Promise.resolve(); }
const params = (): AdjustParams => ({ crop: { rect: { x: 0, y: 0, width: 1, height: 1 },
  aspect: { kind: 'original' }, quarterTurns: 0, straighten: 0, flipH: false, flipV: false },
  longLegs: 0, distortion: 0, keystoneV: 0, keystoneH: 0, exposure: 0 } as AdjustParams);
const photo = (path: string): PhotoRecord => ({ path, params: params(), curves: defaultCurves() });
const dab: LiquifyDabPayload = { mode: 'push', x: 0.5, y: 0.5, dx: 0.1, dy: 0, radius: 0.2,
  pressure: 0.8, rate: 0.6, direction: 1, pinEdges: false };
const stroke: RepairStrokePayload = { mode: 'spot', blendMode: 'normal', points: [[0.5, 0.5]], radius: 0.1, feather: 0.3, opacity: 1 };
const meta = (path: string) => ({ path, width: 64, height: 96, aiAnalysis: null } as unknown as LoadedPhotoInfo);
const status = { active: true, hasFreeze: false, canUndo: true, canRedo: false, count: 1, revision: 1 };
let tools: ReturnType<typeof useManualTools>;
let session: ReturnType<typeof usePhotoSession>;
let projects: ReturnType<typeof useProjectsAndPresets>;
let options: UsePhotoSessionOptions;
let source: string;
let trace: string[];
let warps: LiquifyDabPayload[];
let baseline: LiquifyDabPayload[];
let repairs: unknown[];
const native = {
  liquifyCommand: vi.fn(), repairCommand: vi.fn(), aiRemoveCommand: vi.fn(), applyRemove: vi.fn(),
  liquifyWarpGrid: vi.fn(), liquifyFreezeOverlay: vi.fn(), loadPhoto: vi.fn(), setDcpProfile: vi.fn(), applyCustomMasks: vi.fn(),
  saveProject: vi.fn(), loadProject: vi.fn(), createProject: vi.fn(), deleteProject: vi.fn(),
  listDcpProfileDirs: vi.fn(), listDcpProfiles: vi.fn(), listProjects: vi.fn(), readThumbnail: vi.fn(),
  openPhotosDialog: vi.fn(), openPhotosFolderDialog: vi.fn(), pickFolderPhotos: vi.fn(),
};
function renderHooks() {
  renderToStaticMarkup(React.createElement(() => {
    const manualOptions: UseManualToolsOptions = { photoEpoch: options.photoEpoch, compareModeRef: options.compareModeRef,
      getOverlayVersion: () => ({ photoEpoch: options.photoEpoch.current, recipeRevision: 1, geometryRevision: 1 }),
      invalidateRecipeCaches: options.invalidateRecipeCaches, scheduleRender: options.scheduleRender };
    tools = useManualTools(manualOptions);
    session = usePhotoSession({ ...options, resetManualToolsState: tools.resetManualToolsState,
      flushManualTools: tools.flushManualTools, resumeManualTools: tools.resumeManualTools });
    projects = useProjectsAndPresets({ photoEpoch: options.photoEpoch, localCurvesRef: options.localCurvesRef,
      invalidatePhoto: session.invalidatePhoto, beginSourceChange: session.beginSourceChange,
      selectPhoto: session.selectPhoto, refreshProjects: session.refreshProjects, commitState: vi.fn() });
    return null;
  }));
}
beforeEach(() => {
  editorStore.reset(); Object.values(native).forEach(fn => fn.mockReset());
  source = 'a.jpg'; trace = []; warps = []; baseline = []; repairs = [];
  editorStore.setState({ view: 'workspace', params: params(), defaultParams: params(),
    photos: ['a.jpg', 'b.jpg', 'c.jpg'].map(photo), activeIndex: 0 });
  native.liquifyCommand.mockImplementation(async (raw: string) => {
    const cmd = JSON.parse(raw) as LiquifyCommand; trace.push(`${source}:liquify:${cmd.action}`);
    if (cmd.action === 'beginSession') baseline = [...warps];
    if (cmd.action === 'dabs') warps.push(...cmd.dabs);
    if (cmd.action === 'cancelSession') warps = [...baseline];
    return JSON.stringify({ ...status, ...(cmd.action === 'exportState' ? { state: warps.length ? JSON.stringify(warps) : null } : {}) });
  });
  native.repairCommand.mockImplementation(async (raw: string) => {
    const cmd = JSON.parse(raw) as RepairCommand; trace.push(`${source}:repair:${cmd.action}`);
    if (cmd.action === 'addStroke') repairs.push(cmd.stroke);
    return JSON.stringify({ ...status, ...(cmd.action === 'exportState' ? { state: repairs.length ? JSON.stringify(repairs) : null } : {}) });
  });
  native.aiRemoveCommand.mockImplementation(async (raw: string) => {
    const cmd = JSON.parse(raw); trace.push(`${source}:ai:${cmd.action}`);
    repairs.push(cmd.action); return JSON.stringify({ ...status, modified: true });
  });
  native.loadPhoto.mockImplementation(async (path: string) => {
    trace.push(`load:${path}`); source = path; warps = []; repairs = []; return meta(path);
  });
  native.saveProject.mockImplementation(async (path: string) => { trace.push(`save:${path}`); });
  native.loadProject.mockResolvedValue(JSON.stringify({ current: 0, photos: [photo('project.jpg')] }));
  native.createProject.mockResolvedValue('created.pmproj'); native.deleteProject.mockResolvedValue(true);
  native.listDcpProfileDirs.mockResolvedValue([]); native.listDcpProfiles.mockResolvedValue([]); native.listProjects.mockResolvedValue([]);
  native.liquifyWarpGrid.mockResolvedValue(null); native.liquifyFreezeOverlay.mockResolvedValue(null);
  native.setDcpProfile.mockResolvedValue(true); native.applyCustomMasks.mockResolvedValue(true);
  let raf = 0;
  vi.stubGlobal('window', { pixelmaster: native, requestAnimationFrame: () => ++raf,
    cancelAnimationFrame: vi.fn(), clearTimeout: vi.fn(), setTimeout: vi.fn() });
  const epoch = { current: 4 };
  options = { rendering: false, afterFrame: null, paramsRef: { current: params() },
    invalidateRecipeCaches: vi.fn(), compareModeRef: { current: 'none' }, photoEpoch: epoch,
    nativeReadyEpoch: { current: 4 }, dcpProfilePathRef: { current: null }, dcpAmountTimer: { current: null },
    localCurvesRef: { current: {} }, thumbnailsRef: { current: {} }, hoverPreviewSeqRef: { current: 0 },
    setDcpProfilePath: vi.fn(), setCustomMaskUi: vi.fn(), markNativeReady: vi.fn(),
    invalidateRenderPipeline: vi.fn((path?: string | null) => { trace.push(`invalidate:${path}`); return ++epoch.current; }),
    resetManualToolsState: vi.fn(), flushManualTools: vi.fn(), resumeManualTools: vi.fn(),
    prepareBeforeFrame: vi.fn(), scheduleRender: vi.fn() };
  renderHooks();
});
afterEach(() => { vi.unstubAllGlobals(); editorStore.reset(); });
function beginStroke() { tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab], true); }
function record(path: string) { return editorStore.getState().photos.find(p => p.path === path)!; }

describe('source switch drains accepted manual mutations before invalidation', () => {
  it('flushes a pending RAF and saves the old source before changing epoch or loading the target', async () => {
    const gate = deferred<string>(); native.liquifyCommand.mockReturnValueOnce(gate.promise);
    beginStroke(); const switching = session.selectPhoto(1); await drain();
    expect(native.loadPhoto).not.toHaveBeenCalled(); expect(options.photoEpoch.current).toBe(4);
    expect(editorStore.getState().activeIndex).toBe(0);
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab], false);
    expect(tools.handleRepairStroke(stroke)).toBe(false);
    expect(await tools.runAiRemoveCmd({ action: 'eraseObject' })).toBeNull();
    gate.resolve(JSON.stringify(status)); await switching;
    expect(JSON.parse(record('a.jpg').manualLiquify!)).toEqual([dab]);
    expect(record('b.jpg').manualLiquify).toBeUndefined();
    expect(trace.indexOf('a.jpg:liquify:dabs')).toBeLessThan(trace.indexOf('invalidate:b.jpg'));
    expect(trace.lastIndexOf('a.jpg:liquify:exportState')).toBeLessThan(trace.indexOf('load:b.jpg'));
    expect(trace.filter(v => v.endsWith(':commitSession'))).toHaveLength(1);
    expect(native.repairCommand.mock.calls.every(([raw]) => JSON.parse(raw).action === 'exportState')).toBe(true);
    tools.handleCanvasToolChange('liquify'); tools.handleLiquifyStrokeBegin(); tools.handleLiquifyDabs([dab], false);
    await drain(); expect(trace).toContain('b.jpg:liquify:dabs');
  });

  it.each(['commit', 'cancel'] as const)('does not auto-commit an already %s-closed session', async action => {
    beginStroke(); tools.handleLiquifyAction(action); tools.handleCanvasToolChange('none');
    await session.selectPhoto(1);
    expect(trace.filter(v => v.endsWith(':commitSession'))).toHaveLength(action === 'commit' ? 1 : 0);
    expect(trace.filter(v => v.endsWith(':cancelSession'))).toHaveLength(action === 'cancel' ? 1 : 0);
    expect(record('a.jpg').manualLiquify).toBe(action === 'cancel' ? null : JSON.stringify([dab]));
  });

  it('waits for an accepted repair, AI erase-back and both exports while rejecting new work', async () => {
    const repairGate = deferred<void>(); const aiGate = deferred<void>();
    const repair = native.repairCommand.getMockImplementation()!;
    const ai = native.aiRemoveCommand.getMockImplementation()!;
    native.repairCommand.mockImplementation(async raw => {
      if (JSON.parse(raw).action === 'addStroke') await repairGate.promise;
      return repair(raw);
    });
    native.aiRemoveCommand.mockImplementation(async raw => { await aiGate.promise; return ai(raw); });
    expect(tools.handleRepairStroke(stroke)).toBe(true);
    const removal = tools.runAiRemoveCmd({ action: 'eraseBackStroke', points: [[0.5, 0.5]] });
    const switching = session.selectPhoto(1); await drain();
    expect(native.loadPhoto).not.toHaveBeenCalled();
    expect(tools.handleRepairStroke(stroke)).toBe(false);
    expect(await tools.runAiRemoveCmd({ action: 'erasePassersby' })).toBeNull();
    repairGate.resolve(); await drain(); expect(native.loadPhoto).not.toHaveBeenCalled();
    aiGate.resolve(); await removal; await switching;
    expect(JSON.parse(record('a.jpg').manualRepair!)).toEqual([stroke, 'eraseBackStroke']);
    expect(trace.indexOf('a.jpg:ai:eraseBackStroke')).toBeLessThan(trace.indexOf('invalidate:b.jpg'));
    expect(record('b.jpg').manualRepair).toBeUndefined();
  });

  it('preserves state saved during draining in a stale listOverride, including sync targets', async () => {
    const stale = editorStore.getState().photos;
    beginStroke(); await session.selectPhoto(1, stale);
    expect(JSON.parse(record('a.jpg').manualLiquify!)).toEqual([dab]);
    expect(editorStore.getState().photos[1].path).toBe('b.jpg');
  });

  it('targets by path after a reorder and saves the original source rather than the current index', async () => {
    const gate = deferred<string>(); native.liquifyCommand.mockReturnValueOnce(gate.promise);
    beginStroke(); const switching = session.selectPhoto(1); await drain();
    const [a, b, c] = editorStore.getState().photos;
    editorStore.setState({ photos: [b, a, c], activeIndex: 1 });
    gate.resolve(JSON.stringify(status)); await switching;
    expect(editorStore.getState().activeIndex).toBe(0);
    expect(JSON.parse(record('a.jpg').manualLiquify!)).toEqual([dab]);
    expect(record('b.jpg').manualLiquify).toBeUndefined();
  });

  it('lets only the latest rapid selection load after a shared manual barrier', async () => {
    const gate = deferred<string>(); native.liquifyCommand.mockReturnValueOnce(gate.promise);
    beginStroke(); const b = session.selectPhoto(1); const c = session.selectPhoto(2);
    gate.resolve(JSON.stringify(status)); await Promise.all([b, c]);
    expect(native.loadPhoto).toHaveBeenCalledExactlyOnceWith('c.jpg');
    expect(editorStore.getState().photos[editorStore.getState().activeIndex].path).toBe('c.jpg');
    expect(JSON.parse(record('a.jpg').manualLiquify!)).toEqual([dab]);
  });

  it('waits for an old native source load before loading the latest source and never restores old tools', async () => {
    const oldLoad = deferred<LoadedPhotoInfo>();
    native.loadPhoto.mockImplementationOnce(async () => { const result = await oldLoad.promise; source = 'b.jpg'; return result; });
    editorStore.setState({ photos: [photo('a.jpg'), { ...photo('b.jpg'), manualLiquify: 'old-b' }, photo('c.jpg')] });
    const b = session.selectPhoto(1); await drain(); const c = session.selectPhoto(2); await drain();
    expect(native.loadPhoto).toHaveBeenCalledTimes(1);
    oldLoad.resolve(meta('b.jpg')); await Promise.all([b, c]);
    expect(source).toBe('c.jpg'); expect(options.markNativeReady).toHaveBeenCalledTimes(1);
    expect(native.liquifyCommand.mock.calls.some(([raw]) => JSON.parse(raw).action === 'importState')).toBe(false);
  });

  it('blocks switching on export failure and retries saving without committing twice', async () => {
    const implementation = native.liquifyCommand.getMockImplementation()!;
    let fail = true;
    native.liquifyCommand.mockImplementation(async raw => {
      if (fail && JSON.parse(raw).action === 'exportState') { fail = false; throw new Error('export denied'); }
      return implementation(raw);
    });
    beginStroke(); await session.selectPhoto(1);
    expect(native.loadPhoto).not.toHaveBeenCalled(); expect(options.photoEpoch.current).toBe(4);
    expect(editorStore.getState().errorMsg).toContain('export denied');
    await session.selectPhoto(1);
    expect(native.loadPhoto).toHaveBeenCalledExactlyOnceWith('b.jpg');
    expect(JSON.parse(record('a.jpg').manualLiquify!)).toEqual([dab]);
    expect(trace.filter(v => v.endsWith(':commitSession'))).toHaveLength(1);
  });

  it('does not erase other photos manual state when a read-only barrier runs with auto-sync enabled', async () => {
    editorStore.setState({ autoSync: true, syncGroups: { ...editorStore.getState().syncGroups, manual: true },
      photos: [photo('a.jpg'), { ...photo('b.jpg'), manualLiquify: 'existing warp', manualRepair: 'existing repair' }, photo('c.jpg')] });
    await session.selectPhoto(2);
    expect(record('b.jpg').manualLiquify).toBe('existing warp');
    expect(record('b.jpg').manualRepair).toBe('existing repair');
  });

  it('keeps auto-synced edits that were saved while draining a stale override list', async () => {
    editorStore.setState({ autoSync: true, syncGroups: { ...editorStore.getState().syncGroups, manual: true } });
    const stale = editorStore.getState().photos;
    beginStroke(); await session.selectPhoto(2, stale);
    for (const path of ['a.jpg', 'b.jpg', 'c.jpg']) expect(record(path).manualLiquify).toBe(JSON.stringify([dab]));
  });

  it('flushes accepted liquify dabs even when another UI action already changed canvasTool', async () => {
    beginStroke(); editorActions.setCanvasTool('none');
    await session.selectPhoto(1);
    expect(record('a.jpg').manualLiquify).toBe(JSON.stringify([dab]));
    expect(trace.filter(v => v.endsWith(':commitSession'))).toHaveLength(1);
  });

  it('waits for an accepted spot-heal and saves its repair state before loading another source', async () => {
    const gate = deferred<void>();
    native.applyRemove.mockImplementation(async () => { await gate.promise; repairs.push('spot-heal'); });
    const spot = tools.handleRemoveClick(0.4, 0.5);
    const switching = session.selectPhoto(1); await drain();
    expect(native.loadPhoto).not.toHaveBeenCalled();
    gate.resolve(); await Promise.all([spot, switching]);
    expect(JSON.parse(record('a.jpg').manualRepair!)).toEqual(['spot-heal']);
  });

  it('saves the latest project snapshot before switching and blocks on a failed project write', async () => {
    editorStore.setState({ activeProjectPath: 'old.pmproj' });
    native.saveProject.mockRejectedValueOnce(new Error('project write denied'));
    beginStroke(); await session.selectPhoto(1);
    expect(native.loadPhoto).not.toHaveBeenCalled(); expect(editorStore.getState().activeIndex).toBe(0);
    const saved = JSON.parse(native.saveProject.mock.calls[0][1]);
    expect(JSON.parse(saved.photos[0].manualLiquify)).toEqual([dab]);
    expect(editorStore.getState().errorMsg).toContain('project write denied');
    await session.selectPhoto(1); expect(native.loadPhoto).toHaveBeenCalledExactlyOnceWith('b.jpg');
  });
});

describe('source restore failures are visible and preserve stored edits', () => {
  it.each(['liquify', 'repair', 'custom'] as const)('rejects invalid %s state without reporting an edited frame as ready', async kind => {
    const b = photo('b.jpg');
    if (kind === 'liquify') b.manualLiquify = '{"version":1,"dabs":[]}';
    if (kind === 'repair') b.manualRepair = 'broken repair';
    if (kind === 'custom') { const masks = createDefaultCustomMaskUiState(); masks.active[0] = true; b.customMasks = masks; }
    editorStore.setState({ photos: [photo('a.jpg'), b, photo('c.jpg')] });
    const channel = kind === 'liquify' ? native.liquifyCommand : kind === 'repair' ? native.repairCommand : native.applyCustomMasks;
    const implementation = channel.getMockImplementation()!;
    channel.mockImplementation(async (...args: unknown[]) => {
      if (kind === 'custom' || JSON.parse(args[0] as string).action === 'importState') throw new Error(`invalid ${kind} state`);
      return implementation(...args);
    });
    await session.selectPhoto(1);
    expect(editorStore.getState().errorMsg).toContain(`invalid ${kind} state`);
    expect(record('b.jpg')).toEqual(b);
    expect(options.markNativeReady).not.toHaveBeenCalled(); expect(options.scheduleRender).not.toHaveBeenCalled();
    expect(options.nativeReadyEpoch.current).toBe(4);
    await session.selectPhoto(2);
    expect(record('b.jpg')).toEqual(b);
    expect(editorStore.getState().errorMsg).toBeNull();
  });

  it('rejects malformed custom mask state explicitly and preserves the source and stored input', async () => {
    const malformed = { ...photo('b.jpg'), customMasks: { broken: true } };
    editorStore.setState({ photos: [photo('a.jpg'), malformed, photo('c.jpg')] });
    await session.selectPhoto(1);
    expect(editorStore.getState().errorMsg).not.toBeNull();
    expect(record('b.jpg')).toEqual(malformed);
    expect(options.markNativeReady).not.toHaveBeenCalled();
    expect(options.scheduleRender).not.toHaveBeenCalled();
    expect(native.loadPhoto).not.toHaveBeenCalled();
    await session.selectPhoto(2); expect(source).toBe('c.jpg');
  });

  it('does not let an old failed import publish an error or ready frame over the latest photo', async () => {
    const invalid = deferred<string>(); const impl = native.liquifyCommand.getMockImplementation()!;
    editorStore.setState({ photos: [photo('a.jpg'), { ...photo('b.jpg'), manualLiquify: 'invalid' }, photo('c.jpg')] });
    native.liquifyCommand.mockImplementation(raw => JSON.parse(raw).action === 'importState' ? invalid.promise : impl(raw));
    const b = session.selectPhoto(1); await drain(); const c = session.selectPhoto(2); await drain();
    invalid.reject(new Error('old import rejected')); await Promise.all([b, c]);
    expect(editorStore.getState().errorMsg).toBeNull(); expect(record('b.jpg').manualLiquify).toBe('invalid');
    expect(source).toBe('c.jpg'); expect(options.markNativeReady).toHaveBeenCalledTimes(1);
  });
});

describe('project and photo membership source boundaries', () => {
  it.each(['project', 'create', 'delete', 'home', 'remove', 'import'] as const)('drains before %s changes its source/list/project', async action => {
    editorStore.setState({ activeProjectPath: 'old.pmproj' });
    const gate = deferred<string>(); native.liquifyCommand.mockReturnValueOnce(gate.promise);
    native.openPhotosDialog.mockResolvedValue(['new.jpg']);
    beginStroke();
    const work = action === 'project' ? projects.handleSelectProject('next.pmproj')
      : action === 'create' ? projects.handleCreateProject('new')
      : action === 'delete' ? projects.handleDeleteProject('old.pmproj')
      : action === 'home' ? projects.handleGoHome()
      : action === 'remove' ? session.handleRemovePhoto(0) : session.handleOpenPhotos();
    await drain();
    expect(editorStore.getState().activeProjectPath).toBe('old.pmproj');
    expect(editorStore.getState().photos.map(p => p.path)).toEqual(['a.jpg', 'b.jpg', 'c.jpg']);
    expect(native.loadPhoto).not.toHaveBeenCalled(); expect(options.photoEpoch.current).toBe(4);
    gate.resolve(JSON.stringify(status)); await work;
    const oldSave = native.saveProject.mock.calls.find(([path]) => path === 'old.pmproj')!;
    expect(JSON.parse(JSON.parse(oldSave[1]).photos[0].manualLiquify)).toEqual([dab]);
    expect(trace.lastIndexOf('a.jpg:liquify:exportState')).toBeLessThan(trace.indexOf('save:old.pmproj'));
    if (action === 'home') expect(editorStore.getState().view).toBe('home');
    if (action === 'project') {
      expect(editorStore.getState().activeProjectPath).toBe('next.pmproj');
      expect(editorStore.getState().photos[0].path).toBe('project.jpg');
      expect(native.saveProject.mock.calls.some(([path, raw]) => path === 'next.pmproj' && JSON.parse(raw).photos[0].path === 'a.jpg')).toBe(false);
    }
  });

  it('does not let a slow project load revive after a later photo selection', async () => {
    const pending = deferred<string>(); native.loadProject.mockReturnValueOnce(pending.promise);
    const project = projects.handleSelectProject('slow.pmproj'); await drain();
    const selected = session.selectPhoto(2); await selected;
    pending.resolve(JSON.stringify({ current: 0, photos: [photo('stale.jpg')] })); await project;
    expect(source).toBe('c.jpg'); expect(editorStore.getState().activeProjectPath).toBeNull();
    expect(editorStore.getState().photos.some(p => p.path === 'stale.jpg')).toBe(false);
  });
});
