import { setPointerActive } from '../state/interactionTrace';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AdjustParams, ExportJobInput } from '../types/editor';
import type { Store } from '../store/createStore';
vi.mock('react', async (original) => ({ ...await original<typeof import('react')>(), useEffect: vi.fn() }));
vi.mock('../store/createStore', async (original) => ({
  ...await original<typeof import('../store/createStore')>(),
  useStoreSelector: <S extends object, T>(store: Store<S>, select: (state: S) => T) => select(store.getState()),
}));
import { editorStore } from '../store/editorStore';
import { useCameraProfilesAndExport, type UseCameraProfilesAndExportOptions } from '../hooks/useCameraProfilesAndExport';

function setup() {
  const params = { exposure: 0.5, profileAmount: 65, hdrEnabled: true, hdrMaxEv: 3,
    crop: { rect: { x: 0.1, y: 0.2, width: 0.7, height: 0.6 }, aspect: { kind: 'free' },
      quarterTurns: 0, straighten: 2, flipH: true, flipV: false } } as AdjustParams;
  editorStore.setState({ params, photos: [{ path: '/photos/a.jpg', params, curves: editorStore.getState().curves }], activeIndex: 0 });
  const state = editorStore.getState();
  const options: UseCameraProfilesAndExportOptions = {
    afterFrame: null, paramsRef: {current:params}, invalidateRecipeCaches: vi.fn(), compareMode: 'none', compareModeRef: { current: 'none' },
    photoEpoch: { current: 7 }, nativeReadyEpoch: { current: 7 },
    dcpProfilePathRef: { current: '/profiles/a.dcp' }, dcpAmountTimer: { current: null },
    localCurvesRef: { current: {} }, customMaskUiRef: { current: state.customMaskUi }, runAiRef: { current: null },
    renderQueue: { clear: vi.fn() }, comparisonFrames: { clear: vi.fn() }, setDcpProfilePath: vi.fn(),
    setOriginalHist: vi.fn(), refreshDcpProfiles: vi.fn(), commitState: vi.fn(), scheduleRender: vi.fn(), showToast: vi.fn(),
  };
  const liquifyCommand = vi.fn().mockResolvedValue('{"state":null}');
  const repairCommand = vi.fn().mockResolvedValue('{"state":"saved-repair"}');
  const exportEnqueue = vi.fn().mockResolvedValue({ items: [], activeCount: 1, doneCount: 0, errorCount: 0 });
  vi.stubGlobal('window', { pixelmaster: { liquifyCommand, repairCommand, exportEnqueue } });
  return { params, options, liquifyCommand, repairCommand, exportEnqueue, hook: useCameraProfilesAndExport(options) };
}
const request = { format: 'exr', quality: 95, scope: 'current', dirMode: 'photoSubdir', customDir: '' } as const;
beforeEach(() => editorStore.reset());
afterEach(() => {setPointerActive(false);vi.unstubAllGlobals();});
describe('export caller snapshot boundary', () => {
  it('analysis completion renders the latest drag without committing stale formal parameters', async () => {
    const state=setup();const live={...state.params,exposure:1.7};
    window.pixelmaster.analyzePhoto=vi.fn(async()=>{
      state.options.paramsRef.current=live;
      return {sourceWidth:32,sourceHeight:32,proxyWidth:32,proxyHeight:32,facesCount:0,posesCount:0,hasMasks:true,fromCache:false,warnings:[]};
    });
    setPointerActive(true);await state.hook.handleRunAiAnalysis();
    expect(state.options.invalidateRecipeCaches).toHaveBeenCalledOnce();
    expect(state.options.scheduleRender).toHaveBeenCalledWith(live,editorStore.getState().curves,'none',{},false);
    expect(editorStore.getState().params).toBe(state.params);
  });
  it.each(['liquifyCommand', 'repairCommand'] as const)('blocks enqueue when %s snapshot fails', async (method) => {
    const s = setup(); s[method].mockRejectedValueOnce(new Error('native state snapshot failed'));
    await s.hook.handleExport(request);
    expect(s.exportEnqueue).not.toHaveBeenCalled();
    expect(editorStore.getState().errorMsg).toContain('native state snapshot failed');
  });
  it('rejects missing state and photo switch instead of exporting stale edits', async () => {
    const s = setup(); s.repairCommand.mockResolvedValueOnce('{}');
    await s.hook.handleExport(request); expect(s.exportEnqueue).not.toHaveBeenCalled();
    s.liquifyCommand.mockImplementationOnce(async () => { s.options.photoEpoch.current++; return '{"state":null}'; });
    await s.hook.handleExport(request); expect(s.exportEnqueue).not.toHaveBeenCalled();
    expect(editorStore.getState().errorMsg).toContain('切换了原图');
  });
  it('freezes recipe, curves, DCP and masks before awaiting native manual state', async () => {
    const s = setup(); const originalCurves = JSON.stringify(editorStore.getState().curves);
    s.liquifyCommand.mockImplementationOnce(async () => {
      s.params.exposure = 99; editorStore.getState().curves[0][0][1] = 0.9;
      s.options.dcpProfilePathRef.current = '/profiles/changed.dcp';
      s.options.customMaskUiRef.current.document.slots[0].visible = false;
      return '{"state":null}';
    });
    await s.hook.handleExport(request);
    const job = (s.exportEnqueue.mock.calls[0][0] as ExportJobInput[])[0];
    expect(JSON.parse(job.paramsJson).exposure).toBe(0.5);
    expect(job.curvesJson).toBe(originalCurves); expect(job.dcpProfilePath).toBe('/profiles/a.dcp');
    expect(JSON.parse(job.customMasksDocJson!).slots[0].visible).toBe(true);
    expect(job.manualRepair).toBe('saved-repair'); expect(job.format).toBe('exr');
  });
});
