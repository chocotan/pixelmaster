import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  activeEditTransaction,
  beginEdit,
  beginInteraction,
  cancelEdit,
  commitEdit,
  currentTraceId,
  forkRenderTrace,
  getEditTransaction,
  isPointerActive,
  isTracePending,
  markInteraction,
  markTraceUiPaint,
  markViewportExact,
  observeInteractions,
  setPointerActive,
  traceIpc,
  traceVisual,
  updateEdit,
  visualTraceId,
} from '../state/interactionTrace';

const logEvent = vi.fn();
afterEach(() => { setPointerActive(false); vi.unstubAllGlobals(); vi.restoreAllMocks(); logEvent.mockClear(); });
function setup() { vi.stubGlobal('window', { pixelmaster: { logEvent } }); }
describe('interaction presentation coordinator', () => {
  it('logs only a canvas-submitted trace and correlates the visual instead of the newest input', async () => {
    setup();
    const first=beginInteraction('pointer_down','磨皮','skinSmooth');
    const frame=await traceIpc(first,async () => ({ timings: { ortMs: 12, cacheStatus: 'miss' } }));
    markTraceUiPaint(first);
    expect(logEvent).not.toHaveBeenCalled();
    beginInteraction('drag_input','磨皮','skinSmooth');
    expect(visualTraceId(frame)).toBe(first);
    expect(currentTraceId()).not.toBe(first);
    markInteraction(first,{ tGlDrawMs: performance.now(), texUploadMs: 1, glDrawMs: 2 });
    const observer=vi.fn();const unsubscribe=observeInteractions(observer);
    markTraceUiPaint(first);markTraceUiPaint(first);
    expect(logEvent).toHaveBeenCalledTimes(1);
    expect(observer).toHaveBeenCalledTimes(1);
    expect(window.__pmPerfLastTrace).toMatchObject({traceId:first,field:'skinSmooth',ortMs:12,cacheStatus:'miss'});
    unsubscribe();
  });
  it('keeps later quality upgrades linked to the input without inheriting stale timestamps', () => {
    setup();
    const nowSpy = vi.spyOn(performance, 'now');
    nowSpy.mockReturnValue(1000);
    const parent = beginInteraction('drag_input', '磨皮', 'skinSmooth');
    nowSpy.mockReturnValue(1020);
    markInteraction(parent, { photoEpoch: 3, recipeRevision: 8, geometryRevision: 2, tIpcStartMs: 1, tGlDrawMs: 1020 });
    markTraceUiPaint(parent);

    // Minutes later a background/upgrade trace forks from current context:
    nowSpy.mockReturnValue(181020);
    const child = forkRenderTrace('region_tile', 3);
    expect(child).not.toBe(parent);
    expect(isTracePending(child)).toBe(true);
    nowSpy.mockReturnValue(181050);
    markInteraction(child, { tGlDrawMs: 181050 });
    markTraceUiPaint(child);
    expect(window.__pmPerfLastTrace).toMatchObject({
      traceId: child,
      parentTraceId: parent,
      photoEpoch: 3,
      recipeRevision: 8,
      renderMode: 'region_tile',
    });
    expect(window.__pmPerfLastTrace?.tIpcStartMs).toBeUndefined();
    expect(window.__pmPerfLastTrace?.inputToUiMs).toBeUndefined();
    expect(window.__pmPerfLastTrace?.clickToUiMs).toBe(30);
    expect(forkRenderTrace('region_tile', 4)).toBeUndefined();
  });

  it('keeps original input clocks on the authoritative child after prediction is presented', () => {
    setup();
    const now = vi.spyOn(performance, 'now');
    now.mockReturnValue(100);
    const parent = beginInteraction('pointer_up', '曝光', 'exposure');
    markInteraction(parent, { tInputEventMs: 95 });
    now.mockReturnValue(110);
    const child = forkRenderTrace('viewport_exact', undefined, { inputTraceId: parent });
    markInteraction(parent, { tGlDrawMs: 111 });
    now.mockReturnValue(115);
    markTraceUiPaint(parent);
    now.mockReturnValue(180);
    markViewportExact(child);
    markInteraction(child, { tGlDrawMs: 179 });
    markTraceUiPaint(child);
    expect(window.__pmPerfLastTrace).toMatchObject({
      traceId: child, parentTraceId: parent, viewportExact: true,
      tClickMs: 100, inputToUiMs: 80, inputEventToUiMs: 85, dispatchMs: 10,
    });
    expect(logEvent).toHaveBeenCalledTimes(2);
  });

  it('tracks EditTransaction milestones and deduplicates repeated commits/cancels', () => {
    setup();
    const nowSpy = vi.spyOn(performance, 'now');
    nowSpy.mockReturnValue(500);
    const txId = beginEdit('pointer_down', '曝光', 'exposure', 0);
    expect(activeEditTransaction()?.transactionId).toBe(txId);

    nowSpy.mockReturnValue(510);
    const dragTrace = updateEdit(txId, 1.25, 'drag_input');
    nowSpy.mockReturnValue(525);
    markInteraction(dragTrace, { tGlDrawMs: 525 });
    markTraceUiPaint(dragTrace);
    expect(window.__pmPerfLastTrace?.firstFeedbackMs).toBe(15);

    nowSpy.mockReturnValue(600);
    const commitTrace = commitEdit(txId, 1.5, 'pointer_up');
    expect(commitTrace).toBeDefined();
    // Second commit (e.g. pointerup + blur) is deduplicated
    expect(commitEdit(txId, 1.5, 'pointer_up')).toBeUndefined();
    nowSpy.mockReturnValue(640);
    markInteraction(commitTrace, { tGlDrawMs: 640 });
    markTraceUiPaint(commitTrace);
    expect(window.__pmPerfLastTrace?.releaseToCommitMs).toBe(40);

    const tileTrace = forkRenderTrace('region_tile_batch');
    expect(tileTrace).toBeDefined();
    nowSpy.mockReturnValue(690);
    markViewportExact(tileTrace);
    markInteraction(tileTrace, { tGlDrawMs: 690 });
    markTraceUiPaint(tileTrace);
    expect(window.__pmPerfLastTrace?.fullViewportExactMs).toBe(90);
    expect(getEditTransaction(txId)?.exactViewportAtMs).toBe(690);

    nowSpy.mockReturnValue(800);
    const cancelTx = beginEdit('pointer_down', '色温', 'kelvin', 5200);
    updateEdit(cancelTx, 6000, 'drag_input');
    expect(cancelEdit(cancelTx)).toEqual({ cancelled: true, initialValue: 5200 });
    expect(cancelEdit(cancelTx)).toEqual({ cancelled: false });
    expect(forkRenderTrace('settled')).toBeUndefined();
  });
  it('preserves explicit trace identity through immutable texture readiness updates', () => {
    setup();
    const id = beginInteraction('pointer_up', '曝光', 'exposure');
    const slot = traceVisual({ traceId: id, uploadedToGl: false }, id);
    expect(visualTraceId({ ...slot, uploadedToGl: true })).toBe(id);
    const newer = beginInteraction('drag_input', '曝光', 'exposure');
    expect(visualTraceId(traceVisual({ traceId: id }, newer))).toBe(newer);
  });
  it('reports raw input latency separately from the sampled render latency', () => {
    setup();
    const now = vi.spyOn(performance, 'now');
    now.mockReturnValue(100);
    const tx = beginEdit('pointer_down', '曝光', 'exposure', 0);
    now.mockReturnValue(120);
    const trace = updateEdit(tx, 1, 'drag_input', 110);
    now.mockReturnValue(125);
    markInteraction(trace, { tGlDrawMs: 124 });
    markTraceUiPaint(trace);
    expect(window.__pmPerfLastTrace).toMatchObject({ inputToUiMs: 5, inputEventToUiMs: 15, inputQueueMs: 10, firstFeedbackMs: 15 });
    cancelEdit(tx);
  });
  it('keeps pointer active when an older idle transaction cancels after a new pointer down', () => {
    setup();
    const first = beginEdit('pointer_down', '质感磨皮', 'retouchNeutralGray', 0);
    expect(isPointerActive()).toBe(true);
    commitEdit(first, 50, 'pointer_up');
    expect(isPointerActive()).toBe(false);

    const second = beginEdit('pointer_down', '中性灰平整', 'skinSmooth', 0);
    expect(isPointerActive()).toBe(true);
    // Simulates previous slider's late blur / cleanup calling cancelEdit on its closed tx.
    expect(cancelEdit(first)).toEqual({ cancelled: false });
    expect(isPointerActive()).toBe(true);

    commitEdit(second, 40, 'pointer_up');
    expect(isPointerActive()).toBe(false);
  });
  it('reports the first visible feedback even when it arrives only after release', () => {
    setup();
    const now = vi.spyOn(performance, 'now');
    now.mockReturnValue(100);
    const tx = beginEdit('pointer_down', '祛碎发', 'retouchQsf', 0);
    now.mockReturnValue(110);
    updateEdit(tx, 20, 'drag_input', 105);
    now.mockReturnValue(120);
    const committed = commitEdit(tx, 20);
    const native = forkRenderTrace('viewport_exact', undefined, { inputTraceId: committed });
    now.mockReturnValue(180);
    markViewportExact(native);
    markInteraction(native, { tGlDrawMs: 179 });
    markTraceUiPaint(native);
    expect(window.__pmPerfLastTrace).toMatchObject({
      tFirstInputMs: 105, tCommitMs: 120, firstFeedbackMs: 75, fullViewportExactMs: 60,
    });
  });

  it('bounds the public buffer at exactly 300 immutable completed summaries', () => {
    setup();
    const ids:number[]=[];
    for (let i=0;i<305;i++) {
      const id=beginInteraction('click_reset','reset');ids.push(id);
      const visual=traceVisual({});expect(visualTraceId(visual)).toBe(id);
      markInteraction(id,{tGlDrawMs:performance.now()});markTraceUiPaint(id);
    }
    expect(window.__pmPerfTraces).toHaveLength(300);
    expect(window.__pmPerfTraces?.[0].traceId).toBe(ids[5]);
    expect(window.__pmPerfLastTrace?.traceId).toBe(ids.at(-1));
  });
});
