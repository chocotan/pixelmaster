import { afterEach, describe, expect, it, vi } from 'vitest';
import { createPresentationAck } from '../components/canvas/presentationAck';

function setup() {
  const frames = new Map<number, FrameRequestCallback>();
  let nextFrame = 0;
  const raf = vi.fn((callback: FrameRequestCallback) => {
    frames.set(++nextFrame, callback);
    return nextFrame;
  });
  const cancel = vi.fn((id: number) => { frames.delete(id); });
  vi.stubGlobal('requestAnimationFrame', raf);
  vi.stubGlobal('cancelAnimationFrame', cancel);
  const gl = {
    SYNC_GPU_COMMANDS_COMPLETE: 0x9117,
    ALREADY_SIGNALED: 0x911a,
    TIMEOUT_EXPIRED: 0x911b,
    CONDITION_SATISFIED: 0x911c,
    WAIT_FAILED: 0x911d,
    fenceSync: vi.fn((): WebGLSync | null => ({} as WebGLSync)),
    flush: vi.fn(),
    clientWaitSync: vi.fn((): number => 0x911b),
    deleteSync: vi.fn(),
    isContextLost: vi.fn(() => false),
  };
  const canvas = { isConnected: true };
  const traces = new Set([1, 2]);
  const complete = vi.fn((traceId: number) => { traces.delete(traceId); });
  const failed = vi.fn();
  const ack = createPresentationAck((id) => traces.has(id), complete, failed);
  return {
    ack, gl, canvas, frames, raf, cancel, complete, failed, traces,
    enqueue: (id = 1) => ack.enqueue(id, gl as unknown as WebGL2RenderingContext, canvas as HTMLCanvasElement),
    frame: () => {
      const callbacks = [...frames.values()];
      frames.clear();
      callbacks.forEach((callback) => callback(0));
    },
  };
}

afterEach(() => vi.unstubAllGlobals());

describe('canvas GPU presentation acknowledgement', () => {
  it('retains the first fence and RAF when the same trace is drawn repeatedly before polling', () => {
    const h = setup();
    expect(h.enqueue()).toBe(true);
    const firstFrame = [...h.frames.entries()];
    for (let i = 0; i < 20; i++) expect(h.enqueue()).toBe(false);
    expect([...h.frames.entries()]).toEqual(firstFrame);
    expect(h.gl.fenceSync).toHaveBeenCalledExactlyOnceWith(h.gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    expect(h.gl.flush).toHaveBeenCalledTimes(1);
    expect(h.gl.deleteSync).not.toHaveBeenCalled();
    expect(h.cancel).not.toHaveBeenCalled();
    expect(h.complete).not.toHaveBeenCalled();
    h.ack.dispose();
  });

  it.each(['ALREADY_SIGNALED', 'CONDITION_SATISFIED'] as const)(
    'survives repeated timeouts and redraws, then completes once on %s in RAF', (ready) => {
      const h = setup();
      h.enqueue();
      const fence = h.gl.fenceSync.mock.results[0].value;
      for (let i = 0; i < 3; i++) {
        expect(h.enqueue()).toBe(false);
        h.frame();
        expect(h.frames.size).toBe(1);
        expect(h.complete).not.toHaveBeenCalled();
        expect(h.gl.deleteSync).not.toHaveBeenCalled();
      }
      h.gl.clientWaitSync.mockReturnValue(h.gl[ready]);
      expect(h.complete).not.toHaveBeenCalled();
      h.frame();
      expect(h.complete).toHaveBeenCalledExactlyOnceWith(1);
      expect(h.gl.fenceSync).toHaveBeenCalledTimes(1);
      expect(h.gl.deleteSync).toHaveBeenCalledExactlyOnceWith(fence);
      expect(h.gl.clientWaitSync.mock.calls).toEqual(Array(4).fill([fence, 0, 0]));
      expect(h.enqueue()).toBe(false);
      h.frame();
      h.ack.dispose();
      expect(h.complete).toHaveBeenCalledTimes(1);
      expect(h.gl.deleteSync).toHaveBeenCalledTimes(1);
      expect(h.frames.size).toBe(0);
    },
  );

  it('releases a failed fence without completing and permits a later valid submission', () => {
    const h = setup();
    h.gl.clientWaitSync.mockReturnValue(h.gl.WAIT_FAILED);
    h.enqueue();
    h.frame();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(1);
    expect(h.frames.size).toBe(0);
    expect(h.traces.has(1)).toBe(true);
    expect(h.failed).toHaveBeenCalledExactlyOnceWith(1);
    h.gl.clientWaitSync.mockReturnValue(h.gl.CONDITION_SATISFIED);
    expect(h.enqueue()).toBe(true);
    h.frame();
    expect(h.complete).toHaveBeenCalledExactlyOnceWith(1);
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(2);
  });

  it('does not treat a missing fence as GPU completion', () => {
    const h = setup();
    h.gl.fenceSync.mockReturnValueOnce(null);
    expect(h.enqueue()).toBe(false);
    h.frame();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.gl.clientWaitSync).not.toHaveBeenCalled();
    expect(h.raf).not.toHaveBeenCalled();
    expect(h.gl.deleteSync).not.toHaveBeenCalled();
    expect(h.failed).toHaveBeenCalledExactlyOnceWith(1);
    h.gl.clientWaitSync.mockReturnValue(h.gl.ALREADY_SIGNALED);
    expect(h.enqueue()).toBe(true);
    h.frame();
    expect(h.complete).toHaveBeenCalledExactlyOnceWith(1);
  });

  it.each(['TIMEOUT_EXPIRED', 'ALREADY_SIGNALED'] as const)(
    'does not complete a lost context even when waiting returns %s', (status) => {
      const h = setup();
      h.enqueue();
      h.gl.isContextLost.mockReturnValue(true);
      h.gl.clientWaitSync.mockReturnValue(h.gl[status]);
      h.frame();
      expect(h.complete).not.toHaveBeenCalled();
      expect(h.gl.deleteSync).toHaveBeenCalledTimes(1);
      expect(h.frames.size).toBe(0);
      expect(h.enqueue()).toBe(false);
      expect(h.gl.fenceSync).toHaveBeenCalledTimes(1);
    },
  );

  it('requires a connected canvas and a still-pending trace at confirmation', () => {
    const h = setup();
    h.gl.clientWaitSync.mockReturnValue(h.gl.CONDITION_SATISFIED);
    h.enqueue(1);
    h.enqueue(2);
    h.canvas.isConnected = false;
    h.frame();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(2);
    h.canvas.isConnected = true;
    h.enqueue(1);
    h.traces.delete(1);
    h.frame();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(3);
    expect(h.frames.size).toBe(0);
  });

  it('keeps independent traces waiting on their own submissions', () => {
    const h = setup();
    h.enqueue(1);
    h.enqueue(2);
    const firstFence = h.gl.fenceSync.mock.results[0].value;
    h.gl.clientWaitSync.mockImplementation((fence?: WebGLSync) =>
      fence === firstFence ? h.gl.CONDITION_SATISFIED : h.gl.TIMEOUT_EXPIRED);
    h.frame();
    expect(h.complete).toHaveBeenCalledExactlyOnceWith(1);
    expect(h.frames.size).toBe(1);
    expect(h.enqueue(2)).toBe(false);
    h.gl.clientWaitSync.mockReturnValue(h.gl.CONDITION_SATISFIED);
    h.frame();
    expect(h.complete.mock.calls).toEqual([[1], [2]]);
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(2);
  });

  it('does not invalidate a draw for a trace retired before a failed wait', () => {
    const h = setup();
    h.enqueue();
    h.traces.delete(1);
    h.gl.clientWaitSync.mockReturnValue(h.gl.WAIT_FAILED);
    h.frame();
    expect(h.failed).not.toHaveBeenCalled();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.gl.deleteSync).toHaveBeenCalledTimes(1);
    expect(h.frames.size).toBe(0);
  });

  it.each(['CONDITION_SATISFIED', 'WAIT_FAILED'] as const)(
    'disposes all fences and RAFs, ignoring late %s callbacks and submissions after unmount', (status) => {
    const h = setup();
    h.enqueue(1);
    h.enqueue(2);
    h.frame();
    const lateCallbacks = [...h.frames.values()];
    const rafIds = [...h.frames.keys()];
    h.ack.dispose();
    h.ack.dispose();
    expect(h.cancel.mock.calls).toEqual(rafIds.map((id) => [id]));
    expect(h.gl.deleteSync.mock.calls).toEqual(h.gl.fenceSync.mock.results.map(({ value }) => [value]));
    h.gl.clientWaitSync.mockClear().mockReturnValue(h.gl[status]);
    lateCallbacks.forEach((callback) => callback(0));
    expect(h.gl.clientWaitSync).not.toHaveBeenCalled();
    expect(h.complete).not.toHaveBeenCalled();
    expect(h.failed).not.toHaveBeenCalled();
    expect(h.enqueue()).toBe(false);
    expect(h.gl.fenceSync).toHaveBeenCalledTimes(2);
    expect(h.frames.size).toBe(0);
  });
});
