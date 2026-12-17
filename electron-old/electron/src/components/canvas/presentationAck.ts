type PendingPresentation = {
  gl: WebGL2RenderingContext;
  fence: WebGLSync;
  raf: number;
};

/**
 * A signaled GPU fence plus a connected canvas on rAF is a presentation opportunity, not hardware scanout proof.
 * complete retires the trace from isPending's ledger, which also deduplicates draws after completion.
 */
export function createPresentationAck(
  isPending: (traceId: number) => boolean,
  complete: (traceId: number) => void,
  failed: (traceId: number) => void,
) {
  const pending = new Map<number, PendingPresentation>();
  let disposed = false;
  return {
    enqueue(traceId: number, gl: WebGL2RenderingContext, canvas: HTMLCanvasElement): boolean {
      // Keep the first submitted draw's fence; repeated draws must not restart its wait.
      if (disposed || pending.has(traceId) || !isPending(traceId)) return false;
      if (gl.isContextLost()) {
        failed(traceId);
        return false;
      }
      const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (!fence) {
        failed(traceId);
        return false;
      }
      const entry = { gl, fence, raf: 0 };
      const present = () => {
        if (pending.get(traceId) !== entry) return;
        const status = gl.clientWaitSync(fence, 0, 0);
        const connected = canvas.isConnected && !gl.isContextLost();
        if (status === gl.TIMEOUT_EXPIRED && connected) {
          entry.raf = requestAnimationFrame(present);
          return;
        }
        pending.delete(traceId);
        gl.deleteSync(fence);
        if (!isPending(traceId)) return;
        if (connected && (status === gl.ALREADY_SIGNALED || status === gl.CONDITION_SATISFIED)) {
          complete(traceId);
        } else {
          failed(traceId);
        }
      };
      pending.set(traceId, entry);
      gl.flush();
      entry.raf = requestAnimationFrame(present);
      return true;
    },
    dispose() {
      disposed = true;
      for (const { gl, fence, raf } of pending.values()) {
        cancelAnimationFrame(raf);
        gl.deleteSync(fence);
      }
      pending.clear();
    },
  };
}
