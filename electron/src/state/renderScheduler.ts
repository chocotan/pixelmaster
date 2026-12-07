type RenderRequest = {
  kind: 'preview' | 'region';
  epoch: number;
  run: () => Promise<void>;
  onError?: (error: unknown) => void;
  onDrop?: () => void;
};

export function createRenderScheduler(
  getEpoch: () => number,
  onIdle: () => void,
  onCancelInFlight?: () => void,
) {
  let inFlight = false;
  let pending: RenderRequest | null = null;
  let settleTimer: ReturnType<typeof setTimeout> | null = null;

  async function drain() {
    if (inFlight) return;
    inFlight = true;
    try {
      while (pending) {
        const request = pending;
        pending = null;
        if (request.epoch !== getEpoch()) {
          request.onDrop?.();
          continue;
        }
        try {
          await request.run();
        } catch (error) {
          const msg = String(error).toLowerCase();
          if (msg.includes('cancelled') || msg.includes('canceled')) {
            continue;
          }
          if (request.epoch === getEpoch()) request.onError?.(error);
        }
      }
    } finally {
      inFlight = false;
      onIdle();
    }
  }

  function cancelSettled() {
    if (settleTimer !== null) clearTimeout(settleTimer);
    settleTimer = null;
  }

  return {
    enqueue(request: RenderRequest) {
      if (request.epoch !== getEpoch()) {
        request.onDrop?.();
        return;
      }
      // A tile must never displace a pending preview of the current photo.
      if (request.kind === 'region' && pending?.kind === 'preview' && pending.epoch === request.epoch) {
        request.onDrop?.();
        return;
      }
      if (pending && pending !== request) {
        pending.onDrop?.();
      }
      pending = request;
      // NEVER cancel an in-flight preview render on the same photo: Halide cannot
      // abort mid-kernel, so late cancellation only discards a completed frame and
      // starves the viewport into a 0 FPS freeze during continuous slider dragging.
      // Instead, let the in-flight frame paint and immediately drain `pending` next.
      // `onCancelInFlight` is reserved for photo switches (`clear()`).
      void drain();
    },
    cancelSettled,
    settle(epoch: number, render: () => void, delayMs = 140) {
      if (epoch !== getEpoch()) return;
      cancelSettled();
      settleTimer = setTimeout(() => {
        if (epoch !== getEpoch()) return;
        settleTimer = null;
        render();
      }, delayMs);
    },
    clear() {
      const prev = pending;
      pending = null;
      prev?.onDrop?.();
      cancelSettled();
      if (inFlight) {
        onCancelInFlight?.();
      }
    },
  };
}
