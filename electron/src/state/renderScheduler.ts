type RenderRequest = {
  kind: 'preview' | 'region';
  epoch: number;
  run: () => Promise<void>;
  onError?: (error: unknown) => void;
};

export function createRenderScheduler(getEpoch: () => number, onIdle: () => void) {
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
        if (request.epoch !== getEpoch()) continue;
        try {
          await request.run();
        } catch (error) {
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
      if (request.epoch !== getEpoch()) return;
      // A tile must never displace a pending preview of the current photo.
      if (request.kind === 'region' && pending?.kind === 'preview' && pending.epoch === request.epoch) return;
      pending = request;
      void drain();
    },
    cancelSettled,
    settle(epoch: number, render: () => void) {
      if (epoch !== getEpoch()) return;
      cancelSettled();
      settleTimer = setTimeout(() => {
        if (epoch !== getEpoch()) return;
        settleTimer = null;
        render();
      }, 140);
    },
    clear() {
      pending = null;
      cancelSettled();
    },
  };
}
