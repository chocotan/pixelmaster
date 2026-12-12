import { isPointerActive } from './interactionTrace';

type RenderRequest = {
  kind: 'compare' | 'preview' | 'region';
  epoch: number;
  isCurrent?: () => boolean;
  /** True for long-running background settled renders that interactive edits may preempt. */
  preemptible?: boolean;
  /** True explicitly preempts; false retains the in-flight producer despite foreground priority. */
  preemptInFlight?: boolean;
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
  let inFlightKind: 'compare' | 'preview' | 'region' | null = null;
  let inFlightPreemptible = false;
  let inFlightCancelled = false;
  let pending: RenderRequest | null = null;
  let settleTimer: ReturnType<typeof setTimeout> | null = null;
  const retriedRequests = new WeakSet<RenderRequest>();

  async function drain() {
    if (inFlight) return;
    inFlight = true;
    try {
      while (pending) {
        const request = pending;
        pending = null;
        if (request.epoch !== getEpoch() || request.isCurrent?.() === false) {
          request.onDrop?.();
          continue;
        }
        inFlightKind = request.kind;
        inFlightPreemptible = Boolean(request.preemptible);
        inFlightCancelled = false;
        try {
          await request.run();
        } catch (error) {
          const msg = String(error).toLowerCase();
          if (msg.includes('cancelled') || msg.includes('canceled')) {
            if (
              !pending &&
              request.epoch === getEpoch() &&
              request.isCurrent?.() !== false &&
              !retriedRequests.has(request)
            ) {
              retriedRequests.add(request);
              pending = request;
            }
            continue;
          }
          if (request.epoch === getEpoch()) request.onError?.(error);
        } finally {
          inFlightKind = null;
          inFlightPreemptible = false;
          inFlightCancelled = false;
        }
      }
    } finally {
      inFlight = false;
      inFlightKind = null;
      inFlightPreemptible = false;
      inFlightCancelled = false;
      onIdle();
    }
  }

  function cancelSettled() {
    if (settleTimer !== null) clearTimeout(settleTimer);
    settleTimer = null;
  }

  function preemptHeavy() {
    cancelSettled();
    if (inFlight && inFlightPreemptible && !inFlightCancelled) {
      inFlightCancelled = true;
      onCancelInFlight?.();
    }
  }

  return {
    enqueue(request: RenderRequest) {
      if (request.epoch !== getEpoch() || request.isCurrent?.() === false) {
        request.onDrop?.();
        return;
      }
      if (pending && (pending.epoch !== getEpoch() || pending.isCurrent?.() === false)) {
        const obsolete = pending;
        pending = null;
        obsolete.onDrop?.();
      }
      // A tile must never displace a pending preview or compare of the current photo;
      // a normal preview must never displace an interactive compare request.
      if (
        request.kind === 'region' &&
        (pending?.kind === 'preview' || pending?.kind === 'compare') &&
        pending.epoch === request.epoch
      ) {
        request.onDrop?.();
        return;
      }
      if (request.kind === 'preview' && pending?.kind === 'compare' && pending.epoch === request.epoch) {
        request.onDrop?.();
        return;
      }
      if (pending && pending !== request) {
        pending.onDrop?.();
      }
      pending = request;
      if (
        inFlight &&
        inFlightPreemptible &&
        request.preemptInFlight !== false &&
        (request.preemptInFlight ||
          !request.preemptible ||
          request.kind === 'compare' ||
          (request.kind === 'preview' && inFlightKind === 'region')) &&
        !inFlightCancelled
      ) {
        inFlightCancelled = true;
        onCancelInFlight?.();
      }
      void drain();
    },
    cancelSettled,
    preemptHeavy,
    settle(epoch: number, render: () => void, delayMs = 550) {
      if (epoch !== getEpoch()) return;
      cancelSettled();
      const finish = () => {
        if (epoch !== getEpoch()) { settleTimer = null; return; }
        if (isPointerActive()) { settleTimer = setTimeout(finish, 80); return; }
        settleTimer = null;
        render();
      };
      settleTimer = setTimeout(finish, delayMs);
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
