import type { AdjustParams } from '../types/editor';

export function comparisonFrameKey(epoch: number, params: AdjustParams, edge: number, dcpPath: string | null): string {
  // SDK neutral_compare preserves crop/rotate/zoom and the selected DCP only.
  const c = params.crop;
  return JSON.stringify([epoch, c.rect.x, c.rect.y, c.rect.width, c.rect.height,
    c.quarterTurns, c.straighten, c.flipH, c.flipV, params.rotate, params.zoom,
    dcpPath, dcpPath ? Math.round(Math.max(0, Math.min(200, params.profileAmount))) : null, edge]);
}

export function createComparisonFrameCache<T>() {
  let current: { key: string; frame?: T; pending?: Promise<T>; urgent: boolean; temporary: boolean } | null = null;
  return {
    clear() { current = null; },
    releaseTemporary() { if (current?.temporary) current = null; },
    peek(key: string): T | undefined { return current?.key === key ? current.frame : undefined; },
    prepare(key: string, load: () => Promise<T>, urgent = false,
      { temporary = false, accept }: { temporary?: boolean; accept?: (frame: T) => boolean } = {}): Promise<T> {
      if (current?.key === key) {
        if (!temporary) current.temporary = false;
        if (current.frame !== undefined) return Promise.resolve(current.frame);
        if (current.pending && (!urgent || current.urgent)) return current.pending;
      }
      const entry: NonNullable<typeof current> = { key, urgent, temporary };
      current = entry;
      entry.pending = load().then(frame => {
        if (current === entry) {
          if (accept && !accept(frame)) current = null;
          else { entry.frame = frame; entry.pending = undefined; }
        }
        return frame;
      }, error => {
        if (current === entry) current = null;
        throw error;
      });
      return entry.pending;
    },
  };
}
