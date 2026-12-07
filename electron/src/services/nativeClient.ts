import type { LiveGpuWarpGrid } from '../components/CanvasViewport';

export type LiquifyDabPayload = {
  mode: 'push' | 'pushLeft' | 'reconstruct' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
  x: number;
  y: number;
  dx: number;
  dy: number;
  radius: number;
  pressure: number;
  rate: number;
  direction: number;
  pinEdges: boolean;
};

export type LiquifyCommand =
  | { action: 'beginSession' }
  | { action: 'commitSession' }
  | { action: 'cancelSession' }
  | { action: 'beginStroke' }
  | { action: 'dab'; dab: LiquifyDabPayload }
  | { action: 'dabs'; dabs: LiquifyDabPayload[] }
  | { action: 'setPinEdges'; pinEdges: boolean }
  | { action: 'freezeFace' }
  | { action: 'freezeOrgans' }
  | { action: 'freezeBackground' }
  | { action: 'freezePerson' }
  | { action: 'invertFreeze' }
  | { action: 'clearFreeze' }
  | { action: 'scaleWarp'; factor: number }
  | { action: 'undo' }
  | { action: 'redo' }
  | { action: 'reset' }
  | { action: 'exportState' }
  | { action: 'importState'; state: string | null }
  | { action: 'status' };

export interface LiquifyCommandResult {
  active: boolean;
  hasFreeze: boolean;
  canUndo: boolean;
  canRedo: boolean;
  revision: number;
  width?: number;
  height?: number;
  pinEdges?: boolean;
  state?: string | null;
  warning?: string;
}

export interface RepairStrokePayload {
  mode: 'spot' | 'patch' | 'stamp';
  blendMode: 'normal' | 'multiply' | 'screen' | 'darken' | 'lighten';
  points: Array<[number, number]>;
  radius: number;
  feather: number;
  opacity: number;
  sourceOffset?: [number, number];
}

export type RepairCommand =
  | { action: 'addStroke'; stroke: RepairStrokePayload }
  | { action: 'undo' }
  | { action: 'redo' }
  | { action: 'clear' }
  | { action: 'exportState' }
  | { action: 'importState'; state: string | null }
  | { action: 'status' };

export interface RepairCommandResult {
  active: boolean;
  count: number;
  canUndo: boolean;
  canRedo: boolean;
  revision: number;
  state?: string | null;
}

export type AiRemoveCommand =
  | { action: 'status' }
  | { action: 'clearSelection' }
  | {
      action: 'segmentObject';
      points?: Array<{ x: number; y: number; positive: boolean }>;
      box?: [number, number, number, number] | null;
    }
  | { action: 'eraseObject'; dilatePx?: number }
  | { action: 'detectPassersby' }
  | { action: 'previewPasserbySelection'; candidateIds: number[] }
  | { action: 'erasePassersby'; candidateIds: number[]; dilatePx?: number };

export function parseLiquifyResult(raw: string): LiquifyCommandResult {
  const st = JSON.parse(raw) as Record<string, unknown>;
  return {
    active: Boolean(st.active),
    hasFreeze: Boolean(st.hasFreeze),
    canUndo: Boolean(st.canUndo),
    canRedo: Boolean(st.canRedo),
    revision: Number(st.revision ?? 0),
    width: typeof st.width === 'number' ? st.width : undefined,
    height: typeof st.height === 'number' ? st.height : undefined,
    pinEdges: typeof st.pinEdges === 'boolean' ? st.pinEdges : undefined,
    state: st.state === undefined ? undefined : (st.state as string | null),
    warning: typeof st.warning === 'string' ? st.warning : undefined,
  };
}

export function parseRepairResult(raw: string): RepairCommandResult {
  const st = JSON.parse(raw) as Record<string, unknown>;
  return {
    active: Boolean(st.active),
    count: Number(st.count ?? 0),
    canUndo: Boolean(st.canUndo),
    canRedo: Boolean(st.canRedo),
    revision: Number(st.revision ?? 0),
    state: st.state === undefined ? undefined : (st.state as string | null),
  };
}

/**
 * Strongly-typed facade over Electron's `window.pixelmaster` JSON command channels.
 * Eliminates raw `JSON.stringify` / `JSON.parse` primitive obsession from React hooks.
 */
export const nativeClient = {
  async liquify(cmd: LiquifyCommand): Promise<LiquifyCommandResult> {
    const raw = await window.pixelmaster.liquifyCommand(JSON.stringify(cmd));
    return parseLiquifyResult(raw);
  },

  async liquifyFreezeOverlay(): Promise<{ width: number; height: number; rgba: Uint8Array } | null> {
    return window.pixelmaster.liquifyFreezeOverlay();
  },

  async liquifyBaseFrame(): Promise<{ width: number; height: number; rgba: Uint8Array } | null> {
    return window.pixelmaster.liquifyBaseFrame();
  },

  async liquifyWarpGrid(maxEdge = 128): Promise<LiveGpuWarpGrid | null> {
    const raw = await window.pixelmaster.liquifyWarpGrid(maxEdge);
    if (!raw) return null;
    const copy = new Uint8Array(raw.data.byteLength);
    copy.set(raw.data);
    return {
      width: raw.width,
      height: raw.height,
      data: new Float32Array(copy.buffer),
    };
  },

  async repair(cmd: RepairCommand): Promise<RepairCommandResult> {
    const raw = await window.pixelmaster.repairCommand(JSON.stringify(cmd));
    return parseRepairResult(raw);
  },

  async aiRemove(cmd: AiRemoveCommand | Record<string, unknown>): Promise<Record<string, unknown>> {
    const raw = await window.pixelmaster.aiRemoveCommand(JSON.stringify(cmd));
    return JSON.parse(raw) as Record<string, unknown>;
  },
};
