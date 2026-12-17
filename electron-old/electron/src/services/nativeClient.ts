import type { LiveGpuWarpGrid } from '../components/CanvasViewport';
import type { RenderVersion } from '../../shared/renderProtocol';
import type { AdjustParams, CropSettings, LocalOverlayFrame } from '../types/editor';

export type LiquifyDabPayload = {
  mode: 'push' | 'pushLeft' | 'reconstruct' | 'smooth' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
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
  | { action: 'beginSession'; crop?: CropSettings }
  | { action: 'commitSession' }
  | { action: 'cancelSession' }
  | { action: 'beginStroke'; crop?: CropSettings }
  | { action: 'dab'; dab: LiquifyDabPayload; crop?: CropSettings }
  | { action: 'dabs'; dabs: LiquifyDabPayload[]; crop?: CropSettings }
  | { action: 'setPinEdges'; pinEdges: boolean }
  | { action: 'setCompare'; held: boolean }
  | { action: 'freezeFace' | 'freezeOrgans' | 'freezeBackground' | 'freezePerson'; params: AdjustParams; sourcePath: string }
  | { action: 'invertFreeze' }
  | { action: 'clearFreeze' }
  | { action: 'scaleWarp'; factor: number }
  | { action: 'undo' }
  | { action: 'redo' }
  | { action: 'reset' }
  | { action: 'exportState' }
  | { action: 'importState'; state: string | null; crop?: CropSettings }
  | { action: 'status' };

export interface LiquifyCommandResult {
  active: boolean;
  hasFreeze: boolean;
  canUndo: boolean;
  canRedo: boolean;
  undoDepth?: number;
  redoDepth?: number;
  applied?: boolean;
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
  | { action: 'addStroke'; stroke: RepairStrokePayload; crop?: CropSettings }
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
  undoDepth?: number;
  redoDepth?: number;
  applied?: boolean;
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
    ...(typeof st.undoDepth === 'number' ? { undoDepth: st.undoDepth } : {}),
    ...(typeof st.redoDepth === 'number' ? { redoDepth: st.redoDepth } : {}),
    ...(typeof st.applied === 'boolean' ? { applied: st.applied } : {}),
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
    ...(typeof st.undoDepth === 'number' ? { undoDepth: st.undoDepth } : {}),
    ...(typeof st.redoDepth === 'number' ? { redoDepth: st.redoDepth } : {}),
    ...(typeof st.applied === 'boolean' ? { applied: st.applied } : {}),
    revision: Number(st.revision ?? 0),
    state: st.state === undefined ? undefined : (st.state as string | null),
  };
}

/**
 * Strongly-typed facade over Electron's `window.pixelmaster` JSON command channels.
 * Eliminates raw `JSON.stringify` / `JSON.parse` primitive obsession from React hooks.
 */
export const nativeClient = {
  async getLocalOverlay(
    mask: number, semantic: number, params: AdjustParams, version: RenderVersion, sourcePath: string,
  ): Promise<LocalOverlayFrame | null> {
    const paramsJson = JSON.stringify(params);
    const paramsGeometry: AdjustParams = JSON.parse(paramsJson);
    const request = { ...version, paramsJson, sourcePath };
    const frame = await window.pixelmaster.getLocalOverlay(mask, semantic, request);
    if (!frame) return null;
    if (frame.paramsJson !== paramsJson || frame.photoEpoch !== version.photoEpoch ||
        frame.geometryRevision !== version.geometryRevision) {
      throw new Error('Local overlay response does not match its projection request');
    }
    return { ...frame, paramsGeometry };
  },

  async getCustomMaskOverlay(
    docJson: string, slot: number, params: AdjustParams, version: RenderVersion, sourcePath: string,
  ): Promise<LocalOverlayFrame | null> {
    if (!window.pixelmaster.getCustomMaskOverlay) return null;
    const paramsJson = JSON.stringify(params);
    const paramsGeometry: AdjustParams = JSON.parse(paramsJson);
    const request = { ...version, paramsJson, sourcePath };
    const frame = await window.pixelmaster.getCustomMaskOverlay(docJson, slot, request);
    if (!frame) return null;
    if (frame.paramsJson !== paramsJson || frame.photoEpoch !== version.photoEpoch ||
        frame.geometryRevision !== version.geometryRevision) {
      throw new Error('Custom mask overlay response does not match its projection request');
    }
    return { ...frame, paramsGeometry };
  },

  async pickCustomMaskSample(nx: number, ny: number, params: AdjustParams): Promise<[number, number, number, number] | null> {
    if (!window.pixelmaster.pickCustomMaskSample) return null;
    const res = await window.pixelmaster.pickCustomMaskSample(nx, ny, JSON.stringify(params));
    if (!Array.isArray(res) || res.length < 4) return null;
    return [res[0], res[1], res[2], res[3]];
  },

  async liquify(cmd: LiquifyCommand): Promise<LiquifyCommandResult> {
    const raw = await window.pixelmaster.liquifyCommand(JSON.stringify(cmd));
    return parseLiquifyResult(raw);
  },

  async liquifyFreezeOverlay(params: AdjustParams, version: RenderVersion, sourcePath: string): Promise<LocalOverlayFrame | null> {
    const paramsJson = JSON.stringify(params);
    const frame = await window.pixelmaster.liquifyFreezeOverlay({ ...version, paramsJson, sourcePath });
    if (!frame) return null;
    if (frame.paramsJson !== paramsJson || frame.photoEpoch !== version.photoEpoch ||
      frame.geometryRevision !== version.geometryRevision) throw new Error('Liquify overlay identity mismatch');
    return { ...frame, paramsGeometry: JSON.parse(paramsJson) };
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
