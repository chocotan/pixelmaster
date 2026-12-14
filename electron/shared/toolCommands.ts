import type { CropSettings } from './recipe';

export interface LiquifyImportStateCommand {
  action: 'importState';
  state: string | null;
  crop?: CropSettings;
}

export interface RepairImportStateCommand {
  action: 'importState';
  state: string | null;
}

export function isCropSettings(value: unknown): value is CropSettings {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
  const c = value as Record<string, unknown>;
  const r = c.rect as Record<string, unknown> | undefined;
  return Boolean(
    r &&
    typeof r === 'object' &&
    typeof r.x === 'number' &&
    typeof r.y === 'number' &&
    typeof r.width === 'number' &&
    typeof r.height === 'number' &&
    typeof c.quarterTurns === 'number' &&
    typeof c.straighten === 'number' &&
    typeof c.flipH === 'boolean' &&
    typeof c.flipV === 'boolean',
  );
}

/** Shared desktop command constructor for restoring liquify state with target crop context. */
export function buildLiquifyImportCommand(
  state: string | null,
  crop?: CropSettings | null,
): LiquifyImportStateCommand {
  return crop ? { action: 'importState', state, crop } : { action: 'importState', state };
}

/** Shared desktop command constructor for restoring repair state. */
export function buildRepairImportCommand(state: string | null): RepairImportStateCommand {
  return { action: 'importState', state };
}
