import type { AIContext } from "../types";

/**
 * Stable-identity active-target resolution (pure helpers).
 *
 * `activeInstanceId` is the persistent selection authority; `activeFace` is the
 * legacy detector-order index the engine still consumes. 255 = 后端“禁用/未匹配”
 * 哨兵：stable target 在当前 faces 中 resolve 不到时传入，绝不自动回落到 -1（所有人）。
 */
export const DISABLED_ACTIVE_FACE = 255;

/**
 * Resolve the legacy face index for the current render request.
 * - stableId !== null: find the face carrying that instanceId; missing => 255.
 * - stableId === null: legacy index pass-through (旧工程无稳定身份).
 */
export function resolveActiveTarget(
  ai: AIContext | null,
  stableId: string | null,
  legacyIndex: number,
): number {
  if (stableId !== null) {
    const index = ai?.faces.findIndex((f) => f.instanceId === stableId) ?? -1;
    return index >= 0 ? index : DISABLED_ACTIVE_FACE;
  }
  return legacyIndex;
}

/** instanceId of the face at a legacy index; null when unavailable. */
export function faceInstanceIdAt(ai: AIContext | null, index: number): string | null {
  if (!ai || index < 0 || index >= ai.faces.length) return null;
  return ai.faces[index]?.instanceId ?? null;
}
