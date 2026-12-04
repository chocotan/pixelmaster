/** Cross-platform path & keyboard modifier utilities for Electron renderer. */

export const isMacPlatform: boolean =
  typeof navigator !== 'undefined' && /mac|darwin/i.test(navigator.platform || navigator.userAgent);

export const MOD_KEY_LABEL: string = isMacPlatform ? '⌘' : 'Ctrl';

export function isModKey(e: Pick<KeyboardEvent, 'ctrlKey' | 'metaKey'>): boolean {
  return isMacPlatform ? e.metaKey : e.ctrlKey;
}

/** Extract filename from both POSIX (`/`) and Windows (`\`) paths. */
export function pathBasename(filePath: string): string {
  const normalized = filePath.replace(/\\/g, '/');
  const idx = normalized.lastIndexOf('/');
  return idx >= 0 ? normalized.slice(idx + 1) : normalized;
}

/** Extract filename without extension from both POSIX and Windows paths. */
export function pathStem(filePath: string, fallback = 'photo'): string {
  const base = pathBasename(filePath);
  if (!base) return fallback;
  return base.replace(/\.[^.]+$/, '') || fallback;
}
