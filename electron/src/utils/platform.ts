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

/** Extract parent directory preserving the path's native separator style. */
export function pathDirname(filePath: string): string {
  const winSep = filePath.includes('\\') && !filePath.includes('/');
  const normalized = filePath.replace(/\\/g, '/').replace(/\/+$/, '');
  const idx = normalized.lastIndexOf('/');
  if (idx < 0) return '';
  const dir = idx === 0 ? '/' : normalized.slice(0, idx);
  return winSep ? dir.replace(/\//g, '\\') : dir;
}

/** Join directory + child segments using the base directory's separator style. */
export function pathJoin(baseDir: string, ...parts: string[]): string {
  const winSep = baseDir.includes('\\') && !baseDir.includes('/');
  const sep = winSep ? '\\' : '/';
  const cleanBase = baseDir.replace(/[\\/]+$/, '');
  const cleanParts = parts
    .map((p) => p.replace(/^[\\/]+|[\\/]+$/g, ''))
    .filter((p) => p.length > 0);
  if (!cleanBase) return cleanParts.join(sep);
  return [cleanBase, ...cleanParts].join(sep);
}
