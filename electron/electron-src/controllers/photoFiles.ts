import fs from 'node:fs';
import path from 'node:path';

export const PHOTO_EXTENSIONS = new Set([
  '.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2',
  '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp',
]);

export const PHOTO_FILTER_EXTENSIONS = [
  'arw', 'nef', 'cr2', 'cr3', 'dng', 'raf', 'orf', 'rw2',
  'jpg', 'jpeg', 'png', 'tif', 'tiff', 'webp',
];

export function collectPhotoFiles(dir: string): string[] {
  const results: string[] = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (entry.name.startsWith('.')) continue;
      const fullPath = path.join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
      } else if (entry.isFile() && PHOTO_EXTENSIONS.has(path.extname(entry.name).toLowerCase())) {
        results.push(fullPath);
      }
    }
  }
  return results.sort();
}
