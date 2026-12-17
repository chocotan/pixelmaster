import fs from 'node:fs';
import path from 'node:path';
import { setImmediate } from 'node:timers/promises';
import { parentPort, Worker, workerData } from 'node:worker_threads';

export const PHOTO_EXTENSIONS = new Set([
  '.arw', '.nef', '.cr2', '.cr3', '.dng', '.raf', '.orf', '.rw2',
  '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp',
]);

export const PHOTO_FILTER_EXTENSIONS = [
  'arw', 'nef', 'cr2', 'cr3', 'dng', 'raf', 'orf', 'rw2',
  'jpg', 'jpeg', 'png', 'tif', 'tiff', 'webp',
];

let scanTail = Promise.resolve();

export function collectPhotoFiles(dir: string): Promise<string[]> {
  const scan = scanTail.then(() => startScan(dir));
  scanTail = scan.then(() => {}, () => {});
  return scan;
}

async function readDirectory(dir: string) {
  const entries = await fs.promises.readdir(dir, { withFileTypes: true }).catch(() => []);
  const directories: string[] = [];
  const files: string[] = [];
  // Dirent methods do not survive structured cloning. Yield while splitting a large root.
  for (let i = 0; i < entries.length; i++) {
    if (i && i % 2048 === 0) await setImmediate();
    const entry = entries[i];
    if (entry.name.startsWith('.')) continue;
    if (entry.isDirectory()) directories.push(entry.name);
    else if (entry.isFile()) files.push(entry.name);
  }
  return { directories, files };
}

async function startScan(dir: string): Promise<string[]> {
  const root = await readDirectory(dir);
  if (!root.directories.length && !root.files.length) return [];
  return new Promise((resolve, reject) => {
    const worker = new Worker(__filename, { workerData: { photoDirectory: dir, root } });
    let files: string[] | undefined;
    let failure: Error | undefined;
    worker.once('message', (result) => { files = result; });
    worker.once('error', (error) => { failure = error; });
    worker.once('exit', (code) => {
      if (code === 0 && files) resolve(files);
      else reject(failure ?? new Error(`Photo scan exited without a result (${code})`));
    });
  });
}

async function scanDirectory(dir: string, root: Awaited<ReturnType<typeof readDirectory>>) {
  const results: string[] = [];
  const stack = [dir];
  while (stack.length > 0) {
    const current = stack.pop()!;
    const entries = current === dir ? root : await readDirectory(current);
    for (const name of entries.directories) stack.push(path.join(current, name));
    for (const name of entries.files) {
      if (PHOTO_EXTENSIONS.has(path.extname(name).toLowerCase())) results.push(path.join(current, name));
    }
  }
  return results.sort();
}

if (parentPort && typeof workerData?.photoDirectory === 'string') {
  const port = parentPort;
  void scanDirectory(workerData.photoDirectory, workerData.root).then((files) => port.postMessage(files));
}
