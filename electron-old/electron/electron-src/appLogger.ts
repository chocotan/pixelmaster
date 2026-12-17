import { app } from 'electron';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';

export type LogLevel = 'INFO' | 'WARN' | 'ERROR';

const MAX_LOG_BYTES = 20 * 1024 * 1024; // 20 MB rotation
const MAX_RETAINED_FILES = 7;
const FLUSH_INTERVAL_MS = 250;

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

function pad3(n: number): string {
  return n < 10 ? `00${n}` : n < 100 ? `0${n}` : `${n}`;
}

/** Local ISO-8601 timestamp with exact millisecond precision (e.g. 2026-12-07T10:15:23.418+08:00). */
export function formatTimestampMs(date = new Date()): string {
  const y = date.getFullYear();
  const m = pad2(date.getMonth() + 1);
  const d = pad2(date.getDate());
  const hh = pad2(date.getHours());
  const mm = pad2(date.getMinutes());
  const ss = pad2(date.getSeconds());
  const ms = pad3(date.getMilliseconds());
  const offsetMin = -date.getTimezoneOffset();
  const sign = offsetMin >= 0 ? '+' : '-';
  const absOff = Math.abs(offsetMin);
  const oh = pad2(Math.floor(absOff / 60));
  const om = pad2(absOff % 60);
  return `${y}-${m}-${d}T${hh}:${mm}:${ss}.${ms}${sign}${oh}:${om}`;
}

function formatDateTag(date = new Date()): string {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`;
}

function formatDetail(detail?: Record<string, unknown> | string): string {
  if (!detail) return '';
  if (typeof detail === 'string') return ` ${detail}`;
  const parts: string[] = [];
  for (const [k, v] of Object.entries(detail)) {
    if (v === undefined) continue;
    if (typeof v === 'number') {
      parts.push(`${k}=${Number.isInteger(v) ? v : v.toFixed(2)}`);
    } else if (typeof v === 'boolean' || v === null) {
      parts.push(`${k}=${String(v)}`);
    } else if (typeof v === 'string') {
      const clean = v.replace(/[\r\n]+/g, ' ');
      parts.push(clean.includes(' ') ? `${k}="${clean}"` : `${k}=${clean}`);
    } else {
      parts.push(`${k}=${JSON.stringify(v)}`);
    }
  }
  return parts.length > 0 ? ` ${parts.join(' ')}` : '';
}

class AppLogger {
  private dir: string | null = null;
  private currentDateTag = '';
  private currentFilePath = '';
  private buffer: string[] = [];
  private flushTimer: NodeJS.Timeout | null = null;
  private flushing = false;
  private sessionHeaderWritten = false;
  private backendSummary = 'unknown';

  private resolveLogDir(): string {
    if (this.dir) return this.dir;
    let base: string;
    try {
      base = app?.getPath ? app.getPath('userData') : path.join(os.homedir(), '.pixelmaster');
    } catch {
      base = path.join(os.homedir(), '.pixelmaster');
    }
    this.dir = path.join(base, 'logs');
    fs.mkdirSync(this.dir, { recursive: true });
    return this.dir;
  }

  public getLogsDir(): string {
    return this.resolveLogDir();
  }

  public getCurrentLogFile(): string {
    const dir = this.resolveLogDir();
    const tag = formatDateTag();
    if (tag !== this.currentDateTag || !this.currentFilePath) {
      this.currentDateTag = tag;
      this.currentFilePath = path.join(dir, `pixelmaster-${tag}.log`);
    }
    return this.currentFilePath;
  }

  public setBackendSummary(summary: string): void {
    this.backendSummary = summary;
  }

  private pruneOldLogs(dir: string): void {
    try {
      const files = fs
        .readdirSync(dir)
        .filter((f) => f.startsWith('pixelmaster-') && f.endsWith('.log'))
        .map((f) => {
          const full = path.join(dir, f);
          const stat = fs.statSync(full);
          return { full, mtimeMs: stat.mtimeMs };
        })
        .sort((a, b) => b.mtimeMs - a.mtimeMs);
      for (const stale of files.slice(MAX_RETAINED_FILES)) {
        try {
          fs.unlinkSync(stale.full);
        } catch {
          // ignore
        }
      }
    } catch {
      // ignore
    }
  }

  private rotateIfOversized(filePath: string): void {
    try {
      const st = fs.statSync(filePath);
      if (st.size >= MAX_LOG_BYTES) {
        const rotated = filePath.replace(/\.log$/, `-${Date.now()}.log`);
        fs.renameSync(filePath, rotated);
        this.pruneOldLogs(path.dirname(filePath));
      }
    } catch {
      // file does not exist yet
    }
  }

  public write(
    level: LogLevel,
    category: string,
    action: string,
    detail?: Record<string, unknown> | string,
    timestampMs?: number,
  ): void {
    const ts = formatTimestampMs(timestampMs ? new Date(timestampMs) : new Date());
    const line = `${ts} [${level}] [${category}] ${action}${formatDetail(detail)}\n`;
    this.buffer.push(line);
    if (this.buffer.length >= 64) {
      this.flushAsync();
    } else if (!this.flushTimer) {
      this.flushTimer = setTimeout(() => {
        this.flushTimer = null;
        this.flushAsync();
      }, FLUSH_INTERVAL_MS);
    }
  }

  public info(category: string, action: string, detail?: Record<string, unknown> | string): void {
    this.write('INFO', category, action, detail);
  }

  public warn(category: string, action: string, detail?: Record<string, unknown> | string): void {
    this.write('WARN', category, action, detail);
  }

  public error(category: string, action: string, detail?: Record<string, unknown> | string): void {
    this.write('ERROR', category, action, detail);
  }

  public logStartup(): void {
    if (this.sessionHeaderWritten) return;
    this.sessionHeaderWritten = true;
    const dir = this.resolveLogDir();
    this.pruneOldLogs(dir);
    this.info('APP', 'session_start', {
      pid: process.pid,
      platform: process.platform,
      arch: process.arch,
      electron: process.versions.electron ?? 'n/a',
      node: process.versions.node,
      cpus: os.cpus().length,
      memGB: +(os.totalmem() / (1024 ** 3)).toFixed(1),
      logFile: this.getCurrentLogFile(),
    });
  }

  public flushAsync(): void {
    if (this.flushing || this.buffer.length === 0) return;
    this.flushing = true;
    const chunk = this.buffer.join('');
    this.buffer.length = 0;
    const target = this.getCurrentLogFile();
    this.rotateIfOversized(target);
    fs.appendFile(target, chunk, 'utf8', () => {
      this.flushing = false;
      if (this.buffer.length > 0) {
        this.flushAsync();
      }
    });
  }

  public flushSync(): void {
    if (this.flushTimer) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    if (this.buffer.length === 0) return;
    const chunk = this.buffer.join('');
    this.buffer.length = 0;
    try {
      const target = this.getCurrentLogFile();
      this.rotateIfOversized(target);
      fs.appendFileSync(target, chunk, 'utf8');
    } catch {
      // ignore on shutdown
    }
  }

  /** Build a self-contained diagnostic log bundle file for user bug/lag reports. */
  public exportBundleTo(destPath: string): { path: string; bytes: number } {
    this.flushSync();
    const dir = this.resolveLogDir();
    const header = [
      `=== PixelMaster Studio Diagnostic Log Bundle ===`,
      `ExportedAt: ${formatTimestampMs()}`,
      `Platform: ${process.platform} ${os.release()} (${process.arch})`,
      `CPUs: ${os.cpus().length} (${os.cpus()[0]?.model ?? 'unknown'})`,
      `Memory: ${(os.totalmem() / 1024 ** 3).toFixed(1)} GB (free ${(os.freemem() / 1024 ** 3).toFixed(1)} GB)`,
      `Backend: ${this.backendSummary}`,
      `LogsDir: ${dir}`,
      `================================================\n`,
    ].join('\n');

    const files = fs
      .readdirSync(dir)
      .filter((f) => f.startsWith('pixelmaster-') && f.endsWith('.log'))
      .map((f) => ({ name: f, full: path.join(dir, f), mtime: fs.statSync(path.join(dir, f)).mtimeMs }))
      .sort((a, b) => a.mtime - b.mtime)
      .slice(-3);

    const parts = [header];
    for (const f of files) {
      parts.push(`\n----- FILE: ${f.name} -----\n`);
      try {
        const content = fs.readFileSync(f.full, 'utf8');
        // Cap per-file export to the latest 4 MB to keep user uploads fast and concise.
        parts.push(content.length > 4 * 1024 * 1024 ? content.slice(-4 * 1024 * 1024) : content);
      } catch (err) {
        parts.push(`[read error: ${String(err)}]\n`);
      }
    }
    const bundle = parts.join('');
    fs.writeFileSync(destPath, bundle, 'utf8');
    return { path: destPath, bytes: Buffer.byteLength(bundle, 'utf8') };
  }
}

export const appLogger = new AppLogger();

/** Helper to time any async/sync Main-process IPC operation with exact ms precision. */
export async function traceOp<T>(
  category: string,
  action: string,
  fn: () => Promise<T> | T,
  meta?: (result: T, durationMs: number) => Record<string, unknown> | undefined,
  slowThresholdMs?: number,
): Promise<T> {
  const t0 = performance.now();
  try {
    const result = await fn();
    const durationMs = performance.now() - t0;
    const extra = meta ? meta(result, durationMs) : undefined;
    const level: LogLevel =
      slowThresholdMs !== undefined && durationMs >= slowThresholdMs ? 'WARN' : 'INFO';
    appLogger.write(level, category, action, {
      durationMs: +durationMs.toFixed(2),
      ...(level === 'WARN' ? { slow: true } : {}),
      ...extra,
    });
    return result;
  } catch (err) {
    const durationMs = performance.now() - t0;
    const msg = err instanceof Error ? err.message : String(err);
    if (/SDK operation cancelled/i.test(msg)) {
      appLogger.info(category, `${action}_cancelled`, {
        durationMs: +durationMs.toFixed(2),
        reason: msg,
      });
    } else {
      appLogger.error(category, `${action}_error`, {
        durationMs: +durationMs.toFixed(2),
        error: msg,
      });
    }
    throw err;
  }
}
