import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  EXR_HDR_REQUIREMENT, hasActiveHdr, isExportFormat, type ExportJobInput,
} from '../shared/exportTypes';
import type { ExportQueueSnapshot, ExportTaskRecord } from '../shared/tasks';
import { buildLiquifyImportCommand, buildRepairImportCommand, isCropSettings } from '../shared/toolCommands';
import { cancellationError, isExportCancellation, type ExportWorker, type WorkerBridge } from './exportWorker';

type ExportItem = ExportTaskRecord & Required<Pick<ExportTaskRecord,
  'photoPath' | 'outDir' | 'outPath' | 'format' | 'progress' | 'stage' | 'createdAt'>>;

export interface ExportJob {
  item: ExportItem;
  input: ExportJobInput;
  sourceIdentity: ReturnType<typeof sourceIdentity>;
  batch: NonNullable<ExportQueueSnapshot['batchCompleted']>;
  canceled: boolean;
}

const STAGE_LABELS: Record<string, string> = {
  prepare: '准备显影参数',
  render: '全分辨率渲染',
  finish: '局部精修合成',
  encode: '编码写入文件',
  ready: '正在提交文件',
};

export function isActive({ status }: ExportTaskRecord): boolean {
  return status === 'queued' || status === 'running';
}

function validInput(input: ExportJobInput): boolean {
  return Boolean(input && typeof input.photoPath === 'string' && input.photoPath &&
    typeof input.outDir === 'string' && isExportFormat(input.format) &&
    Number.isInteger(input.quality) && input.quality >= 1 && input.quality <= 100 &&
    typeof input.paramsJson === 'string' && [
      input.curvesJson, input.localCurvesJson, input.dcpProfilePath, input.customMasksDocJson,
      input.customMasksCropJson, input.manualLiquify, input.manualRepair,
    ].every((value) => value === null || typeof value === 'string') &&
    (input.expectedSourceSha256 === undefined ||
      input.expectedSourceSha256 === null ||
      typeof input.expectedSourceSha256 === 'string'));
}

function pathKey(file: string): string {
  return process.platform === 'win32' ? file.toLowerCase() : file;
}

function activePaths(jobs: ExportJob[]) {
  return new Set(jobs.filter(({ item }) => isActive(item)).map(({ item }) => pathKey(item.outPath)));
}

function reserveOutput(
  input: ExportJobInput,
  reserved: Set<string>,
  claim = (file: string) => !fs.existsSync(file),
) {
  const outDir = input.outDir.trim() || path.join(path.dirname(input.photoPath), 'pixelmaster_export');
  const stem = path.parse(input.photoPath).name || 'photo';
  for (let idx = 1; idx <= 10_000; idx++) {
    const suffix = idx === 1 ? '_pm' : `_pm_${idx === 10_000 ? Date.now() : idx}`;
    const fileName = `${stem}${suffix}.${input.format}`;
    const outPath = path.join(outDir, fileName);
    const key = pathKey(outPath);
    if (!reserved.has(key) && claim(outPath)) {
      reserved.add(key);
      return { outDir, outPath, fileName };
    }
  }
  throw new Error('无法分配唯一的导出文件名');
}

function sourceIdentity(file: string) {
  try {
    const stat = fs.statSync(file, { bigint: true, throwIfNoEntry: false });
    if (!stat) return null;
    if (stat.isFile()) return [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(':');
  } catch {
    // Fail just this item when the worker picks it up.
  }
  return undefined;
}

const SOURCE_CHANGED = '源文件无法核对或已被修改、替换，请重新加载照片后再导出。';

function sourceChanged(job: ExportJob) {
  return job.sourceIdentity === undefined || job.sourceIdentity !== sourceIdentity(job.input.photoPath);
}

function checkSource(job: ExportJob) {
  if (sourceChanged(job)) throw new Error(SOURCE_CHANGED);
}

let nextId = 1;

export function createExportJobs(inputs: ExportJobInput[], jobs: ExportJob[]): ExportJob[] {
  if (!Array.isArray(inputs) || !inputs.every(validInput)) {
    throw new Error('无效的导出任务：请检查文件、格式和保存参数。');
  }
  const reserved = activePaths(jobs);
  const batch = { succeeded: 0, failed: 0, canceled: 0, lastOutDir: null };
  const now = Date.now();
  return inputs.map((input, index) => {
    const output = reserveOutput(input, reserved);
    return {
      input: { ...input, outDir: output.outDir },
      sourceIdentity: sourceIdentity(input.photoPath),
      batch,
      canceled: false,
      item: {
        ...output,
        id: `exp-${now}-${nextId++}`,
        batchIndex: index + 1,
        batchTotal: inputs.length,
        photoPath: input.photoPath,
        format: input.format,
        status: 'queued',
        progress: 0,
        stage: '排队中',
        detail: '等待后台导出...',
        createdAt: now,
      },
    };
  });
}

function checkCancellation(job: ExportJob) {
  if (job.canceled) throw cancellationError();
}

interface ExportResult {
  width: number;
  height: number;
  ms: number;
  bytesWritten: number;
}

async function exportFile(job: ExportJob, bridge: WorkerBridge, getJobs: () => ExportJob[]) {
  const { item, input } = job;
  const render = (file: string) => bridge.exportPhoto(
    file, input.paramsJson, input.curvesJson, input.localCurvesJson,
    input.format, input.quality, input.dcpProfilePath,
  ) as Promise<ExportResult>;
  fs.mkdirSync(item.outDir, { recursive: true });
  // Legacy virtual sources have neither a filesystem entry nor native load metadata.
  if (job.sourceIdentity === null) return render(item.outPath);

  const temporary = path.join(item.outDir, `.pixelmaster-${randomUUID()}.${input.format}`);
  const fd = fs.openSync(temporary, 'wx', 0o600);
  try {
    fs.closeSync(fd);
    const result = await render(temporary);
    checkCancellation(job);
    checkSource(job);
    const output = fs.lstatSync(temporary);
    if (!output.isFile() || !output.size) throw new Error('未生成有效的导出文件。');

    // Linking a complete file creates the destination atomically or leaves it untouched.
    const publish = (file: string) => {
      try {
        fs.linkSync(temporary, file);
        return true;
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code === 'EEXIST') return false;
        throw error;
      }
    };
    if (!publish(item.outPath)) {
      Object.assign(item, reserveOutput(input, activePaths(getJobs()), publish));
    }
    return result;
  } finally {
    try {
      fs.rmSync(temporary, { force: true });
    } catch (error) {
      console.error('Export temporary file cleanup failed:', error);
    }
  }
}

export async function runExportJob(
  job: ExportJob,
  worker: ExportWorker,
  nextPath: string | undefined,
  broadcast: () => void,
  getJobs: () => ExportJob[] = () => [],
) {
  const { item, input } = job;
  item.status = 'running';
  item.progress = 0.04;
  item.stage = '加载原图';
  item.detail = '正在解码与准备素材...';
  broadcast();

  try {
    const params = JSON.parse(input.paramsJson) as Record<string, unknown>;
    if (!params || typeof params !== 'object' || Array.isArray(params)) {
      throw new Error('无效的导出调色参数');
    }
    if (input.format === 'exr' && !hasActiveHdr(params)) throw new Error(EXR_HDR_REQUIREMENT);

    const result = await worker.run('Exporting', async (bridge) => {
      checkCancellation(job);
      checkSource(job);
      bridge.clearProgress();
      if (nextPath && nextPath !== input.photoPath) worker.prefetch(nextPath);

      let operation: 'open' | 'export' | null = 'open';
      let lastSeq: number | undefined;
      const pollTimer = setInterval(() => {
        if (!operation || job.canceled || item.status !== 'running') return;
        const progress = bridge.getProgress();
        if (!progress || progress.operation !== operation || progress.seq === lastSeq ||
          !Number.isFinite(progress.fraction)) return;
        lastSeq = progress.seq;
        const fraction = Math.max(0, Math.min(1, progress.fraction));
        const loading = operation === 'open';
        item.progress = Math.max(item.progress, loading ? 0.04 + fraction * 0.06 : 0.12 + fraction * 0.86);
        item.stage = loading ? '加载原图' : STAGE_LABELS[progress.stage] ?? progress.stage;
        item.detail = `${item.stage} (${Math.round(item.progress * 100)}%)`;
        broadcast();
      }, 120);

      try {
        const loaded = (await bridge.loadPhoto(input.photoPath)) as { sourceSha256?: string | null } | null;
        checkCancellation(job);
        checkSource(job);
        if ((job.sourceIdentity === null && loaded !== null) ||
          (input.expectedSourceSha256 && loaded?.sourceSha256 !== input.expectedSourceSha256)) {
          throw new Error(SOURCE_CHANGED);
        }
        operation = null;
        item.progress = 0.1;
        item.stage = '应用编辑参数';
        item.detail = '正在应用相机配置、蒙版和手工编辑...';
        broadcast();
        checkCancellation(job);
        await bridge.setDcpProfile(input.dcpProfilePath,
          typeof params.profileAmount === 'number' ? params.profileAmount : 100);
        checkCancellation(job);
        if (input.customMasksDocJson) {
          await bridge.applyCustomMasks(input.customMasksDocJson, input.customMasksCropJson);
          checkCancellation(job);
        }
        const targetCrop = isCropSettings(params.crop) ? params.crop : undefined;
        await bridge.liquifyCommand(JSON.stringify(buildLiquifyImportCommand(input.manualLiquify, targetCrop)));
        checkCancellation(job);
        await bridge.repairCommand(JSON.stringify(buildRepairImportCommand(input.manualRepair)));
        checkCancellation(job);

        operation = 'export';
        lastSeq = undefined;
        item.progress = 0.12;
        item.stage = STAGE_LABELS.prepare;
        item.detail = '正在渲染成片...';
        broadcast();
        checkCancellation(job);
        checkSource(job);
        return await exportFile(job, bridge, getJobs);
      } finally {
        clearInterval(pollTimer);
      }
    }, () => {
      if (job.canceled) return false;
      item.progress = 0.04;
      item.stage = '重建 GPU 渲染器';
      item.detail = '检测到设备重置，正在重试导出 (1/1)...';
      broadcast();
      return true;
    });

    // A late cancellation cannot undo a published file.
    item.status = 'done';
    item.progress = 1;
    item.stage = '已完成';
    item.width = result.width;
    item.height = result.height;
    item.ms = result.ms;
    item.bytesWritten = result.bytesWritten;
    const mb = (result.bytesWritten / (1024 * 1024)).toFixed(1);
    item.detail = `${result.width}×${result.height} · ${mb} MB · ${(result.ms / 1000).toFixed(1)}s`;
  } catch (error) {
    if (isExportCancellation(error)) {
      item.status = 'canceled';
      item.stage = '已取消';
      item.detail = '已取消导出';
    } else {
      item.status = 'error';
      item.stage = '导出失败';
      const detail = String(error).replace(/^Error:\s*/i, '');
      item.detail = sourceChanged(job) || /^(SourceChanged\b|source changed during\b)/i.test(detail)
        ? SOURCE_CHANGED : detail;
    }
  }
}
