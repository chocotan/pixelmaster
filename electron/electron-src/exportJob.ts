import fs from 'node:fs';
import path from 'node:path';
import {
  EXR_HDR_REQUIREMENT, hasActiveHdr, isExportFormat, type ExportJobInput,
} from '../shared/exportTypes';
import type { ExportTaskRecord } from '../shared/tasks';
import { buildLiquifyImportCommand, buildRepairImportCommand, isCropSettings } from '../shared/toolCommands';
import { cancellationError, isExportCancellation, type ExportWorker } from './exportWorker';

type ExportItem = ExportTaskRecord & Required<Pick<ExportTaskRecord,
  'photoPath' | 'outDir' | 'outPath' | 'format' | 'progress' | 'stage' | 'createdAt'>>;

export interface ExportJob {
  item: ExportItem;
  input: ExportJobInput;
  canceled: boolean;
}

const STAGE_LABELS: Record<string, string> = {
  prepare: '准备显影参数',
  render: '全分辨率渲染',
  finish: '局部精修合成',
  encode: '编码写入文件',
  ready: '导出完成',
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

function reserveOutput(input: ExportJobInput, reserved: Set<string>) {
  const outDir = input.outDir.trim() || path.join(path.dirname(input.photoPath), 'pixelmaster_export');
  const stem = path.parse(input.photoPath).name || 'photo';
  for (let idx = 1; idx <= 10_000; idx++) {
    const suffix = idx === 1 ? '_pm' : `_pm_${idx === 10_000 ? Date.now() : idx}`;
    const fileName = `${stem}${suffix}.${input.format}`;
    const outPath = path.join(outDir, fileName);
    const key = pathKey(outPath);
    if (!reserved.has(key) && !fs.existsSync(outPath)) {
      reserved.add(key);
      return { outDir, outPath, fileName };
    }
  }
  throw new Error('无法分配唯一的导出文件名');
}

let nextId = 1;

export function createExportJobs(inputs: ExportJobInput[], jobs: ExportJob[]): ExportJob[] {
  if (!Array.isArray(inputs) || !inputs.every(validInput)) {
    throw new Error('无效的导出任务：请检查文件、格式和保存参数。');
  }
  const reserved = new Set(jobs.filter(({ item }) => isActive(item)).map(({ item }) => pathKey(item.outPath)));
  const now = Date.now();
  return inputs.map((input) => {
    const output = reserveOutput(input, reserved);
    return {
      input: { ...input, outDir: output.outDir },
      canceled: false,
      item: {
        ...output,
        id: `exp-${now}-${nextId++}`,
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

export async function runExportJob(
  job: ExportJob,
  worker: ExportWorker,
  nextPath: string | undefined,
  broadcast: () => void,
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
      bridge.clearProgress();
      if (nextPath && nextPath !== input.photoPath) worker.prefetch(nextPath);

      let lastSeq = 0;
      const pollTimer = setInterval(() => {
        if (job.canceled || item.status !== 'running') return;
        const progress = bridge.getProgress();
        if (!progress || progress.seq === lastSeq) return;
        lastSeq = progress.seq;
        item.progress = Math.max(item.progress, 0.08, Math.min(0.98, 0.1 + progress.fraction * 0.88));
        item.stage = STAGE_LABELS[progress.stage] ?? progress.stage;
        item.detail = `${item.stage} (${Math.round(item.progress * 100)}%)`;
        broadcast();
      }, 120);

      try {
        const loaded = (await bridge.loadPhoto(input.photoPath)) as { sourceSha256?: string | null } | null;
        checkCancellation(job);
        if (
          input.expectedSourceSha256 &&
          loaded &&
          typeof loaded.sourceSha256 === 'string' &&
          loaded.sourceSha256 &&
          loaded.sourceSha256 !== input.expectedSourceSha256
        ) {
          throw new Error('源文件在导出排队期间已被修改或替换，请重新加载照片后再导出。');
        }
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

        item.progress = Math.max(item.progress, 0.12);
        item.stage = STAGE_LABELS.render;
        item.detail = '正在渲染成片...';
        broadcast();
        checkCancellation(job);
        fs.mkdirSync(item.outDir, { recursive: true });
        return await bridge.exportPhoto(
          item.outPath, input.paramsJson, input.curvesJson, input.localCurvesJson,
          input.format, input.quality, input.dcpProfilePath,
        ) as ExportResult;
      } finally {
        clearInterval(pollTimer);
      }
    }, () => {
      if (job.canceled) return false;
      item.stage = '重建 GPU 渲染器';
      item.detail = '检测到设备重置，正在重试导出 (1/1)...';
      broadcast();
      return true;
    });

    // Native success is the atomic commit point. A late cancel cannot undo it.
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
      item.detail = String(error).replace(/^Error:\s*/i, '');
    }
  }
}
