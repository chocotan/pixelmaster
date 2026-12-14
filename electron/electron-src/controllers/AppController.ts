import fs from 'node:fs/promises';
import path from 'node:path';
import type { appLogger, LogLevel } from '../appLogger';
import { collectPhotoFiles, PHOTO_FILTER_EXTENSIONS } from './photoFiles';

export interface LogEventPayload {
  level?: LogLevel;
  category: string;
  action: string;
  detail?: Record<string, unknown> | string;
  timestampMs?: number;
}

export interface AppControllerPorts {
  dialog: Pick<Electron.Dialog, 'showOpenDialog' | 'showSaveDialog'>;
  shell: Pick<Electron.Shell, 'openPath' | 'showItemInFolder'>;
  logger: Pick<typeof appLogger,
    'write' | 'info' | 'getLogsDir' | 'getCurrentLogFile' | 'flushSync' | 'exportBundleTo'>;
}

/** Desktop file dialogs, shell actions and diagnostic-log boundary. */
export class AppController {
  constructor(private readonly ports: AppControllerPorts) {}

  async openPath(targetPath: string) {
    if (!targetPath) return '';
    return this.ports.shell.openPath(targetPath);
  }

  showItemInFolder(targetPath: string) {
    if (!targetPath) return false;
    this.ports.shell.showItemInFolder(targetPath);
    return true;
  }

  async openPhotos() {
    const res = await this.ports.dialog.showOpenDialog({
      title: '选择照片或 RAW 文件',
      properties: ['openFile', 'multiSelections'],
      filters: [{ name: 'Images & RAW', extensions: PHOTO_FILTER_EXTENSIONS }],
    });
    return res.canceled ? [] : res.filePaths;
  }

  async openPhotosFolder() {
    const res = await this.ports.dialog.showOpenDialog({
      title: '选择图片文件夹',
      properties: ['openDirectory'],
    });
    return res.canceled || !res.filePaths[0] ? [] : collectPhotoFiles(res.filePaths[0]);
  }

  async pickFolderPhotos() {
    const res = await this.ports.dialog.showOpenDialog({
      title: '选择图片文件夹',
      properties: ['openDirectory'],
    });
    if (res.canceled || !res.filePaths[0]) return null;
    const dir = res.filePaths[0];
    return {
      folderName: path.basename(dir) || '未命名项目',
      filePaths: await collectPhotoFiles(dir),
    };
  }

  async openDcpFiles() {
    const res = await this.ports.dialog.showOpenDialog({
      title: '导入 DNG 相机配置文件 (.dcp)',
      properties: ['openFile', 'multiSelections'],
      filters: [{ name: 'DNG Camera Profiles', extensions: ['dcp'] }],
    });
    return res.canceled ? [] : res.filePaths;
  }

  async pickFolder(defaultPath?: string) {
    if (defaultPath) {
      try {
        await fs.access(defaultPath);
      } catch {
        defaultPath = undefined;
      }
    }
    const res = await this.ports.dialog.showOpenDialog({
      title: '选择目录',
      defaultPath: defaultPath || undefined,
      properties: ['openDirectory', 'createDirectory'],
    });
    return res.canceled ? null : (res.filePaths[0] ?? null);
  }

  logEvent(payload: LogEventPayload) {
    if (!payload || !payload.category || !payload.action) return;
    this.ports.logger.write(
      payload.level ?? 'INFO',
      payload.category,
      payload.action,
      payload.detail,
      payload.timestampMs,
    );
  }

  getLogInfo() {
    return {
      logsDir: this.ports.logger.getLogsDir(),
      currentLogFile: this.ports.logger.getCurrentLogFile(),
    };
  }

  async openLogsDir() {
    this.ports.logger.flushSync();
    const dir = this.ports.logger.getLogsDir();
    await this.ports.shell.openPath(dir);
    return dir;
  }

  async exportLogs() {
    this.ports.logger.flushSync();
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const res = await this.ports.dialog.showSaveDialog({
      title: '导出诊断日志（用于性能分析与问题排查）',
      defaultPath: `pixelmaster-diagnostic-${stamp}.log`,
      filters: [{ name: 'Diagnostic Log', extensions: ['log', 'txt'] }],
    });
    if (res.canceled || !res.filePath) return null;
    const exported = this.ports.logger.exportBundleTo(res.filePath);
    this.ports.logger.info('LOGS', 'export_bundle', { path: exported.path, bytes: exported.bytes });
    this.ports.shell.showItemInFolder(exported.path);
    return exported;
  }
}
