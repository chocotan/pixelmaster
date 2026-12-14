import React, { useEffect, useState } from 'react';
import { Folder, FolderOpen, Layers, X } from 'lucide-react';
import type { ExportFormat, ExportTaskRecord } from '../types/editor';
import { EXR_HDR_REQUIREMENT, isExportFormat } from '../../shared/exportTypes';
import { pathDirname, pathJoin } from '../utils/platform';

const EXPORT_PREFS_KEY = 'pm_export_prefs_v1';

export type ExportScope = 'current' | 'selected' | 'all';
export type ExportDirMode = 'photoSubdir' | 'custom';

interface StoredExportPrefs {
  dirMode: ExportDirMode;
  customDir: string;
  format: ExportFormat;
  quality: number;
}

function loadExportPrefs(): StoredExportPrefs {
  try {
    const raw = window.localStorage.getItem(EXPORT_PREFS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<StoredExportPrefs>;
      return {
        dirMode: parsed.dirMode === 'custom' ? 'custom' : 'photoSubdir',
        customDir: typeof parsed.customDir === 'string' ? parsed.customDir : '',
        format: isExportFormat(parsed.format) ? parsed.format : 'jpg',
        quality:
          typeof parsed.quality === 'number' && parsed.quality >= 50 && parsed.quality <= 100
            ? parsed.quality
            : 95,
      };
    }
  } catch {
    // ignore storage errors
  }
  return { dirMode: 'photoSubdir', customDir: '', format: 'jpg', quality: 95 };
}

function saveExportPrefs(prefs: StoredExportPrefs) {
  try {
    window.localStorage.setItem(EXPORT_PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // ignore storage errors
  }
}

export interface BatchExportRequest {
  dirMode: ExportDirMode;
  customDir: string;
  format: ExportFormat;
  quality: number;
  scope: ExportScope;
}

interface BatchExportModalProps {
  open: boolean;
  activePhotoPath: string | null;
  photoCount: number;
  selectedCount: number;
  hdrReady: Record<ExportScope, boolean>;
  exporting: boolean;
  progressText: string;
  tasks: ExportTaskRecord[];
  onClose: () => void;
  onExport: (opts: BatchExportRequest) => void;
}

export const BatchExportModal: React.FC<BatchExportModalProps> = ({
  open,
  activePhotoPath,
  photoCount,
  selectedCount,
  hdrReady,
  exporting,
  progressText,
  tasks,
  onClose,
  onExport,
}) => {
  const [prefs, setPrefs] = useState<StoredExportPrefs>(() => loadExportPrefs());
  const [scope, setScope] = useState<ExportScope>('current');
  const [submitting, setSubmitting] = useState(false);

  const defaultPhotoSubdir = activePhotoPath
    ? pathJoin(pathDirname(activePhotoPath), 'pixelmaster_export')
    : 'pixelmaster_export';

  useEffect(() => {
    if (!open) {
      setSubmitting(false);
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  useEffect(() => {
    if (submitting) {
      const t = window.setTimeout(() => setSubmitting(false), 600);
      return () => window.clearTimeout(t);
    }
  }, [submitting]);

  if (!open) return null;

  const updatePrefs = (patch: Partial<StoredExportPrefs>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      saveExportPrefs(next);
      return next;
    });
  };

  const activeTasks = tasks.filter((t) => t.status === 'running' || t.status === 'queued');
  const runningTask = tasks.find((t) => t.status === 'running');
  const displayDir = prefs.dirMode === 'custom' ? prefs.customDir : defaultPhotoSubdir;
  const hdrError = prefs.format === 'exr' && !hdrReady[scope] ? EXR_HDR_REQUIREMENT : null;
  const canSubmit = !submitting && !hdrError && (prefs.dirMode === 'photoSubdir' || prefs.customDir.trim().length > 0);
  const targetCount =
    scope === 'all' ? photoCount : scope === 'selected' ? Math.max(1, selectedCount) : 1;

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-[1px] flex items-center justify-center p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div role="dialog" aria-modal="true" aria-labelledby="export-title" className="w-[480px] bg-pm-surface-2 border border-pm-border-strong rounded-xl shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-pm-border flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h2 id="export-title" className="text-sm font-semibold text-pm-text-1">导出全分辨率成片</h2>
            {exporting && (
              <span className="px-1.5 py-0.5 rounded bg-pm-accent/20 text-pm-accent text-[10px] font-medium">
                后台队列运行中 ({activeTasks.length})
              </span>
            )}
          </div>
          <button
            type="button"
            onClick={onClose}
            title="隐藏窗口（不中断后台导出）"
            className="text-pm-text-3 hover:text-pm-text-1"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3.5 text-xs">
          {/* Output directory mode */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-pm-text-2 font-medium">保存位置</label>
              <div className="flex items-center bg-pm-surface-0 border border-pm-border rounded-md p-0.5">
                <button
                  type="button"
                  onClick={() => updatePrefs({ dirMode: 'photoSubdir' })}
                  className={`px-2.5 py-0.5 rounded text-[11px] transition ${
                    prefs.dirMode === 'photoSubdir'
                      ? 'bg-pm-surface-3 text-pm-text-1 font-medium'
                      : 'text-pm-text-3 hover:text-pm-text-1'
                  }`}
                >
                  原图子目录（默认）
                </button>
                <button
                  type="button"
                  onClick={() => updatePrefs({ dirMode: 'custom' })}
                  className={`px-2.5 py-0.5 rounded text-[11px] transition ${
                    prefs.dirMode === 'custom'
                      ? 'bg-pm-surface-3 text-pm-text-1 font-medium'
                      : 'text-pm-text-3 hover:text-pm-text-1'
                  }`}
                >
                  指定目录
                </button>
              </div>
            </div>

            {prefs.dirMode === 'photoSubdir' ? (
              <div className="flex items-center justify-between gap-2 px-2.5 py-2 rounded bg-pm-surface-0 border border-pm-border">
                <div className="min-w-0">
                  <div className="font-mono text-[11px] text-pm-text-1 truncate" title={defaultPhotoSubdir}>
                    {defaultPhotoSubdir}
                  </div>
                  <div className="text-[10px] text-pm-text-3 mt-0.5">
                    自动保存在每张照片所在文件夹的 <span className="font-mono">pixelmaster_export</span> 子目录中
                  </div>
                </div>
                {activePhotoPath && (
                  <button
                    type="button"
                    onClick={() => void window.pixelmaster.openPath(pathDirname(activePhotoPath))}
                    title="打开原图所在目录"
                    className="shrink-0 p-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover text-pm-text-2 hover:text-white"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            ) : (
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={prefs.customDir}
                  placeholder={defaultPhotoSubdir}
                  onChange={(e) => updatePrefs({ customDir: e.target.value })}
                  className="flex-1 bg-pm-surface-0 border border-pm-border focus:border-pm-accent outline-none rounded px-2.5 py-1.5 font-mono text-pm-text-1"
                />
                <button
                  type="button"
                  onClick={async () => {
                    const startDir =
                      prefs.customDir.trim() ||
                      (activePhotoPath ? pathDirname(activePhotoPath) : undefined);
                    const chosen = await window.pixelmaster.pickFolderDialog(startDir);
                    if (chosen) updatePrefs({ dirMode: 'custom', customDir: chosen });
                  }}
                  className="px-2.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border-strong text-pm-text-1 flex items-center gap-1 shrink-0"
                >
                  <Folder className="w-3.5 h-3.5 text-pm-gold" />
                  <span>浏览</span>
                </button>
              </div>
            )}
          </div>

          {/* Export scope */}
          <div>
            <label className="block text-pm-text-2 font-medium mb-1.5">导出范围</label>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                onClick={() => setScope('current')}
                className={`px-2.5 py-1.5 rounded border text-center transition ${
                  scope === 'current'
                    ? 'bg-pm-accent/15 border-pm-accent text-pm-text-1 font-medium'
                    : 'bg-pm-surface-1 border-pm-border text-pm-text-2 hover:bg-pm-surface-3'
                }`}
              >
                当前照片 (1)
              </button>
              <button
                type="button"
                disabled={selectedCount === 0}
                onClick={() => setScope('selected')}
                className={`px-2.5 py-1.5 rounded border text-center transition disabled:opacity-35 ${
                  scope === 'selected'
                    ? 'bg-pm-accent/15 border-pm-accent text-pm-text-1 font-medium'
                    : 'bg-pm-surface-1 border-pm-border text-pm-text-2 hover:bg-pm-surface-3'
                }`}
              >
                已选照片 ({selectedCount})
              </button>
              <button
                type="button"
                disabled={photoCount <= 1}
                onClick={() => setScope('all')}
                className={`px-2.5 py-1.5 rounded border text-center transition disabled:opacity-35 ${
                  scope === 'all'
                    ? 'bg-pm-accent/15 border-pm-accent text-pm-text-1 font-medium'
                    : 'bg-pm-surface-1 border-pm-border text-pm-text-2 hover:bg-pm-surface-3'
                }`}
              >
                全部照片 ({photoCount})
              </button>
            </div>
          </div>

          {/* Format & quality */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="export-format" className="block text-pm-text-2 mb-1">文件格式</label>
              <select
                id="export-format"
                aria-describedby={prefs.format === 'exr' ? 'export-hdr-hint' : undefined}
                aria-invalid={Boolean(hdrError)}
                value={prefs.format}
                onChange={(e) => {
                  if (isExportFormat(e.target.value)) updatePrefs({ format: e.target.value });
                }}
                className="w-full bg-pm-surface-0 border border-pm-border rounded px-2 py-1.5 text-pm-text-1"
              >
                <option value="jpg">JPEG (.jpg)</option>
                <option value="png">PNG 8-bit (.png)</option>
                <option value="tiff">TIFF (.tiff)</option>
                <option value="exr">OpenEXR HDR (.exr)</option>
              </select>
            </div>
            <div>
              <label className="block text-pm-text-2 mb-1">JPEG 品质 ({prefs.quality}%)</label>
              <input
                type="range"
                min={50}
                max={100}
                value={prefs.quality}
                disabled={prefs.format !== 'jpg'}
                onChange={(e) => updatePrefs({ quality: Number.parseInt(e.target.value, 10) })}
                onDoubleClick={() => updatePrefs({ quality: 95 })}
                className="w-full accent-[#EE2B5B] mt-1.5"
              />
            </div>
          </div>

          {prefs.format === 'exr' && (
            <p id="export-hdr-hint" role={hdrError ? 'alert' : undefined} className="text-pm-text-1">
              {hdrError ?? '按所选照片当前的 HDR 设置导出；不会修改调色参数。'}
            </p>
          )}

          {/* Live background status */}
          {(exporting || progressText) && (
            <div className="p-2.5 rounded-lg bg-pm-stage border border-pm-border space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-pm-text-1 truncate">
                  {runningTask ? `${runningTask.fileName} · ${runningTask.stage ?? '处理中'}` : progressText}
                </span>
                {runningTask && (
                  <span className="text-pm-accent font-mono shrink-0 ml-2">
                    {Math.round((runningTask.progress ?? 0) * 100)}%
                  </span>
                )}
              </div>
              {runningTask && (
                <div className="h-1.5 rounded-full bg-pm-surface-3 overflow-hidden">
                  <div
                    className="h-full bg-pm-accent transition-all duration-200"
                    style={{ width: `${Math.max(4, Math.round((runningTask.progress ?? 0) * 100))}%` }}
                  />
                </div>
              )}
              <div className="text-[10px] text-pm-text-3 flex items-center gap-1">
                <Layers className="w-3 h-3 text-pm-text-3" />
                <span>导出在独立后台进程执行，点击「转入后台继续」可立即继续修图</span>
              </div>
            </div>
          )}
        </div>

        <div className="px-4 py-3 border-t border-pm-border flex items-center justify-between gap-2 bg-pm-surface-1">
          <span className="text-[10px] text-pm-text-3 truncate max-w-[200px]" title={displayDir}>
            不阻塞当前修图 · 自动防重名
          </span>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border-strong text-xs text-pm-text-1"
            >
              {exporting ? '转入后台继续' : '取消'}
            </button>
            <button
              type="button"
              disabled={!canSubmit}
              onClick={() => {
                if (submitting) return;
                setSubmitting(true);
                onExport({
                  dirMode: prefs.dirMode,
                  customDir: prefs.customDir.trim(),
                  format: prefs.format,
                  quality: prefs.quality,
                  scope,
                });
              }}
              className="px-4 py-1.5 rounded bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-white font-semibold text-xs"
            >
              {exporting ? `追加至后台队列 (${targetCount})` : `开始导出 (${targetCount})`}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
