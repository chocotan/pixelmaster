import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  CopyCheck,
  Download,
  FileText,
  FolderOpen,
  Home,
  ListChecks,
  Loader2,
  Moon,
  Redo2,
  RotateCcw,
  Search,
  Sun,
  Trash2,
  Undo2,
  X,
} from 'lucide-react';
import type {
  BackendInfo,
  ExportTaskRecord,
  PhotoProgressStage,
  PrepProgressSnapshot,
  ProjectSummary,
  WorkspaceMode,
} from '../types/editor';
import type { ResolvedTheme } from '../state/theme';
import { MOD_KEY_LABEL } from '../utils/platform';

interface TopBarProps {
  backend: BackendInfo | null;
  projectTitle: string;
  projects: ProjectSummary[];
  activeProjectPath: string | null;
  workspaceMode: WorkspaceMode;
  theme: ResolvedTheme;
  canUndo: boolean;
  canRedo: boolean;
  hasPhoto: boolean;
  canSync: boolean;
  autoSync: boolean;
  aiBusy: boolean;
  exporting: boolean;
  tasks: ExportTaskRecord[];
  photoCount?: number;
  photoStage?: PhotoProgressStage;
  prepSnapshot?: PrepProgressSnapshot | null;
  onPrepareProject?: () => void;
  onCancelPrepareProject?: () => void;
  onGoHome: () => void;
  onToggleTheme: () => void;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  onSelectProject: (projectPath: string) => void;
  onUndo: () => void;
  onRedo: () => void;
  onResetAll: () => void;
  onOpenSync: () => void;
  onOpenExport: () => void;
  onCancelExportTask?: (id: string) => void;
  onCancelAllExports?: () => void;
  onClearFinishedExports?: () => void;
}

export const TopBar: React.FC<TopBarProps> = React.memo(({
  backend,
  projectTitle,
  projects,
  activeProjectPath,
  workspaceMode,
  theme,
  canUndo,
  canRedo,
  hasPhoto,
  canSync,
  autoSync,
  aiBusy,
  exporting,
  tasks,
  photoCount = 0,
  photoStage = 'idle',
  prepSnapshot = null,
  onPrepareProject,
  onCancelPrepareProject,
  onGoHome,
  onToggleTheme,
  onWorkspaceModeChange,
  onSelectProject,
  onUndo,
  onRedo,
  onResetAll,
  onOpenSync,
  onOpenExport,
  onCancelExportTask,
  onCancelAllExports,
  onClearFinishedExports,
}) => {
  const [historyMenuOpen, setHistoryMenuOpen] = useState(false);
  const [progressOpen, setProgressOpen] = useState(false);
  const historyMenuRef = useRef<HTMLDivElement | null>(null);
  const progressMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!historyMenuOpen && !progressOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (historyMenuOpen && historyMenuRef.current && target && !historyMenuRef.current.contains(target)) {
        setHistoryMenuOpen(false);
      }
      if (progressOpen && progressMenuRef.current && target && !progressMenuRef.current.contains(target)) {
        setProgressOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setHistoryMenuOpen(false);
        setProgressOpen(false);
      }
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [historyMenuOpen, progressOpen]);

  const activeTasks = tasks.filter((t) => t.status === 'running' || t.status === 'queued');
  const runningTask = tasks.find((t) => t.status === 'running');
  const finishedCount = tasks.length - activeTasks.length;
  const activeCount = (aiBusy ? 1 : 0) + activeTasks.length;
  const currentTask = runningTask ?? activeTasks.at(-1);
  const batchIndex = currentTask?.batchIndex ?? 1;
  const batchTotal = currentTask?.batchTotal ?? activeTasks.length;
  const runningPct = runningTask ? Math.round((runningTask.progress ?? 0) * 100) : 0;

  return (
    <header className="relative h-12 bg-pm-surface-2 border-b border-pm-border px-3 grid grid-cols-[minmax(0,1fr)_auto_max-content] 2xl:grid-cols-[1fr_auto_1fr] items-center gap-3 select-none shrink-0 z-30">
      {/* Left: Home + Project title */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={onGoHome}
          title="返回项目管理"
          className="w-8 h-8 rounded hover:bg-pm-surface-3 text-pm-text-1 flex items-center justify-center transition shrink-0"
        >
          <Home className="w-4 h-4" />
        </button>

        <div className="w-px h-4 bg-pm-hover" />

        <div className="flex items-center gap-1.5 min-w-0">
          <select
            value={activeProjectPath ?? ''}
            onChange={(e) => {
              if (e.target.value) {
                onSelectProject(e.target.value);
              } else {
                onGoHome();
              }
            }}
            className="h-8 max-w-[120px] xl:max-w-[160px] bg-transparent hover:bg-pm-surface-3 rounded px-1.5 text-xs font-medium text-pm-text-1 cursor-pointer truncate"
            title="切换工程项目"
          >
            {!activeProjectPath && <option value="" className="bg-pm-surface-2">本地修图</option>}
            {projects.map((proj) => (
              <option key={proj.path} value={proj.path} className="bg-pm-surface-2">
                {proj.name} ({proj.photoCount})
              </option>
            ))}
          </select>

          {projectTitle && projectTitle !== '未打开照片' && (
            <span className="text-xs text-pm-text-3 truncate max-w-[180px]" title={projectTitle}>
              · {projectTitle}
            </span>
          )}
        </div>
      </div>

      {/* Center: 图库 / 精修 switcher (dead-center via 3-column grid) */}
      <div className="flex items-center justify-center">
        <div className="flex items-center bg-pm-surface-0 border border-pm-border rounded-md p-0.5">
          <button
            type="button"
            onClick={() => onWorkspaceModeChange('library')}
            className={`h-7 px-5 rounded text-xs transition ${
              workspaceMode === 'library'
                ? 'bg-pm-surface-3 text-pm-text-1 font-semibold shadow-sm'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            图库
          </button>
          <button
            type="button"
            onClick={() => onWorkspaceModeChange('retouch')}
            className={`h-7 px-5 rounded text-xs transition ${
              workspaceMode === 'retouch'
                ? 'bg-pm-surface-3 text-pm-text-1 font-semibold shadow-sm'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            精修
          </button>
        </div>
      </div>

      {/* Right: Undo/Reset dropdown + Progress + Export */}
      <div className="flex items-center justify-end gap-1.5 xl:gap-2 whitespace-nowrap">
        <div ref={historyMenuRef} className="relative flex items-center">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            title={`撤销 (${MOD_KEY_LABEL}+Z)`}
            className="h-8 px-2 rounded-l hover:bg-pm-surface-3 disabled:opacity-35 text-pm-text-1 flex items-center transition"
          >
            <Undo2 className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => setHistoryMenuOpen((v) => !v)}
            title="撤销 / 重做 / 重置操作"
            className="h-8 px-1.5 rounded-r hover:bg-pm-surface-3 text-pm-text-2 hover:text-pm-text-1 flex items-center transition"
          >
            <ChevronDown className="w-3.5 h-3.5" />
          </button>

          {historyMenuOpen && (
            <div className="absolute right-0 top-9 w-40 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-xs">
              <button
                type="button"
                disabled={!canUndo}
                onClick={() => {
                  onUndo();
                  setHistoryMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left flex items-center justify-between text-pm-text-1 hover:bg-pm-hover disabled:opacity-40"
              >
                <span className="flex items-center gap-2">
                  <Undo2 className="w-3.5 h-3.5" />
                  撤销
                </span>
                <span className="text-[10px] text-pm-text-muted">{MOD_KEY_LABEL}+Z</span>
              </button>
              <button
                type="button"
                disabled={!canRedo}
                onClick={() => {
                  onRedo();
                  setHistoryMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left flex items-center justify-between text-pm-text-1 hover:bg-pm-hover disabled:opacity-40"
              >
                <span className="flex items-center gap-2">
                  <Redo2 className="w-3.5 h-3.5" />
                  重做
                </span>
                <span className="text-[10px] text-pm-text-muted">{MOD_KEY_LABEL}+Y</span>
              </button>
              <div className="my-1 border-t border-pm-border" />
              <button
                type="button"
                disabled={!hasPhoto}
                onClick={() => {
                  onResetAll();
                  setHistoryMenuOpen(false);
                }}
                className="w-full px-3 py-1.5 text-left flex items-center gap-2 text-pm-accent hover:bg-pm-hover disabled:opacity-40"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>全部重置</span>
              </button>
            </div>
          )}
        </div>

        <div ref={progressMenuRef} className="relative">
          <button
            type="button"
            onClick={() => setProgressOpen((v) => !v)}
            className={`h-8 px-2.5 rounded-md border text-xs flex items-center gap-1.5 transition ${
              activeTasks.length > 0 || exporting
                ? 'bg-pm-accent/15 border-pm-accent/50 text-pm-text-1'
                : progressOpen
                  ? 'bg-pm-surface-3 border-pm-border-strong text-pm-text-1'
                  : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border text-pm-text-1'
            }`}
          >
            {activeTasks.length > 0 || aiBusy ? (
              <Loader2 className="w-4 h-4 text-pm-accent animate-spin" />
            ) : (
              <ListChecks className="w-4 h-4 text-pm-text-2" />
            )}
            {activeTasks.length > 0 ? (
              <span className="font-medium tabular-nums">
                导出中 {batchIndex}/{batchTotal} · {runningPct}%
              </span>
            ) : (
              <span>进度</span>
            )}
            {activeCount > 0 && activeTasks.length === 0 && (
              <span className="w-1.5 h-1.5 rounded-full bg-pm-accent animate-pulse" />
            )}
          </button>

          {progressOpen && (
            <div className="absolute right-0 top-9 w-96 rounded-xl bg-pm-surface-2 border border-pm-border-strong shadow-2xl p-3 z-50 space-y-2.5 text-xs">
              <div className="flex items-center justify-between pb-2 border-b border-pm-border">
                <div className="flex items-center gap-2">
                  <span className="text-pm-text-1 font-medium">后台任务队列</span>
                  {activeTasks.length > 0 && (
                    <span className="px-1.5 py-0.5 rounded bg-pm-accent/20 text-pm-accent text-[10px]">
                      进行中 {activeTasks.length}
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  {activeTasks.length > 0 && onCancelAllExports && (
                    <button
                      type="button"
                      onClick={onCancelAllExports}
                      className="text-[11px] text-pm-accent hover:underline"
                    >
                      全部取消
                    </button>
                  )}
                  {finishedCount > 0 && onClearFinishedExports && (
                    <button
                      type="button"
                      onClick={onClearFinishedExports}
                      title="清除已完成记录"
                      className="text-[11px] text-pm-text-3 hover:text-pm-text-1 flex items-center gap-0.5"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      <span>清空</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setProgressOpen(false)}
                    title="关闭队列面板"
                    className="p-0.5 rounded hover:bg-pm-hover text-pm-text-3 hover:text-pm-text-1"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {aiBusy && (
                <div className="px-2.5 py-1.5 rounded-lg bg-pm-surface-1 border border-pm-border text-[11px] text-pm-gold flex items-center gap-2">
                  <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                  <span>正在运行 AI 人脸与姿态识别...</span>
                </div>
              )}

              {tasks.length === 0 && !aiBusy ? (
                <div className="text-[11px] text-pm-text-muted py-6 text-center space-y-1">
                  <div>暂无进行中或历史导出任务</div>
                  <div className="text-[10px] text-pm-text-3">
                    {backend ? `当前引擎：${backend.deviceName}` : '本地渲染引擎就绪'}
                  </div>
                </div>
              ) : (
                <div className="max-h-72 overflow-y-auto space-y-1.5 pr-0.5">
                  {tasks.map((t) => {
                    const pct = Math.round((t.progress ?? (t.status === 'done' ? 1 : 0)) * 100);
                    return (
                      <div
                        key={t.id}
                        className="px-2.5 py-2 rounded-lg bg-pm-surface-1 border border-pm-border text-[11px] space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-pm-text-1 font-medium truncate" title={t.outPath ?? t.fileName}>
                            {t.fileName}
                          </span>
                          <div className="flex items-center gap-1.5 shrink-0">
                            <span
                              className={
                                t.status === 'done'
                                  ? 'text-pm-success'
                                  : t.status === 'error'
                                    ? 'text-pm-accent'
                                    : t.status === 'canceled'
                                      ? 'text-pm-text-3'
                                      : 'text-pm-gold tabular-nums'
                              }
                            >
                              {t.status === 'done'
                                ? '完成'
                                : t.status === 'error'
                                  ? '失败'
                                  : t.status === 'canceled'
                                    ? '已取消'
                                    : t.status === 'queued'
                                      ? '排队中'
                                      : `${pct}%`}
                            </span>
                            {(t.status === 'queued' || t.status === 'running') && onCancelExportTask && (
                              <button
                                type="button"
                                onClick={() => onCancelExportTask(t.id)}
                                title="取消此任务"
                                className="p-0.5 rounded hover:bg-pm-hover text-pm-text-3 hover:text-white"
                              >
                                <X className="w-3 h-3" />
                              </button>
                            )}
                            {t.status === 'done' && t.outPath && (
                              <button
                                type="button"
                                onClick={() => void window.pixelmaster.showItemInFolder(t.outPath!)}
                                title="在文件夹中定位文件"
                                className="p-0.5 rounded hover:bg-pm-hover text-pm-text-3 hover:text-white"
                              >
                                <Search className="w-3 h-3" />
                              </button>
                            )}
                            {t.status === 'done' && t.outDir && (
                              <button
                                type="button"
                                onClick={() => void window.pixelmaster.openPath(t.outDir!)}
                                title="打开导出目录"
                                className="p-0.5 rounded hover:bg-pm-hover text-pm-text-3 hover:text-white"
                              >
                                <FolderOpen className="w-3 h-3" />
                              </button>
                            )}
                          </div>
                        </div>

                        {(t.status === 'running' || t.status === 'queued') && (
                          <div className="h-1 rounded-full bg-pm-surface-3 overflow-hidden">
                            <div
                              className={`h-full transition-all duration-200 ${
                                t.status === 'queued' ? 'bg-pm-text-3/40 w-1/12' : 'bg-pm-accent'
                              }`}
                              style={t.status === 'running' ? { width: `${Math.max(4, pct)}%` } : undefined}
                            />
                          </div>
                        )}

                        <div className="text-[10px] text-pm-text-3 truncate" title={t.detail}>
                          {t.detail}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={(e) => {
            if (e.shiftKey) {
              void window.pixelmaster?.openLogsDir?.();
            } else {
              void window.pixelmaster?.exportDiagnosticLogs?.();
            }
          }}
          title="导出诊断日志（点击导出日志文件，Shift+点击打开日志目录）"
          className="h-8 w-8 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 flex items-center justify-center transition"
        >
          <FileText className="w-4 h-4 text-pm-text-2" />
        </button>

        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === 'dark' ? '切换至亮色主题' : '切换至暗色主题'}
          className="h-8 w-8 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 flex items-center justify-center transition"
        >
          {theme === 'dark' ? <Sun className="w-4 h-4 text-pm-gold" /> : <Moon className="w-4 h-4 text-pm-text-2" />}
        </button>

        <button
          type="button"
          disabled={!canSync}
          onClick={onOpenSync}
          title={
            autoSync
              ? `同步配置（自动同步已启用）(${MOD_KEY_LABEL}+Shift+S)`
              : `同步当前照片配置到其他照片 (${MOD_KEY_LABEL}+Shift+S)`
          }
          className={`h-8 px-2.5 rounded-md border text-xs flex items-center gap-1.5 transition disabled:opacity-40 ${
            autoSync
              ? 'bg-pm-success/15 hover:bg-pm-hover border-pm-success/50 text-pm-success'
              : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border text-pm-text-1'
          }`}
        >
          <CopyCheck className="w-4 h-4" />
          <span>{autoSync ? '自动同步' : '同步配置'}</span>
          {autoSync && <span className="w-1.5 h-1.5 rounded-full bg-pm-success" />}
        </button>

        {photoCount > 0 && onPrepareProject && (
          <button
            type="button"
            onClick={prepSnapshot?.running ? onCancelPrepareProject : onPrepareProject}
            title={
              prepSnapshot?.running
                ? '点击取消全项目后台准备（支持断点续传）'
                : '在后台准备整个项目的 RAW 解码、缩略图与人像分析缓存（可随时中断并续传）'
            }
            className={`h-8 px-2.5 rounded-md border text-xs flex items-center gap-1.5 transition ${
              prepSnapshot?.running
                ? 'bg-pm-gold/15 hover:bg-pm-hover border-pm-gold/50 text-pm-gold'
                : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border text-pm-text-1'
            }`}
          >
            {prepSnapshot?.running ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin text-pm-gold" />
                <span>
                  准备 {prepSnapshot.completed}/{prepSnapshot.total} · 取消
                </span>
              </>
            ) : (
              <span>准备<span className="max-xl:sr-only">整个</span>项目</span>
            )}
          </button>
        )}

        {hasPhoto && photoStage !== 'idle' && photoStage !== 'exact_preview_ready' && (
          <span className="px-1.5 py-0.5 rounded bg-pm-surface-3 border border-pm-border text-[10px] text-pm-text-3">
            {photoStage === 'proxy_visible'
              ? '代理预览'
              : photoStage === 'source_ready'
                ? '原图就绪'
                : '语义就绪'}
          </span>
        )}

        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onOpenExport}
          className="h-8 px-3.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-white font-medium text-xs flex items-center gap-1.5 transition shadow-sm"
        >
          <Download className="w-4 h-4" />
          <span>导出</span>
        </button>
      </div>
    </header>
  );
});
