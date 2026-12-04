import React, { useState } from 'react';
import {
  ChevronDown,
  CopyCheck,
  Download,
  Home,
  ListChecks,
  Moon,
  Redo2,
  RotateCcw,
  Sun,
  Undo2,
} from 'lucide-react';
import type {
  BackendInfo,
  ExportTaskRecord,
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
  onGoHome: () => void;
  onToggleTheme: () => void;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  onSelectProject: (projectPath: string) => void;
  onUndo: () => void;
  onRedo: () => void;
  onResetAll: () => void;
  onOpenSync: () => void;
  onOpenExport: () => void;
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
  onGoHome,
  onToggleTheme,
  onWorkspaceModeChange,
  onSelectProject,
  onUndo,
  onRedo,
  onResetAll,
  onOpenSync,
  onOpenExport,
}) => {
  const [historyMenuOpen, setHistoryMenuOpen] = useState(false);
  const [progressOpen, setProgressOpen] = useState(false);

  const runningCount = (aiBusy ? 1 : 0) + (exporting ? 1 : 0) + tasks.filter((t) => t.status === 'running').length;

  return (
    <header className="relative h-11 bg-pm-surface-2 border-b border-pm-border px-3 flex items-center justify-between gap-3 select-none shrink-0 z-30">
      {/* Left: Home + Project title */}
      <div className="flex items-center gap-2.5 min-w-0">
        <button
          type="button"
          onClick={onGoHome}
          title="返回项目管理"
          className="w-7 h-7 rounded hover:bg-pm-surface-3 text-pm-text-1 hover:text-white flex items-center justify-center transition shrink-0"
        >
          <Home className="w-4 h-4" />
        </button>

        <div className="w-px h-3.5 bg-pm-hover" />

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
            className="h-7 max-w-[160px] bg-transparent hover:bg-pm-surface-3 rounded px-1.5 text-xs font-medium text-pm-text-1 outline-none cursor-pointer truncate"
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
            <span className="text-[11px] text-pm-text-muted truncate max-w-[140px] hidden xl:inline" title={projectTitle}>
              · {projectTitle}
            </span>
          )}
        </div>
      </div>

      {/* Center: 图库 / 精修 switcher */}
      <div className="flex items-center">
        <div className="flex items-center bg-pm-surface-0 border border-pm-border rounded-md p-0.5">
          <button
            type="button"
            onClick={() => onWorkspaceModeChange('library')}
            className={`h-6 px-5 rounded text-xs transition ${
              workspaceMode === 'library'
                ? 'bg-pm-hover text-white font-medium shadow-sm'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            图库
          </button>
          <button
            type="button"
            onClick={() => onWorkspaceModeChange('retouch')}
            className={`h-6 px-5 rounded text-xs transition ${
              workspaceMode === 'retouch'
                ? 'bg-pm-hover text-white font-medium shadow-sm'
                : 'text-pm-text-3 hover:text-pm-text-1'
            }`}
          >
            精修
          </button>
        </div>
      </div>

      {/* Right: Undo/Reset dropdown + Progress + Export */}
      <div className="flex items-center gap-2">
        <div className="relative flex items-center">
          <button
            type="button"
            disabled={!canUndo}
            onClick={onUndo}
            title={`撤销 (${MOD_KEY_LABEL}+Z)`}
            className="h-7 px-2 rounded-l hover:bg-pm-surface-3 disabled:opacity-35 text-pm-text-1 flex items-center transition"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setHistoryMenuOpen((v) => !v)}
            title="撤销 / 重做 / 重置操作"
            className="h-7 px-1 rounded-r hover:bg-pm-surface-3 text-pm-text-2 hover:text-white flex items-center transition"
          >
            <ChevronDown className="w-3 h-3" />
          </button>

          {historyMenuOpen && (
            <div
              className="absolute right-0 top-8 w-40 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-50 text-xs"
              onMouseLeave={() => setHistoryMenuOpen(false)}
            >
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

        <div className="relative">
          <button
            type="button"
            onClick={() => setProgressOpen((v) => !v)}
            className={`h-7 px-2.5 rounded-md border text-xs flex items-center gap-1.5 transition ${
              progressOpen
                ? 'bg-pm-surface-3 border-pm-border-strong text-white'
                : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border text-pm-text-1'
            }`}
          >
            <ListChecks className="w-3.5 h-3.5 text-pm-text-2" />
            <span>进度</span>
            {runningCount > 0 && (
              <span className="w-1.5 h-1.5 rounded-full bg-pm-accent animate-pulse" />
            )}
          </button>

          {progressOpen && (
            <div className="absolute right-0 top-8 w-72 rounded-lg bg-pm-surface-2 border border-pm-border-strong shadow-2xl p-3 z-50 space-y-2 text-xs">
              <div className="flex items-center justify-between text-pm-text-1 font-medium pb-1.5 border-b border-pm-border">
                <span>任务进度</span>
                <span className="text-[10px] text-pm-text-3">
                  {backend ? `${backend.deviceName}` : '本地引擎'}
                </span>
              </div>
              {aiBusy && (
                <div className="px-2 py-1.5 rounded bg-pm-surface-1 border border-pm-border text-[11px] text-pm-gold">
                  正在运行 AI 人脸与姿态识别...
                </div>
              )}
              {tasks.length === 0 && !aiBusy ? (
                <div className="text-[11px] text-pm-text-muted py-4 text-center">暂无进行中或历史导出任务</div>
              ) : (
                <div className="max-h-48 overflow-y-auto space-y-1.5">
                  {tasks.map((t) => (
                    <div
                      key={t.id}
                      className="px-2 py-1.5 rounded bg-pm-surface-1 border border-pm-border text-[11px] space-y-0.5"
                    >
                      <div className="flex items-center justify-between">
                        <span className="text-pm-text-1 truncate">{t.fileName}</span>
                        <span
                          className={
                            t.status === 'done'
                              ? 'text-pm-success'
                              : t.status === 'error'
                                ? 'text-pm-accent'
                                : 'text-pm-gold'
                          }
                        >
                          {t.status === 'done' ? '完成' : t.status === 'error' ? '失败' : '处理中'}
                        </span>
                      </div>
                      <div className="text-[10px] text-pm-text-3 truncate">{t.detail}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === 'dark' ? '切换至亮色主题' : '切换至暗色主题'}
          className="h-7 w-7 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-pm-text-1 hover:text-white flex items-center justify-center transition"
        >
          {theme === 'dark' ? <Sun className="w-3.5 h-3.5 text-pm-gold" /> : <Moon className="w-3.5 h-3.5 text-pm-text-muted" />}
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
          className={`h-7 px-2.5 rounded-md border text-xs flex items-center gap-1.5 transition disabled:opacity-40 ${
            autoSync
              ? 'bg-pm-surface-3 hover:bg-pm-hover border-[#356445] text-[#8CE6AA]'
              : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border text-pm-text-1'
          }`}
        >
          <CopyCheck className="w-3.5 h-3.5" />
          <span>{autoSync ? '自动同步' : '同步配置'}</span>
          {autoSync && <span className="w-1.5 h-1.5 rounded-full bg-pm-success" />}
        </button>

        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onOpenExport}
          className="h-7 px-3.5 rounded-md bg-pm-accent hover:bg-pm-accent-hover disabled:opacity-40 text-white font-medium text-xs flex items-center gap-1.5 transition shadow-sm"
        >
          <Download className="w-3.5 h-3.5" />
          <span>导出</span>
        </button>
      </div>
    </header>
  );
});
