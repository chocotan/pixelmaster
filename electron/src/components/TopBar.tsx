import React from 'react';
import {
  FolderOpen,
  Download,
  Undo2,
  Redo2,
  SplitSquareHorizontal,
  Eye,
  RotateCcw,
  Cpu,
  ZoomIn,
  ZoomOut,
  Maximize2,
  Pencil,
  Trash2,
} from 'lucide-react';
import type { BackendInfo, ProjectSummary } from '../types/editor';

interface TopBarProps {
  backend: BackendInfo | null;
  projectTitle: string;
  projects: ProjectSummary[];
  activeProjectPath: string | null;
  canUndo: boolean;
  canRedo: boolean;
  compareMode: 'none' | 'before' | 'split';
  zoomPct: number;
  hasPhoto: boolean;
  onSelectProject: (projectPath: string) => void;
  onCreateProject: () => void;
  onRenameProject: () => void;
  onDeleteProject: () => void;
  onOpenPhotos: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onCycleCompare: (mode: 'none' | 'before' | 'split') => void;
  onZoomChange: (nextZoom: number) => void;
  onZoomFit: () => void;
  onResetAll: () => void;
  onOpenExport: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({
  backend,
  projectTitle,
  projects,
  activeProjectPath,
  canUndo,
  canRedo,
  compareMode,
  zoomPct,
  hasPhoto,
  onSelectProject,
  onCreateProject,
  onRenameProject,
  onDeleteProject,
  onOpenPhotos,
  onUndo,
  onRedo,
  onCycleCompare,
  onZoomChange,
  onZoomFit,
  onResetAll,
  onOpenExport,
}) => {
  return (
    <header className="h-12 bg-[#18181D] border-b border-[#2B2B35] px-3 flex items-center justify-between gap-3 select-none shrink-0">
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2 pr-2 border-r border-[#2B2B35]">
          <div className="w-6 h-6 rounded-md bg-[#FFDD4C] text-[#141418] font-bold text-xs flex items-center justify-center">
            PM
          </div>
          <span className="font-semibold text-sm tracking-tight text-[#ECECEF]">PixelMaster</span>
        </div>

        <select
          value={activeProjectPath ?? ''}
          onChange={(e) => {
            if (e.target.value === '__new__') {
              onCreateProject();
            } else if (e.target.value) {
              onSelectProject(e.target.value);
            }
          }}
          className="h-7 max-w-[160px] bg-[#141418] border border-[#2F2F3B] rounded px-2 text-xs text-[#D2D2DA] outline-none"
          title="切换或新建 .pmp 工程"
        >
          <option value="">临时工作区</option>
          {projects.map((proj) => (
            <option key={proj.path} value={proj.path}>
              {proj.name} ({proj.photoCount})
            </option>
          ))}
          <option value="__new__">+ 新建工程...</option>
        </select>

        {activeProjectPath && (
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onRenameProject}
              title="重命名当前工程"
              className="h-7 px-1.5 rounded bg-[#202027] hover:bg-[#2B2B35] border border-[#2F2F3B] text-[#A2A2AD] hover:text-[#ECECEF]"
            >
              <Pencil className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={onDeleteProject}
              title="移除当前工程"
              className="h-7 px-1.5 rounded bg-[#202027] hover:bg-[#2B2B35] border border-[#2F2F3B] text-[#A2A2AD] hover:text-[#E06C6A]"
            >
              <Trash2 className="w-3 h-3" />
            </button>
          </div>
        )}

        <button
          type="button"
          onClick={onOpenPhotos}
          className="h-7 px-2.5 rounded bg-[#23232B] hover:bg-[#2E2E39] border border-[#353543] text-xs text-[#ECECEF] flex items-center gap-1.5 transition"
        >
          <FolderOpen className="w-3.5 h-3.5 text-[#FFDD4C]" />
          <span>打开照片 / RAW</span>
        </button>

        <span className="text-xs text-[#8B8B98] truncate max-w-[160px]" title={projectTitle}>
          {projectTitle}
        </span>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={!canUndo}
          onClick={onUndo}
          title="撤销 (Ctrl+Z)"
          className="h-7 px-2 rounded bg-[#202027] hover:bg-[#2B2B35] disabled:opacity-35 border border-[#2F2F3B] text-xs flex items-center gap-1"
        >
          <Undo2 className="w-3.5 h-3.5" />
          <span>撤销</span>
        </button>
        <button
          type="button"
          disabled={!canRedo}
          onClick={onRedo}
          title="重做 (Ctrl+Y)"
          className="h-7 px-2 rounded bg-[#202027] hover:bg-[#2B2B35] disabled:opacity-35 border border-[#2F2F3B] text-xs flex items-center gap-1"
        >
          <Redo2 className="w-3.5 h-3.5" />
          <span>重做</span>
        </button>

        <div className="w-px h-4 bg-[#2E2E38] mx-1" />

        <button
          type="button"
          disabled={!hasPhoto}
          onClick={() => onCycleCompare(compareMode === 'before' ? 'none' : 'before')}
          title="原图对比 (\\)"
          className={`h-7 px-2 rounded border text-xs flex items-center gap-1 transition ${
            compareMode === 'before'
              ? 'bg-[#2D2818] border-[#FFDD4C] text-[#FFDD4C]'
              : 'bg-[#202027] border-[#2F2F3B] text-[#D2D2DA] hover:bg-[#2B2B35]'
          }`}
        >
          <Eye className="w-3.5 h-3.5" />
          <span>原图</span>
        </button>
        <button
          type="button"
          disabled={!hasPhoto}
          onClick={() => onCycleCompare(compareMode === 'split' ? 'none' : 'split')}
          title="左右分屏对比"
          className={`h-7 px-2 rounded border text-xs flex items-center gap-1 transition ${
            compareMode === 'split'
              ? 'bg-[#2D2818] border-[#FFDD4C] text-[#FFDD4C]'
              : 'bg-[#202027] border-[#2F2F3B] text-[#D2D2DA] hover:bg-[#2B2B35]'
          }`}
        >
          <SplitSquareHorizontal className="w-3.5 h-3.5" />
          <span>分屏</span>
        </button>

        <div className="w-px h-4 bg-[#2E2E38] mx-1" />

        <div className="flex items-center gap-1 bg-[#141418] border border-[#2B2B35] rounded px-1.5 h-7">
          <button
            type="button"
            onClick={() => onZoomChange(Math.max(0.2, zoomPct / 1.25))}
            className="text-[#9E9EAA] hover:text-[#ECECEF]"
            title="缩小"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <span className="text-[11px] font-mono w-11 text-center tabular-nums text-[#D2D2DA]">
            {Math.round(zoomPct * 100)}%
          </span>
          <button
            type="button"
            onClick={() => onZoomChange(Math.min(5, zoomPct * 1.25))}
            className="text-[#9E9EAA] hover:text-[#ECECEF]"
            title="放大"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={onZoomFit}
            className="text-[10px] text-[#8B8B98] hover:text-[#FFDD4C] pl-1 border-l border-[#2B2B35]"
            title="适应窗口"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
        </div>
      </div>

      <div className="flex items-center gap-2">
        {backend && (
          <div
            className="hidden xl:flex items-center gap-1.5 px-2 py-1 rounded bg-[#141418] border border-[#2B2B35] text-[10px] text-[#9BD1F5]"
            title={backend.workerPath}
          >
            <Cpu className="w-3 h-3 text-[#7ED496]" />
            <span>
              {backend.deviceName} · {backend.backend.toUpperCase()}
            </span>
          </div>
        )}

        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onResetAll}
          className="h-7 px-2.5 rounded bg-[#202027] hover:bg-[#2B2B35] disabled:opacity-35 border border-[#2F2F3B] text-xs text-[#D2D2DA] flex items-center gap-1"
        >
          <RotateCcw className="w-3.5 h-3.5" />
          <span>全部重置</span>
        </button>

        <button
          type="button"
          disabled={!hasPhoto}
          onClick={onOpenExport}
          className="h-7 px-3 rounded bg-[#FFDD4C] hover:bg-[#FFE675] disabled:opacity-40 text-[#141418] font-semibold text-xs flex items-center gap-1.5 transition"
        >
          <Download className="w-3.5 h-3.5" />
          <span>导出图像</span>
        </button>
      </div>
    </header>
  );
};
