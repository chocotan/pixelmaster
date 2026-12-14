import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  ChevronDown,
  FolderOpen,
  FolderPlus,
  Image as ImageIcon,
  ImagePlus,
  Moon,
  Pencil,
  Plus,
  Sparkles,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import type { BackendInfo, ProjectSummary } from '../types/editor';
import type { ResolvedTheme } from '../state/theme';

interface ProjectHomeProps {
  backend: BackendInfo | null;
  theme: ResolvedTheme;
  projects: ProjectSummary[];
  thumbnails: Record<string, string>;
  errorMsg: string | null;
  onToggleTheme: () => void;
  onDismissError: () => void;
  onCreateProject: (name: string) => void;
  onOpenProject: (projectPath: string) => void;
  onRenameProject: (projectPath: string, newName: string) => void;
  onDeleteProject: (projectPath: string) => void;
  onImportPhotosProject: () => void;
  onImportFolderProject: () => void;
}

export const ProjectHome: React.FC<ProjectHomeProps> = ({
  backend: _backend,
  theme,
  projects,
  thumbnails,
  errorMsg,
  onToggleTheme,
  onDismissError,
  onCreateProject,
  onOpenProject,
  onRenameProject,
  onDeleteProject,
  onImportPhotosProject,
  onImportFolderProject,
}) => {
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [importMenuOpen, setImportMenuOpen] = useState(false);
  const importMenuRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!importMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (importMenuRef.current && !importMenuRef.current.contains(e.target as Node)) setImportMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setImportMenuOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [importMenuOpen]);
  const [editingPath, setEditingPath] = useState<string | null>(null);
  const [editingName, setEditingName] = useState('');
  const [confirmDeletePath, setConfirmDeletePath] = useState<string | null>(null);

  const defaultProjectName = `PixelMaster_${new Date().toISOString().slice(0, 10)}`;

  const handleCreateSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onCreateProject(newName.trim() || defaultProjectName);
    setNewName('');
    setCreateModalOpen(false);
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-pm-surface-0 text-pm-text-1 overflow-hidden select-none">
      <header className="h-12 bg-pm-surface-2 border-b border-pm-border px-6 flex items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-[#EE2B5B] via-[#8B5CF6] to-[#38BDF8] text-white flex items-center justify-center shadow">
            <Sparkles className="w-3.5 h-3.5" />
          </div>
          <h1 className="font-semibold text-sm tracking-tight text-white">
            PixelMaster Studio
          </h1>
        </div>
        <button
          type="button"
          onClick={onToggleTheme}
          title={theme === 'dark' ? '切换至亮色主题' : '切换至暗色主题'}
          className="h-7 px-2.5 rounded-md bg-pm-surface-3 hover:bg-pm-hover border border-pm-border text-xs text-pm-text-1 flex items-center gap-1.5 transition"
        >
          {theme === 'dark' ? (
            <>
              <Sun className="w-3.5 h-3.5 text-pm-gold" />
              <span>亮色</span>
            </>
          ) : (
            <>
              <Moon className="w-3.5 h-3.5 text-pm-text-muted" />
              <span>暗色</span>
            </>
          )}
        </button>
      </header>

      {errorMsg && (
        <div className="bg-[#381A22] border-b border-[#803044] px-6 py-1.5 text-xs text-[#F5B0C0] flex justify-between items-center shrink-0">
          <span>{errorMsg}</span>
          <button type="button" onClick={onDismissError} className="underline ml-4">
            关闭
          </button>
        </div>
      )}

      <main className="flex-1 overflow-y-auto px-6 py-6 max-w-6xl w-full mx-auto space-y-6">
        <section className="flex items-center gap-3">
          <button
            type="button"
            onClick={() => {
              setNewName('');
              setImportMenuOpen(false);
              setCreateModalOpen(true);
            }}
            className="h-9 px-4 rounded-lg bg-pm-accent hover:bg-pm-accent-hover text-white font-medium text-xs flex items-center gap-1.5 transition shadow-sm"
          >
            <Plus className="w-4 h-4" />
            <span>新建项目</span>
          </button>

          <div ref={importMenuRef} className="relative">
            <button
              type="button"
              onClick={() => setImportMenuOpen((v) => !v)}
              className="h-9 px-4 rounded-lg bg-pm-surface-2 hover:bg-pm-surface-3 border border-pm-border text-xs text-pm-text-1 font-medium flex items-center gap-1.5 transition"
            >
              <ImagePlus className="w-4 h-4 text-pm-accent" />
              <span>导入图片</span>
              <ChevronDown className="w-3.5 h-3.5 text-pm-text-3" />
            </button>

            {importMenuOpen && (
              <div className="absolute left-0 top-10 w-52 rounded-lg bg-pm-surface-3 border border-pm-border-strong shadow-2xl py-1 z-40">
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onImportPhotosProject();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-pm-text-1 hover:bg-pm-hover flex items-center gap-2"
                >
                  <ImagePlus className="w-3.5 h-3.5 text-pm-accent shrink-0" />
                  <div>
                    <div>选择图片</div>
                    <div className="text-[10px] text-pm-text-3">多选图片直接创建项目</div>
                  </div>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setImportMenuOpen(false);
                    onImportFolderProject();
                  }}
                  className="w-full px-3 py-2 text-left text-xs text-pm-text-1 hover:bg-pm-hover flex items-center gap-2"
                >
                  <FolderOpen className="w-3.5 h-3.5 text-pm-gold shrink-0" />
                  <div>
                    <div>选择文件夹</div>
                    <div className="text-[10px] text-pm-text-3">扫描文件夹内图片创建项目</div>
                  </div>
                </button>
              </div>
            )}
          </div>
        </section>

        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-pm-text-1">
              全部项目 ({projects.length})
            </h2>
          </div>

          {projects.length === 0 ? (
            <div className="rounded-xl border border-dashed border-pm-border bg-pm-surface-1 py-16 flex flex-col items-center justify-center gap-3 text-center">
              <FolderPlus className="w-10 h-10 text-pm-text-muted" />
              <p className="text-sm text-pm-text-2">还没有项目</p>
              <p className="text-xs text-pm-text-muted">
                点击上方「新建项目」或「导入图片」开始
              </p>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
              {projects.map((proj) => {
                const coverThumb = proj.coverPath ? thumbnails[proj.coverPath] : undefined;
                const isEditing = editingPath === proj.path;
                const isConfirmDelete = confirmDeletePath === proj.path;

                return (
                  <div
                    key={proj.path}
                    className="group rounded-xl bg-pm-surface-2 border border-pm-border hover:border-pm-accent/80 overflow-hidden transition flex flex-col"
                  >
                    <button
                      type="button"
                      onClick={() => onOpenProject(proj.path)}
                      className="relative aspect-[16/10] w-full bg-pm-surface-0 overflow-hidden flex items-center justify-center text-left"
                    >
                      {coverThumb ? (
                        <img
                          src={coverThumb}
                          alt={proj.name}
                          className="w-full h-full object-cover group-hover:scale-[1.02] transition-transform duration-200"
                        />
                      ) : (
                        <div className="flex flex-col items-center gap-1.5 text-pm-text-muted">
                          <ImageIcon className="w-8 h-8 opacity-60" />
                          <span className="text-[11px]">暂无照片</span>
                        </div>
                      )}
                      <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded-full bg-black/65 backdrop-blur-xs border border-white/20 text-[10px] text-white font-mono">
                        {proj.photoCount} 张
                      </span>
                    </button>

                    <div className="p-3 flex items-center justify-between gap-2 bg-pm-surface-2">
                      {isEditing ? (
                        <div className="flex items-center gap-1.5 flex-1 min-w-0">
                          <input
                            type="text"
                            autoFocus
                            value={editingName}
                            onChange={(e) => setEditingName(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' && editingName.trim()) {
                                onRenameProject(proj.path, editingName.trim());
                                setEditingPath(null);
                              } else if (e.key === 'Escape') {
                                setEditingPath(null);
                              }
                            }}
                            className="flex-1 min-w-0 h-7 bg-pm-surface-0 border border-pm-accent rounded px-2 text-xs text-pm-text-1 outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => {
                              if (editingName.trim()) {
                                onRenameProject(proj.path, editingName.trim());
                              }
                              setEditingPath(null);
                            }}
                            className="p-1 text-pm-success hover:bg-pm-surface-3 rounded"
                            title="确认"
                          >
                            <Check className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setEditingPath(null)}
                            className="p-1 text-pm-text-3 hover:bg-pm-surface-3 rounded"
                            title="取消"
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ) : isConfirmDelete ? (
                        <div className="flex items-center justify-between gap-2 flex-1 min-w-0">
                          <span className="text-[11px] text-[#F5B0C0] truncate">确认删除项目？</span>
                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                onDeleteProject(proj.path);
                                setConfirmDeletePath(null);
                              }}
                              className="px-2 py-0.5 rounded bg-pm-accent hover:bg-pm-accent-hover text-white text-[11px]"
                            >
                              删除
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDeletePath(null)}
                              className="px-2 py-0.5 rounded bg-pm-surface-3 text-pm-text-1 text-[11px]"
                            >
                              取消
                            </button>
                          </div>
                        </div>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => onOpenProject(proj.path)}
                            className="flex-1 text-left min-w-0"
                          >
                            <div className="text-xs font-medium text-pm-text-1 group-hover:text-pm-accent truncate">
                              {proj.name}
                            </div>
                          </button>

                          <div className="flex items-center gap-1 shrink-0">
                            <button
                              type="button"
                              onClick={() => {
                                setConfirmDeletePath(null);
                                setEditingPath(proj.path);
                                setEditingName(proj.name);
                              }}
                              title="重命名项目"
                              className="p-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover text-pm-text-2 hover:text-white"
                            >
                              <Pencil className="w-3.5 h-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setEditingPath(null);
                                setConfirmDeletePath(proj.path);
                              }}
                              title="删除项目"
                              className="p-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover text-pm-text-2 hover:text-pm-accent"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          </div>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </main>

      {createModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
          onClick={() => setCreateModalOpen(false)}
        >
          <form
            onSubmit={handleCreateSubmit}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm rounded-xl bg-pm-surface-2 border border-pm-border-strong shadow-2xl p-5 space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-pm-text-1">新建项目</h3>
              <button
                type="button"
                onClick={() => setCreateModalOpen(false)}
                className="p-1 rounded hover:bg-pm-surface-3 text-pm-text-3 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <input
              type="text"
              autoFocus
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Escape') setCreateModalOpen(false);
              }}
              placeholder={`项目名称（默认：${defaultProjectName}）`}
              className="h-9 w-full bg-pm-surface-0 border border-pm-border focus:border-pm-accent rounded-lg px-3 text-xs text-pm-text-1 outline-none"
            />

            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setCreateModalOpen(false)}
                className="h-8 px-3.5 rounded-lg bg-pm-surface-3 hover:bg-pm-hover text-xs text-pm-text-1"
              >
                取消
              </button>
              <button
                type="submit"
                className="h-8 px-4 rounded-lg bg-pm-accent hover:bg-pm-accent-hover text-white font-medium text-xs"
              >
                创建
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
