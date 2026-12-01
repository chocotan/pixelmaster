import React, { useState } from 'react';
import {
  Check,
  Cpu,
  FolderOpen,
  FolderPlus,
  Image as ImageIcon,
  Pencil,
  Plus,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import type { BackendInfo, ProjectSummary } from '../types/editor';

interface ProjectHomeProps {
  backend: BackendInfo | null;
  projects: ProjectSummary[];
  thumbnails: Record<string, string>;
  errorMsg: string | null;
  onDismissError: () => void;
  onCreateProject: (name: string) => void;
  onOpenProject: (projectPath: string) => void;
  onRenameProject: (projectPath: string, newName: string) => void;
  onDeleteProject: (projectPath: string) => void;
  onQuickOpenPhotos: () => void;
  onQuickOpenFolder: () => void;
}

export const ProjectHome: React.FC<ProjectHomeProps> = ({
  backend,
  projects,
  thumbnails,
  errorMsg,
  onDismissError,
  onCreateProject,
  onOpenProject,
  onRenameProject,
  onDeleteProject,
  onQuickOpenPhotos,
  onQuickOpenFolder,
}) => {
  const [newName, setNewName] = useState('');
  const [editingPath, setEditingPath] = useState<string | null>(null);
  const [editingName, setEditingName] = useState('');
  const [confirmDeletePath, setConfirmDeletePath] = useState<string | null>(null);

  const handleCreateSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onCreateProject(newName.trim());
    setNewName('');
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-[#111113] text-[#ECECEF] overflow-hidden select-none">
      <header className="h-13 bg-[#18181A] border-b border-[#252529] px-6 flex items-center justify-between gap-4 shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-[#EE2B5B] via-[#8B5CF6] to-[#38BDF8] text-white flex items-center justify-center shadow">
            <Sparkles className="w-4 h-4" />
          </div>
          <div>
            <h1 className="font-semibold text-sm tracking-tight text-white">
              PixelMaster Studio
            </h1>
            <p className="text-[11px] text-[#8E8E98]">项目管理 · 本地精修图库</p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {backend && (
            <div
              className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded bg-[#121214] border border-[#26262C] text-[11px] text-[#9A9AA6]"
              title={backend.workerPath}
            >
              <Cpu className="w-3.5 h-3.5 text-[#4EC978]" />
              <span>
                {backend.deviceName} · {backend.backend.toUpperCase()}
              </span>
            </div>
          )}

          <button
            type="button"
            onClick={onQuickOpenFolder}
            className="h-8 px-3 rounded-md bg-[#222226] hover:bg-[#2C2C32] border border-[#303038] text-xs text-[#E2E2EA] flex items-center gap-1.5 transition"
          >
            <FolderOpen className="w-3.5 h-3.5 text-[#E5A93B]" />
            <span>导入文件夹</span>
          </button>

          <button
            type="button"
            onClick={onQuickOpenPhotos}
            className="h-8 px-3.5 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white font-medium text-xs flex items-center gap-1.5 transition"
          >
            <FolderPlus className="w-3.5 h-3.5" />
            <span>直接修图</span>
          </button>
        </div>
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
        <section className="rounded-xl bg-[#18181A] border border-[#26262C] p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <FolderPlus className="w-4 h-4 text-[#EE2B5B]" />
              <span>新建修图项目</span>
            </h2>
            <p className="text-xs text-[#8E8E98]">
              创建独立 .pmp 工程文件夹，自动保存调色、人像精修、局部蒙版与裁剪历史。
            </p>
          </div>

          <form onSubmit={handleCreateSubmit} className="flex items-center gap-2 w-full md:w-auto">
            <input
              type="text"
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder={`项目名称 (默认: PixelMaster_${new Date().toISOString().slice(0, 10)})`}
              className="h-9 w-full md:w-72 bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded-lg px-3 text-xs text-[#ECECEF] outline-none"
            />
            <button
              type="submit"
              className="h-9 px-4 rounded-lg bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white font-medium text-xs flex items-center gap-1.5 shrink-0 transition"
            >
              <Plus className="w-4 h-4" />
              <span>创建项目</span>
            </button>
          </form>
        </section>

        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#ECECEF]">
              全部图库项目 ({projects.length})
            </h2>
          </div>

          {projects.length === 0 ? (
            <div className="rounded-xl border border-dashed border-[#2C2C34] bg-[#151517] py-16 flex flex-col items-center justify-center gap-3 text-center">
              <FolderPlus className="w-10 h-10 text-[#464652]" />
              <p className="text-sm text-[#A2A2AD]">还没有本地图库项目</p>
              <p className="text-xs text-[#6E6E78]">
                点击上方「创建项目」新建图库，或点击「直接修图 / 导入文件夹」立即开始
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
                    className="group rounded-xl bg-[#18181A] border border-[#26262C] hover:border-[#EE2B5B]/80 overflow-hidden transition flex flex-col"
                  >
                    <button
                      type="button"
                      onClick={() => onOpenProject(proj.path)}
                      className="relative aspect-[16/10] w-full bg-[#0E0E10] overflow-hidden flex items-center justify-center text-left"
                    >
                      {coverThumb ? (
                        <img
                          src={coverThumb}
                          alt={proj.name}
                          className="w-full h-full object-cover group-hover:scale-[1.02] transition-transform duration-200"
                        />
                      ) : (
                        <div className="flex flex-col items-center gap-1.5 text-[#50505F]">
                          <ImageIcon className="w-8 h-8 opacity-60" />
                          <span className="text-[11px]">空项目 · 点击导入照片</span>
                        </div>
                      )}
                      <span className="absolute top-2.5 right-2.5 px-2 py-0.5 rounded-full bg-black/75 border border-[#2F2F3B] text-[10px] text-[#ECECEF] font-mono">
                        {proj.photoCount} 张
                      </span>
                    </button>

                    <div className="p-3 flex items-center justify-between gap-2 bg-[#18181A]">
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
                            className="flex-1 min-w-0 h-7 bg-[#111113] border border-[#EE2B5B] rounded px-2 text-xs text-[#ECECEF] outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => {
                              if (editingName.trim()) {
                                onRenameProject(proj.path, editingName.trim());
                              }
                              setEditingPath(null);
                            }}
                            className="p-1 text-[#4EC978] hover:bg-[#24242A] rounded"
                            title="确认"
                          >
                            <Check className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => setEditingPath(null)}
                            className="p-1 text-[#8B8B98] hover:bg-[#24242A] rounded"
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
                              className="px-2 py-0.5 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-[11px]"
                            >
                              删除
                            </button>
                            <button
                              type="button"
                              onClick={() => setConfirmDeletePath(null)}
                              className="px-2 py-0.5 rounded bg-[#25252C] text-[#D2D2DA] text-[11px]"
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
                            <div className="text-xs font-medium text-[#ECECEF] group-hover:text-[#EE2B5B] truncate">
                              {proj.name}
                            </div>
                            <div className="text-[10px] text-[#787882] truncate">点击进入修图工作区</div>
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
                              className="p-1.5 rounded bg-[#202025] hover:bg-[#2B2B32] text-[#9E9EAA] hover:text-white"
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
                              className="p-1.5 rounded bg-[#202025] hover:bg-[#2B2B32] text-[#9E9EAA] hover:text-[#EE2B5B]"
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
    </div>
  );
};
