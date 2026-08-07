import { useEffect, useState } from "react";
import { getThumbnail, listProjects } from "../api/ipc";
import type { ProjectSummary } from "../types";
import { useStore } from "../store";

/** Project home — grid of project cards, PixCake-style. */
export default function Home({
  onOpen,
  onCreate,
}: {
  onOpen: (path: string) => void;
  onCreate: (name: string) => void;
}) {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [covers, setCovers] = useState<Record<string, string>>({});
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [dragActive, setDragActive] = useState(false);
  const [dragOverPath, setDragOverPath] = useState<string | null>(null);
  const loading = useStore((state) => state.loading);

  // global drag state dispatched by useImageLoader's onDragDropEvent listener
  useEffect(() => {
    const onDrag = (e: Event) => {
      const d = (e as CustomEvent).detail as { active: boolean; x?: number; y?: number };
      setDragActive(d.active);
      if (d.active && d.x !== undefined && d.y !== undefined) {
        const el = document.elementFromPoint(d.x, d.y)?.closest("[data-project-path]");
        setDragOverPath(el?.getAttribute("data-project-path") ?? null);
      } else {
        setDragOverPath(null);
      }
    };
    window.addEventListener("pm-drag", onDrag);
    return () => window.removeEventListener("pm-drag", onDrag);
  }, []);

  useEffect(() => {
    listProjects().then(setProjects).catch(() => {});
  }, []);

  useEffect(() => {
    for (const p of projects) {
      if (!p.coverPath || covers[p.path]) continue;
      getThumbnail(p.coverPath)
        .then((buf) => {
          const url = URL.createObjectURL(new Blob([buf], { type: "image/jpeg" }));
          setCovers((c) => ({ ...c, [p.path]: url }));
        })
        .catch(() => {});
    }
  }, [projects, covers]);

  return (
    <div className="h-full overflow-y-auto bg-[var(--bg)] p-8">
      <div className="mx-auto max-w-5xl">
        <h1 className="mb-1 text-lg font-semibold">工程</h1>
        <p className="mb-6 text-xs text-[var(--text-2)]">所有修改自动保存 · 工程目录 ~/PixelMaster</p>

        <div className="grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-4">
          <button
            disabled={loading}
            onClick={() => {
              setCreating(true);
              setName("");
            }}
            className="grid aspect-[4/3] place-items-center rounded-lg border border-dashed border-[var(--hairline)] text-[var(--text-2)] transition hover:border-[var(--accent)] hover:text-[var(--accent)]"
          >
            <span className="text-3xl">＋</span>
            <span className="text-xs">新建工程</span>
          </button>

          {projects.map((p) => (
            <button
              key={p.path}
              data-project-path={p.path}
              onClick={() => onOpen(p.path)}
              disabled={loading}
              className={`group overflow-hidden rounded-lg border bg-[var(--panel)] text-left transition hover:border-[var(--accent)] ${
                dragOverPath === p.path
                  ? "border-[var(--accent)] ring-2 ring-[var(--accent)]"
                  : "border-[var(--hairline)]"
              }`}
            >
              <div className="aspect-[4/3] w-full bg-black/30">
                {covers[p.path] ? (
                  <img src={covers[p.path]} alt="" className="h-full w-full object-cover" />
                ) : (
                  <div className="grid h-full place-items-center text-2xl text-[var(--text-2)]">▨</div>
                )}
              </div>
              <div className="p-2.5">
                <div className="truncate text-xs font-medium">{p.name}</div>
                <div className="mt-0.5 text-[10px] text-[var(--text-2)]">
                  {p.photoCount} 张 ·{" "}
                  {p.mtimeMs ? new Date(p.mtimeMs).toLocaleDateString("zh-CN") : ""}
                </div>
              </div>
            </button>
          ))}
        </div>
      </div>

      {dragActive && (
        <div className="pointer-events-none fixed inset-0 z-40 grid place-items-center">
          <div className="rounded-lg bg-black/70 px-5 py-3 text-sm text-white">
            {dragOverPath ? "松开导入到此工程" : "松开创建新工程并导入"}
          </div>
        </div>
      )}

      {creating && (
        <div
          className="fixed inset-0 z-50 grid place-items-center bg-black/50"
          onClick={() => setCreating(false)}
        >
          <div
            className="w-80 rounded-lg border border-[var(--hairline)] bg-[var(--panel)] p-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 text-sm font-semibold">新建工程</div>
            <input
              autoFocus
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && name.trim() && !loading) onCreate(name.trim());
                if (e.key === "Escape") setCreating(false);
              }}
              placeholder="工程名称"
              className="mb-3 w-full rounded border border-[var(--hairline)] bg-[var(--bg)] px-2.5 py-1.5 text-sm outline-none focus:border-[var(--accent)]"
            />
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setCreating(false)}
                className="rounded px-3 py-1 text-xs text-[var(--text-2)]"
              >
                取消
              </button>
              <button
                onClick={() => name.trim() && onCreate(name.trim())}
                className="rounded bg-[var(--accent)] px-3 py-1 text-xs font-semibold text-white disabled:opacity-40"
                disabled={!name.trim() || loading}
              >
                创建
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
