import { useEffect, useState } from "react";
import { useStore } from "../store";

/** Bottom filmstrip: thumbnails, click to switch, right-click to remove. */
export default function Filmstrip({
  onSelect,
  onRemove,
}: {
  onSelect: (index: number) => void;
  onRemove: (index: number) => void;
}) {
  const photos = useStore((s) => s.photos);
  const currentIndex = useStore((s) => s.currentIndex);
  const loading = useStore((s) => s.loading);
  const source = useStore((s) => s.source);
  const [menu, setMenu] = useState<{ x: number; y: number; index: number } | null>(null);

  useEffect(() => {
    if (!menu) return;
    const close = () => setMenu(null);
    window.addEventListener("pointerdown", close);
    window.addEventListener("blur", close);
    return () => {
      window.removeEventListener("pointerdown", close);
      window.removeEventListener("blur", close);
    };
  }, [menu]);

  if (photos.length === 0) return null;

  return (
    <div className="flex h-[88px] shrink-0 items-center gap-2 overflow-x-auto border-t border-[var(--hairline)] bg-[var(--panel)] px-3">
      {photos.map((p) => (
        <button
          key={p.index}
          onClick={() => {
            if (loading) return;
            if (p.index !== currentIndex || source === null) onSelect(p.index);
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            if (loading) return;
            setMenu({ x: e.clientX, y: e.clientY, index: p.index });
          }}
          title={p.name}
          className={`relative h-[64px] w-[64px] shrink-0 overflow-hidden rounded border transition ${
            p.index === currentIndex
              ? "border-[var(--accent)] shadow-[0_0_0_1px_var(--accent)]"
              : "border-[var(--hairline)] opacity-70 hover:opacity-100"
          }`}
        >
          {p.thumb ? (
            <img src={p.thumb} alt={p.name} className="h-full w-full object-cover" />
          ) : (
            <span className="grid h-full w-full place-items-center text-[10px] text-[var(--text-2)]">
              …
            </span>
          )}
          {p.broken && (
            <span className="absolute inset-0 grid place-items-center bg-black/60 text-[10px] text-red-300">
              无法打开
            </span>
          )}
        </button>
      ))}

      {menu && (
        <div
          className="fixed z-50 min-w-36 rounded-md border border-[var(--hairline)] bg-[var(--panel)] py-1 shadow-xl"
          style={{ left: menu.x, top: menu.y, transform: "translateY(-100%)" }}
          onPointerDown={(e) => e.stopPropagation()}
        >
          <button
            disabled={loading}
            className="w-full px-3 py-1.5 text-left text-xs text-red-600 hover:bg-black/5 disabled:cursor-not-allowed disabled:opacity-50"
            onClick={() => {
              const i = menu.index;
              setMenu(null);
              if (window.confirm(`将「${photos[i]?.name ?? ""}」从项目中删除？（不会删除原文件）`)) {
                onRemove(i);
              }
            }}
          >
            从项目中删除
          </button>
        </div>
      )}
    </div>
  );
}
