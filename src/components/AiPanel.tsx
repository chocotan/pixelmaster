import { useState } from "react";
import { useStore } from "../store";
import { deleteFace } from "../api/ipc";

const pendingFaceMutationPaths = new Set<string>();

/** AI 精修面板：目标选择（所有人 / 单人，像素蛋糕语义）+ 人脸管理。 */
export default function AiPanel() {
  const ai = useStore((s) => s.ai);
  const activeFace = useStore((s) => s.activeFace);
  const setActiveFace = useStore((s) => s.setActiveFace);
  const currentIndex = useStore((s) => s.currentIndex);
  const photoPath = useStore((s) => s.photos[s.currentIndex]?.path);
  const [deleting, setDeleting] = useState(false);

  if (!ai) {
    return <div className="text-[11px] text-[var(--text-3)]">分析中或无可用模型…</div>;
  }
  if (ai.faces.length === 0) {
    return <div className="text-[11px] text-[var(--text-3)]">未检测到人脸</div>;
  }

  const onDelete = async (i: number) => {
    if (!photoPath || pendingFaceMutationPaths.has(photoPath)) return;
    pendingFaceMutationPaths.add(photoPath);
    setDeleting(true);
    const state = useStore.getState();
    const targetAtStart = state.activeInstanceId;
    const activeFaceAtStart = state.activeFace;
    const previousRevision = state.beginRegionMutation();
    // 冻结期望身份：后端仅在该 instanceId 仍对位 face[i] 时删除
    const expectedInstanceId = state.ai?.faces[i]?.instanceId ?? null;
    try {
      const result = await deleteFace(
        currentIndex,
        i,
        photoPath,
        previousRevision,
        expectedInstanceId,
      );
      const current = useStore.getState();
      // 应用前再次校验：仍是同一张照片，且 revision 仍是我们乐观推进的那一个
      if (
        current.photos[current.currentIndex]?.path !== photoPath ||
        current.regionRevision !== previousRevision + 1
      ) {
        console.warn("delete face result ignored: context changed");
        return;
      }
      current.setRegionRevision(result.revision);
      if (
        current.activeInstanceId !== targetAtStart ||
        current.activeFace !== activeFaceAtStart
      ) {
        current.replaceAIKeepingTarget(result.ai);
      } else if (result.activeInstanceId !== null) {
        current.loadAIState(result.ai, result.activeInstanceId, activeFaceAtStart);
      } else {
        const remappedActiveFace =
          activeFaceAtStart === i
            ? -1
            : activeFaceAtStart > i
              ? activeFaceAtStart - 1
              : activeFaceAtStart;
        current.loadAIState(result.ai, null, remappedActiveFace);
      }
    } catch (error) {
      // 失败只回滚自己的乐观 revision，不动 target
      const current = useStore.getState();
      if (
        current.photos[current.currentIndex]?.path === photoPath &&
        current.regionRevision === previousRevision + 1
      ) {
        current.setRegionRevision(previousRevision);
      }
      console.error("delete face failed", error);
    } finally {
      pendingFaceMutationPaths.delete(photoPath);
      setDeleting(false);
    }
  };

  const chip = (active: boolean) =>
    `rounded border px-2 py-0.5 text-[11px] transition ${
      active
        ? "border-[var(--accent)] bg-[var(--accent)]/15 text-[var(--text)]"
        : "border-[var(--hairline)] text-[var(--text-2)] hover:text-[var(--text)]"
    }`;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1.5">
        <button className={chip(activeFace === -1)} onClick={() => setActiveFace(-1)}>
          所有人
        </button>
        {ai.faces.map((f, i) => (
          <span key={f.instanceId ?? i} className="group relative">
            <button className={chip(activeFace === i)} onClick={() => setActiveFace(i)}>
              人脸{i + 1}
              <span className="ml-1 opacity-50">{(f.score * 100) | 0}%</span>
            </button>
            <button
              title="删除该人脸"
              disabled={deleting}
              onClick={() => onDelete(i)}
              className="absolute -right-1.5 -top-1.5 hidden h-4 w-4 place-items-center rounded-full bg-red-500/90 text-[9px] text-white group-hover:grid disabled:cursor-not-allowed disabled:opacity-40"
            >
              ×
            </button>
          </span>
        ))}
      </div>
    </div>
  );
}
