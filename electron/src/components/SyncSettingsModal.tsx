import React, { useEffect } from 'react';
import { Check, CopyCheck, RefreshCw, X } from 'lucide-react';
import type { SyncGroups, SyncScope } from '../utils/syncSettings';

interface SyncSettingsModalProps {
  open: boolean;
  sourceName: string;
  totalPhotos: number;
  activeIndex: number;
  selectedOtherCount: number;
  followingCount: number;
  scope: SyncScope;
  groups: SyncGroups;
  autoSync: boolean;
  onScopeChange: (scope: SyncScope) => void;
  onGroupsChange: (groups: SyncGroups) => void;
  onAutoSyncChange: (enabled: boolean) => void;
  onConfirm: () => void;
  onClose: () => void;
}

const GROUP_ITEMS: Array<{
  key: keyof SyncGroups;
  label: string;
  desc: string;
}> = [
  {
    key: 'color',
    label: '基础调色、曲线与相机配置',
    desc: '曝光、白平衡、HSL、色彩分级、色调曲线、细节降噪与 DCP 配置',
  },
  {
    key: 'retouch',
    label: 'AI 人像精修与肤色',
    desc: '中性灰/质感磨皮、祛痘祛纹、美发祛皱、肤色统一与美牙亮眼',
  },
  {
    key: 'geometry',
    label: '面部塑形与美体液化',
    desc: '瘦脸五官微调、对称液化、瘦身长腿与天鹅颈等全部几何参数',
  },
  {
    key: 'localMasks',
    label: '局部蒙版与 AI 分区调整',
    desc: '局部调色曲线、AI 人像/背景分区蒙版与自定义画笔蒙版',
  },
  {
    key: 'crop',
    label: '裁剪、旋转与镜头校正',
    desc: '裁剪构图、水平矫正、畸变、暗角与色差校正',
  },
  {
    key: 'manual',
    label: '手动液化与修补笔画',
    desc: '手动液化推拉形变、冻结保护区与仿制图章/修复笔画',
  },
];

export const SyncSettingsModal: React.FC<SyncSettingsModalProps> = ({
  open,
  sourceName,
  totalPhotos,
  activeIndex,
  selectedOtherCount,
  followingCount,
  scope,
  groups,
  autoSync,
  onScopeChange,
  onGroupsChange,
  onAutoSyncChange,
  onConfirm,
  onClose,
}) => {
  useEffect(() => {
    if (!open) return;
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

  if (!open) return null;

  const otherTotal = Math.max(0, totalPhotos - 1);
  const targetCount =
    scope === 'all'
      ? otherTotal
      : scope === 'selected'
        ? selectedOtherCount
        : followingCount;
  const anyGroupSelected = Object.values(groups).some(Boolean);

  const toggleGroup = (key: keyof SyncGroups) => {
    onGroupsChange({ ...groups, [key]: !groups[key] });
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-xs flex items-center justify-center p-4 select-none"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[500px] rounded-xl bg-pm-surface-2 border border-pm-border shadow-2xl overflow-hidden flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="px-4 py-3 border-b border-pm-border flex items-center justify-between">
          <div className="flex items-center gap-2 min-w-0">
            <CopyCheck className="w-4 h-4 text-pm-accent shrink-0" />
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-pm-text-1">同步修图配置</h3>
              <p className="text-[11px] text-pm-text-3 truncate">
                来源照片：{sourceName || `第 ${activeIndex + 1} 张`}
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="w-7 h-7 rounded-md hover:bg-pm-hover text-pm-text-2 hover:text-pm-text-1 flex items-center justify-center transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 max-h-[75vh] overflow-y-auto">
          {/* Auto-Sync toggle card */}
          <div className="rounded-lg bg-pm-surface-1 border border-pm-border p-3 flex items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex items-center gap-1.5 text-xs font-medium text-pm-text-1">
                <RefreshCw
                  className={`w-3.5 h-3.5 ${autoSync ? 'text-pm-success' : 'text-pm-text-3'}`}
                />
                <span>开启自动同步</span>
                {autoSync && (
                  <span className="px-1.5 py-0.5 rounded bg-pm-success/15 text-pm-success text-[10px]">
                    已启用
                  </span>
                )}
              </div>
              <p className="text-[11px] text-pm-text-3">
                启用后，当前照片每次提交修图修改时，自动按下方勾选配置同步至目标照片
              </p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={autoSync}
              onClick={() => onAutoSyncChange(!autoSync)}
              className={`w-10 h-5 rounded-full transition relative shrink-0 ${
                autoSync ? 'bg-pm-success' : 'bg-pm-hover'
              }`}
            >
              <span
                className={`absolute top-0.5 w-4 h-4 rounded-full bg-white shadow transition-transform ${
                  autoSync ? 'translate-x-5' : 'translate-x-0.5'
                }`}
              />
            </button>
          </div>

          {/* Scope selector */}
          <div className="space-y-2">
            <div className="text-xs font-medium text-pm-text-1">同步目标范围</div>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  { id: 'all', label: '全部其他照片', count: otherTotal },
                  { id: 'selected', label: '底部已选照片', count: selectedOtherCount },
                  { id: 'following', label: '当前之后照片', count: followingCount },
                ] as const
              ).map((opt) => {
                const active = scope === opt.id;
                const disabled = opt.count === 0;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => onScopeChange(opt.id)}
                    className={`rounded-lg border px-2.5 py-2 text-left transition ${
                      active
                        ? 'bg-pm-accent/15 border-pm-accent text-pm-text-1'
                        : 'bg-pm-surface-1 border-pm-border text-pm-text-1 hover:border-pm-border-strong'
                    } disabled:opacity-40 disabled:cursor-not-allowed`}
                  >
                    <div className="text-xs font-medium">{opt.label}</div>
                    <div className="text-[10px] text-pm-text-3 mt-0.5">{opt.count} 张</div>
                  </button>
                );
              })}
            </div>
            <p className="text-[10px] text-pm-text-muted">
              提示：在底部缩略图栏按住 Ctrl / Shift 点击缩略图可多选照片
            </p>
          </div>

          {/* Sync content checkboxes */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-pm-text-1">同步内容</span>
              <div className="flex items-center gap-2 text-[11px]">
                <button
                  type="button"
                  onClick={() =>
                    onGroupsChange({
                      color: true,
                      retouch: true,
                      geometry: true,
                      localMasks: true,
                      crop: true,
                      manual: true,
                    })
                  }
                  className="text-pm-text-2 hover:text-pm-text-1 transition"
                >
                  全选
                </button>
                <span className="text-pm-text-muted">·</span>
                <button
                  type="button"
                  onClick={() =>
                    onGroupsChange({
                      color: true,
                      retouch: true,
                      geometry: true,
                      localMasks: true,
                      crop: false,
                      manual: false,
                    })
                  }
                  className="text-pm-text-2 hover:text-pm-text-1 transition"
                >
                  推荐默认
                </button>
              </div>
            </div>

            <div className="space-y-1.5">
              {GROUP_ITEMS.map((item) => {
                const checked = groups[item.key];
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => toggleGroup(item.key)}
                    className={`w-full rounded-lg border px-3 py-2 text-left flex items-start gap-2.5 transition ${
                      checked
                        ? 'bg-pm-surface-3 border-pm-border-strong'
                        : 'bg-pm-surface-1 border-pm-border hover:border-pm-border-strong'
                    }`}
                  >
                    <span
                      className={`mt-0.5 w-4 h-4 rounded flex items-center justify-center shrink-0 border transition ${
                        checked
                          ? 'bg-pm-accent border-pm-accent text-white'
                          : 'bg-transparent border-pm-border-strong'
                      }`}
                    >
                      {checked && <Check className="w-3 h-3 stroke-[2.5]" />}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-pm-text-1">{item.label}</div>
                      <div className="text-[10px] text-pm-text-3 leading-relaxed">{item.desc}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="px-4 py-3 border-t border-pm-border bg-pm-surface-1 flex items-center justify-between gap-3">
          <span className="text-[11px] text-pm-text-3">
            {targetCount > 0 ? `将覆盖目标照片对应分组的参数` : '当前范围内无可同步的目标照片'}
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="h-8 px-3 rounded-md bg-pm-surface-3 hover:bg-pm-hover text-xs text-pm-text-1 transition"
            >
              取消
            </button>
            <button
              type="button"
              disabled={targetCount === 0 || !anyGroupSelected}
              onClick={onConfirm}
              className="h-8 px-4 rounded-md bg-pm-accent hover:bg-[#FF3D6D] disabled:opacity-40 text-xs font-medium text-white transition"
            >
              立即同步 ({targetCount} 张)
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
