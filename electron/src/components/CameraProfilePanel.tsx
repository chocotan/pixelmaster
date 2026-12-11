import React, { useState } from 'react';
import { Camera, FolderOpen, Plus, Trash2, Upload } from 'lucide-react';
import type { DcpProfileInfo, LoadedPhotoInfo } from '../types/editor';
import { pathBasename } from '../utils/platform';
import { ResetSlider } from './ResetSlider';

export const BUILTIN_PROFILES = [
  { id: 0, label: 'PixelMaster 色彩 (默认)' },
  { id: 1, label: '中性 (Neutral)' },
  { id: 2, label: '鲜艳 (Vivid)' },
  { id: 3, label: '风景 (Landscape)' },
  { id: 4, label: '人像 (Portrait)' },
  { id: 5, label: '单色 (Monochrome)' },
] as const;

interface CameraProfilePanelProps {
  activeMeta: LoadedPhotoInfo | null;
  profileId: number;
  profileAmount: number;
  dcpProfilePath: string | null;
  dcpProfiles: DcpProfileInfo[];
  dcpDirs: string[];
  dcpBusy: boolean;
  onSelectBuiltin: (profileId: number) => void;
  onSelectDcp: (dcpPath: string) => void;
  onAmountChange: (amount: number, commit: boolean) => void;
  onImportDcpFiles: () => void;
  onAddDcpDir: () => void;
  onRemoveDcpDir: (dir: string) => void;
}

export const CameraProfilePanel: React.FC<CameraProfilePanelProps> = ({
  activeMeta,
  profileId,
  profileAmount,
  dcpProfilePath,
  dcpProfiles,
  dcpDirs,
  dcpBusy,
  onSelectBuiltin,
  onSelectDcp,
  onAmountChange,
  onImportDcpFiles,
  onAddDcpDir,
  onRemoveDcpDir,
}) => {
  const [showAllModels, setShowAllModels] = useState(false);
  const [dirsOpen, setDirsOpen] = useState(false);

  const matchedDcp = dcpProfiles.filter((p) => p.matched);
  const otherDcp = dcpProfiles.filter((p) => !p.matched);
  const activeDcp = dcpProfilePath
    ? dcpProfiles.find((p) => p.path === dcpProfilePath) ?? null
    : null;

  const selectValue = dcpProfilePath ? `dcp:${dcpProfilePath}` : `builtin:${Math.round(profileId)}`;
  const hasActiveProfile = Boolean(dcpProfilePath) || Math.round(profileId) !== 0;

  const cameraLabel = activeMeta
    ? [activeMeta.cameraMake, activeMeta.cameraModel]
        .filter((s) => s && s.trim().length > 0)
        .reduce<string[]>((acc, cur) => {
          if (acc.length > 0 && cur.toLowerCase().startsWith(acc[0].toLowerCase())) {
            return [cur];
          }
          acc.push(cur);
          return acc;
        }, [])
        .join(' ') || activeMeta.camera
    : '';

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5 min-w-0">
          <Camera className="w-3.5 h-3.5 text-pm-accent shrink-0" />
          {cameraLabel ? (
            <span
              className="text-[10px] px-1.5 py-0.5 rounded bg-pm-surface-1 border border-pm-border text-pm-text-2 truncate"
              title={cameraLabel}
            >
              {cameraLabel}
            </span>
          ) : (
            <span className="text-[11px] text-pm-text-3">RAW / 相机配置文件</span>
          )}
        </div>
        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onImportDcpFiles}
            title="导入 .dcp 相机配置文件"
            className="h-6 px-1.5 rounded bg-pm-surface-3 hover:bg-pm-hover border border-pm-border-strong text-[10px] text-pm-text-1 hover:text-white flex items-center gap-1 transition"
          >
            <Upload className="w-3 h-3" />
            <span>导入 .dcp</span>
          </button>
          <button
            type="button"
            onClick={() => setDirsOpen((v) => !v)}
            title="管理 .dcp 配置文件目录"
            className={`h-6 px-1.5 rounded border text-[10px] flex items-center gap-1 transition ${
              dirsOpen
                ? 'bg-pm-surface-3 border-pm-accent text-pm-accent'
                : 'bg-pm-surface-3 hover:bg-pm-hover border-pm-border-strong text-pm-text-2'
            }`}
          >
            <FolderOpen className="w-3 h-3" />
          </button>
        </div>
      </div>

      {dirsOpen && (
        <div className="rounded bg-pm-stage border border-pm-border p-2 space-y-1.5 text-[10px]">
          <div className="flex items-center justify-between">
            <span className="text-pm-text-2">DCP 扫描目录 ({dcpDirs.length})</span>
            <button
              type="button"
              onClick={onAddDcpDir}
              className="px-1.5 py-0.5 rounded bg-pm-accent text-white font-medium flex items-center gap-0.5"
            >
              <Plus className="w-3 h-3" />
              <span>添加目录</span>
            </button>
          </div>
          <div className="space-y-1 max-h-24 overflow-y-auto">
            {dcpDirs.map((dir, idx) => (
              <div
                key={dir}
                className="flex items-center justify-between gap-1 bg-pm-surface-2 rounded px-1.5 py-1 text-pm-text-2"
              >
                <span className="truncate font-mono" title={dir}>
                  {dir}
                </span>
                {idx > 0 && (
                  <button
                    type="button"
                    onClick={() => onRemoveDcpDir(dir)}
                    className="text-pm-text-muted hover:text-pm-accent shrink-0"
                    title="移除该扫描目录"
                  >
                    <Trash2 className="w-3 h-3" />
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="space-y-1.5">
        <select
          data-acceptance-profile-select
          value={selectValue}
          disabled={dcpBusy}
          onChange={(e) => {
            const val = e.target.value;
            if (val.startsWith('dcp:')) {
              onSelectDcp(val.slice(4));
            } else if (val.startsWith('builtin:')) {
              onSelectBuiltin(Number(val.slice(8)));
            }
          }}
          className="w-full h-7 bg-pm-stage border border-pm-border focus:border-pm-accent rounded px-2 text-xs text-pm-text-1 outline-none disabled:opacity-50"
        >
          {matchedDcp.length > 0 && (
            <optgroup label={`★ 匹配当前相机 .dcp (${matchedDcp.length})`}>
              {matchedDcp.map((p) => (
                <option key={p.path} value={`dcp:${p.path}`}>
                  ★ {p.name}
                </option>
              ))}
            </optgroup>
          )}

          <optgroup label="内置基础配置">
            {BUILTIN_PROFILES.map((p) => (
              <option key={p.id} value={`builtin:${p.id}`}>
                {p.label}
              </option>
            ))}
          </optgroup>

          {dcpProfilePath && !activeDcp && (
            <optgroup label="当前已选 .dcp">
              <option value={`dcp:${dcpProfilePath}`}>
                {pathBasename(dcpProfilePath)}
              </option>
            </optgroup>
          )}

          {(showAllModels || (activeDcp && !activeDcp.matched)) && otherDcp.length > 0 && (
            <optgroup label={`其他机型 .dcp (${otherDcp.length})`}>
              {otherDcp.map((p) => (
                <option key={p.path} value={`dcp:${p.path}`}>
                  {p.cameraModel ? `${p.cameraModel} · ${p.name}` : p.name}
                </option>
              ))}
            </optgroup>
          )}
        </select>

        <div className="flex items-center justify-between text-[10px] text-pm-text-3">
          <span>
            {dcpBusy
              ? '正在应用 .dcp 配置文件...'
              : matchedDcp.length > 0
                ? `已匹配 ${matchedDcp.length} 个本机型 .dcp`
                : dcpProfiles.length > 0
                  ? `库中有 ${dcpProfiles.length} 个 .dcp（未匹配当前机型）`
                  : '支持导入 Adobe / 相机 .dcp'}
          </span>
          {otherDcp.length > 0 && (
            <label className="flex items-center gap-1 cursor-pointer select-none text-pm-text-2 hover:text-pm-text-1">
              <input
                type="checkbox"
                checked={showAllModels}
                onChange={(e) => setShowAllModels(e.target.checked)}
                className="accent-[#EE2B5B] w-3 h-3"
              />
              <span>全部机型</span>
            </label>
          )}
        </div>

        {activeDcp && (
          <div className="flex flex-wrap items-center gap-1 pt-0.5">
            {activeDcp.matched ? (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-[#7ED496]">
                机型匹配
              </span>
            ) : (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-pm-gold">
                跨机型: {activeDcp.cameraModel || '通用'}
              </span>
            )}
            {activeDcp.dualIlluminant && (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-pm-text-2">
                双光源
              </span>
            )}
            {activeDcp.hasHueSat && (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-pm-text-2">
                HueSat
              </span>
            )}
            {activeDcp.hasLookTable && (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-pm-text-2">
                LookTable
              </span>
            )}
            {activeDcp.hasToneCurve && (
              <span className="text-[9px] px-1.5 py-0.5 rounded bg-pm-surface-3 text-pm-text-2">
                基调曲线
              </span>
            )}
          </div>
        )}

        {hasActiveProfile && (
          <div className="pt-0.5">
            <ResetSlider
              field="profileAmount"
              label="配置数量"
              value={Math.round(profileAmount)}
              min={0}
              max={200}
              step={1}
              defaultValue={100}
              unit="%"
              onChange={(v, commit) => onAmountChange(v, commit)}
            />
          </div>
        )}
      </div>
    </div>
  );
};
