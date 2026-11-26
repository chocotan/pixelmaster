import React, { useState } from 'react';
import { X, Folder } from 'lucide-react';

interface BatchExportModalProps {
  open: boolean;
  photoCount: number;
  exporting: boolean;
  progressText: string;
  onClose: () => void;
  onExport: (opts: { dir: string; format: 'jpg' | 'png' | 'tiff'; quality: number; allPhotos: boolean }) => void;
}

export const BatchExportModal: React.FC<BatchExportModalProps> = ({
  open,
  photoCount,
  exporting,
  progressText,
  onClose,
  onExport,
}) => {
  const [dir, setDir] = useState('/tmp/pixelmaster-export');
  const [format, setFormat] = useState<'jpg' | 'png' | 'tiff'>('jpg');
  const [quality, setQuality] = useState(95);
  const [allPhotos, setAllPhotos] = useState(false);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4">
      <div className="w-[440px] bg-[#1A1A20] border border-[#30303C] rounded-xl shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-[#2B2B35] flex items-center justify-between">
          <h2 className="text-sm font-semibold text-[#ECECEF]">导出全分辨率成片</h2>
          <button type="button" onClick={onClose} className="text-[#8B8B98] hover:text-[#ECECEF]">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-3 text-xs">
          <div>
            <label className="block text-[#A2A2AD] mb-1">导出目录</label>
            <div className="flex gap-1.5">
              <input
                type="text"
                value={dir}
                onChange={(e) => setDir(e.target.value)}
                className="flex-1 bg-[#121215] border border-[#2F2F3B] rounded px-2.5 py-1.5 font-mono text-[#ECECEF]"
              />
              <button
                type="button"
                onClick={async () => {
                  const chosen = await window.pixelmaster.pickFolderDialog();
                  if (chosen) setDir(chosen);
                }}
                className="px-2.5 rounded bg-[#25252F] border border-[#343444] text-[#ECECEF] flex items-center gap-1"
              >
                <Folder className="w-3.5 h-3.5 text-[#FFDD4C]" />
                <span>浏览</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[#A2A2AD] mb-1">文件格式</label>
              <select
                value={format}
                onChange={(e) => setFormat(e.target.value as 'jpg' | 'png' | 'tiff')}
                className="w-full bg-[#121215] border border-[#2F2F3B] rounded px-2 py-1.5"
              >
                <option value="jpg">JPEG (.jpg)</option>
                <option value="png">PNG 8-bit (.png)</option>
                <option value="tiff">TIFF (.tiff)</option>
              </select>
            </div>
            <div>
              <label className="block text-[#A2A2AD] mb-1">JPEG 品质 ({quality}%)</label>
              <input
                type="range"
                min={50}
                max={100}
                value={quality}
                disabled={format !== 'jpg'}
                onChange={(e) => setQuality(Number.parseInt(e.target.value, 10))}
                className="w-full accent-[#FFDD4C] mt-1.5"
              />
            </div>
          </div>

          <label className="flex items-center gap-2 text-[#D2D2DA] pt-1 cursor-pointer">
            <input
              type="checkbox"
              checked={allPhotos}
              onChange={(e) => setAllPhotos(e.target.checked)}
              className="accent-[#FFDD4C]"
            />
            <span>批量导出当前全部照片 ({photoCount} 张)</span>
          </label>

          {progressText && (
            <div className="p-2 rounded bg-[#141418] border border-[#2A2A34] text-[#7ED496] font-mono text-[11px]">
              {progressText}
            </div>
          )}
        </div>

        <div className="px-4 py-3 border-t border-[#2B2B35] flex justify-end gap-2 bg-[#141418]">
          <button
            type="button"
            onClick={onClose}
            className="px-3 py-1.5 rounded bg-[#23232C] border border-[#323240] text-xs"
          >
            关闭
          </button>
          <button
            type="button"
            disabled={exporting}
            onClick={() => onExport({ dir, format, quality, allPhotos })}
            className="px-4 py-1.5 rounded bg-[#FFDD4C] hover:bg-[#FFE675] disabled:opacity-50 text-[#141418] font-semibold text-xs"
          >
            {exporting ? '正在导出...' : '开始导出'}
          </button>
        </div>
      </div>
    </div>
  );
};
