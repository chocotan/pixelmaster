import React, { useState } from 'react';
import { Sparkles, Wand2, X } from 'lucide-react';

interface CreativeModalProps {
  open: boolean;
  onClose: () => void;
}

const CREATIVE_STYLES = [
  { id: 'c1', name: '梦幻逆光写真', tag: 'AIGC 风格化', grad: 'linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%)' },
  { id: 'c2', name: '法式油画质感', tag: '艺术重绘', grad: 'linear-gradient(135deg, #f6d365 0%, #fda085 100%)' },
  { id: 'c3', name: '赛博朋克霓虹', tag: 'AI 场景替换', grad: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)' },
  { id: 'c4', name: '雪景冬季童话', tag: '季节迁移', grad: 'linear-gradient(135deg, #e0c3fc 0%, #8ec5fc 100%)' },
];

export const CreativeModal: React.FC<CreativeModalProps> = ({ open, onClose }) => {
  const [selected, setSelected] = useState('c1');
  const [prompt, setPrompt] = useState('');

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4 select-none">
      <div className="w-[520px] bg-[#1A1A1C] border border-[#2D2D36] rounded-xl shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-[#26262C] flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[#38BDF8]" />
            <h2 className="text-sm font-semibold text-white">生成创意 · AIGC 创意工坊</h2>
            <span className="px-1.5 py-0.5 text-[10px] rounded border border-[#44444E] text-[#9A9AA6]">
              UI 预览 · 暂未接入云端生图
            </span>
          </div>
          <button type="button" onClick={onClose} className="text-[#8E8E98] hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 text-xs">
          <div className="grid grid-cols-2 gap-2.5">
            {CREATIVE_STYLES.map((st) => (
              <button
                key={st.id}
                type="button"
                onClick={() => setSelected(st.id)}
                className={`p-2.5 rounded-lg border text-left transition flex items-center gap-3 ${
                  selected === st.id
                    ? 'border-[#EE2B5B] bg-[#26181E]'
                    : 'border-[#2A2A32] bg-[#141416] hover:border-[#444450]'
                }`}
              >
                <div className="w-10 h-10 rounded-md shrink-0" style={{ background: st.grad }} />
                <div className="min-w-0">
                  <div className="text-[#ECECEF] font-medium truncate">{st.name}</div>
                  <div className="text-[10px] text-[#7E7E8A]">{st.tag}</div>
                </div>
              </button>
            ))}
          </div>

          <div>
            <label className="block text-[#A6A6B2] mb-1">创意提示词（Prompt）</label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="描述你想生成的场景光线、服装风格或背景氛围..."
              className="w-full bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded-lg p-2.5 text-xs text-[#ECECEF] outline-none resize-none"
            />
          </div>

          <div className="rounded-lg bg-[#141416] border border-[#282830] p-2.5 text-[11px] text-[#8E8E98]">
            当前 PixelMaster 本地离线版本专注于 RAW 显影、Halide 调色与本地 AI 人像精修；生成创意界面保留用于对齐完整工作流。
          </div>
        </div>

        <div className="px-4 py-3 border-t border-[#26262C] flex justify-end gap-2 bg-[#141416]">
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded bg-[#222226] border border-[#303038] text-xs text-[#D2D2DA]"
          >
            关闭
          </button>
          <button
            type="button"
            disabled
            className="px-4 py-1.5 rounded bg-[#EE2B5B]/45 text-white/70 text-xs font-medium flex items-center gap-1.5 cursor-not-allowed"
          >
            <Wand2 className="w-3.5 h-3.5" />
            <span>敬请期待</span>
          </button>
        </div>
      </div>
    </div>
  );
};
