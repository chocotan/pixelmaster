# 祛瑕疵与中性灰模型方案

2026-11-30 更新：用户已在相邻 `pixelmaster2` 完成质感磨皮、面部中性灰和祛斑三模型训练。本项目现已完成 SDK/Electron 本地研发接入及真实 CPU/UI 验证，使用说明与边界见 [三模型接入记录](student-model-integration.md)。

以下保留此前方案讨论与开源核查内容，作为历史路线记录；末尾未勾选实验不代表本轮学生接入仍未完成。

## 1. 当前选择

- **近期起点：先测试 DeepLPF 现成权重，了解局部明暗调整与参数化滤镜的效果。**
- **祛瑕疵研发基线：复用项目现有 ModelScope DetectionUNet → RetouchingNet → ABPN 管线。**
- **BPFRe：保留为论文参考，暂不作为可直接运行的模型依赖。** 本次没有找到可核实的作者代码、第三方复现或公开预训练权重，不代表确定从未发布。
- **自训练：先分别做好祛瑕疵与中性灰平整，再评估共享骨干、双输出或蒸馏合并。** 不从第一版就复刻魔镜 UCA，也不假定已经知道其网络结构。
- 中性灰平整与五官/轮廓立体分开立项；第一阶段优先脸部平整。

## 2. 已核查的开源方案

| 项目 | 实现与权重状态 | 适用范围 | 当前处理 |
|---|---|---|---|
| BPFRe，CVPR 2023 | 已读论文；GitHub 名称/README、会议页面及 Hugging Face 索引未找到可核实实现或权重 | 瑕疵感知、两阶段渐进式面部修复 | 技术参考；没有检查点时需自行复现训练，或向作者索取材料 |
| DeepLPF，CVPR 2020 | 作者账号下有源码、实际 `.pt` 权重、训练与推理入口 | 多项式、渐变、椭圆等参数化滤镜；主要是影调与局部增强 | 可以不训练先试用；不能直接当成祛痘或皮肤中性灰成品模型 |

### DeepLPF

- 当前作者仓库：<https://github.com/sjmoran/deeplpf-image-enhancement>
- 旧地址 `sjmoran/DeepLPF` 会重定向到上述仓库。
- 权重目录：<https://github.com/sjmoran/deeplpf-image-enhancement/tree/master/pretrained_models>
- LICENSE：<https://github.com/sjmoran/deeplpf-image-enhancement/blob/master/LICENSE>
- 已核查仓库代码许可证为 MIT；商业发布时仍需分别确认权重、训练数据及再分发条款。
- 当前 README 标注约 170 万参数、6.9 MB；Python 3.11+、PyTorch 2.6+，提供 CUDA/MPS/CPU 设备选择。
- 当前检查点是仓库现有代码训练得到的版本，不把它们的指标直接当作原论文指标。

已确认实际存在的权重：

```text
pretrained_models/adobe_dpe/
  deeplpf_psnr_24.180_ssim_0.917_model.pt
pretrained_models/adobe_dpe_recovered_split/
  deeplpf_psnr_23.833_ssim_0.916_model.pt
```

后续测试时可参考的 README 命令（本次没有执行；届时使用独立环境）：

```bash
git clone https://github.com/sjmoran/deeplpf-image-enhancement.git
cd deeplpf-image-enhancement
pip install -e .
deeplpf enhance photo.jpg
```

默认使用已有权重，结果写入 `enhanced/`。它在 MIT-Adobe FiveK 上学习一般照片增强；如需皮肤精修效果，仍需针对性数据、训练和验证。

### BPFRe

- 论文：<https://openaccess.thecvf.com/content/CVPR2023/html/Xie_Blemish-Aware_and_Progressive_Face_Retouching_With_Limited_Paired_Data_CVPR_2023_paper.html>
- PDF：<https://openaccess.thecvf.com/content/CVPR2023/papers/Xie_Blemish-Aware_and_Progressive_Face_Retouching_With_Limited_Paired_Data_CVPR_2023_paper.pdf>
- 会议页：<https://cvpr.thecvf.com/virtual/2023/poster/21764>

论文介绍瑕疵感知注意力与两阶段渐进式修复。论文方法本身不是训练好的模型；若后续获得有效检查点，可以先推理，不必重新训练。当前未找到检查点，因此不把 BPFRe 作为开箱即用候选。

检索命中的 `seghobs/birefstudio` 仅引用 BPFRe，文档明确说明不是其复现，已排除。不要因为项目引用论文，就认定它实现了对应模型。

## 3. 自有模型的数据方案

同一张原片保留一致的尺寸、几何位置和色彩空间，交付两份独立目标：

| 数据 | 制作要求 |
|---|---|
| 原片 | 固定输入处理，不混用不同 RAW 显影或色彩变换 |
| 只祛瑕疵版 | 只处理指定痘、痘印等瑕疵，不改整体光影、肤色或脸型 |
| 只做中性灰版 | 只修正不均匀明暗，保留毛孔、正常光影结构与肤色 |
| 蒙版/标注 | 皮肤、瑕疵、五官保护区域；痣、雀斑等特征的保留规则要明确 |

不要用“原片 → 完整精修成片”直接监督两个独立滑杆，否则调色、液化、磨皮等变化容易混入效果。

首轮建议准备 300–500 张训练原片，另外留约 100 张不同人物、不同拍摄场次的图片盲测。这是启动规模建议，不是商业质量保证。验证有效后再扩大到数千张。

按人物和拍摄场次划分训练/验证/测试集，不能把同一原片的不同裁块拆进不同集合。数据及所用预训练权重需要有与最终用途相符的授权。

## 4. 第一版模型与训练

### 祛瑕疵

- 瑕疵检测网络定位待修复区域，小块修复网络恢复局部皮肤。
- 局部训练块可从 512×512 起步，保留足够原始细节；推理使用重叠边缘并验证接缝。
- 损失先采用瑕疵区域的目标重建约束、非瑕疵区域的原图保持约束，以及局部纹理/边界约束。
- 不要求所有高频都保持原样：毛孔和痘痘边缘都是高频，保护策略必须结合瑕疵区域。

### 中性灰平整

- 轻量 U-Net/编码器—解码器作为起点，输入完整人脸及周围上下文，输出受约束的明暗修正图。
- 先在较低分辨率预测修正图，再可靠地恢复到原图尺寸并作用于原图；避免让全部高分辨率皮肤细节经过图像重建。
- 训练目标强调明暗修正、适度空间平滑、五官和正常骨相光影保护。
- 第一版只处理明暗；肤色统一和五官/轮廓立体另做数据与验收，不混进当前标签。

这是我们的建议设计，不是已恢复的魔镜网络结构或其完整训练配方。

## 5. 项目接入与复用

现有入口：

- `src-tauri/pm-ai/src/retouch.rs`：DetectionUNet、RetouchingNet、ABPN，当前返回组合后的修复结果。
- `src-tauri/pm-ai/src/analyzer.rs`：可选模型加载与人脸修复 patch 生成。
- `src-tauri/pm-ai/src/session.rs`：ONNX Runtime 会话构建。
- `src-tauri/pm-halide-worker/halide/generator/graph/portrait.h`：现有人像图像处理与合成。
- `docs/08-模型来源与合规清单.md`：现有权重用途与发布限制。

后续产品流程：

```text
打开图片 → 人脸/皮肤/保护区域分析 → 模型预测 → 缓存中间结果
拖动滑杆 → 按强度与蒙版合成 → 实时预览
```

需要分别缓存瑕疵修复结果与明暗修正结果，才能独立控制两个效果。参数归零由产品逻辑直接返回无该效果的结果，避免数值残留。

高分辨率导出需单独验证：祛瑕疵使用足够分辨率的局部推理，中性灰修正图正确恢复到全尺寸，不能直接放大小预览充当最终输出。

现有 ModelScope 权重在项目清单中被记录为仅研发，不能直接随商业安装包发布。新模型及权重继续使用现有 manifest、哈希校验与发布门禁。

## 6. 验收重点

- 瑕疵减少，痣、五官、正常皮肤不被误改。
- 毛孔自然，无蜡感、重复纹理、修补边界或分块接缝。
- 中性灰平整杂光，同时保留鼻梁、颧骨等正常结构。
- 不同肤色、年龄、妆容、照明和人脸大小下稳定。
- 两项同时开启不过度处理，强度变化连续，归零精确。
- 预览、完整导出和分块导出效果一致；记录实际设备、延迟、内存和显存。

不以单一 PSNR/SSIM 代替修图师盲测。当前尚无本项目的 DeepLPF 实跑、训练结果或质量/性能承诺。

## 7. 魔镜调查提供的参考与边界

同版 Mac 5.0.20 核心的静态关联：

- 普通祛瑕疵 `blemishRemovalDegree → UCAFuZhi` 与脸部中性灰 `neutralGray → UCANeutralGray` 共用 SkinUCA / `F1sch3bm.lib`。
- 五官、轮廓中性灰立体属于 FaceUCA / `F3std1bm.lib`。
- 额外质感分支属于 SkinFidelityUCA / `F6sch1bm.lib`。
- 基础模型配合 Corr/CorrHF 数据和实际图像处理步骤，不是“一项滑杆一个独立模型”。

没有还原完整网络图、权重与训练方法，也未认证 Windows/Mac 像素等价，因此只借鉴共享预测和可控合成的思路。

本机详细证据位于相邻目录：

- `../../../mojing-re/analysis/blemish-neutral-gray-findings.md`
- `../../../mojing-re/mac-crosscheck/REPORT.md`

这些是本机调查路径，独立克隆 PixelMaster 仓库时不一定存在。

## 8. 下次继续的顺序

- [ ] 在独立环境运行 DeepLPF 预训练推理，记录准确 commit、权重哈希和输入输出。
- [ ] 用自有人像观察局部明暗、肤色变化与细节保留，明确它距皮肤中性灰目标的差距。
- [ ] 固定项目现有祛瑕疵管线的对比样本与输出。
- [ ] 制作独立的祛瑕疵/中性灰成对数据与盲测集，确定特征保留规则。
- [ ] 分别训练和评估最小模型；通过后再考虑共享骨干或蒸馏。

本次只保存方案；以上实验与实现均未开始。
