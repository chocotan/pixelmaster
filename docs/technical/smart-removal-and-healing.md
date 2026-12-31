# 第七篇：SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复

在外景旅拍、商业婚礼与纪实人像后期中，局部杂物清理与背景路人祛除长期面临三大工程矛盾：依赖云端生成式大模型的方案存在原片隐私外泄、网络往返高延迟与批量计费瓶颈；传统离线补洞算法在路人紧贴主角肩膀或发丝时极易“咬缺”主体轮廓、残留半透明背景色溢，或在高 ISO 照片上留下塑料涂抹感与频域网格伪影；而手工污点修复与画笔克隆在跨越阴影明暗交界时容易产生高斯模糊光晕，且一旦与几何裁剪、液化或调色管线强耦合，便会在每次拖动滑杆或二次构图时触发灾难性的重复推理。

PixelMaster Studio 在 `pm-ai`、`pm-sdk`、`pm-gpu-engine` 与 `pm-desktop` 四层架构中构建了一套**全离线、毫秒级交互、主体核心零像素误伤且与几何变形及分块渲染管线正交解耦**的智能消除与无缝修复体系。

> [!IMPORTANT]
> **核心技术壁垒速览**
> - **全离线 `SAM 2` 图像编码复用与毫秒级选物**：单张照片仅执行一次 `1024×1024` `sam2_hiera_tiny_encoder` 特征提取并驻留内存（`Sam2Embeddings`），后续正/负点选与框选实时驱动轻量 `sam2_hiera_tiny_decoder`，在 `~25 ms` 内完成掩码吸附、内部碎洞闭合与三通道 RGB 引导滤波贴边。
> - **`Big-LaMa` 结构感知修复与多尺度调和快速修补双引擎**：深度模式利用二维快速傅里叶卷积（FFC）全感受野延续建筑线条与复杂纹理，配合高 ISO 上下文保边预降噪及 `16×16` 结构张量真实传感器颗粒库散粒噪声回注；快速模式以最高 `7` 级（`depth = 0..=6`）二分金字塔调和扩散实现 `< 15 ms` 零模型延迟的灰尘与杂线秒级清理。
> - **`D-FINE-S` + `Depth Anything V2` 空间景深联合祛路人**：融合最高 `50` 人全召回检测、`518×518` 单目相对近距场躯干第 `65` 百分位采样、`36×36` 步进网格拉普拉斯对焦清晰度、构图中心度与人脸关联五维评分，精准剥离前景合焦主角、同焦平面同伴与中远景散景路人，并自适应外扩光学弥散斑与脚底投射阴影。
> - **`inpaint_seam_shield` 接缝与主体双重防误伤护盾**：在消除区与主角 `16 px` 内相接的 `contact_zone ± 36 px` 局部带内，串联有界颜色亲和 BFS 修剪、神经/引导软抠图、双向扩洞屏蔽与多级金字塔 `2×2` 闭式前景去色溢求解，严格保证主角核心区 `0.00 u8` 零像素篡改。
> - **GPU 48 候选块搜索、多网格红黑 SOR 调和泊松画笔与跨构图正交重投影**：GPU 并行评估 `48` 组同心环候选色彩与纹理平坦度优选采样源，梯度域修正场 $\Delta C = 0$ 经最多 `4` 级粗网格 V-cycle 预热与红黑棋盘格 SOR（$\omega = 1.78$）在 `1~4 ms` 内收敛，100% 无损保留源高频肌理且跨明暗边界零光晕；`manualRepair` 状态经 `CropFrame` 双向仿射逆投影与 `LiquifyState::map_display_to_repair` 位移场解耦，重裁切、液化或分块导出绝不重跑 `Big-LaMa`。

---

## 1. 无锁异步 `AiRemoveWorker` 与 SAM 2 毫秒级交互式分割

### 1.1 三阶段无锁工作线程协议

为避免 `SAM 2`、`Depth Anything V2` 与 `Big-LaMa` 等重型计算阻塞 `egui` 界面帧率或长期霸占共享渲染器互斥锁，`rust/pm-desktop/src/render/ai_remove.rs`、`rust/pm-sdk/src/ai_remove.rs` 与 `rust/pm-sdk/src/tools/ai_remove_cmd.rs` 将交互生命周期拆分为独立后台线程 `pm-ai-remove`（`8 MiB` 线程栈，独占 `AiRemoveWorker` 实例）驱动的三阶段无锁协议：

1. **短锁快照准备（Prepare）**：在微秒级 `Session` 短锁内构造由 `(photo_path, recipe_digest, repair_rev, width, height)` 唯一标识的 `AiRemoveRgbKey`（参考底图长边上限 `AI_REMOVE_REFERENCE_MAX_EDGE = 1536`）。若底图指纹未变则直接复用工作线程缓存帧，避免重复下采样渲染；同时回收跨 GPU 闲置精修与分析会话释放显存，提取经光学畸变反映射的主体保护掩码，并为深度消除预规划最多 `8` 个 `2.5×` 上下文高清局部裁片（`PreRenderedHdRoi`，单边上限 `1024 px`）。
2. **完全无锁执行（Execute）**：立即释放 `Session` 锁，在 `pm-ai-remove` 线程内完成 ONNX 会话按需加载、特征编码、实时掩码光栅化或自适应连通域修补。执行期在各阶段与连通分量间隙高频轮询 `CancellationToken`，切图或用户点击取消时瞬时中止。对于手工增/减选区画笔，`rust/pm-desktop/src/ai_remove/mod.rs` 将其标记为非阻塞轻量任务并自动折叠待处理队列中冗余的 `PreviewMask` 事件，确保连续涂抹零断触。
3. **短锁原子提交（Commit）**：仅当产出 `AiInpaintPatch` 或执行清空操作时才重新获取短锁，将补丁原子推入 `RepairState`（上限 `256` 步）、更新 `retouch_revision` 与全局直方图脏标记并导出状态快照；若仅更新选区预览，则完全跳过第三阶段锁获取，将 `OverlayFrame` 经液化正向变形后直传前端叠加纹理。

此外，`AiRemoveRequest` 按计算开销在调度层严格划分为三类通道，保障高频笔刷与重型推理互不阻塞：
- **快速会话直通命令（`is_fast_session_only`）**：如 `EraseBackStroke`、`ClearAiPatches` 与 `ClearAllRepair`，完全跳过参考底图渲染与模型加载，直接在短锁内原地调制补丁 Alpha 或操作栈。
- **非阻塞轻量选区命令**：如 `BrushMaskStroke`、`InvertMask`、`PreviewMask` 与 `PreviewPasserbySelection`，在画布保持 `LiveStroke` 实时笔迹回显（`inflight_previews`），并对扩边半径滑杆实施 `60 ms` 防抖与队列合并。
- **可取消重型推理命令（`is_heavy`）**：如 `SegmentObject`、`DetectPassersby`、`EraseObject` 与 `ErasePassersby`，绑定单调递增序号 `seq` 与独立 `CancellationToken`，由底部工具栏（`rust/pm-desktop/src/app/ai_remove/exit.rs`）统一托管繁忙态提示、任务中止与未提交选区防误退守卫。

```mermaid
flowchart LR
    subgraph UI["pm-desktop 交互表现层"]
        Enter["进入消除工具 / 点选框选"]
        Overlay["实时渲染 WYSIWYG 选区叠加层"]
        Confirm["确认消除 (Enter / 应用)"]
    end

    subgraph ShortLock["pm-sdk::Session 微秒级短锁边界"]
        Prep["Prepare: 校验 AiRemoveRgbKey + 规划最多 8 个 HD ROI"]
        Commit["Commit: 原子推入 RepairState (manualRepair v2)"]
    end

    subgraph Worker["AiRemoveWorker (pm-ai-remove 8MiB 无锁线程)"]
        Enc["sam2_hiera_tiny_encoder (1024x1024 单次编码缓存)"]
        Dec["sam2_hiera_tiny_decoder (~25ms 正负点与框解码)"]
        Refine["3x3 闭运算填洞 + RGB 引导滤波 + 圆盘膨胀与护盾预检"]
        Inpaint["Big-LaMa 512 / Fast 7 级金字塔 + SeamShield 去色溢合成"]
    end

    Enter --> Prep
    Prep --> Enc
    Enc -->|"驻留 Sam2Embeddings"| Dec
    Dec --> Refine
    Refine -->|"输出液化对齐 OverlayFrame"| Overlay
    Overlay -->|"增减点选 / 60ms 防抖微调"| Dec
    Overlay --> Confirm
    Confirm --> Prep
    Prep -->|"注入 PreRenderedHdRoi"| Inpaint
    Inpaint -->|"产出 AiInpaintPatch 补丁集"| Commit
```

### 1.2 SAM 2 特征缓存复用、多粒度优选与 RGB 引导贴边

`rust/pm-ai/src/sam2.rs` 封装了基于 Apache-2.0 权重的 `Sam2Segmenter`，将高开销视觉主干与超轻量提示解码彻底解耦：

| 处理阶段 | 输入 / 提示张量合同 | 核心几何与信号约束 | 工程优化细节 |
|---|---|---|---|
| **视觉编码 (`encode`)** | `pixel_values [1, 3, 1024, 1024]`（`Triangle` 缩放 + ImageNet 归一化） | 输出 `image_embeddings` + `high_res_feats_0` + `high_res_feats_1` | 按 `(photo_path, repair_rev)` 驻留 `Sam2Embeddings`，同图多轮点选/路人分割零重算 |
| **提示解码 (`decode_best_logits`)** | 正点 `1.0`、负点 `0.0`、框左上 `2.0`、框右下 `3.0` | 输出多粒度 `pred_masks [1, M, 256, 256]` 与 `iou_scores` | 单正点点击在 `iou >= best_iou - 0.06` 且面积 `<= 65%` 的候选中自动优选最大连贯目标 |
| **内部净洞 (`clean_small_mask`)** | `256×256` 阈值化二值网格（默认 `DEFAULT_LOGIT_THRESH = -0.35`） | `3×3` 形态学闭运算 + 四边界背景泛洪连通域分析 | 自动填平面积 `<= max(3% 前景, 36 格)` 的内部高光/镂空碎洞，防止原像素漏入 LaMa 触发原物再生 |
| **引导贴边 (`segment_with_guide_eps`)** | 原图 `guide_rgb` + 双线性上采样逻辑斯谛粗概率 $\sigma(2(\ell - \tau))$ | 快速三通道 RGB 引导滤波（默认 `eps = 1.5e-3`，半径 `4..14 px`） | 散景路人按失焦度动态下调阈值至 `-1.20` 并上调 `eps` 至 `5.0e-3`（主角取 `1.2e-3`）以包络虚化光圈 |

---

## 2. 四类修复与消除求解器对比及双模内容重建

### 2.1 四大修复与内容生成算法全景对比

针对从单像素粉刺、跨阴影明暗交界线头、传感器灰尘杂线到大跨度路人遮挡的不同物理尺度，PixelMaster 在 `pm-gpu-engine`、`pm-sdk` 与 `pm-ai` 中分别部署了四种数学本质互补的求解器：

| 对比维度 | GPU 48 候选高斯污点修复 (`aux_repair_*.wgsl`) | 多网格红黑 SOR 调和泊松画笔 (`repair/poisson.rs`) | 快速 7 级金字塔调和修补 (`fast_inpaint_roi`) | `Big-LaMa` 频域卷积深度消除 (`inpaint.rs` + `seam_shield`) |
|---|---|---|---|---|
| **求解域与输入空间** | `S1` 权威场景线性源空间（`LinearSource` `RGBA32Float`，`S2` 降噪与调色之前） | `pm-sdk` `CommandStage::ManualTools` 预液化归一化图像空间 `[0, 1]` | 连通分量自适应局部 ROI 像素空间（纯 CPU 零张量缩放损耗） | 背离主角偏移的 `1:1` 正方形窗口 + `<= 1024 px` 高清局部源 → `512×512` 归一化张量 |
| **核心控制方程与算子** | `3` 圈 × `16` 角 = `48` 候选 $\sqrt{\text{RGB}}$ 环域 MSE 寻源 + $\lceil 3\sigma \rceil$ 横纵可分离高斯色差平滑 | 令修正场 $C = U - S$，求解拉普拉斯调和方程 $\Delta C = 0$（$\Omega$ 内，$\alpha \ge 0.02$），$C|_{\partial\Omega} = T - S$ | `depth = 0..=6`（最高 `7` 级）Pull-Push 有效像素均值预热 + 孔洞内逐层 $\Delta I = 0$ 调和扩散 | 二维快速傅里叶卷积（2D FFC）全局频域感受野重建 + `inpaint_seam_shield` `2×2` 闭式前景去色溢 |
| **求解器与空间复杂度** | $O(48 \times 144)$ 并发评分 + $O(N_{\text{roi}} \cdot \lceil 3\sigma \rceil)$ `wgpu` 计算着色器 | `1×/2×/4×` 自适应网格 + 最多 `4` 级 V-cycle（$\omega = 1.72$，`48` 步）+ 红黑 SOR（$\omega = 1.78$，`32..96` 步），$O(N_{\text{roi}}/d_s^2)$ | 6 次递归二分下采样（最粗 `1/64` 或 `<= 8 px`），粗层 `24` 步 / 原层 `16` 步 Gauss-Seidel SOR（$\omega = 1.55$），$O(N_{\text{roi}})$ | $O(K)$ 连通分量串行 ONNX 推理（`512²` FFC）+ 接触带 $O(N_{\text{seam}})$ 局部软抠图与金字塔去色溢 |
| **典型单次延迟** | `< 1 ms`（GPU 原生合成，随 `S1→S2` 渲染图直通） | `1~4 ms`（大尺寸画笔自动按 `2× / 4×` 网格降维求解后双线性回加） | `< 15 ms`（零 ONNX 会话开销，支持连续涂抹落笔即消） | 百毫秒级（单连通域；一旦提交为 `AiInpaintPatch`，后续复现与重投影 `< 1 ms`） |
| **高 ISO 颗粒与高频肌理处理** | 直接拷贝源候选块真实线性像素，外加 `0.5×` 绿通道方差平坦度约束防采入锐边 | $C$ 在内部无限光滑不含高频分量，$U = S + C$ **100% 无损保留源图像毛孔、织物与传感器颗粒** | 采样紧邻孔洞四邻域高频亮度标准差（钳位 `[0, 5.5] × 0.55`），注入确定性哈希均匀微颗粒防蜡感 | 高 ISO 上下文保边预降噪（$\sigma \ge 2.8$）防 FFC 网格伪影 + `16×16` 结构张量真实颗粒库散粒噪声缩放回注 |
| **最佳适用场景** | 传感器尘点、面部孤立微瑕及需在线性 RAW 空间先于全局调色生效的快速点修 | 跨越鼻翼/窗框锐利阴影交界、大光比渐变背景的皮肤与衣物无光晕纹理移植 | 电线、杂草碎屑、细小反光点及无深度模型部署环境下的极速清理 | 大面积杂物、跨建筑几何线条延续、景区人群与紧贴主角肩膀/发丝的复杂路人祛除 |

### 2.2 Deep 模式：`Big-LaMa` 自适应上下文裁切与结构张量颗粒回注

直接将高像素原片压入固定 `512×512` 网格会导致背景高频细节坍缩，而紧贴掩码裁切又会剥夺神经网络推断几何透视的上下文。`rust/pm-ai/src/inpaint.rs` 与 `rust/pm-sdk/src/ai_remove/inpaint.rs` 通过五项信号与几何机制化解这一矛盾：

1. **线性时间真圆盘膨胀与连通域聚类**：基于 Felzenszwalb & Huttenlocher 精确二维平方欧氏距离变换（`edt_sq_2d`，时间复杂度严格 $O(W \times H)$）实现 `dilate_disk_mask`，根除传统方盒膨胀的四角阶梯伪影。源自 `SAM 2` 的选区自动施加 $\lceil \max(W,H)/256 \rceil + 4$ 像素保底圆盘膨胀以覆盖 `256×256` 粗网格量化误差；随后在步长 `1..=8` 的降采样网格上提取连通分量，并将间距 `<= 24 px` 的邻近碎片聚类合并（`extract_mask_components_with_labels`），同时以独立标签网格严格隔离重叠包围盒的外扩羽化足迹。
2. **背离主角质心的 `1:1` 正方形上下文窗口与高清局部源**：每个连通分量按 `max(2.2 * max(bw, bh), 3.0 * min(bw, bh), 360 px)` 扩展为 `1:1` 正方形 ROI，消除非正方形裁片补边造成的条形码拉伸伪影；若画面存在受保护主角，窗口中心在确保孔洞四周保留至少 `32 px` 边距的前提下，沿背离主角质心的单位向量偏移（水平 `0.26`、垂直 `0.16` 倍窗口宽/高），将更多纯净背景纳入二维 FFC 全局感受野。对于基础窗口小于 `960 px` 的中小杂物，自动接入短锁阶段预渲染的 `1:1` 高清局部源（单次最多 `8` 块，单边上限 `MAX_HD_ROI_EDGE = 1024`），并同步遮蔽落入当前窗口内的所有其他待消除分量像素，杜绝 FFC 跨分量互相抄袭残影。
3. **防渗色下采样张量合同与高 ISO 上下文保边预降噪**：`prepare_model_inputs` 对掩码采用保守最大池化下采样（`downsample_mask_conservative`，任意源像素 `> 0` 点亮目标网格完整覆盖域），并在 `512×512` 模型空间追加 `+3 px` 圆盘膨胀（掩码占比 `< 92%` 时），确保 `Triangle` 滤波下采样的杂物边缘绝不泄漏至掩码之外；`build_inputs` 严格将 `mask == 1` 区域的输入 RGB 置零（`image * (1 - mask)`）。当未遮挡背景检出高 ISO 传感器噪声（拉普拉斯中位绝对偏差鲁棒估计 `noise_sigma = median * 1.4826 * 1.4 >= 2.8`）时，`pre_denoise_high_iso_context` 仅对喂入模型的 `512×512` 上下文副本做 `3×3` 亮度引导保边预滤波，防止频域卷积层将高频噪点谐振放大为周期性网格，而未滤波原图完整保留用于后续合成与颗粒配准。
4. **`16×16` 结构张量真实颗粒库与散粒噪声自适应回注**：`512×512` 预测结果还原回 ROI 尺寸后，`apply_adaptive_luma_grain` 在掩码外围 `2..14 px` 环带内（剔除四邻域亮度差 `> 14` 的结构边缘与保护区）测量原图与预测图的高频标准差亏损 `deficit = max(src_std - pred_std, 0)`。当 `deficit >= 0.45` 时（平滑影棚背景或散景直接跳过保持零噪注入），优先调用 `extract_grain_bank_16x16` 在掩码外 `2..96 px` 环带内按 `8 px` 步长采集最多 `16` 块**真实传感器颗粒瓦片**——逐块剔除过暗/过曝像素（亮度不在 `[8, 235]`）及内部 `14×14` 梯度结构张量相干度 `coherence = ((J_xx - J_yy)^2 + 4 J_xy^2) / (J_xx + J_yy)^2 > 0.05` 的发丝与纹理边缘，提取 `5×5` 局部零均值残差；随后通过哈希索引平铺至孔洞内，并按线性化 sRGB 泊松散粒噪声物理比例 $\text{shot\_ratio} = \text{clamp}\big(\sqrt{L_{\text{lin}}(\text{pred}) / \max(L_{\text{lin}}(\mu_{\text{patch}}), 0.02)},\; 0.5,\; 1.6\big)$ 动态调制幅度。仅当环带内无平坦 `16×16` 瓦片时，才无缝回退至双哈希确定性三角分布伪随机微颗粒（幅度上限 `4.2 u8`）。
5. **独立 GPU 张量准备与回贴桥接**：在 `rust/pm-gpu-engine/src/auxiliary/ai_region/` 插件路径中，`HostTensorBridge` 以无锁 `AiTicket`（最多 `8` 路并发请求、`64` 槽完成重放窗口）串联四段 `wgpu` 计算着色器，确保全程不持桥接互斥锁完成推理与回读：
   - `aux_ai_region_crop.wgsl`：在紧致线性 `RGBA32Float` 源缓冲上执行双线性边缘重复仿射采样、非有限值清零与精确 sRGB 量化打包；
   - `aux_ai_region_prepare.wgsl`：在 GPU 侧完成等比 Letterbox 坐标映射、通道归一化与 `64` 字节对齐的图像/掩码双槽张量拼装；
   - `aux_ai_region_scores.wgsl`：对模型输出张量执行位级 `NaN`/`Inf`/`> 65504` 有限值清洗；
   - `aux_ai_region_lama.wgsl`：通过商余 `fma` 迭代修正 `divide(n, d) = fma(fma(-q, d, n), 1.0/d, q)` 消除 GPU 近似倒数在整数网格边界的像素偏移，并以 `9×9` 高斯指数核 $\exp(-(dx^2+dy^2)/8)$（归一化常数 `23.990704`）完成掩码内平滑回贴与累积覆盖标记。

### 2.3 Fast 模式：零模型延迟的 7 级调和薄膜金字塔扩散

针对传感器灰尘、细电线、杂草碎屑或开启“落笔即消”的连续快速涂抹场景，`InpaintEngine::Fast`（`fast_inpaint_roi`）完全绕过 ONNX 推理会话，在连通域局部包围窗口内直接求解多分辨率拉普拉斯调和插值（`solve_harmonic_pyramid`）：

1. **6 次二分下采样（最高 `7` 级金字塔，`depth = 0..=6`）Pull-Push 预热**：自原分辨率层（`depth = 0`）递归构建粗糙网格直至 `min(w, h) <= 8` 或 `depth == 6`（最粗 `1/64` 尺度）。下采样过程严格跳过 `hole == true` 的待消除像素，仅聚合 $2\times 2$ 邻域内的有效背景像素计算无偏均值；顶层残留纯孔洞节点以局部有效背景全局均值初始化，再自顶向下双线性上采样回填各层孔洞初值，确保大跨度孔洞在极少迭代步内即获得平滑低频基底。
2. **逐层 Gauss-Seidel SOR 松弛与边界方差微颗粒补偿**：各粗糙层（`depth >= 1`）执行 `24` 步、原分辨率层（`depth == 0`）执行 `16` 步逐次超松弛迭代（$\omega = 1.55$）：

   $$I_{x,y}^{(t+1)} = \text{clamp}\!\left(I_{x,y}^{(t)} + \frac{1.55}{4}\left(I_{x-1,y} + I_{x+1,y} + I_{x,y-1} + I_{x,y+1} - 4 I_{x,y}^{(t)}\right),\; 0,\; 255\right)$$

   随后统计紧贴孔洞四邻域外边界的有效背景高频亮度标准差 $\sigma_{\text{ring}}$，按 $\sigma_g = 0.55 \cdot \text{clamp}(\sigma_{\text{ring}}, 0, 5.5)$ 注入坐标确定性哈希均匀微颗粒 $n(x, y) \in [-\sigma_g, +\sigma_g]$，彻底消除纯调和插值的蜡质平滑感，单 ROI 总耗时稳定在 `< 15 ms`。

### 2.4 主体保护（`SubjectProtectMode`）与三步接缝护盾（`inpaint_seam_shield`）

当待消除路人或杂物紧贴前景主角的肩膀、碎发或薄纱衣袖时，单纯从消除掩码中硬减去粗糙人体分割会陷入两难困境：保护掩码偏小会“咬缺”主角轮廓，偏大则会把紧贴边缘的路人残边锁死在修复洞外留下刺眼亮边。

`rust/pm-sdk/src/ai_remove/mask.rs` 首先从缓存的 `PhotoAnalysis::local_tone_bank` 中提取语义通道（`Subject` 提取 `WholePerson`，`SubjectRelated` 合并 `WholePerson ∪ Clothes`），将原始语义值在 `[30, 190]` 区间线性重映射为连续软概率而非盲目向外硬膨胀，并经融合镜头光学畸变 LUT 的 `OutputToSourceMapper` 反向投影至当前构图画布；即便用户未显式开启主体保护，只要 `object_mask_touches_non_target_person` 检出消除掩码在 `12 px` 内触碰了非目标人物（重叠面积 `< 30%` 消除区且 `< 20%` 人物区），系统亦自动挂载语义护盾。

一旦 `rust/pm-ai/src/inpaint_seam_shield.rs` 通过两次线性 EDT 检出消除区与主角先验在 `16 px` 内相接（`d_erase_sq <= 256 && d_hero_sq <= 256`），即在局部接触框 `seam_bbox`（`contact_zone ± 36 px`，按 ROI 尺度钳位至 `28..48 px`，时间复杂度仅 $O(N_{\text{seam}})$；非接触场景直接返回 `None` 走零开销快路径）内启动三步接缝护盾：

![主客体交界三步接缝护盾与多网格红黑 SOR 调和泊松求解](assets/ch07-seam-shield-zones.svg)
<sub><i>图 7.1：左为 `inpaint_seam_shield` 在路人紧贴主角肩膀/发丝时的 `contact_zone ± 36 px` 空间剖面与三步去色溢机制（主角核心区严格保持 `0.00 u8` 零像素篡改）；右为 `repair/poisson.rs` 基于粗到细 V-cycle 预热与红黑棋盘格 SOR（ω = 1.78）的拉普拉斯调和薄膜（ΔC = 0）无缝泊松求解器。</i></sub>

- **Step A — 有界颜色亲和越界修剪与边界软抠图**：在 `seam_bbox` 内分别统计深层/近邻主角与消除区的局部掩码盒均值色 $\mu_h, \mu_e$（盒半径 `10..16 px`）。当两者欧氏色差 $\lVert\mu_h - \mu_e\rVert_2 > 22$ 时，仅在主角边界向内 `5.5..8.5 px`（高置信实心区 `hero_init >= 0.88` 严格收紧至 `3.0..4.5 px`）的极窄带内标记颜色更亲和消除区的越界候选像素，并从 `roi_erase` 出发执行四邻域连通 BFS，仅剥离与紧贴路人物理相连的粗分割外溢边，绝不孤立侵蚀主角衣物内部花纹。修剪后的轮廓优先送入 `MattingRefiner`（`matting_refine.onnx`）细化亚像素软 Alpha，模型缺省时自动回退至局部三通道 RGB 引导滤波（半径 `4..7 px`，`eps = 1.2e-3`）；而深入先验内部 $\ge \text{core\_lock\_px}$（`5.5..8.5 px`）的核心像素被无条件硬锁为 `hero_alpha = 1.0`。
- **Step B — 碎发底扩洞与自适应源色屏蔽（`build_lama_hole_mask`）**：允许实际消除掩码 `work_mask` 潜入 `hero_alpha < 0.92` 的半透明发丝过渡带（并闭合 `2 px` 接触缝隙），使修复引擎在碎发下方重建干净背景；同时向 `Big-LaMa` 传入并集孔洞 `lama_mask = work_mask ∪ dilate(hero_bin, 6 px)`（`hero_bin` 取 `hero_alpha > 0.03`），从采样源侧彻底屏蔽主角肤色与服装颜色向外晕染。若特写镜头中大面积主角导致 ROI 内纯背景占比低于 `34%`，护盾自动收缩为仅屏蔽 `work_mask` 周围 `56 px` 接触带内的主角区域，兼顾近缘防渗色与远端背景全局纹理供给。
- **Step C — 多级金字塔 `2×2` 闭式前景去色溢与单侧向外余弦合成**：对于 `0.005 < hero_alpha < 0.995` 的半透明交界像素，`estimate_foreground_multilevel` 实现由粗到细金字塔（最粗至 `<= 4 px`，最多 `9` 层）前景与背景颜色联合反解算法（Germer et al., 2020）。在长边 `> 64 px` 的精细层启用 `16×16` 活跃瓦片剪枝（跳过 `min >= 0.995` 纯不透明块与 `max <= 0.005` 纯透明块，并唤醒 `1` 块邻域环保证边界连续传播），对四邻域施加边缘感知平滑权重 $w_k = |\alpha_k - \alpha_c| + 0.005$（记 $W = \sum_{k \in \mathcal{N}_4} w_k$），逐像素闭式求解 `2×2` 对称正定线性方程组，剥离混入碎发的路人底色以提纯真实前景色 $F$：

$$\begin{bmatrix} \alpha^2 + W & \alpha(1-\alpha) \\ \alpha(1-\alpha) & (1-\alpha)^2 + W \end{bmatrix} \begin{bmatrix} F_c \\ B_c \end{bmatrix} = \begin{bmatrix} \alpha I_c + \sum_{k \in \mathcal{N}_4} w_k F_{k,c} \\ (1-\alpha) I_c + \sum_{k \in \mathcal{N}_4} w_k B_{k,c} \end{bmatrix}$$

在 $\alpha \in (0.80, 0.995)$ 高不透明过渡带，记 $t = \text{clamp}\big((\alpha - 0.80)/0.195, 0, 1\big)$、$V = \max(F_R, F_G, F_B)$，按亮度自适应幂次 $w_{\text{fg}} = 1 - t^{0.85 + 0.65 \cdot \text{clamp}(V/0.60, 0, 1)}$ 平滑过渡回原图观测像素以完整保留深色发丝高光光泽，再按 $\alpha F_{\text{out}} + (1-\alpha) B_{\text{clean}}$ 复合至新背景上。所有 `hero_alpha >= 0.995` 的核心像素强制写入 `patch_alpha = 0`（**达成 `0.00 u8` 绝对零修改**）；非主角外边界则执行单侧向外升余弦羽化 $w_{\cos} = \frac{1}{2}\big(1 + \cos(\pi d / r_f)\big)$，并在羽化圈外附加 `2 px` 零 Alpha 预测色保护环，防止高倍缩放或分块双线性插值从零透明邻域拉出暗边。

---

## 3. 深度与检测协同的一键智能祛路人

面对景区、街拍与婚礼现场杂乱穿行的背景人群，`rust/pm-sdk/src/ai_remove/inpaint.rs`、`rust/pm-ai/src/person_detector.rs`、`rust/pm-ai/src/depth.rs`、`rust/pm-ai/src/passerby.rs` 与 `rust/pm-ai/src/subject_ranking.rs` 构建了“多源全召回检测 → 五维景深显著性分级 → 异类互抑制分割 → 散景光斑与脚影联消”的自动化管线。

![空间景深场与五维显著性协同的一键智能祛路人管线](assets/ch07-passerby-depth-rank.svg)
<sub><i>图 7.2：左为单目相对近距场中前景主角（头肩躯干 60%×65% 窗口第 65 百分位近距采样 + 深层腐蚀核心保护）与中远景路人的 SAM 2 异类互抑制负提示切分、散景弥散斑外扩及脚底接触阴影延伸示意；右为 `PasserbyRankingPolicy` 五维显著性评分权重与多主角同伴保护规则。</i></sub>

### 3.1 多源人体召回与五维主体显著性评分

1. **多源互补全召回与嵌套重框清洗**：管线首先调用共享池化的 `D-FINE-S` 检测器（`640×640` 输入、`300` 查询槽、`NMS_IOU = 0.65`，祛路人专用低阈值 `REMOVAL_THRESHOLD = 0.20` 提升远景小目标召回，最高输出 `MAX_DETECTIONS = PERSON_SLOTS = 50` 个人物框），结合 `AIContext` 已检出的人脸框与人体语义分割掩码（`supplement_detections_from_semantic_mask`）补齐背影或画幅边缘半身路人；随后执行 `remove_nested_detections` 与头部深度共识合并（`consolidate_head_queries`），消除婚纱长裙、披肩或遮挡在主角身上引发的局部嵌套重框（避免同一主角身上的次级重框反变为自身的负提示点）。
2. **抗漏景躯干第 `65` 百分位单目近距估计**：`DepthEstimator` 以 `518×518`（`37×14` ViT Patch 整数倍）运行 `depth_anything_v2_small.onnx`，经 `[p2, p98]` 分位数稳健线性归一化生成 `[0, 1]` 相对近距场（`1.0` 代表距镜头最近）。`DepthMap::median_in_box` 专门聚焦检测框水平中心 `60%`（`[20%..80%]`）、垂直上部约 `65%`（`[8.3%..70%]`）的头肩躯干窗口，在 `16×16` 步进采样点上取第 `65` 百分位近距值，有效规避叉腰、挥手或迈步姿态下框内背景空隙拉低主角深度分。
3. **五维加权评分、多主角保护与无深度优雅退化**：`PasserbyRankingPolicy` 联合面积尺度比 $\sqrt{A_i/A_{\max}}$、归一化近距 $D_i/D_{\max}$、`box_sharpness` `36×36` 步进网格拉普拉斯对焦能量 $L_i/L_{\max}$、构图中心度 $C_i = \max\big(0, 1 - 2|c_x - 0.5| - 0.35|c_y - 0.52|\big)$ 与人脸显著度 $F_i = 0.70\sqrt{A_{\text{face}}/A_{\text{face},\max}} + 0.30 s_{\text{face}}$ 计算主体综合得分：

$$S_i = w_a \sqrt{\frac{A_i}{A_{\max}}} + w_d \frac{D_i}{D_{\max}} + w_s \frac{L_i}{L_{\max}} + w_c C_i + w_f F_i$$

| 评分策略工况 | 面积 $w_a$ | 深度 $w_d$ | 清晰度 $w_s$ | 中心度 $w_c$ | 人脸 $w_f$ | 多主角与同伴自动保护判定 (`protect()`) |
|---|---:|---:|---:|---:|---:|---|
| **深度就绪 (`PasserbyRankingPolicy`)** | `0.34` | `0.28` | `0.18` | `0.12` | `0.08` | `score >= 0.72 * best` 且 `area >= 0.35 * best`；或 $\ge 3$ 人场景满足同景深 `depth >= 0.84 * best`、合焦 `sharpness >= 0.72 * best` 且 `area >= 0.22 * best` |
| **无深度退化 · 常规人像 (`AnalysisRankingPolicy`)** | `0.49` | `0.00` | `0.06` | `0.13` | `0.32` | 自动以框尺度比 $\sqrt{A_i/A_{\max}}$ 代偿深度字段，并对覆盖 $\ge 2$ 张人脸的低置信复合框施加 `clamp(conf / 0.65, 0, 1)` 惩罚因子 |
| **无深度退化 · $\ge 3$ 人横向合影** | `0.08` | `0.00` | `0.16` | `0.60` | `0.16` | 检出 $\ge 3$ 张大尺度人脸（$\sqrt{A_i/A_{\max}} > 0.55$）且人脸中心纵坐标跨度 `< 0.20` 时，强拉升构图中心权重防止误裁合影两侧同伴 |

为严格控制峰值显存，`AiRemoveRuntime::ensure_lama` 在加载重型 `Big-LaMa` 会话前主动释放 `DepthEstimator` 实例，实现分阶段显存互斥。

### 3.2 异类优先互抑制分割、散景弥散外扩与脚影延伸

为防止肩并肩或前后交叠人物在 `SAM 2` 解码时互相吞并，`detect_passersby_raw` 在每个人物框胸腹中轴（`PASSERBY_SAM2_PROMPT_Y_RATIO = 0.42`）注入正提示点的同时，扫描水平外扩 `35%`、垂直外扩 `25%` 邻域内的相邻人物，**优先在“待消除路人 ↔ 受保护主角”异类交界对手的躯干中心注入最多 `4` 个互抑制负提示点（`positive: false`）**，从解码源头精准切开交叠肩膀；分割完成后进一步融合景深门控的 `BodyParser` 主角语义（`fuse_subject_semantics`，严禁跨越任何路人框边界），并自动剔除无正面人脸、检测置信度 `< 0.35`、深度接近主角（$\ge 0.78 D_{\text{hero},\max}$）且与主角掩码重叠率 `>= 55%` 的裙摆/衣角假阳性框。

用户在画布上直观勾选候选框或用“增选路人 / 保护主体”画笔微调后，`combine_passerby_masks_with_bokeh` 在合成最终消除掩码时执行两项物理增强：
- **大光圈散景弥散斑自适应外扩**：按路人失焦程度计算连续虚化因子 $\text{blur\_t} = \text{clamp}\big((0.55 - L_i)/0.35,\; 0,\; 1\big)$，不仅在 `SAM 2` 解码期将对数几率阈值平滑放宽 `0.85 * blur_t`（最低至 `-1.20`）并增大引导滤波正则项，合成期更按 `round(blur_t * 18.0 * min(W, H) / 1024)` 追加圆盘膨胀（`@ 1024 px` 最高 `+18 px`），完整包络大光圈镜头下的彩色光学弥散光斑。
- **脚底接触阴影延伸与深层核心挖除**：自每位路人框高度 `85%` 脚踝线起，将前景掩码向下延伸 `6%` 框高（钳位 `4..28 px`）、向左右延伸 `3%` 框宽（钳位 `3..14 px`）以一并抹除地面接触投射阴影；同时仅从合并消除掩码中挖除主角高置信实心区（`>= 235`）向内腐蚀 `core_erode = clamp(0.008 * min(W, H), 4, 12) px` 的深层核心，将外缘过渡带完整留给 `inpaint_seam_shield` 执行精细去色溢复合。

---

## 4. GPU 污点修复、多网格调和泊松画笔与跨构图正交重投影

### 4.1 `pm-gpu-engine` S1 线性空间 48 候选块搜索与显存配额事务

在底层 `wgpu` 渲染引擎（`rust/pm-gpu-engine/src/repair_engine.rs` 与 `rust/pm-gpu-engine/src/auxiliary/repair/`）中，原生手工与自动修补图集定义在**权威场景线性源图坐标**，严格镶嵌于核心计算图 `S1`（几何/镜头畸变源采样）之后、`S2`（降噪及后续 `S3`–`S7` 人像精修与全局调色）之前：

- **48 候选同心环并行寻源**：`aux_repair_scores.wgsl` 在半径为 `2.4r / 3.2r / 4.2r` 的 `3` 圈同心环、每圈 `16` 个均匀方位角共 `48` 个确定性候选偏移上并发评估匹配代价（越界候选直接写入哨兵 `1e30`）。着色器在感知平方根空间 $\sqrt{\max(\text{RGB}, 0)}$ 对比目标与候选外围三层圆环（`1.05r / 1.325r / 1.6r` × `24` 角 = `72` 采样点）的色彩均方误差，并以 `0.5` 权重叠加候选块内部三层圆环（`0.2r / 0.55r / 0.9r` × `24` 角）的绿通道纹理方差惩罚；会话层针对长折线笔触（`rust/pm-sdk/src/repair/mod.rs` 中的 `find_best_source_offset`）进一步扩展为沿膨胀轮廓采样、`>= 2.05r` 防自交净空约束、`0.85` 权重内部梯度惩罚（自动避开眉毛、睫毛与锋利衣缝）及 `5×5` 亚网格精搜。优选出的归一化偏移 `source_offset` 在落笔瞬间持久化锁定，确保预览、局部放大与全尺寸导出采样点逐像素一致。
- **可分离高斯色差平滑与编码域插值合成**：`aux_repair_patch.wgsl` 提取笔刷外围（`alpha < 0.02`）边界色差，在 $\sigma = \max(0.6r, 1.0)$、精确支撑域 $\lceil 3\sigma \rceil$ 上执行 `difference` → `horizontal` → `pack_patch` 横纵可分离高斯平滑；`aux_repair_composition.wgsl` 在全程 `FLOAT32` 源几何坐标（严禁 `f16` 坐标量化导致亚像素漂移）下对图集 `RGBA8` 编码字节**先执行双线性插值、再做精确分段 sRGB 到场景线性空间解码**，同时输出 `R32Float` 覆盖度纹理供下游精修遮罩保护。全部 GPU 缓冲按 `atlas_bytes + max(patch_count, 1) * 32 + W * H * 52 + 48` 字节公式事前向共享 `384 MiB` `TexturePool` 申请配额，并在提交前后双重校验 `RepairEpoch (source_id, source_revision, inpaint_revision)`，任何显存拒绝或源图切换均保持已接受图集零污染。

### 4.2 梯度域调和薄膜泊松画笔（Membrane Interpolation）与多模式图章

当修补画笔跨越锐利阴影边界、窗框明暗交界或大光比渐变墙面时，空间高斯色差平滑容易在交界处留下雾状光晕。`rust/pm-sdk/src/repair/poisson.rs` 实现了基于薄膜插值变换的**多网格红黑 SOR 调和泊松克隆求解器**（`solve_harmonic_correction_with`）：

经典泊松图像编辑在笔刷内部区域 $\Omega$ 求解带狄利克雷边界条件的泊松方程 $\Delta U = \Delta S,\; U|_{\partial\Omega} = T$。引入平滑照度修正场 $C = U - S$ 后，源纹理拉普拉斯高频项被精确消去，原方程等价转化为纯粹的**拉普拉斯调和方程**：

$$\Delta C = 0 \quad \text{in } \Omega \; (\alpha \ge 0.02), \qquad C = T - S \quad \text{on } \partial\Omega \; (\alpha < 0.02)$$

- **100% 高频肌理无损保留与 4 级 V-cycle 红黑 SOR 加速**：由于调和函数满足极值原理且在 $\Omega$ 内部无限光滑、不含任何高频振荡，在适度降采样的网格上求解 $C$ 再双线性上采样回加至全分辨率源像素 $U = \text{clamp}(S + C, 0, 1)$，能够 **100% 无损保留采样源 $S$ 的毛孔、织物经纬与高 ISO 胶片颗粒**，同时将跨明暗边界的阶跃色差无缝弥合。求解器按笔刷包围盒长边自适应选择基础网格步长 $d_s$（`<= 160 px` 取 `1×`、`161..=320 px` 取 `2×`、`> 320 px` 取 `4×`；若包围盒触及画幅物理边缘则以全局边界均值做类诺伊曼安全锚定），当工作网格 $\ge 16\times 16$ 时先经最多 **`4` 级递归二分粗网格 V-cycle 预热**（`warm_start_coarse`，`depth = 0..=3`，每层 `48` 步红黑 SOR，$\omega = 1.72$）瞬间贯通大跨度低频照度，消除单层迭代在大画笔下的低频停滞；随后在工作网格上执行奇偶解耦的红黑棋盘格（Red-Black Parity）逐次超松弛迭代（$\omega = 1.78$，步数按 $\text{round}(\max(r/d_s, 2) \cdot 1.45)$ 钳位至 `32..96` 步）：

$$C_{x,y}^{(t+1)} = (1 - \omega)\, C_{x,y}^{(t)} + \frac{\omega}{4} \left( C_{x-1,y} + C_{x+1,y} + C_{x,y-1} + C_{x,y+1} \right)$$

全程仅需 `1~4 ms` 即可收敛。而在需要刚性复制建筑构件或纽扣等结构特征时，`RepairMode::Stamp` 绕过泊松照度修正，原生提供 `Normal`（正常）、`Multiply`（叠底）、`Screen`（滤色）、`Darken`（变暗）与 `Lighten`（变亮）五种混合模式，并通过折线最近线段距离求值 `stroke_alpha` 确保同一笔自相交处绝不重复叠黑。

### 4.3 跨裁剪、旋转、透视与液化的坐标重投影不变性及非破坏事务

手工修复笔画（`RepairStroke`）与 AI 消除补丁（`AiInpaintPatch`）按时间顺序统一编码在 `PhotoEntry::tool_state["manualRepair"]`（v2 格式，支持最多 `256` 步会话撤销/重做与 SHA-256 `content_digest` 校验，随 `.pmn` 多图工程容器无损持久化）。为彻底解决“先消除路人、后重新构图/调色/液化需推倒重算”的痛点，系统在 `rust/engine/src/crop.rs`、`rust/pm-sdk/src/repair/mod.rs`、`rust/pm-sdk/src/repair/bounded.rs` 与 `rust/pm-sdk/src/liquify/warp.rs` 之间建立了严格的**多层坐标重投影不变性**：

```mermaid
flowchart LR
    subgraph SourceSpace["EXIF 旋正源图基准空间"]
        SrcPivot["源像素边界不变量 p_src = (x_src, y_src)"]
    end

    subgraph CropLayer["二次构图仿射变换 (CropFrame)"]
        OldCrop["消除生成期构图 A_old (source_crop + rect_norm)"]
        CurCrop["当前活跃构图 A_cur (裁剪 / ±45度拉直 / 90度旋转 / 翻转)"]
    end

    subgraph ManualStage["CommandStage::ManualTools (预液化修复层)"]
        Replay["AiInpaintPatch 双线性重投影 (亚毫秒级 零 ONNX 重算)"]
        Poisson["RepairStroke 实时重采新调色底图 + 1~4ms ΔC=0 融合"]
    end

    subgraph LiquifyLayer["后置非线性形变 (LiquifyState)"]
        FwdWarp["正向网格变形 warp_rgba_region (Catmull-Rom 16-tap / 双线性)"]
        InvMap["交互点击逆映射 map_display_to_repair: u_rep = u_disp + Δu"]
    end

    CurCrop -->|"p_src = A_cur(u, v)"| SrcPivot
    SrcPivot -->|"(u_old, v_old) = A_old^-1(p_src)"| OldCrop
    OldCrop --> Replay
    Replay --> FwdWarp
    Poisson --> FwdWarp
    FwdWarp -.->|"屏幕落笔 / 选框 4 边 8 段采样反查"| InvMap
    InvMap -.->|"还原至预液化坐标驱动 SAM 2 / 擦回画笔"| ManualStage
```

1. **任意裁剪、旋转、拉直与翻转下的双仿射源轴重投影（`source_crop` 不变性）**：
   每个 `AiInpaintPatch` 在生成瞬间不仅保存分辨率无关的归一化包围盒 `rect_norm` 与无损 PNG 压缩载荷，还快照记录当时的 `source_crop: Option<CropSettings>`。在 `rust/engine/src/crop.rs` 中，任意 `CropSettings` 均按以下确定性几何链编译为可逆六参数二维仿射帧 `CropFrame` $\mathbf{A}: [0, 1]^2 \to [0, W_{\text{src}}] \times [0, H_{\text{src}}]$：
   - 先对输出归一化坐标 $(u, v)$ 施加水平/垂直翻转（`flip_h: u ← 1 - u`、`flip_v: v ← 1 - v`）；
   - 再按 `quarter_turns ∈ {0, 1, 2, 3}` 执行顺时针直角旋转置换；
   - 随后映射至拉直坐标系下的裁剪子矩形 `rect (x, y, width, height)`，并绕 EXIF 旋正源图几何中心 $(W_{\text{src}}/2, H_{\text{src}}/2)$ 旋转 $-\theta_{\text{straighten}}$（$\theta \in [-45^\circ, +45^\circ]$）：

   $$\mathbf{A}(u, v) = \begin{bmatrix} a & b \\ d & e \end{bmatrix} \begin{bmatrix} u \\ v \end{bmatrix} + \begin{bmatrix} c \\ f \end{bmatrix}, \qquad \det(\mathbf{A}) = ae - bd \neq 0$$

   当用户事后修改构图至 $\mathbf{A}_{\text{cur}}$（由 `Session` 自动注入 `RepairState::set_render_crop_context`）时，`apply_ai_patch_region_with_crop` 先将四角经 $\mathbf{A}_{\text{cur}}^{-1} \circ \mathbf{A}_{\text{old}}$ 变换求取当前视口紧致裁剪框（`patch_display_bounds_norm`），再以未裁剪源图坐标为不变枢轴，将交集内任意像素中心 $(u, v) = \big((g_x + 0.5)/W_{\text{full}},\, (g_y + 0.5)/H_{\text{full}}\big)$ 精确逆投影回补丁生成时刻的局部纹理坐标：

   $$\mathbf{p}_{\text{src}} = \mathbf{A}_{\text{cur}}(u, v), \qquad (u_{\text{old}}, v_{\text{old}}) = \mathbf{A}_{\text{old}}^{-1}(\mathbf{p}_{\text{src}})$$

   命中 `rect_norm` 时直接执行双线性纹理采样与 Alpha 混合，全程耗时 `< 1 ms`，**无论事后如何重裁切、`90°` 旋转、镜像翻转或拉直地平线，均绝不重新触发 `Big-LaMa` 推理**。对于透视梯形校正（`keystone_v`、`keystone_h`）与镜头光学畸变（`OpticalCorrectionLut`），上游语义掩码与人脸锚点则统一经 `rust/pm-sdk/src/masks/geometry/mapper.rs` 中的 `OutputToSourceMapper::map_output_norm` 逆映射至消除画布。同理，事后使用局部擦回笔刷（`EraseBackStroke`）时，`map_current_to_patch_crop` 自动将当前构图下的笔刷折线逆映射回各历史批次补丁的原生坐标系，惰性快照 `base_alpha` 支持“擦回原图”与“恢复消除”双向无损涂抹，并将 PNG 重编码推迟至工程保存阶段以保障拖拽丝滑跟手。
2. **与手工液化（`manualLiquify`）的正交交换律**：
   在 `pm-sdk::Session` 的分阶段渲染管线（`CommandStage::Render` → `Overlays` → `ManualTools` → `Resample`，见 `rust/pm-sdk/src/session/render/region.rs`）中，`RepairState` 严格在 `LiquifyState::warp_rgba_region` **之前**的预液化空间执行，且提交时通过 `pack_repair_state` 仅更新 `tool_state["manualRepair"]` 分支，与 `manualLiquify` 互不覆盖。这一时序带来双向正交收益：
   - **先消除/修复、后液化塑形**：后续推脸、瘦身等液化位移场（交互态双线性、导出态 `16-tap` Catmull-Rom 重采样）将已修复像素与周围皮肤织物一并平滑形变，零接缝且零补丁失效；
   - **先液化塑形、后进入 AI 消除**：`AiRemoveWorker::execute` 自动通过 `LiquifyState::map_display_to_repair` 按反向位移场 $\mathbf{u}_{\text{rep}} = \text{clamp}\big(\mathbf{u}_{\text{disp}} + \Delta\mathbf{u}(\mathbf{u}_{\text{disp}}),\, 0,\, 1\big)$ 将屏幕点击与画笔轨迹还原至预液化空间（针对矩形框选则调用 `map_display_box_to_repair` 沿四条边各做 `8` 段非线性边界曲率采样），在未形变底图上执行 `SAM 2` 与 `Big-LaMa`，同时将实时选区预览经 `overlay_rgba_to_frame` 正向液化变形、将路人候选框经 `32×32` 网格 `map_repair_box_to_display` 投射回屏幕，实现像素级严丝合缝的所见即所得交互。
3. **调色重算免推理与 `100 MP` 有界显存跨瓦片回溯**：
   在 `pm-gpu-engine` `S1` 原生图集路径下，全局白平衡、曝光、曲线与局部蒙版全部位于 `S2`–`S7` 下游线性作用；在 `pm-sdk` `RepairState` 路径下，修改任意调色滑杆后手工 `RepairStroke` 自动在当前新调色底图上重新采样源纹理并经 `1~4 ms` $\Delta C = 0$ 泊松求解器即时对齐新光影。在 `100%` 局部放大视口与亿像素受限显存分块导出中，`RepairState::region_reads` 逆向遍历整条克隆操作链推导多笔级联克隆的跨瓦片非对称源读取域（`padding_for_region`），配合 `rust/pm-sdk/src/repair/bounded.rs` 中的 `PriorTiles` 按需块物化与 `RawHostBudget` 内存预留账本，在严格有界主机内存下根除分块接缝与跨瓦片源采样截断。
4. **双栈选区撤销与一键「重新处理」**：
   在 `Activity::AiRemove` 会话期内，未提交的 `SAM 2` 点选、框选、反选与画笔增减维护在独立的 `mask_edits` / `mask_redo` 选区栈中，支持随时单步撤销而不污染照片主历史栈；每次确认消除时系统自动将完整选区序列归档至 `last_mask`，若用户对某次生成纹理不满意，点击「重新处理」（`PanelEvent::Reprocess`）即可一键回退上一笔历史并无损恢复原选区，立即切换 `Deep` / `Fast` 引擎或微调扩边羽化半径重新采样。

| 非破坏状态单元 (`manualRepair` v2) | 几何与持久化载荷表达 | 跨视口 / 跨构图 / 跨形变一致性保障 | 桌面端交互能力 (`rust/pm-desktop/src/tools/panel/repair.rs`、`ai_remove/`) |
|---|---|---|---|
| **`RepairStroke`（污点 / 修补 / 图章）** | 归一化 `[0, 1]` 折线点列、相对短边半径 `(0, 0.35]`、羽化/不透明度、5 种图章混合模式与落笔锁定的 `source_offset` | `region_reads` 逆向追踪多笔级联克隆的跨瓦片源读取域，配合 `PriorTiles` 有界主存物化根除 `100%` 局部瓦片与 `100 MP` 分块导出接缝；重调色后实时 `1~4 ms` 重解 $\Delta C = 0$ 修正场 | 支持对齐取样、取样参考线、源纹理实时半透明预览（`15%..=90%`，方向键 `5%` 步进微调）及 `Alt` / 直接点击拾取源点 |
| **`AiInpaintPatch`（物体 / 路人消除）** | 归一化 `rect_norm`、无损 PNG Base64 缓存、惰性 `base_alpha` 灰度 PNG 快照与生成期 `source_crop` | 事后旋转、翻转、拉直或重裁切时经 $\mathbf{A}_{\text{old}}^{-1}(\mathbf{A}_{\text{cur}}(u,v))$ 双线性逆投影（`< 1 ms` 零模型重算）；位于 `manualLiquify` 上游，与液化双向可交换 | 支持跨历史批次局部擦回/恢复画笔、仅清空 AI 补丁（保留手工图章与污点修复）及 `last_mask` 上一轮选区一键重采样 |

---

## 5. 设计权衡与优雅降级矩阵

| 子系统决策点 | 主路径设计 | 工程收益与折衷权衡 | 缺失资源或极端边界下的优雅降级策略 |
|---|---|---|---|
| **交互式物体选区** | `SAM 2 Hiera-Tiny` `1024²` 编码器单次特征驻留 + 解码器实时响应 + RGB 引导滤波 | 首次编码后每次点选/框选仅 `~25 ms`，单图仅驻留三组特征张量 | `SAM 2` 模型未部署时前端自动切换至自由增/减画笔与反选模式，不阻断消除工作流 |
| **内容重建双引擎** | `Big-LaMa`（`512²` FFC + `<= 1024 px` 高清局部源 + `16×16` 真实颗粒库）与 `Fast` `7` 级金字塔并存 | `Deep` 擅长重建跨尺度几何结构与复杂纹理；`Fast` 零模型延迟 `< 15 ms` 秒清细小瑕疵 | `inpaint_lama` 缺省时自动锁定 `Fast` 引擎；环带无平坦 `16×16` 颗粒块时自动回退双哈希三角微颗粒 |
| **智能祛路人分级** | `D-FINE-S`（`<= 50` 人）+ `Depth Anything V2`（`518²` P65 近距）+ 锐度 + 中心度 + 人脸五维评分 | 精准区分前景主角、多人同焦平面同伴与中远景散景路人，连同 `+18 px` 弥散斑与脚影一并抹除 | 深度模型缺省或异常时无缝退化至 `AnalysisRankingPolicy`（含 `>= 3` 人横向合影 `w_c = 0.60` 中心保护）；进 `LaMa` 前卸载 `Depth` 省显存 |
| **主客体交界护盾** | `inpaint_seam_shield` `contact_zone ± 36 px` BFS 修剪 + `MattingRefiner` + 多级 `2×2` 闭式去色溢 | 根除紧贴肩膀/碎发被“咬缺”及半透明边缘路人底色残留，主角核心区严格 `0.00 u8` 零篡改 | 神经抠图缺省时回退内部保真 RGB 引导滤波（`eps = 1.2e-3`）；特写纯背景 `< 34%` 时护盾收缩至 `56 px`；非接触杂物零额外开销跳过 |
| **手工无缝修复画笔** | 修正场 $\Delta C = 0$ 最多 `4` 级 V-cycle 预热 + 红黑 SOR（$\omega = 1.78$）调和泊松求解 | 100% 保留源高频肌理且消除跨阴影高斯光晕；`> 160 px` 大画笔按 `2× / 4×` 网格加速至 `1~4 ms` | 触及画幅物理边界时自动以全局边界均值做类诺伊曼安全锚定；刚性结构复制可切换至 `5` 种混合模式的仿制图章 |

---

## 6. 延伸阅读

- [多人语义解析与局部蒙版体系](multi-person-and-masking.md)：详解 `D-FINE-S`、29 类人体解析、`4×17` 稠密实时槽位与最高 `50` 槽 `ROI1` 稀疏语义目录，以及供主体保护复用的 `OutputToSourceMapper` 几何光学逆映射。
- [几何塑形、骨骼形变与实时液化](geometric-sculpting-and-liquify.md)：详解四层逆向位移场复合、`LiveLiquify` `0.3 ms` 显存直通交互以及与 `manualRepair` 正交协同的 `LiquifyState::map_display_to_repair` 坐标映射。
- [场景线性 GPU 渲染与受限显存导出](gpu-rendering-and-export.md)：详解 `S0–S7` 场景线性计算图、`S1` 修复图集合成位点以及 `100 MP` 分块导出时的跨瓦片源窗口回溯机制。
- [多级缓存、显存预算与大规模选片](caching-vram-and-culling.md)：详解 `48 GiB` 九分区磁盘缓存、`384 MiB` `TexturePool` 显存配额准入、`.pmn` 工程容器及按需模型会话生命周期治理。
