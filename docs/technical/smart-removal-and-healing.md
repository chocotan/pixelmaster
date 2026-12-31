# SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复

在外景旅拍、商业婚礼与纪实人像后期中，局部杂物清理与背景路人祛除长期面临三大工程矛盾：依赖云端生成式大模型的方案存在原片隐私外泄、网络往返高延迟与批量计费瓶颈；传统离线补洞算法在路人紧贴主角肩膀或发丝时极易“咬缺”主体轮廓、残留半透明背景色溢，或在高 ISO 照片上留下塑料涂抹感与频域网格伪影；而手工污点修复与画笔克隆在跨越阴影明暗交界时容易产生高斯模糊光晕，且一旦与全局调色耦合便会在每次拖动曝光滑杆时触发灾难性的重复推理。

PixelMaster Studio 在 `pm-ai`、`pm-sdk`、`pm-gpu-engine` 与 `pm-desktop` 四层架构中构建了一套**全离线、毫秒级交互、主体零误伤且与场景线性渲染管线正交解耦**的智能消除与无缝修复体系。

> [!IMPORTANT]
> **核心技术壁垒速览**
> - **全离线 `SAM 2` 图像编码复用与毫秒级选物**：单张照片仅执行一次 `1024×1024` `sam2_hiera_tiny_encoder` 特征提取并驻留内存（`Sam2Embeddings`），后续正/负点选与框选实时驱动轻量 `sam2_hiera_tiny_decoder`，在 `~25 ms` 内完成掩码吸附、碎洞闭合与三通道 RGB 引导滤波贴边。
> - **`Big-LaMa` 结构感知修复与多尺度调和快速修补双引擎**：深度模式利用快速傅里叶卷积（FFC）全感受野延续建筑线条与复杂纹理，配合高 ISO 预降噪与自适应微颗粒回注；快速模式以多尺度拉普拉斯金字塔调和扩散实现 `< 15 ms` 零模型延迟的灰尘与杂线秒级清理。
> - **`D-FINE-S` + `Depth Anything V2` 空间景深联合祛路人**：融合多目标人物检测、单目相对深度场、拉普拉斯对焦清晰度、构图中心度与人脸关联五维评分，精准剥离前景主角与中远景散景路人，并自适应外扩光学弥散斑与脚底投射阴影。
> - **`inpaint_seam_shield` 接缝与主体双重防误伤护盾**：在消除区与主角相接的 `contact_zone ± 36 px` 局部带内，串联有界颜色亲和修剪、神经/引导软抠图、双向扩洞屏蔽与多级金字塔前景去色溢求解，严格保证主角核心区 `0.00 u8` 零像素篡改。
> - **GPU 48 候选块搜索、调和泊松画笔与正交非破坏事务**：GPU 并行评估环域色彩与纹理平坦度优选采样源，梯度域修正场 $\Delta C = 0$ 红黑 SOR 多网格求解 100% 保留源高频肌理且零光晕；`manualRepair` 事务层与全局调色、二次构图及液化完全正交，重做调色绝不触发神经网络重算。

---

## 1. 无锁异步 `AiRemoveWorker` 与 SAM 2 毫秒级交互式分割

### 1.1 三阶段无锁工作线程协议

为避免 `SAM 2`、`Depth Anything V2` 与 `Big-LaMa` 等重型计算阻塞 `egui` 界面帧率或长期霸占共享渲染器互斥锁，`rust/pm-desktop/src/render/ai_remove.rs` 与 `rust/pm-sdk/src/ai_remove.rs` 将交互生命周期拆分为独立后台线程 `pm-ai-remove`（8 MiB 线程栈，独占 `AiRemoveWorker` 实例）驱动的三阶段无锁协议：

1. **短锁快照准备（Prepare）**：在微秒级 `Session` 短锁内构造由 `(photo_path, recipe_digest, repair_rev, width, height)` 唯一标识的 `AiRemoveRgbKey`。若底图未变则直接复用工作线程缓存帧，避免重复下采样渲染；同时提取投影至当前画布的语义主体保护掩码，并为深度消除规划最多 `8` 个 `2.5×` 上下文高清局部裁片（`PreRenderedHdRoi`，单边上限 `1024 px`）。若当前照片启用了手工液化，`AiRemoveWorker` 自动通过 `LiquifyState::map_display_to_repair` 将屏幕交互点与框逆映射回修复基准空间。
2. **完全无锁执行（Execute）**：立即释放 `Session` 锁，在 `pm-ai-remove` 线程内完成 ONNX 会话懒加载、特征编码、实时掩码光栅化或自适应连通域修补。执行期在各阶段与连通分量间隙高频轮询 `CancellationToken`，切图或用户点击取消时可瞬时中止。对于轻量画笔涂抹选区，`rust/pm-desktop/src/ai_remove/mod.rs` 将其标记为非阻塞任务并合并队列中的冗余 `PreviewMask` 请求，确保连续涂抹零断触。
3. **短锁原子提交（Commit）**：仅当产出 `AiInpaintPatch` 或执行清空操作时才重新获取短锁，将补丁原子推入 `RepairState`、导出增量状态快照并通知画布重绘；选区预览帧则经 `overlay_rgba_to_frame` 液化正向网格变形后直传前端叠加纹理。

此外，`AiRemoveRequest` 按计算开销在调度层严格分为三类通道，保障高频笔刷与重型推理互不阻塞：
- **快速会话直通命令（`is_fast_session_only`）**：如 `EraseBackStroke`、`ClearAiPatches` 与 `ClearAllRepair`，完全跳过参考底图抓取与工作线程排队，直接在短锁内原地修订补丁 Alpha 或操作栈。
- **非阻塞轻量选区命令**：如 `BrushMaskStroke`、`InvertMask`、`PreviewMask` 与 `PreviewPasserbySelection`，在主界面保持画布连续落笔响应（`inflight_previews` 实时回显），并在待处理队列中自动折叠过时的 `PreviewMask` 滑杆事件（`60 ms` 防抖）。
- **可取消重型推理命令（`is_heavy`）**：如 `SegmentObject`、`DetectPassersby`、`EraseObject` 与 `ErasePassersby`，绑定单调递增序号 `seq` 与独立 `CancellationToken`，由底部工具栏（`rust/pm-desktop/src/app/ai_remove/exit.rs`）统一托管繁忙态提示、任务中止与未提交选区防误退守卫。

```mermaid
flowchart LR
    subgraph UI["pm-desktop 交互层"]
        Enter["进入消除工具 / 点选框选"]
        Overlay["实时渲染 WYSIWYG 选区叠加层"]
        Confirm["确认消除 (Enter / 应用)"]
    end

    subgraph ShortLock["pm-sdk::Session 短锁边界"]
        Prep["Prepare: 校验 AiRemoveRgbKey + 规划 HD ROI"]
        Commit["Commit: 原子写入 RepairState (manualRepair)"]
    end

    subgraph Worker["AiRemoveWorker (pm-ai-remove 无锁线程)"]
        Enc["sam2_hiera_tiny_encoder (1024x1024 单次编码缓存)"]
        Dec["sam2_hiera_tiny_decoder (~25ms 正负点/框解码)"]
        Refine["闭运算填洞 + RGB 引导滤波 + 圆盘膨胀与护盾裁剪"]
        Inpaint["Big-LaMa 512 / Fast 调和修补 + SeamShield 合成"]
    end

    Enter --> Prep
    Prep --> Enc
    Enc -->|"驻留 Sam2Embeddings"| Dec
    Dec --> Refine
    Refine -->|"输出 OverlayFrame"| Overlay
    Overlay -->|"增减点选 / 涂抹微调"| Dec
    Overlay --> Confirm
    Confirm --> Prep
    Prep -->|"注入 PreRenderedHdRoi"| Inpaint
    Inpaint -->|"产出 AiInpaintPatch 补丁集"| Commit
```

### 1.2 SAM 2 特征缓存复用、粒度优选与 RGB 引导贴边

`rust/pm-ai/src/sam2.rs` 封装了基于 Apache-2.0 权重的 `Sam2Segmenter`，将重型视觉主干与超轻量提示解码彻底解耦：

| 处理阶段 | 输入 / 提示合同 | 核心张量与几何约束 | 工程优化细节 |
|---|---|---|---|
| **视觉编码 (`encode`)** | `pixel_values [1,3,1024,1024]`（ImageNet 归一化） | 输出 `image_embeddings` + `high_res_feats_{0,1}` | 按 `(photo_path, repair_rev)` 驻留 `Sam2Embeddings`，同图多轮交互零重算 |
| **提示解码 (`decode_best_logits`)** | 正点 `1.0`、负点 `0.0`、框左上 `2.0`、框右下 `3.0` | 输出多粒度 `pred_masks [1,M,256,256]` 与 `iou_scores` | 单正点点击自动优选 `iou >= best_iou - 0.06` 且面积 `<= 65%` 的最大连贯目标 |
| **内部净洞 (`clean_small_mask`)** | `256×256` 阈值化二值网格（默认 `logit > -0.35`） | `3×3` 形态学闭运算 + 四边界泛洪连通域分析 | 自动填平面积 `<= max(3% 前景, 36 格)` 的内部高光碎洞，防 LaMa 原物再生 |
| **引导贴边 (`segment_with_guide_eps`)** | 原图 `guide_rgb` + 双线性上采样 Sigmoid 粗概率 | 快速三通道 RGB 引导滤波（`eps = 1.5e-3`，半径 `4..14 px`） | 散景路人动态放宽阈值至 `-1.20` 并上调 `eps` 至 `5.0e-3` 包络虚化光斑 |

---

## 2. 双模内容重建与三步接缝防误伤护盾

针对大跨度复杂背景重建与细小瑕疵极速清理的不同诉求，`rust/pm-ai/src/inpaint.rs` 与 `rust/pm-sdk/src/ai_remove/inpaint.rs` 实现了共享同一套连通域调度框架的双模修复引擎：

| 维度 | Deep 模式 (`InpaintEngine::Deep` / `Big-LaMa`) | Fast 模式 (`InpaintEngine::Fast` / `fast_inpaint_roi`) |
|---|---|---|
| **核心算子** | `inpaint_lama.onnx`（`512×512` 快速傅里叶卷积 FFC 网络） | 最多 `6` 层二分金字塔 Pull-Push 预热 + Gauss-Seidel SOR（$\omega = 1.55$） |
| **上下文裁切** | 背离主角质心偏移的 `1:1` 正方形窗口 + `<= 1024 px` 高清局部源 | 连通分量自适应局部包围窗口，零张量缩放损耗 |
| **噪点与肌理配准** | 高 ISO 上下文保边预降噪（$\sigma \ge 2.8$）+ `2..14 px` 外环微颗粒回注 | 紧邻孔洞四邻域高频亮度方差估计 + 确定性伪随机颗粒补偿 |
| **典型延迟与适用场景** | 百毫秒级；适合大体积杂物、跨结构线条延续与智能祛路人 | `< 15 ms`（纯 CPU 零 ONNX 开销）；适合传感器灰尘、杂线与连续画笔秒清 |

### 2.1 Deep 模式：`Big-LaMa` 自适应上下文裁切与颗粒配准

直接将全图缩入固定 `512×512` 网格会导致高像素照片损失高频细节，而紧贴掩码裁切又会剥夺神经网络推断几何结构的上下文。Deep 模式通过五项精细几何与信号处理机制解决这一矛盾：

1. **线性时间真圆盘膨胀与连通域聚类**：基于 Felzenszwalb & Huttenlocher 精确二维平方欧氏距离变换（`edt_sq_2d`，时间复杂度严格 $O(W \times H)$）实现 `dilate_disk_mask`，彻底消除传统方盒膨胀的四角阶梯伪影。源自 SAM 2 的选区自动施加 $\lceil \max(W,H)/256 \rceil + 4$ 像素保底膨胀以覆盖粗网格量化误差；随后在降采样网格上提取连通分量，并将间距 `<= 24 px` 的邻近碎片自动合并。
2. **背离主角质心的 `1:1` 正方形上下文窗口与高清局部源**：每个连通分量按 `max(2.2 * max(bw, bh), 3.0 * min(bw, bh), 360 px)` 扩展为 `1:1` 正方形 ROI，消除非正方形裁片补边造成的条形码拉伸伪影；若画面存在受保护主角，窗口中心在保留至少 `32 px` 孔洞边距的前提下沿背离主角质心的单位向量偏移（水平 `0.26`、垂直 `0.16` 倍窗口宽/高），将更多纯净背景纳入 FFC 全局感受野。对于基础窗口小于 `960 px` 的中小杂物，自动接入短锁阶段预渲染的 `1:1` 高清局部源（上限 `MAX_HD_ROI_EDGE = 1024`），并且同步遮蔽落入窗口内的其他待消除分量碎片，防止 FFC 跨分量互相抄袭残影。
3. **防渗色张量合同与高 ISO 上下文保边预降噪**：`prepare_model_inputs` 对掩码采用保守最大池化下采样（`downsample_mask_conservative`，任意源像素 `> 0` 点亮对应目标网格全覆盖区）并在 `512×512` 模型空间追加 `+3 px` 圆盘膨胀，确保 `Triangle` 滤波下采样的杂物边缘绝不泄漏至掩码之外；`build_inputs` 严格将 `mask == 1` 区域的输入 RGB 置零（`image * (1 - mask)`）。当未遮挡背景检出高 ISO 传感器噪声（拉普拉斯中位绝对偏差估计 $\sigma \ge 2.8$）时，`pre_denoise_high_iso_context` 仅对喂入模型的 `512×512` 上下文副本做保边预滤波，避免频域卷积层将高频噪点放大为周期性网格，而原图高频留作后续合成基准。
4. **自适应 ISO 亮度微颗粒回注**：`512×512` 预测结果还原回 ROI 尺寸后，`apply_adaptive_luma_grain` 在掩码外围 `2..14 px` 环带内（剔除亮度差 `> 14` 的结构边缘与保护区）对比原图与预测图的局部高频标准差亏损；当亏损 `>= 0.45` 时，采用双哈希确定性三角分布伪随机发生器向孔洞内部回注匹配幅度的亮度微颗粒（上限 `4.2 u8`），平滑散景与影棚背景则保持零噪注入。
5. **独立 GPU 张量准备与回贴桥接**：在 `rust/pm-gpu-engine/src/auxiliary/ai_region/` 插件路径中，`HostTensorBridge` 以无锁 `AiTicket`（最多 `8` 路并发请求、`64` 槽完成重放窗口）串联四段 `wgpu` 计算着色器，确保全程不持桥接互斥锁完成推理与回读：
   - `aux_ai_region_crop.wgsl`：在紧致线性 `RGBA32Float` 源缓冲上执行双线性边缘重复仿射采样、非有限值清零与精确 sRGB 量化打包；
   - `aux_ai_region_prepare.wgsl`：在 GPU 侧完成等比 Letterbox 坐标映射、通道归一化与 `64` 字节对齐的图像/掩码双槽张量拼装；
   - `aux_ai_region_scores.wgsl`：对模型输出张量执行位级 `NaN`/`Inf`/`>65504` 有限值清洗；
   - `aux_ai_region_lama.wgsl`：通过商余 `fma` 迭代修正 `divide(n, d) = fma(fma(-q, d, n), 1.0/d, q)` 消除 GPU 近似倒数在整数网格边界的像素偏移，并以 `9×9` 高斯指数核 $\exp(-(dx^2+dy^2)/8)$（归一化常数 `23.990704`）完成掩码内平滑回贴与累积覆盖标记。

### 2.2 Fast 模式：零模型延迟的多尺度调和薄膜扩散

针对传感器灰尘、电线、杂草碎屑或开启“落笔即消”的连续快速涂抹场景，`InpaintEngine::Fast`（`fast_inpaint_roi`）完全绕过 ONNX 推理：算法构建最多 `6` 层粗到细二分金字塔（`solve_harmonic_pyramid`），自顶向下仅聚合孔洞外的有效像素完成 Pull-Push 均值预热，再逐层执行 Gauss-Seidel 逐次超松弛平滑（SOR，$\omega = 1.55$，粗层 `24` 步、原分辨率层 `16` 步），最后采样孔洞紧邻四邻域高频亮度标准差补齐自然纹理，单 ROI 耗时稳定在 `< 15 ms`。

### 2.3 主体保护（`SubjectProtectMode`）与三步接缝护盾（`inpaint_seam_shield`）

当待消除路人或杂物紧贴前景主角的肩膀、碎发或薄纱衣袖时，单纯从掩码中硬减去粗糙人体分割会导致两难困境：保护掩码偏小会“咬伤”主角轮廓，偏大则会把紧贴边缘的路人残边锁死在修复洞外留下明显亮边。

`rust/pm-sdk/src/ai_remove/mask.rs` 首先从缓存的 `PhotoAnalysis::local_tone_bank` 中提取语义通道（`Subject` 提取 `WholePerson`，`SubjectRelated` 合并 `WholePerson ∪ Clothes`），经融合镜头光学畸变 LUT 的 `OutputToSourceMapper` 反向投影至当前裁剪画布，保留 `[30, 190]` 连续软概率过渡带而非盲目向外硬膨胀；即便用户未显式开启主体保护，只要 `object_mask_touches_non_target_person` 检出消除掩码触碰了非目标人物（重叠占比 `< 30%` 消除区且 `< 20%` 人物区），系统亦自动挂载语义护盾。

一旦 `rust/pm-ai/src/inpaint_seam_shield.rs` 检测到消除区与主角先验在 `16 px` 内相接，即在局部接触框 `seam_bbox`（接触区外扩 `28..48 px`，复杂度仅 $O(N_{\text{seam}})$，非接触场景直接返回 `None` 走零开销快路径）内启动三步接缝护盾：

- **Step A — 有界颜色亲和越界修剪与边界软抠图**：分别统计深层主角与消除区的局部掩码盒均值色 $\mu_h, \mu_e$。当两者色差 $> 22$ 时，仅在主角边界向内 `5.5..8.5 px`（高置信实心区收紧至 `3.0..4.5 px`）的极窄带内标记更贴近消除色的越界候选像素，并从消除区出发执行四邻域连通 BFS 剥离紧贴路人的粗分割外溢边缘（绝不孤立侵蚀衣物内部花纹）。修剪后的轮廓优先送入 `MattingRefiner` 神经抠图模型细化软 Alpha（模型未部署时自动回退至局部三通道 RGB 引导滤波，`eps = 1.2e-3`），而深入先验内部 `>= core_lock_px` 的核心像素被无条件锁定为 `hero_alpha = 1.0`。
- **Step B — 自适应主角屏蔽扩洞（`build_lama_hole_mask`）**：允许实际消除掩码 `work_mask` 延伸覆盖 `hero_alpha < 0.92` 的半透明发丝过渡带，以便在碎发下方重建干净背景；同时向 LaMa 传入并集孔洞 `lama_mask = work_mask ∪ dilate(hero_bin, 6 px)`，从采样源侧彻底屏蔽主角肤色与服装颜色，杜绝主角色彩向外晕染到新背景中。若大特写主角占满 ROI 导致纯背景占比低于 `34%`，护盾自动收缩至 `work_mask` 周围 `56 px` 接触带，兼顾边缘防渗色与远端背景纹理供给。
- **Step C — 多级前景颜色去色溢与单侧向外余弦合成**：对于 `0.005 < hero_alpha < 0.995` 的半透明交界像素，`estimate_foreground_multilevel` 实现多尺度金字塔前景与背景联合反解算法（Germer et al., 2020）。在精细层启用 `16×16` 活跃块剪枝（跳过 `min >= 0.995` 或 `max <= 0.005` 的纯色瓦片并唤醒 1 块邻域环），对四邻域施加边缘感知平滑权重 $w_k = |\alpha_k - \alpha_c| + 0.005$（记 $W = \sum_{k \in \mathcal{N}_4} w_k$），逐像素闭式求解 `2×2` 线性方程组提纯无路人底色污染的前景色 $F$：

$$\begin{bmatrix} \alpha^2 + W & \alpha(1-\alpha) \\ \alpha(1-\alpha) & (1-\alpha)^2 + W \end{bmatrix} \begin{bmatrix} F_c \\ B_c \end{bmatrix} = \begin{bmatrix} \alpha I_c + \sum_{k \in \mathcal{N}_4} w_k F_{k,c} \\ (1-\alpha) I_c + \sum_{k \in \mathcal{N}_4} w_k B_{k,c} \end{bmatrix}$$

在 $\alpha \in (0.80, 0.995)$ 高不透明过渡带按亮度自适应幂次 $w_{\text{fg}} = 1 - t^{0.85 + 0.65 \cdot \min(V/0.60, 1)}$ 平滑衔接原图高光以保住深色发丝光泽，再以 $\alpha F_{\text{out}} + (1-\alpha) B_{\text{clean}}$ 叠回新背景。所有 `hero_alpha >= 0.995` 的核心像素强制输出 `patch_alpha = 0`（**实现 `0.00 u8` 绝对零修改**）；非主角外边界则执行单侧向外升余弦羽化 $w = \frac{1}{2}(1 + \cos(\pi d / r_f))$，并在羽化圈外附加 `2 px` 零 Alpha 预测色保护环，防止高倍缩放双线性插值拉出黑边。

---

## 3. 深度与检测协同的一键智能祛路人

面对景区、街拍与婚礼现场杂乱穿行的背景人群，`rust/pm-sdk/src/ai_remove/inpaint.rs`、`rust/pm-ai/src/depth.rs`、`rust/pm-ai/src/passerby.rs` 与 `rust/pm-ai/src/subject_ranking.rs` 构建了“全召回检测 → 五维景深显著性分级 → 互抑制分割 → 散景与投影联消”的完整自动管线。

### 3.1 多源人体召回与五维主体显著性评分

1. **多源互补召回与嵌套去重**：管线首先调用共享池化的 `D-FINE-S` 检测器（最多输出 `24` 个人物框），结合 `AIContext` 已检出的人脸框与人体语义分割掩码（`supplement_detections_from_semantic_mask`）补齐远景背影或边缘半身路人；随后执行 `remove_nested_detections` 与头部深度共识合并（`consolidate_head_queries`），消除长裙、披肩或遮挡在主角身上引发的局部重框。
2. **单目相对深度场估计**：`DepthEstimator` 以 `518×518`（`37×14` ViT Patch 倍数）运行 `depth_anything_v2_small.onnx`，通过 `[p2, p98]` 百分位稳健线性映射生成 `[0, 1]` 相对近距图（`1.0` 代表距镜头最近）。`DepthMap::median_in_box` 专门聚焦检测框水平中心 `60%`、垂直上部 `65%` 的头肩躯干区并取第 `65` 百分位值，有效规避叉腰或迈步姿态下框内背景间隙拉低主角深度分。
3. **五维加权评分与无深度优雅退化**：`PasserbyRankingPolicy` 联合面积比 $\sqrt{A_i/A_{\max}}$、相对近距 $D_i/D_{\max}$、`box_sharpness` `36×36` 步进网格拉普拉斯对焦能量 $L_i/L_{\max}$、构图中心度 $C_i$ 与正面人脸显著度 $F_i$ 计算主体得分：

$$S_i = w_a \sqrt{\frac{A_i}{A_{\max}}} + w_d \frac{D_i}{D_{\max}} + w_s \frac{L_i}{L_{\max}} + w_c C_i + w_f F_i$$

| 评分策略工况 | 面积 $w_a$ | 深度 $w_d$ | 清晰度 $w_s$ | 中心度 $w_c$ | 人脸 $w_f$ | 多主角与同伴自动保护判定 (`protect()`) |
|---|---:|---:|---:|---:|---:|---|
| **深度就绪 (`PasserbyRankingPolicy`)** | `0.34` | `0.28` | `0.18` | `0.12` | `0.08` | `score >= 0.72*best` 且 `area >= 0.35*best`；或 $\ge 3$ 人同景深 `>= 0.84` 且清晰度 `>= 0.72` |
| **无深度退化 · 常规人像** | `0.49` | `0.00` | `0.06` | `0.13` | `0.32` | 自动以框尺寸比代偿深度项，保留双人主体的得分与面积比保护门限 |
| **无深度退化 · $\ge 3$ 人横向合影** | `0.08` | `0.00` | `0.16` | `0.60` | `0.16` | 检出 $\ge 3$ 张水平对齐大脸（纵坐标跨度 `< 0.20`）时强拉升中心构图权重防裁边友 |

此外，在正式进入 `Big-LaMa` 修复前，`AiRemoveRuntime::ensure_lama` 会主动卸载 `DepthEstimator` 会话以实行分阶段显存互斥。

### 3.2 互抑制负提示分割、散景弥散外扩与脚影延伸

为防止相邻人物在 `SAM 2` 分割时互相吞并，`detect_passersby_raw` 在每个人物框胸腹中轴（`y_ratio = 0.42`）放置正提示点的同时，扫描周边扩展邻域内紧邻的其他人物，**优先在“待消除路人 ↔ 受保护主角”异类交界对手的躯干中心注入最多 `4` 个负提示点（`positive: false`）**，从解码源头切开交叠肩膀；分割完成后自动剔除无正面人脸、低检测置信度（`< 0.35`）、与主角深度接近且掩码重叠率 `>= 55%` 的主角裙摆假阳性框。

用户在画布上直观勾选或用增/减保护画笔微调候选路人后，`combine_passerby_masks_with_bokeh` 在合成消除掩码时执行两项物理增强：
- **大光圈散景光斑自适应外扩**：根据路人失焦程度计算 `bokeh_blur_factor = clamp((0.55 - sharpness_score) / 0.35, 0, 1)`，分割时动态下调 SAM 2 对数几率阈值（最低放宽至 `-1.20`）并增大引导滤波平滑度，合成时再按虚化因子追加最高 `+18 px @ 1024px` 的圆盘膨胀，彻底包络光学弥散光圈，杜绝浅景深背景残留彩色虚化轮廓圈。
- **脚底接触阴影自动延伸与核心保护**：自每位路人检测框底部 `85%` 脚踝线起，将前景掩码向下延伸 `6%` 框高（钳位 `4..28 px`）、向左右延伸 `3%` 框宽（`3..14 px`）以一并抹除地面投射阴影；同时仅从合并掩码中挖除主角深层腐蚀核心（`core_erode = 4..12 px`），将外缘交界带完整交由 `inpaint_seam_shield` 做精细去色溢复合。

---

## 4. GPU 污点修复、无缝调和泊松画笔与非破坏事务隔离

对于皮肤微瑕、衣领线头、高反差阴影边缘修补与精细纹理移植，PixelMaster 在 `pm-gpu-engine` 与 `pm-sdk` 中提供了确定性块搜索污点修复、梯度域调和泊松画笔（`RepairMode::Spot` / `Patch`）及多模式仿制图章（`RepairMode::Stamp`）。

### 4.1 GPU 48 候选环域块搜索与 S1 线性空间合成

在原生 `wgpu` 修复子系统（`rust/pm-gpu-engine/src/repair_engine.rs` 与 `rust/pm-gpu-engine/src/auxiliary/repair/`）中，所有修补块均定义在**权威场景线性源空间坐标**，并在核心渲染图 `S1` 与 `S2` 之间精确合成：

```text
权威线性源图 (LinearSource) ──► aux_repair_scores.wgsl (3圈×16角=48候选环域色彩MSE + 0.5×内圈纹理方差评分)
                                        │
                                        ▼
                            aux_repair_patch.wgsl (difference 外环色差 ──► horizontal ──► pack_patch ⌈3σ⌉可分离高斯修正)
                                        │
                                        ▼
S1 几何/镜头采样 (RGBA32Float) ──► aux_repair_composition.wgsl (编码字节双线性插值 ──► sRGB线性解码) ──► S2 降噪与后续调色
```

- **48 候选环域自动寻源**：`aux_repair_scores.wgsl` 在半径为 `2.4r / 3.2r / 4.2r` 的 3 圈同心环、每圈 `16` 个均匀方位角共 `48` 个确定性偏移候选上并发计算匹配代价。着色器在感知平方根空间对比目标与候选外围三层环带（`1.05r / 1.325r / 1.6r`）的色彩均方误差，并以 `0.5` 权重叠加候选块内部三层圆环的绿色通道纹理方差惩罚；`rust/pm-sdk/src/repair/mod.rs` 针对长折线涂抹进一步沿膨胀轮廓采样并引入 `0.85` 权重的内部梯度惩罚（`grad_pen`），自动避开眉毛、睫毛与锋利衣缝。优选出的归一化偏移 `source_offset` 在落笔瞬间持久化绑定，确保预览、局部放大与全尺寸导出采样点严格一致。
- **可分离高斯修补与精确显存预算事务**：`aux_repair_patch.wgsl` 提取笔刷外围（`alpha < 0.02`）边界色差并在精确 $\lceil 3\sigma \rceil$ 支撑域上执行横纵可分离高斯平滑；`aux_repair_composition.wgsl` 在全程 `FLOAT32` 源几何坐标（禁止 `f16` 坐标量化）下对图集字节**先做双线性插值、再执行 sRGB 到线性空间解码**，同时输出 `R32Float` 覆盖度纹理供下游人像精修保护。所有 GPU 缓冲按 `atlas_bytes + max(patch_count, 1) * 32 + W * H * 52 + 48` 字节公式事前向共享 `384 MiB` `TexturePool` 申请配额，并在提交前后双重校验 `RepairEpoch (source_id, source_revision, inpaint_revision)`，任何显存不足或源图切换均保持已接受图集零污染。

### 4.2 梯度域调和泊松无缝融合（Membrane Interpolation）

传统高斯边界平滑在跨越锐利阴影线、窗框明暗交界或大面积渐变背景时容易引入雾状光晕。`rust/pm-sdk/src/repair/poisson.rs` 实现了基于薄膜插值变换的**调和边界差分泊松克隆求解器**（`solve_harmonic_correction`）：

经典泊松图像编辑在笔刷内部区域 $\Omega$ 求解带狄利克雷边界的泊松方程 $\Delta U = \Delta S,\; U|_{\partial\Omega} = T$。引入平滑修正场 $C = U - S$ 后，源纹理拉普拉斯项被精确抵消，原问题转化为纯粹的**拉普拉斯调和方程**：

$$\Delta C = 0 \quad \text{in } \Omega \; (\alpha \ge 0.02), \qquad C = T - S \quad \text{on } \partial\Omega \; (\alpha < 0.02)$$

- **100% 高频肌理保留与多网格红黑 SOR 加速**：由于调和函数 $C$ 在 $\Omega$ 内部无限光滑、不含任何高频振荡，输出 $U = S + C$ 能够 **100% 无损保留采样源 $S$ 的毛孔、织物与颗粒高频细节**，同时将跨越明暗边界的阶跃色差精确弥合。针对大尺寸画笔，`solve_harmonic_correction_with` 按包围盒长边自适应选择网格步长（`<= 160 px` 取 `1×`、`161..320 px` 取 `2×`、`> 320 px` 取 `4×`，触及画幅边缘处采用全局边界均值做类诺伊曼安全锚定），先经最多 3 层递归二分粗网格 V-cycle 预热（`warm_start_coarse`，$\omega = 1.72$，`48` 步）快速传播低频照度，再执行红黑棋盘格（Red-Black Parity）逐次超松弛迭代（$\omega = 1.78$，迭代步数按有效半径钳位至 `32..96` 步）：

$$C_{x,y}^{(t+1)} = (1 - \omega)\, C_{x,y}^{(t)} + \frac{\omega}{4} \left( C_{x-1,y} + C_{x+1,y} + C_{x,y-1} + C_{x,y+1} \right)$$

全程仅需 `1~4 ms` 即可收敛并双线性上采样回加至全分辨率源纹理。
- **多混合模式仿制图章**：当需要刚性复制结构特征时，`RepairMode::Stamp` 绕过泊松照度修正，直接支持 `Normal`（正常）、`Multiply`（叠底）、`Screen`（滤色）、`Darken`（变暗）与 `Lighten`（变亮）五种像素级混合模式，并保证同一笔折线自相交处取最近线段单次最大不透明度，绝不重复叠黑。

### 4.3 正交非破坏事务、局部擦回与一键重新采样

手工修复与 AI 消除在架构层面贯彻**一次合成、多处毫秒级复用、与调色及变形正交**的非破坏设计（`rust/pm-sdk/src/repair/mod.rs`、`rust/pm-desktop/src/app/ai_remove.rs`、`rust/pm-desktop/src/app/ai_remove/exit.rs`）：

- **管线正交与跨构图自动重投影**：手工笔画（`RepairStroke`）与 AI 消除补丁（`AiInpaintPatch`）按时间顺序统一记录于 `PhotoEntry::tool_state["manualRepair"]`（支持最多 `256` 步原子撤销/重做，在 `.pmn` 工程容器内无损持久化）。`AiInpaintPatch` 以分辨率无关的归一化框 `rect_norm`、无损 PNG 载荷与生成时刻的 `source_crop` 快照存储：后续无论用户反复调整曝光/白平衡/HSL/局部蒙版、切换到 `100%` 放大视口、执行受限显存分块导出（由 `RepairState::padding_for_region` 逆向遍历整条克隆链计算跨瓦片非对称源读取外扩边距），甚至**事后重新裁剪、旋转或翻转照片**（由 `apply_ai_patch_region_with_crop` 经源图坐标系实时双线性重投影），均在 `< 1 ms` 内完成像素合成，**绝不重新触发 `Big-LaMa` 推理**；提交结果时通过 `pack_repair_state` 仅更新 `manualRepair` 分支，与 `manualLiquify` 手工液化状态严格正交互不覆盖。
- **局部擦回笔刷（`EraseBackStroke`）**：当大面积消除顺带抹去了希望保留的局部细节时，`erase_back_last_ai_patch` 在首次擦回时惰性备份补丁原始 `base_alpha`，按当前构图逆映射笔刷轨迹后直接调制补丁 Alpha 通道（支持“擦回原图”与“恢复消除”双向涂抹），并将耗时的 PNG 重编码推迟至持久化导出阶段，确保拖拽涂抹丝滑跟手。
- **双栈选区撤销与「重新处理」机制**：进入 `Activity::AiRemove` 期间，未提交的 SAM 2 点选、框选与画笔增减维护在独立的 `mask_edits` / `mask_redo` 选区栈中，随时支持单步退回而不影响已提交图像历史；每次执行消除时系统自动将完整选区序列归档至 `last_mask`，若用户对某次生成纹理不满意，点击「重新处理」（`PanelEvent::Reprocess`）即可一键回退上一笔历史并原地无损恢复原选区，便于切换引擎或微调扩边羽化半径立即二次采样。

| 非破坏状态单元 (`manualRepair` v2) | 几何与载荷表达 | 跨视口 / 跨构图一致性保障 | 桌面端交互能力 (`rust/pm-desktop/src/tools/panel/repair.rs`) |
|---|---|---|---|
| **`RepairStroke`（污点 / 修补 / 图章）** | 归一化 `[0, 1]` 折线点列、相对短边半径 `(0, 0.35]`、硬度/不透明度与锁定 `source_offset` | `padding_for_region` 逆向追踪多笔级联克隆的源读取域，杜绝 `100%` 局部瓦片与分块导出接缝 | 支持对齐取样、取样参考线、源纹理实时半透明预览（`15%..90%`）及 Alt / 点击直取源点 |
| **`AiInpaintPatch`（物体 / 路人消除）** | 归一化 `rect_norm`、无损 PNG 缓存、惰性 `base_alpha` 快照与合成期 `source_crop` | 事后旋转、翻转或重裁切时经源图坐标系自动双线性逆投影；全局调色仅在下游线性叠加，零模型重算 | 支持跨历史批次局部擦回/恢复画笔、仅清空 AI 补丁（保留手工图章）及上一轮选区一键重采样 |

---

## 5. 设计权衡与降级矩阵

| 子系统决策点 | 主路径设计 | 工程收益与折衷权衡 | 缺失资源或边界条件下的优雅降级策略 |
|---|---|---|---|
| **交互式物体选区** | `SAM 2 Hiera-Tiny` 编码器单次特征驻留 + 解码器实时响应 + RGB 引导滤波 | 首次编码后每次点击/框选仅 `~25 ms`，内存仅驻留单图三组特征张量 | `SAM 2` 模型缺失时自动切换至自由增/减画笔与反选模式，不阻断消除流程 |
| **内容重建双引擎** | `Big-LaMa`（`512×512` FFC + `1024 px` 高清局部源）与 `Fast` 多尺度调和金字塔并存 | `Deep` 擅长重建跨尺度几何线条与复杂纹理；`Fast` 零模型开销 `< 15 ms` 秒清小瑕疵 | `inpaint_lama` 未部署时前端自动回退锁定 `Fast` 引擎；加载 `LaMa` 前自动卸载 `Depth` 释放显存 |
| **智能祛路人分级** | `D-FINE-S` + `Depth Anything V2` + 拉普拉斯清晰度 + 中心度 + 人脸五维评分 | 准确区分前景合焦主角、多人同焦平面同伴与中远景散景路人，连同弥散斑与脚影一并清除 | 深度模型缺失或报错时无缝退化至 `AnalysisRankingPolicy` 几何与对焦评分（含 3+ 人横向合影中心保护） |
| **主客体交界护盾** | `inpaint_seam_shield` 局部接触带修剪 + `MattingRefiner` + 多级金字塔前景去色溢 | 彻底根除主角边缘被“咬缺”与半透明碎发残留路人底色，主角核心严格 `0.00 u8` 零改动 | 神经抠图模型缺省时自动回退至内部保真三通道 RGB 引导滤波；非接触杂物 `O(1)` 跳过护盾零额外开销 |
| **手工无缝修复画笔** | 修正场 $\Delta C = 0$ 多网格 V-cycle 预热 + 红黑 SOR 调和泊松求解 | 100% 保留源高频肌理且消除跨阴影高斯光晕；`> 160 px` 大笔刷按 `2× / 4×` 网格加速至 `1~4 ms` | 触及画幅物理边界时自动以全局边界均值做安全锚定；刚性结构复制可切换至 5 种混合模式的仿制图章 |

---

## 6. 延伸阅读

- [多人语义解析与局部蒙版体系](multi-person-and-masking.md)：详解 `D-FINE-S`、29 类人体解析、4 人物语义槽位切分以及供主体保护复用的 `OutputToSourceMapper` 几何光学逆映射。
- [场景线性 GPU 渲染与受限显存导出](gpu-rendering-and-export.md)：详解 `S0–S7` 场景线性计算图、`S1` 修复合成位点以及 `100 MP` 分块导出时的跨瓦片源窗口回溯机制。
- [多级缓存、显存预算与大规模选片](caching-vram-and-culling.md)：详解 `48 GiB` 九分区磁盘缓存、`384 MiB` `TexturePool` 显存配额准入及按需模型会话生命周期治理。
