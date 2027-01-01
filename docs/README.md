# PixelMaster Studio 技术白皮书与架构文档索引

本目录收录 **PixelMaster Studio**（Rust · egui · wgpu · ONNX Runtime）的核心工程技术白皮书，系统性拆解从双引擎场景线性 RAW 暗房、零回读 Direct-GPU 渲染、多人测地归属切分、57 阶段本地 AI 人像精修、无折叠雅可比液化、SAM 2 + LaMa 智能消除、自适应显存/多级缓存治理，到 60+ 生产模型的训练算法与双层闭环验收体系。

- [桌面端自动验收与回归命令](technical/automated-acceptance.md)
- **项目主页**：[简体中文](../README.md) · [English](../README.en.md) · [官方网站源码](../website/index.html)
- **模型训练与公开数据边界**：[`ml/README.md`](../ml/README.md) · [`ml/models/`](../ml/models/)

---

## 全栈技术全景图

<p align="center">
  <img src="technical/assets/ch00-system-panorama.svg" width="100%" alt="PixelMaster Studio 九大核心技术子系统全景图">
  <br>
  <sub><i>图 0.1：PixelMaster Studio 全本地场景线性暗房、多模态人像 AI 引擎与底层资源/研发底座全景拓扑。</i></sub>
</p>

```mermaid
flowchart TD
    RAW["双引擎 RAW 与光学色彩 (Ch.2)"] --> GPU["Direct-GPU S0-S7 零回读管线与亿像素分块导出 (Ch.3)"]
    MASK["多人检测配准与 512px 测地语义蒙版 (Ch.4)"] --> RETOUCH["57 阶段本地 AI 精修 DAG 与高低频肤质引擎 (Ch.5)"]
    MASK --> WARP["四层神经位移场与正雅可比无折叠液化 (Ch.6)"]
    MASK --> REMOVE["SAM 2 + LaMa 智能消除与景深祛路人 (Ch.7)"]
    RETOUCH --> GPU
    WARP --> GPU
    REMOVE --> GPU
    ARCH["10-Crate 单向总架构、单源 WGSL ABI 与无头会话 (Ch.1)"] -. "架构契约与多端驱动" .-> GPU
    CACHE["自适应显存预算、48 GiB 九分区缓存与 5K 选片 (Ch.8)"] -. "资源治理与 .pmn 容器" .-> GPU
    TRAIN["五类任务分流训练、防塌缩损失与双层闭环验收 (Ch.9)"] -. "纯 FP32 模型供给" .-> RETOUCH
```

---

## 九大核心技术专题

| 章节 | 专题文档 | 核心技术壁垒与关键指标 |
|---|---|---|
| **01** | **[系统总架构、单源 WGSL ABI 与无头会话引擎](technical/architecture.md)** | 10-Crate 单向分层与 `xtask` 静态门禁、`build.rs` 编译期单源生成 `shared_abi.wgsl` 零偏移漂移、无头 `pm-sdk` 统一驱动 60fps 桌面端与 `pm-cli` 批处理命令行 |
| **02** | **[双引擎场景线性 RAW、X-Trans/Bayer AI 降噪与色彩光学](technical/raw-and-color-science.md)** | `Rawler + LibRaw` 覆盖 Apple ProRAW JXL DNG 与 DNG Stage-2 `OpcodeList2/GainMap`、富士 X-Trans `6×6` Anscombe VST 联合 AI 去马赛克降噪、Ohno 2013 色温、自动横向色差拟合、自参照 `0.0` 漂移空间语义 AI 追色 |
| **03** | **[零回读 Direct-GPU 渲染、L3 增量传递、2.5D 特效与亿像素导出](technical/gpu-rendering-and-export.md)** | 叠加 20+ AI 模型后拖动调色/蒙版依然 `< 5 ms` 零回读直出屏幕（L1/L2/L3 状态解耦）、2.5D 景深光学虚化与 3D 法线人像重打光、6 GB 显存稳定导出亿像素 RAW 的 `TilePlan + Halo` 流式分块引擎 |
| **04** | **[多人检测配准、测地归属切分与全场景语义蒙版体系](technical/multi-person-and-masking.md)** | `SCRFD + D-FINE-S + RTMPose-M` 多模态配准、DINOv2-Small `171 ms` 全身 29+4 解析、26ch `22 ms` 面部解析、远景 `< 35%` 小人物自动局部高分重解析、四边越界礼服外扩、512px 测地距离杜绝合照串色、发丝精抠与 12 类场景/宠物分割 |
| **05** | **[57 阶段本地 AI 人像精修 DAG、双网协同与高低频肤质引擎](technical/portrait-retouch-engine.md)** | 需求反推 57 阶段 `DomainMask` DAG（调强度零 ORT 重跑）、多头解耦祛痘与 `768²` 平整/立体双中性灰、五组高难部位双阶段协同（服装去褶金字塔/AI 双眼皮/佩戴门控去眼镜反光/祛眼袋护卧蚕/多视角下颌线）、组边界零重复衰减妆容保护 |
| **06** | **[神经位移场、全身比例求解与无折叠雅可比实时 GPU 液化](technical/geometric-sculpting-and-liquify.md)** | 解析核 + MLS + UV 网格 + 神经流四层复合形变、30+ 五官与 20+ 全身比例等距积分求解、正雅可比行列式（`det J > 0`）调和松弛防折叠算法、60fps `wgpu` 实时液化与一键语义冻结遮罩 |
| **07** | **[SAM 2 + LaMa 交互式智能消除、深度辅助祛路人与无缝泊松修复](technical/smart-removal-and-healing.md)** | 图像编码复用毫秒级 `SAM 2` 点/框吸附、`Big-LaMa` 结构重建与快速纹理修补双引擎、`D-FINE-S + Depth Anything V2` 空间景深自动识别路人、双向接缝防误伤护盾与多网格泊松无缝融合画笔 |
| **08** | **[自适应显存分级治理、48 GiB 九分区缓存、5K 选片与 `.pmn` 容器](technical/caching-vram-and-culling.md)** | `6/12/24 GB` 动态显存准入与 ORT/`wgpu` 协同避让、2 GiB `.ort` 图缓存、48 GiB 九分区不互借持久化缓存、LIFO `ThumbPool` 5,000+ 张秒级看图与离线 AI 智能选片、`.pmn` v2/v3 工程与命名快照、跨记录工具块去重、分版本备份和不完整恢复时的写入保护 |
| **09** | **[模型训练算法、抗弱正例塌缩损失体系与双层闭环验收](technical/model-training.md)** | 五类物理本质网络分流、`0.5–3 u8` 弱信号连续监督与 5 肤色平场 `DC <= 0.10 u8` 零偏色复合损失、四桶分层采样与 SHA-256 零泄漏防火墙、纯 FP32 `Erf=0/BN=0/IN=0` 融合导出、裸模型定量 + 真实 Rust `pm-sdk/wgpu` 双层上线门禁 |

---

## 附录

| 章节 | 专题文档 | 内容 |
|---|---|---|
| **A** | **[Windows 构建与 GPU 后端](technical/windows-build-and-gpu-backend.md)** | MSVC 和 GNU 工具链、链接检查与副本修复、DX12 着色器诊断和 Vulkan 设备选择 |
| **B** | **[原生引擎 C 接口](technical/native-engine-abi.md)** | 旧头文件适用范围、V1 与 V2 参数布局、调用顺序、失败恢复与资源释放 |

---

## 开源协议与第三方许可声明

- [项目主协议 GNU GPL-3.0](../LICENSE)
- [算法补充许可 (MIT)](technical/licenses/algorithm-MIT.txt)
- [图标补充许可 (ISC)](technical/licenses/icons-ISC.txt)
- [Lensfun 相机与镜头校准数据库声明 (CC-BY-SA 3.0)](technical/licenses/lensfun-CC-BY-SA-3.0.txt)
