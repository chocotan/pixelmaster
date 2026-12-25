# `eye_bag` — 祛眼袋与卧蚕保留

EyeBag 使用独立的眼袋修复主网和 [Aegyosal 分割网](../eye_aegyosal_seg/README.md)。旧的四通道 `rgb_mask → rgb` 正方形端点已退休，不能加载到当前双头接口。权重、训练索引和评估材料只保留在本地。

| 属性 | 当前合同 |
|---|---|
| 主网结构 | `ml/train/qyd_1to1_arch.py::QydMain814Net`，2,624,540 参数 |
| 输入 | `t39`，FP32 NCHW `[B,3,384,512]`，B 为 1 或 2，RGB8 归一化 `(x−127.5)×float32(2/255)` |
| 编辑概率 | `t15`，FP32 `[B,1,384,512]`，连续 `[0,1]` |
| 修复 RGB | `t41`，FP32 `[B,3,384,512]`，线性归一化 RGB，允许越界；像素边界用 `round_even((t41+1)×127.5)` 饱和为 RGB8 |
| 配套依赖 | `eye_aegyosal_seg.onnx`、194 点人脸定位、已验证的 1024 对齐模板与语义保护 |
| 公开参数 | `retouch_eye_bag` 默认 0；子项 `retouch_aegyosal_keep` 默认 100，显式 0 保留。单独调子项不激活修图 |
| 本地部署 | `models/retouch/eye_bag.onnx` 与 `models/retouch/eye_aegyosal_seg.onnx`；双模型摘要共同进入缓存身份 |

两眼保持原方向，用同一对齐源图的非方形窗口；中带直接缩放到 384×128。主网编辑概率先按参考边缘羽化，独立 Aegyosal 概率先贴回对齐零画布，再做 25×25 方框模糊。合成使用连续 `alpha=q×mask×semantic_gate×(1−keep×W)`；修复 RGB 和 alpha 分别逆投影，最后截断饱和，原 Alpha 不变。该阶段退出旧通用方形 ROI 和解析卧蚕 Refiner。

当前 SDK 保护使用 PM 语义平面及解剖多边形。它与原生 17 类解析合同仍有差异；手绘 `10010` 恢复入口也尚未接入。模型和 SDK 集成可用性不等于完整参考算法或全量实拍质量达标。部署报告必须保留各自门槛与失败项，不可把六张集成图替代全量质量验收。

## 数据准备

公开来源及获取方法见 [ML 索引](../../README.md)。可按任务需要使用 FFHQ、CelebAMask-HQ、EasyPortrait、LaPa 和 PPR10K；先核对发布方条款及本地使用权限。这些数据并不自带本任务的双头修复监督。

原图仅放在 `ml/data/shared/<dataset>/`。输入、编辑概率和线性 RGB 监督须共用来源/人物/眼窗标识，由 `ml/data/mvud/catalog.sqlite` 外键链配对；按人物或拍摄组隔离训练/验证。教师结果放 `ml/data/retouch_data/eye_bag/<dataset>/`，净任务包放 `ml/data/task_packs/eye_bag/<release>/`，使用无压缩 FP32 `.npy`、mmap 或 raw pack，禁止新写 `ml/data/models/`。

保留弱正例、暗光、冷白肤、眼镜及天然负例；不做右眼翻转，不合成会混淆真实正例的负例。Aegyosal 单独保留中带输入与概率监督，不能用几何椭圆替代。

## 训练、导出与验收

结构定义位于 `ml/train/qyd_1to1_arch.py`，训练实现沿用 `ml/train/train_qyd_v4_1to1.py`。本地训练版本的数据包绑定和超参以其配置为准；新训练必须先完成数据准入、小样本逐像素与目视核对，并通过 `ml/scripts/launch_fastlane_train.sh` 启动，不能复用旧四通道训练命令。

导出前验证 B=1/B=2、左右顺序、张量名称/形状/FP32、有限值、概率范围与 PyTorch/ORT 一致性。不要在主网原始 RGB 头上提前裁到 `[0,1]`。性能须注明真实设备、线程数、尺寸、预热和采样。

实际功能评估入口为本地 `ml/eval/eye_bag/`，每次写独立 `records/<run_id>/`，保留逐图指标及原图/候选/基准效果长图、标明放大倍数的差图。使用真实 SDK 验证预览/导出、卧蚕两端、默认值、主项关闭、保护域和缓存。全量实拍质量验收失败时不得伪造审批；本地配置明确保留候选状态和许可边界。
