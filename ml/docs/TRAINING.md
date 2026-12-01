# 训练状态与复现入口

> **v2仅诊断，v3重训中**：v2留出图像显示教师目标含亮斑，v2队列已停止。后续静态恢复闭合了指定135/145工作流的LinearLight公式和rawRGB→alpha1转换。已取消任意gain，采用opaqueRGB公式适配，在`data/pairs-v3-linear-light`生成新教师对、`runs-v3-linear-light`重训；DSH生成`bash-9c648b86ec324cb0`、训练/导出`bash-6f79b263078241b2`。原纹理颜色域、ROI与mask仍有适配，不宣称原厂端到端等价。当前状态以 [EXECUTION_STATUS.md](EXECUTION_STATUS.md) 为准；下方v2命令仅历史复现，不要继续旧教师。

当前目标：在物理 GPU 1（RTX 3080 20GB）训练三个独立轻量 U-Net：质感磨皮、中性灰、祛斑祛痘。源数据下载和训练均使用 DSH 托管后台任务。

## 旧结果与当前结果的边界

旧 `data/pairs/`、`runs/` 保留作诊断，不作为发布验收。审查发现单次参数丢失、分块覆盖空洞、全局统计被称为局部 SSIM、恒等基线与模型指标口径不一致，小数据集还有 train/val 交集风险。报告见 [TRAINING_REVIEW.md](TRAINING_REVIEW.md)。旧训练已结束或停止，检查点未删除，也不补写版本合同绕过检查。

当前代码修复了 per-call Params 和分块覆盖；新训练使用局部 11×11 Gaussian RGB SSIM、同一全验证集逐图平均的模型/恒等 PSNR、互斥冻结 split。恢复时核验教师合同，legacy checkpoint 不可伪装为新版本 checkpoint。

## 数据生成版本2

生成器 [gen_pairs_gpu.py](tools/gen_pairs_gpu.py) 在 `data/pairs-v2/manifest.json` 首次写入不可变教师合同。签名包含模型 SHA、教师实现 SHA、完整参数、分辨率和量化方式。每张图片所有 PNG 写完后，才原子提交 `commits/ffhq--<id>.json`，包含工件哈希与源文件哈希。

训练仅读取已提交且 input/target/mask 哈希校验通过的条目。未完成下载、临时文件、未提交图像不会进入训练。各线程独立持有 retoucher，复用同张图像的皮肤 mask；本轮先以 3000 张已完成的 FFHQ 图像生成质感磨皮和中性灰两套数据，然后冻结训练/验证集合。

复现：

```bash
CUDA_VISIBLE_DEVICES=1 /home/choco/venv/bin/python tools/gen_pairs_gpu.py \
  --src data/ffhq/google-drive/images1024x1024 --out data/pairs-v2 \
  --dataset ffhq --presets textured neutral_gray --size 512 \
  --workers 4 --limit 3000 --skip-skinless

CUDA_VISIBLE_DEVICES=1 /home/choco/venv/bin/python train/train_unet.py \
  --pairs data/pairs-v2 --preset textured --out runs-v2/textured \
  --teacher-manifest data/pairs-v2/manifest.json --epochs 40 \
  --batch 16 --crop 384 --val-count 300 --workers 8
```

中性灰用相同命令替换 `--preset neutral_gray --out runs-v2/neutral_gray`。DSH 训练任务等待生成器释放锁后顺序运行两套训练，不占用物理 GPU 0。

## 祛斑教师资格

旧 `input - defect_map` 会制造黑点，已经撤回。静态分析恢复 AIInpaint core 的关键步骤：mask 高值表示洞；洞内图像三个通道先清零；图像和 mask 除以255后按 C0/C1/C2/M 打包 NCHW；输出是直接颜色预测。证据：[lama_recovery_findings.md](_re/tl/investigation/mapping/lama_recovery_findings.md)。

SDK 已修正先清零后推理，合成仅在洞支持内。当前阈值、膨胀、补边和羽化是工程选择，不代表完整原厂流程。原始 Mat 的 RGB/BGR 名称、完整 ROI、颜色匹配分支和最终软 mask 生产仍有未知。

对照图 [lama_masked_input.png](build/diagnostics/lama_masked_input.png) 展示原图、未清零、先清零三种结果。清零解决了测试洞的白点，但这还不能证明在真实斑痘、干净皮肤负例与不同肤色上都正确。新版生成器要求单独的 teacher-validation 证据和精确签名，祛斑教师资格未通过前不生成正式祛斑训练集。

## DSH 后台任务

| 任务 | job ID |
|---|---|
| FFHQ 官方 Google Drive（70k、1024²） | `bash-eea514f67bd14eb9` |
| FiveK DNG前1500张 | `bash-a8309e15e4594dca` |
| FiveK DNG其余3500张（合计覆盖全5000张源图） | `bash-f669c2c8e2e74800` |
| PPR10K source.zip（12.08GB） | 子代理任务 `bash-bbcbb082e0bb4ee2`，已因Drive配额失败exit1 |
| PPR10K masks_360p.zip（36.9MB） | `bash-375054ea153c4761`，失败exit1：无法取公开下载链接；此前range续传也被拒绝，保留部分文件，不计为下载完成 |
| CRHD source | `bash-480d1a08b4ba4720` |
| CRHD target | `bash-12cd00ee7d004afe` |
| v2训练对生成 | `bash-4e988e71b6304f0a` |
| v2质感磨皮→中性灰训练 | `bash-379d9d89a0124e76` |

任务 ID 表示 DSH 托管作业，不表示下载或训练已完成。以任务实际输出和退出码为准。CRHD 的预分配 zip 大小不能作为已下载字节数。

## 验证

```bash
python3 -m pytest tests/test_sdk.py tests/test_training_contracts.py \
  tests/test_pair_generation_contracts.py -q
```

最近整合验证：62项通过（包含导出合同的15项测试；真实训练权重尚未完成导出验证）。这是代码合同、数据读写、指标和核心张量路径的回归证据，不替代图像质量、泛化和原厂 UI 对照。新训练完成后另行生成逐图验证记录、视觉对照、导出 ONNX 并核对 PyTorch/ORT 数值，再考虑 PixelMaster 产品接入。
