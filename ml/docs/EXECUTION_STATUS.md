# 当前执行状态

更新依据：本次DSH作业退出结果和留出图像检查。并非所有数据或模型已完成。

## 当前结论：三项学生训练、验证与ONNX导出均已完成

最终研发候选见 [三模型身份清单](exports/student-models-strength100.json) 和 [STUDENT_MODELS.md](STUDENT_MODELS.md)：10k质感磨皮、10k面部中性灰、3080祛斑v6。三项均按degree100训练，程度留在外部混合；完成身份核验和200项代码合同回归。祛斑v6完整500图变化区误差2.515/255（identity4.814），改善47.75%；整图MAE0.157/255、背景0.0384/255。全图PSNR50.45低于identity53.42，额外小变化不能隐藏，详见 [祛斑验收](evaluations/v6-blemish100-effectcrop128-3080/REVIEW.md)。v5恒等失败baseline不推荐。指定PixelMaster例子已跑通教师/学生对照，脸部MAE0.069/255；不是原WindowsGUI逐像素或产品发布认证。

## 祛斑v5/v6过程记录（历史，不代表当前仍训练中）

用户明确继续使用现有FFHQ。64图是教师预检，不是训练量：62例有足够皮肤、59/62合成暗斑例局部误差至少降20%；已查看12例自然/合成对照并作限定研发资格，详见 [BLEMISH_TRAINING.md](BLEMISH_TRAINING.md)。正式这一轮用10,000张源图，生成图灵检测＋maskedLaMa程度100伪标签，500图验证。DSH生成`bash-8553fab8c56e4d1c`，5090训练→导出→自动验收队列`bash-9cce7d1b67e54e0b`。10,000张源图目标已生成完成（9,882有效、118skip、0error），普通5090 baseline训练中但effect误差仍几乎恒等，不按整体高PSNR判成功。另起DSH`bash-e43404b3e089400b`在原目标指定的GPU1 RTX3080做128crop变化点导向训练（prob.8/effect64/FP32，按effect_mae选优），第26epoch变化区MAE2.85/255对比identity4.94/255，仍待完整图与视觉验收。原图大面积不变不是学生学会祛斑的证据。

## 当前v4：程度100端点训练与验收

用户指定不训练程度，统一用程度100目标。推理先预测/clip满强度端点E，显示时`source+(E-source)*degree/100`；teacher区域mask已在E中，不能再乘一次。此处理覆盖Face0..100，不直接外推Body×2后饱和。

- **3080两项均完成**：质感磨皮、面部中性灰各40epoch，训练2660图/验证300图。DSH`bash-00480effbd824f8c`退出0，两份ONNX均19,616,960字节，256²/320×384的PyTorch/CPU ORT最大误差≤1.20e-7。
- 完整512²留出评估：质感PSNR55.38dB/identity46.47，MAE0.211/255；面部中性灰54.96dB/identity45.21，MAE0.222/255。训练日志为384crop，不能混同数值。完整报告与已审阅对照见 [v4评审](evaluations/v4-strength100/REVIEW.md)。0/25/50/75/100端点插值与shader合成公式最大差≤1.79e-7，degree0精确恒等。手工查看8例未见v2明显亮斑，但不是原GUI或全部生产场景认证。
- **5090一万源图中性灰已完成**：9889有效图（9389训练、500验证），40epoch；DSH`bash-2980890414294fd2`退出0并导出。500图完整512²评估PSNR56.83dB、identity45.13、MAE0.177/255。已查看前8例外观对照，原GUI/RAW/身体仍未认证；不同split不直接与300图模型作因果比较。
- **5090一万源图质感磨皮已完成**：DSH`bash-857a4a4fc7544bb6`退出0，40epoch，独立输出`runs-v4-strength100-10k-5090/textured`并导出；500完整512²评估PSNR57.64、identity46.45、MAE0.161/255，已查看前8例对照，不覆盖旧3k版本。

制品为满强度端点，不是raw控制图，商业权重和数据来源需独立复核。当前仅供SDK/PixelMaster研发评审，尚未替换PixelMaster生产路径。

## 重启恢复（2026-11-30晚间）

机器重启后DSH job表清空，进程检查确认旧训练/下载均不在运行。已落盘检查点、ONNX和CRC/MD5记录完好，完成的训练与FFHQ/CRHD没有重跑。

- **FiveK全部5000张DNG源图完成**。重启恢复最初4618/5000；含空格文件名URL编码已修复，旧执行器有界停止后，DSH`bash-6be315fe8925411e`对最后48缺失/partial补下载，48/48成功、failure0、退出0。检查TIFF/DNG头与HTTP精确长度后提交，结果见 [recovery_status.json](data/fivek/recovery_status.json)。这是源DNG传输/结构完整性，不代表五位专家TIFF目标图也已下载或逐图RAW解码验收。
- PPR10K root DSH`bash-ca67e49f450e40f0`对官方Drive source/masks完成三次有限低频重试后退出1，最终仍配额限制。`source_reboot_recovery_status.json`与`masks_reboot_recovery_status.json`均failed，没有完整源图/蒙版，不报下载运行中。
- 祛斑示例原脚本误用不存在`session_loaded`导致失败；新增只读session_loaded属性、测试断言，持久脚本 [render_blemish_example.py](tools/render_blemish_example.py)重新成功，作业`bash-d01fd6e462624c65`退出0。

## 下载

- CRHD source 已下载、ZIP CRC通过并解压：3,022张图片；8,750,116,603字节；SHA256 `0cbe8ac5b11ab3341283bc71e1b9b2c3bb1de79ec089da8825092ee474c81627`。结果在 [source_verified_manifest.json](data/crhd3k/source_verified_manifest.json)，目录 `data/crhd3k/source_verified`。验证/解压DSH任务 `bash-d3ab61052baa4b37` 成功退出0。
- FiveK5000张官方DNG源图已全部完成。历史任务因TLS故障、重启和文件名空格编码中断，恢复只补缺失，最终DSH`bash-6be315fe8925411e`退出0；源列表无缺号。未下载五位专家的全量TIFF目标。
- **FFHQ全部70,000张完成且官方文件MD5/字节大小校验通过**。DSH续传任务`bash-ab950d983b8548e7`成功退出0：校验复用48,741张，新增21,259张；第一轮网络故障1,853张在第二轮全部补齐，最终failure0、status=verified-complete。官方metadata MD5也核验。结果见 [resume_status.json](data/ffhq/google-drive/resume_status.json)，脚本 [resume_ffhq_drive.py](tools/resume_ffhq_drive.py)。旧HF图通过硬链接复用，不重复计算目录。
- CRHD target已下载、CRC通过并解压：3,022张；9,717,693,985字节；SHA256 `9f3f42165a6b70f16ee5fcc1164d5108cd587e85defdcc8e8618db92a1a222e8`。[target_verified_manifest.json](data/crhd3k/target_verified_manifest.json)记录源/目标唯一stem均3022，交集3022，无缺失；CRC/解压作业`bash-d026af67b8ab4418`成功退出0。完整源/目标可供后续衣物去皱训练，不能把这个数据集称为专用皮肤祛斑数据。
- PPR10K source.zip因Drive配额失败；mask两次root作业分别因Range拒绝、无法获取公开链接失败。详情见 [download_manifest.json](data/ppr10k/download_manifest.json)。Faces-HQ尚无已取得的训练图像，不称已完成。

## v2质量失败与v3修正重训

最新已恢复 [Tensor边界]( _re/tl/investigation/mapping/texture_tensor_boundary_findings.md)：指定Sentis调用传全零100B TextureTransform，输入不交换RGB或额外normalization，三通道输出RGBscale1/bias0，A scale0/bias1；原始converter DXBC证实无额外gain/曲线/gamma数学。实际texture graphicsFormat/sRGB硬件行为、原ROI和mask producer仍未知。对明确的opaque RGB数值适配，raw输出进入LinearLight有静态逻辑依据。

据此，SDK Textured135和ZXHFace145默认改为`linear_light_opaque_candidate`，不使用gain15/20或chroma抑制。v3生成/训练使用全新目录 `data/pairs-v3-linear-light`、`runs-v3-linear-light`，初始3000张源图；DSH生成任务`bash-9c648b86ec324cb0`，等待生成并核对签名后顺序训练与导出的DSH任务`bash-6f79b263078241b2`。仅GPU1。属于恢复公式基础上的工程图像/ROI/mask适配蒸馏；待训练完成另做留出质量评估，不叫原软件逐像素复刻。

以下v2记录保持不覆盖：

新版质感磨皮完成40epoch，固定300张验证图上的PSNR39.83dB（同口径identity28.14）。ONNX导出成功，制品 [textured-v2.onnx](exports/textured-v2.onnx) 19,616,960字节；PyTorch/CPU ORT数值检查通过。

**但实际查看 [textured_v2_heldout.jpg](build/diagnostics/textured_v2_heldout.jpg) 后发现：教师目标含明显亮斑，学生也学到了亮斑。高PSNR只证明拟合该目标，不证明真实磨皮质量或原软件等价。这个导出文件是诊断制品，不可作为已合格功能接入PixelMaster。**

DSH训练队列 `bash-379d9d89a0124e76` 已取消，停止于中性灰15epoch左右。保留 `runs-v2/` 与 `data/pairs-v2/`，不删除、不覆盖，后续教师修正必须新建版本数据和训练目录。训练指标修复正确与教师合成语义正确是不同层面的结论。

`texture-contract` 子代理已从真实Unity class48资源提取Face644和Body878的DXBC。已报告Face opaqueRGB子集为 `LL=clamp(S+2R-1,0,1)`，之后 `lerp(S,LL,saturate(FaceMask.r*FullMask.r*FaceStrength))`，`FaceStrength=param.value*0.01`；Body额外乘`1-NavelsMask.r`。此前gain15/20与chroma抑制不是原厂合同，v2不可恢复训练。独立辅助实现 [blend.py](turing_sdk/blend.py) 已通过9项literal分支/饱和次序/零强度及SDK候选模式接线检查；SDK `Params(blend_mode='linear_light_opaque_candidate')` 可显式选用，此前候选验证阶段默认仍为`legacy_diagnostic`；当前v3已按新增Tensor边界证据显式替换（见本节开头）。[候选对照](build/diagnostics/linear_light_candidate.jpg)在8张旧留出图上明显减弱亮斑，平均改变量0.30–0.55/255，相比旧目标2.8–5.3/255。候选仍使用SDK区域mask适配；等待模型功能到shader绑定和输入纹理转换边界报告，不能据此宣布完整原厂一致。最终证据写入 `_re/tl/investigation/mapping/texture_contract_findings.md`。在合成语义与代表性照片质量通过前，不继续扩大伪标签。

## LaMa已恢复的部分

[传参恢复报告](_re/tl/investigation/mapping/lama_recovery_findings.md) 证明：洞内C0/C1/C2清零，image/mask各乘1/255，按C0/C1/C2/M拼NCHW；输出直接颜色。核心行为已修正，合成暗斑测试8例中7例误差降低至少20%，但仍有漏检，不足以资格化所有真实斑痘。

## 代码回归

200项代码/数据/指标/导出/候选shader、稀疏祛斑损失和学生端点接口合同测试通过，真实CPU接口单张512²实测见 [sdk_smoke.json](evaluations/v4-strength100/sdk_smoke.json)。已完成制品和程度缓存API见 [STUDENT_MODELS.md](STUDENT_MODELS.md)。这些测试不替代教师视觉质量认证。产品宿主已新增独立研发Rust执行器和单图CLI示例，但不改Qt/CABI/analyzer生产美颜路径。[真实示例对照](evaluations/pixelmaster-example-strength100/RUST_REVIEW.md)中Rust与Python同CPU输出像素完全相同，degree0在无效ORT路径下仍精确恒等且session未加载。实际推理发现并修复了Value分配早于显式dylib初始化的错误；修复后9项Rust CPUfixture通过。新模块尚未注册到默认产品服务，不宣称完整Qt接入。
