# 下一批功能：肤色统一、身体磨皮／中性灰、去红血丝、法令纹

## 最新结果（2026-12-01凌晨，替代下方历史排队状态）

- **面部肤色统一110完成**：9486train/500val，40epoch＋ONNX导出。完整512²验证PSNR50.83／identity43.43，变化区MAE0.900/255／identity2.628，改善65.7%，整图MAE0.328/255。已查看16例，详见 [面部评审](evaluations/v7-face-skin-unify100-ffhq10k/REVIEW.md)。
- **去红血丝115完成本轮训练与保护验收**：5588train/399val，40epoch＋ONNX。变化区MAE1.175/255／identity2.851，改善58.79%。裸输出有少量额外变化；实际SDK用原allow零区及显式iris硬保护后，810862虹膜像素＋25686381allow零像素逐值保持源图，整图MAE0.0081/255，不重复乘非零soft mask。[眼部评审](evaluations/v8-eye-hxs100-ffhq3k/REVIEW.md)。
- **身体中性灰按用户要求改为RGB＋mask四通道，已完成**：原189train/40val分组不变，3080完整512 FP32再训40epoch，schema3导出、CPU六种数值探针maxabs5.96e-8和SDK实测均通过。完整PSNR57.32／identity52.04，MAE0.128/255，变化区改善55.9%；mask0的7029982像素精确保留。旧三通道裸输出MAE0.575/255且背景误改，保留作对照。新模型 [评审与调用](runs-v10-body-neutral100-rgb-mask4-3080/REVIEW.md)。
- **法令纹按用户新要求改为头部ROI＋内部去背景4通道**：原7k RGB pilot训练/导出与500完整图评估已完成，但有背景误调；刚接的full10k RGB训练`bash-e135c516260849b3`已停并保留检查点。父9986个有效目标不重算，`bash-17d98230b4c24876`裁input/target/mask同一个1.4倍头部框并统一INTER_AREA512，9986有效/14skip/0error。新MaskedFaceUNet在encoder前将mask0的RGB置零，输出通过原RGB旁路精确保留；6500train/500val沿用原pilot源图划分。新训练`bash-6e4f0d54e2d24b5e`40epoch已完成并退出0，选epoch26，完整500图MAE0.0555/255、变化区改善71.96%、82259885个mask0像素max0。真实输入见 [头部去背景预览](evaluations/flw-head-input-preview.png)。schema3导出及实际SDK验收`bash-bc7982481e824ea6`均退出0，SDK的150422个mask0像素在0..100各程度严格保留。已查看8例鼻翼/嘴角对照，详见 [法令纹头部评审](runs-v12-flw100-head-roi-mask4-5090/REVIEW.md)。
- **身体肤色统一仍未合格**：真实229张两阶段LUT教师目标已完成。原3ch189train/40val训练80ep近恒等；补入SKIN_FULL条件、editmask与global-color分支的5ch新模型100ep已完成，但effect仅改善19.1%、整图PSNR37.31低于identity42.32、MAE1.750/255高于identity1.195/255，虽然背景0exact仍判不合格。失败记录 [v10评审](runs-v10-body-tone-masked5-3080/REVIEW.md)。诊断指向mask内过度全局调色和原网络非局部LUT结构；每阶段60个LUT基系数＋12attention的真实latent工具已完成；229源/458stage全部重建LUT误差0，原target逐像素误差0，源189/40分组保留。新共享4ch系数预测器＋原生两阶段消费者训练`bash-0a15996641074ebe`已完成200epoch，但真实自回归effect9.086/255对identity9.962，仅8.8%，仍不合格；Gram诊断显示独立标准化coeff MSE与真实LUT颜色空间误差严重不等价，下一受控训练改用basis-aware损失。新增native302全皮肤条件对照20源/33局部完成，empty_condition0，旧SDK32条件均值0.0359→native302均值0.1536，target适配差均值0.528/255、最大24码；这是独立adapter监督版本，尚未生成新40验证GT，不覆盖旧teacher合同。下一步使用native302条件＋basis-aware损失，旧5ch/latent学生保持失败记录。第4通道已证SKIN_FULL，native2stages/8U截断/外shader1119degree*.01，无ZXH×2；不是101/139。
- **小面积露肤输入已扩充整理完成，保留未来使用**：旧body/full/native硬交集会漏手臂。新`prepare_exposed_skin_inputs.py`用native302为主、face24外轮廓填孔膨胀去整脸，full32仅QA；每源最多2个局部，按source identity分组，RGB保留原背景上下文。DSH`bash-1f9df047a9734622`成功：3022源→2956有局部的sourcegroups/5503输入，0error，输出`data/body-inputs-v11-exposed-crhd`。已查看12个input/mask，仍有黑方块匿名脸边界、局部放大等适配限制。用户明确已完成模型不再因未来素材重训，所以本批完成模型保持；未将5503局部自动加入训练。FFHQ初筛3470多为颈部，不报为独立手臂样本。
- **身体高低频HLSmooth已完成有限研发候选**：主host、CValues表、pyramid序及固定body-only路径已闭合，建立显式线性clamp/float32采样适配的原核工程参考。业务(100,高频默认30,低频默认40)→ET(1,.3,.2)。229参考目标、189train/40val，4ch身体mask＋编码器去背景，3080训练40epoch，按effect选epoch38；完整40图effect0.8486/255对identity1.4672改善42.17%，MAE0.0922/255、PSNR61.407对identity61.261，7029982mask0像素max0。DSH`bash-8e454a84586b45fb`退出0；独立CPU SDK实测`bash-eaaaf0f3197249ae`0..100零区精确，已查看8例。见 [HLSmooth评审](runs-v13-body-hlsmooth-mask4-3080/REVIEW.md)。这是512固定原核工程参考蒸馏，不把原纹理格式/采样/蒙版未知说成GUI逐像素复刻。

本轮teacher/分组/导出/新SDK/遮背景/原核参考/真实latent闭合工具整合656tests通过（含实际小模型CPU ONNX数值探针）；新LUT学生训练代码尚待其独立测试，不混报。旧3项模型清单保持独立，不覆盖为本批完成。已完成候选的调用入口见 [FEATURE_MODELS.md](FEATURE_MODELS.md)。全部长任务仍DSH托管。

## PPR10K未来素材约定

用户已经把RAW分卷、A/B/C专家XMP和蒙版下载至Downloads。已只读登记，详见 [FUTURE_TRAINING.md](data/ppr10k/FUTURE_TRAINING.md)。用户随后明确：已完成模型不再因PPR10K重训或替换；未来可将专家修后RGB交给图灵/PixCake生成其它任务目标。当前不启动PPR大批渲染、不把未配齐的B/C编号直接当训练对，当前法令纹和身体肤色统一队列保持。

## 首轮DSH执行（历史，以上方最新结果为准）

| 功能／任务 | 实际数据 | DSH作业与状态 |
|---|---|---|
| 面部肤色统一110 | 10000源图→9986有效、14skip、0error；9486train/500val | 生成`bash-672abaf4910f4d5d`退出0；5090训练40epoch `bash-11dd649b5b1a42c8`运行，第15轮PSNR47.90对identity41.24、effect1.037/255对2.634 |
| 身体中性灰145 | 放宽小面积露肤，从598候选裁source分组；229个经过独立skin交叉检查的target；189train/40val | 生成`bash-d350998afce64b6a`退出0；3080 pilot80epoch+导出 `bash-0bcdf6dcbb8b4cb7`已退出0。最佳cropPSNR51.49对identity50.00；完整图/外degree验收仍待 |
| 双眼输入整理 | 3000 FFHQ源，2994 sourcegroups，5987单眼256局部；errors0 | `bash-2a7511149eb848e5`退出0 |
| 去红血丝115 | 100眼smoke：72有变化、28identity；虹膜/眼polygon外max变化0；已查看12例 | 全量5987目标生成`bash-195fecda35ea4ffb`进行；3080训练队列`bash-2f2010f8e2e14a4c`等待body完成+eye生成锁 |
| 去法令纹113 | 100源smoke→99有效、1skip、0error，已查看12例，原网络主要在鼻唇沟局部产生变化 | 一万源目标`bash-99357249a5824654`进行；5090训练队列`bash-1ad44c9a605745e8`等待face训练+生成 |
| 身体肤色统一native | 已证不是101，原生4ch+两阶段12LUT；正在闭合SKIN_FULL mask/通道并实现 | 未开始目标生成，不冒充已经训练 |
| 身体高低频磨皮ET | 原shader1068已提取反汇编，body成品外层普通lerp，完整多pass滤波核仍缺 | 没有伪造神经网络teacher或拿Face135替代 |

所有长任务均DSH managed background，无nohup/后台shell脱管。当前第8批代码合同整合287tests通过。眼与多个crop按source_group_id划分，已新增group-split合同哈希与导出防泄漏检查。Body中性灰本轮工程mask明确独立native skin交叉拒绝衣物，但navels暂为显式零mask，肚脐特定质量不在pilot范围。


本轮直接用户请求：训练面部肤色统一、身体肤色统一；确认并训练对应身体磨皮／中性灰能力；追加眼睛去红血丝。继续沿用程度100目标、程度由模型外处理，但必须逐功能核对原厂映射，不能把面部135/145合同推广到所有网络。

## 已确认与尚缺的内容

| 功能 | 已取得静态证据 | 教师还缺什么 |
|---|---|---|
| 面部肤色统一 | SkinUnifyFace selector110，GUID83c254…；独立BaseFace路径，最终DrawMaskBlend | 指定DrawMaskBlend真实shader、mask/区域/模型输出解释；不能假定LinearLight |
| 身体肤色统一 | 独立SkinUnifyBody workflow→SDK_BodySkinUnify.Run；模型4通道→12条17³ RGB LUT＋空间注意力 | 第4通道、reference脸色、LUT排列/插值/注意力、原mask和程度合成；body_color101不能冒充此功能 |
| 身体中性灰 | 业务zxh_body→ZXH_Body→SDK145；与face同GUID；body业务参数×2、LinearLight、额外肚脐保护 | 原BodyMask/FullMask/肚脐producer的完整采样；可记录为工程区域适配，不冒称原GUI端到端 |
| 身体高低频磨皮 | UI总强度269／高频271／低频272→HLSmooth_Body→HLSmoothWrapInstance.RenderAsync | ET引擎滤波数学／参数；没有已证独立Body Textured135，不按名字直接创建“身体135模型” |
| 眼睛去红血丝 | 左右242/243→eye_hxs_l/r→Eyes_Hxs；SDK115 GUIDf33755…，每眼独立ROI／推理 | 单眼crop实际参数、眼白／虹膜保护mask和Wrinkle_LinearBlend shader输出解释；与ET EyeEnhance、眼白美白不同 |

三个独立静态分析任务将持久化到 `_re/tl/investigation/mapping/skin_tone_contract_findings.md`、`body_skin_contract_findings.md`、`eye_hxs_contract_findings.md`。任务未交付前不把正在追踪的算式写成已证。

## 现有数据覆盖（已实际执行）

- FFHQ70k均下载并通过官方MD5；可作面部／眼部输入，不含独立人工统一肤色／去血丝target，目标由恢复教师生成。
- FFHQ官方metadata的`image.face_landmarks`是aligned1024坐标的68点，可用于工程眼区候选；原图灵实际眼ROI来自106点且坐标不同，不能将68点编号假说成原厂。
- CRHD源图3022张已完整校验。全量候选覆盖审查得到 **393张**：body matting置信>.8面积≥1.5%且≥1500审查像素；0读取/推理错误。详情 [coverage.json](evaluations/body-skin-source-audit-all/coverage.json)。这里只筛身体皮肤输入候选，不借用CRHD服装GT当皮肤标签。
- 已查看512抽样的 [候选图](evaluations/body-skin-source-audit512/candidate_contact.jpg)：包含手臂、手、腿、腹部；有衣领等蒙版误报，所以训练前仍需保护区域/效果验收。
- 用户明确小面积手臂/腿/手/颈部裸露也可，取消最初1.5%面积门槛，按≥128审查像素得到598候选。先用scene mask定位原图局部，再用native skin302与body/full交叉拒绝衣服，最终229个target。与旧393严格筛选不同，以上表中实际训练数据为准，不冒称上万独立身体照片。后续多个patch必须按源图ID分组，不能同源patch分到两边。

## 程度与身体特殊情况

Face最终程度若是外层lerp，学生可学degree100端点E，滑杆`S+(E-S)*degree/100`。Body ZXH已证`a(d)=saturate(2*m*d/100)`，如果E100已包含`a100=saturate(2*m)`，正确复用需：

```text
out(d) = S + (E100-S) * a(d)/a100   # a100=0时返回S
```

这只是从已证shader权重代数推导，要求同一mask与源图。标准`lerp(S,E100,d/100)`不能完整复现Body软mask提前饱和，不应悄悄当作等价。也可以让学生学未乘mask的满修正层，再在网络外使用原mask/degree。

## 执行

1. 完成各功能真实模型与合成合同。
2. 新增隔离的teacher功能模块与版本manifest，不改变前批模型的冻结teacher身份，不覆盖已完成数据。
3. 用代表性真实图验证原图／teacher100、保护虹膜/嘴唇/衣物/背景；无错误目标才写资格。
4. DSH后台生成目标，两卡分工训练；按源图ID固定互斥split，degree不进网络。
5. 留出评估／截图、ONNX导出数值检查、接口degree0恒等与缓存，再列为研发候选。

已有三项模型和下载状态见 [STUDENT_MODELS.md](STUDENT_MODELS.md) 与 [EXECUTION_STATUS.md](EXECUTION_STATUS.md)。下一批任务不抹掉前批已完成训练，也不把产品Qt接线说成完成。
