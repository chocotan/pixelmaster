# v45：当前源码错误链修复交付

v45把 `bb743cab` 的错误链保留修复交付为独立Linux与Debian13包。此前v44包不含此修复；新包的原数值图、参数、29控件和ABI保持一致，卧蚕/皮肤清晰度组件仍未生产启用。

## 实际行为

原请求失败后，如果重启或replay也失败，现在保留第一次health/render错误，并把恢复失败作为上下文。例如原预览Deadline不再被单独的“restart replay”覆盖。没有上调期限、增加重试次数或更改原生命周期。它改善故障诊断，不表示此前未定位的初始化超时根因已经消除。

实际构建源码为 `84a339090bee7f38941417f7e1fc182b2bc3bd60`，包含 `bb743cab` 和独立原核组件。Linux的482份Qt/Rust源码、Debian的523份生产/构建源码逐文件留证；后续仅文档提交另做blob比对，不更改包的原构建身份。

## 交付文件

| 产物 | 目录/文件 | SHA-256 |
| --- | --- | --- |
| Linux三后端tar | `build/pixelmaster-qt-release-client-errors-v45-final/pixelmaster-qt-linux-x86_64.tar.gz` | `d5d90e2292f06bef96f82b5ddb7208871360068c47494e0341218d6d8fb6c6ad` |
| Linux主机构建deb | 同目录 `pixelmaster_0.1.0_amd64.deb` | `0869fcb5ec589fe6ba4c721f2cf5fbb3e369a36c20af012a44bdf86fef058d2f` |
| Debian13 CPU deb | `build/debian-native/v45-trixie-client-errors-final/release/pixelmaster_0.1.0_amd64.deb` | `536eb46a030a2d07170a3af9a93a93482b282aa0d258b1dcfe6b242ece5e4bdd` |
| Debian13 CPU tar | 同目录 `pixelmaster-qt-linux-x86_64.tar.gz` | `aca730b8bb23466ec07ec05be2fb570f29555131a6ad2bc08aaf4aeda4683cf9` |
| 原LibRaw依赖包 | 同目录 `libraw25_0.22.2-1pm1_amd64.deb` | `8c91ab4ed45cc385a508846691bfc7e789ed08a221cd809b2975770d4f1e242e` |

Linux主机构建实际要求GLIBC2.43，本地deb仍明确为 `LOCAL_NOT_DEBIAN_QUALIFIED`。Debian13请使用单独目标环境构建的CPU包和对应LibRaw，不混用Linux主机deb。

Debian交付目录的八份原验收文件与实际构建位置 `newbuild/debian-native/v45-trixie-client-errors-final/release/` 逐字节相同；升级说明作为第九份附加文件单独留证，不改原八份SHA或176项证据索引。

## 已验证的路径

Linux engine、AI/native-capi和Qt均重新编译，三后端各6项Qt检查，共18/18通过。同一私有分析缓存下，旧/新neutral、signed冷暖/色调和reset的完整4688×7028 JPEG逐字节一致，预览PNG也一致；实际进程加载库路径/哈希已核对。

staging、实际tar解包和实际deb解包均完成96×64 JPEG导出、PNG截图、engine/AI/ORT加载、sealed worker来源与错误PNG扩展名退出3/无输出文件检查。三份运行目录的27个普通文件和2个内部链接一致，未夹带私有模型、密钥或构建目录。

Debian13干净apt安装、自然LibRaw依赖、apt-get check、库/ORT/worker来源、ABI16296和29控件、AOT33接受/32拒绝、安装后QEMU Penryn worker/RPC通过。实际4CPU quota、HL4、Rayon4且原期限不变，导出如下：

| 完整4688×7028 RAW | 时间 | Portraiture准备次数 |
| --- | ---: | ---: |
| Neutral | 25.52秒 | 0 |
| Portraiture85 | 32.64秒 | 1 |
| Temperature−55 / Tint+35 | 25.01秒 | 0 |
| Neutral重复 | 24.86秒 | 0 |

重复neutral decoded RGB一致，组合控制实际改变像素；真实client tile plan是1024²、35块。production release worker的health与render两条原错误保留检查均通过。已有完整debug worker协议检查也通过，包括注入自动重启和sidecar replay。

## 已安装v44的更新

产品包版本当前仍为0.1.0。为明确替换已经安装的同版本文件，应先保存项目并关闭该应用，再在Debian目标交付目录运行：

```sh
sudo apt-get install ./libraw25_0.22.2-1pm1_amd64.deb
sudo apt-get install --reinstall ./pixelmaster_0.1.0_amd64.deb
```

这一路径已经实际测试：先安装旧v44，再同版本重装新v45，两次apt均退出0，dpkg版本保持0.1.0，已安装engine/AI/Qt/CPU worker的SHA从旧值变为新v45值。随后apt-get check、dpkg -V、Qt JPEG/PNG、loader/ORT/sealed worker通过，LibRaw自然依赖没有覆盖或伪造。

原release的 `INSTALL-DEBIAN.txt` 保留用于新安装，附加 `UPGRADE-SAME-VERSION.txt` 与单独升级报告记录同版本更新；不改写已封存的首次资格报告。

## 范围与证据

参数17、render18、AOT33、C ABI16296、控件29保持原样。61项生产AOT输入、旧发布物和原窗口保持不变。未重生成同一Halide图，没有开启48小时长跑。使用同一已签CUDA worker的v44实际610秒记录继续仅证明原600秒标准；本次不新增多日稳定声明。

- Linux：`build/evidence/v45-linux-package/newreport.json`、`source-runtime-matrix.json`、`final-independent-audit.json`。
- Debian：`build/evidence/debian-qualification/v45-client-errors-final/qualification-summary.json`。
- 升级：该证据目录下 `upgrade-from-v44/upgrade-report.json` 和独立SHA索引。
- 原核组件：`pixcake-silkworm-port.md`、`pixcake-skin-sharpness-port.md`。
- 剩余原美颜工作：`remaining-beauty-work.md`。

没有据此认证原卧蚕/清晰度完整输入、原Windows整产品动态等价、AMD实机、物理旧CPU或完整AI组合。此前被审查拒绝的恢复项继续停止，未绕过。
