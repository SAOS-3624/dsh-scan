# tools/ —— 台架与工具清单

这个目录只放「不装 APK 也能验证」的东西：PC 上重放真机录制、合成场景回归、离线 numpy 台架。
源码在 `src/`，构建在根目录 `build.sh`；这里**不碰手机、不打包**（唯一的例外是 `install.sh`，见下）。

## 最常用三条命令

```bash
bash tools/regress.sh                          # 全量回归表：五道门 + pivot + 台架 + 真实录制（缺项标 skip）
bash tools/replay/replay.sh <录制目录>          # 重放一段真机录制：保真校验 / 平面 RMS / ppm 图
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.FuseOnly <录制目录>   # 只用录制位姿融合、跳过 ICP，量"板厚是不是漂移"
```

> 第三条依赖 `replay.sh` 先编过一遍（class 落在 `.tmp/replay/out`），因为两者共用同一份 class。
> `-Dfile.encoding=UTF-8` 别省：Windows 控制台默认 GBK，省了就是满屏乱码。

## 清单

| 文件 | 解决什么问题 | 怎么用 | 依赖 | 状态 |
|---|---|---|---|---|
| `regress.sh` | **唯一入口**：一条命令跑全部门（五道门 g24/g60/still/rescan/rceil、pivot 绕轴、台架 t1/t4/t6、真实录制 shelf2），出对齐表格；`--baseline save/cmp` 存/比基线 | `bash tools/regress.sh [--baseline save\|cmp] [--only gates\|pivot\|bench\|replay]` | JDK 17、`android.jar`（`ANDROID_SDK`，默认 `D:/Android/android-sdk`）、`src/`、可选的 `.tmp/bench/Bench.java`、`.tmp/rec/shelf2` | 在用（正式结论只认它） |
| `regress.baseline` | 基线数值快照（key→值串），供 `--baseline cmp` 算 Δ | 由 `--baseline save` 生成，别手改 | — | 在用（数据） |
| `replay/replay.sh` | 真机录制的 PC 重放台架：① 用 `inv+hint` 重跑 `Stitch.push` 和 App 当时位姿逐帧对拍（保真）；② 平面 RMS / 轨迹抖动 / 点云 ppm | `bash tools/replay/replay.sh <录制目录> [--no-hint] [--oracle]` | JDK、`android.jar`、编译清单见脚本内 `SOURCES`（**必须含 `GyroTrust.java` + `GyroPrior.java`**） | 在用 |
| `replay/Replay.java` | 上面那个脚本的主体（保真校验 + 质量评估 + `Replay` 的 ppm 落盘） | 由 `replay.sh` 调；`--no-hint` 去陀螺先验、`--oracle` 用录制位姿的旋转当先验 | 依附 `src/` 的 Stitch/Tsdf/Tracker 等 | 在用 |
| `replay/FuseOnly.java` | **跳过 ICP**，直接用录制里的 `out` 位姿融合成 TSDF 再量面厚 —— 把「板厚是漂移 / 是噪声 / 是融合」三件事拆开。**"板厚是漂移"这个结论就是它给的** | `java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.FuseOnly <录制目录> [--minw N]` | 和 `Replay` 同一份 class（`replay.sh` 已编） | 在用（关键判据） |
| `replay/MapDiff.java` | **两张地图快照的体素级差分**：A=回扫前（标记点）、B=回扫后/最终。直接回答"回去再扫一遍之后，原来那些体素被抹掉/削权/拖走了多少"，**不依赖重放保真**（快照是手机地图的原样拷贝） | `java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.MapDiff <A.bin> <B.bin>` | 和 `Replay` 同一份 class（`replay.sh` 已编） | 在用（v0.11.2 新增） |
| `replay/Rec.java` | 录制读取的**唯一入口**：有 `inv.f32` 就必须读它（u16 量化会让重放偏离手机）；`hint` 为 `"-"` ⇒ **null**（= 手机当时没有先验），不是单位矩阵 | 被 Replay/FuseOnly/Solve6/Calib 共用 | 纯 JDK | 在用（v0.11.2 新增） |
| `gyro_vs_image.py` | **量"陀螺到底喂给 ICP 多少转动"**：① 从 `frames.csv` 反解 `P = R_out[k-1]ᵀ·R_hint[k]`（手机侧，与 ICP 解得对不对无关）；② 读 `Refilter --gyroaudit` 的 CSV（离线侧，走 App 同一份 `GyroStill` 判据）；两边都和**图像帧间 6DoF**的 yaw 做相关 | `python tools/gyro_vs_image.py .tmp/rec/<名字> [--audit a.csv,b.csv]` | numpy；离线 CSV 要先跑 `Refilter --gyrobias 1 --gyroaudit x.csv` | 在用（v0.11.10 新增，任务 B） |
| `gray_sheet.py` | 把录制里的 `gray.u8`（相机每帧灰度）拼成联系表 —— 用来排除"那几帧其实是黑屏/挡住镜头/对着白墙" | `python tools/gray_sheet.py .tmp/rec/<名字> [--frames 0,5,9]` | numpy + matplotlib（`D:/asr-local/.venv`） | 在用（v0.11.2 新增） |
| `replay/Calib.java` | 用深度图自己对齐估真实转角，再和陀螺分量回归 —— 判「陀螺方向/尺度错没错」，不依赖 ICP 避免循环论证；带 `--solve6` 转发入口 | `java -cp .tmp/B/out com.dsh.scan.Calib <录制目录>` | 纯 JDK（不碰安卓类） | 在用 |
| `replay/Solve6.java` | 6 自由度（R+t）逐帧联合分解 + 三张归因扫描表（时间窗 Δ / 尺度 k / 旋转来源），区分「方向错、尺度错、时间窗错、缺平移」 | `bash tools/replay/solve6.sh <录制目录> [--no-pivot] [--fast]` | 纯 JDK | 在用 |
| `replay/solve6.sh` | 上面那个的编译+启动壳（编到 `.tmp/B/out`，不需要 `android.jar`） | 同上 | JDK | 在用 |
| `offline_map.py` | 离线台架第一版：ICP + 体素累积的 numpy 复刻（`--test icp/orbit/real`），几秒一轮、有真值 | `python tools/offline_map.py --test orbit --frames 120 --deg 3` | numpy | 在用，但**主要作为库**：`offline_tsdf.py` / `replay_dump.py` import 它的 `unproject/look_at/render_scene`；命令行三项测试已被 `offline_tsdf.py` 覆盖 |
| `offline_tsdf.py` | 真·拼接的 numpy 台架：TSDF 加权融合 + 帧到图跟踪 + 尺度锚定（回答"边缘为什么对不上"） | `python tools/offline_tsdf.py --test render\|orbit\|real [...]` | numpy | 在用 |
| `replay_dump.py` | 把手机 dump 的 `<stamp>_inv.f32` 原样回放，出三个对着真机症状的数字（同体素深度差 / 壳厚 / 帧间漂移） | `python tools/replay_dump.py --dump-dir .tmp/p4 [--limit 8]` | numpy（复用 `offline_tsdf`） | 在用 |
| `ref_depth.py` | P0 对拍：拿手机存的网络输入 `_in.png` 在 PC 用同一份 onnx 重算，逐像素比逆深度 | `python tools/ref_depth.py --dump .tmp/pull/<时间戳>` | numpy + onnxruntime + 模型 | 在用（一次性验收工具） |
| `filter_ab.py` | 在 PC 上复现「去闪」引导滤波，扫 `r/eps` 看它平滑了什么、保住了什么 | `python tools/filter_ab.py --dump <dir> --r 4 --eps 1e-3` | numpy + **cv2**（本机未装） | 在用（历史结论已出，重跑需装 cv2） |
| `make-icon.py` | 画启动图标（纯 zlib 手写 PNG，不依赖 Pillow） | `build.sh` 在 `res/mipmap-xxhdpi/ic_launcher.*` 缺失时自动调 | 无（stdlib） | 在用（构建期） |
| `fetch-deps.sh` | 幂等拉齐三方件：ORT AAR → `libs/onnxruntime.jar` + `prebuilt/arm64-v8a/*.so`，拷 `assets/zipdepth_fp32.onnx` | `bash tools/fetch-deps.sh`（可 `MODEL_SRC=` 指定模型） | curl、unzip、网络 | 在用（构建期） |
| `install.sh` | 把 APK 推到手机并装（含华为"继续安装/纯净模式"两道弹窗的点击与收尾） | `bash tools/install.sh [apk]`，`FORCE=1` 强制覆盖 | **adb + 真机** | 保留，**本目录唯一碰手机的东西**；台架验证不需要它 |

## 已删除 / 已并入

| 项 | 处理 | 依据 |
|---|---|---|
| `tools/__pycache__/`（`offline_map`、`offline_tsdf`、`replay_dump` 三个 `.pyc`） | **已删除** | 只是 import 产生的字节码，不是脚本；留在 `tools/` 里会让人误以为有第四个模块。删掉后 Python 会按需重建。 |
| `offline_map.py --test icp/orbit/real`（命令行三项） | **未删，标注为「已被 `offline_tsdf.py` 覆盖」** | 它被两个脚本 `import`，删文件会连带打断 `offline_tsdf.py`/`replay_dump.py`；而三项测试在 `offline_tsdf.py` 里有同构版本（render/orbit/real）。保留文件、在清单里说明，比拆开一个 542 行的模块更安全。 |
| `tools/build.sh`、`tools/check-all.sh` | **不存在**（盘点确认） | 构建脚本就在根目录 `build.sh`，没有 `tools/` 版本；历史上也没建过。不新建"看起来该有"的空壳。 |

> 本次没有出现「明显重复且无人引用」的脚本可删：每个 `.sh` 都有文档或别的脚本引用
> （`grep -rn '<名>' --include=*.md --include=*.sh .` 逐个查过）。宁可标"历史"，也不静默消失。

## 静默失败纪律（踩过的坑）

`javac ... 2>&1 | grep -v 警告 || true` 这种写法**必须禁止**：管道的退出码是 `grep` 的，
编译失败照样返回 0，脚本继续拿 `.tmp/*/out` 里的**旧 class** 跑，于是"改了代码没反应"被误判成"改动无效"。

现在 `replay.sh` / `solve6.sh` / `regress.sh` 统一为：

1. 编译前 `rm -rf` 目标目录 —— 物理上不留旧 class；
2. `javac > 日志 2>&1`，用 `if ! javac` 判退出码，失败打印日志前 40 行并 `exit 1`；
3. 编译清单先逐个 `[ -f ]` 检查，缺文件直接报路径（不是让 javac 报一堆 `找不到符号`）；
4. `regress.sh` 另判 `replay.sh` 的退出码，非 0 整项 `skip`；
5. 表格判定里「有门槛但值为空」= `FAIL 缺值`，不再跳过当 ✓（防假绿）。

`install.sh` 里的 `2>/dev/null` 全部是 adb / uiautomator 的**探测**（dump 不到按钮就返回空），
不经过任何编译，属于有意为之；这台机器上不跑它（纪律：不 adb、不碰手机）。

## 录制目录格式（`replay*` 的输入）

App 的「录制」按钮产生 `dump/rec-<时间戳>/`。**v0.11.2（recFormat=2）起**：

- `meta.txt`：`w / h / f / cx / cy / invScale`（**cx/cy 是手机实际用的 (n-1)/2**）+
  `versionCode / s0 / p50AtStart / netN / provider / filterSmooth / 各 dsh.* 开关 / pinStrideNow`
- `frames.csv`：前 15 列不变（`k,tNs,f,hint[16],out[16],tag,inlier,corrMm,corrDeg,s,kf,stride,msPush,weak,cond`），
  之后新增：`fused,wFrame,sameView,carve,hold,forced,reloc,usedGyro,sJump,skipWhy,cov,resid,gated,kfSpread,blocks,`
  `voxNew,voxRef,voxHeld,voxConf,voxCarve,voxCarveEst,estN,estMoveSumMm,estMoveMaxMm`
  —— 决策本身 + **这一帧对地图做了什么**（新建/跨帧精化/被冻住/矛盾/被削/已建立表面被拖动多少毫米）
- `inv.f32`：逐帧 `n²` 个小端 **float32 原样**（重放优先读它）
- `inv.u16`：同一份的 uint16 量化版（只为兼容老工具）
- `gray.u8`：逐帧 `n²` 个灰度（相机这一帧到底看见了什么）
- `marks.csv` + `map-kNNNN-<标签>.bin`：「标记」按钮与「停录」各存一张**整图体素快照**
  （`DSHMAP1` 格式，大端；`MapDiff` 读它）
- `imu.csv`：原始陀螺/加速度计

**老录制（recFormat<2）只有 `inv.u16`，重放和手机不是同一条轨迹**（实测 shelf2：首次分叉第 2 帧、
最大位置差 350 mm）。所以任何"重放出来的结论"都必须先看保真数字；要看手机的**真实地图**，
用 `map-*.bin` 快照。`.tmp/rec/shelf2` 是旧格式的回归基准；`.tmp/rec/smoke` / `smoke2` 是 v0.11.2 的冒烟录制。
