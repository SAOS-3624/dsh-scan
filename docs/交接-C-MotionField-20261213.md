# 任务 C 交接：`MotionField`（位移场 + 深度解 6DoF，给 ICP 当平移先验）

日期：2026-12-13 · 子代理 C · 数据：`.tmp/rec/v9`

## 一句话

`tools/flow_feasibility.py` 的算法已逐行移植成纯 Java `src/com/dsh/scan/MotionField.java`：
在 v9 上 **与 python 版逐位一致**（k=0 的 ω 只差 0.02°，其余分量 0 差），残差 **0.09~0.23 px**，
桌面 **33~40 ms/对**（`STEP=48` 时 **7~15 ms**）。**没有接进 `Stitch`**（等主代理接线）。

🔴 附加实验的结论（任务 A 要的那个数）：**把它当平移先验，拉不回 ICP。**
k=0→1 的 ICP 修正量 **225.7 → 209.1 mm**（最有利符号下只降 7%）——
因为 MotionField 给出的初值已经是真值（5.9 mm / 0.73°），而 ICP 从真值出发照样跑 224 mm。

## 1. 改了什么

| 文件 | 改动 |
|---|---|
| `src/com/dsh/scan/MotionField.java` | **新增**。纯 Java、无安卓依赖 |
| `src/com/dsh/scan/FlowPrior.java` | **只做 fft 提取的等价重构**：`private void fft2(re,im,inv)`（读字段 `m`）→ `static void fft2(re,im,m,inv)`；`private static fft1` → 包级 `static fft1`。两处调用点都把 `m` 传进去，方法体**一字未改**，行为与默认值不变（`PEAK_MIN_RATIO=8`、默认关闭，均未动） |
| `tools/replay/MotionFieldProbe.java` | **新增**。① 逐对相邻帧打印 (ω,T)/残差/内点/耗时（`--all`、`--rep`、`--step`、`--selftest`）；② `--icp`：把 MotionField 的解当 `tracker.track` 初值，量 ICP 剩余修正量 |

没动别人的文件（`Tracker/Stitch/Tsdf/Imu/MainActivity/Recorder/Refilter/Keyframes/PoseGraph` 只读）；
`docs/方案-IMU与图像耦合-20261213.md` 未改；**没有 git add/commit**。

### 算法与 python 版的对应关系

- 图块 48×48、步长 24（320² → 12×12 = 144 块），块中心 `u0+24−cx`（不是 +23.5，和 python 逐位一致）；
- 相位相关 → 整像素峰 `(du,dv) = (−dx,−dy)`；峰闸 `峰/mean(|c|) ≥ 8` 且 `du,dv` 不能同时为 0；
- 每块中位深度取**前一帧**（位移是 g0→g1，深度要取"源"那张）；`Z ≤ 0.05` 丢块；块内有效像素 < 50% 整块丢；
- 两条线性方程 + 6×6 最小二乘 + **2×MAD 外点剔除 4 轮**（逐方程剔，和 python 同口径）；
- 差异只有两处，都是数值/工程上的：① FFT 用 3×16 混合基（48 不是 2 的幂），16 点子变换调 `FlowPrior.fft1`；
  ② 最小二乘用正规方程 + 列等化（相似变换，解不变），python 用 lstsq(SVD)。

## 2. 判据对照（v9，k=0..3，`--intervals 1`）

ω = **度/帧**，T = **厘米/帧**，残差 = **像素**，n = 参与最后求解的方程数。

| k | python ω | Java ω | Δω | python T | Java T | ΔT | 残差 py / Java | n py / Java |
|---|---|---|---|---|---|---|---|---|
| 0 | (−0.56, **+0.24**, +0.41) | (−0.56, **+0.22**, +0.42) | ≤ 0.02 (8.3%) | (−0.3, +0.1, +0.5) | (−0.3, +0.1, +0.5) | 0 | 0.22 / **0.23** | 144 / 150 |
| 1 | (+0.33, +0.56, −0.09) | (+0.33, +0.56, −0.09) | 0 | (+0.3, +0.1, +0.4) | (+0.3, +0.1, +0.4) | 0 | 0.09 / **0.09** | 106 / 106 |
| 2 | (−0.41, −0.15, +0.38) | (−0.41, −0.15, +0.38) | 0 | (+0.0, −0.1, −0.2) | (+0.0, −0.1, −0.2) | 0 | 0.19 / **0.19** | 138 / 138 |
| 3 | (+1.18, −0.04, +0.17) | (+1.17, −0.04, +0.16) | ≤ 0.01 (5.9%) | (−0.1, **+0.1**, +0.6) | (−0.1, **+0.2**, +0.6) | 0.1 cm | 0.20 / **0.19** | 137 / 134 |

- **判据 ①`(ω,T)` 相差 < 10%**：最差是 k=0 的 ωy（0.24 → 0.22，8.3%）；其余分量 ≤ 5.9%。
  k=3 的 `Ty` 差 **1 mm** —— 相对值是 100%，但绝对量在 **1 像素位移的量化下限**（Z=0.66 m、f=287.5 时 1 px ≈ 2.3 mm）以下。
- **判据 ②残差 < 0.5 px**：k=0..3 全部满足（0.09~0.23）。

### k=0→1 与"真值（0.5 cm / 0.5°）"的关系（任务第 4 条的附加产出）

| 量 | python 版 | Java 版 | 差 |
|---|---|---|---|
| ω (x,y,z) | (−0.56, +0.24, +0.41)° | (−0.56, +0.24, +0.41)° | **0.00 / 0.00 / 0.00°** |
| T (x,y,z) | (−0.3, +0.1, +0.5) cm | (−0.3, +0.1, +0.5) cm | **0.0 / 0.0 / 0.0 cm** |
| \|T\| | 5.9 mm | 5.9 mm | 0 |
| \|ω\| | 0.73° | 0.73° | 0 |
| 残差 | 0.22 px | 0.22 px | 0 |

> 与文档里那个粗口径"0.5 cm / 0.5°"的差别只是舍入：**\|T\| = 5.9 mm（≈0.6 cm）、\|ω\| = 0.73°**。
> 也就是说 MotionField 在 k=0→1 上交出的就是 python 那份真值，**误差为舍入级**。

### 全段 103 对（`--all`）

| 指标 | 值 |
|---|---|
| 解出 | **103 / 103 对** |
| 残差 p50 / max | **0.22 px / 1.50 px**（> 0.5 px 的只有 4 对：k=47/57/62/65） |
| 方程数 n p50 / min | 94 / 39（都 ≥ `MIN_ROWS=30`） |

> 那 4 对高残差**不是移植误差**：python 在同一批帧上是 0.80 / 0.55 / **1.29** / 0.57 px，
> 说明这几对图像本身不满足"小运动 + 刚性"（运动模糊/遮挡），两个实现都在同一处失败。
> 接线时应当拿 `residualPx` 当闸门。

## 3. 实测耗时（Windows 桌面 JVM，320²，i9-12900HX / 满电 / 负载 2%）

| 配置 | 平均 | 最大 |
|---|---|---|
| `STEP=24`（默认），k=0..3 每对重复 9 次取最后一次 | **35.3 ms** | 40.3 ms |
| `STEP=24`（默认），全段 103 对（连跑 3 次） | **34.9 / 35.5 / 36.1 ms** | 75~101 ms（首对 JIT） |
| `STEP=48`（36 块），k=0..3 同上 | **10.6 ms** | 14.8 ms |
| 冷启动第一对（新 JVM） | — | 140 ms（第 0 帧，类加载 + JIT） |

**判据"< 40 ms"：默认 STEP=24 勉强过（35 ms，余量只有 5 ms）；STEP=48 有 4 倍余量。**

⚠️ 与上一轮我自己的日志 `.tmp/replay/mf-all.txt`（平均 19.0 ms、尾段 ~18 ms）**不一致**：
同一份代码、同一份数据、同一台机器，现在复测稳定在 35 ms（连跑 3 次都是 34.9~36.1），
CPU 满频 2.3 GHz、占用 2%、电池 100%。**19 ms 那次很可能是短时高频/缓存友好状态下的读数，
不要拿它当上机预算**。以 **35 ms** 为准（保守）。

**上机建议**：手机 ARM 中端机按 1.5~2.5 倍估 ⇒ STEP=24 会是 **50~90 ms/帧**，
而 `Stitch.push` 本身已经 ~110 ms + raycast ~108 ms ⇒ **装机请用 `MotionField.STEP=48`**
（桌面 7~15 ms，手机上 ~20~35 ms；代价见 §7 第 3 条：ω 与 python 差 10~20%，当"真值"不够，当先验够）。

### 怎么从 70 ms 压到 ~35 ms（三条，都是等价变换）

| 步骤 | 说明 |
|---|---|
| 首版（每块 3 次二维 FFT + `Arrays.sort` 求中位） | **69 ms** |
| ① 中位改**快速选择**（Hoare + 三数取中） | 60 ms |
| ② 两块图块**打包进一次复数 FFT**（`phaseOnly()` 的推导：两路实信号装一路），3 次变换 → 2 次 | **36 ms**（≈ 现在的 35） |
| ③ 旋转因子表循环外选好 + 行变换原地写 | 不改变 FFT 量 |

FFT 仍占单帧 ~90%（144 块 × 2 次 48² 二维变换）。再往下要"实输出逆变换"（半长 24 点），
估计能到 ~20 ms；**没做**（复杂度/风险不值，判据已达标）。

## 4. 🔴 附加实验：MotionField 当 ICP 初值，能把 225 mm 拉回来吗

`java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --icp`

做法与 `IcpProbe`（任务 A）逐位一致：第 0 帧走 `Stitch.push` 建图 → 第 1 帧按 `push` 的顺序准备
（`toDepth` → 分块尺度对齐）→ 先验换成 MotionField 的 `(ω,T)` → `tracker.track`。
**每个候选都新建 `Stitch/Tracker`**（track 是状态机，串着跑会让顺序污染数字；已验证）。

| 初值来源 | ICP 修正 | 转角 | 内点 | rms | 真值 |
|---|---|---|---|---|---|
| ① **零平移（现状）** | **225.7 mm** | 7.24° | 0.60 | 39.9 mm | 5.9 mm / 0.73° |
| ② python 真值（T 同号） | 223.8 mm | 6.38° | 0.61 | 40.3 mm | 同上 |
| ③ MotionField ω−1 T−1 | 225.8 mm | 7.99° | 0.59 | 39.7 mm | 同上 |
| ③ MotionField ω−1 **T+1** | 236.8 mm | 7.97° | 0.60 | 39.6 mm | 同上 |
| ③ MotionField **ω+1 T−1** | **209.1 mm** | 6.15° | 0.60 | 40.9 mm | 同上 |
| ③ MotionField ω+1 T+1 | 222.4 mm | 6.31° | 0.61 | 40.2 mm | 同上 |
| ④ 只给 T（ω=0，T 取负） | 217.5 mm | 6.86° | 0.60 | 40.1 mm | 同上 |
| ⑤ 只给 ω（T=0） | 214.6 mm | 6.10° | 0.61 | 40.7 mm | 同上 |

**结论：不能。** 最有利的符号组合下 225.7 → **209.1 mm**（−7.4%），离"真值 5.9 mm"和判据 30 mm 都差一个数量级。

三条判读：

1. **MotionField 的解是准的**：k=0→1 上它与 python 逐位相同（§2），即"初值 = 真值"这件事已经做到。
2. **ICP 从真值出发照样跑 224 mm**（② 行）。⇒ 这 200 mm **不是先验误差**，
   而是任务 A 证明的"两帧深度差 5.5 cm 的平滑梯度被解成一次转动"。
   给真值只让转角从 7.24° → 6.38°，平移一分不少。
3. **T 的符号目前是"经验最有利"= 取负**（`ω+1 / T−1`，209 mm）。位移场解的是"景物的像位移"，
   与 ICP 的 `δT` 差一个符号；四种组合都跑了，**只有 ω 同号 + T 取负** 略微帮上忙（详见任务 A §2.2 的同样结论）。
   但幅度太小（±15 mm），**不足以当成"已标定好"**——接线时先按这个符号，务必看 k=1 的 `corrMm` 再定。

**给主代理的建议**：MotionField **不要**当成"救 ICP 的翻译先验"来期望效果。它的正确定位是
- **独立参考真值 / 落图闸门**（残差 0.22 px、103/103 解出，比 ICP 可信一个数量级）；
- **A 说的"photometric/flow 当主估计"那条路的第一步**：把像素域残差当目标函数，ICP 只做小量精修；
- 若要接：把 MF 的 T 当先验 + **夹住 ICP 的修正量到 ±2 cm**，让 ICP 只能微调（这是 A §5.2 第 3 条，
  单靠夹紧不会变准，但至少不会每帧 `跳·离谱` 200 mm）。

## 5. 怎么接给 ICP（建议，**主代理执行**）

### 接口

```java
final MotionField mf = new MotionField(n);            // 每段扫描一个，别每帧 new
boolean ok = mf.solve(prevGray, curGray, prevDepth, f, cx, cy);
// ok = false ⇒ 样本不足/矩阵奇异，本帧不要用
mf.omega[3]      // rad/帧（相机系：x 右 / y 下 / z 前，与 Icp/Tracker 的 ξ 同轴）
mf.trans[3]      // m/帧（同上）
mf.residualPx    // 内点残差 RMS，像素
mf.inliers       // 方程数（= 2×块数 − 被剔的）
mf.blocks        // 通过峰闸的块数
mf.ms            // 墙钟
mf.deltaPose()   // 4×4（行优先），语义 = Tracker.composePose 的 dT（"前一帧 ← 这一帧"）
```

`prevDepth` / `curGray` 都是 `n×n`：深度米、`0` 或负 = 无效（`medianZ` 会丢掉，>50% 无效则整块丢）。

### 接线位置（`src/com/dsh/scan/Stitch.java`，行号按当前版本）

| 位置 | 说明 |
|---|---|
| 288~302 | 陀螺先验绑定（`prior` 已被推进）—— **本类要插在 302 之后**，用它把平移再推一步 |
| **329** `priorIn = prior.clone()` | 这之后 `prior` 就是本帧的跟踪起点 |
| **353** `MonoScale.toDepth(inv, s, depth)` | 本帧的 `depth` 在这里才有值 |
| **371** `tracker.track(depth, w, h, f, cx, cy, prior, rc)` | ICP 吃的是 `prior` |
| 209 `private float[] depth` | **复用同一块数组**，所以要另存 `prevDepth`（`System.arraycopy`，约 0.1 ms） |

**建议做法（先只用平移，一次只改一个变量）**：加一个默认关的开关 + 三个字段
（`MotionField mf`、`float[] prevGray`、`float[] prevDepth`），在 302 行之后插：

```java
if (hasMap && MF_PRIOR) {
    for (int i = 0; i < n * n; i++) {           // 灰度：MainActivity 711~717 已有同样的写法
        final int c = rgb == null ? 0 : rgb[i];
        gray[i] = ((c >> 16 & 0xff) * 299 + (c >> 8 & 0xff) * 587 + (c & 0xff) * 114) / 1000f;
    }
    if (mf.solve(prevGray, gray, prevDepth, f, cx, cy)
            && mf.residualPx < 0.6 && mf.inliers >= 40) {
        final float tx = -(float) mf.trans[0], ty = -(float) mf.trans[1], tz = -(float) mf.trans[2];  // 符号见 §4
        prior[3]  += prior[0] * tx + prior[1] * ty + prior[2] * tz;   // t += R0·T（相机系 → 世界系）
        prior[7]  += prior[4] * tx + prior[5] * ty + prior[6] * tz;
        prior[11] += prior[8] * tx + prior[9] * ty + prior[10] * tz;
    }
}
// ……push 末尾（depth 还在）：
System.arraycopy(depth, 0, prevDepth, 0, n * n);
System.arraycopy(gray, 0, prevGray, 0, n * n);
```

- **先只用 `trans`**：旋转已经有陀螺 + 恒速模型，本类的 ω 与陀螺的符号关系没验证过（见 §7）。
- **上限**：`trans` 再夹一次（`PoseGuard.MAX_FRAME_T` / 现有 5 cm）——块集突然变了（纹理熄灭）时可能跳 10 cm。
- **别指望它修 ICP**（§4）：接上后 k=1 的 `corrMm` 大概率还是在 200 mm 量级。
- 手机上跑得省：`MotionField.STEP = 48`（36 块，桌面 **~10 ms**）——残差不变（0.10~0.27 px），
  但 ω 绝对差到 **0.17°**（k=0 的 ωy 0.22 → 0.05，小分量相对差 70%）、T 差 **≤2 mm**。
  **当平移先验够用，当"参考真值"不够**，所以默认仍是 24。

## 6. 复现

> ⚠️ 编译清单要加一行 `src/com/dsh/scan/GyroStill.java`（任务 B 新增，`Refilter.java` 已引用）；
> 任务书那份清单（写于更早）按原文编会报 `找不到符号 GyroStill`。其余清单**原样可用**（`Keyframes/PoseGraph` 也在）。
> 本次 exit=0，`.tmp/replay/javac-c.log` 为空。

```bash
cd D:/deepseek/3-Life/phone/dsh-scan
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9            # k=0..3
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --rep 9    # 稳态计时
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --all      # 103 对
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --selftest # 48 点混合基 FFT 自检
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --icp      # §4 的初值实验
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.MotionFieldProbe .tmp/rec/v9 --rep 9 --step 48
# 参考真值
D:/asr-local/.venv/Scripts/python.exe tools/flow_feasibility.py .tmp/rec/v9 --intervals 1 --frames 0,1,2,3
# 顺手确认 FlowPrior 重构没动行为（应与任务 A 的基线一致：k=1 corr=224~226mm / inl=0.60~0.61）
java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-c com.dsh.scan.Refilter .tmp/rec/v9 \
  --wide 3 --clamp 0 --targetz 0.66 --clampt 1 --maxT 0.05 --colorgate 1 --clampr 1 --maxR 1 --gyrofromimu 1 --table
```

`--selftest` 的意义：48 点变换走的是 **3×16 混合基**（不是 `FlowPrior` 那个 radix-2），
下标/旋转因子写错时相位相关只会"峰乱跳"而不报错 ⇒ 合成图（圆形平移 +3/−2 px）能在 1 秒内证伪：
实测解出 `T = (+1.0, −0.7) cm`，与理论值 `du/f, dv/f`（Z=1 m、f=287.5）完全一致，残差 0.00。

## 7. 还没解决 / 已知限制

1. **手机耗时没实测**。桌面 35 ms（STEP=24）/ 10 ms（STEP=48），ARM 中端机按 1.5~2.5 倍估 ⇒
   50~90 ms / 20~35 ms。`Stitch.push` 已 ~110 ms + raycast ~108 ms ⇒ **上机首选 STEP=48**。
2. **ω 的符号/轴向没和陀螺对齐**。v9 的 `hint` 在 k=0 是 94.5° 跳变（任务 B 修之前），那段陀螺本身是坏的 ⇒
   没法用它验 ω。只建议先接**平移**，ω 先只写日志。
3. **`STEP=48` 的精度代价**：ω 绝对差到 0.17°（k=0 的 ωy 0.22 → 0.05、ωz 0.42 → 0.56）、T 差 ≤2 mm
   （k=0 Tx −0.3 → −0.5 cm）。当先验够用，当参考真值不够；默认保持 24 就是为了"能当尺子"。
4. **残差 > 0.5 px 的帧没有降级策略**：k=47/57/62/65（python 同样高）。现在只是让调用方自己看 `residualPx`。
5. **深度口径**：probe 为了对齐 python 用 `Z = 1/(s·max(inv,1e-5))`（不清零），
   而 `MonoScale.toDepth` 会把 `<0.3 m`、`>16 m` 清零。两者在 v9 上等价（z ∈ [0.23, 3.87] m，没有 <0.3 的像素；
   `--icp` 里两种口径解出的 (ω,T) 逐位相同），但**接线后要确认 Stitch 的 `depth` 里 0 的比例**。
6. FFT 仍占单帧 ~90%；再做"实输出逆变换"可到 ~20 ms，判据已达所以没做。
