package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;

/**
 * **从原始深度离线重跑整条管线** —— 改滤波、改尺度都不用再录一遍。
 *
 * <p>为什么能这么做（用户的原话："你录制的数据不是原始数据那种 raw 吗？这样就不用我反复录制了啊"）：
 * v0.11.3 起的录制里有
 * <ul>
 *   <li>{@code rawinv.f32}：网络**原始**逆深度（滤波之前）—— 滤波器是我們自己的代码，可以重跑；</li>
 *   <li>{@code gray.u8}：引导滤波要的亮度 + 运动分数的替代；</li>
 *   <li>{@code frames.csv} 的 {@code fLo/fHi/fP50/fMove/…}：手机当时实际用的冻结区间与统计；</li>
 *   <li>{@code hint}：陀螺先验；{@code f/cx/cy}：内参。</li>
 * </ul>
 * 所以"滤波怎么改 + 尺度取多少"这两个最费人的变量，可以在**同一段录制**上做 A/B/C。
 *
 * <p>用法：
 * <pre>
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.Refilter &lt;录制目录&gt; \
 *        [--wide 3] [--clamp 0] [--smooth 0] [--targetz 0.35] [--dump] [--table]
 * </pre>
 * <ul>
 *   <li>{@code --wide N}：冻结区间的放宽倍数（逆深度空间）。1 = v0.11.2 的行为。</li>
 *   <li>{@code --clamp 1}：打开硬钳位（v0.11.2 的行为：区间外像素压成同一个值）。</li>
 *   <li>{@code --targetz X}：中位深度钉成多少米（= 地图尺度）。2.5 是旧值，0.35 是按实物标定的新值。</li>
 *   <li>{@code --dump}：把最终地图写成 {@code map-refilter.bin}（给 {@code tools/map_view.py} 画）。</li>
 * </ul>
 *
 * <p>⚠️ 它**不是**"重放 == 手机"：改了参数，位姿自然会不同（重放保真本来也只到第 ~18 帧）。
 * 它回答的是"如果当时用这组参数，地图会长成什么样"—— 这正是调参要的。
 */
final class Refilter {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: Refilter <录制目录> [--wide N] [--clamp 0|1] [--smooth 0|1] [--targetz X] [--dump] [--table]");
            return;
        }
        final File dir = new File(a[0]);
        /**
         * 🔴 **`--nometa 1`：不套用录制里的配置快照**（2026-12-14）。
         *
         * <p>默认**套用** {@code meta.txt} 的 {@code st.*} / {@code pg.*}。原因见
         * {@link Rec#applyMeta}：真机 nearMode 跑的是体素 25 / 截断 50 mm，而代码默认
         * 50 / 100 mm ⇒ 第 0 帧块数 26 vs 82、回放保真 97 mm。以前 ab.sh 用
         * {@code -Ddsh.voxel=0.02 -Ddsh.trunc=0.045} 当"基线"，那组值**手机从没跑过**。
         * <p>优先级：meta 快照 &lt; 命令行开关 &lt; {@code -Ddsh.*}（后者在类初始化时就生效了，
         * 所以这里若套了 meta 会盖掉它 —— 想要纯 -D 就加 {@code --nometa 1}）。
         */
        boolean useMeta = true;
        for (int i = 1; i < a.length; i++) if ("--nometa".equals(a[i])) useMeta = false;
        if (useMeta) {
            final int mh = Rec.applyMeta(dir);
            if (mh > 0) {
                System.out.printf(Locale.US, "  配置快照：%d 项（voxel=%.3f trunc=%.3f drop=%s depthScale=%s "
                                + "depthField=%s clampR=%s maxT=%.3f）%n",
                        mh, Stitch.voxelM, Stitch.truncM, Stitch.dropImpossible,
                        Stitch.depthScale, Stitch.depthField, Stitch.clampRotation, PoseGuard.MAX_FRAME_T);
            } else {
                System.out.println("  ⚠ 录制里没有 st.* 快照（v0.11.3 之前），用代码默认值");
            }
        }
        float wide = 3f, targetZ = 0.35f;
        // 目标深度与空域滤波：默认取录制里的实际值（手机上 nearMode 用的是 0.66 m / 空域开）
        boolean smooth = false;
        if (useMeta) {
            targetZ = Rec.metaF(dir, "targetZ", targetZ);
            smooth = "true".equalsIgnoreCase(Rec.meta(dir, "filterSmooth"));
        }
        boolean clamp = false, dump = false, table = false, drop = false;
        float maxT = -1f;
        /** `--imgprior 1`：用相邻帧的**图像视差**当平移先验（替代"零平移"），见下面的注释。 */
        boolean imgPrior = false;
        /** `--clampt 1`：把单帧平移修正夹在 maxT 之内（不弃帧）。 */
        boolean clampT = false;
        /**
         * `--sperframe 1`：**每帧**按自己的 p50 重新定标（s = 1/(targetZ·p50)），而不是整段冻结。
         *
         * <p>要验证的假设：单目深度是**相对**的，场景内容一变（走近盒子 / 转向远处），
         * 同一块表面的 inv 就整体偏移；s 冻结 ⇒ 表面忽远忽近 ⇒ ICP 只能**沿相机前后走**去凑
         * ⇒ 真机实测 z 方向漂了 **1.33 m**（`.tmp/rec/board3`）。
         */
        boolean sPerFrame = false;
        /** `--recpose 1`：直接用录制里的 hint（含手机的平移）——只用来复现手机，不能用来做 A/B。 */
        boolean recPose = false;
        /**
         * `--nogyro 1`：**不用陀螺先验**（旋转先验 = 上一帧的旋转）。
         *
         * <p>要验证的：真机录制里相机朝向在 24 帧内翻了 **141°**（用户只是左右扫 ±20°），
         * 而陀螺与几何解出来的转角**近乎正交**（R²=0.055、夹角中位 82.7°）。
         * 平面场景里 ICP 又修不回旋转 ⇒ 位姿被陀螺一路带歪。
         */
        boolean noGyro = false;
        /**
         * `--gyrofromimu 1`：**从 imu.csv 用新标定的映射重建旋转先验**（不依赖录制里那个旧 hint）。
         * 老录制的 hint 是用未标定的陀螺算的，直接用等于喂噪声。
         */
        boolean gyroFromImu = false;
        /** `--fscale X`：把录制里的 f 乘一个系数（老录制的 f 漏了裁剪宽高比，X≈1.33~1.58）。 */
        float fScale = 1f;
        /**
         * 🔴 **`--gyrobias 1`（任务 B 追加）：陀螺走 App 的静止判据 + 零偏 + 死区**
         * （{@link GyroStill}，纯 Java，与 {@code Imu.onGyro} **同一份实现**）。
         *
         * <p>原来的 {@code --gyrofromimu} 是"原始读数直接梯形积分"：不扣零偏、不设死区，
         * 于是离线量和手机上跑的不是同一件事。开了本开关才能回答"判据吃掉了多少转动"。
         * 配套两个单变量子开关（都默认 0，即 v0.11.9 的现场值）：
         * <pre>
         *   --gyrotight 1   CALIB_QUIET 0.05→0.02、DEADBAND 0.02→0.01
         *   --gyroacc   1   静止判据改用含重力加速度计（|a|≈g 且方向稳）
         * </pre>
         */
        boolean gyroBias = false, gyroTight = false, gyroAcc = false;
        /**
         * 🔴 **`--absrot 1`（主代理接线，2026-12-13）：姿态改用陀螺的**累积**旋转，不再链式累乘。**
         *
         * <p>现状是 {@code R_k = R_{k-1}^{(ICP 修正后)} · ΔR_k} —— 于是 ICP 每帧改坏的转角
         * 会一帧帧塞进链里（平面场景里绕法向的旋转本来就不可观测，{@link Stitch#clampRotation}
         * 只把它夹到 3°/帧，仍然一帧一帧往前推）。任务 E 实测：v9 上朝向最大偏离 **175.3°**，
         * 而陀螺积分真值只有 **23.3°**（用户真的摇了 ±23°）。
         *
         * <p>开本开关后：{@code Rabs ← Rabs · ΔR_k}（ΔR_k 与本帧之前的任何位姿无关），
         * 先验的旋转部分整体换成 {@code Rbase · Rabs}，平移仍走原路（平移要几何解出来）。
         * **默认关**，不开时行为与输出一个字不变。
         */
        boolean absRot = false;
        /** `--gyroaudit 文件`：把**每帧实际喂给 ICP 的**陀螺增量写成 CSV（k,wx,wy,wz，弧度，相机系）。 */
        String auditPath = null;
        /**
         * 🔴 **`--csv 文件`（任务 D 追加，v0.11.10）：逐帧写 {@code k,tag,fused,inl,corrMm}。**
         *
         * <p>为什么要有：手机那边的 {@code frames.csv} 有同样的四列，而"离线 == 手机"这件事
         * 以前只能人眼对着 `--table` 的屏幕输出比。有了这份 CSV，{@link Fidelity} 就能
         * 逐帧算偏差并给退出码（回归用）。**默认关**，不开时本工具的行为与输出一个字都不变。
         */
        String csvPath = null;
        /** `--posedump 文件`：逐帧写 16 个 float 的位姿（评分工具要用**同一条轨迹**）。 */
        String posePath = null;
        /**
         * 🔴 **`--lag N`（2026-12-13 夜）：深度帧与位姿在时间上可能错开 N 帧。**
         *
         * <p>为什么要试这个：逐帧转角中位 2.3°，所以错开 1 帧 = 恒定 2.3° 偏转、错开 2 帧 = 4.6°。
         * 在 0.66 m 上就是 27 / 53 mm 的横向错位 —— 而这一项**任何自适应开关都补不回来**
         * （它是系统性偏置，不是噪声），表现恰好是"每帧都在同一侧糊开一层"。
         * 相机管线取帧时刻 {@code tCamMs} 是"取到帧"的时刻，深度网络跑完还要延迟；
         * 若录制的 hint 用的是"处理完"时刻，就正好差 1~2 帧。
         *
         * <p>语义：第 k 帧用 {@code hints[k+lag]} 当旋转来源（越界夹到末尾）。
         * 默认 0 = 不改行为（逐位相同）。
         */
        int lag = 0;
        /** `--dumpat`：这些帧跑完后各存一张地图快照（离线版的「标记」）。 */
        final java.util.TreeSet<Integer> dumpAt = new java.util.TreeSet<>();
        for (int i = 1; i < a.length; i++) {
            if ("--wide".equals(a[i]) && i + 1 < a.length) wide = Float.parseFloat(a[++i]);
            else if ("--clamp".equals(a[i]) && i + 1 < a.length) clamp = "1".equals(a[++i]);
            else if ("--smooth".equals(a[i]) && i + 1 < a.length) smooth = "1".equals(a[++i]);
            else if ("--targetz".equals(a[i]) && i + 1 < a.length) targetZ = Float.parseFloat(a[++i]);
            else if ("--maxT".equals(a[i]) && i + 1 < a.length) maxT = Float.parseFloat(a[++i]);
            else if ("--drop".equals(a[i]) && i + 1 < a.length) drop = "1".equals(a[++i]);
            else if ("--imgprior".equals(a[i]) && i + 1 < a.length) imgPrior = "1".equals(a[++i]);
            else if ("--clampt".equals(a[i]) && i + 1 < a.length) clampT = "1".equals(a[++i]);
            else if ("--flowgate".equals(a[i]) && i + 1 < a.length) FlowPrior.PEAK_MIN_RATIO = Double.parseDouble(a[++i]);
            else if ("--sperframe".equals(a[i]) && i + 1 < a.length) sPerFrame = "1".equals(a[++i]);
            else if ("--colorgate".equals(a[i]) && i + 1 < a.length) Tracker.colorGate = "1".equals(a[++i]);
            else if ("--zfreeze".equals(a[i]) && i + 1 < a.length) Stitch.freezeForward = "1".equals(a[++i]);
            else if ("--recpose".equals(a[i]) && i + 1 < a.length) recPose = "1".equals(a[++i]);
            else if ("--nogyro".equals(a[i]) && i + 1 < a.length) noGyro = "1".equals(a[++i]);
            else if ("--clampr".equals(a[i]) && i + 1 < a.length) Stitch.clampRotation = "1".equals(a[++i]);
            else if ("--gyrofromimu".equals(a[i]) && i + 1 < a.length) gyroFromImu = "1".equals(a[++i]);
            else if ("--gyrobias".equals(a[i]) && i + 1 < a.length) gyroBias = "1".equals(a[++i]);
            else if ("--gyrotight".equals(a[i]) && i + 1 < a.length) gyroTight = "1".equals(a[++i]);
            else if ("--gyroacc".equals(a[i]) && i + 1 < a.length) gyroAcc = "1".equals(a[++i]);
            else if ("--absrot".equals(a[i]) && i + 1 < a.length) absRot = "1".equals(a[++i]);
            else if ("--flowprimary".equals(a[i]) && i + 1 < a.length) Stitch.flowPrimary = "1".equals(a[++i]);
            else if ("--flowprior".equals(a[i]) && i + 1 < a.length) Stitch.flowPrior = "1".equals(a[++i]);
            else if ("--flowsign".equals(a[i]) && i + 1 < a.length) Stitch.flowSignT = Integer.parseInt(a[++i]);
            else if ("--depthbias".equals(a[i]) && i + 1 < a.length) Stitch.depthBiasFix = "1".equals(a[++i]);
            else if ("--mapagree".equals(a[i]) && i + 1 < a.length) Stitch.mapAgreeMm = Double.parseDouble(a[++i]);
            else if ("--axisdepth".equals(a[i]) && i + 1 < a.length) Stitch.axisIntoDepth = "1".equals(a[++i]);
            else if ("--flowpose".equals(a[i]) && i + 1 < a.length) Stitch.flowPose = "1".equals(a[++i]);
            else if ("--depthscale".equals(a[i]) && i + 1 < a.length) Stitch.depthScale = "1".equals(a[++i]);
            else if ("--maxdepth".equals(a[i]) && i + 1 < a.length) Stitch.maxFuseDepth = Float.parseFloat(a[++i]);
            else if ("--gyroaudit".equals(a[i]) && i + 1 < a.length) auditPath = a[++i];
            else if ("--csv".equals(a[i]) && i + 1 < a.length) csvPath = a[++i];
            else if ("--posedump".equals(a[i]) && i + 1 < a.length) posePath = a[++i];
            else if ("--lag".equals(a[i]) && i + 1 < a.length) lag = Integer.parseInt(a[++i]);
            else if ("--fscale".equals(a[i]) && i + 1 < a.length) fScale = Float.parseFloat(a[++i]);
            else if ("--maxR".equals(a[i]) && i + 1 < a.length) PoseGuard.setMaxFrameR(Float.parseFloat(a[++i]));
            else if ("--colorluma".equals(a[i]) && i + 1 < a.length) Tracker.COLOR_GATE_LUMA = Integer.parseInt(a[++i]);
            else if ("--dump".equals(a[i])) dump = true;
            /**
             * `--dumpat 20,40,60`：在**这些帧跑完之后**各存一张地图快照（等于手机上的「标记」，
             * 但不用人在手机上点）。用途：看漂移/重影是**从第几帧开始**长出来的。
             */
            else if ("--dumpat".equals(a[i]) && i + 1 < a.length) {
                for (String t : a[++i].split(",")) {
                    try { dumpAt.add(Integer.parseInt(t.trim())); } catch (NumberFormatException ignore) { }
                }
            }
            else if ("--table".equals(a[i])) table = true;
        }

        // ── meta ──
        int n = 0;
        float cx = 0f, cy = 0f;
        String ver = "";
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                final int eq = ln.indexOf('=');
                if (eq < 0) continue;
                final String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("cx".equals(k)) cx = Float.parseFloat(v);
                else if ("cy".equals(k)) cy = Float.parseFloat(v);
                else if ("versionCode".equals(k)) ver = v;
            }
        }
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // ── frames.csv ──
        final ArrayList<Float> fs = new ArrayList<>();
        final ArrayList<float[]> hints = new ArrayList<>();
        final ArrayList<float[]> outs = new ArrayList<>();
        final ArrayList<String[]> rows = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 6) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                hints.add(Rec.vecOrNull(c[3]));
                outs.add(Rec.vecOrNull(c[4]));
                rows.add(c);
            }
        }
        final int frames = rows.size();
        if (frames == 0) { System.out.println("没有帧"); return; }
        final HashMap<String, Integer> col = new HashMap<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            final String[] h = r.readLine().split(",", -1);
            for (int i = 0; i < h.length; i++) col.put(h[i].trim(), i);
        }

        // ── 原始深度 ──
        final File rawF = new File(dir, "rawinv.f32");
        final File f32F = new File(dir, "inv.f32");
        final File u16F = new File(dir, "inv.u16");
        final boolean hasRawFile = rawF.isFile() && rawF.length() > 0;
        final byte[] raw = hasRawFile ? Rec.readAll(rawF) : Rec.invBytes(dir);
        /**
         * 🔴 **v0.11.10（任务 D/F）：rawinv 可能只有前 N 帧，帧数不许由它决定。**
         *
         * <p>旧代码是 {@code nf = min(frames, framesIn(raw))} —— rawinv 有多长就跑多少帧。
         * 新录制为了帧率只录前 {@code Recorder.RAW_FRAMES}（=30）帧的 rawinv，照旧写法
         * **整段重跑会静默截成 30 帧**（看起来"跑完了"，实际后 74 帧一帧没算）。
         * 所以：帧数以 {@code inv.f32 / inv.u16} 的长度为准；rawinv 覆盖不到的帧退回手机上
         * **已滤波**的 {@code inv.f32}（滤波不再可重跑 ⇒ 打一行警告）。
         * 老录制（v0.11.9 及之前）rawinv 是全长的 ⇒ {@code rawFrames == nf} ⇒ 与改前逐位相同。
         */
        final int rawAvail = hasRawFile ? Rec.framesIn(raw, n, true) : 0;
        final int rawFrames = hasRawFile
                ? Math.min(rawAvail, (int) Rec.metaF(dir, "rawFrames", rawAvail)) : 0;
        final boolean hasRaw = rawFrames > 0;
        final boolean invIsF32 = Rec.hasF32(dir);
        final long invLen = invIsF32 ? f32F.length() : (u16F.isFile() ? u16F.length() : 0L);
        final int nf = Math.min(frames, (int) (invLen / Rec.perFrame(n, invIsF32)));
        /** rawinv 不够长时，尾部从这份「手机已滤波的 inv.f32」取（null = 不需要/拿不到）。 */
        final byte[] filtered = (rawFrames < nf && invIsF32) ? Rec.readAll(f32F) : null;
        final byte[] gray = Rec.readAll(new File(dir, "gray.u8"));
        final int gPer = n * n;
        if (gray.length < nf * gPer) {
            System.out.println("  ⚠ gray.u8 帧数不够（" + (gray.length / gPer) + " < " + nf + "），引导滤波会退化成无引导");
        }

        System.out.printf(Locale.US, "离线重跑 %s：%d 帧 / %d² / 版本 %s / %s%n",
                dir.getName(), nf, n, ver.isEmpty() ? "?" : ver,
                hasRaw ? (rawFrames < nf
                        ? "前 " + rawFrames + " 帧用 rawinv.f32 重跑滤波，之后用手机已滤波的 inv.f32"
                        : "用 rawinv.f32 重跑滤波")
                        : "⚠ 没有（或已关闭）rawinv.f32，只能用录好的滤波结果");
        if (filtered != null && rawFrames > 0) {
            System.out.printf(Locale.US,
                    "  ⚠ rawinv.f32 只有前 %d 帧（v0.11.10 起录制为帧率只录前若干帧）：第 %d 帧之后用的是"
                            + "手机**已滤波**的 inv，滤波参数只对前 %d 帧真正生效%n",
                    rawFrames, rawFrames, rawFrames);
        }
        System.out.printf(Locale.US, "  参数：wide=%.1f clamp=%s smooth=%s targetZ=%.2f drop=%s clampt=%s maxT=%s imgprior=%s%n",
                wide, clamp, smooth, targetZ, drop, clampT,
                maxT > 0f ? String.valueOf(maxT) : "默认 0.05", imgPrior);

        if (maxT > 0f) PoseGuard.setMaxFrameT(maxT);
        Stitch.dropImpossible = drop;
        Stitch.clampCorrection = clampT;
        DepthFilter.WIDE_INV = wide;
        DepthFilter.HARD_CLAMP = clamp;
        final DepthFilter filt = new DepthFilter(n);
        filt.smooth = smooth;

        /**
         * 还原手机当时的**原始**冻结区间：录制里的 fLo/fHi 是手机放宽之后的值，
         * 除以手机当时的放宽倍数（v0.11.3+ = 3）就回到按下录制那一刻的 EMA 区间。
         */
        final int iLo = col.getOrDefault("fLo", -1), iHi = col.getOrDefault("fHi", -1);
        float baseLo = 0f, baseHi = 0f;
        if (iLo >= 0 && iHi >= 0 && rows.get(0).length > Math.max(iLo, iHi)) {
            final float phoneWide = 3f;      // v0.11.3 起的放宽倍数
            baseLo = Float.parseFloat(rows.get(0)[iLo].trim()) / phoneWide;
            baseHi = Float.parseFloat(rows.get(0)[iHi].trim()) / phoneWide;
            filt.freezeTo(baseLo, baseHi);
            System.out.printf(Locale.US, "  还原冻结区间：lo=%.5f hi=%.5f（手机放宽后 %.5f/%.5f）%n",
                    baseLo, baseHi, baseLo * phoneWide, baseHi * phoneWide);
        } else {
            System.out.println("  ⚠ 录制里没有 fLo/fHi（v0.11.3 之前），用第 0 帧的 p2/p98 当冻结区间");
        }

        // ── 尺度：把中位深度钉成 targetZ ──
        final float[] rawInv = new float[n * n];
        recInv(raw, hasRawFile, rawFrames, filtered, n, 0, rawInv);
        final int[] rgb = new int[n * n];
        final java.io.File rgbFile = new java.io.File(dir, "rgb.u16");
        final byte[] rgb565 = rgbFile.exists() ? Rec.readAll(rgbFile) : null;
        if (rgb565 != null) System.out.printf(Locale.US, "  颜色：rgb.u16 %d 帧（真彩色）%n", rgb565.length / (n * n * 2));
        else System.out.printf(Locale.US, "  ⚠ 没有 rgb.u16 ⇒ 只能用灰度上色（这批录制是老格式）%n");
        fillRgb(gray, rgb565, 0, n, rgb);
        if (baseLo <= 0f) { filt.apply(rawInv, rgb); filt.freeze(); }   // 没有录制区间时自己冻
        else filt.apply(rawInv, rgb);
        final float p50 = filt.p50;
        final float s0 = 1f / (targetZ * p50);
        System.out.printf(Locale.US, "  首帧 p50=%.5f ⇒ s0=%.4f（中位深度钉成 %.2f 米）%n", p50, s0, targetZ);

        final Stitch st = new Stitch(n);
        st.s = s0;
        /**
         * 🔴 **用图像视差当平移先验**（离线验证；对应用户说的"帧差应该做得更深层"）。
         *
         * <p>为什么：现在的先验是"平移 = 上一帧位姿"（零平移）。平面场景里沿平面的平移
         * 不可观测，ICP 就会**沿平面滑走** —— 实测（`.tmp/rec/board2`）图像视差量出来的真实
         * 相机位移只有 **0.3~5 cm/帧**，而 ICP 每帧"修正" **200 mm**，轨迹因此跑了 16 m。
         *
         * <p>做法：相邻两帧灰度做相位相关 → 全局视差 (du,dv) → 用中位深度换算成相机平移
         * ΔX = -du·Z/f、ΔY = +dv·Z/f（图像 y 向下、相机 y 向上）→ 加到先验的平移上。
         * 它不完美（视差里混着旋转），但比"零平移"强得多，剩下的交给 ICP 修。
         */
        final float[] gk = new float[n * n];
        // ── imu.csv（给 --gyrofromimu 用）──
        final java.util.ArrayList<Double> gt = new java.util.ArrayList<>();
        final java.util.ArrayList<float[]> gv = new java.util.ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "imu.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 4 || "NaN".equals(c[1]) || c[1].isEmpty()) continue;
                gt.add(Long.parseLong(c[0]) * 1e-9);
                gv.add(new float[]{Float.parseFloat(c[1]), Float.parseFloat(c[2]), Float.parseFloat(c[3])});
            }
        }
        final java.util.ArrayList<Double> tcam = new java.util.ArrayList<>();
        final int iCam = col.getOrDefault("tCamMs", -1);
        for (String[] c : rows) {
            tcam.add(iCam >= 0 && c.length > iCam ? Double.parseDouble(c[iCam].trim()) * 1e-3
                    : Long.parseLong(c[1].trim()) * 1e-9);
        }
        /**
         * 🔴 **`--gyrobias 1`：先用 App 的判据把整条 IMU 流走一遍**（任务 B）。
         *
         * <p>为什么必须在进入主循环**之前**跑一遍：静止判据与零偏估计是有状态的（滑动均值、
         * 连续安静窗口），必须按时间顺序吃**全部**样本；而主循环是"每帧只看自己那一段"。
         * 所以这里先算出"每一帧该喂给 ICP 的相机系增量"，主循环只负责取用。
         *
         * <p>算法与 {@code Imu.onGyro} 逐行同构：{@link GyroStill#step} 给 {@code (dt,w)}，
         * 然后 {@code R ← R·exp(camSign·w·dt)}；到帧边界就取走 {@code log R}。
         */
        float[] gd = null;
        if (gyroBias) {
            GyroStill.TIGHT = gyroTight;
            GyroStill.ACCEL_STILL = gyroAcc;
            gd = gyroDeltasByStill(dir, tcam, nf);
            System.out.printf(Locale.US,
                    "  gyrobias：TIGHT=%s ACCEL_STILL=%s%n",
                    GyroStill.TIGHT, GyroStill.ACCEL_STILL);
        }
        final java.io.PrintWriter audit = auditPath == null ? null
                : new java.io.PrintWriter(new java.io.OutputStreamWriter(
                        new java.io.FileOutputStream(auditPath), "UTF-8"));
        if (audit != null) audit.println("k,wx,wy,wz,absW");
        /** `--csv`：逐帧落 `k,tag,fused,inl,corrMm`（给 {@link Fidelity} 逐帧对拍用）。默认关。 */
        final java.io.PrintWriter csvOut = csvPath == null ? null
                : new java.io.PrintWriter(new java.io.OutputStreamWriter(
                        new java.io.FileOutputStream(csvPath), "UTF-8"));
        if (csvOut != null) csvOut.println("k,tag,fused,inl,corrMm");
        final FlowPrior flow = new FlowPrior(n);
        final float[] inv = new float[n * n];
        final HashMap<String, Integer> tags = new HashMap<>();
        int fused = 0;
        double sumMs = 0;
        final ArrayList<Float> corr = new ArrayList<>();
        double estN = 0, estSum = 0;
        final ArrayList<double[]> pos = new ArrayList<>();
        java.io.PrintWriter poseWriter = null;
        double alphaSum = 0; int alphaN = 0; float alphaLo = 9f, alphaHi = 0f;
        /** `--absrot` 的累积旋转（相机系连乘，与任何位姿都无关）。 */
        float[] Rabs = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        /** 第 0 帧的旋转（朝向偏离的基准）。 */
        float[] Rfirst = null;
        /** 朝向最大偏离（验收表那一栏：以前只能靠 PoseGraphProbe 单独算）。 */
        double maxHeadingDeg = 0;
        for (int k = 0; k < nf; k++) {
            recInv(raw, hasRawFile, rawFrames, filtered, n, k, rawInv);
            fillRgb(gray, rgb565, k, n, rgb);
            filt.apply(rawInv, rgb);
            filt.toRawInv(inv);
            if (sPerFrame && k > 0) st.s = 1f / (targetZ * filt.p50);
            /**
             * 🔴 **先验必须用"自己这条轨迹"的位姿**（v0.11.6 修）。
             *
             * <p>原来直接用录制里的 `hint` —— 可那个 hint 的**平移是手机当时的相机位置**，
             * 于是离线跑出来的"轨迹"其实是继承手机的漂移（z 方向那条 1.3 m 的隧道就是这么来的），
             * 任何"改参数看轨迹变不变"的 A/B 都被污染了。
             *
             * <p>正确做法：只从录制里取**陀螺给的旋转增量**（P = R_out[k-1]ᵀ·R_hint[k]，
             * 和 {@code Imu.applyRotation} 的右乘一致），平移用自己上一帧的位姿。
             */
            float[] hint;
            /**
             * 本帧陀螺给的**相机系旋转向量**（rad）。`--absrot` 用它累积，**不**从位姿里反解。
             *
             * <p>🔴 为什么不能反解：{@code d = R_priorᵀ·R_hint} 只有在 {@code R_prior} 真的是
             * 正交矩阵时才等于纯增量。实测 {@code Stitch} 存下来的位姿旋转**行列式会是 1.25**
             * （非正交），于是 {@code det(d) = det(R_prior)² = 1.5624}，每累积一次就把 {@code Rabs}
             * 放大 1.56 倍 —— 60 帧后 {@code fwd} 涨到 1e34，{@link Tsdf#integrate} 的步长
             * 退化成 0，每条光线走 1e6 步（这就是 "k=63 卡死" 的真因）。
             * **用增量本身累积就与这个缺陷无关。**
             */
            final float[] inc = new float[3];
            if (gyroBias && !recPose && !noGyro && k > 0 && gd != null) {
                /**
                 * 🔴 **与 App 同一条路**（任务 B 追加）：增量已由 {@link GyroStill} 算好
                 * （设备系去零偏 → 死区 → camSign 映射 → 右乘累乘），这里只做右乘。
                 */
                hint = st.prior.clone();
                inc[0] = gd[k * 3]; inc[1] = gd[k * 3 + 1]; inc[2] = gd[k * 3 + 2];
                rightMulRotVec(hint, gd[k * 3], gd[k * 3 + 1], gd[k * 3 + 2]);
            } else if (gyroFromImu && !recPose && k > 0) {
                hint = st.prior.clone();
                // 陀螺积分窗口 = 上一帧取帧 → 这一帧取帧（**取帧时刻**，不是处理完的时刻）
                final double ta = tcam.get(k - 1), tb = tcam.get(k);
                final float[] w = new float[3];
                for (int j = 0; j + 1 < gt.size(); j++) {
                    final double t0 = gt.get(j), t1 = gt.get(j + 1);
                    if (t1 <= ta || t0 >= tb) continue;
                    final double d = Math.min(t1, tb) - Math.max(t0, ta);
                    if (d <= 0) continue;
                    final float[] v = gv.get(j);
                    w[0] += v[0] * d; w[1] += v[1] * d; w[2] += v[2] * d;
                }
                if (k < 6) System.out.printf(Locale.US, "  [gyro] k=%d 窗口 %.3f→%.3f 样本 %d 积分 ω=(%.4f,%.4f,%.4f) rad%n",
                        k, ta, tb, gt.size(), w[0], w[1], w[2]);
                // 🔴 设备系 → 相机系：**用 App 自己的映射**（`Imu.DEVICE_TO_CAM={+1,+1,-1}` × `DET`）
                //    ⇒ (−gx, −gy, +gz)。纯旋转标定段验证过它与图像一致（ωx=−1.04gx、ωy=−1.11gy）。
                /**
                 * 🔴 **v0.11.10 修：这里的 Rodrigues 原来少乘了一个 θ²**（任务 B 顺手发现的 bug）。
                 *
                 * <p>旧代码是 {@code sa=sinθ/θ}、{@code bq=(1−cosθ)/θ²}，然后用
                 * {@code e00 = 1 − bq·(ay²+az²)} —— 但 ay/az 是**单位轴**的分量，配的系数应该是
                 * {@code (1−cosθ)}，不是 {@code bq}。θ 越小差越大：θ=0.0044 时 e00 = **0.50**
                 * （应为 0.99999）⇒ 每帧喂给 ICP 的"旋转"实测是 **1.03 rad 的乱转**（模长恒定、轴随机）。
                 * 所以以前所有 {@code --gyrofromimu} 的数字（包括文档里 225 mm 那条基线）
                 * 都是**在这个 bug 上**量出来的。
                 *
                 * <p>现在统一走 {@link #exp9}（{@code R=I+a[w]×+b[w]×²}，w 是**旋转向量**不是单位轴），
                 * 与 {@code Imu.exp} 同式、与 {@link GyroStill} 那条路同一条。
                 */
                rightMulRotVec(hint, -w[0], -w[1], w[2]);
                inc[0] = -w[0]; inc[1] = -w[1]; inc[2] = w[2];
            } else if (noGyro && !recPose) {
                hint = st.prior.clone();          // 旋转先验 = 上一帧的旋转，不吃陀螺
            } else if (recPose || k == 0 || hints.get(lagIdx(hints.size(), k + lag)) == null
                    || k - 1 >= outs.size() || outs.get(k - 1) == null) {
                hint = hints.get(lagIdx(hints.size(), k + lag));
            } else {
                hint = st.prior.clone();
                final float[] Rprev = rotOf(outs.get(k - 1));
                final float[] Rh = rotOf(hints.get(lagIdx(hints.size(), k + lag)));
                // P = Rprevᵀ · Rh（相机系增量）
                final float[] P = new float[9];
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        float acc = 0f;
                        for (int j = 0; j < 3; j++) acc += Rprev[j * 3 + r] * Rh[j * 3 + c];
                        P[r * 3 + c] = acc;
                    }
                }
                // R_new = R_prev · P
                final float[] R0 = rotOf(st.prior);
                final float[] Rn = new float[9];
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        Rn[r * 3 + c] = R0[r * 3] * P[c] + R0[r * 3 + 1] * P[3 + c] + R0[r * 3 + 2] * P[6 + c];
                    }
                }
                hint[0] = Rn[0]; hint[1] = Rn[1]; hint[2] = Rn[2];
                hint[4] = Rn[3]; hint[5] = Rn[4]; hint[6] = Rn[5];
                hint[8] = Rn[6]; hint[9] = Rn[7]; hint[10] = Rn[8];
            }
            // ── 朝向偏离（验收表"朝向最大偏离"那一栏）──
            if (k == 0) {
                Rfirst = rotOf(st.prior);
            } else if (Rfirst != null) {
                maxHeadingDeg = Math.max(maxHeadingDeg, angleDegBetween(Rfirst, rotOf(st.prior)));
            }
            /**
             * 🔴 `--absrot`：把先验的旋转部分整体换成「累积旋转」，切断 ICP 改坏转角的链。
             * ΔR_k = R_priorᵀ·R_hint —— 与下面 audit 里算的是同一个量（本帧该喂给 ICP 的增量），
             * 所以无论上面走的是 gyrobias / gyrofromimu / nogyro 哪条分支，这里都通用。
             */
            if (absRot && !recPose && k > 0 && hint != null) {
                if (inc[0] * inc[0] + inc[1] * inc[1] + inc[2] * inc[2] > 0f) {
                    // 累积纯增量，并逐步正交化（几十步也不会漂成非旋转矩阵）
                    Rabs = orthonormalize3(mul3(Rabs, exp9(inc[0], inc[1], inc[2])));
                }
                final float[] Rn = Rabs;
                if (System.getenv("ABSROT_DBG") != null) {
                    System.out.printf(Locale.US,
                            "  [absrot] k=%d |prior|max=%.3f det(prior)=%.4f inc=%.4f° |Rabs|max=%.3f det(Rabs)=%.4f%n",
                            k, maxAbs(rotOf(st.prior)), det3(rotOf(st.prior)),
                            Math.toDegrees(Math.sqrt(inc[0] * inc[0] + inc[1] * inc[1] + inc[2] * inc[2])),
                            maxAbs(Rabs), det3(Rabs));
                }
                hint[0] = Rn[0]; hint[1] = Rn[1]; hint[2] = Rn[2];
                hint[4] = Rn[3]; hint[5] = Rn[4]; hint[6] = Rn[5];
                hint[8] = Rn[6]; hint[9] = Rn[7]; hint[10] = Rn[8];
            }
            if (Stitch.depthScale) {
                final float al = st.lastDepthAlpha;
                if (al == al && al > 0f) {
                    alphaSum += al; alphaN++;
                    if (al < alphaLo) alphaLo = al;
                    if (al > alphaHi) alphaHi = al;
                }
            }
            if (dumpAt.contains(k)) {
                try {
                    final String nm = String.format(Locale.US, "map-k%04d-off.bin", k);
                    final int nb2 = st.tsdf.dumpMap(new java.io.File(dir, nm));
                    System.out.printf(Locale.US, "  [dumpat] k=%d → %s（%d 块）%n", k, nm, nb2);
                } catch (java.io.IOException e) {
                    System.out.printf(Locale.US, "  [dumpat] k=%d 失败：%s%n", k, e.getMessage());
                }
            }
            if (audit != null) {
                // 这一帧**实际喂给 ICP** 的陀螺增量：log(R_priorᵀ · R_hint)（相机系，弧度）。
                // 与 App 侧从 frames.csv 反解 P = R_out[k-1]ᵀ·R_hint[k] 是同一个量。
                // ⚠️ k=0 没有"上一帧"，且走的是 recPose 分支（hint 是世界位姿）⇒ 写 0，
                //    别让它进统计（否则 log 出一个 100° 的假值）。
                double wx = 0, wy = 0, wz = 0;
                if (hint != null && k > 0) {
                    final float[] R0 = rotOf(st.prior), R1 = rotOf(hint);
                    final float[] d = new float[9];
                    for (int r = 0; r < 3; r++) {
                        for (int c = 0; c < 3; c++) {
                            float acc = 0f;
                            for (int j = 0; j < 3; j++) acc += R0[j * 3 + r] * R1[j * 3 + c];
                            d[r * 3 + c] = acc;
                        }
                    }
                    final double[] rv = rotVecOf(d);
                    wx = rv[0]; wy = rv[1]; wz = rv[2];
                }
                audit.printf(Locale.US, "%d,%.6f,%.6f,%.6f,%.6f%n", k, wx, wy, wz,
                        Math.sqrt(wx * wx + wy * wy + wz * wz));
            }
            if (imgPrior) {
                // 🔴 和手机**共用同一份** FlowPrior（src/com/dsh/scan/FlowPrior.java），
                //    免得"离线量出来有用、上机又是另一套实现"。
                final int base = k * n * n;
                for (int i = 0; i < n * n; i++) gk[i] = (base + i < gray.length) ? (gray[base + i] & 0xff) : 0f;
                final int[] sh = flow.shift(gk);
                if (sh != null) {
                    if (hint == null) hint = st.prior.clone();
                    final float[] zc = new float[n * n];
                    for (int i = 0; i < n * n; i++) zc[i] = inv[i] > 1e-5f ? 1f / (st.s * inv[i]) : 0f;
                    FlowPrior.applyTo(hint, sh[0], sh[1], median(zc), fs.get(k), PoseGuard.MAX_FRAME_T);
                }
            }
            final long t0 = System.nanoTime();
            st.push(inv, n, n, fs.get(k) * fScale, cx, cy, rgb, hint);
            sumMs += (System.nanoTime() - t0) / 1e6;
            tags.merge(st.lastTag, 1, Integer::sum);
            if (st.lastFused) {
                fused++;
                corr.add(st.tracker.lastCorrMm);
                estN += st.tsdf.lastEstN;
                estSum += st.tsdf.lastEstMoveSum * 1000.0;
            }
            pos.add(new double[]{st.prior[3], st.prior[7], st.prior[11]});
            /**
             * 🔴 **位姿 dump 必须在 {@code st.push()} 之后**（2026-12-13 夜改）。
             *
             * <p>原来这段在前，于是 {@code dump[k]} 写的是 **{@code out[k-1]}**（第 0 帧写的是
             * 初始先验 = 单位矩阵）。后果不是"差一点"：拿它对真值算 ATE，会凭空多出**一整帧的运动**
             * ——模拟台架上每一帧都多出 ≈2.7°，看起来像"管线从第一步就歪"，
             * 而实际是**测量工具错开了一帧**。真机上同样，`rejudge`/`pose_check`/`wall_probe`
             * 全都吃了这个偏移。
             */
            if (posePath != null) {
                if (poseWriter == null) {
                    poseWriter = new java.io.PrintWriter(new java.io.OutputStreamWriter(
                            new java.io.FileOutputStream(posePath), "UTF-8"));
                }
                final StringBuilder sb = new StringBuilder();
                sb.append(k);
                for (int q = 0; q < 16; q++) sb.append(' ').append(String.format(Locale.US, "%.6f", st.prior[q]));
                poseWriter.println(sb);
            }
            if (csvOut != null) {
                // 与手机 frames.csv 的四列同义：tag / fused / inlier / corrMm（都是这一帧自己的量）
                csvOut.printf(Locale.US, "%d,%s,%d,%.4f,%.3f%n", k, st.lastTag,
                        st.lastFused ? 1 : 0, st.tracker.inlier, st.tracker.lastCorrMm);
            }
            if (table) {
                System.out.printf(Locale.US, "  %-3d %-12s fused=%d w=%d cov=%.2f inl=%.2f corr=%.0fmm blocks=%d out=%.1f/%.1f%%%n",
                        k, st.lastTag, st.lastFused ? 1 : 0, st.lastFrameW, st.lastCoverage,
                        st.tracker.inlier, st.tracker.lastCorrMm, st.tsdf.blockCount(),
                        filt.outLoPct * 100, filt.outHiPct * 100);
            }
        }

        if (audit != null) {
            audit.flush();
            audit.close();
            System.out.println("  已写陀螺增量审计 " + auditPath);
        }
        if (csvOut != null) {
            csvOut.flush();
            csvOut.close();
            System.out.println("  已写逐帧对拍 CSV " + csvPath);
        }

        // ── 结论 ──
        double path = 0;
        for (int i = 1; i < pos.size(); i++) {
            final double[] p = pos.get(i), q = pos.get(i - 1);
            path += Math.sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1])
                    + (p[2] - q[2]) * (p[2] - q[2]));
        }
        final double[] lo = {1e9, 1e9, 1e9}, hi = {-1e9, -1e9, -1e9};
        for (double[] p : pos) {
            for (int j = 0; j < 3; j++) { lo[j] = Math.min(lo[j], p[j]); hi[j] = Math.max(hi[j], p[j]); }
        }
        System.out.printf(Locale.US, "%n── 结果 ──%n");
        System.out.printf(Locale.US, "  融合 %d / %d 帧，块 %d，耗时 %.0f ms/帧%n",
                fused, nf, st.tsdf.blockCount(), sumMs / Math.max(1, nf));
        if (poseWriter != null) { poseWriter.flush(); poseWriter.close(); }
        System.out.printf(Locale.US, "  轨迹：累计 %.2f m，范围 x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f]%n",
                path, lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]);
        System.out.printf(Locale.US, "  朝向最大偏离 %.1f°（与第 0 帧比）%s%n",
                maxHeadingDeg, absRot ? "  [--absrot 累积旋转]" : "");
        System.out.printf(Locale.US,
                "  开关：absrot=%s gyrobias=%s gyrofromimu=%s flowPrimary=%s flowPose=%s depthScale=%s depthBias=%s mapAgree=%.3f axisDepth=%s orthoPose=%s maxDepth=%.2f%n",
                absRot, gyroBias, gyroFromImu, Stitch.flowPrimary, Stitch.flowPose,
                Stitch.depthScale, Stitch.depthBiasFix, Stitch.mapAgreeMm,
                Stitch.axisIntoDepth, Stitch.orthoPose, Stitch.maxFuseDepth);
        if (alphaN > 0) {
            System.out.printf(Locale.US, "  深度尺度 α：中位 %.3f  范围 [%.3f, %.3f]（%d 帧，1.0 = 没改）%n",
                    alphaSum / alphaN, alphaLo, alphaHi, alphaN);
        }
        if (!corr.isEmpty()) {
            final ArrayList<Float> c2 = new ArrayList<>(corr);
            java.util.Collections.sort(c2);
            System.out.printf(Locale.US, "  ICP 修正中位 %.0f mm（p90 %.0f）%n",
                    c2.get(c2.size() / 2), c2.get((int) (c2.size() * 0.9)));
        }
        if (estN > 0) {
            System.out.printf(Locale.US, "  已建立体素被拖动 %d 个，平均 %.1f mm%n", (long) estN, estSum / estN);
        }
        System.out.println("  帧类型：" + new java.util.TreeMap<>(tags));
        if (imgPrior) System.out.printf(Locale.US, "  视差闸挡掉 %d 帧（相关峰不够突出）%n", flow.rejected);

        final Cloud c = st.tsdf.extract(400000, 3);
        if (c.n >= 200) {
            float lx = Float.MAX_VALUE, hx = -Float.MAX_VALUE, ly = Float.MAX_VALUE, hy = -Float.MAX_VALUE,
                    lz = Float.MAX_VALUE, hz = -Float.MAX_VALUE;
            for (int i = 0; i < c.n; i++) {
                lx = Math.min(lx, c.x[i]); hx = Math.max(hx, c.x[i]);
                ly = Math.min(ly, c.y[i]); hy = Math.max(hy, c.y[i]);
                lz = Math.min(lz, c.z[i]); hz = Math.max(hz, c.z[i]);
            }
            System.out.printf(Locale.US, "  地图 %d 点，尺寸 %.2f × %.2f × %.2f 米%n",
                    c.n, hx - lx, hy - ly, hz - lz);
        }
        if (dump) {
            final File out = new File(dir, "map-refilter.bin");
            final int nb = st.tsdf.dumpMap(out);
            System.out.println("  已写 " + out + "（" + nb + " 块）");
        }
    }

    /** `--lag` 的索引换算：把 {@code k+lag} 夹进 [0, size-1]（越界就夹到最近一帧）。 */
    private static int lagIdx(int size, int k) {
        if (size <= 0) return 0;
        return k < 0 ? 0 : (k >= size ? size - 1 : k);
    }

    /** 从 16 float 位姿里取 3×3 旋转（行优先）。 */
    private static float[] rotOf(float[] p) {        return new float[]{p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10]};
    }

    /** 3×3 乘 3×3（行优先）。 */
    private static float[] mul3(float[] a, float[] b) {
        final float[] o = new float[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
            }
        }
        return o;
    }

    /** 两个旋转之间的夹角（度）：acos((tr(AᵀB)−1)/2)，主值 0~180°。 */    private static double angleDegBetween(float[] a, float[] b) {
        double tr = 0;
        for (int q = 0; q < 3; q++) {
            tr += a[q * 3] * b[q * 3] + a[q * 3 + 1] * b[q * 3 + 1] + a[q * 3 + 2] * b[q * 3 + 2];
        }
        final double c = Math.max(-1.0, Math.min(1.0, (tr - 1) / 2));
        return Math.toDegrees(Math.acos(c));
    }

    /** 3×3 里绝对值最大的元素（诊断用：正常旋转应恒 ≤ 1.0001）。 */
    private static float maxAbs(float[] m) {
        float mx = 0;
        for (int i = 0; i < 9; i++) mx = Math.max(mx, Math.abs(m[i]));
        return mx;
    }

    /** 3×3 行列式（诊断用：正常旋转恒 ≈ 1）。 */
    private static float det3(float[] m) {
        return m[0] * (m[4] * m[8] - m[5] * m[7])
                - m[1] * (m[3] * m[8] - m[5] * m[6])
                + m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    /**
     * Gram-Schmidt 正交化（行向量）。{@code --absrot} 累积几十步后必须收一次，
     * 否则浮点误差会让它慢慢偏离 SO(3)——而 {@code Tsdf.integrate} 对"不是旋转"的基向量
     * 极其敏感（见 absrot 那段注释里的 det=1.5624 / fwd=1e34 记录）。
     */
    private static float[] orthonormalize3(float[] m) {
        final float[] a = {m[0], m[1], m[2]};
        final float[] b = {m[3], m[4], m[5]};
        float n = (float) Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if (n < 1e-12f) return new float[]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        a[0] /= n; a[1] /= n; a[2] /= n;
        final float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        b[0] -= d * a[0]; b[1] -= d * a[1]; b[2] -= d * a[2];
        n = (float) Math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        if (n < 1e-12f) return new float[]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        b[0] /= n; b[1] /= n; b[2] /= n;
        return new float[]{
                a[0], a[1], a[2],
                b[0], b[1], b[2],
                a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    }

    /**
     * 取第 k 帧要进滤波/建图的逆深度（任务 D/F 追加，v0.11.10）。
     *
     * <p>两种来源：前 {@code rawFrames} 帧用**网络原始**的 {@code rawinv.f32}（可以重跑滤波）；
     * 之后，若新录制把 raw 截断了（{@code filtered != null}），退回手机上**已滤波**的
     * {@code inv.f32}。都没有时（老录制）就按 {@code raw} 原本的编码读。
     */
    private static void recInv(byte[] raw, boolean rawIsF32, int rawFrames, byte[] filtered,
                               int n, int k, float[] out) {
        if (k < rawFrames || filtered == null) Rec.readInv(raw, rawIsF32, n, k, 20000f, out);
        else Rec.readInv(filtered, true, n, k, 20000f, out);
    }

    // ═══════════════════ 任务 B 追加：陀螺判据的离线等价实现 ═══════════════════

    /**
     * **整条 IMU 流走一遍 {@link GyroStill}**，返回每一帧的相机系旋转增量
     * {@code deltas[k*3..k*3+2]}（弧度），语义与 {@code Imu.applyTo} 取走的 {@code takenR} 一致。
     *
     * <p>与 App 逐行同构：每个样本先 {@code GyroStill.step}（判静/零偏/死区），
     * 该积分的就 {@code R ← R·exp(camSign·w·dt)}；到帧取帧时刻 {@code tCamMs[k]} 就取走 {@code log R}。
     * 时间轴用 {@code tCamMs}（**取帧时刻**，不是处理完的时刻）—— 与 {@code Imu.applyTo} 在
     * {@code MainActivity} 里被调用的位置一致。
     */
    private static float[] gyroDeltasByStill(File dir, java.util.List<Double> tcam, int nf) throws IOException {
        // ── 事件流：gyro / linear / gravity 各占一行，按时间排序（判据要按真实顺序吃）──
        final java.util.ArrayList<double[]> ev = new java.util.ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "imu.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 10) continue;
                final double t = Long.parseLong(c[0].trim()) * 1e-9;
                if (!"NaN".equals(c[1]) && !c[1].isEmpty()) {
                    ev.add(new double[]{t, 0, Double.parseDouble(c[1]), Double.parseDouble(c[2]), Double.parseDouble(c[3])});
                } else if (!"NaN".equals(c[7]) && !c[7].isEmpty()) {
                    ev.add(new double[]{t, 1, Double.parseDouble(c[7]), Double.parseDouble(c[8]), Double.parseDouble(c[9])});
                } else if (!"NaN".equals(c[4]) && !c[4].isEmpty()) {
                    ev.add(new double[]{t, 2, Double.parseDouble(c[4]), Double.parseDouble(c[5]), Double.parseDouble(c[6])});
                }
            }
        }
        ev.sort((p, q) -> Double.compare(p[0], q[0]));

        final GyroStill st = new GyroStill();
        st.reset();
        final float[] pend = new float[9];
        final float[] stepOut = new float[4];
        final float[] deltas = new float[nf * 3];
        setIdentity9(pend);
        int closed = 0;                    // 已经封口的边界（deltas[closed] 已写入）
        final int nt = Math.min(nf, tcam.size());
        for (double[] e : ev) {
            final double t = e[0];
            while (closed + 1 < nt && t > tcam.get(closed + 1)) {
                storeRotVec(deltas, closed + 1, pend);
                setIdentity9(pend);
                closed++;
            }
            if (closed + 1 >= nt) break;
            if ((int) e[1] == 0) {
                if (st.step((long) (t * 1e9), (float) e[2], (float) e[3], (float) e[4], stepOut) == 1) {
                    // R ← R · exp(camSign · w · dt)，与 Imu.step 同构
                    final float dt = stepOut[0];
                    final float px = GyroStill.camSign(0) * stepOut[1] * dt;
                    final float py = GyroStill.camSign(1) * stepOut[2] * dt;
                    final float pz = GyroStill.camSign(2) * stepOut[3] * dt;
                    final float[] eps = exp9(px, py, pz);
                    mulInPlace(pend, eps);
                }
            } else if ((int) e[1] == 1) {
                st.onGravity((float) e[2], (float) e[3], (float) e[4]);
            } else {
                st.onLinear((float) Math.sqrt(e[2] * e[2] + e[3] * e[3] + e[4] * e[4]));
            }
        }
        while (closed + 1 < nt) {
            storeRotVec(deltas, closed + 1, pend);
            setIdentity9(pend);
            closed++;
        }
        System.out.printf(Locale.US,
                "  gyrobias：样本 %d，参与积分 %d（%.1f%% 被吃），积分时长 %.2f s，零偏 (%+.4f,%+.4f,%+.4f) rad/s，已标定=%s%n",
                st.nTotal, st.nIntegrated, 100.0 * st.suppressedFrac(), st.integratedSec,
                st.bias[0], st.bias[1], st.bias[2], st.calibrated);
        return deltas;
    }

    /** 把 3×3 累加器的旋转向量写进 {@code out[k*3..]}。 */
    private static void storeRotVec(float[] out, int k, float[] R9) {
        final double[] rv = rotVecOf(R9);
        out[k * 3] = (float) rv[0];
        out[k * 3 + 1] = (float) rv[1];
        out[k * 3 + 2] = (float) rv[2];
    }

    /** 3×3 → 旋转向量（弧度）：借 {@link GyroPrior#rotVec} 同一套数学。 */
    private static double[] rotVecOf(float[] R9) {
        final float[] T = new float[16];
        T[0] = R9[0]; T[1] = R9[1]; T[2] = R9[2];
        T[4] = R9[3]; T[5] = R9[4]; T[6] = R9[5];
        T[8] = R9[6]; T[9] = R9[7]; T[10] = R9[8];
        T[15] = 1f;
        final double[] rv = new double[3];
        GyroPrior.rotVec(T, rv);
        return rv;
    }

    /** {@code T ← T · exp([p]×)}（右乘，与 {@code Imu.applyRotation} 同构，只动旋转块）。 */
    private static void rightMulRotVec(float[] T, float px, float py, float pz) {
        final float[] e = exp9(px, py, pz);
        final float r00 = T[0], r01 = T[1], r02 = T[2];
        final float r10 = T[4], r11 = T[5], r12 = T[6];
        final float r20 = T[8], r21 = T[9], r22 = T[10];
        T[0] = r00 * e[0] + r01 * e[3] + r02 * e[6];
        T[1] = r00 * e[1] + r01 * e[4] + r02 * e[7];
        T[2] = r00 * e[2] + r01 * e[5] + r02 * e[8];
        T[4] = r10 * e[0] + r11 * e[3] + r12 * e[6];
        T[5] = r10 * e[1] + r11 * e[4] + r12 * e[7];
        T[6] = r10 * e[2] + r11 * e[5] + r12 * e[8];
        T[8] = r20 * e[0] + r21 * e[3] + r22 * e[6];
        T[9] = r20 * e[1] + r21 * e[4] + r22 * e[7];
        T[10] = r20 * e[2] + r21 * e[5] + r22 * e[8];
    }

    /** Rodrigues（与 {@code Imu.exp} 同式）。 */
    private static float[] exp9(float wx, float wy, float wz) {
        final float th2 = wx * wx + wy * wy + wz * wz;
        final float a, b;
        if (th2 < 1e-12f) { a = 1f; b = 0.5f; } else {
            final float th = (float) Math.sqrt(th2);
            a = (float) (Math.sin(th) / th);
            b = (float) ((1.0 - Math.cos(th)) / th2);
        }
        final float c = 1f - b * th2;
        final float xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final float xy = wx * wy, xz = wx * wz, yz = wy * wz;
        return new float[]{
                c + b * xx, -a * wz + b * xy, a * wy + b * xz,
                a * wz + b * xy, c + b * yy, -a * wx + b * yz,
                -a * wy + b * xz, a * wx + b * yz, c + b * zz};
    }

    /** 行优先 3×3 的 {@code A ← A · B}。 */
    private static void mulInPlace(float[] A, float[] B) {
        final float[] r = new float[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float acc = 0f;
                for (int q = 0; q < 3; q++) acc += A[i * 3 + q] * B[q * 3 + j];
                r[i * 3 + j] = acc;
            }
        }
        System.arraycopy(r, 0, A, 0, 9);
    }

    private static void setIdentity9(float[] R) {
        R[0] = 1f; R[1] = 0f; R[2] = 0f;
        R[3] = 0f; R[4] = 1f; R[5] = 0f;
        R[6] = 0f; R[7] = 0f; R[8] = 1f;
    }

    private static float median(float[] v) {
        final float[] c = new float[v.length];
        int m = 0;
        for (float x : v) if (x > 0) c[m++] = x;
        if (m == 0) return 0f;
        java.util.Arrays.sort(c, 0, m);
        return c[m / 2];
    }

    /** 用 gray.u8 造一张 ARGB（引导滤波与运动分数只吃亮度，够用）。 */
    /**
     * 填一帧颜色：有 {@code rgb.u16}（v0.11.16 起录制的 RGB565）就用真彩色，
     * 否则退回灰度（老录制只有 gray.u8）。**带颜色的重建靠这一行**。
     */
    private static void fillRgb(byte[] gray, byte[] rgb565, int k, int n, int[] rgb) {
        final int base = k * n * n;
        if (rgb565 != null && (base + n * n) * 2 <= rgb565.length) {
            final int b2 = base * 2;
            for (int i = 0; i < n * n; i++) {
                final int v = (rgb565[b2 + i * 2] & 0xff) | ((rgb565[b2 + i * 2 + 1] & 0xff) << 8);
                final int r = ((v >> 11) & 0x1f) * 255 / 31;
                final int g = ((v >> 5) & 0x3f) * 255 / 63;
                final int bl = (v & 0x1f) * 255 / 31;
                rgb[i] = 0xff000000 | (r << 16) | (g << 8) | bl;
            }
            return;
        }
        for (int i = 0; i < n * n; i++) {
            final int v = (base + i < gray.length) ? (gray[base + i] & 0xff) : 0;
            rgb[i] = 0xff000000 | (v << 16) | (v << 8) | v;
        }
    }
}
