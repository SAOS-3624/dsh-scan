package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Locale;

/**
 * 真机录制的**电脑重放台架**。
 *
 * <p>用法：`java -cp <out> Replay <录制目录> [--no-hint]`
 *
 * <p>录制目录由 App 的「录制」按钮产生（`dump/rec-<时间戳>/`），内容是：
 * <ul>
 *   <li>{@code meta.txt}：w / h / invScale</li>
 *   <li>{@code frames.csv}：每帧的 k, tNs, f, hint[16], out[16], tag, inlier, corrMm, ...</li>
 *   <li>{@code inv.u16}：逐帧 n² 个小端 uint16（inv × invScale）</li>
 *   <li>{@code imu.csv}：原始陀螺/加速度计（可选，目前只做统计）</li>
 * </ul>
 *
 * <p>它做两件事：
 * <ol>
 *   <li><b>保真校验</b>：用录制里的 `inv + hint` 重跑 {@code Stitch.push}，把结果和 App 当时
 *       输出的位姿逐帧比较。差值应当 ≈ 0 —— 不 ≈ 0 就说明"我改的代码"和"手机上跑的"不是一回事，
 *       那么后面所有的对比都没有意义。**这一步先过，才看质量。**</li>
 *   <li><b>质量评估**（没有真值也能用）：
 *       <ul>
 *         <li>主要平面（按法向分簇）的拟合 RMS：面越糊越大，单位 mm；</li>
 *         <li>轨迹长度、逐帧位移/转角的分布（抖不抖）；</li>
 *         <li>把点云画成 `replay-top.png` / `replay-side.png`（PPM），
 *             **和用户拍的屏幕照片直接对照**。</li>
 *       </ul></li>
 * </ol>
 */
final class Replay {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: Replay <录制目录> [--no-hint]");
            return;
        }
        final File dir = new File(a[0]);
        boolean useHint = true;
        /**
         * `--oracle`：用**录制里输出的位姿**（= 当时管线认为的位姿）的**旋转**当先验，
         * 平移仍取上一帧。用途是回答"旋转先验是不是瓶颈"：
         * 如果 oracle 明显更好 ⇒ 陀螺先验（或它的映射）确实是问题；
         * 如果 oracle 和陀螺差不多 ⇒ 先验没问题，别再往这条路上改。
         */
        boolean oracle = false;
        /** `--table`：打印逐帧的决策与地图改动量（v0.11.2 起录制才有这些列）。 */
        boolean table = false;
        /** `--verify`：逐帧对拍内部量（inlier / 修正量 / 块数 / tag），定位分叉源头。 */
        boolean verify = true;
        /** `--follow`：把录制里手机**输出的位姿**直接当先验（跟轨迹用，A/B 融合策略时更稳）。 */
        boolean follow = false;
        /**
         * `--nometa`：**不**回放录制里的配置快照（用代码默认值）。
         *
         * <p>默认是回放 —— 因为不回放时 {@code Stitch.voxelM} 是 50 mm 而手机跑的是 25 mm，
         * 第 0 帧块数就 26 vs 82，保真从第一帧起就废了（见 {@link Rec#applyMeta}）。
         * 保留这个开关只为"证明差异来自配置"这一件事。
         */
        boolean useMeta = true;
        int firstInl = -1, firstMm = -1, firstDeg = -1, firstBlk = -1, firstTag = -1;
        for (int i = 1; i < a.length; i++) {
            if ("--no-hint".equals(a[i])) useHint = false;
            if ("--oracle".equals(a[i])) oracle = true;
            if ("--table".equals(a[i])) table = true;
            if ("--no-verify".equals(a[i])) verify = false;
            if ("--follow".equals(a[i])) follow = true;
            if ("--nometa".equals(a[i])) useMeta = false;
        }

        // ── meta ──
        int n = 0;
        float invScale = 20000f;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                int eq = ln.indexOf('=');
                if (eq < 0) continue;
                String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("invScale".equals(k)) invScale = Float.parseFloat(v);
            }
        }
        if (n <= 0) { System.out.println("meta.txt 里没有 w"); return; }
        /**
         * 🔴 **主点必须和手机一致**。手机传的是 {@code ctr = (n-1)/2}（159.5），
         * 老代码这里写死 {@code n*0.5f}（160）⇒ 差半个像素 ⇒ 重放出来的每条光线都偏一点，
         * 而 ICP 是闭环，误差会一路放大（shelf2 实测：首次分叉第 2 帧、位置差 350 mm）。
         * 老录制（recFormat<2）的 meta 里 cx/cy 是 0 或 n/2，都不可信 ⇒ 一律回落到 (n-1)/2。
         */
        float cx = Rec.metaF(dir, "cx", 0f), cy = Rec.metaF(dir, "cy", 0f);
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;
        for (int i = 1; i < a.length - 1; i++) {
            if ("--cx".equals(a[i])) cx = Float.parseFloat(a[i + 1]);
            if ("--cy".equals(a[i])) cy = Float.parseFloat(a[i + 1]);
        }
        System.out.printf(Locale.US, "  主点 cx=%.2f cy=%.2f（手机用 (n-1)/2=%.1f）%n",
                cx, cy, (n - 1) * 0.5f);

        // ── frames.csv ──
        ArrayList<float[]> hints = new ArrayList<>(), outs = new ArrayList<>();
        ArrayList<Float> fs = new ArrayList<>();
        ArrayList<String> tags = new ArrayList<>();
        ArrayList<Float> inls = new ArrayList<>();
        ArrayList<Float> scales = new ArrayList<>();
        ArrayList<String> csvCorr = new ArrayList<>();
        /** 每帧原始 csv 行（`--table` 用；老录制只有前 15 列也照样能打）。 */
        ArrayList<String[]> rows = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();                                  // 表头
            String ln;
            while ((ln = r.readLine()) != null) {
                String[] c = ln.split(",", -1);
                if (c.length < 6) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                hints.add(Rec.vecOrNull(c[3]));            // 🔴 "-" = 手机当时**没有**先验（null）
                outs.add(Rec.vecOrNull(c[4]));
                tags.add(c[5]);
                inls.add(c.length > 6 ? parseF(c[6]) : 0f);
                scales.add(c.length > 9 ? parseF(c[9]) : 0f);
                csvCorr.add(c.length > 7 ? c[7] : "0");
                rows.add(c);
            }
        }
        final int frames = outs.size();
        if (frames == 0) { System.out.println("没有帧"); return; }

        // ── inv ──
        final boolean f32 = Rec.hasF32(dir);
        final int per = Rec.perFrame(n, f32);
        byte[] all = Rec.invBytes(dir);
        final int avail = Rec.framesIn(all, n, f32);
        final int use = Math.min(frames, avail);
        System.out.printf(Locale.US, "录制 %s: %d 帧(csv) / %d 帧(inv) / %d² / invScale=%.0f / inv=%s%n",
                dir.getName(), frames, avail, n, invScale, f32 ? "f32 原样" : "u16 量化 ⚠");
        if (use < frames) System.out.println("  ⚠ inv 比 csv 少，按较少的来");
        if (!f32) {
            System.out.println("  ⚠ 这份录制只有 u16 量化版 inv：重放和手机**不是同一条轨迹**，"
                    + "保真数字只能当下限看（v0.11.2 起录 f32）。");
        }

        // ── 候选陀螺轴向映射（`--gyroMap <0..47>`：6 种轴置换 × 8 种符号）──
        final int[][] PERMS = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        int mapId = -1;
        for (int i = 1; i < a.length - 1; i++) if ("--gyroMap".equals(a[i])) mapId = Integer.parseInt(a[i + 1]);
        if (mapId >= 0) useHint = false;                 // 改用自己重建的先验
        final int[] mp = PERMS[(mapId < 0 ? 0 : mapId) / 8];
        final int[] sg = new int[3];
        if (mapId >= 0) for (int j = 0; j < 3; j++) sg[j] = (((mapId % 8) >> j) & 1) == 0 ? 1 : -1;
        // 读 imu.csv（陀螺行）
        ArrayList<long[]> gt = new ArrayList<>();
        ArrayList<float[]> gv = new ArrayList<>();
        if (mapId >= 0) {
            try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "imu.csv")))) {
                r.readLine();
                String ln;
                while ((ln = r.readLine()) != null) {
                    String[] c = ln.split(",", -1);
                    if (c.length < 4 || "NaN".equals(c[1]) || c[1].isEmpty()) continue;
                    gt.add(new long[]{Long.parseLong(c[0])});
                    gv.add(new float[]{Float.parseFloat(c[1]), Float.parseFloat(c[2]), Float.parseFloat(c[3])});
                }
            }
        }
        // 帧时间戳
        ArrayList<Long> ft = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                String[] c = ln.split(",", -1);
                if (c.length > 1) ft.add(Long.parseLong(c[1]));
            }
        }

        // ── 重放 ──
        /**
         * 🔴 **采样步长必须钉成录制时的值**。`Tracker.adaptStride` 读的是**墙钟耗时**，
         * 电脑比手机快得多 ⇒ 步长会走成另一条路 ⇒ 采样点不同 ⇒ 位姿不同。
         * （默认 `dsh.pinStride=2` 已经钉住了，但只要有人在手机上改了默认值，
         *   重放就会静默地换一条轨迹 —— 所以这里按录制的第 0 帧显式钉一次。）
         */
        {
            int pin = -1;
            for (String[] c : rows) {
                if (c.length > 11) { try { pin = Integer.parseInt(c[11].trim()); } catch (Exception ignore) { } }
                if (pin > 0) break;
            }
            if (pin > 0) System.setProperty("dsh.pinStride", String.valueOf(pin));
        }
        // 🔴 配置快照必须在 new Stitch 之前回放（体素/截断在构造函数里读一次）
        if (useMeta) {
            final int mh = Rec.applyMeta(dir);
            System.out.printf(Locale.US, "  配置快照：应用了 %d 项（voxel=%.3f trunc=%.3f drop=%s "
                            + "depthScale=%s depthField=%s clampR=%s）%s%n",
                    mh, Stitch.voxelM, Stitch.truncM, Stitch.dropImpossible,
                    Stitch.depthScale, Stitch.depthField, Stitch.clampRotation,
                    mh == 0 ? "⚠ 老录制没有 st.* 快照，用代码默认值" : "");
        } else {
            System.out.printf(Locale.US, "  ⚠ --nometa：用代码默认值（voxel=%.3f trunc=%.3f）跑——只为对照%n",
                    Stitch.voxelM, Stitch.truncM);
        }
        Stitch st = new Stitch(n);
        /**
         * 🔴 **必须用录制里的尺度起点**。App 是 `stitcher.start(1/(2.5·p50))` 起手的，
         * 而 `new Stitch(n)` 默认 s=1 —— 差 5 倍的话，深度会全被放到 0.5 m 以内，
         * 地图只剩一个体素块、提取 0 点（第一次重放真机数据就是这个现象：1 块 / 0 点）。
         */
        if (!scales.isEmpty() && scales.get(0) > 0) {
            st.s = scales.get(0);
            System.out.printf(Locale.US, "  起始尺度 s=%.4f（取自录制的第 0 帧）%n", st.s);
        }
        final float[] inv = new float[n * n];
        double maxDp = 0, maxDr = 0, sumMs = 0;
        float[] prevOut = null;
        int firstDiverge = -1;
        final ByteBuffer bb = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN);
        StringBuilder path = new StringBuilder();
        for (int k = 0; k < use; k++) {
            Rec.readInv(all, f32, n, k, invScale, inv);
            final float f = fs.get(k);
            long t0 = System.nanoTime();
            float[] hint = st.prior.clone();
            if (follow && outs.get(k) != null) {
                // 跟着手机当时输出的位姿走：先验 = 手机那帧的位姿
                hint = outs.get(k);
            } else if (oracle) {
                // 旋转取"这一帧最终解出来的旋转"，平移取上一帧 ⇒ 完美旋转 + 零平移先验
                System.arraycopy(outs.get(k), 0, hint, 0, 12);
                hint[3] = st.prior[3];
                hint[7] = st.prior[7];
                hint[11] = st.prior[11];
                hint[15] = 1f;
            } else if (useHint) {
                // 🔴 null 必须原样传下去：手机上"没有先验"就是"沿用上一帧位姿"，
                //    老代码把它换成了单位矩阵（相机瞬移回原点）。
                hint = hints.get(k);
            } else if (mapId >= 0) {
                // 用 imu.csv + 候选映射重建先验：hint = prior ∘ exp(Σ ω_map·dt)
                double wx = 0, wy = 0, wz = 0;
                if (k > 0 && k < ft.size()) {
                    // 注意：这里不能叫 t0/t1 —— 外层同名局部变量（计时用）已在方法作用域里，
                    // Java 不允许局部变量遮蔽。编译期就会报"已在 main 中定义"。
                    final long ta = ft.get(k - 1), tb = ft.get(k);
                    for (int j = 0; j < gt.size(); j++) {
                        final long ts = gt.get(j)[0];
                        if (ts < ta || ts >= tb) continue;
                        final long dt = (j + 1 < gt.size()) ? (gt.get(j + 1)[0] - ts) : (tb - ts);
                        if (dt <= 0 || dt > 200_000_000L) continue;      // 丢单帧间隔太大的样本
                        final float[] w = gv.get(j);
                        wx += w[mp[0]] * sg[0] * dt / 1e9;
                        wy += w[mp[1]] * sg[1] * dt / 1e9;
                        wz += w[mp[2]] * sg[2] * dt / 1e9;
                    }
                }
                final double th = Math.sqrt(wx * wx + wy * wy + wz * wz);
                if (th > 1e-7) {
                    final double ax = wx / th, ay = wy / th, az = wz / th;
                    final double c = Math.cos(th), s0 = Math.sin(th), v = 1 - c;
                    final double[] R = {
                            c + ax * ax * v, ax * ay * v - az * s0, ax * az * v + ay * s0,
                            ay * ax * v + az * s0, c + ay * ay * v, ay * az * v - ax * s0,
                            az * ax * v - ay * s0, az * ay * v + ax * s0, c + az * az * v};
                    final float[] h2 = st.prior.clone();
                    for (int r0 = 0; r0 < 3; r0++) {
                        for (int c0 = 0; c0 < 3; c0++) {
                            double acc = 0;
                            for (int q = 0; q < 3; q++) acc += st.prior[r0 * 4 + q] * R[q * 3 + c0];
                            h2[r0 * 4 + c0] = (float) acc;
                        }
                    }
                    hint = h2;
                }
            }
            st.push(inv, n, n, f, cx, cy, null, hint);
            sumMs += (System.nanoTime() - t0) / 1e6;

            /**
             * 🔴 **逐帧内部量对拍**（比位姿距离锋利得多）。
             *
             * <p>为什么需要：位姿差是"结果"，等它差到 5 mm 时，前面可能已经差了好几帧。
             * 录制里有手机当时每帧的 inlier / corrMm / corrDeg / 块数，重放时拿自己的同名量
             * 逐帧比，**第一个不一样的量**就指到了分叉的源头（是 ICP、还是融合、还是闸门）。
             */
            if (verify) {
                final String[] c2 = rows.get(k);
                final float rInl = parseF(col(c2, 6));
                final float rMm = parseF(col(c2, 7));
                final float rDeg = parseF(col(c2, 8));
                final int rBlk = (int) parseF(col(c2, 29));
                if (firstInl < 0 && Math.abs(st.tracker.inlier - rInl) > 2e-3f) {
                    firstInl = k;
                    System.out.printf(Locale.US, "  ⚠ 内点率首次不同 k=%d：重放 %.3f / 录制 %.3f%n",
                            k, st.tracker.inlier, rInl);
                }
                if (firstMm < 0 && Math.abs(st.tracker.lastCorrMm - rMm) > 1.0f) {
                    firstMm = k;
                    System.out.printf(Locale.US, "  ⚠ ICP 位置修正首次不同 k=%d：重放 %.2f / 录制 %.2f mm%n",
                            k, st.tracker.lastCorrMm, rMm);
                }
                if (firstDeg < 0 && Math.abs(st.tracker.lastCorrDeg - rDeg) > 0.02f) {
                    firstDeg = k;
                    System.out.printf(Locale.US, "  ⚠ ICP 转角修正首次不同 k=%d：重放 %.3f / 录制 %.3f°%n",
                            k, st.tracker.lastCorrDeg, rDeg);
                }
                if (firstBlk < 0 && c2.length > 29 && st.tsdf.blockCount() != rBlk) {
                    firstBlk = k;
                    System.out.printf(Locale.US, "  ⚠ 地图块数首次不同 k=%d：重放 %d / 录制 %d%n",
                            k, st.tsdf.blockCount(), rBlk);
                }
                if (firstTag < 0 && !st.lastTag.equals(tags.get(k))) {
                    firstTag = k;
                    System.out.printf(Locale.US, "  ⚠ 决策(tag)首次不同 k=%d：重放 %s / 录制 %s%n",
                            k, st.lastTag, tags.get(k));
                }
            }

            float[] rec = outs.get(k);
            double dp = rec == null ? 0 : dist(st.prior, rec) * 1000.0;      // mm
            double dr = rec == null ? 0 : rotDeg(st.prior, rec);
            maxDp = Math.max(maxDp, dp);
            maxDr = Math.max(maxDr, dr);
            // 第一次分叉：说明录音和重放从这一帧起不是同一条路径，后面的对比都没意义
            if (dp > 5.0 && firstDiverge < 0) {
                firstDiverge = k;
                System.out.printf(Locale.US,
                        "  ⚠ 首次分叉在 k=%d：本帧 tag=%s，重放 corr=%.1f mm / 录制 corr=%.1f mm%n",
                        k, tags.get(k), st.tracker.lastCorrMm, parseF(csvCorr.get(k)));
            }
            if (prevOut != null) path.append(String.format(Locale.US, "%.4f ", dist(st.prior, prevOut)));
            prevOut = st.prior.clone();
        }
        System.out.printf(Locale.US, "重放保真: 最大位置差 %.3f mm / 最大转角差 %.4f°  (应≈0)%n", maxDp, maxDr);
        System.out.printf(Locale.US, "耗时: %.1f ms/帧（含 raycast+ICP+融合+提取）%n", sumMs / use);

        // ── 诊断统计 ──
        int fused = 0, skipped = 0;
        java.util.HashMap<String, Integer> hist = new java.util.HashMap<>();
        double inl = 0;
        for (int k = 0; k < use; k++) {
            String t = tags.get(k);
            hist.merge(t, 1, Integer::sum);
            if (t.startsWith("跳")) skipped++; else fused++;
            inl += inls.get(k);
        }
        System.out.printf(Locale.US, "融合 %d / 跳过 %d，平均内点 %.1f%%%n", fused, skipped, inl / use * 100);
        System.out.println("  帧类型分布: " + new java.util.TreeMap<>(hist));

        // ── 平面质量（无真值：按法向分簇，看每一簇自己的平整度） ──
        Cloud c = st.tsdf.extract(400000, 3);
        if (c.n < 2000) c = st.tsdf.extract(400000, 1);   // 和 App 的兜底一致
        System.out.printf(Locale.US, "点云 %d 点 / %d 块%n", c.n, st.tsdf.blockCount());
        planeReport(c, +1, 1);   // 水平面（地面/桌）
        planeReport(c, -1, 0);   // 朝 −z 的竖直面
        planeReport(c, +1, 0);   // 朝 +x 的竖直面

        // ── 出图（和用户拍的屏幕照片对照） ──
        writePpm(new File(dir, "replay-top.ppm"), c, true);
        writePpm(new File(dir, "replay-side.ppm"), c, false);
        System.out.println("已写 " + new File(dir, "replay-top.ppm") + " / replay-side.ppm");

        // ── 逐帧表（`--table`）：录制的**决策与地图改动**，这是查"哪一帧开始把老数据弄乱"的入口 ──
        if (table) {
            System.out.println("  k  tag            fused w cov  inl%  corrMm corrDeg | new   ref   held  conf  carve carveEst | estN  estSumMm estMaxMm");
            for (int k = 0; k < use; k++) {
                final String[] c2 = rows.get(k);
                System.out.printf(Locale.US,
                        "  %-3d %-14s %s %s %s %s %s | %s %s %s %s %s %s | %s %s %s%n",
                        k, tags.get(k), col(c2, 15), col(c2, 16), col(c2, 25), col(c2, 6),
                        col(c2, 7), col(c2, 30), col(c2, 31), col(c2, 32), col(c2, 33),
                        col(c2, 34), col(c2, 35), col(c2, 36), col(c2, 37), col(c2, 38));
            }
        }
    }

    /** 取 csv 第 i 列（没有就 "-"）。 */
    private static String col(String[] c, int i) {
        return (c != null && c.length > i) ? c[i].trim() : "-";
    }

    /** 按法向选一个面，3σ 迭代剔外点后报 RMS（毫米）与点数。 */
    private static void planeReport(Cloud c, int sign, int axis) {
        ArrayList<float[]> pts = new ArrayList<>();
        for (int i = 0; i < c.n; i++) {
            float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            boolean ok;
            if (axis == 1) ok = Math.abs(ny / nn) > 0.92f;
            else ok = (sign > 0 ? nx / nn > 0.92f : nz / nn < -0.92f);
            if (ok) pts.add(new float[]{c.x[i], c.y[i], c.z[i]});
        }
        final String name = axis == 1 ? "水平面" : (sign > 0 ? "朝+x 竖面" : "朝−z 竖面");
        if (pts.size() < 200) { System.out.printf(Locale.US, "  %-10s 点太少(%d)%n", name, pts.size()); return; }
        final int key = axis == 1 ? 1 : 0;

        /**
         * 🔴 **先按"沿法向的偏移"分箱取最大簇**，再拟合。
         * 不这么做会把"地面 + 桌/箱顶"这种**同法向但不同高度**的面混在一起 ——
         * 表现是 RMS 一百多毫米、倾角二十几度（看着像建崩了，其实只是选点选错）。
         * 这个坑在 SelfTest 里踩过一次，这里一开始又踩了一次。
         */
        {
            float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
            for (float[] p : pts) {
                final float d = axisVal(p, key);
                lo = Math.min(lo, d);
                hi = Math.max(hi, d);
            }
            final int NB = 40;
            final float w = (hi - lo) / NB;
            if (w > 1e-5f) {
                int[] h = new int[NB + 1];
                for (float[] p : pts) {
                    int b = (int) ((axisVal(p, key) - lo) / w);
                    h[Math.max(0, Math.min(NB, b))]++;
                }
                int best = 0;
                for (int b = 1; b <= NB; b++) if (h[b] > h[best]) best = b;
                final float ctr = lo + (best + 0.5f) * w;
                final float tol = Math.max(0.06f, w * 1.5f);
                ArrayList<float[]> keep = new ArrayList<>();
                for (float[] p : pts) if (Math.abs(axisVal(p, key) - ctr) <= tol) keep.add(p);
                if (keep.size() >= 200) pts = keep;
            }
        }
        double[] pl = fit(pts, key);
        for (int it = 0; it < 3; it++) {
            double lim = 3 * pl[3];
            ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(res(p, pl, key)) <= lim) keep.add(p);
            if (keep.size() < 200 || keep.size() == pts.size()) break;
            pts = keep;
            pl = fit(pts, key);
        }
        System.out.printf(Locale.US, "  %-10s RMS %6.1f mm / 倾斜 %4.1f° / %,d 点%n",
                name, pl[3] * 1000, pl[4], pts.size());
    }

    /** 取"沿该面法向"的分量：key=1（水平面）取 y，否则取 z。 */
    private static float axisVal(float[] p, int key) {
        return key == 1 ? p[1] : p[2];
    }

    private static double res(float[] p, double[] pl, int key) {
        final double pred = key == 1 ? pl[0] * p[0] + pl[1] * p[2] + pl[2]
                : pl[0] * p[0] + pl[1] * p[1] + pl[2];
        final double d = key == 1 ? p[1] : p[2];
        return d - pred;
    }

    /** 最小二乘 z=a·x+b·y+c（key=1 时 y=a·x+b·z+c）。返回 {a,b,c,rms,tiltDeg}。 */
    private static double[] fit(ArrayList<float[]> pts, int key) {
        double sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sz = 0, sxz = 0, syz = 0;
        int m = pts.size();
        for (float[] p : pts) {
            final double u = p[0], v = key == 1 ? p[2] : p[1];
            final double t = key == 1 ? p[1] : p[2];
            sxx += u * u; sxy += u * v; syy += v * v; sx += u; sy += v; sz += t;
            sxz += u * t; syz += v * t;
        }
        double det = sxx * (syy * m - sy * sy) - sxy * (sxy * m - sy * sx) + sx * (sxy * sy - syy * sx);
        if (Math.abs(det) < 1e-12) return new double[]{0, 0, 0, 0, 0};
        double a = (sxz * (syy * m - sy * sy) - sxy * (syz * m - sy * sz) + sx * (syz * sy - syy * sz)) / det;
        double b = (sxx * (syz * m - sy * sz) - sxz * (sxy * m - sy * sx) + sx * (sxy * sz - syz * sx)) / det;
        double cc = (sxx * (syy * sz - syz * sy) - sxy * (sxy * sz - syz * sx) + sxz * (sxy * sy - syy * sx)) / det;
        double se = 0;
        for (float[] p : pts) {
            final double u = p[0], v = key == 1 ? p[2] : p[1];
            final double t = key == 1 ? p[1] : p[2];
            final double r = t - (a * u + b * v + cc);
            se += r * r;
        }
        return new double[]{a, b, cc, Math.sqrt(se / m), Math.toDegrees(Math.atan(Math.hypot(a, b)))};
    }

    /** 俯视/侧视 PPM（和仿真台架同一套画法，便于和用户照片对照）。 */
    private static void writePpm(File out, Cloud c, boolean top) throws Exception {
        final int W = 640, H = 480;
        int[] img = new int[W * H];
        for (int i = 0; i < img.length; i++) img[i] = 0x101418;
        for (int i = 0; i < c.n; i++) {
            double u = top ? c.x[i] : c.z[i];
            double v = top ? c.z[i] : c.y[i];
            int px = (int) (W * 0.5 + u * 90), py = (int) (H * 0.62 - v * 90);
            if (px < 0 || py < 0 || px >= W || py >= H) continue;
            img[py * W + px] = 0xE8E8E8;
        }
        java.io.FileOutputStream fo = new java.io.FileOutputStream(out);
        fo.write(("P6\n" + W + " " + H + "\n255\n").getBytes("UTF-8"));
        byte[] px = new byte[W * H * 3];
        for (int i = 0; i < img.length; i++) {
            px[i * 3] = (byte) ((img[i] >> 16) & 0xff);
            px[i * 3 + 1] = (byte) ((img[i] >> 8) & 0xff);
            px[i * 3 + 2] = (byte) (img[i] & 0xff);
        }
        fo.write(px);
        fo.close();
    }

    private static float[] vec(String s) {
        float[] v = new float[16];
        if (s == null || "-".equals(s.trim())) { v[0] = v[5] = v[10] = v[15] = 1f; return v; }
        String[] t = s.trim().split("\\s+");
        for (int i = 0; i < Math.min(16, t.length); i++) {
            try { v[i] = Float.parseFloat(t[i]); } catch (NumberFormatException ignore) { }
        }
        return v;
    }

    private static float parseF(String s) {
        try { return Float.parseFloat(s.trim()); } catch (Exception e) { return 0f; }
    }

    private static double dist(float[] a, float[] b) {
        if (a == null || b == null) return 0;
        double dx = a[3] - b[3], dy = a[7] - b[7], dz = a[11] - b[11];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    private static double rotDeg(float[] a, float[] b) {
        if (a == null || b == null) return 0;
        double tr = 0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) tr += a[i * 4 + j] * b[i * 4 + j];   // trace(AᵀB)
        return Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, (tr - 1) * 0.5))));
    }

    private static byte[] readAll(File f) throws Exception {
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] b = new byte[(int) f.length()];
            int off = 0;
            while (off < b.length) {
                int r = in.read(b, off, b.length - off);
                if (r < 0) break;
                off += r;
            }
            return b;
        }
    }
}
