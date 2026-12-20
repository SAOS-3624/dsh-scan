package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;

/**
 * **受控实验台**：只加载录制的 k=0 / k=1 两帧，用第一帧建成地图，然后拿
 * {@code tools/flow_feasibility.py} 解出的真实运动（0.5 cm / 0.5°）当先验调 {@link Tracker#track}。
 *
 * <h3>为什么要有它</h3>
 * `Refilter` 跑整段时，k=1 的"先验"是"陀螺旋转 + 上一帧位置（零平移）"，所以那 225 mm
 * 里既有"先验错"也有"ICP 错"，分不开。这里把先验换成**位移场（独立方法）量出来的真值**：
 * 真实运动只有 5 mm，一个健康的 ICP 应该几乎不动（|corr| ≈ 0~10 mm）。
 * 它一动几百毫米，就是**目标函数本身**有问题 —— 和先验无关。
 *
 * <h3>它做什么</h3>
 * <ol>
 *   <li>按 `Refilter` 的同一套顺序准备帧（rawinv → DepthFilter → s0 → 第 0 帧位姿/建图）；</li>
 *   <li>第 1 帧的深度同样准备（含分块尺度对齐，和 `Stitch.push` 一致）；</li>
 *   <li>先验 = 第 0 帧位姿 ∘ {@code exp(ω_真, t_真)}；位移场脚本的符号约定只能靠"哪个组合让 ICP 不动"来定
 *       （脚本解的是"景物的像位移"，和 ICP 的 δT 差一个符号），所以**四种符号组合都跑一遍**；</li>
 *   <li>每种**目标法向策略**（{@code -DicpNormals=1/2/3}）各跑一遍，逐轮打印
 *       残差 / 内点 / 被门限拒掉的点数 / 法向来源。</li>
 * </ol>
 *
 * <p>用法：
 * <pre>
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-a com.dsh.scan.IcpProbe .tmp/rec/v9
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-a com.dsh.scan.IcpProbe .tmp/rec/v9 --iters 5 --quiet
 * </pre>
 *
 * <p>⚠️ 它**只读**录制，不写任何文件（不碰 `.tmp/replay/out`，也不改录制目录）。
 */
final class IcpProbe {

    /** 位移场真值（k=0→1，来自 `tools/flow_feasibility.py .tmp/rec/v9 --intervals 1 --frames 0,1`）。 */
    private static final double[] OMEGA_DEG = {-0.56, +0.24, +0.41};
    private static final double[] TRANS_CM = {-0.3, +0.1, +0.5};

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: IcpProbe <录制目录> [--targetz 0.66] [--wide 3] [--quiet]");
            return;
        }
        final File dir = new File(a[0]);
        float targetZ = 0.66f, wide = 3f;
        boolean quiet = false, noAlign = false, noColor = false;
        for (int i = 1; i < a.length; i++) {
            if ("--targetz".equals(a[i]) && i + 1 < a.length) targetZ = Float.parseFloat(a[++i]);
            else if ("--wide".equals(a[i]) && i + 1 < a.length) wide = Float.parseFloat(a[++i]);
            else if ("--noalign".equals(a[i]) && i + 1 < a.length) noAlign = "1".equals(a[++i]);
            else if ("--nocolor".equals(a[i]) && i + 1 < a.length) noColor = "1".equals(a[++i]);
            else if ("--quiet".equals(a[i])) quiet = true;
        }
        Stitch.frameScaleAlign = !noAlign;
        Tracker.colorGate = !noColor;

        // ── meta ──
        final int n = (int) Rec.metaF(dir, "w", 320);
        float cx = Rec.metaF(dir, "cx", (n - 1) * 0.5f);
        float cy = Rec.metaF(dir, "cy", (n - 1) * 0.5f);
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // ── frames.csv：f / hint / 冻结区间 / 列索引 ──
        final ArrayList<Float> fs = new ArrayList<>();
        final ArrayList<float[]> hints = new ArrayList<>();
        final ArrayList<String[]> rows = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            final String[] head = r.readLine().split(",", -1);
            final HashMap<String, Integer> col = new HashMap<>();
            for (int i = 0; i < head.length; i++) col.put(head[i].trim(), i);
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 6) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                hints.add(Rec.vecOrNull(c[3]));
                rows.add(c);
            }
            if (rows.size() < 2) { System.out.println("帧数不足 2"); return; }

            // ── inv / gray ──
            final File rawF = new File(dir, "rawinv.f32");
            final boolean hasRaw = rawF.isFile() && rawF.length() > 0;
            final byte[] raw = hasRaw ? Rec.readAll(rawF) : Rec.invBytes(dir);
            if (Rec.framesIn(raw, n, hasRaw) < 2) { System.out.println("inv 只有 1 帧"); return; }
            final byte[] gray = Rec.readAll(new File(dir, "gray.u8"));
            final int gPer = n * n;

            DepthFilter.WIDE_INV = wide;
            DepthFilter.HARD_CLAMP = false;
            final DepthFilter filt = new DepthFilter(n);
            filt.smooth = false;

            // 冻结区间：和 Refilter 一样，把手机当时的 lo/hi 除以放宽倍数
            final int iLo = col.getOrDefault("fLo", -1), iHi = col.getOrDefault("fHi", -1);
            if (iLo >= 0 && iHi >= 0 && rows.get(0).length > Math.max(iLo, iHi)) {
                filt.freezeTo(Float.parseFloat(rows.get(0)[iLo].trim()) / 3f,
                        Float.parseFloat(rows.get(0)[iHi].trim()) / 3f);
            } else {
                System.out.println("  ⚠ 没有 fLo/fHi");
            }

            final float[] rawInv = new float[n * n];
            final float[] inv = new float[n * n];
            final int[] rgb = new int[n * n];

            // 第 0 帧：定 p50 → s0
            Rec.readInv(raw, hasRaw, n, 0, 20000f, rawInv);
            fillRgb(gray, 0, n, rgb);
            filt.apply(rawInv, rgb);
            if (iLo < 0) filt.freeze();
            final float s0 = 1f / (targetZ * filt.p50);
            filt.toRawInv(inv);

            System.out.printf(Locale.US, "IcpProbe %s：%d² f=%.1f cx=%.1f targetZ=%.2f p50=%.5f s0=%.4f%n",
                    dir.getName(), n, fs.get(0), cx, targetZ, filt.p50, s0);

            // ── 第 0 帧建图（走 Stitch.push，保证和 Refilter 的首帧逐位一致）──
            final Stitch st = new Stitch(n);
            st.s = s0;
            st.push(inv, n, n, fs.get(0), cx, cy, rgb, hints.get(0));
            final float[] pose0 = st.prior.clone();
            final float sUse = st.s;
            System.out.printf(Locale.US,
                    "  第 0 帧：tag=%s 融合=%d 块=%d 体素=%d s=%.4f（首帧地面定标后）%n",
                    st.lastTag, st.lastFused ? 1 : 0, st.tsdf.blockCount(), st.tsdf.liveVoxels(), sUse);

            // ── 第 1 帧深度（和 Stitch.push 一样的顺序：toDepth → 分块尺度对齐）──
            Rec.readInv(raw, hasRaw, n, 1, 20000f, rawInv);
            fillRgb(gray, 1, n, rgb);
            filt.apply(rawInv, rgb);
            filt.toRawInv(inv);
            final float[] depth = new float[n * n];
            MonoScale.toDepth(inv, sUse, depth);

            // ── 第 0 帧深度（同一份滤波，用来做两个对照）──
            final float[] inv0 = new float[n * n];
            Rec.readInv(raw, hasRaw, n, 0, 20000f, rawInv);
            filt.apply(rawInv, rgb);
            filt.toRawInv(inv0);
            final float[] depth0 = new float[n * n];
            MonoScale.toDepth(inv0, sUse, depth0);

            // ── 0b) 原始对照：**两帧实测深度直接比**（同像素，不含 raycast/地图/ICP 任何一环）
            {
                final ArrayList<Float> d = new ArrayList<>();
                for (int i = 0; i < n * n; i++) {
                    final float z0 = depth0[i], z1 = depth[i];
                    if (!(z0 > 0.3f && z0 < 8f) || !(z1 > 0.3f && z1 < 8f)) continue;
                    d.add(z1 - z0);
                }
                if (!d.isEmpty()) {
                    final ArrayList<Float> ab = new ArrayList<>(d.size());
                    double sum = 0;
                    for (int i = 0; i < d.size(); i++) { ab.add(Math.abs(d.get(i))); sum += d.get(i); }
                    java.util.Collections.sort(d);
                    java.util.Collections.sort(ab);
                    System.out.printf(Locale.US,
                            "── 0b) 两帧实测深度直接比（同像素，%d 个）：中位差%+.1fmm 中位|差|%.1fmm 均值%+.1fmm%n"
                                    + "        首帧中位深度 %.1fmm，第 1 帧 %.1fmm%n%n",
                            d.size(), d.get(d.size() / 2) * 1000, ab.get(ab.size() / 2) * 1000,
                            sum / d.size() * 1000, med(depth0) * 1000, med(depth) * 1000);
                }
            }

            // ── 0b2) 用**手机自己录下的 inv.f32**（录制时就已滤波，不经我们的 DepthFilter）再比一次：
            //    排除"是我这边的滤波把两帧弄得不一致"这种可能。
            if (Rec.hasF32(dir)) {
                final byte[] invF = Rec.readAll(new File(dir, "inv.f32"));
                if (Rec.framesIn(invF, n, true) >= 2) {
                    final float[] a0 = new float[n * n], a1 = new float[n * n], d0 = new float[n * n], d1 = new float[n * n];
                    Rec.readInv(invF, true, n, 0, 1f, a0);
                    Rec.readInv(invF, true, n, 1, 1f, a1);
                    MonoScale.toDepth(a0, s0, d0);
                    MonoScale.toDepth(a1, s0, d1);
                    printDiff("0b2) 手机录制的 inv.f32（不重跑滤波）", d0, d1, n);
                }
            }

            // ── 0b3) 偏差的空间结构：分三列 / 三行（判断它像不像"一次转动/平移"）──
            {
                final double[] sx = new double[3];     // 左/中/右
                final int[] nx = new int[3];
                final double[] sy = new double[3];     // 上/中/下
                final int[] ny = new int[3];
                for (int v = 0; v < n; v++) {
                    final int iy = v < n / 3 ? 0 : (v < 2 * n / 3 ? 1 : 2);
                    for (int u = 0; u < n; u++) {
                        final float z0 = depth0[v * n + u], z1 = depth[v * n + u];
                        if (!(z0 > 0.3f && z0 < 8f) || !(z1 > 0.3f && z1 < 8f)) continue;
                        final int ix = u < n / 3 ? 0 : (u < 2 * n / 3 ? 1 : 2);
                        final double dmm = (z1 - z0) * 1000.0;
                        sx[ix] += dmm; nx[ix]++;
                        sy[iy] += dmm; ny[iy]++;
                    }
                }
                System.out.printf(Locale.US,
                        "── 0b3) 深度差的空间结构（第 1 帧 − 第 0 帧，毫米）%n"
                                + "        列 左/中/右：%+.0f / %+.0f / %+.0f       行 上/中/下：%+.0f / %+.0f / %+.0f%n%n",
                        sx[0] / Math.max(1, nx[0]), sx[1] / Math.max(1, nx[1]), sx[2] / Math.max(1, nx[2]),
                        sy[0] / Math.max(1, ny[0]), sy[1] / Math.max(1, ny[1]), sy[2] / Math.max(1, ny[2]));
            }

            // ── 0) 自洽对照：**第 0 帧对上它自己刚建的地图**，先验 = 它自己的位姿
            //    真运动是 0 ⇒ 健康的 ICP 应该给出 |corr| ≈ 0。这里一动就说明"地图/raycast/ICP"
            //    这条链本身有问题，和被跟踪的那一帧无关。
            final Probe self = prepNoAlign(st, depth0, pose0, fs.get(0), cx, cy, n);
            System.out.printf(Locale.US,
                    "%n── 0) 自洽对照：第 0 帧 vs 自己建的地图（真运动 = 0）──%n"
                            + "  raycast 命中 %d 像素；预测−本帧 中位%+.1fmm 中位|差|%.1fmm 均值%+.1fmm%n",
                    self.nCmp, -self.medSigned * 1000, self.medAbs * 1000, -self.medPred * 1000);
            {
                final Tracker tr = st.tracker;
                tr.setGyroPrior(null, 0f);
                tr.setSourceRgb(rgb);
                Tracker.NORMALS = 1;
                Tracker.probeDiag = !quiet;
                final float[] out = tr.track(self.depth, n, n, fs.get(0), cx, cy, pose0, self.rc);
                Tracker.probeDiag = false;
                System.out.printf(Locale.US, "  ⇒ corr=%.1fmm 转角=%.2f° inl=%.2f rms=%.1fmm（真值 0/0）%n%n",
                        tr.lastCorrMm, tr.lastCorrDeg, tr.inlier, tr.residualMm);
            }

            // ── 0c) 同帧对照：用**第 1 帧自己**建一张图，再把第 1 帧对上它（真运动 = 0）
            //    这一条通过、0) 通过、而"跨帧"失败 ⇒ 误差全部来自**两帧深度不一致**，
            //    与 ICP 的数学、法向、门限都无关。
            {
                final Stitch st1 = new Stitch(n);
                st1.s = sUse;
                Rec.readInv(raw, hasRaw, n, 1, 20000f, rawInv);
                fillRgb(gray, 1, n, rgb);
                filt.apply(rawInv, rgb);
                filt.toRawInv(inv0);
                st1.push(inv0, n, n, fs.get(1), cx, cy, rgb, null);
                final float[] p1 = st1.prior.clone();
                final Probe same = prepNoAlign(st1, depth, p1, fs.get(1), cx, cy, n);
                final Tracker tr = st1.tracker;
                tr.setGyroPrior(null, 0f);
                tr.setSourceRgb(rgb);
                Tracker.NORMALS = 1;
                Tracker.probeDiag = false;
                tr.track(same.depth, n, n, fs.get(1), cx, cy, p1, same.rc);
                System.out.printf(Locale.US,
                        "── 0c) 同帧对照：第 1 帧 vs **它自己**建的地图（块=%d，预测−本帧 中位|差|%.1fmm）%n"
                                + "  ⇒ corr=%.1fmm 转角=%.2f° inl=%.2f rms=%.1fmm（真值 0/0）%n",
                        st1.tsdf.blockCount(), same.medAbs * 1000,
                        tr.lastCorrMm, tr.lastCorrDeg, tr.inlier, tr.residualMm);

                // 0d) 同帧 + 已知微动：先验里注入位移场的 5.9mm/0.73°，看 ICP 能不能把它解回来。
                //    能 ⇒ "ICP 连 5 mm 都解不动"这个说法不成立；不能 ⇒ 才是 ICP 的问题。
                final float[] shifted = truthPrior(p1, 1, -1);     // 与下面"最有利"的符号约定一致
                final Probe mv = prepNoAlign(st1, depth, shifted, fs.get(1), cx, cy, n);
                tr.track(mv.depth, n, n, fs.get(1), cx, cy, shifted, mv.rc);
                System.out.printf(Locale.US,
                        "── 0d) 同帧 + 注入真值微动（|t|=5.9mm 0.73°）：ICP 修正 %.1fmm / %.2f°（理想 ≈ 5.9mm）%n"
                                + "      inl=%.2f rms=%.1fmm%n%n",
                        tr.lastCorrMm, tr.lastCorrDeg, tr.inlier, tr.residualMm);
            }

            // ── 四种符号组合：位移场解的是"景物像位移"，和 δT 差一个符号 ──
            //    （T 分量：du = +f·Tx/Z ⇒ Tx 指向**景物**的运动方向，而 δT 的 t 是相机运动）
            System.out.printf(Locale.US, "%n── 先验符号标定（位移场真值 |T|=%.1fmm |ω|=%.2f°）──%n",
                    10 * norm(TRANS_CM), norm(OMEGA_DEG));
            float[] bestPrior = null;
            float bestCorr = Float.MAX_VALUE;
            int bestT = 0, bestW = 0;
            for (int sT = -1; sT <= 1; sT += 2) {
                for (int sW = -1; sW <= 1; sW += 2) {
                    final float[] prior = truthPrior(pose0, sW, sT);
                    final Probe prep = prep(st, depth, prior, fs.get(1), cx, cy, n);
                    final Tracker tr = st.tracker;
                    tr.setGyroPrior(null, 0f);
                    tr.setSourceRgb(rgb);
                    Tracker.probeDiag = false;
                    tr.track(prep.depth, n, n, fs.get(1), cx, cy, prior, prep.rc);
                    System.out.printf(Locale.US,
                            "  T符号=%+d ω符号=%+d → corr=%6.1fmm 转角=%5.2f° inl=%.2f rms=%6.1fmm%n",
                            sT, sW, tr.lastCorrMm, tr.lastCorrDeg, tr.inlier, tr.residualMm);
                    if (tr.lastCorrMm < bestCorr) {
                        bestCorr = tr.lastCorrMm; bestPrior = prior; bestT = sT; bestW = sW;
                    }
                }
            }
            System.out.printf(Locale.US, "  ⇒ 用 T符号=%+d ω符号=%+d 当「最有利的先验」（ICP 只需修 %.1f mm）%n%n",
                    bestT, bestW, bestCorr);

            // ── 三种目标法向策略 ──
            final int[] strategies = {1, 2, 3};
            final String[] names = {"① tsdf.gradient（现状）", "② 本帧深度叉积", "③ 融合(权重见 -DicpNormalFuseW)"};
            System.out.printf(Locale.US,
                    "── 目标法向策略对比（先验 = 位移场真值，无陀螺软约束，10 帧迭代上限）──%n");
            System.out.printf(Locale.US,
                    "  %-26s %8s %8s %8s %6s %7s %6s %8s %8s%n",
                    "策略", "|t|mm", "ω°", "corr", "inlier", "rmsMm", "iters", "法向(视)", "法向(本帧)");
            for (int si = 0; si < strategies.length; si++) {
                Tracker.NORMALS = strategies[si];
                final Probe prep = prep(st, depth, bestPrior, fs.get(1), cx, cy, n);
                if (si == 0) {
                    System.out.printf(Locale.US,
                            "  深度/预测（raycast 命中 %d 像素）：分块尺度 kf=%.3f，"
                                    + "本帧深度−预测 中位%+.1fmm（中位|差|%.1fmm，均值%+.1fmm）%n%n",
                            prep.nCmp, prep.kf, prep.medSigned * 1000, prep.medAbs * 1000,
                            (prep.medSigned >= 0 ? 1 : -1) * prep.medPred * 1000);
                }
                final Tracker tr = st.tracker;
                tr.setGyroPrior(null, 0f);
                tr.setSourceRgb(rgb);
                Tracker.probeDiag = !quiet;
                if (!quiet) System.out.printf(Locale.US, "%n  ▸ %s（-DicpNormals=%d）%n", names[si], strategies[si]);
                final float[] out = tr.track(prep.depth, n, n, fs.get(1), cx, cy, bestPrior, prep.rc);
                Tracker.probeDiag = false;
                final float dtx = out[3] - bestPrior[3], dty = out[7] - bestPrior[7], dtz = out[11] - bestPrior[11];
                System.out.printf(Locale.US,
                        "  %-26s %8.1f %8.2f %8.1f %6.2f %7.1f %6d %8.1f %8.1f%n",
                        names[si], 1000 * Math.sqrt(dtx * dtx + dty * dty + dtz * dtz),
                        angleDeg(bestPrior, out), tr.lastCorrMm, tr.inlier, tr.residualMm,
                        tr.lastIters, tr.tgtNormRadialDeg, tr.tgtNormVsSrcDeg);
            }
        }
        Tracker.NORMALS = 1;
    }

    /** Stitch.push 在 ② 之后做的事：raycast（同一先验）→ 分块尺度对齐 → 交给人手调 track。 */
    private static final class Probe {
        float[] depth;
        Raycast rc;
        /** 诊断：本帧深度 vs 地图预测深度的对比（只看 raycast 命中的像素）。 */
        float kf;
        int nCmp;
        float medDepth, medPred, medAbs, medSigned;
    }

    private static Probe prep(Stitch st, float[] depthIn, float[] prior, float f, float cx, float cy, int n) {
        final Probe p = new Probe();
        p.depth = depthIn.clone();
        p.kf = 1f;
        p.rc = st.tsdf.raycast(prior, f, cx, cy, n, n, Stitch.ZMAX, st.tracker.strideNow());
        if (p.rc != null && p.rc.depth != null) {
            if (Stitch.frameScaleAlign) {
                final float[] pred = p.rc.depth.clone();
                final ScaleAlign sa = new ScaleAlign();
                sa.alignBlocks(p.depth, pred, n, n, f, cx, cy, st.tsdf.truncMu());
                p.kf = sa.lastKf;
            }
            compare(p, n);
        }
        return p;
    }

    /** 同 {@link #prep}，但**不做分块尺度对齐**（自洽对照用：第一帧本来就没这一步）。 */
    private static Probe prepNoAlign(Stitch st, float[] depthIn, float[] prior, float f, float cx, float cy, int n) {
        final Probe p = new Probe();
        p.depth = depthIn.clone();
        p.kf = 1f;
        p.rc = st.tsdf.raycast(prior, f, cx, cy, n, n, Stitch.ZMAX, st.tracker.strideNow());
        if (p.rc != null && p.rc.depth != null) compare(p, n);
        return p;
    }

    /** raycast 预测深度 vs 本帧深度：中位差 / 中位绝对差 / 均值差。 */
    private static void compare(Probe p, int n) {
        final ArrayList<Float> dif = new ArrayList<>();
        for (int i = 0; i < n * n; i++) {
            if (!p.rc.hit[i]) continue;
            final float zq = p.rc.depth[i], zs = p.depth[i];
            if (!(zq > 0.05f) || !(zs > 0.3f)) continue;
            dif.add(zs - zq);
        }
        p.nCmp = dif.size();
        if (p.nCmp == 0) return;
        final ArrayList<Float> abs = new ArrayList<>(p.nCmp);
        double sum = 0;
        for (int i = 0; i < p.nCmp; i++) { abs.add(Math.abs(dif.get(i))); sum += dif.get(i); }
        java.util.Collections.sort(dif);
        java.util.Collections.sort(abs);
        p.medSigned = dif.get(p.nCmp / 2);
        p.medAbs = abs.get(p.nCmp / 2);
        p.medPred = (float) (sum / p.nCmp);
    }

    /** 先验位姿 = 第 0 帧位姿 ∘ exp(符号·ω, 符号·T)。 */
    private static float[] truthPrior(float[] pose0, int sW, int sT) {
        final double[] w = {Math.toRadians(sW * OMEGA_DEG[0]),
                Math.toRadians(sW * OMEGA_DEG[1]), Math.toRadians(sW * OMEGA_DEG[2])};
        final double[] t = {sT * TRANS_CM[0] * 0.01, sT * TRANS_CM[1] * 0.01, sT * TRANS_CM[2] * 0.01};
        final float[] dT = new float[16];
        exp(w, t, dT);
        return Tracker.composePose(pose0, dT);
    }

    /** Rodrigues：ξ=(ω,t) → 4×4（和 Tracker.exp 同一套公式，这里的是完整版）。 */
    private static void exp(double[] w, double[] t, float[] out) {
        final double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        final double a, b;
        if (th2 < 1e-12) { a = 1.0; b = 0.5; }
        else {
            final double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            b = (1.0 - Math.cos(th)) / th2;
        }
        final double xx = w[0] * w[0], yy = w[1] * w[1], zz = w[2] * w[2];
        final double xy = w[0] * w[1], xz = w[0] * w[2], yz = w[1] * w[2];
        out[0] = (float) (1 - b * (yy + zz));
        out[1] = (float) (-a * w[2] + b * xy);
        out[2] = (float) (a * w[1] + b * xz);
        out[3] = (float) t[0];
        out[4] = (float) (a * w[2] + b * xy);
        out[5] = (float) (1 - b * (xx + zz));
        out[6] = (float) (-a * w[0] + b * yz);
        out[7] = (float) t[1];
        out[8] = (float) (-a * w[1] + b * xz);
        out[9] = (float) (a * w[0] + b * yz);
        out[10] = (float) (1 - b * (xx + yy));
        out[11] = (float) t[2];
        out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f;
    }

    private static double norm(double[] v) {
        return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    /** 打印两组深度的差异统计（同像素）。 */
    private static void printDiff(String who, float[] d0, float[] d1, int n) {
        final ArrayList<Float> d = new ArrayList<>();
        for (int i = 0; i < n * n; i++) {
            final float z0 = d0[i], z1 = d1[i];
            if (!(z0 > 0.3f && z0 < 8f) || !(z1 > 0.3f && z1 < 8f)) continue;
            d.add(z1 - z0);
        }
        if (d.isEmpty()) return;
        final ArrayList<Float> ab = new ArrayList<>(d.size());
        double sum = 0;
        for (int i = 0; i < d.size(); i++) { ab.add(Math.abs(d.get(i))); sum += d.get(i); }
        java.util.Collections.sort(d);
        java.util.Collections.sort(ab);
        System.out.printf(Locale.US, "── %s（%d 个）：中位差%+.1fmm 中位|差|%.1fmm 均值%+.1fmm%n",
                who, d.size(), d.get(d.size() / 2) * 1000, ab.get(ab.size() / 2) * 1000, sum / d.size() * 1000);
    }

    /** 有效深度（0.3~8 m）的中位数。 */
    private static double med(float[] z) {
        final ArrayList<Float> v = new ArrayList<>();
        for (float f : z) if (f > 0.3f && f < 8f) v.add(f);
        if (v.isEmpty()) return 0;
        java.util.Collections.sort(v);
        return v.get(v.size() / 2);
    }

    /** 两个位姿的相对转角（度）。 */
    private static float angleDeg(float[] a, float[] b) {
        double tr = 0;
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) tr += a[i * 4 + k] * b[i * 4 + k];   // tr(RaᵀRb)
        }
        double cs = (tr - 1) * 0.5;
        if (cs > 1) cs = 1; else if (cs < -1) cs = -1;
        return (float) Math.toDegrees(Math.acos(cs));
    }

    private static void fillRgb(byte[] gray, int k, int n, int[] rgb) {
        final int base = k * n * n;
        for (int i = 0; i < n * n; i++) {
            final int v = (base + i < gray.length) ? (gray[base + i] & 0xff) : 0;
            rgb[i] = 0xff000000 | (v << 16) | (v << 8) | v;
        }
    }
}
