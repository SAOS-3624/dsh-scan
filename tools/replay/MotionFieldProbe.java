package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.Locale;

/**
 * 在录制上跑 {@link MotionField}：逐对相邻帧打印 {@code (ω,T)}、残差、内点数、耗时。
 *
 * <p>为什么要这个工具：{@code MotionField} 是从 {@code tools/flow_feasibility.py}
 * 移植过来的，**判据是两边数字一致**（(ω,T) 相差 &lt; 10%、残差 &lt; 0.5 px），
 * 所以必须有一个能在同一份录制上并排打印、逐帧对着看的入口：
 * <pre>
 *   # Java
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.MotionFieldProbe .tmp/rec/v9
 *   # python（参考真值）
 *   D:/asr-local/.venv/Scripts/python.exe tools/flow_feasibility.py .tmp/rec/v9 \
 *       --intervals 1 --frames 0,1,2,3
 * </pre>
 *
 * <p>读数：{@code ω} 是**度/帧**、{@code T} 是**厘米/帧**（和 python 版同一个单位），
 * 残差是**像素**。残差 0.5 px 以内说明"位移场 + 深度"这个模型在这一对上成立。
 *
 * <p>深度按 python 版的口径重建：{@code Z = 1/(s·max(inv, 1e-5))}，{@code s} 取
 * {@code frames.csv} 里的 {@code s} 列（v9 上整段恒定 24.48345）。
 * 注意**它和手机管线里的 {@link MonoScale#toDepth} 不一样**：后者把 [0.3,16] m 之外清零，
 * 而 python 版不清 —— 这一版是"对着 python 复现"，接线时用 Stitch 自己那份 depth 即可。
 */
final class MotionFieldProbe {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: MotionFieldProbe <录制目录> [--from 0] [--to 3] [--all] [--selftest]"
                    + "\n       MotionFieldProbe <录制目录> --icp [--targetz 0.66] [--wide 3]");
            return;
        }
        final File dir = new File(a[0]);
        int from = 0, to = 3, rep = 1;
        boolean all = false, selftest = false, icp = false;
        float targetZ = 0.66f, wide = 3f;
        for (int i = 1; i < a.length; i++) {
            if ("--from".equals(a[i]) && i + 1 < a.length) from = Integer.parseInt(a[++i]);
            else if ("--to".equals(a[i]) && i + 1 < a.length) to = Integer.parseInt(a[++i]);
            else if ("--rep".equals(a[i]) && i + 1 < a.length) rep = Math.max(1, Integer.parseInt(a[++i]));
            else if ("--step".equals(a[i]) && i + 1 < a.length) MotionField.STEP = Integer.parseInt(a[++i]);
            else if ("--all".equals(a[i])) all = true;
            else if ("--selftest".equals(a[i])) selftest = true;
            else if ("--icp".equals(a[i])) icp = true;
            else if ("--targetz".equals(a[i]) && i + 1 < a.length) targetZ = Float.parseFloat(a[++i]);
            else if ("--wide".equals(a[i]) && i + 1 < a.length) wide = Float.parseFloat(a[++i]);
        }
        if (icp) { runIcp(dir, targetZ, wide); return; }

        int n = (int) Rec.metaF(dir, "w", 0f);
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        float cx = Rec.metaF(dir, "cx", (n - 1) * 0.5f);
        float cy = Rec.metaF(dir, "cy", (n - 1) * 0.5f);

        // ── frames.csv：f / s ──
        final ArrayList<float[]> cols = new ArrayList<>();   // {f, s}
        try (java.io.BufferedReader r = new java.io.BufferedReader(
                new java.io.FileReader(new File(dir, "frames.csv")))) {
            final String[] h = r.readLine().split(",", -1);
            int iF = -1, iS = -1;
            for (int i = 0; i < h.length; i++) {
                if ("f".equals(h[i].trim())) iF = i;
                else if ("s".equals(h[i].trim())) iS = i;
            }
            if (iF < 0 || iS < 0) { System.out.println("frames.csv 里缺 f/s 列"); return; }
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length <= Math.max(iF, iS)) continue;
                cols.add(new float[]{Float.parseFloat(c[iF].trim()), Float.parseFloat(c[iS].trim())});
            }
        }

        final byte[] gray = Rec.readAll(new File(dir, "gray.u8"));
        final byte[] invB = Rec.invBytes(dir);
        final boolean f32 = Rec.hasF32(dir);
        final int nf = Math.min(cols.size(), Math.min(gray.length / (n * n), Rec.framesIn(invB, n, f32)));
        if (nf < 2) { System.out.println("帧数不足"); return; }

        System.out.printf(Locale.US, "MotionField 探测 %s：%d 帧 / %d² / f=%.1f / cx=cy=%.1f%n",
                dir.getName(), nf, n, cols.get(0)[0], cx);
        System.out.println("  ω = 度/帧，T = 厘米/帧，残差 = 像素");

        if (selftest) selftest(n);

        if (all) { from = 0; to = nf - 2; }
        to = Math.min(to, nf - 2);

        final MotionField mf = new MotionField(n);
        final float[] g0 = new float[n * n], g1 = new float[n * n];
        final float[] inv = new float[n * n], z = new float[n * n];
        double sumMs = 0, maxMs = 0;
        int ok = 0;
        for (int k = from; k <= to; k++) {
            readGray(gray, n, k, g0);
            readGray(gray, n, k + 1, g1);
            // 深度取**前一帧**（位移是 g0 → g1 的），口径同 python 版
            Rec.readInv(invB, f32, n, k, 20000f, inv);
            toDepth(inv, cols.get(k)[1], z);
            // --rep >1：同一对重复跑，让 JIT 热起来；打印**最后一次**（稳态），冷启动单独提一句
            boolean r = false;
            double coldMs = 0;
            for (int it = 0; it < rep; it++) {
                r = mf.solve(g0, g1, z, cols.get(k)[0], cx, cy);
                if (it == 0) coldMs = mf.ms;
            }
            sumMs += mf.ms;
            maxMs = Math.max(maxMs, mf.ms);
            if (r) ok++;
            if (r) {
                System.out.printf(Locale.US,
                        "k=%3d ω=(%+.2f,%+.2f,%+.2f)° T=(%+.1f,%+.1f,%+.1f)cm 残差%.2f px n=%d 块=%d %.1f ms%n",
                        k, Math.toDegrees(mf.omega[0]), Math.toDegrees(mf.omega[1]),
                        Math.toDegrees(mf.omega[2]),
                        mf.trans[0] * 100, mf.trans[1] * 100, mf.trans[2] * 100,
                        mf.residualPx, mf.inliers, mf.blocks, mf.ms);
                if (rep > 1) System.out.printf(Locale.US, "      冷启动 %.1f ms（重复 %d 次，上面是最后一次）%n",
                        coldMs, rep);
            } else {
                System.out.printf(Locale.US, "k=%3d 样本不足（块=%d 方程=%d）%.1f ms%n",
                        k, mf.blocks, mf.inliers, mf.ms);
            }
        }
        final int cnt = to - from + 1;
        System.out.printf(Locale.US, "  %d 对中解出 %d 对；平均 %.1f ms / 最大 %.1f ms（单对）%n",
                cnt, ok, sumMs / Math.max(1, cnt), maxMs);
    }

    /** {@code Z = 1/(s·max(inv,1e-5))}（python 版口径；不要换成 MonoScale.toDepth，会少掉 <0.3 m 的点）。 */
    private static void toDepth(float[] inv, float s, float[] dst) {
        final double sm = s > 0 ? s : 1.0;
        for (int i = 0; i < dst.length; i++) {
            final double v = Math.max(inv[i], 1e-5f);
            dst[i] = (float) (1.0 / (sm * v));
        }
    }

    private static void readGray(byte[] gray, int n, int k, float[] out) {
        final int base = k * n * n;
        for (int i = 0; i < n * n; i++) out[i] = (base + i < gray.length) ? (gray[base + i] & 0xff) : 0f;
    }

    /**
     * 自检：合成一张纹理图，**圆形平移** (+3,−2) 像素，看能不能解回这个位移。
     *
     * <p>这一步是给 FFT 用的：48 点变换走的是 3×16 混合基（不是 FlowPrior 那个 radix-2），
     * 一旦下标/旋转因子写错，相位相关的峰会乱跳而不会报错 —— 合成图能在 1 秒内证伪。
     * 期望：ω≈0、{@code Tx·f/Z ≈ du}、{@code Ty·f/Z ≈ dv}（Z=1 m 时就是 du/f、dv/f）。
     */
    private static void selftest(int n) {
        final int su = 3, sv = -2;
        final float[] g0 = new float[n * n], g1 = new float[n * n], z = new float[n * n];
        long seed = 12345;
        for (int i = 0; i < n * n; i++) {
            seed = seed * 6364136223846793005L + 1442695040888963407L;
            g0[i] = (float) (128 + 60 * Math.sin(i * 0.7) + ((seed >>> 40) % 40) - 20);
            z[i] = 1f;
        }
        for (int y = 0; y < n; y++) {
            for (int x = 0; x < n; x++) {
                final int xs = ((x - su) % n + n) % n, ys = ((y - sv) % n + n) % n;
                g1[y * n + x] = g0[ys * n + xs];
            }
        }
        final MotionField mf = new MotionField(n);
        final float f = 287.5f;
        final boolean ok = mf.solve(g0, g1, z, f, (n - 1) * 0.5f, (n - 1) * 0.5f);
        System.out.printf(Locale.US,
                "  自检（合成图圆形平移 du=%+d,dv=%+d px）：%s 期望 T=(%+.1f,%+.1f)cm，解出 T=(%+.1f,%+.1f)cm 残差%.2f%n",
                su, sv, ok ? "解出" : "失败",
                su / f * 100, sv / f * 100, mf.trans[0] * 100, mf.trans[1] * 100, mf.residualPx);
    }

    // ═══════════════════════ 附加实验：当 ICP 的平移先验 ═══════════════════════

    /** `tools/flow_feasibility.py .tmp/rec/v9 --intervals 1 --frames 0` 的解（k=0→1 的独立参考真值）。 */
    private static final double[] PY_W_DEG = {-0.56, +0.24, +0.41};
    private static final double[] PY_T_CM = {-0.3, +0.1, +0.5};

    /**
     * 把 {@link MotionField} 的 {@code (ω,T)} 当 {@code tracker.track} 的初值，量 ICP 还要修多少。
     *
     * <p>任务 A 的结论是「ICP 是被逐帧深度不一致搞飞的，先验给得再准也修不掉 200 mm」。
     * 这个实验就是那个结论的**反面对照**：先验换成 MotionField 自己解出来的（不是硬编码真值），
     * 四种对照并排跑 —— 零平移基线（现状）/ python 真值 / MotionField 最优符号 / 其余三个符号。
     *
     * <p>帧准备顺序与 {@code IcpProbe} 逐位一致（同一套 DepthFilter、同一 targetZ、走 {@code Stitch.push}
     * 建首帧），所以这里的"零平移基线"数字可以直接和 Refilter 的 k=1 对。
     */
    private static void runIcp(File dir, float targetZ, float wide) throws Exception {
        final int n = (int) Rec.metaF(dir, "w", 0f);
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        float cx = Rec.metaF(dir, "cx", (n - 1) * 0.5f);
        float cy = Rec.metaF(dir, "cy", (n - 1) * 0.5f);
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // ── frames.csv：f / s / hint / 冻结区间 ──
        final ArrayList<Float> fsList = new ArrayList<>();
        final ArrayList<Float> sList = new ArrayList<>();
        final ArrayList<float[]> hints = new ArrayList<>();
        float fLo = -1f, fHi = -1f;
        int nRows = 0;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            final String[] h = r.readLine().split(",", -1);
            int iF = -1, iS = -1, iH = -1, iLo = -1, iHi = -1;
            for (int i = 0; i < h.length; i++) {
                final String c = h[i].trim();
                if ("f".equals(c)) iF = i;
                else if ("s".equals(c)) iS = i;
                else if (c.startsWith("hint")) iH = i;
                else if ("fLo".equals(c)) iLo = i;
                else if ("fHi".equals(c)) iHi = i;
            }
            if (iF < 0 || iS < 0 || iH < 0) { System.out.println("frames.csv 里缺 f/s/hint 列"); return; }
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length <= Math.max(iF, iH)) continue;
                fsList.add(Float.parseFloat(c[iF].trim()));
                sList.add(Float.parseFloat(c[iS].trim()));
                hints.add(Rec.vecOrNull(c[iH]));
                if (nRows == 0 && iLo >= 0 && iHi >= 0 && c.length > Math.max(iLo, iHi)) {
                    fLo = Float.parseFloat(c[iLo].trim());
                    fHi = Float.parseFloat(c[iHi].trim());
                }
                nRows++;
            }
        }
        if (fsList.size() < 2) { System.out.println("帧数不足 2"); return; }
        final float f = fsList.get(0);

        final File rawF = new File(dir, "rawinv.f32");
        final boolean hasRaw = rawF.isFile() && rawF.length() > 0;
        final byte[] raw = hasRaw ? Rec.readAll(rawF) : Rec.invBytes(dir);
        final byte[] gray = Rec.readAll(new File(dir, "gray.u8"));

        DepthFilter.WIDE_INV = wide;
        DepthFilter.HARD_CLAMP = false;
        final DepthFilter filt = new DepthFilter(n);
        filt.smooth = false;
        final boolean freeze = fLo > 0f && fHi > 0f;
        if (freeze) filt.freezeTo(fLo / 3f, fHi / 3f);

        final float[] rawInv = new float[n * n], inv = new float[n * n];
        final int[] rgb = new int[n * n];

        // ── 第 0 帧（走 Stitch.push 建图，和 Refilter 首帧逐位一致）──
        Rec.readInv(raw, hasRaw, n, 0, 20000f, rawInv);
        fillRgb(gray, 0, n, rgb);
        filt.apply(rawInv, rgb);
        if (!freeze) filt.freeze();
        final float s0 = 1f / (targetZ * filt.p50);
        filt.toRawInv(inv);
        final float[] inv0 = inv.clone();
        final int[] rgb0 = rgb.clone();
        final float[] hint0 = hints.get(0);
        final Stitch st = freshStitch(inv0, rgb0, f, cx, cy, n, s0, hint0);
        final float sUse = st.s;
        final int[] rgb1 = new int[n * n];

        // ── 两帧深度（管线口径；第 1 帧和 Stitch.push 一样：toDepth，先不叠分块对齐）──
        final float[] depth0 = new float[n * n], depth1 = new float[n * n];
        {
            final float[] i0 = new float[n * n];
            Rec.readInv(raw, hasRaw, n, 0, 20000f, rawInv);
            fillRgb(gray, 0, n, rgb1);
            filt.apply(rawInv, rgb1);
            filt.toRawInv(i0);
            MonoScale.toDepth(i0, sUse, depth0);

            Rec.readInv(raw, hasRaw, n, 1, 20000f, rawInv);
            fillRgb(gray, 1, n, rgb1);
            filt.apply(rawInv, rgb1);
            filt.toRawInv(inv);
            MonoScale.toDepth(inv, sUse, depth1);
        }

        System.out.printf(Locale.US,
                "── ICP 初值实验 %s：%d² f=%.1f targetZ=%.2f p50=%.5f s(Stitch)=%.4f%n"
                        + "   第 0 帧：tag=%s 融合=%d 块=%d 体素=%d%n",
                dir.getName(), n, f, targetZ, filt.p50, sUse,
                st.lastTag, st.lastFused ? 1 : 0, st.tsdf.blockCount(), st.tsdf.liveVoxels());

        // ── MotionField 解（两种深度口径各一次：python 口径 = 不清零，管线口径 = MonoScale）──
        final float[] g0 = new float[n * n], g1 = new float[n * n];
        readGray(gray, n, 0, g0);
        readGray(gray, n, 1, g1);
        final MotionField mf = new MotionField(n);
        final boolean okPy = mf.solve(g0, g1, pythonDepth(dir, n, 0, sList.get(0), raw, hasRaw, filt, rgb1),
                f, cx, cy);
        final double[] wPy = mf.omega.clone(), tPy = mf.trans.clone();
        final boolean okPipe = mf.solve(g0, g1, depth0, f, cx, cy);
        final double[] wMf = mf.omega.clone(), tMf = mf.trans.clone();
        final double resMf = mf.residualPx;
        final int inlMf = mf.inliers;
        final double msMf = mf.ms;

        System.out.printf(Locale.US, "   MotionField：%s  ω=(%+.2f,%+.2f,%+.2f)° T=(%+.1f,%+.1f,%+.1f)cm 残差%.2fpx 内点%d %.1fms%n",
                okPipe ? "解出" : "**失败**", Math.toDegrees(wMf[0]), Math.toDegrees(wMf[1]), Math.toDegrees(wMf[2]),
                tMf[0] * 100, tMf[1] * 100, tMf[2] * 100, resMf, inlMf, msMf);
        if (okPy) {
            System.out.printf(Locale.US,
                    "   （python 深度口径：ω=(%+.2f,%+.2f,%+.2f)° T=(%+.1f,%+.1f,%+.1f)cm 残差%.2fpx 内点%d）%n",
                    Math.toDegrees(wPy[0]), Math.toDegrees(wPy[1]), Math.toDegrees(wPy[2]),
                    tPy[0] * 100, tPy[1] * 100, tPy[2] * 100, mf.residualPx, mf.inliers);
        }
        System.out.printf(Locale.US, "   python 真值：ω=(%+.2f,%+.2f,%+.2f)° T=(%+.1f,%+.1f,%+.1f)cm（|T|=%.1fmm |ω|=%.2f°）%n",
                PY_W_DEG[0], PY_W_DEG[1], PY_W_DEG[2], PY_T_CM[0], PY_T_CM[1], PY_T_CM[2],
                10 * norm(PY_T_CM), norm(PY_W_DEG));
        System.out.printf(Locale.US, "   MotionField vs python：Δω=(%+.2f,%+.2f,%+.2f)° ΔT=(%+.1f,%+.1f,%+.1f)cm%n%n",
                Math.toDegrees(wMf[0]) - PY_W_DEG[0], Math.toDegrees(wMf[1]) - PY_W_DEG[1],
                Math.toDegrees(wMf[2]) - PY_W_DEG[2],
                tMf[0] * 100 - PY_T_CM[0], tMf[1] * 100 - PY_T_CM[1], tMf[2] * 100 - PY_T_CM[2]);

        Tracker.colorGate = true;
        Tracker.NORMALS = 1;

        // ── 对照行（**每个候选都新建 Stitch/Tracker**：track 是状态机，串着跑会让顺序影响数字）──
        System.out.printf(Locale.US,
                "   %-30s %8s %8s %6s %7s %8s %8s%n",
                "初值来源", "ICP修正", "转角", "内点", "rmsMm", "Δ|t|mm", "总转角");

        runOne(inv0, rgb0, s0, hint0, depth1, rgb1, f, cx, cy, n, "① 零平移（现状）",
                new double[]{0, 0, 0}, new double[]{0, 0, 0});
        runOne(inv0, rgb0, s0, hint0, depth1, rgb1, f, cx, cy, n, "② python 真值",
                PY_W_DEG, PY_T_CM);

        // ③ 四个符号组合（位移场解的是"景物像位移"，和 ICP 的 δT 差一个符号）
        int bestT = 0, bestW = 0;
        float bestCorr = Float.MAX_VALUE;
        for (int sW = -1; sW <= 1; sW += 2) {
            for (int sT = -1; sT <= 1; sT += 2) {
                final float c = runOne(inv0, rgb0, s0, hint0, depth1, rgb1, f, cx, cy, n,
                        String.format(Locale.US, "③ MotionField ω%+d T%+d", sW, sT),
                        new double[]{sW * Math.toDegrees(wMf[0]), sW * Math.toDegrees(wMf[1]), sW * Math.toDegrees(wMf[2])},
                        new double[]{sT * tMf[0] * 100, sT * tMf[1] * 100, sT * tMf[2] * 100});
                if (c < bestCorr) { bestCorr = c; bestT = sT; bestW = sW; }
            }
        }
        System.out.printf(Locale.US,
                "   ⇒ MotionField 当平移先验：最有利符号 (ω%+d/ T%+d) 下 ICP 仍要修 %.1f mm（真值 5.9 mm）%n%n",
                bestW, bestT, bestCorr);

        // ④ 拆开：只给平移、只给旋转
        runOne(inv0, rgb0, s0, hint0, depth1, rgb1, f, cx, cy, n, "④ 只给 T（ω=0）",
                new double[]{0, 0, 0}, new double[]{-tMf[0] * 100, -tMf[1] * 100, -tMf[2] * 100});
        runOne(inv0, rgb0, s0, hint0, depth1, rgb1, f, cx, cy, n, "⑤ 只给 ω（T=0）",
                new double[]{Math.toDegrees(wMf[0]), Math.toDegrees(wMf[1]), Math.toDegrees(wMf[2])},
                new double[]{0, 0, 0});
        Tracker.NORMALS = 1;
    }

    /** 新建一个只建了第 0 帧的 {@code Stitch}（和 Refilter 首帧同一套 push）。 */
    private static Stitch freshStitch(float[] inv0, int[] rgb0, float f, float cx, float cy, int n,
                                      float s0, float[] hint0) {
        final Stitch st = new Stitch(n);
        st.s = s0;
        st.push(inv0, n, n, f, cx, cy, rgb0, hint0);
        return st;
    }

    /** 一轮：先验 → raycast → 分块尺度对齐 → {@code tracker.track}；返回 ICP 修正量（mm）。 */
    private static float runOne(float[] inv0, int[] rgb0, float s0, float[] hint0,
                                float[] depth1, int[] rgb1, float f, float cx, float cy, int n,
                                String name, double[] wDeg, double[] tCm) {
        final Stitch st = freshStitch(inv0, rgb0, f, cx, cy, n, s0, hint0);
        final float[] pose0 = st.prior.clone();
        final float[] prior = pose0.clone();
        if (wDeg[0] != 0 || wDeg[1] != 0 || wDeg[2] != 0 || tCm[0] != 0 || tCm[1] != 0 || tCm[2] != 0) {
            final double[] w = {Math.toRadians(wDeg[0]), Math.toRadians(wDeg[1]), Math.toRadians(wDeg[2])};
            final double[] t = {tCm[0] * 0.01, tCm[1] * 0.01, tCm[2] * 0.01};
            System.arraycopy(Tracker.composePose(pose0, expPose(w, t)), 0, prior, 0, 16);
        }
        final Tracker tr = st.tracker;
        final float[] depth = depth1.clone();
        final Raycast rc = st.tsdf.raycast(prior, f, cx, cy, n, n, Stitch.ZMAX, tr.strideNow());
        float kf = 1f;
        if (rc != null && rc.depth != null && Stitch.frameScaleAlign) {
            final ScaleAlign sa = new ScaleAlign();
            sa.alignBlocks(depth, rc.depth.clone(), n, n, f, cx, cy, st.tsdf.truncMu());
            kf = sa.lastKf;
        }
        tr.setGyroPrior(null, 0f);
        tr.setSourceRgb(rgb1);
        Tracker.NORMALS = 1;
        Tracker.probeDiag = false;
        final float[] out = tr.track(depth, n, n, f, cx, cy, prior, rc);
        final double dx = out[3] - prior[3], dy = out[7] - prior[7], dz = out[11] - prior[11];
        System.out.printf(Locale.US, "   %-30s %6.1fmm %7.2f° %6.2f %7.1f %8.1f %7.2f°  (kf=%.3f)%n",
                name, tr.lastCorrMm, tr.lastCorrDeg, tr.inlier, tr.residualMm,
                1000 * Math.sqrt(dx * dx + dy * dy + dz * dz), angleDeg(prior, out), kf);
        return tr.lastCorrMm;
    }

    /** python 口径的深度：{@code 1/(s·max(inv,1e-5))}，不按 [0.3,16] 清零。 */
    private static float[] pythonDepth(File dir, int n, int k, float s, byte[] raw, boolean hasRaw,
                                       DepthFilter filt, int[] rgbTmp) throws Exception {
        final float[] rawInv = new float[n * n], inv = new float[n * n], z = new float[n * n];
        Rec.readInv(raw, hasRaw, n, k, 20000f, rawInv);
        filt.apply(rawInv, rgbTmp);
        filt.toRawInv(inv);
        toDepth(inv, s, z);
        return z;
    }

    /** Rodrigues：ξ=(ω,t) → 4×4 行优先（与 {@code Tracker.exp} 同一套公式）。 */
    private static float[] expPose(double[] w, double[] t) {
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
        final float[] o = new float[16];
        o[0] = (float) (1 - b * (yy + zz));
        o[1] = (float) (-a * w[2] + b * xy);
        o[2] = (float) (a * w[1] + b * xz);
        o[3] = (float) t[0];
        o[4] = (float) (a * w[2] + b * xy);
        o[5] = (float) (1 - b * (xx + zz));
        o[6] = (float) (-a * w[0] + b * yz);
        o[7] = (float) t[1];
        o[8] = (float) (-a * w[1] + b * xz);
        o[9] = (float) (a * w[0] + b * yz);
        o[10] = (float) (1 - b * (xx + yy));
        o[11] = (float) t[2];
        o[15] = 1f;
        return o;
    }

    private static double norm(double[] v) {
        return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    /** 两个位姿的相对转角（度）。 */
    private static float angleDeg(float[] a, float[] b) {
        double tr = 0;
        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 3; k++) tr += a[i * 4 + k] * b[i * 4 + k];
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
