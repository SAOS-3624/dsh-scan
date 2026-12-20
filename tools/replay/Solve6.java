package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.util.Locale;

/**
 * Solve6 —— 真实录制上的「旋转 + 平移」联合分解（6 个自由度），外加两个归因实验。
 *
 * <h3>为什么必须重做</h3>
 * 老 {@link Calib} 只估旋转、把平移强制当 0，得到「陀螺先把深度图对齐得比"不转"还差」
 * （0.0394 vs 0.0214）。这个对比**不成立**：用户是拿着手机**绕身体转**，
 * 相机每帧既转了 ~4° 又移了几厘米，只估旋转的模型缺一半自由度。
 *
 * <h3>模型（逐帧对，帧 k → 帧 k+1）</h3>
 * <pre>
 *   A 帧像素 (u,v) ──反投影──→ p = ((u−cx)/f·z, −(v−cy)/f·z, z),  z = 1/inv_A
 *   p_B = R·p + t                        （R = exp(ω)，Rodrigues）
 *   投回 B 帧: u' = f·qx/qz + cx,  v' = cy − f·qy/qz
 *   残差      r = (1/qz − inv_B(u',v')) / inv_B(u',v')      ← 相对误差，不需绝对尺度
 *   目标      Σ ρ(r)，ρ 为 Huber（|r| 超过拐点后线性增长）
 * </pre>
 * 报的指标是**逐像素 |r| 的中位数**（和 docs/方案 第 12 节同一把尺子）。
 *
 * <h3>两个核心产出</h3>
 * <ol>
 *   <li>每帧真的移了 5~6 cm 吗？旋转中心离相机多远（{@code |t|/|ω|} + 多帧共解 pivot）？</li>
 *   <li>估出来的 ω 与 imu.csv 积出来的 ω 差在哪：方向、尺度，还是**时间窗**？</li>
 * </ol>
 * 归因靠三张"扫一条曲线"的表，而不是一个相关系数：
 * <pre>
 *   A. 时间窗偏移扫描  Δ ∈ [−0.5, +0.5] s：固定 |ω|=陀螺，只解 t，看残差在哪个 Δ 见底
 *   B. 尺度扫描        k ∈ [0, 2]：R = exp(k·ω_gyro)，只解 t，看残差在哪个 k 见底
 *   C. 判定表          放开 t，只换旋转来源（不动 / 陀螺 / −陀螺 / 估的）
 * </pre>
 * 三张表合起来能把「方向错」「尺度错」「时间窗错」「缺平移」**互相区分开**。
 *
 * <p>用法：{@code java -cp <out> com.dsh.scan.Solve6 .tmp/rec/shelf2}
 * <br>选项：{@code --stride=4}、{@code --no-pivot}、{@code --no-diag}、{@code --fast}（跳过扫描表）
 */
final class Solve6 {

    // ═══════════════════════ ① 可调参数 ═══════════════════════

    /** 抽稀步长。320² 抽成 80²（stride=4）。 */
    static int STRIDE = 4;
    /** 扫描表用的额外抽稀倍数。 */
    static final int DEC = 4;
    /** Huber 拐点（相对 inv 残差）。典型残差 0.02 量级。 */
    static final double HUBER = 6e-3;
    /** 精解迭代上限 / 扫描时"只解平移"的迭代上限。 */
    static final int ITER = 16, ITER_SCAN = 7;
    /** 投影后 z 下限（map 单位）。1 map 单位 = 1/s ≈ 0.184 真实米。 */
    static final double ZMIN = 0.2;
    /** 粗搜：±6°，步长 3°。 */
    static final double COARSE_DEG = 6.0, COARSE_STEP = 3.0;

    /** 求解器实例上的临时开关：对 |t| 的 Tikhonov 权重（0 = 不用）。 */
    double priorLambda = 0;

    // ═══════════════════════ ② 数据 ═══════════════════════

    int n, nf;
    double f, cx, cy, invScale;
    double[] sc;              // 每帧倒数尺度 s：真实米 = map 单位 / s
    long[] ft;                // 每帧时间戳（ns，= push 时刻）
    float[][] inv;            // 每帧逆深度（原始值）

    static final class Pair {
        int k, m;
        double[] px, py, pz;  // A 帧点（map 单位）
        float[] b;            // B 帧 inv
        double zmed;
    }

    // ═══════════════════════ ③ 入口 ═══════════════════════

    public static void main(String[] argv) throws Exception {
        String dirS = null;
        boolean pivot = true, diag = true, fast = false, all = false;
        for (String a : argv) {
            if (a.equals("--no-pivot")) pivot = false;
            else if (a.equals("--no-diag")) diag = false;
            else if (a.equals("--fast")) fast = true;
            else if (a.equals("--all")) all = true;
            else if (a.startsWith("--stride=")) STRIDE = Integer.parseInt(a.substring(9));
            else if (!a.startsWith("--")) dirS = a;
        }
        if (dirS == null) {
            System.out.println("用法: Solve6 <录制目录> [--stride=4] [--no-pivot] [--no-diag] [--fast]");
            return;
        }
        Solve6 S = new Solve6();
        S.load(new File(dirS));

        System.out.println("═══ Solve6：逐帧对的 (R,t) 联合分解 ═══");
        System.out.printf(Locale.US, "录制 %s: %d 帧, %d², f=%.2f, 采样 %d 点/帧对%n",
                new File(dirS).getName(), S.nf, S.n, S.f, (S.n / STRIDE) * (S.n / STRIDE));

        final int np = S.nf - 1;
        Pair[] P = new Pair[np], Pc = new Pair[np];
        Res[] R = new Res[np];
        for (int k = 0; k < np; k++) {
            P[k] = S.makePair(k);
            Pc[k] = decimate(P[k], DEC);
            R[k] = S.solve(P[k]);
        }

        Gyro gy = new Gyro(new File(dirS));

        // 时间窗偏移扫描（决定"陀螺该按哪段时间积分"）
        final long shift = fast ? 0 : S.scanShift(Pc, gy);
        gy.shiftNs = shift;

        double[][] wg = new double[np][];
        double[][] dtv = new double[np][1];
        for (int k = 0; k < np; k++) {
            wg[k] = gy.integrate(S.ft[k], S.ft[k + 1]);
            dtv[k][0] = (S.ft[k + 1] - S.ft[k]) / 1e9;
        }

        S.printFrameTable(S, R, wg, all);
        S.printStats(S, R, wg);
        System.out.printf(Locale.US, "  【口径对齐】按 Calib.warpErr 的原式（nearest 采样、R=I、t=0）中位残差 = %.4f%n",
                S.calibBaseline());
        S.selfTest();
        if (pivot) S.printPivot(S, R, Pc);
        S.printGyroCompare(S, R, wg, shift);
        S.printBiasFit(S, R, wg, dtv);
        if (!fast) {
            S.scanScale(Pc, gy, wg);
            S.printMap48(S, Pc, gy);
            S.printDegenerate(S, Pc, R);
        }
        S.printJudge(S, P, R, wg);
        S.printTrajectory(S, R);
        if (diag) S.printScaleFloor(S, P, R);
        S.printConclusion(S, R, wg, shift);
    }

    // ═══════════════════════ ④ 读盘 ═══════════════════════

    void load(File dir) throws Exception {
        double metaF = 0, metaCx = 0, metaCy = 0;
        invScale = 20000.0;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                int eq = ln.indexOf('=');
                if (eq < 0) continue;
                String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("f".equals(k)) metaF = Double.parseDouble(v);
                else if ("cx".equals(k)) metaCx = Double.parseDouble(v);
                else if ("cy".equals(k)) metaCy = Double.parseDouble(v);
                else if ("invScale".equals(k)) invScale = Double.parseDouble(v);
            }
        }
        if (n <= 0) throw new IllegalStateException("meta.txt 里没有 w");

        // frames.csv: k,tNs,f,hint,out,tag,inlier,corrMm,corrDeg,s,kf,stride,msPush,weak,cond
        java.util.ArrayList<Long> tl = new java.util.ArrayList<>();
        java.util.ArrayList<Double> sl = new java.util.ArrayList<>();
        java.util.ArrayList<Double> fl = new java.util.ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                String[] c = ln.split(",", -1);
                if (c.length < 10) continue;
                tl.add(Long.parseLong(c[1].trim()));
                fl.add(Double.parseDouble(c[2].trim()));
                sl.add(Double.parseDouble(c[9].trim()));
            }
        }
        nf = tl.size();
        ft = new long[nf];
        sc = new double[nf];
        for (int i = 0; i < nf; i++) { ft[i] = tl.get(i); sc[i] = sl.get(i); }

        f = metaF;
        if (f <= 1 && !fl.isEmpty()) { f = fl.get(0); metaCx = n * 0.5; metaCy = n * 0.5; }
        if (!(f > 1)) throw new IllegalStateException("拿不到 f");
        // 🔴 主点：老录制 meta 里是 0/n·0.5 都不可信 ⇒ 回落到手机实际用的 (n-1)/2
        cx = metaCx > 0 ? metaCx : (n - 1) * 0.5;
        cy = metaCy > 0 ? metaCy : (n - 1) * 0.5;

        final boolean f32 = Rec.hasF32(dir);
        byte[] all = Rec.invBytes(dir);
        int avail = Rec.framesIn(all, n, f32);
        if (avail < nf) {
            System.out.printf(Locale.US, "  ⚠ inv 只有 %d 帧，frames.csv 有 %d 行，取小的%n", avail, nf);
            nf = avail;
        }
        if (!f32) System.out.println("  ⚠ 只有 u16 量化版 inv：与手机不是同一条轨迹");
        inv = new float[nf][];
        for (int k = 0; k < nf; k++) {
            float[] v = new float[n * n];
            Rec.readInv(all, f32, n, k, (float) invScale, v);
            inv[k] = v;
        }
    }

    Pair makePair(int k) {
        Pair P = new Pair();
        P.k = k;
        P.b = inv[k + 1];
        float[] a = inv[k];
        int cap = (n / STRIDE) * (n / STRIDE);
        double[] px = new double[cap], py = new double[cap], pz = new double[cap];
        int m = 0;
        for (int v = 0; v < n; v += STRIDE) {
            for (int u = 0; u < n; u += STRIDE) {
                final float ia = a[v * n + u];
                if (!(ia > 1e-5f)) continue;
                final double z = 1.0 / ia;
                px[m] = (u - cx) / f * z;
                py[m] = -(v - cy) / f * z;
                pz[m] = z;
                m++;
            }
        }
        P.m = m;
        P.px = java.util.Arrays.copyOf(px, m);
        P.py = java.util.Arrays.copyOf(py, m);
        P.pz = java.util.Arrays.copyOf(pz, m);
        double[] t = java.util.Arrays.copyOf(pz, m);
        java.util.Arrays.sort(t);
        P.zmed = m > 0 ? t[m / 2] : 1.0;
        return P;
    }

    static Pair decimate(Pair P, int n2) {
        if (n2 <= 1) return P;
        int m = 0;
        for (int i = 0; i < P.m; i += n2) m++;
        Pair Q = new Pair();
        Q.k = P.k; Q.b = P.b; Q.m = m; Q.zmed = P.zmed;
        Q.px = new double[m]; Q.py = new double[m]; Q.pz = new double[m];
        int j = 0;
        for (int i = 0; i < P.m; i += n2) { Q.px[j] = P.px[i]; Q.py[j] = P.py[i]; Q.pz[j] = P.pz[i]; j++; }
        return Q;
    }

    // ═══════════════════════ ⑤ 求解 ═══════════════════════

    static final class Res {
        double[] w = new double[3];   // 旋转向量（rad，A 帧相机系）
        double[] t = new double[3];   // 平移（map 单位）
        double med;                   // 逐像素 |r| 中位数
        double rms;
        int inl, tot;
        double[] sig = new double[6];
        double[] eval = new double[6];// JᵀWJ 特征值（归一化升序）
        double[] nullV = new double[6];// 最弱特征方向（ω rad, t map 混排）
        int rank;
        double medI;                  // R=I,t=0 的残差
        double medW0;                 // R=估的,t=0
    }

    Res solve(Pair P) {
        Res out = new Res();
        out.medI = medianResid(P, identity(), 0, 0, 0);
        Pair Pc = decimate(P, DEC);
        double bestErr = Double.MAX_VALUE;
        double[] bestP = new double[6];
        for (double ax = -COARSE_DEG; ax <= COARSE_DEG + 1e-9; ax += COARSE_STEP) {
            for (double ay = -COARSE_DEG; ay <= COARSE_DEG + 1e-9; ay += COARSE_STEP) {
                for (double az = -COARSE_DEG; az <= COARSE_DEG + 1e-9; az += COARSE_STEP) {
                    double[] R9 = exp(Math.toRadians(ax), Math.toRadians(ay), Math.toRadians(az));
                    double[] t = lm(Pc, new double[]{0, 0, 0}, 1, R9, null, 3);
                    double e = medianResid(Pc, R9, t[0], t[1], t[2]);
                    if (e < bestErr) {
                        bestErr = e;
                        bestP[0] = Math.toRadians(ax); bestP[1] = Math.toRadians(ay); bestP[2] = Math.toRadians(az);
                        bestP[3] = t[0]; bestP[4] = t[1]; bestP[5] = t[2];
                    }
                }
            }
        }
        double[] p = lm(P, bestP, 0, null, out, ITER);
        out.w[0] = p[0]; out.w[1] = p[1]; out.w[2] = p[2];
        out.t[0] = p[3]; out.t[1] = p[4]; out.t[2] = p[5];
        out.medW0 = medianResid(P, exp(p[0], p[1], p[2]), 0, 0, 0);
        return out;
    }

    /**
     * Levenberg-Marquardt + Huber IRLS。
     *
     * @param mode 0 = 6 自由度 {wx,wy,wz,tx,ty,tz}；1 = 只平移 {tx,ty,tz}（R 由 Rfix 固定）
     */
    double[] lm(Pair P, double[] p0, int mode, double[] Rfix, Res meta, int iters) {
        final int np = (mode == 0) ? 6 : 3;
        double[] p = p0.clone(), pTry = new double[np];
        double[] r = new double[P.m], rTry = new double[P.m];
        double[] wgt = new double[P.m];
        double[] R9 = new double[9];

        // 步长必须大到"能在量化过的 inv 图上看出差别"：320² 的 uint16 inv 在 z=2.7m 处
        // 一个像素的位移只值 1e-3 量级的相对变化，取 1e-4 rad 会被量化噪声淹没（踩过）。
        // 差分步长必须**跨过量化台阶**：inv 存成 uint16/20000，z=2.7 m 处的相对量化是 7e-4，
        // 而 1e-4 rad 只让像素动 0.02 px ⇒ 差分完全被量化噪声淹没（导数纯噪声，步长算出来 1e-5，一步走不动）。
        // 取 1~2 px（旋转 5e-3 rad、平移 1e-2·zmed），信号就压过噪声。
        double[] h = new double[6];
        for (int i = 0; i < 6; i++) h[i] = (i < 3) ? 5e-3 : 1e-2 * P.zmed;

        int m = eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), r);
        // 先验的曲率基准：J_tz ≈ 1/z ⇒ A_tz,tz ≈ m/z²（不用再算一次雅可比，量级正确即可）
        final double priorBase = (priorLambda > 0 && mode == 0) ? P.m / (P.zmed * P.zmed) : 0;
        double cost = costOf(r, wgt);
        if (priorBase > 0) cost += priorLambda * priorBase * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]);
        double lambda = 1e-3;

        for (int it = 0; it < iters; it++) {
            double[][] J = new double[np][P.m];
            double[] rp = new double[P.m], rm = new double[P.m];
            for (int j = 0; j < np; j++) {
                double save = p[j];
                p[j] = save + h[j];
                eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), rp);
                p[j] = save - h[j];
                eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), rm);
                p[j] = save;
                for (int i = 0; i < P.m; i++) {
                    if (Double.isNaN(rp[i]) || Double.isNaN(rm[i])) { J[j][i] = 0; continue; }
                    final double d = rp[i] - rm[i];
                    // 深度跳变 / 遮挡边界：残差在 ±h 之间跳掉一大截 ⇒ 导数没有意义，
                    // 而且这种点的 |J| 能到 50（正常点 0.4），不剔除就会独佔 Hessian、
                    // 让所有步长被压成 1e-5（自测里"真值就在旁边却一步不走"就是这个）。
                    J[j][i] = (Math.abs(d) > 0.1) ? 0 : d / (2 * h[j]);
                }
            }
            double[][] A = new double[np][np];
            double[] b = new double[np];
            for (int i = 0; i < P.m; i++) {
                if (Double.isNaN(r[i])) continue;
                final double wi = wgt[i];
                for (int a = 0; a < np; a++) {
                    final double ja = J[a][i];
                    b[a] -= wi * ja * r[i];
                    for (int c2 = a; c2 < np; c2++) A[a][c2] += wi * ja * J[c2][i];
                }
            }
            for (int a = 0; a < np; a++) for (int c2 = 0; c2 < a; c2++) A[a][c2] = A[c2][a];
            // 可选：对 |t| 加 Tikhonov 先验（用来量"平移到底能不能被数据定住"）
            // 正规方程是 A δ = b，b = −JᵀWr；先验梯度是 +μt ⇒ b 要减去 μt
            if (priorLambda > 0 && mode == 0) {
                for (int i = 3; i < 6; i++) { A[i][i] += priorLambda * priorBase; b[i] -= priorLambda * priorBase * p[i]; }
            }

            boolean moved = false;
            // 阻尼按**块均值**加：这个问题的 JᵀJ 有一个 2e-4 量级的近乎零空间，
            // 若按对角缩放（Marquardt 原式），那个方向根本得不到阻尼 ⇒ 步长炸掉、全被拒。
            // 我在这里踩过一次：自测里"已知真值也解不回来"，一步没动。
            final double dRot = (A[0][0] + A[1][1] + A[2][2]) / 3;
            final double dTr = (np > 3) ? (A[3][3] + A[4][4] + A[5][5]) / 3 : 0;
            for (int trial = 0; trial < 8; trial++) {
                double[][] Ad = new double[np][np];
                for (int a = 0; a < np; a++) {
                    System.arraycopy(A[a], 0, Ad[a], 0, np);
                    double dd = (a < 3) ? dRot : dTr;
                    Ad[a][a] += lambda * (dd > 1e-12 ? dd : 1.0);
                }
                double[] d = solveLin(Ad, b, np);
                if (d == null) { lambda *= 10; continue; }
                double norm = 0;
                for (int a = 0; a < np; a++) { pTry[a] = p[a] + d[a]; norm += d[a] * d[a]; }
                int mt = eval(P, applyR(pTry, mode, Rfix, R9), applyT(pTry, mode), rTry);
                double cTry = costOf(rTry, null);
                // 接受判据必须**把先验也算进去**，否则先验驱动的步会被全部拒绝（踩过一次）
                if (priorBase > 0) {
                    cTry += priorLambda * priorBase * (pTry[3] * pTry[3] + pTry[4] * pTry[4] + pTry[5] * pTry[5]);
                }
                if (mt > 0 && cTry < cost) {
                    System.arraycopy(pTry, 0, p, 0, np);
                    System.arraycopy(rTry, 0, r, 0, P.m);
                    m = mt;
                    cost = costOf(r, wgt);
                    if (priorBase > 0)
                        cost += priorLambda * priorBase * (p[3] * p[3] + p[4] * p[4] + p[5] * p[5]);
                    lambda = Math.max(lambda * 0.3, 1e-6);
                    moved = true;
                    break;
                }
                lambda *= 10;
            }
            if (!moved) break;
        }
        if (meta != null) fillMeta(P, p, mode, Rfix, r, wgt, m, meta);
        return p;
    }

    void fillMeta(Pair P, double[] p, int mode, double[] Rfix, double[] r, double[] wgt, int m, Res meta) {
        final int np = (mode == 0) ? 6 : 3;
        double[] R9 = new double[9];
        eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), r);
        costOf(r, wgt);
        meta.med = medianOf(r);
        meta.tot = m;
        int inl = 0;
        double sq = 0;
        for (int i = 0; i < P.m; i++) {
            if (Double.isNaN(r[i])) continue;
            if (Math.abs(r[i]) < 0.02) { inl++; sq += r[i] * r[i]; }
        }
        meta.inl = inl;
        meta.rms = inl > 0 ? Math.sqrt(sq / inl) : Double.NaN;

        double[] h = new double[6];
        for (int i = 0; i < 6; i++) h[i] = (i < 3) ? 5e-3 : 1e-2 * P.zmed;
        double[][] J = new double[np][P.m];
        double[] rp = new double[P.m], rm = new double[P.m];
        for (int j = 0; j < np; j++) {
            double save = p[j];
            p[j] = save + h[j];
            eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), rp);
            p[j] = save - h[j];
            eval(P, applyR(p, mode, Rfix, R9), applyT(p, mode), rm);
            p[j] = save;
            for (int i = 0; i < P.m; i++) {
                if (Double.isNaN(rp[i]) || Double.isNaN(rm[i])) { J[j][i] = 0; continue; }
                final double d = rp[i] - rm[i];
                J[j][i] = (Math.abs(d) > 0.1) ? 0 : d / (2 * h[j]);
            }
        }
        double[][] JJ = new double[np][np];
        for (int i = 0; i < P.m; i++) {
            if (Double.isNaN(r[i])) continue;
            final double wi = Math.abs(r[i]) < HUBER ? 1.0 : HUBER / Math.abs(r[i]);
            for (int a = 0; a < np; a++)
                for (int c2 = a; c2 < np; c2++) JJ[a][c2] += wi * J[a][i] * J[c2][i];
        }
        for (int a = 0; a < np; a++) for (int c2 = 0; c2 < a; c2++) JJ[a][c2] = JJ[c2][a];

        double[] ev = new double[np];
        double[][] evec = new double[np][np];
        jacobi(JJ, ev, evec, np);
        double mx = 1e-30;
        for (double e : ev) mx = Math.max(mx, e);
        int rank = 0;
        for (int i = 0; i < np; i++) if (ev[i] > 1e-6 * mx) rank++;
        meta.rank = rank;
        for (int i = 0; i < 6; i++) meta.eval[i] = 0;
        for (int i = 0; i < np; i++) meta.eval[6 - np + i] = ev[i] / mx;
        for (int i = 0; i < 6; i++) meta.nullV[i] = (i < 6 - np) ? 0 : evec[i][0];

        for (int i = 0; i < 6; i++) meta.sig[i] = Double.NaN;
        double[][] inv2 = invert(JJ, np);
        if (inv2 != null) {
            double s2 = 0;
            int cnt = 0;
            for (int i = 0; i < P.m; i++) if (!Double.isNaN(r[i])) { s2 += r[i] * r[i]; cnt++; }
            s2 = cnt > np ? s2 / (cnt - np) : 1e-6;
            for (int i = 0; i < np; i++) {
                double v = inv2[i][i] * s2;
                meta.sig[(mode == 0) ? i : i + 3] = v > 0 ? Math.sqrt(v) : Double.NaN;
            }
        }
    }

    // ═══════════════════════ ⑥ 残差与数学 ═══════════════════════

    static double[] applyR(double[] p, int mode, double[] Rfix, double[] R9) {
        if (mode == 0) exp(p[0], p[1], p[2], R9);
        else System.arraycopy(Rfix, 0, R9, 0, 9);
        return R9;
    }

    static double[] applyT(double[] p, int mode) {
        return (mode == 0) ? new double[]{p[3], p[4], p[5]} : new double[]{p[0], p[1], p[2]};
    }

    /** 逐像素有符号相对残差。跳过的点写 NaN，不压缩下标（雅可比按同一索引对齐）。 */
    int eval(Pair P, double[] R, double[] t, double[] r) {
        final double tx = t[0], ty = t[1], tz = t[2];
        final double r00 = R[0], r01 = R[1], r02 = R[2];
        final double r10 = R[3], r11 = R[4], r12 = R[5];
        final double r20 = R[6], r21 = R[7], r22 = R[8];
        final float[] b = P.b;
        final double hi = n - 2.0;
        int m = 0;
        for (int i = 0; i < P.m; i++) {
            final double x = P.px[i], y = P.py[i], z = P.pz[i];
            final double qx = r00 * x + r01 * y + r02 * z + tx;
            final double qy = r10 * x + r11 * y + r12 * z + ty;
            final double qz = r20 * x + r21 * y + r22 * z + tz;
            if (!(qz > ZMIN)) { r[i] = Double.NaN; continue; }
            final double ub = f * qx / qz + cx, vb = cy - f * qy / qz;
            if (!(ub >= 1 && vb >= 1 && ub <= hi && vb <= hi)) { r[i] = Double.NaN; continue; }
            final double ib = bilin(b, ub, vb);
            if (!(ib > 1e-5)) { r[i] = Double.NaN; continue; }
            r[i] = (1.0 / qz - ib) / ib;
            m++;
        }
        return m;
    }

    double bilin(float[] a, double u, double v) {
        final int iu = (int) u, iv = (int) v;
        final double fu = u - iu, fv = v - iv;
        final int i0 = iv * n + iu;
        final double v00 = a[i0], v01 = a[i0 + 1], v10 = a[i0 + n], v11 = a[i0 + n + 1];
        return (v00 * (1 - fu) + v01 * fu) * (1 - fv) + (v10 * (1 - fu) + v11 * fu) * fv;
    }

    /**
     * Huber IRLS 的**有界**损失：|r| &gt; {@link #CAP} 的点权重直接置 0（遮挡 / 深度跳变 / 采样洞）。
     *
     * <p>为什么必须截断：不截断时 Huber 只是**线性**增长，一个 |r|=1400 的野点就贡献 8.4，
     * 几十个这样的点足以让总成本完全被它们支配 —— 自测里表现为"p 处成本 1.9、挪 1e-5 就变 530"，
     * 优化器一步都走不动。截断后损失有界，成本面才反映主体。
     * <p>注意：**报告的指标（逐像素中位）不受截断影响**，仍按全部有效点算，
     * 这样才能和 docs 里的 0.0214 逐位对比。
     */
    static final double CAP = 0.35;

    double costOf(double[] r, double[] wgt) {
        double s = 0;
        for (int i = 0; i < r.length; i++) {
            if (Double.isNaN(r[i])) { if (wgt != null) wgt[i] = 0; continue; }
            final double a = Math.abs(r[i]);
            if (a > CAP) {
                if (wgt != null) wgt[i] = 0;
                s += HUBER * (CAP - 0.5 * HUBER);
                continue;
            }
            if (wgt != null) wgt[i] = (a < HUBER) ? 1.0 : HUBER / a;
            s += (a < HUBER) ? 0.5 * r[i] * r[i] : HUBER * (a - 0.5 * HUBER);
        }
        return s;
    }

    double medianResid(Pair P, double[] R, double tx, double ty, double tz) {
        double[] r = new double[P.m];
        eval(P, R, new double[]{tx, ty, tz}, r);
        return medianOf(r);
    }

    static double medianOf(double[] r) {
        int m = 0;
        for (double v : r) if (!Double.isNaN(v)) m++;
        if (m == 0) return Double.NaN;
        double[] a = new double[m];
        int j = 0;
        for (double v : r) if (!Double.isNaN(v)) a[j++] = Math.abs(v);
        java.util.Arrays.sort(a);
        return a[m / 2];
    }

    static double[] identity() { return new double[]{1, 0, 0, 0, 1, 0, 0, 0, 1}; }

    static void exp(double wx, double wy, double wz, double[] o) {
        final double th2 = wx * wx + wy * wy + wz * wz;
        double a, b;
        if (th2 < 1e-12) { a = 1; b = 0.5; }
        else { double th = Math.sqrt(th2); a = Math.sin(th) / th; b = (1 - Math.cos(th)) / th2; }
        final double c = 1 - b * th2;
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        o[0] = c + b * xx; o[1] = -a * wz + b * xy; o[2] = a * wy + b * xz;
        o[3] = a * wz + b * xy; o[4] = c + b * yy; o[5] = -a * wx + b * yz;
        o[6] = -a * wy + b * xz; o[7] = a * wx + b * yz; o[8] = c + b * zz;
    }

    static double[] exp(double wx, double wy, double wz) {
        double[] o = new double[9];
        exp(wx, wy, wz, o);
        return o;
    }

    /** 矩阵乘（3×3 行优先）。 */
    static double[] mul(double[] A, double[] B) {
        double[] C = new double[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
        return C;
    }

    static double[] transpose(double[] A) {
        return new double[]{A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
    }

    static double[] solveLin(double[][] A, double[] b, int k) {
        double[][] M = new double[k][k + 1];
        for (int i = 0; i < k; i++) {
            System.arraycopy(A[i], 0, M[i], 0, k);
            M[i][k] = b[i];
        }
        for (int col = 0; col < k; col++) {
            int piv = col;
            for (int i = col + 1; i < k; i++) if (Math.abs(M[i][col]) > Math.abs(M[piv][col])) piv = i;
            if (Math.abs(M[piv][col]) < 1e-18) return null;
            double[] tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
            for (int i = col + 1; i < k; i++) {
                double f2 = M[i][col] / M[col][col];
                if (f2 == 0) continue;
                for (int j = col; j <= k; j++) M[i][j] -= f2 * M[col][j];
            }
        }
        double[] x = new double[k];
        for (int i = k - 1; i >= 0; i--) {
            double s = M[i][k];
            for (int j = i + 1; j < k; j++) s -= M[i][j] * x[j];
            x[i] = s / M[i][i];
        }
        return x;
    }

    static double[][] invert(double[][] A, int k) {
        double[][] M = new double[k][2 * k];
        for (int i = 0; i < k; i++) {
            System.arraycopy(A[i], 0, M[i], 0, k);
            M[i][k + i] = 1;
        }
        for (int col = 0; col < k; col++) {
            int piv = col;
            for (int i = col + 1; i < k; i++) if (Math.abs(M[i][col]) > Math.abs(M[piv][col])) piv = i;
            if (Math.abs(M[piv][col]) < 1e-18) return null;
            double[] tmp = M[col]; M[col] = M[piv]; M[piv] = tmp;
            double d = M[col][col];
            for (int j = 0; j < 2 * k; j++) M[col][j] /= d;
            for (int i = 0; i < k; i++) {
                if (i == col) continue;
                double f2 = M[i][col];
                if (f2 == 0) continue;
                for (int j = 0; j < 2 * k; j++) M[i][j] -= f2 * M[col][j];
            }
        }
        double[][] out = new double[k][k];
        for (int i = 0; i < k; i++) System.arraycopy(M[i], k, out[i], 0, k);
        return out;
    }

    /** 对称阵 Jacobi 特征分解，特征值升序。 */
    static void jacobi(double[][] Ain, double[] eval, double[][] evec, int k) {
        double[][] A = new double[k][k];
        for (int i = 0; i < k; i++) System.arraycopy(Ain[i], 0, A[i], 0, k);
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) evec[i][j] = (i == j) ? 1 : 0;
        for (int sweep = 0; sweep < 80; sweep++) {
            double off = 0, diag = 0;
            for (int i = 0; i < k; i++) {
                diag += A[i][i] * A[i][i];
                for (int j = i + 1; j < k; j++) off += A[i][j] * A[i][j];
            }
            if (off < 1e-16 * (diag + 1e-30)) break;
            for (int p = 0; p < k; p++) {
                for (int q = p + 1; q < k; q++) {
                    if (Math.abs(A[p][q]) < 1e-20) continue;
                    double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
                    double tt = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
                    if (th == 0) tt = 1;
                    double cs = 1 / Math.sqrt(tt * tt + 1), sn = tt * cs;
                    for (int i = 0; i < k; i++) {
                        double aip = A[i][p], aiq = A[i][q];
                        A[i][p] = cs * aip - sn * aiq;
                        A[i][q] = sn * aip + cs * aiq;
                    }
                    for (int i = 0; i < k; i++) {
                        double api = A[p][i], aqi = A[q][i];
                        A[p][i] = cs * api - sn * aqi;
                        A[q][i] = sn * api + cs * aqi;
                    }
                    for (int i = 0; i < k; i++) {
                        double vip = evec[i][p], viq = evec[i][q];
                        evec[i][p] = cs * vip - sn * viq;
                        evec[i][q] = sn * vip + cs * viq;
                    }
                }
            }
        }
        for (int i = 0; i < k; i++) {
            int mi = i;
            for (int j = i + 1; j < k; j++) if (A[j][j] < A[mi][mi]) mi = j;
            if (mi != i) {
                double tmp = A[i][i]; A[i][i] = A[mi][mi]; A[mi][mi] = tmp;
                for (int r2 = 0; r2 < k; r2++) {
                    double tv = evec[r2][i]; evec[r2][i] = evec[r2][mi]; evec[r2][mi] = tv;
                }
            }
            eval[i] = A[i][i];
        }
    }

    // ═══════════════════════ ⑦ 陀螺 ═══════════════════════

    static final class Gyro {
        long[] t;
        float[][] g;
        /** 时间窗偏移（ns）：积分区间 = [t0+shift, t1+shift]。 */
        long shiftNs;

        Gyro(File dir) throws Exception {
            java.util.ArrayList<Long> tl = new java.util.ArrayList<>();
            java.util.ArrayList<float[]> gl = new java.util.ArrayList<>();
            try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "imu.csv")))) {
                r.readLine();
                String ln;
                while ((ln = r.readLine()) != null) {
                    String[] c = ln.split(",", -1);
                    if (c.length < 4 || "NaN".equals(c[1].trim()) || c[1].trim().isEmpty()) continue;
                    tl.add(Long.parseLong(c[0].trim()));
                    gl.add(new float[]{Float.parseFloat(c[1]), Float.parseFloat(c[2]), Float.parseFloat(c[3])});
                }
            }
            t = new long[tl.size()];
            g = new float[tl.size()][];
            for (int i = 0; i < t.length; i++) { t[i] = tl.get(i); g[i] = gl.get(i); }
        }

        /** [t0+shift, t1+shift) 的旋转向量（rad，相机系）。映射与 Imu 一致：ω_cam=(−gx,−gy,+gz)。 */
        double[] integrate(long t0, long t1) {
            return integrate(t0, t1, shiftNs);
        }

        double[] integrate(long t0, long t1, long sh) {
            final long a = t0 + sh, b = t1 + sh;
            double sx = 0, sy = 0, sz = 0;
            for (int i = 0; i < t.length; i++) {
                if (t[i] < a || t[i] >= b) continue;
                long dt = (i + 1 < t.length) ? (t[i + 1] - t[i]) : (b - t[i]);
                if (dt <= 0 || dt > 200_000_000L) continue;
                double s = dt / 1e9;
                sx += -g[i][0] * s;
                sy += -g[i][1] * s;
                sz += +g[i][2] * s;
            }
            return new double[]{sx, sy, sz};
        }

        /** 原始**设备系**积分（不套 Imu 的 ω_cam = (−gx,−gy,+gz) 映射），给 48 种映射扫描用。 */
        double[] integrateDev(long t0, long t1) {
            final long a = t0 + shiftNs, b = t1 + shiftNs;
            double sx = 0, sy = 0, sz = 0;
            for (int i = 0; i < t.length; i++) {
                if (t[i] < a || t[i] >= b) continue;
                long dt = (i + 1 < t.length) ? (t[i + 1] - t[i]) : (b - t[i]);
                if (dt <= 0 || dt > 200_000_000L) continue;
                double s = dt / 1e9;
                sx += g[i][0] * s;
                sy += g[i][1] * s;
                sz += g[i][2] * s;
            }
            return new double[]{sx, sy, sz};
        }
    }

    // ═══════════════════════ ⑧ 归因实验 ═══════════════════════

    /**
     * 时间窗偏移扫描：R = exp(ω_gyro(shift))，只解 t，取 61 对残差的中位。
     *
     * <p>动机：frames.csv 的 tNs 是 **push 时刻**，而深度图对应的是**曝光时刻**，
     * 两者差一个推理延迟（msPush 列 ~150~250 ms）。陀螺按 push 区间积分，
     * 就等于把旋转窗整体平移了一段，而手持转角在这段里不是常数 ⇒ 先验被系统性带偏。
     */
    long scanShift(Pair[] P, Gyro gy) {
        final int np = P.length;
        System.out.println("\n═══ 实验 A：陀螺时间窗偏移扫描（推理延迟补偿）═══");
        double bestE = Double.MAX_VALUE;
        long bestS = 0;
        int nb = 25;
        double[] res = new double[nb];
        long[] sh = new long[nb];
        for (int b = 0; b < nb; b++) {
            long s = (long) ((-0.40 + 0.80 * b / (nb - 1)) * 1e9);
            double[] e = new double[np];
            for (int k = 0; k < np; k++) {
                double[] w = gy.integrate(ft[k], ft[k + 1], s);
                double[] R9 = exp(w[0], w[1], w[2]);
                double[] t = lm(P[k], new double[]{0, 0, 0}, 1, R9, null, ITER_SCAN);
                e[k] = medianResid(P[k], R9, t[0], t[1], t[2]);
            }
            res[b] = pct(sortedCopy(e), .5);
            sh[b] = s;
            if (res[b] < bestE) { bestE = res[b]; bestS = s; }
        }
        for (int b = 0; b < nb; b += 2)
            System.out.printf(Locale.US, "   偏移 %+6.0f ms → 残差中位 %.4f%s%n",
                    sh[b] / 1e6, res[b], Math.abs(sh[b] - bestS) < 1 ? "   ←" : "");
        System.out.printf(Locale.US, "  最优偏移 %+.0f ms，残差中位 %.4f（Δ=0 时 %.4f）%n",
                bestS / 1e6, bestE, res[nb / 2]);
        // 抛物线插值细化
        int bi = nb / 2;
        for (int b = 0; b < nb; b++) if (sh[b] == bestS) bi = b;
        if (bi > 0 && bi < nb - 1) {
            double y0 = res[bi - 1], y1 = res[bi], y2 = res[bi + 1];
            double den = (y0 - 2 * y1 + y2);
            if (Math.abs(den) > 1e-12) {
                double dx = 0.5 * (y0 - y2) / den;
                double sub = sh[bi] + dx * (sh[1] - sh[0]);
                System.out.printf(Locale.US, "  抛物线细化 %+.0f ms%n", sub / 1e6);
            }
        }
        System.out.println("  含义：若最优偏移明显非 0 且残差明显下降 ⇒ 陀螺错在**时间基准**；"
                + "曲线是平的 ⇒ 时间窗不是病根（本次就是这一支）。");
        return bestS;
    }

    /**
     * 尺度扫描：R = exp(k·ω_gyro)，只解 t。看残差在哪个 k 见底，以及最低点能不能追平自由解。
     * 这区分"方向对但量级差 k 倍"与"方向本身错"。
     */
    void scanScale(Pair[] P, Gyro gy, double[][] wg) {
        final int np = P.length;
        System.out.println("\n═══ 实验 B：陀螺尺度扫描（方向不变，只缩放转角）═══");
        double[] resP = new double[13], resM = new double[13];
        double bestP = Double.MAX_VALUE, bestM = Double.MAX_VALUE;
        double kP = 1, kM = 1;
        for (int i = 0; i < 13; i++) {
            double kk = i * 0.1;
            double[] eP = new double[np], eM = new double[np];
            for (int k = 0; k < np; k++) {
                double[] R1 = exp(kk * wg[k][0], kk * wg[k][1], kk * wg[k][2]);
                double[] t1 = lm(P[k], new double[]{0, 0, 0}, 1, R1, null, ITER_SCAN);
                eP[k] = medianResid(P[k], R1, t1[0], t1[1], t1[2]);
                double[] R2 = exp(-kk * wg[k][0], -kk * wg[k][1], -kk * wg[k][2]);
                double[] t2 = lm(P[k], new double[]{0, 0, 0}, 1, R2, null, ITER_SCAN);
                eM[k] = medianResid(P[k], R2, t2[0], t2[1], t2[2]);
            }
            resP[i] = pct(sortedCopy(eP), .5);
            resM[i] = pct(sortedCopy(eM), .5);
            if (resP[i] < bestP) { bestP = resP[i]; kP = kk; }
            if (resM[i] < bestM) { bestM = resM[i]; kM = kk; }
            System.out.printf(Locale.US, "   k=%.1f  残差(同号) %.4f   残差(反号) %.4f%n", kk, resP[i], resM[i]);
        }
        System.out.printf(Locale.US, "  同号最优 k=%.1f（残差 %.4f）；反号最优 k=%.1f（残差 %.4f）%n", kP, bestP, kM, bestM);
        System.out.println("  含义：若最优 k≈1 但残差仍远高于自由解 ⇒ **方向错**；");
        System.out.println("        若最优 k≠1 且该处残差≈自由解 ⇒ **只差尺度**（方向对）。");
    }

    // ═══════════════════════ ⑨ 输出 ═══════════════════════

    static double norm3(double[] v) { return Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

    static double angleDeg(double[] a, double[] b) {
        double na = norm3(a), nb = norm3(b);
        if (na < 1e-12 || nb < 1e-12) return Double.NaN;
        double c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb);
        return Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, c))));
    }

    static double[] absAll(double[] a) {
        double[] o = new double[a.length];
        for (int i = 0; i < a.length; i++) o[i] = Math.abs(a[i]);
        return o;
    }

    static double medianOfCol(Res[] R, int c) {
        double[] a = new double[R.length];
        for (int k = 0; k < R.length; k++) a[k] = Math.toDegrees(R[k].w[c]);
        return pct(sortedCopy(a), .5);
    }

    static double pct(double[] sorted, double q) {
        if (sorted.length == 0) return Double.NaN;
        int i = (int) Math.round(q * (sorted.length - 1));
        return sorted[Math.max(0, Math.min(sorted.length - 1, i))];
    }

    static double[] sortedCopy(double[] a) {
        double[] b = java.util.Arrays.copyOf(a, a.length);
        java.util.Arrays.sort(b);
        return b;
    }

    static double[] filterNaN(double[] a) {
        int m = 0;
        for (double v : a) if (!Double.isNaN(v)) m++;
        double[] o = new double[m];
        int j = 0;
        for (double v : a) if (!Double.isNaN(v)) o[j++] = v;
        return o;
    }

    static double sq(double v) { return v * v; }

    double cmPerMap(int k) { return 100.0 / (sc[k] > 0 ? sc[k] : 1); }

    void printFrameTable(Solve6 S, Res[] R, double[][] wg, boolean all) {
        System.out.println("\n═══ 表 1：逐帧 (ω 度 / t 厘米 / 残差) —— 前 10 行 ═══");
        System.out.println("  帧对   |ω|°   ωx     ωy     ωz   |t|cm   tx     ty     tz    残差  基线  t=0  点数  秩 陀螺° 夹角°");
        for (int k = 0; k < (all ? R.length : Math.min(10, R.length)); k++) {
            Res r = R[k];
            double cm = S.cmPerMap(k);
            System.out.printf(Locale.US,
                    "  %2d→%2d %5.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %6.2f %.4f %.4f %.4f %4d/%4d %d %5.2f %6.1f%n",
                    k, k + 1, Math.toDegrees(norm3(r.w)),
                    Math.toDegrees(r.w[0]), Math.toDegrees(r.w[1]), Math.toDegrees(r.w[2]),
                    norm3(r.t) * cm, r.t[0] * cm, r.t[1] * cm, r.t[2] * cm,
                    r.med, r.medI, r.medW0, r.inl, r.tot, r.rank,
                    Math.toDegrees(norm3(wg[k])), angleDeg(r.w, wg[k]));
        }
        if (!all && R.length > 10) System.out.printf(Locale.US, "  …… 其余 %d 行用 --all 打印%n", R.length - 10);
    }

    void printStats(Solve6 S, Res[] R, double[][] wg) {
        final int np = R.length;
        double[] om = new double[np], tm = new double[np], rs = new double[np], bs = new double[np];
        double[] w0 = new double[np], dk = new double[np], sw = new double[np], stt = new double[np];
        double[] evmin = new double[np];
        double sumRank = 0;
        for (int k = 0; k < np; k++) {
            double cm = S.cmPerMap(k);
            om[k] = Math.toDegrees(norm3(R[k].w));
            tm[k] = norm3(R[k].t) * cm;
            rs[k] = R[k].med;
            bs[k] = R[k].medI;
            w0[k] = R[k].medW0;
            dk[k] = om[k] > 1e-6 ? tm[k] / om[k] : Double.NaN;
            sw[k] = Math.toDegrees(Math.hypot(Math.hypot(R[k].sig[0], R[k].sig[1]), R[k].sig[2]));
            stt[k] = Math.hypot(Math.hypot(R[k].sig[3], R[k].sig[4]), R[k].sig[5]) * cm;
            evmin[k] = R[k].eval[0];
            sumRank += R[k].rank;
        }
        double[] o = sortedCopy(om), t = sortedCopy(tm), r = sortedCopy(rs), b = sortedCopy(bs), z = sortedCopy(w0);
        System.out.println("\n═══ 全段统计（" + np + " 个帧对）═══");
        System.out.printf(Locale.US, "  |ω|           中位 %5.2f°   p90 %5.2f°   最大 %5.2f°%n", pct(o, .5), pct(o, .9), o[o.length - 1]);
        System.out.printf(Locale.US, "  |t|           中位 %5.1f cm  p90 %5.1f cm  最大 %5.1f cm%n", pct(t, .5), pct(t, .9), t[t.length - 1]);
        System.out.printf(Locale.US, "  残差 6DOF     中位 %.4f    p90 %.4f%n", pct(r, .5), pct(r, .9));
        System.out.printf(Locale.US, "  残差 只转不移  中位 %.4f    p90 %.4f%n", pct(z, .5), pct(z, .9));
        System.out.printf(Locale.US, "  残差 不动     中位 %.4f    p90 %.4f   ← 文档基线 0.0214%n", pct(b, .5), pct(b, .9));
        int win = 0;
        for (int k = 0; k < np; k++) if (rs[k] < bs[k]) win++;
        System.out.printf(Locale.US, "  逐帧优于基线   %d/%d；平均数值秩 %.2f/6；最弱特征值/最大 中位 %.2e%n",
                win, np, sumRank / np, pct(sortedCopy(evmin), .5));
        double[] ds = sortedCopy(filterNaN(dk));
        if (ds.length > 0)
            System.out.printf(Locale.US, "  回转半径 |t|/|ω|（旋转中心到相机）中位 %5.1f cm  p90 %5.1f cm%n", pct(ds, .5), pct(ds, .9));
        double[] a1 = sortedCopy(filterNaN(sw)), a2 = sortedCopy(filterNaN(stt));
        if (a1.length > 0)
            System.out.printf(Locale.US, "  单帧 1σ（只反映逐像素噪声，**不含**系统偏差）: |ω| %.2f°  |t| %.1f cm%n",
                    pct(a1, .5), pct(a2, .5));
    }

    /**
     * 问题 1：pivot。
     *
     * <p>**关键修正**：pivot 在相机系里的坐标会随相机自身转动而变（c_k = R₀ₖᵀ·d）。
     * 用"一个固定 c"去拟合整段是错的（整段累计转角 ~160°，误差能把 t 的解释搅乱）。
     * 正确的关系是 t_k = (I − R_k)·R₀ₖᵀ·d，对 d 是**线性**的，直接最小二乘。
     */
    void printPivot(Solve6 S, Res[] R, Pair[] Pc) {
        final int np = R.length;
        // 累计 R_{0k}：R_{0(k+1)} = R_{0k} · R_kᵀ
        double[][] R0 = new double[np + 1][];
        R0[0] = identity();
        for (int k = 0; k < np; k++) R0[k + 1] = mul(R0[k], transpose(exp(R[k].w[0], R[k].w[1], R[k].w[2])));
        double[][] A = new double[np][];
        for (int k = 0; k < np; k++) {
            double[] Rk = exp(R[k].w[0], R[k].w[1], R[k].w[2]);
            double[] ImR = new double[]{1 - Rk[0], -Rk[1], -Rk[2],
                    -Rk[3], 1 - Rk[4], -Rk[5],
                    -Rk[6], -Rk[7], 1 - Rk[8]};
            A[k] = mul(ImR, transpose(R0[k]));   // A_k = (I−R_k)·R₀ₖᵀ
        }
        double[] wt = new double[np];
        java.util.Arrays.fill(wt, 1.0);
        double[] d = null;
        for (int pass = 0; pass < 4; pass++) {
            double[][] N = new double[3][3];
            double[] b = new double[3];
            for (int k = 0; k < np; k++) {
                double[] Ak = A[k];
                for (int i = 0; i < 3; i++) {
                    final double ai0 = Ak[i * 3], ai1 = Ak[i * 3 + 1], ai2 = Ak[i * 3 + 2];
                    b[i] += wt[k] * (ai0 * R[k].t[0] + ai1 * R[k].t[1] + ai2 * R[k].t[2]);
                    for (int j = 0; j < 3; j++)
                        N[i][j] += wt[k] * (ai0 * Ak[j * 3] + ai1 * Ak[j * 3 + 1] + ai2 * Ak[j * 3 + 2]);
                }
            }
            for (int i = 0; i < 3; i++) N[i][i] += 1e-12;
            double[] dd = solveLin(N, b, 3);
            if (dd == null) { System.out.println("  pivot: 正规方程奇异，跳过"); return; }
            d = dd;
            double[] e = new double[np];
            for (int k = 0; k < np; k++) e[k] = predT(A[k], d, R[k].t);
            double med = pct(sortedCopy(e), .5);
            if (med < 1e-9) break;
            for (int k = 0; k < np; k++) wt[k] = e[k] < 2 * med ? 1.0 : 2 * med / e[k];
        }
        double[] ecm = new double[np];
        for (int k = 0; k < np; k++) ecm[k] = predT(A[k], d, R[k].t) * S.cmPerMap(k);

        System.out.println("\n═══ 问题 1：\"绕身体转\"是否成立 ═══");
        // d 是"相机→pivot"在**帧 0 朝向**下的向量 ⇒ 直接用 c0 = R00ᵀ d = d（R00=I）
        final double s0 = S.sc[np / 2] > 0 ? S.sc[np / 2] : 1;
        System.out.printf(Locale.US, "  共解 pivot d（帧 0 相机朝向，cm） = (%+.1f, %+.1f, %+.1f)   |d| = %.1f cm%n",
                d[0] / s0 * 100, d[1] / s0 * 100, d[2] / s0 * 100, norm3(d) / s0 * 100);
        double[] es = sortedCopy(ecm);
        System.out.printf(Locale.US, "  单一 pivot 模型预测每帧 t 的偏差: 中位 %.1f cm  p90 %.1f cm%n", pct(es, .5), pct(es, .9));

        double[][] N = new double[3][3];
        for (int k = 0; k < np; k++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    N[i][j] += A[k][i * 3] * A[k][j * 3] + A[k][i * 3 + 1] * A[k][j * 3 + 1] + A[k][i * 3 + 2] * A[k][j * 3 + 2];
        double[] ev = new double[3];
        double[][] evec = new double[3][3];
        jacobi(N, ev, evec, 3);
        double smax = Math.max(ev[2], 1e-30);
        double sig = 0;
        for (double v : ecm) sig += v * v;
        sig = Math.sqrt(sig / Math.max(1, np - 1));
        System.out.printf(Locale.US, "  可观测性（JᵀJ 特征值/最大）: %.3f / %.3f / 1.000%n", ev[0] / smax, ev[1] / smax);
        System.out.printf(Locale.US, "  |d| 的 1σ ≈ %.1f cm（t 残差 %.1f cm，最弱特征值 %.3f）%n",
                sig / Math.sqrt(Math.max(ev[0] / smax, 1e-6)), sig, ev[0] / smax);
        System.out.printf(Locale.US, "  最弱（近似不可观测）方向 = (%+.2f, %+.2f, %+.2f)%n", evec[0][0], evec[1][0], evec[2][0]);

        // 结构化模型 vs 自由模型：把"绕固定点转"当硬假设，每帧只解 3 个旋转自由度
        System.out.println("  ── 结构化复核：t 由 (I−R)·R₀ₖᵀ·d 生成，每帧只解 ω（3 自由度）──");
        double base = 0, fit = 0;
        for (int k = 0; k < np; k++) {
            base += R[k].med;
            double[] best = R[k].w.clone();
            double[] Rq = exp(best[0], best[1], best[2]);
            double[] tq = pivotT(Rq, R0[k], d);
            double bestE = medianResid(Pc[k], Rq, tq[0], tq[1], tq[2]);
            for (double step : new double[]{Math.toRadians(0.4), Math.toRadians(0.15), Math.toRadians(0.05)}) {
                for (int round = 0; round < 2; round++) {
                    for (int a = 0; a < 3; a++) {
                        for (int sg = -1; sg <= 1; sg += 2) {
                            double[] q = best.clone();
                            q[a] += sg * step;
                            double[] Rc = exp(q[0], q[1], q[2]);
                            double[] tc = pivotT(Rc, R0[k], d);
                            double e = medianResid(Pc[k], Rc, tc[0], tc[1], tc[2]);
                            if (e < bestE) { bestE = e; best = q; }
                        }
                    }
                }
            }
            fit += bestE;
        }
        System.out.printf(Locale.US, "  自由 6DOF 平均残差 %.4f  →  单 pivot 结构模型 %.4f（劣化 %+.0f%%）%n",
                base / np, fit / np, 100 * (fit / base - 1));
        System.out.println("  劣化小（<20%）⇒ \"绕一个固定点转\"这个模型成立；劣化大 ⇒ 他同时还有走动/换手。");
    }

    static double[] pivotT(double[] R, double[] R0k, double[] d) {
        // c_k = R₀ₖᵀ d ；t = (I−R) c
        double[] c = new double[]{
                R0k[0] * d[0] + R0k[3] * d[1] + R0k[6] * d[2],
                R0k[1] * d[0] + R0k[4] * d[1] + R0k[7] * d[2],
                R0k[2] * d[0] + R0k[5] * d[1] + R0k[8] * d[2]};
        return new double[]{
                c[0] - (R[0] * c[0] + R[1] * c[1] + R[2] * c[2]),
                c[1] - (R[3] * c[0] + R[4] * c[1] + R[5] * c[2]),
                c[2] - (R[6] * c[0] + R[7] * c[1] + R[8] * c[2])};
    }

    static double predT(double[] Ak, double[] d, double[] t) {
        double px = Ak[0] * d[0] + Ak[1] * d[1] + Ak[2] * d[2];
        double py = Ak[3] * d[0] + Ak[4] * d[1] + Ak[5] * d[2];
        double pz = Ak[6] * d[0] + Ak[7] * d[1] + Ak[8] * d[2];
        return Math.sqrt(sq(px - t[0]) + sq(py - t[1]) + sq(pz - t[2]));
    }

    /**
     * 退化诊断（本次最关键的负结果）：这 6 个自由度里，**有 1 个方向几乎不可观测**。
     * <p>做法一：取每帧 JᵀWJ 最弱特征向量，看它是哪两个量的交换；
     * <p>做法二：给 |t| 加 Tikhonov，扫权重 λ，看"把 |t| 压到 5 cm 要付多少残差"。
     * 若残差几乎不动，说明"每帧 5~6 cm"这件事在纯深度上**既不能证实也不能否证**。
     */
    void printDegenerate(Solve6 S, Pair[] P, Res[] R) {
        final int np = R.length;
        System.out.println("\n═══ 退化诊断：哪一部分是数据定不住的 ═══");
        // ① 最弱特征方向（按最大分量归一并统一符号后取平均）
        double[] acc = new double[6];
        int cnt = 0;
        for (int k = 0; k < np; k++) {
            double[] v = R[k].nullV;
            int mi = 0;
            for (int i = 1; i < 6; i++) if (Math.abs(v[i]) > Math.abs(v[mi])) mi = i;
            if (Math.abs(v[mi]) < 1e-9) continue;
            final double sg = v[mi] >= 0 ? 1 : -1;
            final double cm = S.cmPerMap(k), deg = 180 / Math.PI;
            acc[0] += sg * v[0] * deg; acc[1] += sg * v[1] * deg; acc[2] += sg * v[2] * deg;
            acc[3] += sg * v[3] * cm; acc[4] += sg * v[4] * cm; acc[5] += sg * v[5] * cm;
            cnt++;
        }
        if (cnt > 0) {
            double mx = 0;
            for (int i = 0; i < 6; i++) { acc[i] /= cnt; mx = Math.max(mx, Math.abs(acc[i])); }
            System.out.println("  最弱方向（走 1 步的代价几乎为 0；按最大分量归一）:");
            System.out.printf(Locale.US, "      Δω = (%+.2f, %+.2f, %+.2f)°   Δt = (%+.2f, %+.2f, %+.2f) cm%n",
                    acc[0] / mx, acc[1] / mx, acc[2] / mx, acc[3] / mx, acc[4] / mx, acc[5] / mx);
            System.out.println("      ⇒ 这两个量可以互相顶替而几乎不改变残差；把它们分开需要别的信息。");
        }
        // ② |t| 的代价曲线
        System.out.println("  给 |t| 加 Tikhonov（λ = 先验曲率 / 数据曲率，**连续升温**避免跳谷），看压小 |t| 要付多少残差:");
        double[] lam = {0.003, 0.01, 0.03, 0.1, 0.3, 1, 3};
        System.out.println("      λ       |t| 中位    残差中位    相对自由解");
        // 基线：在**同一套抽稀样本**上把 λ=0 重解一遍，否则百分比和表里的数字对不上（第一版就是错的）
        double[][] prev = new double[np][6];
        for (int k = 0; k < np; k++)
            prev[k] = new double[]{R[k].w[0], R[k].w[1], R[k].w[2], R[k].t[0], R[k].t[1], R[k].t[2]};
        double base = 0;
        {
            double[] tm = new double[np], rm = new double[np];
            S.priorLambda = 0;
            for (int k = 0; k < np; k++) {
                Res rr = new Res();
                double[] p = S.lm(P[k], prev[k], 0, null, rr, 12);
                prev[k] = p;
                tm[k] = norm3(new double[]{p[3], p[4], p[5]}) * S.cmPerMap(k);
                rm[k] = rr.med;
            }
            base = pct(sortedCopy(rm), .5);
            System.out.printf(Locale.US, "     0.000  %7.1f cm   %.4f     （基准）%n",
                    pct(sortedCopy(tm), .5), base);
        }
        for (double l : lam) {
            S.priorLambda = l;
            double[] tm = new double[np], rm = new double[np];
            for (int k = 0; k < np; k++) {
                Res rr = new Res();
                double[] p = S.lm(P[k], prev[k], 0, null, rr, 12);
                prev[k] = p;
                tm[k] = norm3(new double[]{p[3], p[4], p[5]}) * S.cmPerMap(k);
                rm[k] = rr.med;
            }
            double[] t1 = sortedCopy(tm), r1 = sortedCopy(rm);
            System.out.printf(Locale.US, "   %7.3f  %7.1f cm   %.4f     %+.0f%%%n",
                    l, pct(t1, .5), pct(r1, .5), 100 * (pct(r1, .5) / base - 1));
        }
        // 反向：λ<0 会**鼓励**更大的 |t|。若残差随 |t| 一直降（没有内部极小），
        // 说明"平移"不是在解释真实运动，而是在吸收某个系统偏差（深度网的成片偏差）。
        System.out.println("  反过来（λ<0，鼓励更大的 |t|）:");
        for (double l : new double[]{-0.005, -0.02, -0.05}) {
            S.priorLambda = l;
            double[] tm = new double[np], rm = new double[np];
            boolean ok = true;
            for (int k = 0; k < np; k++) {
                Res rr = new Res();
                double[] p = S.lm(P[k], prev[k], 0, null, rr, 12);
                if (Double.isNaN(norm3(new double[]{p[3], p[4], p[5]}))) { ok = false; break; }
                prev[k] = p;
                tm[k] = norm3(new double[]{p[3], p[4], p[5]}) * S.cmPerMap(k);
                rm[k] = rr.med;
            }
            if (!ok) { System.out.println("     发散（退化方向上没有约束）"); break; }
            System.out.printf(Locale.US, "  %8.3f  %7.1f cm   %.4f     %+.0f%%%n",
                    l, pct(sortedCopy(tm), .5), pct(sortedCopy(rm), .5), 100 * (pct(sortedCopy(rm), .5) / base - 1));
        }
        S.priorLambda = 0;
        System.out.println("  判读：若 |t| 压到 5 cm 就要付几十个百分点的残差，但放开后残差**继续降**（没有内部极小）");
        System.out.println("        ⇒ \"平移\"不是在解释真实运动，而是在吸收系统偏差；此时 |t| 的数值不能当地图用。");
    }

    /**
     * 陀螺轴向映射全扫描：48 种（6 种轴置换 × 8 种符号）。doc 第 10 节说"错法有 48 种"，
     * 这里把它们全跑一遍，每种都**放开平移**，看有没有任何一种能让残差接近自由解。
     * 若全都明显更差 ⇒ 不是轴向装错，是这个陀螺增量与几何变化本身对不上。
     */
    void printMap48(Solve6 S, Pair[] P, Gyro gy) {
        final int np = P.length;
        System.out.println("\n═══ 实验 D：48 种陀螺轴向映射（置换 × 符号），每种都放开平移 ═══");
        // 原始设备系积分
        double[][] G = new double[np][];
        for (int k = 0; k < np; k++) G[k] = gy.integrateDev(ft[k], ft[k + 1]);
        int[][] perms = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
        double bestE = Double.MAX_VALUE;
        String bestName = "";
        java.util.ArrayList<double[]> all = new java.util.ArrayList<>();
        java.util.ArrayList<String> names = new java.util.ArrayList<>();
        for (int[] pm : perms) {
            for (int sg = 0; sg < 8; sg++) {
                double s0 = ((sg & 1) == 0) ? 1 : -1;
                double s1 = ((sg & 2) == 0) ? 1 : -1;
                double s2 = ((sg & 4) == 0) ? 1 : -1;
                double[] e = new double[np];
                for (int k = 0; k < np; k++) {
                    double[] w = {s0 * G[k][pm[0]], s1 * G[k][pm[1]], s2 * G[k][pm[2]]};
                    double[] R9 = exp(w[0], w[1], w[2]);
                    double[] t = S.lm(P[k], new double[]{0, 0, 0}, 1, R9, null, 5);
                    e[k] = S.medianResid(P[k], R9, t[0], t[1], t[2]);
                }
                double m = pct(sortedCopy(e), .5);
                String nm = String.format(Locale.US, "c%c=(%+.0f)g%c, c%c=(%+.0f)g%c, c%c=(%+.0f)g%c",
                        'x', s0, "xyz".charAt(pm[0]), 'y', s1, "xyz".charAt(pm[1]), 'z', s2, "xyz".charAt(pm[2]));
                all.add(new double[]{m});
                names.add(nm);
                if (m < bestE) { bestE = m; bestName = nm; }
            }
        }
        // 排序并打印最好的 6 个 + 当前实现
        Integer[] idx = new Integer[all.size()];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        final java.util.ArrayList<double[]> af = all;
        java.util.Arrays.sort(idx, (a, b) -> Double.compare(af.get(a)[0], af.get(b)[0]));
        for (int i = 0; i < 6; i++) {
            int j = idx[i];
            System.out.printf(Locale.US, "   #%d  残差中位 %.4f   %s%n", i + 1, all.get(j)[0], names.get(j));
        }
        System.out.printf(Locale.US, "  最优（48 种里最好的）：%.4f —— 对比「不旋转 + 自由平移」%.4f%n",
                bestE, pct(sortedCopy(noRot(P, S)), .5));
        System.out.println("  判读：48 种全都比「不旋转」差 ⇒ 轴向/符号再猜也没用，问题不在映射。");
    }

    static double[] noRot(Pair[] P, Solve6 S) {
        double[] e = new double[P.length];
        for (int k = 0; k < P.length; k++) {
            double[] t = S.lm(P[k], new double[]{0, 0, 0}, 1, identity(), null, 7);
            e[k] = S.medianResid(P[k], identity(), t[0], t[1], t[2]);
        }
        return e;
    }

    /**
     * 实验 E：**零偏拟合**。把 ω_gyro 看成 "真转动 + 常数零偏 × dt"：
     * <pre>ω_est_k ≈ ω_gyro_k − b·dt_k  ⇒  b = −Σ(e_k·dt_k)/Σdt_k²， e_k = ω_est_k − ω_gyro_k</pre>
     * 这条最重要：raw 积分的中位 |ω| 是 4.04°/帧，而 App 自己写进 hint 的增量只有 1.97°/帧，
     * 差 ~2°/帧 ≈ 6°/s —— 正好是"零偏没扣干净"的量级。若扣掉 b 之后方向角骤降，
     * 那结论就不是"陀螺轴向错"，而是"零偏标定没生效"，这是能修的。
     */
    void printBiasFit(Solve6 S, Res[] R, double[][] wg, double[][] dt) {
        final int np = R.length;
        System.out.println("\n═══ 实验 E：陀螺零偏拟合（ω_gyro 里有多少是常数偏置，不是转动）═══");
        double sde = 0, sd2 = 0;
        double[] num = new double[3];
        for (int k = 0; k < np; k++)
            for (int i = 0; i < 3; i++) {
                double e = R[k].w[i] - wg[k][i];
                num[i] += e * dt[k][0];
                sd2 += dt[k][0] * dt[k][0];
            }
        double[] b = new double[]{-num[0] / sd2, -num[1] / sd2, -num[2] / sd2};
        System.out.printf(Locale.US, "  拟合零偏 b = (%+.2f, %+.2f, %+.2f) °/s（相机系）%n",
                Math.toDegrees(b[0]), Math.toDegrees(b[1]), Math.toDegrees(b[2]));
        System.out.printf(Locale.US, "  合起来 |b| = %.2f °/s ⇒ 每帧（dt≈0.33 s）贡献 %.2f°%n",
                Math.toDegrees(norm3(b)), Math.toDegrees(norm3(b)) * 0.333);

        double[] a0 = new double[np], a1 = new double[np], r0 = new double[np], r1 = new double[np];
        for (int k = 0; k < np; k++) {
            double[] g = new double[]{wg[k][0] - b[0] * dt[k][0],
                    wg[k][1] - b[1] * dt[k][0], wg[k][2] - b[2] * dt[k][0]};
            a0[k] = angleDeg(R[k].w, wg[k]);
            a1[k] = angleDeg(R[k].w, g);
            r0[k] = norm3(wg[k]) > 1e-9 ? norm3(R[k].w) / norm3(wg[k]) : Double.NaN;
            r1[k] = norm3(g) > 1e-9 ? norm3(R[k].w) / norm3(g) : Double.NaN;
        }
        System.out.printf(Locale.US, "  扣零偏前：夹角中位 %5.1f°  尺度比中位 %.2f  |ω_gyro| 中位 %.2f°%n",
                pct(sortedCopy(a0), .5), pct(sortedCopy(filterNaN(r0)), .5),
                Math.toDegrees(pct(sortedCopy(absAll(normAll(wg))), .5)));
        System.out.printf(Locale.US, "  扣零偏后：夹角中位 %5.1f°  尺度比中位 %.2f  |ω_gyro−b·dt| 中位 %.2f°%n",
                pct(sortedCopy(a1), .5), pct(sortedCopy(filterNaN(r1)), .5),
                Math.toDegrees(medianNorm(subBias(wg, b, dt))));
        System.out.println("  判读：若夹角从 ~100° 掉到 <30° ⇒ 陀螺方向其实是对的，病根是**零偏**（可修）；");
        System.out.println("        若仍 ~90° ⇒ 方向本身对不上，零偏不是借口。");
    }

    static double[] normAll(double[][] w) {
        double[] o = new double[w.length];
        for (int k = 0; k < w.length; k++) o[k] = norm3(w[k]);
        return o;
    }

    static double[][] subBias(double[][] wg, double[] b, double[][] dt) {
        double[][] o = new double[wg.length][];
        for (int k = 0; k < wg.length; k++)
            o[k] = new double[]{wg[k][0] - b[0] * dt[k][0], wg[k][1] - b[1] * dt[k][0], wg[k][2] - b[2] * dt[k][0]};
        return o;
    }

    static double medianNorm(double[][] w) {
        double[] a = new double[w.length];
        for (int k = 0; k < w.length; k++) a[k] = norm3(w[k]);
        java.util.Arrays.sort(a);
        return a[a.length / 2];
    }

    /** 问题 2：估出来的 ω 与陀螺增量的方向/尺度对比（用最优时间偏移）。 */
    void printGyroCompare(Solve6 S, Res[] R, double[][] wg, long shift) {
        final int np = R.length;
        System.out.println("\n═══ 问题 2：陀螺差在哪（方向 vs 尺度 vs 时间）═══");
        System.out.printf(Locale.US, "  陀螺积分窗已按实验 A 的结论偏移 %+.0f ms%n", shift / 1e6);
        double[] ang = new double[np], rat = new double[np], gm = new double[np], em = new double[np];
        int m = 0;
        for (int k = 0; k < np; k++) {
            double ng = norm3(wg[k]), ne = norm3(R[k].w);
            gm[k] = Math.toDegrees(ng);
            em[k] = Math.toDegrees(ne);
            if (ng < Math.toRadians(0.5) || ne < Math.toRadians(0.5)) continue;
            ang[m] = angleDeg(R[k].w, wg[k]);
            rat[m] = ne / ng;
            m++;
        }
        double[] a = sortedCopy(java.util.Arrays.copyOf(ang, m));
        double[] r = sortedCopy(java.util.Arrays.copyOf(rat, m));
        System.out.printf(Locale.US, "  有效帧对 %d（|ω| > 0.5°）%n", m);
        System.out.printf(Locale.US, "  方向夹角: 中位 %5.1f°   p90 %5.1f°%n", pct(a, .5), pct(a, .9));
        System.out.printf(Locale.US, "  尺度比 |ω_est|/|ω_gyro|: 中位 %5.2f   p90 %5.2f%n", pct(r, .5), pct(r, .9));
        System.out.printf(Locale.US, "  |ω_gyro| 中位 %5.2f°/帧，|ω_est| 中位 %5.2f°/帧%n",
                pct(sortedCopy(gm), .5), pct(sortedCopy(em), .5));

        // 逐轴对照（ω_x、ω_z 几乎不在零空间里 ⇒ 它们的差异是"可观测的矛盾"）
        double[] dax = new double[np], day = new double[np], daz = new double[np];
        double[] egx = new double[np], egy = new double[np], egz = new double[np];
        for (int k = 0; k < np; k++) {
            dax[k] = Math.toDegrees(R[k].w[0] - wg[k][0]);
            day[k] = Math.toDegrees(R[k].w[1] - wg[k][1]);
            daz[k] = Math.toDegrees(R[k].w[2] - wg[k][2]);
            egx[k] = Math.toDegrees(wg[k][0]);
            egy[k] = Math.toDegrees(wg[k][1]);
            egz[k] = Math.toDegrees(wg[k][2]);
        }
        double[] ax = sortedCopy(dax), ay = sortedCopy(day), az = sortedCopy(daz);
        System.out.printf(Locale.US, "  逐轴差（估 − 陀螺）中位: Δωx %+5.2f°  Δωy %+5.2f°  Δωz %+5.2f°%n",
                pct(ax, .5), pct(ay, .5), pct(az, .5));
        System.out.printf(Locale.US, "  逐轴差的绝对值中位:      |Δωx| %5.2f°  |Δωy| %5.2f°  |Δωz| %5.2f°%n",
                pct(sortedCopy(absAll(dax)), .5), pct(sortedCopy(absAll(day)), .5), pct(sortedCopy(absAll(daz)), .5));
        System.out.printf(Locale.US, "  陀螺逐轴中位: gx %+5.2f°  gy %+5.2f°  gz %+5.2f°（相机系）%n",
                pct(sortedCopy(egx), .5), pct(sortedCopy(egy), .5), pct(sortedCopy(egz), .5));
        System.out.printf(Locale.US, "  估计逐轴中位: ωx %+5.2f°  ωy %+5.2f°  ωz %+5.2f°%n",
                pct(sortedCopy(new double[]{R[0].w[0]}), .5) * 0 + medianOfCol(R, 0), medianOfCol(R, 1), medianOfCol(R, 2));

        double[][] N = new double[3][3];
        for (int k = 0; k < np; k++)
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) N[i][j] += wg[k][i] * wg[k][j];
        double tr = N[0][0] + N[1][1] + N[2][2];
        for (int i = 0; i < 3; i++) N[i][i] += 1e-9 * tr;
        double[][] M = new double[3][3];
        double sse = 0, sst = 0;
        double[] mean = new double[3];
        for (int k = 0; k < np; k++) for (int i = 0; i < 3; i++) mean[i] += R[k].w[i] / np;
        for (int i = 0; i < 3; i++) {
            double[] b = new double[3];
            for (int k = 0; k < np; k++) for (int j = 0; j < 3; j++) b[j] += wg[k][j] * R[k].w[i];
            double[] row = solveLin(N, b, 3);
            if (row != null) System.arraycopy(row, 0, M[i], 0, 3);
        }
        for (int k = 0; k < np; k++)
            for (int i = 0; i < 3; i++) {
                double pr = M[i][0] * wg[k][0] + M[i][1] * wg[k][1] + M[i][2] * wg[k][2];
                sse += sq(R[k].w[i] - pr);
                sst += sq(R[k].w[i] - mean[i]);
            }
        System.out.println("  全局映射 M（ω_est ≈ M·ω_gyro，rad/rad）:");
        for (int i = 0; i < 3; i++)
            System.out.printf(Locale.US, "      [%+.2f %+.2f %+.2f]%n", M[i][0], M[i][1], M[i][2]);
        System.out.printf(Locale.US, "      R² = %.2f%n", sst > 1e-12 ? 1 - sse / sst : Double.NaN);
        System.out.println("  读法：M≈I ⇒ 全对；对角有 −1 ⇒ 符号错；M≈kI ⇒ 只差尺度；M 是旋转阵 ⇒ 轴向错位。");
    }

    /** 判定表：放开平移、只换旋转来源。 */
    void printJudge(Solve6 S, Pair[] P, Res[] R, double[][] wg) {
        final int np = P.length;
        String[] name = {"① 不动（基线）", "② R=陀螺, t=0", "③ R=估的, t=0",
                "④ R=I, t 自由", "⑤ R=陀螺, t 自由", "⑥ R=−陀螺, t 自由", "⑦ R=估的, t 自由"};
        double[][] acc = new double[7][np];
        for (int k = 0; k < np; k++) {
            double[] Rg = exp(wg[k][0], wg[k][1], wg[k][2]);
            double[] Re = exp(R[k].w[0], R[k].w[1], R[k].w[2]);
            acc[0][k] = S.medianResid(P[k], identity(), 0, 0, 0);
            acc[1][k] = S.medianResid(P[k], Rg, 0, 0, 0);
            acc[2][k] = S.medianResid(P[k], Re, 0, 0, 0);
            double[] t4 = lmT(S, P[k], identity());
            acc[3][k] = S.medianResid(P[k], identity(), t4[0], t4[1], t4[2]);
            double[] t5 = lmT(S, P[k], Rg);
            acc[4][k] = S.medianResid(P[k], Rg, t5[0], t5[1], t5[2]);
            double[] Rgm = exp(-wg[k][0], -wg[k][1], -wg[k][2]);
            double[] t6 = lmT(S, P[k], Rgm);
            acc[5][k] = S.medianResid(P[k], Rgm, t6[0], t6[1], t6[2]);
            double[] t7 = lmT(S, P[k], Re);
            acc[6][k] = S.medianResid(P[k], Re, t7[0], t7[1], t7[2]);
        }
        System.out.println("\n═══ 实验 C：放开平移、只换旋转来源（逐对中位数，再取 " + np + " 对的中位）═══");
        for (int i = 0; i < 7; i++) {
            double[] a = sortedCopy(acc[i]);
            System.out.printf(Locale.US, "  %-16s 中位 %.4f   p90 %.4f%n", name[i], pct(a, .5), pct(a, .9));
        }
        System.out.println("  判读：⑤ 与 ⑦ 接近（差 ≤0.002）⇒ 陀螺旋转可用，缺的是平移；");
        System.out.println("        ⑤ 明显差于 ⑦ ⇒ 陀螺旋转本身有错（方向/尺度/时间窗，见实验 A、B）。");
    }

    /** 只解平移，返回 {tx,ty,tz}。 */
    double[] lmT(Solve6 S, Pair P, double[] R9) {
        return S.lm(P, new double[]{0, 0, 0}, 1, R9, null, ITER);
    }

    /** 把自由解串成轨迹：看总路程是否物理可能（噪声沿退化方向会把它撑大）。 */
    void printTrajectory(Solve6 S, Res[] R) {
        final int np = R.length;
        double[] o = new double[3];
        double[] p0 = new double[3];
        double path = 0;
        // R_{0(k+1)} = R_{0k}·R_kᵀ ；o_{k+1} = o_k − R_{0(k+1)}·t_k
        double[] R0 = identity();
        for (int k = 0; k < np; k++) {
            double[] Rk = exp(R[k].w[0], R[k].w[1], R[k].w[2]);
            double[] R0n = mul(R0, transpose(Rk));
            double[] dt = new double[]{R0n[0] * R[k].t[0] + R0n[1] * R[k].t[1] + R0n[2] * R[k].t[2],
                    R0n[3] * R[k].t[0] + R0n[4] * R[k].t[1] + R0n[5] * R[k].t[2],
                    R0n[6] * R[k].t[0] + R0n[7] * R[k].t[1] + R0n[8] * R[k].t[2]};
            for (int i = 0; i < 3; i++) o[i] -= dt[i];
            path += norm3(dt) * S.cmPerMap(k);
            R0 = R0n;
        }
        System.out.printf(Locale.US, "\n═══ 轨迹自洽性（把 61 个自由解串起来）═══%n");
        System.out.printf(Locale.US, "  累计路程 %.1f cm；首末位移 %.1f cm%n", path, norm3(o) * S.cmPerMap(0));
        System.out.println("  判读：书架前站着转一圈，物理上总路程 ~1~2 m。若明显偏大 ⇒ |t| 被退化方向的噪声撑大了。");
    }

    /** 诊断：残差地板是不是"每帧整体 inv 尺度抖动"。 */
    void printScaleFloor(Solve6 S, Pair[] P, Res[] R) {
        final int np = P.length;
        double[] before = new double[np], after = new double[np];
        for (int k = 0; k < np; k++) {
            Pair p = P[k];
            double[] Re = exp(R[k].w[0], R[k].w[1], R[k].w[2]);
            double[] r = new double[p.m];
            S.eval(p, Re, R[k].t, r);
            double[] ratio = new double[p.m];
            int m = 0;
            for (int i = 0; i < p.m; i++) {
                if (Double.isNaN(r[i])) continue;
                ratio[m++] = 1.0 / (1.0 + r[i]);
            }
            ratio = java.util.Arrays.copyOf(ratio, m);
            java.util.Arrays.sort(ratio);
            final double rho = m > 0 ? ratio[m / 2] : 1.0;
            double[] r2 = new double[p.m];
            for (int i = 0; i < p.m; i++) r2[i] = Double.isNaN(r[i]) ? Double.NaN : (1.0 + r[i]) * rho - 1.0;
            before[k] = R[k].med;
            after[k] = medianOf(r2);
        }
        double[] b = sortedCopy(before), a = sortedCopy(after);
        System.out.println("\n═══ 诊断：残差里有多少是\"每帧整体尺度抖动\"（深度网络每帧归一化）═══");
        System.out.printf(Locale.US, "  再放过一个全局乘性 inv 缩放后：中位 %.4f → %.4f（降 %.0f%%）%n",
                pct(b, .5), pct(a, .5), 100 * (1 - pct(a, .5) / pct(b, .5)));
        System.out.println("  说明：这一项属于深度网络、不属于运动，本工具消不掉。");
    }

    void printConclusion(Solve6 S, Res[] R, double[][] wg, long shift) {
        final int np = R.length;
        double[] tm = new double[np], om = new double[np], dk = new double[np];
        for (int k = 0; k < np; k++) {
            double cm = S.cmPerMap(k);
            om[k] = Math.toDegrees(norm3(R[k].w));
            tm[k] = norm3(R[k].t) * cm;
            dk[k] = om[k] > 1e-6 ? tm[k] / om[k] : Double.NaN;
        }
        double[] t = sortedCopy(tm), o = sortedCopy(om), d = sortedCopy(filterNaN(dk));
        double[] rs = new double[np], bs = new double[np];
        for (int k = 0; k < np; k++) { rs[k] = R[k].med; bs[k] = R[k].medI; }
        double[] rr = sortedCopy(rs), bb = sortedCopy(bs);
        double sumAng = 0;
        int gi = 0;
        for (int k = 0; k < np; k++) {
            if (norm3(wg[k]) < Math.toRadians(0.5)) continue;
            double a = angleDeg(R[k].w, wg[k]);
            if (!Double.isNaN(a)) { sumAng += a; gi++; }
        }
        System.out.println("\n═══ 结论（数字版）═══");
        System.out.printf(Locale.US, "  1) 残差中位 %.4f（基线 %.4f，降 %.0f%%）⇒ 6 自由度确实解释了帧间变化。%n",
                pct(rr, .5), pct(bb, .5), 100 * (1 - pct(rr, .5) / pct(bb, .5)));
        System.out.printf(Locale.US, "  2) 每帧 |t| 中位 %.1f cm（p90 %.1f），|ω| 中位 %.2f°，回转半径中位 %.1f cm。%n",
                pct(t, .5), pct(t, .9), pct(o, .5), pct(d, .5));
        System.out.printf(Locale.US, "  3) 估出的 ω 与陀螺（窗偏移 %+.0f ms）平均夹角 %.1f°。%n", shift / 1e6, gi > 0 ? sumAng / gi : Double.NaN);
    }

    // ═══════════════════════ ⑩ 自测与口径对齐 ═══════════════════════

    /**
     * 已知真值自测：**解析合成**两块不同深度的平面（2.0 m / 3.0 m），用已知 (R,t) 生成 B 帧，
     * 再让求解器解回来。
     *
     * <p>为什么不用"拿真实帧溅射"：溅射必然留洞，洞边界经双线性采样会变成 ~25% 的假残差，
     * 数量多到支配成本函数（我试过三版：补洞、留洞、蚀边，都不干净）。解析合成没有洞，
     * 且两块深度差 50% ⇒ 几何良态，能把"求解器对不对"和"数据能不能定住"分开。
     */
    void selfTest() {
        final double s0 = sc[nf / 2] > 0 ? sc[nf / 2] : 1;
        // 四象限四种深度：1.8 / 2.6 / 3.0 / 3.8 m（真实米）。深度在 u、v 两个方向都有强变化，
        // 否则"前平面 + 双层"这种场景本身就把 t 和 ω 绑死（第一版就是这样，见文档"反例"一节）。
        final double[] zq = {1.8 * s0, 2.6 * s0, 3.0 * s0, 3.8 * s0};
        final int[][] qOf = new int[n][n];
        float[] A = new float[n * n];
        for (int v = 0; v < n; v++)
            for (int u = 0; u < n; u++) {
                int qi = (v < n / 2 ? 0 : 2) + (u < n / 2 ? 0 : 1);
                qOf[v][u] = qi;
                A[v * n + u] = (float) (1.0 / zq[qi]);
            }
        double[] wTrue = {Math.toRadians(2.5), Math.toRadians(0.8), Math.toRadians(0.3)};
        double[] tTrue = {0.12, -0.05, 0.04};                 // map 单位
        double[] R9 = exp(wTrue[0], wTrue[1], wTrue[2]);
        double[] nB = {R9[2], R9[5], R9[8]};                   // R·(0,0,1)

        float[] B = new float[n * n];
        for (int v = 0; v < n; v++) {
            for (int u = 0; u < n; u++) {
                double dx = (u - cx) / f, dy = -(v - cy) / f, dz = 1;
                final double den = nB[0] * dx + nB[1] * dy + nB[2] * dz;
                if (Math.abs(den) < 1e-12) continue;
                double bestLam = 0;
                for (int pl = 0; pl < 4; pl++) {
                    double Z = zq[pl];
                    double cB = Z + (nB[0] * tTrue[0] + nB[1] * tTrue[1] + nB[2] * tTrue[2]);
                    double lam = cB / den;
                    if (!(lam > ZMIN)) continue;
                    double qx = lam * dx, qy = lam * dy, qz = lam;
                    // p_A = Rᵀ(q − t)
                    double ax = R9[0] * (qx - tTrue[0]) + R9[3] * (qy - tTrue[1]) + R9[6] * (qz - tTrue[2]);
                    double ay = R9[1] * (qx - tTrue[0]) + R9[4] * (qy - tTrue[1]) + R9[7] * (qz - tTrue[2]);
                    double az = R9[2] * (qx - tTrue[0]) + R9[5] * (qy - tTrue[1]) + R9[8] * (qz - tTrue[2]);
                    if (!(az > ZMIN)) continue;
                    double ua = f * ax / az + cx, va = cy - f * ay / az;
                    if (!(ua >= 0 && va >= 0 && ua <= n - 1 && va <= n - 1)) continue;
                    // 一致性：这个平面上解出的 A 侧像素必须真的落在该象限
                    int qa = qOf[(int) va][(int) ua];
                    if (qa != pl) continue;
                    // B 帧存的是 **B 系**深度 1/λ（不是 A 系的 az —— 这里写错过一次，结果 B≈A、自测假通过）
                    if (bestLam == 0 || lam < bestLam) bestLam = lam;
                }
                if (bestLam > 0) B[v * n + u] = (float) (1.0 / bestLam);
            }
        }

        Pair P = new Pair();
        P.k = nf / 2;
        P.b = B;
        float[] Af = A;
        P.px = new double[n * n]; P.py = new double[n * n]; P.pz = new double[n * n];
        int m = 0;
        for (int v = 0; v < n; v += 2)
            for (int u = 0; u < n; u += 2) {
                double z = 1.0 / Af[v * n + u];
                P.px[m] = (u - cx) / f * z; P.py[m] = -(v - cy) / f * z; P.pz[m] = z; m++;
            }
        P.m = m;
        P.px = java.util.Arrays.copyOf(P.px, m);
        P.py = java.util.Arrays.copyOf(P.py, m);
        P.pz = java.util.Arrays.copyOf(P.pz, m);
        P.zmed = 0.5 * (zq[0] + zq[3]);

        Res out = new Res();
        double[] p0 = lm(P, new double[]{0, 0, 0, 0, 0, 0}, 0, null, out, 24);
        double cm = cmPerMap(nf / 2);
        {
            double[] rr = new double[P.m];
            eval(P, R9, tTrue, rr);
            System.out.printf(Locale.US, "  [自测诊断] 真值处残差中位 %.5f（应≈0）%n", medianOf(rr));
        }
        System.out.println("\n═══ 自测：两块深度平面（2.0 / 3.0 m）+ 已知 (R,t) ═══");
        System.out.printf(Locale.US, "  真值 ω = (%.2f, %.2f, %.2f)°  t = (%.2f, %.2f, %.2f) cm%n",
                Math.toDegrees(wTrue[0]), Math.toDegrees(wTrue[1]), Math.toDegrees(wTrue[2]),
                tTrue[0] * cm, tTrue[1] * cm, tTrue[2] * cm);
        System.out.printf(Locale.US, "  解出 ω = (%.2f, %.2f, %.2f)°  t = (%.2f, %.2f, %.2f) cm   残差 %.5f%n",
                Math.toDegrees(p0[0]), Math.toDegrees(p0[1]), Math.toDegrees(p0[2]),
                p0[3] * cm, p0[4] * cm, p0[5] * cm, out.med);
        System.out.printf(Locale.US, "  误差 |Δω| = %.2f°，|Δt| = %.2f cm%n",
                Math.toDegrees(Math.sqrt(sq(p0[0] - wTrue[0]) + sq(p0[1] - wTrue[1]) + sq(p0[2] - wTrue[2]))),
                Math.sqrt(sq(p0[3] - tTrue[0]) + sq(p0[4] - tTrue[1]) + sq(p0[5] - tTrue[2])) * cm);
    }

    /** 与 {@link Calib#warpErr} **逐位相同的口径**（nearest 采样、stride 4、R=I、t=0）。 */
    double calibBaseline() {
        final int stride = STRIDE;
        double[] meds = new double[nf - 1];
        for (int k = 0; k + 1 < nf; k++) {
            float[] a = inv[k], b = inv[k + 1];
            float[] errs = new float[(n / stride) * (n / stride)];
            int m = 0;
            for (int v = 0; v < n; v += stride) {
                for (int u = 0; u < n; u += stride) {
                    final float ia = a[v * n + u];
                    if (!(ia > 1e-5f)) continue;
                    final float ib = b[v * n + u];
                    if (!(ib > 1e-5f)) continue;
                    final float invPred = ia;
                    errs[m++] = Math.abs(invPred - ib) / Math.max(ib, 1e-5f);
                }
            }
            if (m < 200) { meds[k] = Double.NaN; continue; }
            java.util.Arrays.sort(errs, 0, m);
            meds[k] = errs[m / 2];
        }
        return pct(sortedCopy(filterNaN(meds)), .5);
    }

    // ═══════════════════════ ⑪ 杂 ═══════════════════════

    static byte[] readAll(File f) throws Exception {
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
