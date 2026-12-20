package com.dsh.scan;

import java.util.Arrays;

/**
 * **位移场 + 深度图 → 帧间 6 自由度运动 {@code (ω,T)}** —— 给 ICP 当**平移先验**。
 *
 * <h3>为什么要有这个类</h3>
 * 现在喂给 {@link Tracker} 的先验是「上一帧位姿」= **零位移**。场景以平面为主时，
 * 沿平面的平移在点-面残差里**完全不可观测**（平面映到平面，残差恒 0），
 * ICP 就沿面滑走：`.tmp/rec/v9` 第 0→1 帧真实只走了 **0.5 cm / 0.5°**，
 * 深度 ICP 解成 **22.5 cm / 6.2°** 而内点还有 0.85（见 `docs/方案-IMU与图像耦合-20261213.md` §3）。
 * 零平移先验是它发散的**直接原因之一**。
 *
 * <p>这个类不做对应点、不建地图，只回答一个纯图像 + 深度的问题：
 * 「这两帧之间，相机在相机系里转了多少、走了多少」。它的解**独立于 ICP**，
 * 所以同时也是量 ICP 的参考真值（`tools/replay/MotionFieldProbe`）。
 *
 * <h3>算法（一阶小运动光流，Longuet-Higgins）</h3>
 * 相机系 x 右 / y 下 / z 前，图像 u 右 / v 下，{@code f} 焦距（像素），{@code (uc,vc)} 相对主点：
 * <pre>
 *   du = (uc·vc/f)·ωx − (f + uc²/f)·ωy + vc·ωz + (f·Tx − uc·Tz)/Z
 *   dv = (f + vc²/f)·ωx − (uc·vc/f)·ωy − uc·ωz + (f·Ty − vc·Tz)/Z
 * </pre>
 * 给定每个图块的位移 {@code (du,dv)} 和中位深度 {@code Z}，**对 {@code (ω,T)} 是线性的**
 * ⇒ 一次 6×6 最小二乘就解出来。旋转项与 Z 无关、平移项 ∝ 1/Z，
 * **深度不同才把两者分开** —— 这就是"深度图当辅助"的全部价值。
 *
 * <p>位移用**相位相关**（{@code 48×48} 图块、步长 24、逐块求整像素峰）：光照变化不敏感、
 * 不需要特征点、也没有光流那种迭代发散。峰不够突出（白墙/重复纹理）的块直接丢掉。
 *
 * <h3>与 python 版的关系</h3>
 * 逐行等价移植自 {@code tools/flow_feasibility.py}（那版在 v9 上残差 0.06~0.5 px 已验证）：
 * 同样的图块网格、同样的峰闸（峰/背景 ≥ 8）、同样的「定住 0 位移的块不要」、
 * 同样的 2×MAD 外点剔除 4 轮。**判据是两边 (ω,T) 相差 < 10%。**
 * 图块 48 不是 2 的幂，{@link #fft48} 用 3×16 的混合基把 16 点子变换交给
 * {@link FlowPrior#fft1}（一次只改一个变量：FFT 只留一份实现）。
 *
 * <p>纯 Java（无安卓依赖），手机和电脑重放共用同一份。
 */
final class MotionField {

    // ── 参数（和 python 版一致；离线 A/B 可以直接改）────────────────────────

    /** 图块边长（像素）。48 是 python 版验证过的值：太小解不出 2 px 的位移，太大混进非刚性。 */
    static int PATCH = 48;
    /** 图块步长（像素）。24 = 半块重叠：320² 上 12×12 = 144 块。 */
    static int STEP = 24;
    /** 相关峰 / 背景均值 的下限。低于它 = 这块没有可靠位移（白墙、全黑、重复纹理）。 */
    static double PEAK_MIN = 8.0;
    /** 方程数少于它就直接判失败（6 个未知量，30 个方程是 python 版的下限）。 */
    static int MIN_ROWS = 30;
    /** 外点剔除的迭代轮数（python 版 4 轮）。 */
    static int OUT_ITERS = 4;
    /** 外点门限 = 这个倍数 × 残差绝对值的中位（python 版 2.0）。 */
    static double OUT_SIGMA = 2.0;

    // ── 结果（每次 solve 覆写）──────────────────────────────────────────────

    /** 帧间转角（相机系，**弧度**）：{@code ωx,ωy,ωz}。 */
    final double[] omega = new double[3];
    /** 帧间平移（相机系，**米**）：{@code Tx,Ty,Tz}。 */
    final double[] trans = new double[3];
    /** 内点残差的 RMS（**像素**）。0.5 px 以内说明模型对得上这段运动。 */
    double residualPx;
    /** 参与最后一次求解的**方程数**（= 2×块数 − 被剔的方程），用于判"样本够不够"。 */
    int inliers;
    /** 通过峰闸且深度有效的图块数。 */
    int blocks;
    /** 上一次 solve 的墙钟耗时（毫秒）。 */
    double ms;

    // ── 缓冲（不每帧 new：320² 一帧要跑 144 个图块）────────────────────────
    private final int n;
    /** 图块边长与步长在**构造时**取一次快照：缓冲是按它们开的，运行期改 static 不会改变语义。 */
    private final int p, step;
    private final double[] aRe, aIm;              // 打包频谱 z = F(g0−m₀ + i·(g1−m₁))，原地改成 R 再逆变换
    private final double[][] subRe = new double[3][16];   // 混合基：3 条 16 点子序列
    private final double[][] subIm = new double[3][16];
    private final double[] midRe = new double[48];        // 混合基合并的暂存
    private final double[] midIm = new double[48];
    private final double[] twC1 = new double[48], twS1 = new double[48];   // W48^{k}
    private final double[] twC2 = new double[48], twS2 = new double[48];   // W48^{2k}
    private final double[] twSn1 = new double[48], twSn2 = new double[48]; // 上面两个的相反数（逆变换）
    private final int[] rev;                              // 二维频谱的 −k 下标（相位拆包用）
    private final double[] zs;                            // 中位深度的选择缓冲
    /** 设计矩阵（行优先，每行 6 个）与右端项；行数上限 = 2×图块数。 */
    private final double[] rows;
    private final double[] rhs;
    private final boolean[] keep, next;
    private final double[] rTmp;

    MotionField(int n) {
        this.n = n;
        this.p = PATCH;
        this.step = STEP;
        final int p2 = p * p;
        this.aRe = new double[p2]; this.aIm = new double[p2];
        this.zs = new double[p2];
        this.rev = new int[p2];
        final int maxBlocks = ((n - p) / step + 1) * ((n - p) / step + 1) + 1;
        this.rows = new double[maxBlocks * 2 * 6];
        this.rhs = new double[maxBlocks * 2];
        this.keep = new boolean[maxBlocks * 2];
        this.next = new boolean[maxBlocks * 2];
        this.rTmp = new double[maxBlocks * 2];
        // 混合基的旋转因子 W48^{k} / W48^{2k}（正向）；逆向取共轭
        for (int k = 0; k < 48; k++) {
            final double a1 = -2.0 * Math.PI * k / 48.0;
            twC1[k] = Math.cos(a1);
            twS1[k] = Math.sin(a1);
            twSn1[k] = -twS1[k];
            final double a2 = 2.0 * a1;
            twC2[k] = Math.cos(a2);
            twS2[k] = Math.sin(a2);
            twSn2[k] = -twS2[k];
        }
        // −k 的二维下标：u → (p−u)%p、v → (p−v)%p
        for (int v = 0; v < p; v++) {
            final int vv = (p - v) % p;
            for (int u = 0; u < p; u++) {
                rev[v * p + u] = vv * p + ((p - u) % p);
            }
        }
    }

    /**
     * 解一对帧的 {@code (ω,T)}。
     *
     * @param g0 前一帧灰度（n×n）；只有**相对**亮度有意义（相位相关会先减均值、再归一化，整体曝光变化不影响）
     * @param g1 这一帧灰度（n×n）
     * @param z0 **前一帧**的深度（n×n，米；{@code 0} 或负 = 无效）。必须与 g0 同一帧
     *           —— 位移是从 g0 到 g1 的，深度要取"源"那张图的
     * @param f,cx,cy 内参与主点（像素）
     * @return true = 解出来了（{@link #omega}/{@link #trans} 有效）；false = 样本不足/矩阵奇异
     */
    boolean solve(float[] g0, float[] g1, float[] z0, float f, float cx, float cy) {
        final long t0 = System.nanoTime();
        omega[0] = omega[1] = omega[2] = 0;
        trans[0] = trans[1] = trans[2] = 0;
        residualPx = 9999;
        inliers = 0;
        blocks = 0;
        if (g0 == null || g1 == null || z0 == null || !(f > 0) || g0.length < n * n) return false;

        final int p2 = p * p;
        final double invF = 1.0 / f;
        int nr = 0;
        for (int v0 = 0; v0 + p <= n; v0 += step) {
            for (int u0 = 0; u0 + p <= n; u0 += step) {
                // ① 两块图块减去各自均值后**打包进一个复数数组** {@code z = a + i·b}
                //    （相位相关不关心直流，均值一定要减）
                double ma = 0, mb = 0;
                for (int y = 0; y < p; y++) {
                    final int row = (v0 + y) * n + u0;
                    for (int x = 0; x < p; x++) { ma += g0[row + x]; mb += g1[row + x]; }
                }
                ma /= p2; mb /= p2;
                for (int y = 0; y < p; y++) {
                    final int row = (v0 + y) * n + u0, o = y * p;
                    for (int x = 0; x < p; x++) {
                        final int i = o + x;
                        aRe[i] = g0[row + x] - ma;
                        aIm[i] = g1[row + x] - mb;
                    }
                }
                // ② 相位相关：**一次**复数 FFT 同时得到 A 和 B（两路实信号装一路，省 1/3 的 FFT），
                //    拆开后原地算成归一化互功率谱 R = A·conj(B)/|A·B|，再逆变换回空间域
                fft2(aRe, aIm, false);
                phaseOnly();
                fft2(aRe, aIm, true);
                int best = 0;
                double bv = -1e18, sum = 0;
                for (int i = 0; i < p2; i++) {
                    if (aRe[i] > bv) { bv = aRe[i]; best = i; }
                    sum += Math.abs(aRe[i]);
                }
                // 峰必须明显高于背景，否则这块要么没纹理、要么位移被别的东西污染了
                final double peak = bv / (sum / p2 + 1e-9);
                if (peak < PEAK_MIN) continue;
                int dy = best / p, dx = best % p;
                if (dx > p / 2) dx -= p;
                if (dy > p / 2) dy -= p;
                // 峰值在"内容位移的相反数"上（与 FlowPrior 同一个符号约定）⇒ 内容位移 = −峰
                final int du = -dx, dv = -dy;
                if (du == 0 && dv == 0) continue;          // 没动 = 平坦区/相关峰落在原点，不可信
                // ③ 这块的中位深度（取前一帧）
                final double Z = medianZ(z0, u0, v0, p);
                if (!(Z > 0.05)) continue;
                // ④ 两条线性方程（相对主点的块中心；p/2 而不是 (p−1)/2，和 python 版逐位一致）
                final double uc = u0 + p * 0.5 - cx;
                final double vc = v0 + p * 0.5 - cy;
                blocks++;
                final int o = nr * 6;
                rows[o] = uc * vc * invF;
                rows[o + 1] = -(f + uc * uc * invF);
                rows[o + 2] = vc;
                rows[o + 3] = f / Z;
                rows[o + 4] = 0;
                rows[o + 5] = -uc / Z;
                rhs[nr++] = du;
                final int o2 = nr * 6;
                rows[o2] = f + vc * vc * invF;
                rows[o2 + 1] = -uc * vc * invF;
                rows[o2 + 2] = -uc;
                rows[o2 + 3] = 0;
                rows[o2 + 4] = f / Z;
                rows[o2 + 5] = -vc / Z;
                rhs[nr++] = dv;
            }
        }
        if (nr < MIN_ROWS) { ms = (System.nanoTime() - t0) / 1e6; return false; }

        // ⑤ 一次最小二乘 + 迭代剔外点（2×MAD，逐方程剔；python 版同口径）
        Arrays.fill(keep, 0, nr, true);
        int kept = nr;
        double[] x = lstsq(nr, keep);
        for (int iter = 0; x != null && iter < OUT_ITERS; iter++) {
            final double lim = OUT_SIGMA * medianAbs(nr, x) + 1e-6;
            int nk = 0;
            for (int i = 0; i < nr; i++) {
                next[i] = Math.abs(resid(i, x)) <= lim;
                if (next[i]) nk++;
            }
            if (nk < MIN_ROWS || nk == kept) break;
            System.arraycopy(next, 0, keep, 0, nr);
            kept = nk;
            final double[] x2 = lstsq(nr, keep);
            if (x2 == null) break;
            x = x2;
        }
        if (x == null) { ms = (System.nanoTime() - t0) / 1e6; return false; }
        System.arraycopy(x, 0, omega, 0, 3);
        System.arraycopy(x, 3, trans, 0, 3);
        double s = 0;
        for (int i = 0; i < nr; i++) if (keep[i]) { final double r = resid(i, x); s += r * r; }
        residualPx = kept > 0 ? Math.sqrt(s / kept) : 9999;
        inliers = kept;
        ms = (System.nanoTime() - t0) / 1e6;
        return true;
    }

    /**
     * 把 {@code (ω,T)} 写成 4×4 增量（行优先）：**"前一帧相机系 ← 这一帧相机系"**，
     * 和 {@code Tracker.composePose(T0, dT)} 的 {@code dT} 同语义 ⇒ {@code 新先验 = T0 ∘ delta}。
     *
     * <p>{@code T} 是**相机系**里的位移，所以复合时平移要跟着 {@code R0} 转
     * （{@link Tracker#composePose} 已经处理这一点，别自己写 {@code t += T}）。
     */
    float[] deltaPose() {
        final double wx = omega[0], wy = omega[1], wz = omega[2];
        final double th2 = wx * wx + wy * wy + wz * wz;
        final double a, b;
        if (th2 < 1e-12) { a = 1.0; b = 0.5; }
        else { final double th = Math.sqrt(th2); a = Math.sin(th) / th; b = (1.0 - Math.cos(th)) / th2; }
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        final float[] out = new float[16];
        out[0] = (float) (1 - b * (yy + zz));
        out[1] = (float) (-a * wz + b * xy);
        out[2] = (float) (a * wy + b * xz);
        out[3] = (float) trans[0];
        out[4] = (float) (a * wz + b * xy);
        out[5] = (float) (1 - b * (xx + zz));
        out[6] = (float) (-a * wx + b * yz);
        out[7] = (float) trans[1];
        out[8] = (float) (-a * wy + b * xz);
        out[9] = (float) (a * wx + b * yz);
        out[10] = (float) (1 - b * (xx + yy));
        out[11] = (float) trans[2];
        out[15] = 1f;
        return out;
    }

    // ─────────────────────────── 最小二乘 ───────────────────────────

    /**
     * 加权（按 keep 选行）最小二乘：解 6 个未知数。
     *
     * <p>用**正规方程 + 列等化**而不是 SVD：6×6、288 行、手机上跑，正规方程快一个量级；
     * 列等化（每列除自己的范数）把「旋转列 ~ f」和「平移列 ~ f/Z」拉到同一量级，
     * 病态程度降下来 —— 解本身不变（相似变换），只是数值上不被 f/Z 那几个大列压死。
     */
    private double[] lstsq(int nr, boolean[] use) {
        final double[] H = new double[36], g = new double[6], sc = new double[6];
        for (int k = 0; k < 6; k++) {
            double s = 0;
            for (int i = 0; i < nr; i++) if (use[i]) { final double v = rows[i * 6 + k]; s += v * v; }
            sc[k] = Math.sqrt(s);
            if (!(sc[k] > 1e-12)) return null;
        }
        for (int i = 0; i < nr; i++) {
            if (!use[i]) continue;
            final int o = i * 6;
            final double a0 = rows[o] / sc[0], a1 = rows[o + 1] / sc[1], a2 = rows[o + 2] / sc[2];
            final double a3 = rows[o + 3] / sc[3], a4 = rows[o + 4] / sc[4], a5 = rows[o + 5] / sc[5];
            final double b = rhs[i];
            H[0] += a0 * a0; H[1] += a0 * a1; H[2] += a0 * a2; H[3] += a0 * a3; H[4] += a0 * a4; H[5] += a0 * a5;
            H[7] += a1 * a1; H[8] += a1 * a2; H[9] += a1 * a3; H[10] += a1 * a4; H[11] += a1 * a5;
            H[14] += a2 * a2; H[15] += a2 * a3; H[16] += a2 * a4; H[17] += a2 * a5;
            H[21] += a3 * a3; H[22] += a3 * a4; H[23] += a3 * a5;
            H[28] += a4 * a4; H[29] += a4 * a5;
            H[35] += a5 * a5;
            g[0] += a0 * b; g[1] += a1 * b; g[2] += a2 * b;
            g[3] += a3 * b; g[4] += a4 * b; g[5] += a5 * b;
        }
        for (int r = 0; r < 6; r++) for (int c = r + 1; c < 6; c++) H[c * 6 + r] = H[r * 6 + c];
        final double[] y = solve6(H, g);
        if (y == null) return null;
        for (int k = 0; k < 6; k++) y[k] /= sc[k];
        return y;
    }

    /** 第 i 行的残差 {@code A_i·x − b_i}（像素）。 */
    private double resid(int i, double[] x) {
        final int o = i * 6;
        return rows[o] * x[0] + rows[o + 1] * x[1] + rows[o + 2] * x[2]
                + rows[o + 3] * x[3] + rows[o + 4] * x[4] + rows[o + 5] * x[5] - rhs[i];
    }

    /** 当前内点集合上 |残差| 的中位数（2×MAD 里那个 MAD 的替身，python 版同口径）。 */
    private double medianAbs(int nr, double[] x) {
        int c = 0;
        for (int i = 0; i < nr; i++) if (keep[i]) rTmp[c++] = Math.abs(resid(i, x));
        if (c == 0) return 0;
        Arrays.sort(rTmp, 0, c);
        return rTmp[c / 2];
    }

    /** n×n 对称方程：高斯消元 + 部分主元。奇异返回 null（与 {@code Tracker.solveN} 同算法）。 */
    private static double[] solve6(double[] Ain, double[] bIn) {
        final double[][] m = new double[6][7];
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) m[r][c] = Ain[r * 6 + c];
            m[r][6] = bIn[r];
        }
        for (int col = 0; col < 6; col++) {
            int piv = col;
            for (int r = col + 1; r < 6; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
            if (Math.abs(m[piv][col]) < 1e-12) return null;
            final double[] t = m[col]; m[col] = m[piv]; m[piv] = t;
            final double d = m[col][col];
            for (int c = col; c < 7; c++) m[col][c] /= d;
            for (int r = 0; r < 6; r++) {
                if (r == col) continue;
                final double fa = m[r][col];
                if (fa == 0) continue;
                for (int c = col; c < 7; c++) m[r][c] -= fa * m[col][c];
            }
        }
        final double[] x = new double[6];
        for (int i = 0; i < 6; i++) x[i] = m[i][6];
        return x;
    }

    // ─────────────────────────── 图块统计 ───────────────────────────

    /**
     * 图块的**中位深度**（只用有效像素 {@code z > 0.05}）。
     *
     * <p>为什么用中位而不是均值：深度图上一条物体边界就能把均值拽出十几厘米，
     * 而中位稳稳落在"这块表面"上；深度不同的块是把旋转与平移分开的唯一信息。
     * 有效像素不到一半就返回 0（这块跨了空洞/超量程，{@code Z} 不可信 ⇒ 整块丢掉）。
     */
    private double medianZ(float[] z, int u0, int v0, int p) {
        int c = 0;
        for (int y = 0; y < p; y++) {
            final int row = (v0 + y) * n + u0;
            for (int x = 0; x < p; x++) {
                final float v = z[row + x];
                if (v > 0.05f) zs[c++] = v;
            }
        }
        if (c * 2 < p * p) return 0;
        final int half = c >> 1;
        final double hi = selectKth(c, half);
        if ((c & 1) == 1) return hi;
        // 偶数个：还要下半区间的最大值。selectKth 已保证 [0,half) 全部 ≤ zs[half]
        double lo = zs[0];
        for (int i = 1; i < half; i++) if (zs[i] > lo) lo = zs[i];
        return 0.5 * (lo + hi);
    }

    /**
     * 就地**选择**（Hoare 划分 + 三数取中）第 {@code k} 小的元素，不排序整个数组。
     *
     * <p>为什么不用 {@code Arrays.sort}：一帧要在 144 个图块上各求一次 2304 个数中位，
     * 实测全排序 **10 ms/帧**（占单帧预算 1/7），而选择只要 ~2n 次比较，约 1/5 的时间。
     * 中位只是"深度这块表面在哪"，不需要顺序。
     */
    private double selectKth(int c, int k) {
        int lo = 0, hi = c - 1;
        while (lo < hi) {
            final double a = zs[lo], b = zs[(lo + hi) >>> 1], d = zs[hi];
            final double pv = a < b ? (b < d ? b : (a < d ? d : a)) : (a < d ? a : (b < d ? d : b));
            int i = lo, j = hi;
            while (i <= j) {
                while (zs[i] < pv) i++;
                while (zs[j] > pv) j--;
                if (i <= j) {
                    final double t = zs[i]; zs[i] = zs[j]; zs[j] = t;
                    i++; j--;
                }
            }
            if (k <= j) hi = j; else lo = i;
        }
        return zs[lo];
    }

    // ─────────────────────────── FFT（48 = 3×16）────────────────────────────

    /** 48×48 二维原位 FFT（行 → 列）。边长 48 不是 2 的幂，交给 {@link #fft48}。 */
    private void fft2(double[] re, double[] im, boolean inv) {
        for (int y = 0; y < p; y++) fft48(re, im, y * p, 1, inv);
        for (int x = 0; x < p; x++) fft48(re, im, x, p, inv);
    }

    /**
     * 48 点原位 DFT = 3×16 混合基（Cooley–Tukey DIT）。
     *
     * <p>推导（{@code N = 3·16}，写成 {@code n = 3m + r}、{@code k = k2 + 16·k1}）：
     * <pre>
     *   X[k2 + 16·k1] = Σ_{r=0..2} W48^{r·k} · DFT16(x[3m + r])[k2]
     * </pre>
     * 即「三条 16 点子序列各自做 radix-2 FFT（直接用 {@link FlowPrior#fft1}），
     * 再用 3 个旋转因子合并」。一次 48 点变换 ≈ 3×FFT16 + 48×3 复数乘加 ——
     * 手机上 144 个图块 × 3 次二维变换（外加逆变换）还留在预算内，而零填充到 64 会贵一倍。
     *
     * @param off    起始下标
     * @param stride 相邻样本的跨度（行变换 = 1，列变换 = PATCH）
     */
    private void fft48(double[] re, double[] im, int off, int stride, boolean inv) {
        final double[] r0 = subRe[0], i0 = subIm[0];
        final double[] r1 = subRe[1], i1 = subIm[1];
        final double[] r2 = subRe[2], i2 = subIm[2];
        // ① 三条 16 点子序列（n = 3m + r）
        for (int m = 0; m < 16; m++) {
            int o = off + (m * 3) * stride;
            r0[m] = re[o]; i0[m] = im[o]; o += stride;
            r1[m] = re[o]; i1[m] = im[o]; o += stride;
            r2[m] = re[o]; i2[m] = im[o];
        }
        FlowPrior.fft1(r0, i0, inv);
        FlowPrior.fft1(r1, i1, inv);
        FlowPrior.fft1(r2, i2, inv);
        // ② 合并：X[k2 + 16·k1] = B₀[k2] + W48^{k}·B₁[k2] + W48^{2k}·B₂[k2]
        //    旋转因子表在循环外选好（正/逆只差一个符号），免得热循环里每步都判 inv
        final double[] s1t = inv ? twSn1 : twS1, s2t = inv ? twSn2 : twS2;
        final boolean direct = stride == 1;            // 行变换可以原地写，省一趟 96 个元素的搬运
        for (int k2 = 0; k2 < 16; k2++) {
            final double a0r = r0[k2], a0i = i0[k2];
            final double a1r = r1[k2], a1i = i1[k2];
            final double a2r = r2[k2], a2i = i2[k2];
            for (int k1 = 0; k1 < 3; k1++) {
                final int k = k2 + 16 * k1;
                final double c1 = twC1[k], s1 = s1t[k];
                final double c2 = twC2[k], s2 = s2t[k];
                final double or = a0r + (a1r * c1 - a1i * s1) + (a2r * c2 - a2i * s2);
                final double oi = a0i + (a1r * s1 + a1i * c1) + (a2r * s2 + a2i * c2);
                if (direct) { re[off + k] = or; im[off + k] = oi; }
                else { midRe[k] = or; midIm[k] = oi; }
            }
        }
        // ③ 列变换要先落在暂存里再按列写回
        if (!direct) {
            for (int k = 0; k < 48; k++) {
                final int o = off + k * stride;
                re[o] = midRe[k];
                im[o] = midIm[k];
            }
        }
    }

    /**
     * 把「两路实信号打包」的频谱拆开，并**原地**算成归一化互功率谱
     * {@code R = A·conj(B)/|A·B|}。
     *
     * <p>依据：{@code z = a + i·b} 且 a、b 都是实信号 ⇒ {@code A[−k] = conj(A[k])}、
     * {@code B[−k] = conj(B[k])}，于是拿 {@code Z[k]} 和 {@code Z[−k]} 就能把两者都解出来：
     * <pre>
     *   A[k] = (Z[k] + conj(Z[−k]))/2
     *   B[k] = (Z[k] − conj(Z[−k]))/(2i)
     * </pre>
     * 这一步把「两个前向 FFT」压成「一个」，省掉单帧总 FFT 的 1/3（144 个图块、每块 3 次二维变换，
     * FFT 原本占单帧 ~78%）。
     *
     * <p>{@code R[−k] = conj(R[k])}，所以每对只算一次、两头一起写。
     */
    private void phaseOnly() {
        final int p2 = p * p;
        final double[] re = aRe, im = aIm;
        for (int i = 0; i < p2; i++) {
            final int j = rev[i];
            if (j < i) continue;                       // 每对处理一次（j == i 时两头写同一个值，安全）
            final double zr = re[i], zi = im[i];
            final double wr = re[j], wi = im[j];       // Z[−k]
            // A = ((zr+wr)/2, (zi−wi)/2)；B = ((zi+wi)/2, −(zr−wr)/2)
            final double ar = 0.5 * (zr + wr), ai = 0.5 * (zi - wi);
            final double br = 0.5 * (zi + wi), bi = -0.5 * (zr - wr);
            final double rr = ar * br + ai * bi;       // A·conj(B)
            final double ri = ai * br - ar * bi;
            // 一次除法 + 两次乘：|A·B| 只算一次（144 图块 × 2304 点，除法省下来是 4~6 ms/帧）
            final double invMod = 1.0 / (Math.sqrt((ar * ar + ai * ai) * (br * br + bi * bi)) + 1e-9);
            final double nr = rr * invMod, ni = ri * invMod;
            re[i] = nr; im[i] = ni;
            re[j] = nr; im[j] = -ni;
        }
    }
}
