package com.dsh.scan;

/**
 * PhotometricIcp —— 用**灰度（颜色）**对齐，求一个**小旋转**，补几何 ICP 在平面场景里修不动的朝向。
 *
 * <h3>为什么需要它</h3>
 * 纯几何 point-to-plane ICP 在"平面为主"的房间里天生欠约束：绕竖轴转 θ 和沿墙滑 d
 * 能给出**几乎同一张深度图**。手机端实测（{@code Tracker.track}）注入 5°/8°/12° 转角偏差时，
 * 解出来的 inlier 0.92~0.93、rms 22 mm，看起来完全正常，位置却沿墙滑了 135/259/404 mm
 * （这是 docs 记录的**改前**值；当前 Tracker 已被别的改动改善，见台架两列基线）。
 * 灰度不一样：墙上的画、门框、砖缝、地面纹理在"滑"和"转"下错位方式**完全不同**，
 * 灰度残差一眼就能分开这两者。
 *
 * <h3>本模块只解旋转（3 自由度），不解平移</h3>
 * 电脑端 {@code dsh-play-now/packages/visual/photometric-icp.mjs} 解的是 6 自由度
 * （颜色 + 几何联合 ICP）。这里刻意**只解 3 自由度**，原因是：
 * <ul>
 *   <li>契约就是"喂给 Tracker 右乘"的 3×3，平移由几何 ICP / IMU 负责；</li>
 *   <li>6 自由度在平面场景里会把"转一点"和"平移一点"互相抵消（正是要消灭的那种退化），
 *       解出的旋转会被平移分量污染；只解旋转时这个歧义不存在。</li>
 *   <li>纯旋转有一条很好的性质：同一个三维点绕相机中心转，落在哪条**射线**上与它的深度无关
 *       ⇒ 深度噪声（σ = 0.0025·Z²，3 m 处 22 mm）几乎不进旋转估计，只影响深度一致性门。</li>
 * </ul>
 *
 * <h3>坐标系约定（和 Tracker 完全一致）</h3>
 * 相机系：x 向右、y 向上、z 向前；前向深度 Z 就是射线参数（{@code d·fwd = 1}）。
 * 像素反投影 {@code p = ((u-cx)/f*Z, (cy-v)/f*Z, Z)}。
 *
 * <p>🔴 <b>T0 不参与形变计算</b>：grayA/depthA 是**参考帧自己的相机系**里的图，grayB/depthB 是
 * 当前帧自己的相机系里的图，要求的是二者之间的**相对旋转** R（{@code p_A = R·p_B}）。
 * 绝对位姿 T0 乘在两边会抵消。保留 T0 是为了和 Tracker 的调用约定一致（调用方一定手里有它），
 * 以及做基本的合法性检查 —— 不是漏用了。
 *
 * <p>本类零依赖（只用 {@link Math}），不持有任何静态可变状态，可多帧重复调用。
 */
final class PhotometricIcp {

    private PhotometricIcp() {
    }

    /**
     * 参数。默认值就是电脑端踩出来的 SOP（{@code dsh-play-now} 的 {@code photometric-icp.mjs}）：
     * <ul>
     *   <li>{@code depthTol=0.5}：默认 0.15 太严，3° 以外的偏差会让深度差普遍超限，只修得动 2~3°；</li>
     *   <li>{@code maxPhotErr=50}：默认 25 太严，起步偏差大时好点也被当成遮挡丢掉；</li>
     *   <li>{@code stride=4 / maxIter=12 / minUsed=300}：320² 下 6400 个采样点，够解 3 自由度。</li>
     * </ul>
     * 这些数不是拍脑袋，是电脑端 20° 偏差修到 0.09° 的那组；改之前先看台架。
     */
    static final class Opts {
        /** 像素采样步长。4 ⇒ 320² 取 80×80 = 6400 点。 */
        int stride = 4;
        /** 最多迭代轮数。单次收敛一般 5~7 轮。 */
        int maxIter = 12;
        /** 参与求解的最少采样点。少于此值直接判失败（纹理太少/遮挡太多）。 */
        int minUsed = 300;
        /** 深度一致性门（米）：参考图在该像素的深度 vs 变形后点的参考系深度。 */
        float depthTol = 0.5f;
        /** 灰度残差门限（0..255）。超过它当遮挡/误配丢掉。**不是**几何残差门限。 */
        float maxPhotErr = 50f;
        /** LM 阻尼（对角线相对增量）。平面/低纹理时防止病态方向被噪声放大。 */
        float damping = 1e-3f;
        /** 有效深度下界（米）。 */
        float minDepth = 0.3f;
        /** 有效深度上界（米）。和 Tracker 一致，单目深度有效带 8 m，这里给宽一点。 */
        float maxDepth = 16f;
        /** 单轮最大转角（度）。0 = 不限（默认）；设成 90 只挡"翻到 180°"这类明显跑飞。 */
        float maxStepDeg = 0f;
        /**
         * 允许的最大总修正角（度）。超过就返回 null。
         *
         * <p>为什么要有：单次光度 ICP 的收敛域只有 2~3°（电脑端实测），解出 60° 一定是
         * 掉进了别的局部极小（重复纹理/反向相似）。与其把一个"看起来很自信"的 60° 交给
         * Tracker，不如说"这个起点修不动"，让调用方换一个多起点。
         */
        float maxCorrDeg = 30f;
        /** 打印每轮 rms/内点（台架用）。 */
        boolean verbose = false;
    }

    /** 一次求解的完整结果。{@link #align} 只返回 {@link #rot}，台架要多起点选解时用这个。 */
    static final class Result {
        /** 3×3 行优先，相机系右乘增量（B → A）。 */
        final float[] rot;
        /** 参与求解的采样点数。 */
        final int used;
        /** 最后一轮的灰度 RMS（0..255）。 */
        final float rms;
        /** 解出的转角（度）。调用方按"单起点只该修 2~3°"来判是否需要多起点。 */
        final float corrDeg;
        /** 产生最佳解时的轮次（1 起）。不是总迭代次数。 */
        final int iters;
        /** 内点比例：通过全部门限的采样点 / 投影进画面的采样点。 */
        final float inlier;

        Result(float[] rot, int used, float rms, float corrDeg, int iters, float inlier) {
            this.rot = rot;
            this.used = used;
            this.rms = rms;
            this.corrDeg = corrDeg;
            this.iters = iters;
            this.inlier = inlier;
        }
    }

    /**
     * 用灰度对齐求一个小旋转（相机系，右乘）。
     *
     * @param grayA  参考帧（地图预测）灰度 0..255，长度 w·h；负值 = 无效
     * @param depthA 参考帧前向深度（米，&lt;=0 无效）
     * @param grayB  当前帧灰度
     * @param depthB 当前帧前向深度
     * @param w,h    分辨率
     * @param f,cx,cy 内参（像素）
     * @param T0     A→B 的当前估计（世界←相机，4×4 行优先）。只做合法性检查，不进入形变（见类注释）
     * @param o      参数；null 用默认值
     * @return 3×3 增量旋转（行优先，9 个 float），喂给 Tracker 右乘；无法求解返回 null
     */
    static float[] align(float[] grayA, float[] depthA, float[] grayB, float[] depthB,
                         int w, int h, float f, float cx, float cy, float[] T0, Opts o) {
        Result r = alignEx(grayA, depthA, grayB, depthB, w, h, f, cx, cy, T0, o);
        return r == null ? null : r.rot;
    }

    /**
     * 同 {@link #align}，但返回 used/rms/corrDeg —— 多起点要按 rms 选解时用这个。
     *
     * <p>🔴 选解标准必须是 **rms**（或本方法的 {@code corrDeg} 门 + rms），**不能按内点数**：
     * 电脑端实测反向/转 180° 的解内点数也很高（图像近似自相似），按内点数会选到转飞的解。
     */
    static Result alignEx(float[] grayA, float[] depthA, float[] grayB, float[] depthB,
                          int w, int h, float f, float cx, float cy, float[] T0, Opts o) {
        if (o == null) o = new Opts();          // 不在共享静态里缓存参数，保证可重入
        if (T0 == null || T0.length < 16) return null;
        if (grayA == null || depthA == null || grayB == null || depthB == null) return null;
        if (w < 16 || h < 16 || !(f > 0f)) return null;
        final int np = w * h;
        if (grayA.length < np || depthA.length < np || grayB.length < np || depthB.length < np) return null;

        final int stride = Math.max(1, o.stride);
        // 边缘留 2 像素：梯度用 ±1 的双线性采样，再留 1 像素给双线性的右/下邻居。
        if (w <= 2 * stride + 4 || h <= 2 * stride + 4) return null;

        final double lam = Math.max(0.0, o.damping);

        // R 行优先，累积"B 相机系 → A 相机系"。从单位阵出发（调用方给的是"已经对齐到 T0"的两帧）。
        double[] R = new double[]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        double[] bestR = R.clone();
        double bestRms = Double.POSITIVE_INFINITY;
        int bestUsed = 0, bestIt = 0;
        double bestInlier = 0;

        final int maxIter = Math.max(1, o.maxIter);

        for (int it = 0; it < maxIter; it++) {
            final double[] H = new double[9];
            final double[] b = new double[3];
            int used = 0, projected = 0;
            double s2 = 0;

            for (int v = stride; v < h - stride; v += stride) {
                final int row = v * w;
                final double yc = (cy - v) / (double) f;

                for (int u = stride; u < w - stride; u += stride) {
                    final int iB = row + u;
                    final float Zb = depthB[iB];
                    // NaN 在 !(…>…) 这里出局；0/负值也出局。
                    if (!(Zb > o.minDepth) || Zb > o.maxDepth) continue;
                    final float ic = grayB[iB];
                    if (!(ic >= 0f)) continue;

                    // 当前帧相机系点。前向深度 Zb 就是射线参数（d·fwd=1）。
                    final double xb = (u - cx) / (double) f * Zb;
                    final double yb = yc * Zb;
                    final double zb = Zb;

                    // 变形到参考帧相机系：p_A = R · p_B（纯旋转）。
                    final double xa = R[0] * xb + R[1] * yb + R[2] * zb;
                    final double ya = R[3] * xb + R[4] * yb + R[5] * zb;
                    final double za = R[6] * xb + R[7] * yb + R[8] * zb;
                    if (!(za > o.minDepth)) continue;        // 跑到相机背后

                    final double invz = 1.0 / za;
                    final double uA = cx + f * xa * invz;
                    final double vA = cy - f * ya * invz;
                    // [2, w-3]：保证 uA±1 / vA±1 的双线性采样都在图内。
                    if (!(uA >= 2.0) || !(vA >= 2.0) || !(uA <= w - 3.0) || !(vA <= h - 3.0)) continue;
                    projected++;

                    /*
                     * 🔴 深度一致性门：比的是"参考图在投影像素上的深度 Za" vs
                     * "当前点变形到参考系后的深度 za"，**不是** depthA(u,v) 对 depthB(u,v)。
                     * 后者是两张不同视角的图在同一像素比深度，本来就不是同一个三维点，
                     * 在斜面上必然差一大截 —— 那样写会把好点全筛掉（或把遮挡放进来）。
                     */
                    final int iA = (int) (vA + 0.5) * w + (int) (uA + 0.5);
                    final double Za = depthA[iA];
                    if (!(Za > o.minDepth)) continue;
                    if (Math.abs(Za - za) > o.depthTol) continue;

                    // 参考图灰度用双线性（PCA 级精度靠它，最近邻会把残差量化成台阶）。
                    final double ir = sample(grayA, w, h, uA, vA);
                    if (ir < 0) continue;                    // 出界

                    // r = I_B(固定像素) - I_A(投影像素)。当前帧像素是"已知量"，参考图是"被采样量"。
                    final double r = ic - ir;
                    // 灰度差门限：遮挡/误配/反光在这里出局。**不是**几何残差门限。
                    if (Math.abs(r) > o.maxPhotErr) continue;

                    /*
                     * 灰度梯度：中心差分 + 双线性采样，直接在参考图上求，**不是**对整幅图做有限差分。
                     * 沿 u/v 各取 ±1 像素，任何一侧出界就丢点（否则边界上的偏导是单边的，会把解往边上拽）。
                     */
                    final double gx1 = sample(grayA, w, h, uA + 1.0, vA);
                    final double gx0 = sample(grayA, w, h, uA - 1.0, vA);
                    final double gy1 = sample(grayA, w, h, uA, vA + 1.0);
                    final double gy0 = sample(grayA, w, h, uA, vA - 1.0);
                    if (gx1 < 0 || gx0 < 0 || gy1 < 0 || gy0 < 0) continue;
                    final double gx = 0.5 * (gx1 - gx0);
                    final double gy = 0.5 * (gy1 - gy0);

                    /*
                     * 投影雅可比（对参考系点 p_A）：
                     *   ∂u/∂p = [ f/z, 0, -f·x/z² ]
                     *   ∂v/∂p = [ 0, -f/z,  f·y/z² ]
                     * 于是 q = ∂I_A/∂p_A = gx·Ju + gy·Jv。
                     */
                    final double iz2 = invz * invz;
                    final double Jux = f * invz;
                    final double Juz = -f * xa * iz2;
                    final double Jvy = -f * invz;
                    final double Jvz = f * ya * iz2;

                    final double qx = gx * Jux;
                    final double qy = gy * Jvy;
                    final double qz = gx * Juz + gy * Jvz;

                    /*
                     * 旋转扰动 R' = exp(ω)·R ⇒ δp_A = ω × p_A。
                     * δI_A = q·δp_A = ω·(p_A × q)；r = I_B − I_A ⇒ ∂r/∂ω = −(p_A × q)。
                     * （电脑端踩过两次：写成 P×q 而不是 p_A×q、以及忘掉减 t 的那一次，
                     *   症状都是"平移收敛、旋转不收敛"或"旋转方向系统性偏"。这里 p_A 已经是
                     *   参考系里、含平移的量，形式最简单，不会踩那个坑。）
                     */
                    final double j0 = -(ya * qz - za * qy);
                    final double j1 = -(za * qx - xa * qz);
                    final double j2 = -(xa * qy - ya * qx);

                    H[0] += j0 * j0; H[1] += j0 * j1; H[2] += j0 * j2;
                    H[4] += j1 * j1; H[5] += j1 * j2;
                    H[8] += j2 * j2;
                    b[0] -= j0 * r; b[1] -= j1 * r; b[2] -= j2 * r;

                    used++;
                    s2 += r * r;
                }
            }

            // 对称化（只累加了上三角/对角）
            H[3] = H[1];
            H[6] = H[2];
            H[7] = H[5];

            if (used < o.minUsed) {
                if (o.verbose) {
                    System.out.printf("    [photo] it=%d used=%d < %d，放弃%n", it, used, o.minUsed);
                }
                break;
            }

            final double rms = Math.sqrt(s2 / used);
            final double inlier = projected > 0 ? used / (double) projected : 0.0;
            if (o.verbose) {
                System.out.printf("    [photo] it=%d used=%d rms=%.2f inl=%.2f%n", it, used, rms, inlier);
            }

            /*
             * 🔴 先解、后记账。顺序很重要：
             * "H 奇异"意味着**这张图里没有可用的灰度梯度**（纯白墙、过曝、全黑）。
             * 这时即使 rms 恰好是 0（两张纯白图当然一样），也不能说"已经对齐了" ——
             * 那是把"没有信息"错当成"解对了"。所以第一轮就奇异 ⇒ 直接返回 null，
             * 让调用方知道这个起点无解，而不是把 identity 当成果。
             * （台架的纯白墙用例就是靠这一条从"假成功"变成 null 的。）
             */
            final double[] Hd = H.clone();
            if (lam > 0) {
                // LM 阻尼：平面/低纹理方向上 H 近乎奇异，不加阻尼会被噪声放大成很大的转角。
                Hd[0] *= 1.0 + lam;
                Hd[4] *= 1.0 + lam;
                Hd[8] *= 1.0 + lam;
            }
            final double[] xi = solve3(Hd, b);
            if (xi == null) {
                if (o.verbose) System.out.printf("    [photo] it=%d H 奇异（无灰度信息）%n", it);
                // 第一轮就奇异 ⇒ 这张图给不出任何朝向约束，identity 不能冒充"解对了"。
                if (it == 0) return null;
                // 后面才奇异：当前 R 可能还是这一路里最好的，记完再走。
                if (rms < bestRms) {
                    bestRms = rms; bestUsed = used; bestIt = it; bestInlier = inlier;
                    System.arraycopy(R, 0, bestR, 0, 9);
                }
                break;
            }

            if (rms < bestRms) {
                bestRms = rms;
                bestUsed = used;
                bestIt = it;
                bestInlier = inlier;
                System.arraycopy(R, 0, bestR, 0, 9);   // 记的是"产生这轮 rms 的 R"，即更新前的 R
            } else if (it > 0) {
                /*
                 * 这一轮比上一轮更差 ⇒ 已经越过极小值（或者更新把点推出了门限）。
                 * 保留上一轮的解，别把发散的最后一轮交出去。
                 * it==0 时不适用：第一轮没有"上一轮"可比。
                 */
                if (o.verbose) System.out.printf("    [photo] it=%d rms %.2f 变差（best %.2f），停%n", it, rms, bestRms);
                break;
            }

            double wn = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
            if (o.maxStepDeg > 0f) {
                final double lim = Math.toRadians(o.maxStepDeg);
                if (wn > lim) {
                    final double k = lim / wn;
                    xi[0] *= k; xi[1] *= k; xi[2] *= k;
                    wn = lim;
                }
            }
            // 增量小于 ~1e-7 rad（≈0.000006°）就没有继续迭代的意义了。
            if (wn < 1e-7) {
                if (o.verbose) System.out.printf("    [photo] it=%d 收敛 wn=%.2e%n", it, wn);
                break;
            }

            // R ← exp(ω)·R（左乘扰动，和雅可比推导一致；右乘会得到系统性偏移）
            final double[] E = rodrigues(xi[0], xi[1], xi[2]);
            R = mul3(E, R);
        }

        if (bestUsed < o.minUsed) return null;

        orthonormalize(bestR);

        final float corrDeg = (float) Math.toDegrees(axisAngle(bestR));
        if (o.maxCorrDeg > 0f && corrDeg > o.maxCorrDeg) {
            if (o.verbose) System.out.printf("    [photo] 修正角 %.1f° > %.0f°，判为跑飞%n", corrDeg, o.maxCorrDeg);
            return null;
        }

        final float[] rot = new float[9];
        for (int k = 0; k < 9; k++) rot[k] = (float) bestR[k];
        return new Result(rot, bestUsed, (float) bestRms, corrDeg, bestIt + 1, (float) bestInlier);
    }

    // ─────────────────────────── 采样与线性代数 ───────────────────────────

    /**
     * 双线性采样灰度；出界返回 −1。
     *
     * <p>为什么双线性：最近邻会让残差随亚像素位移跳变，高斯-牛顿的梯度就变成"台阶"，
     * 收敛到 ±0.5 px 就停住（约 0.3° @ f=256）。双线性把这一步平滑掉。
     */
    private static double sample(float[] g, int w, int h, double u, double v) {
        if (!(u >= 1.0) || !(v >= 1.0) || !(u <= w - 2.0) || !(v <= h - 2.0)) return -1.0;
        final int x0 = (int) Math.floor(u);
        final int y0 = (int) Math.floor(v);
        // floor 之后 x0 ∈ [1, w-3]，x0+1 ≤ w-2，索引安全（上面的范围已经把两头留够）。
        final double ax = u - x0, ay = v - y0;
        final int i = y0 * w + x0;
        final double top = g[i] * (1.0 - ax) + g[i + 1] * ax;
        final double bot = g[i + w] * (1.0 - ax) + g[i + w + 1] * ax;
        return top * (1.0 - ay) + bot * ay;
    }

    /** 3×3 对称正定方程：高斯消元 + 部分主元。奇异返回 null。 */
    private static double[] solve3(double[] A, double[] b) {
        final double[][] m = new double[3][4];
        double scale = 0.0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) m[r][c] = A[r * 3 + c];
            m[r][3] = b[r];
            final double d = Math.abs(A[r * 3 + r]);
            if (d > scale) scale = d;
        }
        /*
         * 相对门限：白墙（所有梯度为 0）时 H 全 0，必须返回 null 而不是硬解出一个 0=0 的任意解。
         * 用相对值而不是绝对值，是因为 H 的量纲随灰度梯度×像素数变化，绝对值没有意义。
         */
        final double eps = 1e-12 * Math.max(1.0, scale);

        for (int col = 0; col < 3; col++) {
            int piv = col;
            for (int r = col + 1; r < 3; r++) {
                if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
            }
            if (Math.abs(m[piv][col]) < eps) return null;
            final double[] tmp = m[col]; m[col] = m[piv]; m[piv] = tmp;

            final double d = m[col][col];
            for (int c = col; c < 4; c++) m[col][c] /= d;
            for (int r = 0; r < 3; r++) {
                if (r == col) continue;
                final double f = m[r][col];
                if (f == 0.0) continue;
                for (int c = col; c < 4; c++) m[r][c] -= f * m[col][c];
            }
        }
        return new double[]{m[0][3], m[1][3], m[2][3]};
    }

    /** Rodrigues：ω → 3×3（行优先）。小角度用 a=sinθ/θ、b=(1−cosθ)/θ² 的精确形式。 */
    private static double[] rodrigues(double wx, double wy, double wz) {
        final double th2 = wx * wx + wy * wy + wz * wz;
        final double a, b;
        if (th2 < 1e-20) {
            a = 1.0;
            b = 0.5;
        } else {
            final double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            b = (1.0 - Math.cos(th)) / th2;
        }
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        return new double[]{
                1 - b * (yy + zz), -a * wz + b * xy, a * wy + b * xz,
                a * wz + b * xy, 1 - b * (xx + zz), -a * wx + b * yz,
                -a * wy + b * xz, a * wx + b * yz, 1 - b * (xx + yy)
        };
    }

    /** 3×3 行优先相乘：C = A·B。 */
    private static double[] mul3(double[] A, double[] B) {
        final double[] C = new double[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                C[r * 3 + c] = A[r * 3] * B[c]
                        + A[r * 3 + 1] * B[3 + c]
                        + A[r * 3 + 2] * B[6 + c];
            }
        }
        return C;
    }

    /**
     * Gram–Schmidt 正交归一化（保持右手系）。
     *
     * <p>为什么必须做：R 是链式累乘的（每轮 exp·R），浮点误差会让 RᵀR 慢慢偏离 I。
     * 交回 Tracker 后再和 T0 复合、再累乘，误差会放大。归一化一次成本可以忽略。
     * 第三列用前两列叉积重建，顺带保证 det=+1（不会因为噪声变成镜像）。
     */
    private static void orthonormalize(double[] R) {
        double c0x = R[0], c0y = R[3], c0z = R[6];
        double L = Math.sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
        if (!(L > 1e-12)) L = 1.0;
        c0x /= L; c0y /= L; c0z /= L;

        double c1x = R[1], c1y = R[4], c1z = R[7];
        final double d01 = c1x * c0x + c1y * c0y + c1z * c0z;
        c1x -= d01 * c0x; c1y -= d01 * c0y; c1z -= d01 * c0z;
        L = Math.sqrt(c1x * c1x + c1y * c1y + c1z * c1z);
        if (!(L > 1e-12)) L = 1.0;
        c1x /= L; c1y /= L; c1z /= L;

        // c2 = c0 × c1（右手系）
        final double c2x = c0y * c1z - c0z * c1y;
        final double c2y = c0z * c1x - c0x * c1z;
        final double c2z = c0x * c1y - c0y * c1x;

        R[0] = c0x; R[3] = c0y; R[6] = c0z;
        R[1] = c1x; R[4] = c1y; R[7] = c1z;
        R[2] = c2x; R[5] = c2y; R[8] = c2z;
    }

    /** 旋转角（弧度）：acos((tr−1)/2)，夹紧到 [−1,1]。 */
    private static double axisAngle(double[] R) {
        final double tr = R[0] + R[4] + R[8];
        double c = (tr - 1.0) * 0.5;
        if (c > 1.0) c = 1.0;
        if (c < -1.0) c = -1.0;
        return Math.acos(c);
    }
}
