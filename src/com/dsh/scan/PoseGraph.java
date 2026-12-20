package com.dsh.scan;

import java.util.Locale;

/**
 * **位姿图 + 回环检测**（任务 E 的另一半）。零外部依赖：SE(3) 指数/对数、LM 求解、
 * 相位相关、点-面 ICP 全在这个文件里。
 *
 * <h3>为什么它能修"长程漂移"，而 {@code clampCorrection} 不能</h3>
 * 夹住只是把每帧的错限制在 5 cm / 3° 以内 —— 误差照样**单向累积**，
 * 扫 104 帧就是 1~2 m 的漂移。位姿图的道理不一样：它承认"帧间约束只有一部分可信"，
 * 于是把所有约束**一起**重新平衡 —— 回环边说"第 100 帧和第 2 帧在同一处"，
 * 那整段累积起来的 130° 朝向误差就必须被**分摊**到链上的每一段去，而不是留在末尾。
 *
 * <h3>图的结构</h3>
 * <ul>
 *   <li><b>节点</b> = {@link Keyframes} 的一条关键帧，6 自由度（R, t），世界←相机；</li>
 *   <li><b>链边</b>（{@link #CHAIN}）= 相邻关键帧的相对位姿，直接取自管线自己的位姿
 *       {@code Z = T_i⁻¹T_j}。它承载"短窗内自洽"的信息：旋转可信（陀螺 + ICP 每帧都在修），
 *       平移**不可信**（平面场景沿面滑走），所以 σ 分开给：旋转 0.02 rad、平移 0.15 m；</li>
 *   <li><b>回环边</b>（{@link #LOOP}）= 自己用"灰度 + 深度"量出来的相对位姿
 *       （见 {@link #detectLoops}），旋转/平移 σ 都是 0.04。</li>
 * </ul>
 *
 * <h3>残差与雅可比（自己推的，写在这里免得下次再推）</h3>
 * 用"分解式"相对位姿残差，不用 SE(3) log —— 它对扰动是**线性**的，雅可比干净，
 * 少一次 6×6 的 Jᵣ⁻¹：
 * <pre>
 *   Z = (z_R, z_t)  测量：j 在 i 的相机系里
 *   e_R = Log( z_Rᵀ · R_iᵀ · R_j )                 （3，弧度）
 *   e_t = R_iᵀ (t_j − t_i) − z_t                    （3，米）
 *
 *   扰动：R ← R·Exp(δφ)、t ← t + R·δt（都在本体系里）
 *   ∂e_R/∂δφ_i = −z_Rᵀ                ∂e_R/∂δφ_j = z_Rᵀ R_iᵀ R_j
 *   ∂e_t/∂δφ_i = [v]×   v = R_iᵀ(t_j−t_i)          ∂e_t/∂δt_j = R_iᵀ R_j
 *   ∂e_t/∂δt_i = −I
 * </pre>
 * 这个近似（省掉 Jᵣ⁻¹）在残差大时步长方向略偏，所以配 LM + 步长夹紧，靠迭代收敛。
 *
 * <h3>性能</h3>
 * 节点 ≤ {@link Keyframes#DEFAULT_CAP}，未知量 6N ≤ 192，稠密正规方程 192² = 37k 个
 * double（0.3 MB），一次消元 192³/3 ≈ 2.4M 次乘加 —— 手机上 10 ms 量级，每次回环只跑几轮。
 */
final class PoseGraph {

    /** 边类型：相邻关键帧（管线自己的位姿）。 */
    static final byte CHAIN = 0;
    /** 边类型：回环 / 重访（自己量的相对位姿）。 */
    static final byte LOOP = 1;

    /** 节点数。 */
    int m;
    private float[][] pose;
    /** 图是否可解（有边且连通）；{@code optimize} 返回前不保证。 */
    int edges;
    private int[] ei, ej;
    private float[][] ez;
    private float[] sigRot, sigTran;
    private byte[] kind;

    PoseGraph() { this(Keyframes.DEFAULT_CAP); }

    PoseGraph(int cap) {
        final int c = Math.max(4, cap);
        pose = new float[c][];
        ei = new int[c * 4];
        ej = new int[c * 4];
        ez = new float[c * 4][];
        sigRot = new float[c * 4];
        sigTran = new float[c * 4];
        kind = new byte[c * 4];
    }

    float[] poseAt(int i) { return pose[i]; }
    int edgeCount() { return edges; }
    float[] edgeZ(int e) { return ez[e]; }
    int edgeI(int e) { return ei[e]; }
    int edgeJ(int e) { return ej[e]; }
    byte edgeKind(int e) { return kind[e]; }

    int addNode(float[] p16) {
        final int i = m++;
        pose[i] = p16.clone();
        return i;
    }

    /**
     * 加一条边。
     *
     * @param z      测量：{@code T_i⁻¹·T_j}（4×4 行优先）
     * @param sRot   旋转标准差（弧度）
     * @param sTran  平移标准差（米）
     */
    void addEdge(int i, int j, float[] z, float sRot, float sTran, byte k) {
        if (i < 0 || j < 0 || i >= m || j >= m || i == j) return;
        if (edges == ei.length) growEdges();
        final int e = edges++;
        ei[e] = i; ej[e] = j; ez[e] = z.clone();
        sigRot[e] = Math.max(1e-3f, sRot);
        sigTran[e] = Math.max(1e-3f, sTran);
        kind[e] = k;
    }

    private void growEdges() {
        final int c = ei.length * 2;
        ei = java.util.Arrays.copyOf(ei, c);
        ej = java.util.Arrays.copyOf(ej, c);
        ez = java.util.Arrays.copyOf(ez, c);
        sigRot = java.util.Arrays.copyOf(sigRot, c);
        sigTran = java.util.Arrays.copyOf(sigTran, c);
        kind = java.util.Arrays.copyOf(kind, c);
    }

    // ── 绝对旋转先验（一元边）────────────────────────────────────────────
    //
    // 为什么需要：陀螺积分出来的**绝对**旋转在这段数据上非常准 —— v9 从第 0 帧积到
    // 第 90 帧只有 **2.1°**、到末帧 3.0°（中间最大 20°，绕竖直轴），而管线自己的朝向
    // 是 **175°**。把这个当一元约束加进来，等于"姿态由 IMU 定，平移留给几何与回环"，
    // 正是方案里"IMU 与图像耦合"的那条路。
    private int priN;
    private int[] priI = new int[16];
    private float[][] priR = new float[16][];
    private float[] priS = new float[16];
    /** 加一条**绝对旋转**先验（{@code R9} 行优先 3×3，世界←相机）。 */
    void addRotationPrior(int i, float[] R9, float sigmaRad) {
        if (i < 0 || i >= m) return;
        if (priN == priI.length) {
            final int c = priI.length * 2;
            priI = java.util.Arrays.copyOf(priI, c);
            priR = java.util.Arrays.copyOf(priR, c);
            priS = java.util.Arrays.copyOf(priS, c);
        }
        priI[priN] = i;
        priR[priN] = R9.clone();
        priS[priN] = Math.max(1e-3f, sigmaRad);
        priN++;
    }

    /** 去掉所有回环边（Probe 做"优化前/加回环前"的对照用）。 */
    int dropLoops() {
        int w = 0, dropped = 0;
        for (int e = 0; e < edges; e++) {
            if (kind[e] == LOOP) { dropped++; continue; }
            ei[w] = ei[e]; ej[w] = ej[e]; ez[w] = ez[e];
            sigRot[w] = sigRot[e]; sigTran[w] = sigTran[e]; kind[w] = kind[e];
            w++;
        }
        edges = w;
        return dropped;
    }

    /** 当前总代价（加权残差平方和）。 */
    double cost() {
        double c = 0;
        final double[] r = new double[6];
        for (int e = 0; e < edges; e++) {
            residual(e, r);
            for (int k = 0; k < 3; k++) c += (r[k] / sigRot[e]) * (r[k] / sigRot[e]);
            for (int k = 3; k < 6; k++) c += (r[k] / sigTran[e]) * (r[k] / sigTran[e]);
        }
        for (int p = 0; p < priN; p++) {
            priorResidual(p, r);
            for (int k = 0; k < 3; k++) c += (r[k] / priS[p]) * (r[k] / priS[p]);
        }
        return c;
    }

    /** 一元旋转先验的残差：{@code Log(R_measᵀ·R_i)}。 */
    private void priorResidual(int p, double[] r) {
        final float[] T = pose[priI[p]];
        final float[] M = priR[p];
        final double[] D = new double[9];
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) {
                double s = 0;
                for (int k = 0; k < 3; k++) s += M[k * 3 + a] * T[k * 4 + c];
                D[a * 3 + c] = s;
            }
        }
        logRot(D, r, 0);
    }

    /**
     * **Levenberg–Marquardt**。
     *
     * @param iters 轮数（10~20 足够；每一步都重新线性化，收敛判据是步长）
     * @return 是否真的把代价降下来了
     */
    boolean optimize(int iters, boolean verbose) {
        if (m < 2 || edges == 0) return false;
        final double c0 = cost();
        final int n6 = m * 6;
        final double[] H = new double[n6 * n6];
        final double[] b = new double[n6];
        double[] delta = new double[n6];
        final double[] r = new double[6];
        final double[][] Ji = new double[6][6];
        final double[][] Jj = new double[6][6];
        double lambda = 1e-4;
        double best = c0;
        for (int it = 0; it < iters; it++) {
            java.util.Arrays.fill(H, 0.0);
            java.util.Arrays.fill(b, 0.0);
            for (int e = 0; e < edges; e++) {
                jacobian(e, r, Ji, Jj);
                final double wR2 = 1.0 / (sigRot[e] * sigRot[e]);
                final double wT2 = 1.0 / (sigTran[e] * sigTran[e]);
                // Huber：一条边整段太离谱时按 1/r 降权（防止一条错的回环把整张图拖歪）
                final double nr = Math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) / sigRot[e];
                final double nt = Math.sqrt(r[3] * r[3] + r[4] * r[4] + r[5] * r[5]) / sigTran[e];
                final double hub = Math.max(nr, nt) > HUBER ? HUBER / Math.max(nr, nt) : 1.0;
                final int bi = ei[e] * 6, bj = ej[e] * 6;
                // 四个 6×6 块：H_ii = JiᵀWJi、H_jj = JjᵀWJj、H_ij = JiᵀWJj（对称）
                for (int a = 0; a < 6; a++) {
                    for (int c = 0; c < 6; c++) {
                        double hii = 0, hjj = 0, hij = 0;
                        for (int k = 0; k < 3; k++) {
                            hii += Ji[k][a] * wR2 * Ji[k][c];
                            hjj += Jj[k][a] * wR2 * Jj[k][c];
                            hij += Ji[k][a] * wR2 * Jj[k][c];
                        }
                        for (int k = 3; k < 6; k++) {
                            hii += Ji[k][a] * wT2 * Ji[k][c];
                            hjj += Jj[k][a] * wT2 * Jj[k][c];
                            hij += Ji[k][a] * wT2 * Jj[k][c];
                        }
                        H[(bi + a) * n6 + bi + c] += hii * hub;
                        H[(bj + a) * n6 + bj + c] += hjj * hub;
                        H[(bi + a) * n6 + bj + c] += hij * hub;
                        H[(bj + a) * n6 + bi + c] += hij * hub;
                    }
                }
                for (int a = 0; a < 6; a++) {
                    double gi = 0, gj = 0;
                    for (int k = 0; k < 3; k++) {
                        gi -= Ji[k][a] * wR2 * r[k];
                        gj -= Jj[k][a] * wR2 * r[k];
                    }
                    for (int k = 3; k < 6; k++) {
                        gi -= Ji[k][a] * wT2 * r[k];
                        gj -= Jj[k][a] * wT2 * r[k];
                    }
                    b[bi + a] += gi * hub;
                    b[bj + a] += gj * hub;
                }
            }
            // 绝对旋转先验（一元边）：J = −I（见 {@link #addRotationPrior} 的推导）
            for (int p = 0; p < priN; p++) {
                priorResidual(p, r);
                final double w2 = 1.0 / (priS[p] * priS[p]);
                final double hub = Math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) / priS[p] > HUBER
                        ? HUBER / (Math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) / priS[p]) : 1.0;
                final int bi = priI[p] * 6;
                for (int a = 0; a < 3; a++) {
                    H[(bi + a) * n6 + bi + a] += w2 * hub;
                    b[bi + a] += w2 * hub * r[a];
                }
            }
            // 锚定第 0 个节点（规范自由度：整段平移/旋转不可观测）
            for (int k = 0; k < 6; k++) {
                H[k * n6 + k] += 1e6;
                b[k] = 0;
            }
            // LM 阻尼：按对角比例加
            double[] Hd = new double[n6];
            for (int k = 0; k < n6; k++) Hd[k] = Math.max(1e-9, H[k * n6 + k]);
            boolean accepted = false;
            for (int tryN = 0; tryN < 6 && !accepted; tryN++) {
                final double[] A = H.clone();
                for (int k = 0; k < n6; k++) A[k * n6 + k] += lambda * Hd[k];
                final double[] d = solveDense(A, b, n6);
                if (d == null) { lambda *= 10; continue; }
                final float[][] save = applyAndSave(d);
                final double c1 = cost();
                if (c1 < best) {
                    best = c1;
                    accepted = true;
                    lambda = Math.max(1e-7, lambda * 0.3);
                    if (verbose) {
                        System.out.printf(Locale.US, "    [LM %2d] 代价 %.3f → %.3f（λ=%.1e）%n",
                                it, c0, c1, lambda);
                    }
                    delta = d;
                } else {
                    restore(save);
                    lambda *= 10;
                }
            }
            if (!accepted) break;
            // 收敛：所有节点增量都很小
            double mx = 0;
            for (int k = 0; k < n6; k++) mx = Math.max(mx, Math.abs(delta[k]));
            if (mx < 1e-6) break;
        }
        if (verbose) {
            System.out.printf(Locale.US, "    位姿图：代价 %.2f → %.2f（%d 节点 / %d 边）%n",
                    c0, cost(), m, edges);
        }
        return best < c0;
    }

    /** Huber 门限（以 σ 为单位）：超过它的边按 1/r 降权。 */
    private static final double HUBER = 3.0;
    /** 单步夹紧（每个节点）：转角 0.35 rad、平移 0.35 m。 */
    private static final double MAX_STEP_R = 0.35, MAX_STEP_T = 0.35;

    /**
     * 算一条边的残差与雅可比。
     *
     * <p>为了不每轮 new 数组，调用方传缓冲：{@code r[6]}、{@code Ji/Jj[6][6]}
     * （前 3 行是旋转行、后 3 行是平移行，列 = [δφx δφy δφz δtx δty δtz]）。
     */
    private void jacobian(int e, double[] r, double[][] Ji, double[][] Jj) {
        final float[] Ti = pose[ei[e]], Tj = pose[ej[e]], Z = ez[e];
        // R_ij = R_iᵀ R_j
        final double[] Rij = new double[9];
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) {
                double s = 0;
                for (int k = 0; k < 3; k++) s += Ti[k * 4 + a] * Tj[k * 4 + c];
                Rij[a * 3 + c] = s;
            }
        }
        // z_Rᵀ R_ij
        final double[] Rrel = new double[9];
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) {
                double s = 0;
                for (int k = 0; k < 3; k++) s += Z[k * 4 + a] * Rij[k * 3 + c];
                Rrel[a * 3 + c] = s;
            }
        }
        // 旋转残差 = Log(Rrel)
        logRot(Rrel, r, 0);
        // 平移残差 = R_iᵀ(t_j − t_i) − z_t
        final double vx = Tj[3] - Ti[3], vy = Tj[7] - Ti[7], vz = Tj[11] - Ti[11];
        final double ux = Ti[0] * vx + Ti[4] * vy + Ti[8] * vz;
        final double uy = Ti[1] * vx + Ti[5] * vy + Ti[9] * vz;
        final double uz = Ti[2] * vx + Ti[6] * vy + Ti[10] * vz;
        r[3] = ux - Z[3];
        r[4] = uy - Z[7];
        r[5] = uz - Z[11];

        for (int a = 0; a < 6; a++) {
            for (int c = 0; c < 6; c++) { Ji[a][c] = 0; Jj[a][c] = 0; }
        }

        // ∂e_R/∂δφ_i = −z_Rᵀ ; ∂e_R/∂δφ_j = z_Rᵀ R_ij
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) {
                Ji[a][c] = -Z[c * 4 + a];        // −(z_Rᵀ)[a][c]
                Jj[a][c] = Rrel[a * 3 + c];
            }
        }
        // ∂e_t/∂δφ_i = [u]×   （u = R_iᵀ(t_j − t_i)）
        Ji[3][0] = 0;      Ji[3][1] = -uz;   Ji[3][2] = uy;
        Ji[4][0] = uz;     Ji[4][1] = 0;     Ji[4][2] = -ux;
        Ji[5][0] = -uy;    Ji[5][1] = ux;    Ji[5][2] = 0;
        // ∂e_t/∂δt_i = −I ; ∂e_t/∂δt_j = R_ij
        Ji[3][3] = -1; Ji[4][4] = -1; Ji[5][5] = -1;
        for (int a = 0; a < 3; a++) {
            for (int c = 0; c < 3; c++) Jj[3 + a][3 + c] = Rij[a * 3 + c];
        }
    }

    /** 只算残差（cost() 用）。 */
    private void residual(int e, double[] r) {
        final double[][] Ji = new double[6][6], Jj = new double[6][6];
        jacobian(e, r, Ji, Jj);
    }

    /** 把增量乘进位姿，返回原值（失败要还原）。 */
    private float[][] applyAndSave(double[] d) {
        final float[][] save = new float[m][];
        for (int i = 0; i < m; i++) save[i] = pose[i].clone();
        for (int i = 0; i < m; i++) {
            double[] xi = new double[6];
            for (int k = 0; k < 6; k++) xi[k] = d[i * 6 + k];
            // 夹紧（一个节点一次最多走 0.35 rad / 0.35 m）
            final double wr = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
            if (wr > MAX_STEP_R) { final double s = MAX_STEP_R / wr; xi[0] *= s; xi[1] *= s; xi[2] *= s; }
            final double wt = Math.sqrt(xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
            if (wt > MAX_STEP_T) { final double s = MAX_STEP_T / wt; xi[3] *= s; xi[4] *= s; xi[5] *= s; }
            pose[i] = compose(pose[i], exp6(xi));
        }
        return save;
    }

    private void restore(float[][] save) {
        for (int i = 0; i < m; i++) pose[i] = save[i];
    }

    // ═══════════════════ 回环检测 ═══════════════════

    /** 回环检测的参数（一次只改一个变量的意思：这些都能单独关/调）。 */
    static final class LoopParams {
        /** 至少隔几个关键帧才算回环（紧邻的是链边，不用再量一次）。 */
        int minGap = 2;
        /** 灰度零均值 NCC 下限（0.55：实测同视角 0.7~0.95、不同视角 0.1~0.4）。 */
        double nccMin = 0.50;
        /** 绕"世界上方向"搜索的步长（度）。 */
        int yawStepDeg = 30;
        /** 采纳的灰度代价上限（0 完美；实测正确解 0.54~0.60、错解 ≥0.65）。 */
        float maxCost = 0.62f;
        /**
         * 采纳的**相对平移**上限（米）。
         *
         * <p>这一条不是"假设回环一定原地"—— 它是**判据的一致性检查**：既然回环的定义是
         * "回到同一处"，那么测出来的相对位姿就必须是"这里"；测出 0.45 m 的那些对
         * （实测 帧18↔帧90）是**错的匹配**，不是回环。放开它位姿图会把轨迹拉成 2.4 m。
         */
        float maxRelT = 0.15f;
        /** 采纳的深度重叠率下限。 */
        float minOverlap = 0.35f;
        /** 次优/最优 的最小比值（防"180° 对称"这类歧义）。 */
        float minMargin = 1.25f;
        /** 回环边的 σ：旋转（弧度）/ 平移（米）。 */
        float sigRot = 0.04f, sigTran = 0.05f;
        /** ICP 精修的轮数（初值已经对上，不需要多）。 */
        int icpIters = 6;
        /** 只跟"最近 K 个关键帧之外"的比；0 = 不限。 */
        int maxAge = 0;
    }

    /** 检出的回环（给 Probe 打印"哪两帧"）。 */
    static final class LoopHit {
        int i, j, frameI, frameJ;
        float[] z;
        /** 灰度代价（0 完美；正确解实测 0.3~0.6）。名字沿用旧字段，含义见 {@link #measure}。 */
        float rmsMm;
        /** 深度重叠率。 */
        float inlier;
        float yawDeg;
    }

    /**
     * **回环检测：灰度找候选 → 绕上方向搜一圈 → 点-面 ICP 精修 → 三道闸**。
     *
     * <p>为什么这么绕（而不是"对每一对跑 6 自由度 ICP"）：本场景是书架/桌面，
     * 平面为主，6 自由度 ICP 的**平移沿面方向几乎不可观测**（同 {@code Stitch} 里
     * "ICP 沿平面滑走"那条注释）。但**朝向是可观测的**（墙面纹理、盒子棱角），
     * 而漂移的主项正是朝向（实测 130~180°）。所以：
     * <ol>
     *   <li>只在**世界上方向**这一维上做全局搜索（±180°，{@link LoopParams#yawStepDeg} 一格）——
     *       它正好是陀螺 + 深度 ICP 一起失手的那一维；</li>
     *   <li>每个候选再用点-面 ICP 精修 6 自由度（初值已经很近，不会滑走）；</li>
     *   <li>按 RMS 选、按"次优解是否只差一点"判歧义（平面场景里 180° 对称的错解 RMS 常常只差 1 mm）。</li>
     * </ol>
     *
     * <p>灰度先筛的理由：ICP 一轮 ≈ 2500 点 × 8 轮，24 个 yaw 候选 = 48 万点运算；
     * 关键帧 12 个 ⇒ 66 对 ⇒ 3000 万次。灰度相位相关一次只要 2 万次，能砍掉 80% 的候选。
     *
     * @param round 第几轮（第 2 轮用更严的闸；0 = 只打印不采纳）
     * @return 新加进图里的回环数
     */
    static int detectLoops(Keyframes kf, PoseGraph pg, LoopParams p, int round, boolean verbose) {
        final int n = Math.min(kf.size(), pg.m);
        lastHits.clear();
        if (n < 2) return 0;
        // 世界上方向：由第 0 个关键帧的相机 y 轴给（相机系 y 向上）
        final float[] T0 = pg.poseAt(0);
        float ux = T0[1], uy = T0[5], uz = T0[9];
        final float ul = (float) Math.sqrt(ux * ux + uy * uy + uz * uz);
        if (!(ul > 1e-6f)) return 0;
        ux /= ul; uy /= ul; uz /= ul;

        final float fk = Keyframes.focalAt(FOCAL, RES_W);
        final float cxk = Keyframes.centerAt(CX, RES_W);
        final float cyk = Keyframes.centerAt(CY, RES_W);

        final int np = Keyframes.RES * Keyframes.RES;
        final float[] T = new float[16];
        final float[] stat = new float[2];
        int cand = 0, tried = 0;

        for (int i = 0; i < n; i++) {
            for (int j = i + p.minGap; j < n; j++) {
                if (p.maxAge > 0 && j - i > p.maxAge) continue;
                // ① 灰度相似度（相位相关给位移 + 那里的 NCC）
                final double ncc = grayScore(kf.grayAt(i), kf.grayAt(j));
                if (verbose) {
                    System.out.printf(Locale.US, "    候选 帧%3d↔%3d ncc=%.2f%n",
                            kf.frameAt(i), kf.frameAt(j), ncc);
                }
                if (!(ncc >= p.nccMin)) continue;
                cand++;
                // ② 相对位姿：灰度 + 深度的**直接法**（yaw × 平移 粗搜 → ICP 精修）
                final float[] pred = relative(pg.poseAt(i), pg.poseAt(j));
                final float[] Ri = pg.poseAt(i);
                final float ax = Ri[0] * ux + Ri[4] * uy + Ri[8] * uz;
                final float ay = Ri[1] * ux + Ri[5] * uy + Ri[9] * uz;
                final float az = Ri[2] * ux + Ri[6] * uy + Ri[10] * uz;
                tried++;
                if (grayDbg) {
                    final double w4 = Math.sqrt(pred[0] * pred[0] + pred[5] * pred[5] + pred[10] * pred[10]);
                    final double th = Math.acos(Math.max(-1, Math.min(1, (w4 - 1) * 0.5)));
                    System.out.printf(Locale.US,
                            "      [pred] |t|=%.2fm rot=%.0f° fwd=(%+.2f,%+.2f,%+.2f) 中位深度 i=%.2f j=%.2f%n",
                            Math.sqrt(pred[3] * pred[3] + pred[7] * pred[7] + pred[11] * pred[11]),
                            Math.toDegrees(th), pred[2], pred[6], pred[10],
                            kf.medZAt(i), kf.medZAt(j));
                }
                final float[] res = new float[4];
                final float[] z = measure(kf.grayAt(i), kf.depthAt(i), kf.grayAt(j), kf.depthAt(j),
                        fk, cxk, cyk, pred, ax, ay, az, p, res);
                if (z == null) continue;
                // ③ 三道闸：灰度代价够低 / 深度重叠够 / 次优 yaw 不接近（防对称歧义）
                final boolean ambiguous = res[3] < p.minMargin;
                final double relT = Math.sqrt(z[3] * z[3] + z[7] * z[7] + z[11] * z[11]);
                final boolean ok = res[0] <= p.maxCost && res[1] >= p.minOverlap && !ambiguous
                        && relT <= p.maxRelT;
                if (verbose) {
                    System.out.printf(Locale.US,
                            "  回环候选 帧%3d↔%3d ncc=%.2f yaw=%+5.0f° 灰度代价=%.2f"
                                    + " 深度重叠=%.2f 次优/最优=%.2f |Δt|=%.0fmm %s%s%n",
                            kf.frameAt(i), kf.frameAt(j), ncc, res[2], res[0], res[1], res[3],
                            relT * 1000, ok ? "✓" : "✗", ambiguous ? "（歧义）" : "");
                }
                if (!ok) continue;
                final LoopHit h = new LoopHit();
                h.i = i; h.j = j; h.frameI = kf.frameAt(i); h.frameJ = kf.frameAt(j);
                h.z = z; h.rmsMm = res[0]; h.inlier = res[1]; h.yawDeg = res[2];
                lastHits.add(h);
                if (round > 0) pg.addEdge(i, j, h.z, p.sigRot, p.sigTran, LOOP);
            }
        }
        if (verbose) {
            System.out.printf(Locale.US, "  回环检测（第 %d 轮）：%d 对候选 / %d 次测量 / 采纳 %d 条%n",
                    round, cand, tried, lastHits.size());
        }
        return lastHits.size();
    }

    /**
     * **一对关键帧的相对位姿**：绕世界上方向的 yaw × 平移 粗搜（灰度 + 深度直接法）
     * → 点-面 ICP 精修。
     *
     * <h3>为什么必须先用灰度</h3>
     * 只用深度的点-面 ICP 在这里**分不出对错**：实测 24 个 yaw 候选（−180°~+180°）
     * 的 RMS 全落在 27~33 mm（正确解 27.7、偏 130° 的解 30.5），因为"沿面滑走"对深度残差
     * 不可见 —— 这正是 {@code Stitch} 里那条"ICP 沿平面滑走"注释的同一个退化。
     * 灰度里"墙上有什么"错位一眼就能看出来，所以判据必须是灰度。
     *
     * @param res 输出：[0] 灰度代价（0 好，≥2 基本是错的）、[1] 深度重叠率、[2] 赢的 yaw、
     *            [3] 次优/最优（&lt;1.25 视为歧义）
     * @return 测量出的 {@code T_i⁻¹T_j}；找不到返回 null
     */
    static float[] measure(byte[] gI, float[] dI, byte[] gJ, float[] dJ,
                           float f, float cx, float cy, float[] pred,
                           float ax, float ay, float az, LoopParams p, float[] res) {
        final float[] nI = new float[Keyframes.RES * Keyframes.RES];
        final float[] nJ = new float[Keyframes.RES * Keyframes.RES];
        normGray(gI, nI);
        normGray(gJ, nJ);
        final float[] stat = new float[2];

        // ── 姿态已知（陀螺 + 重力），搜索的是**平移** ─────────────────────────
        //
        // v9 实测：陀螺积分到末帧只有 3.0°，重力把 roll/pitch 定在 2° 内 ⇒ 姿态的不确定度
        // 只有几度。而"沿平面滑走"对深度不可见、对灰度可见 —— 所以用灰度代价在 3D 平移上
        // 搜一遍，得到的是**与 pred 无关**的相对平移（这才是回环边能纠漂的东西）。
        final float dt = 0.10f;
        final float[] offs1 = {-3, -2, -1, 0, 1, 2, 3};
        final int yawN = 5;
        final float[] yawSet = {-16f, -8f, 0f, 8f, 16f};
        final float[] yawCost = new float[yawN];
        float[] best = null;
        double bestCost = 9;
        float bestYaw = 0;
        for (int k = 0; k < yawN; k++) {
            final float[] base = rotOnly(mul(rotAxis(ax, ay, az, yawSet[k]), pred), pred);
            double bc = 9;
            float[] bt = null;
            for (float ox : offs1) {
                for (float oy : offs1) {
                    for (float oz : offs1) {
                        final float[] T = new float[16];
                        System.arraycopy(base, 0, T, 0, 16);
                        T[3] += ox * dt; T[7] += oy * dt; T[11] += oz * dt;
                        final double c = photoCost(nI, dI, nJ, dJ, f, cx, cy, T, 3, stat);
                        if (c < bc) { bc = c; bt = T; }
                    }
                }
            }
            yawCost[k] = (float) bc;
            if (bc < bestCost) { bestCost = bc; bestYaw = yawSet[k]; best = bt; }
        }
        if (best == null) return null;
        if (grayDbg) {
            final StringBuilder sb = new StringBuilder("        [yaw] ");
            for (int k = 0; k < yawN; k++) sb.append(String.format(Locale.US, "%+.0f:%.2f ", yawSet[k], yawCost[k]));
            System.out.println(sb);
        }
        res[2] = bestYaw;
        res[3] = 1f;
        res[0] = (float) bestCost;
        res[1] = stat[0];
        // 次优：至少差 24° 的另一个 yaw
        double second = 9;
        for (int k = 0; k < yawN; k++) {
            if (Math.abs(yawSet[k] - bestYaw) < 24f) continue;
            second = Math.min(second, yawCost[k]);
        }
        res[3] = (float) (second / Math.max(1e-3, bestCost));

        // ── 局部精修：yaw ±4°、平移 ±0.05 m（0.025 一格）─────────────────────
        float[] fine = best;
        double fineCost = bestCost;
        final float d2 = 0.03f;
        final float[] offs2 = {-2, -1, 0, 1, 2};
        for (int k = -2; k <= 2; k++) {
            final float[] base = rotOnly(mul(rotAxis(ax, ay, az, bestYaw + k * 4f), pred), pred);
            for (float ox : offs2) {
                for (float oy : offs2) {
                    for (float oz : offs2) {
                        final float[] T = new float[16];
                        System.arraycopy(base, 0, T, 0, 16);
                        // 精修是在粗格最优点上再挪
                        T[3] = best[3] + ox * d2;
                        T[7] = best[7] + oy * d2;
                        T[11] = best[11] + oz * d2;
                        final double c = photoCost(nI, dI, nJ, dJ, f, cx, cy, T, 2, stat);
                        if (c < fineCost) { fineCost = c; fine = T; }
                    }
                }
            }
        }
        // ICP 只做**最后的微调**（初值已经对上，不会再滑走）
        final int np = Keyframes.RES * Keyframes.RES;
        final float[] txyz = new float[np * 3], tnrm = new float[np * 3];
        final byte[] tok = new byte[np];
        final float[] sxyz = new float[np * 3], snrm = new float[np * 3];
        prepTarget(dI, f, cx, cy, txyz, tnrm, tok);
        final int scnt = Keyframes.buildCloud(dJ, f, cx, cy, sxyz, snrm);
        if (scnt > 80) {
            final float[] Ti = fine.clone();
            icp(sxyz, snrm, scnt, txyz, tnrm, tok, f, cx, cy, Ti, p.icpIters, 0.06f, stat);
            final double c2 = photoCost(nI, dI, nJ, dJ, f, cx, cy, Ti, 2, stat);
            if (c2 <= fineCost) { fine = Ti; fineCost = c2; }
        }
        res[0] = (float) fineCost;
        res[1] = stat[0];
        return fine;
    }

    /**
     * 只取 {@code A} 的旋转，平移沿用 {@code tFrom}。
     *
     * <p>为什么不直接左乘就完事：偏航误差是**姿态**错了，相机位置并没有绕着原点转一圈。
     * 左乘会把 {@code pred} 的平移也一起旋转（实测 |t|=0.32 m、中位深度 0.93 m 时
     * 600/827 个点被转到相机背后），等于在搜索空间里先把答案搬到别处去了。
     */
    private static float[] rotOnly(float[] A, float[] tFrom) {
        final float[] T = A.clone();
        T[3] = tFrom[3]; T[7] = tFrom[7]; T[11] = tFrom[11];
        return T;
    }

    /**
     * 灰度 + 深度的直接法代价：把 j 的每个像素用 {@code T} 变到 i 的相机系，投到 i 的图上比灰度。
     *
     * <p>灰度先按**逐图 z-score** 归一化（曝光/白平衡不同也能比）；残差 clip 到 4，
     * 没投进画面的像素按 1.0 计（半个最大惩罚）—— 这样"只对上 10% 的像素"不会因为
     * 分母只剩 10% 而看起来很好。
     *
     * @param stat 输出：{@code stat[0]} = 有深度且投进目标画面的比例
     * @return 平均代价；0 完美、≥2 基本是错的
     */
    static double photoCost(float[] gI, float[] dI, float[] gJ, float[] dJ,
                            float f, float cx, float cy, float[] T, int stride, float[] stat) {
        final int n = Keyframes.RES;
        double sum = 0;
        int src = 0, hit = 0;
        int rBehind = 0, rOob = 0, rNoD = 0, rDepth = 0, rPhot = 0;
        for (int v = 2; v < n - 2; v += stride) {
            for (int u = 2; u < n - 2; u += stride) {
                final int i0 = v * n + u;
                final float z = dJ[i0];
                if (!(z > Keyframes.Z_MIN)) continue;
                src++;
                final float x = (u - cx) * z / f, y = (cy - v) * z / f;
                final float qx = T[0] * x + T[1] * y + T[2] * z + T[3];
                final float qy = T[4] * x + T[5] * y + T[6] * z + T[7];
                final float qz = T[8] * x + T[9] * y + T[10] * z + T[11];
                if (!(qz > 0.25f)) { sum += 1.0; rBehind++; continue; }
                final int iu = (int) (f * qx / qz + cx + 0.5f);
                final int iv = (int) (cy - f * qy / qz + 0.5f);
                if (iu < 2 || iu >= n - 2 || iv < 2 || iv >= n - 2) { sum += 1.0; rOob++; continue; }
                final int i1 = iv * n + iu;
                final float zi = dI[i1];
                if (!(zi > Keyframes.Z_MIN)) { sum += 1.0; rNoD++; continue; }
                if (Math.abs(zi - qz) > 0.12f * zi) { sum += 1.0; rDepth++; continue; }
                final double e = gI[i1] - gJ[i0];
                if (Math.abs(e) > 3.0) { sum += 1.0; rPhot++; continue; }
                sum += Math.min(4.0, e * e);
                hit++;
            }
        }
        if (src < 40) return 9;
        stat[0] = hit / (float) src;
        if (grayDbg) {
            System.out.printf(Locale.US, "        [photo] src=%d hit=%d 背=%d 出界=%d 无深度=%d 深度差=%d 灰度差=%d cost=%.2f%n",
                    src, hit, rBehind, rOob, rNoD, rDepth, rPhot, sum / src);
        }
        return sum / src;
    }

    /** 逐图 z-score 归一化的灰度（std 归一到 1），直接法比较用。 */
    static void normGray(byte[] g, float[] out) {
        final int m = g.length;
        double mean = 0;
        for (byte b : g) mean += b & 0xff;
        mean /= m;
        double var = 0;
        for (byte b : g) { final double d = (b & 0xff) - mean; var += d * d; }
        final double sd = Math.sqrt(var / m);
        final double inv = sd > 1e-6 ? 1.0 / sd : 0;
        for (int i = 0; i < m; i++) out[i] = (float) (((g[i] & 0xff) - mean) * inv);
    }

    /** 最近一次 {@link #detectLoops} 检出的回环明细（Probe 打印"哪两帧"用）。 */
    static final java.util.List<LoopHit> lastHits = new java.util.ArrayList<>();

    static double angDiff(float a, float b) {
        double d = a - b;
        while (d > 180) d -= 360;
        while (d < -180) d += 360;
        return d;
    }

    // ── 灰度：相位相关 + NCC ──────────────────────────────────────────────

    /**
     * 两张 {@link Keyframes#RES}² 灰度的相似度：**相位相关找位移，再在那里算零均值 NCC**。
     *
     * <p>为什么不用直方图/L2：视角差几十厘米时内容会整体平移十几个像素，直接逐像素比
     * 会把"同一处"判成"不同处"；相位相关一次 FFT 就把位移吃掉，剩下才是真差异。
     *
     * <p>FFT 是照着 {@code FlowPrior.fft1/fft2} 抄的（那份是包级私有，**不许改**），
     * 两边都是 2 的幂，这里 64 正好不用裁剪。
     *
     * @return NCC，范围 −1~1；任一张全黑返回 0
     */
    static double grayScore(byte[] a, byte[] b) {
        final int n = Keyframes.RES;
        if (a == null || b == null) return 0;
        final int m2 = n * n;
        final double[] ar = new double[m2], ai = new double[m2], br = new double[m2], bi = new double[m2];
        double ma = 0, mb = 0;
        for (int i = 0; i < m2; i++) { ma += a[i] & 0xff; mb += b[i] & 0xff; }
        ma /= m2; mb /= m2;
        for (int i = 0; i < m2; i++) {
            // 🔴 加 Hann 窗：不做窗时 64×64 的边界不连续会在相关面里造出十字亮线，
            //    峰经常落在十字线上（实测把 0↔99 的位移算成 (−32,0)，NCC 掉到 0.01）。
            final int u = i % n, v = i / n;
            final double wy = 0.5 - 0.5 * Math.cos(2 * Math.PI * v / (n - 1));
            final double wx = 0.5 - 0.5 * Math.cos(2 * Math.PI * u / (n - 1));
            final double w = wx * wy;
            ar[i] = ((a[i] & 0xff) - ma) * w;
            br[i] = ((b[i] & 0xff) - mb) * w;
        }
        fft2(ar, ai, false);
        fft2(br, bi, false);
        for (int i = 0; i < m2; i++) {
            final double re = ar[i] * br[i] + ai[i] * bi[i];
            final double im = ai[i] * br[i] - ar[i] * bi[i];
            final double mod = Math.sqrt(re * re + im * im) + 1e-9;
            ar[i] = re / mod; ai[i] = im / mod;
        }
        fft2(ar, ai, true);
        int best = 0;
        for (int i = 1; i < m2; i++) if (ar[i] > ar[best]) best = i;
        int dy = best / n, dx = best % n;
        if (dx > n / 2) dx -= n;
        if (dy > n / 2) dy -= n;

        // 相位相关的符号约定各写各的（conj(A)·B 与 A·conj(B) 差一个负号），
        // 所以 (±dx, ±dy) 与"零位移"都各算一次 NCC，取最大的那个 —— 比在这里赌符号便宜。
        double bestNcc = nccAt(a, b, 0, 0);
        bestNcc = Math.max(bestNcc, nccAt(a, b, dx, dy));
        bestNcc = Math.max(bestNcc, nccAt(a, b, -dx, -dy));
        if (grayDbg) {
            System.out.printf(Locale.US, "      [gray] peak(%+d,%+d) ncc0=%.2f ncc+=%.2f ncc-=%.2f → %.2f%n",
                    dx, dy, nccAt(a, b, 0, 0), nccAt(a, b, dx, dy), nccAt(a, b, -dx, -dy), bestNcc);
        }
        return bestNcc;
    }

    /** 诊断开关（Probe 的 `--v` 会打开）：打印灰度匹配的位移与三个 NCC。 */
    static boolean grayDbg = false;

    /** 在位移 (dx,dy) 处的零均值 NCC（重叠区域）。 */
    private static double nccAt(byte[] a, byte[] b, int dx, int dy) {
        final int n = Keyframes.RES;
        final int u0 = Math.max(0, -dx), u1 = Math.min(n, n - dx);
        final int v0 = Math.max(0, -dy), v1 = Math.min(n, n - dy);
        if (u1 - u0 < n / 2 || v1 - v0 < n / 2) return -1;
        double sa = 0, sb = 0;
        int cnt = 0;
        for (int v = v0; v < v1; v++) {
            for (int u = u0; u < u1; u++) {
                sa += a[v * n + u] & 0xff;
                sb += b[(v + dy) * n + (u + dx)] & 0xff;
                cnt++;
            }
        }
        if (cnt < 1) return 0;
        sa /= cnt; sb /= cnt;
        double num = 0, da = 0, db = 0;
        for (int v = v0; v < v1; v++) {
            for (int u = u0; u < u1; u++) {
                final double x = (a[v * n + u] & 0xff) - sa;
                final double y = (b[(v + dy) * n + (u + dx)] & 0xff) - sb;
                num += x * y; da += x * x; db += y * y;
            }
        }
        final double den = Math.sqrt(da * db);
        return den > 1e-9 ? num / den : 0;
    }

    private static void fft2(double[] re, double[] im, boolean inv) {
        final int n = Keyframes.RES;
        final double[] tr = new double[n], ti = new double[n];
        for (int y = 0; y < n; y++) {
            System.arraycopy(re, y * n, tr, 0, n);
            System.arraycopy(im, y * n, ti, 0, n);
            fft1(tr, ti, inv);
            System.arraycopy(tr, 0, re, y * n, n);
            System.arraycopy(ti, 0, im, y * n, n);
        }
        for (int x = 0; x < n; x++) {
            for (int y = 0; y < n; y++) { tr[y] = re[y * n + x]; ti[y] = im[y * n + x]; }
            fft1(tr, ti, inv);
            for (int y = 0; y < n; y++) { re[y * n + x] = tr[y]; im[y * n + x] = ti[y]; }
        }
    }

    /** 与非递归原地 FFT（和 {@code FlowPrior.fft1} 同一份算法）。 */
    private static void fft1(double[] re, double[] im, boolean inv) {
        final int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                double t = re[i]; re[i] = re[j]; re[j] = t;
                t = im[i]; im[i] = im[j]; im[j] = t;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            final double ang = 2 * Math.PI / len * (inv ? 1 : -1);
            final double wr = Math.cos(ang), wi = Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                double cr = 1, ci = 0;
                for (int k = 0; k < len / 2; k++) {
                    final int p = i + k, q = p + len / 2;
                    final double xr = re[q] * cr - im[q] * ci, xi = re[q] * ci + im[q] * cr;
                    re[q] = re[p] - xr; im[q] = im[p] - xi;
                    re[p] += xr; im[p] += xi;
                    final double t = cr * wr - ci * wi;
                    ci = cr * wi + ci * wr;
                    cr = t;
                }
            }
        }
    }

    // ── 关键帧点云 / ICP ──────────────────────────────────────────────────

    private static int countValid(byte[] tok) {
        int c = 0;
        for (byte b : tok) if (b != 0) c++;
        return c;
    }

    /**
     * 目标图预处理：逐像素点 + 法向 + 有效标记（一次 ICP 用一整个旋转搜索，必须复用）。
     */
    static void prepTarget(float[] d, float f, float cx, float cy,
                           float[] xyz, float[] nrm, byte[] tok) {
        java.util.Arrays.fill(tok, (byte) 0);
        for (int v = 1; v < Keyframes.RES - 1; v++) {
            for (int u = 1; u < Keyframes.RES - 1; u++) {
                final int i = v * Keyframes.RES + u;
                final float z = d[i];
                if (!(z > Keyframes.Z_MIN)) continue;
                final float zl = d[i - 1], zr = d[i + 1];
                final float zu = d[i - Keyframes.RES], zd = d[i + Keyframes.RES];
                if (!(zl > Keyframes.Z_MIN && zr > Keyframes.Z_MIN
                        && zu > Keyframes.Z_MIN && zd > Keyframes.Z_MIN)) continue;
                final float x = (u - cx) * z / f, y = (cy - v) * z / f;
                final float dux = (u + 1 - cx) * zr / f - (u - 1 - cx) * zl / f;
                final float duy = (cy - v) * (zr - zl) / f;
                final float duz = zr - zl;
                final float dvx = (u - cx) * (zu - zd) / f;
                final float dvy = (cy - v + 1) * zu / f - (cy - v - 1) * zd / f;
                final float dvz = zu - zd;
                float nx = duy * dvz - duz * dvy;
                float ny = duz * dvx - dux * dvz;
                float nz = dux * dvy - duy * dvx;
                final float L = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
                if (!(L > 1e-9f)) continue;
                nx /= L; ny /= L; nz /= L;
                if (nx * x + ny * y + nz * z > 0f) { nx = -nx; ny = -ny; nz = -nz; }
                final int o = i * 3;
                xyz[o] = x; xyz[o + 1] = y; xyz[o + 2] = z;
                nrm[o] = nx; nrm[o + 1] = ny; nrm[o + 2] = nz;
                tok[i] = 1;
            }
        }
    }

    /**
     * 点-面 ICP：把源点云（j 的相机系）对齐到目标图（i 的相机系），就地更新 {@code T}。
     *
     * <p>和 {@code Tracker.collect} 同一套数学（投影找对应 → 残差 (p−q)·n → 解 6×6），
     * 但没有 TSDF 梯度、没有颜色闸：这里的"目标"是另一张深度图，法向来自深度邻域。
     *
     * @param stat 输出：{@code stat[0]} = rms（米），{@code stat[1]} = 内点率
     * @return rms；对应点太少返回 −1
     */
    static float icp(float[] sxyz, float[] snrm, int scnt,
                     float[] txyz, float[] tnrm, byte[] tok,
                     float f, float cx, float cy, float[] T, int iters, float gate, float[] stat) {
        final int n = Keyframes.RES;
        final double[] A = new double[36];
        final double[] b = new double[6];
        for (int it = 0; it < iters; it++) {
            java.util.Arrays.fill(A, 0.0);
            java.util.Arrays.fill(b, 0.0);
            final float g = it == 0 ? gate : Math.min(gate, 0.06f);
            final double lim2 = (double) g * g;
            int used = 0, proj = 0;
            for (int k = 0; k < scnt; k++) {
                final int o = k * 3;
                final float x = sxyz[o], y = sxyz[o + 1], z = sxyz[o + 2];
                final float px = T[0] * x + T[1] * y + T[2] * z + T[3];
                final float py = T[4] * x + T[5] * y + T[6] * z + T[7];
                final float pz = T[8] * x + T[9] * y + T[10] * z + T[11];
                if (!(pz > 0.2f)) continue;
                final int iu = (int) (f * px / pz + cx + 0.5f);
                final int iv = (int) (cy - f * py / pz + 0.5f);
                if (iu < 1 || iu >= n - 1 || iv < 1 || iv >= n - 1) continue;
                final int j = iv * n + iu;
                if (tok[j] == 0) continue;
                proj++;
                final int q = j * 3;
                final float dx = px - txyz[q], dy = py - txyz[q + 1], dz = pz - txyz[q + 2];
                final float nx = tnrm[q], ny = tnrm[q + 1], nz = tnrm[q + 2];
                final float r = dx * nx + dy * ny + dz * nz;
                if ((double) r * r > lim2) continue;
                used++;
                final float j0 = py * nz - pz * ny;
                final float j1 = pz * nx - px * nz;
                final float j2 = px * ny - py * nx;
                A[0] += j0 * j0; A[1] += j0 * j1; A[2] += j0 * j2; A[3] += j0 * nx; A[4] += j0 * ny; A[5] += j0 * nz;
                A[7] += j1 * j1; A[8] += j1 * j2; A[9] += j1 * nx; A[10] += j1 * ny; A[11] += j1 * nz;
                A[14] += j2 * j2; A[15] += j2 * nx; A[16] += j2 * ny; A[17] += j2 * nz;
                A[21] += nx * nx; A[22] += nx * ny; A[23] += nx * nz;
                A[28] += ny * ny; A[29] += ny * nz;
                A[35] += nz * nz;
                b[0] -= j0 * r; b[1] -= j1 * r; b[2] -= j2 * r;
                b[3] -= nx * r; b[4] -= ny * r; b[5] -= nz * r;
            }
            if (used < 60) return -1f;
            // 对称化 + 阻尼 + 解
            for (int r0 = 0; r0 < 6; r0++) for (int c0 = r0 + 1; c0 < 6; c0++) A[c0 * 6 + r0] = A[r0 * 6 + c0];
            for (int k = 0; k < 6; k++) A[k * 6 + k] *= 1.0001;
            final double[] xi = solveDense(A, b, 6);
            if (xi == null) return -1f;
            // 单步夹紧（0.10 m / 4°）
            final double wr = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
            if (wr > 0.0698) { final double s = 0.0698 / wr; xi[0] *= s; xi[1] *= s; xi[2] *= s; }
            final double wt = Math.sqrt(xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
            if (wt > 0.10) { final double s = 0.10 / wt; xi[3] *= s; xi[4] *= s; xi[5] *= s; }
            final float[] nt = mul(exp6(xi), T);
            System.arraycopy(nt, 0, T, 0, 16);
        }
        // 最后量一次（对齐**之后**的 rms / 内点，评分要用最终值）
        return stats(sxyz, scnt, txyz, tnrm, tok, f, cx, cy, T, 0.06f, stat);
    }

    /** 只统计：rms（米，写回返回值与 {@code stat[0]}）与内点率（{@code stat[1]}）。 */
    private static float stats(float[] sxyz, int scnt, float[] txyz, float[] tnrm, byte[] tok,
                               float f, float cx, float cy, float[] T, float gate, float[] stat) {
        final int n = Keyframes.RES;
        final double lim2 = (double) gate * gate;
        int used = 0, proj = 0;
        double sum = 0;
        for (int k = 0; k < scnt; k++) {
            final int o = k * 3;
            final float x = sxyz[o], y = sxyz[o + 1], z = sxyz[o + 2];
            final float px = T[0] * x + T[1] * y + T[2] * z + T[3];
            final float py = T[4] * x + T[5] * y + T[6] * z + T[7];
            final float pz = T[8] * x + T[9] * y + T[10] * z + T[11];
            if (!(pz > 0.2f)) continue;
            final int iu = (int) (f * px / pz + cx + 0.5f);
            final int iv = (int) (cy - f * py / pz + 0.5f);
            if (iu < 1 || iu >= n - 1 || iv < 1 || iv >= n - 1) continue;
            final int j = iv * n + iu;
            if (tok[j] == 0) continue;
            proj++;
            final int q = j * 3;
            final float r = (px - txyz[q]) * tnrm[q] + (py - txyz[q + 1]) * tnrm[q + 1]
                    + (pz - txyz[q + 2]) * tnrm[q + 2];
            if ((double) r * r > lim2) continue;
            sum += (double) r * r;
            used++;
        }
        if (used < 20) return -1f;
        final float rms = (float) Math.sqrt(sum / used);
        stat[0] = rms;
        stat[1] = proj > 0 ? used / (float) proj : 0f;
        return rms;
    }

    // ═══════════════════ SE(3) 小工具 ═══════════════════

    /** {@code xi = [ωx ωy ωz tx ty tz]} → 4×4（Rodrigues + 平移，行优先）。 */
    static float[] exp6(double[] xi) {
        final double wx = xi[0], wy = xi[1], wz = xi[2];
        final double th2 = wx * wx + wy * wy + wz * wz;
        final double a, bq;
        if (th2 < 1e-12) { a = 1.0; bq = 0.5; }
        else {
            final double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            bq = (1.0 - Math.cos(th)) / th2;
        }
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        final float[] T = new float[16];
        T[0] = (float) (1 - bq * (yy + zz));
        T[1] = (float) (-a * wz + bq * xy);
        T[2] = (float) (a * wy + bq * xz);
        T[3] = (float) xi[3];
        T[4] = (float) (a * wz + bq * xy);
        T[5] = (float) (1 - bq * (xx + zz));
        T[6] = (float) (-a * wx + bq * yz);
        T[7] = (float) xi[4];
        T[8] = (float) (-a * wy + bq * xz);
        T[9] = (float) (a * wx + bq * yz);
        T[10] = (float) (1 - bq * (xx + yy));
        T[11] = (float) xi[5];
        T[15] = 1f;
        return T;
    }

    /** 3×3 旋转（行优先）→ 旋转向量（axis·θ）。θ→0 时退化成 (R−Rᵀ)/2 的向量形式。 */
    static void logRot(double[] R, double[] out, int off) {
        final double tr = R[0] + R[4] + R[8];
        double cs = (tr - 1.0) * 0.5;
        if (cs > 1.0) cs = 1.0;
        if (cs < -1.0) cs = -1.0;
        final double th = Math.acos(cs);
        if (th < 1e-6) {
            out[off] = (R[7] - R[5]) * 0.5;
            out[off + 1] = (R[2] - R[6]) * 0.5;
            out[off + 2] = (R[3] - R[1]) * 0.5;
            return;
        }
        final double s = Math.sin(th);
        final double k = th / (2.0 * Math.max(1e-9, s));
        out[off] = (R[7] - R[5]) * k;
        out[off + 1] = (R[2] - R[6]) * k;
        out[off + 2] = (R[3] - R[1]) * k;
    }

    /** 绕单位轴 (ax,ay,az) 转 deg 度的 4×4。 */
    static float[] rotAxis(float ax, float ay, float az, float deg) {
        final double th = Math.toRadians(deg);
        final double c = Math.cos(th), s = Math.sin(th), t = 1 - c;
        final float[] T = new float[16];
        T[0] = (float) (t * ax * ax + c);
        T[1] = (float) (t * ax * ay - s * az);
        T[2] = (float) (t * ax * az + s * ay);
        T[4] = (float) (t * ax * ay + s * az);
        T[5] = (float) (t * ay * ay + c);
        T[6] = (float) (t * ay * az - s * ax);
        T[8] = (float) (t * ax * az - s * ay);
        T[9] = (float) (t * ay * az + s * ax);
        T[10] = (float) (t * az * az + c);
        T[15] = 1f;
        return T;
    }

    /** C = A·B（4×4 行优先，前 3 行 + 平移；不假设 A 是刚体好用于 P·T 复合）。 */
    static float[] mul(float[] A, float[] B) {
        final float[] C = new float[16];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 4; c++) {
                float s = 0;
                for (int k = 0; k < 4; k++) s += A[r * 4 + k] * B[k * 4 + c];
                C[r * 4 + c] = s;
            }
        }
        C[12] = 0; C[13] = 0; C[14] = 0; C[15] = 1;
        return C;
    }

    /** {@code T = A∘B}（和 {@code Tracker.composePose} 同一套：R = Ra·Rb、t = Ra·tb + ta）。 */
    static float[] compose(float[] a, float[] b) { return mul(a, b); }

    /** 相对位姿 {@code Z = A⁻¹·B}（B 在 A 的相机系里）。 */
    static float[] relative(float[] A, float[] B) {
        final float[] Z = new float[16];
        // R = Raᵀ Rb
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                float s = 0;
                for (int k = 0; k < 3; k++) s += A[k * 4 + r] * B[k * 4 + c];
                Z[r * 4 + c] = s;
            }
        }
        // t = Raᵀ (tb − ta)
        final float dx = B[3] - A[3], dy = B[7] - A[7], dz = B[11] - A[11];
        Z[3] = A[0] * dx + A[4] * dy + A[8] * dz;
        Z[7] = A[1] * dx + A[5] * dy + A[9] * dz;
        Z[11] = A[2] * dx + A[6] * dy + A[10] * dz;
        Z[15] = 1f;
        return Z;
    }

    /**
     * 两个位姿之间的插值：{@code T(a) → T(b)} 走 {@code w}（0=纯 a、1=纯 b）。
     *
     * <p>用 {@code exp(w·log(A⁻¹B))} 而不是"矩阵线性插值"：后者插出来的 R 不正交，
     * 乘进积分会把表面拉斜（位姿链 104 次会让误差翻倍，见 {@code Tracker.orthonormalize}）。
     */
    static float[] interpolate(float[] A, float[] B, float w) {
        if (!(w > 1e-4f)) return A.clone();
        if (w > 1f - 1e-4f) return B.clone();
        final float[] Z = relative(A, B);
        double[] x = new double[6];
        final double[] R = {Z[0], Z[1], Z[2], Z[4], Z[5], Z[6], Z[8], Z[9], Z[10]};
        logRot(R, x, 0);
        x[0] *= w; x[1] *= w; x[2] *= w;
        x[3] = Z[3] * w; x[4] = Z[7] * w; x[5] = Z[11] * w;
        return compose(A, exp6(x));
    }

    /** 通用稠密线性方程（高斯消元 + 部分主元）。奇异返回 null。 */
    static double[] solveDense(double[] Ain, double[] bIn, int n) {
        final double[][] m = new double[n][n + 1];
        for (int r = 0; r < n; r++) {
            for (int c = 0; c < n; c++) m[r][c] = Ain[r * n + c];
            m[r][n] = bIn[r];
        }
        for (int col = 0; col < n; col++) {
            int piv = col;
            double bestAbs = Math.abs(m[col][col]);
            for (int r = col + 1; r < n; r++) {
                final double v = Math.abs(m[r][col]);
                if (v > bestAbs) { bestAbs = v; piv = r; }
            }
            if (bestAbs < 1e-14) return null;
            if (piv != col) { final double[] t = m[col]; m[col] = m[piv]; m[piv] = t; }
            final double d = m[col][col];
            for (int c = col; c <= n; c++) m[col][c] /= d;
            for (int r = 0; r < n; r++) {
                if (r == col) continue;
                final double f = m[r][col];
                if (f == 0) continue;
                for (int c = col; c <= n; c++) m[r][c] -= f * m[col][c];
            }
        }
        final double[] x = new double[n];
        for (int i = 0; i < n; i++) x[i] = m[i][n];
        return x;
    }

    // ── 相机内参（由 Probe / Stitch 接线时写入；detectLoops 要用）────────────────
    //
    // 放在静态字段而不是构造参数：Keyframes 里存的是"深度米 + 像素网格"，
    // 而焦距/主点属于相机，不属于某一张图。Probe 里一处赋值，全流程一致。
    static float FOCAL = 287.5f, CX = 159.5f, CY = 159.5f;
    static int RES_W = 320;

    static void setIntrinsics(float f, float cx, float cy, int w) {
        FOCAL = f; CX = cx; CY = cy; RES_W = w;
    }

    // ═══════════════════ 重力锚定（roll/pitch 定死，只留 yaw）═══════════════════

    /**
     * **用重力把每一帧的 roll/pitch 拧正**（就地改位姿，yaw 不动）。
     *
     * <h3>为什么这一步是任务 E 的关键前提</h3>
     * v9 的含重力加速度计**几乎不动**：设备系重力均值 (0.064, 9.82, −0.32)，
     * 逐样本标准差 (0.17, 0.06, 0.16) m/s² ⇒ 整段 24 s 里手机的**俯仰/滚转变化 &lt; 2°**。
     * 也就是说"朝向最大偏离 175°"里，**除了 yaw 还有一大块是 roll/pitch 被算歪了**
     * （实测 kf0→kf10 的相对转角 97°，轴是混合的；只搜 yaw 时 24 个候选的灰度代价全是 1.00）。
     *
     * <p>做法：重力在相机系里的方向 {@code u} 对每一帧都必须满足 {@code R·u = up_world}
     * （up_world 取第一帧的方向，不动它）。不满足的那部分用一个**最小旋转**（绕
     * {@code u × Rᵀup}）拧回去 —— 最小旋转不引入绕竖直轴的额外扭转，
     * 所以 yaw 原样保留，交给位姿图 / 回环去解。
     *
     * <p>⚠️ 它**不能**修 yaw：绕竖直轴转时重力方向在机体系里根本不变（{@code GyroStill}
     * 的类注释里也有这一条）。所以别指望它 solo 掉 175°。
     *
     * @return 被拧正的帧数
     */
    static int anchorGravity(float[][] poses, float ucx, float ucy, float ucz) {
        final float ul = (float) Math.sqrt(ucx * ucx + ucy * ucy + ucz * ucz);
        if (!(ul > 1e-6f)) return 0;
        ucx /= ul; ucy /= ul; ucz /= ul;
        // 世界 up = 第一帧的方向（不改第一帧，省得整段地图翻个身）
        float wx = 0, wy = 0, wz = 0;
        final float[] P0 = poses[0];
        wx = P0[0] * ucx + P0[1] * ucy + P0[2] * ucz;
        wy = P0[4] * ucx + P0[5] * ucy + P0[6] * ucz;
        wz = P0[8] * ucx + P0[9] * ucy + P0[10] * ucz;
        int fixed = 0;
        for (float[] P : poses) {
            if (P == null) continue;
            // 当前 up（相机系里的 up 被转到世界的方向）
            final float vx = P[0] * ucx + P[1] * ucy + P[2] * ucz;
            final float vy = P[4] * ucx + P[5] * ucy + P[6] * ucz;
            final float vz = P[8] * ucx + P[9] * ucy + P[10] * ucz;
            // 目标：C 把 u（相机系）搬到 Rᵀ·w
            final float tx = P[0] * wx + P[4] * wy + P[8] * wz;
            final float ty = P[1] * wx + P[5] * wy + P[9] * wz;
            final float tz = P[2] * wx + P[6] * wy + P[10] * wz;
            // 轴 = u × t，角 = acos(u·t)
            float axx = ucy * tz - ucz * ty;
            float axy = ucz * tx - ucx * tz;
            float axz = ucx * ty - ucy * tx;
            final float sn = (float) Math.sqrt(axx * axx + axy * axy + axz * axz);
            final float cs = Math.max(-1f, Math.min(1f, ucx * tx + ucy * ty + ucz * tz));
            final float th = (float) Math.acos(cs);
            if (th < 1e-3f) continue;
            if (sn < 1e-6f) continue;             // 反向 180°：没有唯一的最小旋转，跳过
            final double[] xi = {axx / sn * th, axy / sn * th, axz / sn * th, 0, 0, 0};
            final float[] C = exp6(xi);
            final float[] R = mul(P, C);
            // 平移不动（绕相机中心转）
            R[3] = P[3]; R[7] = P[7]; R[11] = P[11];
            System.arraycopy(R, 0, P, 0, 16);
            fixed++;
        }
        return fixed;
    }
}
