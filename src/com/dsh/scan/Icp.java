package com.dsh.scan;

/**
 * ICP（Iterative Closest Point）—— 把**相邻两帧**的点云对上，算出"相机从上一帧到这帧动了多少"。
 *
 * ## 说人话
 * 你手里有两张点云，一张是上一帧的、一张是这帧的。人眼看它们"往左挪了一点、还转了点头"，
 * ICP 就是把这句话算成一个 4×4 的变换矩阵：把这帧的点搬到上一帧的坐标系里，让两边重叠得最好。
 *
 * ## 为什么用 point-to-plane
 * 老的 point-to-point（点到点）在平面上会滑：地面上的点可以沿着地面随便滑，残差几乎不变，
 * 收敛很慢还容易滑到错的位置。point-to-plane 比的是"点到对面那张**面**的距离"（残差 = 法线方向上的投影），
 * 平面上沿面滑动残差恒为 0，算法自动不往那个方向走。实测同样的迭代次数，收敛位置准得多。
 *
 * ## 找对应点：用**投影**，不用最近邻搜索
 * 最近邻要 KD-tree（每帧 10 万点建树 + 查询，几十毫秒，手机上太贵）。
 * 这里用 KinectFusion 那套：把当前帧的点按当前估计变换后**投影到上一帧的像平面**，
 * 落在同一个像素上就当是同一个点。前提是两帧位姿差不太大 —— 7~8 帧/秒、手拿着走，够。
 *
 * ## 解什么
 * 未知量是一个 6 维小量 ξ = (ωx,ωy,ωz, tx,ty,tz)（旋转 + 平移）。每次迭代：
 *     残差 r = (p - q)·n，雅可比 J = [ (p×n)ᵀ , nᵀ ]
 *     最小化 Σ (J·ξ + r)²  ⇒  正规方程 (JᵀJ) ξ = -Jᵀr
 * 累加成 6×6 的 A 和 6×1 的 b，解一次线性方程，更新变换，再来一轮。
 */
final class Icp {

    /** 迭代次数。实测 5 次足够，再多只涨耗时。 */
    static final int ITERS = 5;
    /** 对应点残差门限（米）。超过就当遮挡/误差，扔掉。 */
    private static final float MAX_RESIDUAL = 0.12f;
    /** 采样步长：每 4 个像素取 1 个（320² → 6400 点）。够解 6 自由度，还快。 */
    private static final int STRIDE = 4;
    /**
     * 单帧位移闸门。7~8 帧/秒，正常走一步远小于这个数；超过它基本是 ICP 跑飞了
     * （旋转对称的柱面会让解沿着柱面"滑"，离线实测能算出 40 cm/30° 的错解）。
     * 宁可丢这一帧，也不能把错位姿插进地图 —— 位姿是累积的，一帧插歪后面全歪。
     */
    private static final float MAX_T = 0.12f;
    private static final float MAX_DEG = 12f;
    private static final float MIN_INLIER = 0.5f;

    float residual;    // 最后一次迭代的 RMS 残差（米）
    float inlier;      // 内点比例 0~1

    /**
     * @param prev 上一帧（目标）
     * @param cur  这一帧（源）
     * @param T    [in/out] 4×4（行优先），语义是"cur 相机系 → prev 相机系"。会被更新。
     * @return 是否成功（对应点太少就返回 false，调用方应当放弃这一帧）
     */
    boolean align(Frame prev, Frame cur, float[] T) {
        final int n = cur.n;
        final int step = STRIDE;
        float[] dT = new float[16];

        for (int it = 0; it < ITERS; it++) {
            double[] A = new double[36];
            double[] b = new double[6];
            int used = 0;

            for (int v = 1; v < n - 1; v += step) {
                int row = v * n;
                for (int u = 1; u < n - 1; u += step) {
                    int i = row + u;
                    float zz = cur.vz[i];
                    if (!(zz > 0)) continue;

                    // 当前点 → 上一帧坐标系
                    float x = cur.vx[i], y = cur.vy[i], z = zz;
                    float qx = T[0] * x + T[1] * y + T[2] * z + T[3];
                    float qy = T[4] * x + T[5] * y + T[6] * z + T[7];
                    float qz = T[8] * x + T[9] * y + T[10] * z + T[11];
                    if (qz < 0.15f) continue;

                    // 投到上一帧的像平面
                    float px = cur.f * qx / qz + cur.cx;
                    float py = cur.cy - cur.f * qy / qz;
                    int iu = (int) (px + 0.5f), iv = (int) (py + 0.5f);
                    if (iu < 1 || iu >= n - 1 || iv < 1 || iv >= n - 1) continue;
                    int j = iv * n + iu;
                    if (!(prev.vz[j] > 0)) continue;

                    // point-to-plane 残差
                    float dx = qx - prev.vx[j];
                    float dy = qy - prev.vy[j];
                    float dz = qz - prev.vz[j];
                    float nx2 = prev.nx[j], ny2 = prev.ny[j], nz2 = prev.nz[j];
                    float r = dx * nx2 + dy * ny2 + dz * nz2;
                    if (r > MAX_RESIDUAL || r < -MAX_RESIDUAL) continue;

                    // 雅可比：旋转部分 = q × n，平移部分 = n
                    float j0 = qy * nz2 - qz * ny2;
                    float j1 = qz * nx2 - qx * nz2;
                    float j2 = qx * ny2 - qy * nx2;
                    float j3 = nx2, j4 = ny2, j5 = nz2;

                    A[0] += j0 * j0; A[1] += j0 * j1; A[2] += j0 * j2; A[3] += j0 * j3; A[4] += j0 * j4; A[5] += j0 * j5;
                    A[7] += j1 * j1; A[8] += j1 * j2; A[9] += j1 * j3; A[10] += j1 * j4; A[11] += j1 * j5;
                    A[14] += j2 * j2; A[15] += j2 * j3; A[16] += j2 * j4; A[17] += j2 * j5;
                    A[21] += j3 * j3; A[22] += j3 * j4; A[23] += j3 * j5;
                    A[28] += j4 * j4; A[29] += j4 * j5;
                    A[35] += j5 * j5;

                    b[0] -= j0 * r; b[1] -= j1 * r; b[2] -= j2 * r;
                    b[3] -= j3 * r; b[4] -= j4 * r; b[5] -= j5 * r;
                    used++;
                }
            }

            if (used < 200) return false;
            // 对称矩阵：把上三角镜像下来
            for (int r0 = 0; r0 < 6; r0++) {
                for (int c0 = r0 + 1; c0 < 6; c0++) A[c0 * 6 + r0] = A[r0 * 6 + c0];
            }

            double lastRes = rms(prev, cur, T);

            // 阻尼：对角线加一点，矩阵病态时别炸
            double lambda = 1e-4;
            for (int k = 0; k < 6; k++) A[k * 6 + k] *= (1.0 + lambda);
            double[] xi = solve6(A, b);
            if (xi == null) return false;

            // ΔT = exp(ξ)
            exp(xi, dT);
            float[] nt = mul(dT, T);
            System.arraycopy(nt, 0, T, 0, 16);

            if (lastRes < 2e-4f) break;      // 0.2 mm 以下就不迭代了
        }

        residual = rms(prev, cur, T);
        inlier = inlierRatio(prev, cur, T);

        // 闸门：位移/转角/内点，任一越界就当这次没配上
        float dt = (float) Math.sqrt(T[3] * T[3] + T[7] * T[7] + T[11] * T[11]);
        float tr = T[0] + T[5] + T[10];
        float deg = (float) Math.toDegrees(Math.acos(Math.max(-1f, Math.min(1f, (tr - 1) * 0.5f))));
        return dt <= MAX_T && deg <= MAX_DEG && inlier >= MIN_INLIER;
    }

    /** RMS 点到面残差（米）。 */
    private float rms(Frame prev, Frame cur, float[] T) {
        final int n = cur.n;
        double sum = 0;
        int used = 0;
        for (int v = 1; v < n - 1; v += STRIDE) {
            int row = v * n;
            for (int u = 1; u < n - 1; u += STRIDE) {
                int i = row + u;
                if (!(cur.vz[i] > 0)) continue;
                float x = cur.vx[i], y = cur.vy[i], z = cur.vz[i];
                float qx = T[0] * x + T[1] * y + T[2] * z + T[3];
                float qy = T[4] * x + T[5] * y + T[6] * z + T[7];
                float qz = T[8] * x + T[9] * y + T[10] * z + T[11];
                if (qz < 0.15f) continue;
                int iu = (int) (cur.f * qx / qz + cur.cx + 0.5f);
                int iv = (int) (cur.cy - cur.f * qy / qz + 0.5f);
                if (iu < 0 || iu >= n || iv < 0 || iv >= n) continue;
                int j = iv * n + iu;
                if (!(prev.vz[j] > 0)) continue;
                float r = (qx - prev.vx[j]) * prev.nx[j]
                        + (qy - prev.vy[j]) * prev.ny[j]
                        + (qz - prev.vz[j]) * prev.nz[j];
                if (Math.abs(r) > MAX_RESIDUAL) continue;
                sum += r * r;
                used++;
            }
        }
        return used == 0 ? 9f : (float) Math.sqrt(sum / used);
    }

    private float inlierRatio(Frame prev, Frame cur, float[] T) {
        final int n = cur.n;
        int valid = 0, hit = 0;
        for (int v = 1; v < n - 1; v += STRIDE) {
            int row = v * n;
            for (int u = 1; u < n - 1; u += STRIDE) {
                int i = row + u;
                if (!(cur.vz[i] > 0)) continue;
                valid++;
                float x = cur.vx[i], y = cur.vy[i], z = cur.vz[i];
                float qx = T[0] * x + T[1] * y + T[2] * z + T[3];
                float qy = T[4] * x + T[5] * y + T[6] * z + T[7];
                float qz = T[8] * x + T[9] * y + T[10] * z + T[11];
                if (qz < 0.15f) continue;
                int iu = (int) (cur.f * qx / qz + cur.cx + 0.5f);
                int iv = (int) (cur.cy - cur.f * qy / qz + 0.5f);
                if (iu < 0 || iu >= n || iv < 0 || iv >= n) continue;
                int j = iv * n + iu;
                if (!(prev.vz[j] > 0)) continue;
                float r = (qx - prev.vx[j]) * prev.nx[j]
                        + (qy - prev.vy[j]) * prev.ny[j]
                        + (qz - prev.vz[j]) * prev.nz[j];
                if (Math.abs(r) <= MAX_RESIDUAL) hit++;
            }
        }
        return valid == 0 ? 0f : hit / (float) valid;
    }

    // ───────────────────── 4×4 与 6×6 的小工具 ─────────────────────

    /** 行优先 4×4 相乘：C = A·B。 */
    static float[] mul(float[] A, float[] B) {
        float[] C = new float[16];
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                float s = 0;
                for (int k = 0; k < 4; k++) s += A[r * 4 + k] * B[k * 4 + c];
                C[r * 4 + c] = s;
            }
        }
        return C;
    }

    static float[] identity() {
        return new float[] { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
    }

    /** ξ=(ω,t) → ΔT。小角度用 R ≈ I + [ω]× + ω ωᵀ/2（二阶就够，迭代几轮会自我修正）。 */
    private static void exp(double[] xi, float[] out) {
        double wx = xi[0], wy = xi[1], wz = xi[2];
        double tx = xi[3], ty = xi[4], tz = xi[5];
        double th2 = wx * wx + wy * wy + wz * wz;
        double a, b;
        if (th2 < 1e-12) { a = 1; b = 0.5; }
        else {
            double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            b = (1 - Math.cos(th)) / th2;
        }
        double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        double xy = wx * wy, xz = wx * wz, yz = wy * wz;
        // R = I + a[ω]× + b[ω]×²
        out[0] = (float) (1 - b * (yy + zz));
        out[1] = (float) (-a * wz + b * xy);
        out[2] = (float) (a * wy + b * xz);
        out[3] = (float) tx;
        out[4] = (float) (a * wz + b * xy);
        out[5] = (float) (1 - b * (xx + zz));
        out[6] = (float) (-a * wx + b * yz);
        out[7] = (float) ty;
        out[8] = (float) (-a * wy + b * xz);
        out[9] = (float) (a * wx + b * yz);
        out[10] = (float) (1 - b * (xx + yy));
        out[11] = (float) tz;
        out[12] = 0; out[13] = 0; out[14] = 0; out[15] = 1;
    }

    /** 6×6 对称正定方程：高斯消元 + 部分主元。返回 null 表示奇异。 */
    private static double[] solve6(double[] Ain, double[] bIn) {
        double[][] m = new double[6][7];
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) m[r][c] = Ain[r * 6 + c];
            m[r][6] = bIn[r];
        }
        for (int col = 0; col < 6; col++) {
            int piv = col;
            for (int r = col + 1; r < 6; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
            if (Math.abs(m[piv][col]) < 1e-12) return null;
            double[] t = m[col]; m[col] = m[piv]; m[piv] = t;
            double d = m[col][col];
            for (int c = col; c < 7; c++) m[col][c] /= d;
            for (int r = 0; r < 6; r++) {
                if (r == col) continue;
                double f = m[r][col];
                if (f == 0) continue;
                for (int c = col; c < 7; c++) m[r][c] -= f * m[col][c];
            }
        }
        double[] x = new double[6];
        for (int i = 0; i < 6; i++) x[i] = m[i][6];
        return x;
    }
}
