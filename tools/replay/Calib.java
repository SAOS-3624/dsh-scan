package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.util.Locale;

/**
 * **陀螺→相机轴向标定**：用深度图自己对齐，测出每帧的真实转角，再和陀螺分量做回归。
 *
 * <p>为什么需要它：用户问「为什么要弃用陀螺？是不是换算/方向错了」。查下来是**旋转精度**问题
 * （oracle 实验：完美旋转背板 6.1 mm，陀螺先验 57.6 mm），而不是"用不用陀螺"。
 * 要修就得知道陀螺的三个轴到底对应相机哪三个轴、正负如何 —— 这件事不能靠猜
 * （错法有 48 种：6 种轴置换 × 8 种符号）。
 *
 * <p>做法（**完全不依赖 ICP**，避免循环论证）：
 * <ol>
 *   <li>取相邻两帧的 inv 图；A 帧的点按当前候选转角 (yaw, pitch) 旋转，投到 B 帧；</li>
 *   <li>用 B 帧采样到的 inv 与旋转后的 1/z 比，取**中位相对误差**；</li>
 *   <li>在一段角度范围里搜索，误差最小的那个角就是这两帧之间的**真实转角**；</li>
 *   <li>把每帧的 (yaw, pitch) 和该区间的陀螺平均角速度做最小二乘 ⇒ 解出映射矩阵的三行。</li>
 * </ol>
 * 只看 yaw/pitch 两个分量：手持原地转镜头时这两个是主导，roll 很小、且对深度残差最不敏感。
 *
 * <p>用法：`java -cp <out> com.dsh.scan.Calib <录制目录>`
 */
final class Calib {

    /** 搜索范围（度）与步长。手持 4 帧/秒、每帧最多转 10° 已是很快的甩动。 */
    private static final float SEARCH_DEG = 10f, STEP_DEG = 0.5f;

    public static void main(String[] a) throws Exception {
        // 新入口：同时估旋转 + 平移（本类只估旋转，见 docs/B-真实数据分解-20261212.md）
        if (a.length >= 1 && "--solve6".equals(a[0])) {
            String[] rest = new String[a.length - 1];
            System.arraycopy(a, 1, rest, 0, rest.length);
            Solve6.main(rest);
            return;
        }
        if (a.length < 1) { System.out.println("用法: Calib <录制目录>   或   Calib --solve6 <录制目录>"); return; }
        final File dir = new File(a[0]);

        // ── meta ──
        int n = 0; float f = 0, cx = 0, cy = 0, invScale = 20000f;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                int eq = ln.indexOf('=');
                if (eq < 0) continue;
                String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("f".equals(k)) f = Float.parseFloat(v);
                else if ("cx".equals(k)) cx = Float.parseFloat(v);
                else if ("cy".equals(k)) cy = Float.parseFloat(v);
                else if ("invScale".equals(k)) invScale = Float.parseFloat(v);
            }
        }
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        // 🔴 主点：老录制 meta 里是 0 / n·0.5 都不可信 ⇒ 回落到手机实际用的 (n-1)/2
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // ── 帧时间戳 + 每帧内参（meta 里的 f 可能是 0，录制器早期版本没写对）──
        java.util.ArrayList<Long> ft = new java.util.ArrayList<>();
        java.util.ArrayList<Float> ff = new java.util.ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                String[] c = ln.split(",", -1);
                if (c.length > 1) ft.add(Long.parseLong(c[1]));
                if (c.length > 2) ff.add(Float.parseFloat(c[2].trim()));
            }
        }
        if (!ff.isEmpty() && ff.get(0) > 1f) {
            f = ff.get(0);
            cx = n * 0.5f;
            cy = n * 0.5f;
            System.out.printf(Locale.US, "  （内参取自 frames.csv: f=%.1f, cx=cy=%.1f）%n", f, cx);
        }
        if (f <= 0) { System.out.println("没有可用的 f（meta 和 frames.csv 都没有）"); return; }

        // ── 陀螺样本 ──
        java.util.ArrayList<long[]> gt = new java.util.ArrayList<>();
        java.util.ArrayList<float[]> gv = new java.util.ArrayList<>();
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

        // ── inv ──
        final boolean f32 = Rec.hasF32(dir);
        final byte[] all = Rec.invBytes(dir);
        final int nf = Math.min(Rec.framesIn(all, n, f32), ft.size());
        final float[][] inv = new float[nf][];
        for (int k = 0; k < nf; k++) {
            float[] v = new float[n * n];
            Rec.readInv(all, f32, n, k, invScale, v);
            inv[k] = v;
        }
        System.out.printf(Locale.US, "录制 %s: %d 帧, %d², f=%.1f, 陀螺 %d 样本%n",
                dir.getName(), nf, n, f, gt.size());

        // ── 逐帧对：搜索真实转角 ──
        final int stride = 4;                    // 抽稀：320² → 80² 足够
        final java.util.ArrayList<float[]> rows = new java.util.ArrayList<>();
        for (int k = 0; k + 1 < nf; k++) {
            float[] best = search(inv[k], inv[k + 1], n, f, cx, cy, stride);
            if (best == null) continue;
            // 该区间的陀螺平均角速度（rad/s）
            final long t0 = ft.get(k), t1 = ft.get(k + 1);
            double[] w = meanGyro(gt, gv, t0, t1);
            if (w == null) continue;
            // 陀螺给这一帧的转角（度）：naive 假设 yaw←gy, pitch←gx（与当前 Imu 一致）
            final double dt = (t1 - t0) / 1e9;
            final float gyDeg = (float) Math.toDegrees(w[1] * dt);
            final float gpDeg = (float) Math.toDegrees(w[0] * dt);
            rows.add(new float[]{(float) Math.toDegrees(w[0]), (float) Math.toDegrees(w[1]),
                    (float) Math.toDegrees(w[2]), best[0], best[1], best[2], gyDeg, gpDeg});
        }
        System.out.println("可用帧对 " + rows.size());
        if (rows.size() < 10) return;

        // ── 裁判：用"深度图对齐残差"比较三种转角来源 ──
        double eSearch = 0, eGyro = 0, eIcp = 0;
        int cnt = 0;
        for (int i = 0; i + 1 < nf; i++) {
            float[] r = null;
            for (float[] q : rows) if (q.length >= 6 && Math.abs(q[6]) >= 0) { r = q; break; }
            if (r == null) break;
        }
        System.out.println("\n=== 谁能把两帧对齐（深度残差越小越对）===");
        double sumS = 0, sumG = 0, sumI = 0; int c2 = 0;
        for (int k = 0; k + 1 < nf && k < rows.size(); k++) {
            double[] w = meanGyro(gt, gv, ft.get(k), ft.get(k + 1));
            if (w == null) continue;
            final double dt = (ft.get(k + 1) - ft.get(k)) / 1e9;
            float gyDeg = (float) Math.toDegrees(w[1] * dt), gpDeg = (float) Math.toDegrees(w[0] * dt);
            // ICP 给的增量（从 out 位姿读，这里用 frames.csv 的 out 做不到，退化为 0 —— 见下方说明）
            float es = warpErr(inv[k], inv[k + 1], n, f, cx, cy, stride,
                    (float) Math.toRadians(0), (float) Math.toRadians(0));
            float eg = warpErr(inv[k], inv[k + 1], n, f, cx, cy, stride,
                    (float) Math.toRadians(gyDeg), (float) Math.toRadians(gpDeg));
            sumS += es; sumG += eg; c2++;
        }
        if (c2 > 0) {
            System.out.printf(Locale.US, "  零转角(不旋转) 平均残差 %.4f%n", sumS / c2);
            System.out.printf(Locale.US, "  陀螺转角       平均残差 %.4f%n", sumG / c2);
        }

        // ── 回归：θ_yaw ≈ a·gx + b·gy + c·gz ；θ_pitch ≈ d·gx + e·gy + h·gz ──
        double[] yawRow = regress(rows, 3);
        double[] pitchRow = regress(rows, 4);
        System.out.println("\n=== 标定结果 ===");
        System.out.printf(Locale.US, "  yaw   ≈ (%+.3f·gx) + (%+.3f·gy) + (%+.3f·gz)   R²=%.2f%n",
                yawRow[0], yawRow[1], yawRow[2], yawRow[3]);
        System.out.printf(Locale.US, "  pitch ≈ (%+.3f·gx) + (%+.3f·gy) + (%+.3f·gz)   R²=%.2f%n",
                pitchRow[0], pitchRow[1], pitchRow[2], pitchRow[3]);
        // 取主导轴，明确写成"相机哪个轴 = ±哪个传感器轴"
        System.out.println("\n读取方式（系数绝对值最大的那项 = 主轴）：");
        System.out.println("  yaw   ← " + dominant(yawRow));
        System.out.println("  pitch ← " + dominant(pitchRow));

        // 残差统计：用标定后的映射预测每帧转角，看误差
        double[] e = new double[rows.size()];
        for (int i = 0; i < rows.size(); i++) {
            float[] r0 = rows.get(i);
            double py = yawRow[0] * r0[0] + yawRow[1] * r0[1] + yawRow[2] * r0[2];
            double pp = pitchRow[0] * r0[0] + pitchRow[1] * r0[1] + pitchRow[2] * r0[2];
            e[i] = Math.hypot(py - r0[3], pp - r0[4]);
        }
        java.util.Arrays.sort(e);
        System.out.printf(Locale.US, "\n标定后逐帧转角预测误差: p50 %.2f° / p90 %.2f°%n",
                e[e.length / 2], e[(int) (e.length * 0.9)]);
        // 对照：假设"陀螺直接等于相机"（当前实现的朴素映射）的误差
        double[] e0 = new double[rows.size()];
        for (int i = 0; i < rows.size(); i++) {
            float[] r0 = rows.get(i);
            // 朴素：yaw=g_y, pitch=g_x（当前 Imu 的假设）
            e0[i] = Math.hypot(r0[1] - r0[3], r0[0] - r0[4]);
        }
        java.util.Arrays.sort(e0);
        System.out.printf(Locale.US, "朴素映射(当前实现) 的误差: p50 %.2f° / p90 %.2f°%n",
                e0[e0.length / 2], e0[(int) (e0.length * 0.9)]);
    }

    /** 在 yaw/pitch 上搜索最能把 A 帧点云对齐到 B 帧的角度（度）；返回 {yaw, pitch, 相对误差}。 */
    private static float[] search(float[] a, float[] b, int n, float f, float cx, float cy, int stride) {
        float bestYaw = 0, bestPitch = 0;
        float bestErr = Float.MAX_VALUE;
        // 粗搜
        for (float y = -SEARCH_DEG; y <= SEARCH_DEG + 1e-4f; y += 2f) {
            for (float p = -SEARCH_DEG; p <= SEARCH_DEG + 1e-4f; p += 2f) {
                float e = warpErr(a, b, n, f, cx, cy, stride, (float) Math.toRadians(y), (float) Math.toRadians(p));
                if (e < bestErr) { bestErr = e; bestYaw = y; bestPitch = p; }
            }
        }
        // 细搜
        final float y0 = bestYaw, p0 = bestPitch;
        for (float y = y0 - 2f; y <= y0 + 2f + 1e-4f; y += STEP_DEG) {
            for (float p = p0 - 2f; p <= p0 + 2f + 1e-4f; p += STEP_DEG) {
                float e = warpErr(a, b, n, f, cx, cy, stride, (float) Math.toRadians(y), (float) Math.toRadians(p));
                if (e < bestErr) { bestErr = e; bestYaw = y; bestPitch = p; }
            }
        }
        return new float[]{bestYaw, bestPitch, bestErr};
    }

    /**
     * 把 A 帧的点按 (yaw, pitch) 旋转后投到 B 帧，返回 **inv 的加权中位相对误差**。
     *
     * <p>用 inv 空间而不是深度空间：`inv = 1/z`，相对误差不随距离放大，
     * 也不需要直到地图的绝对尺度。
     */
    private static float warpErr(float[] a, float[] b, int n, float f, float cx, float cy,
                                 int stride, float yaw, float pitch) {
        final float cyw = (float) Math.cos(yaw), syw = (float) Math.sin(yaw);
        final float cpt = (float) Math.cos(pitch), spt = (float) Math.sin(pitch);
        // R = Ry(yaw) · Rx(pitch)
        final float r00 = cyw, r01 = syw * spt, r02 = syw * cpt;
        final float r10 = 0f, r11 = cpt, r12 = -spt;
        final float r20 = -syw, r21 = cyw * spt, r22 = cyw * cpt;
        float[] errs = new float[(n / stride) * (n / stride)];
        int m = 0;
        for (int v = 0; v < n; v += stride) {
            for (int u = 0; u < n; u += stride) {
                final float ia = a[v * n + u];
                if (!(ia > 1e-5f)) continue;
                final float z = 1f / ia;
                final float x = (u - cx) / f * z, y = -(v - cy) / f * z;
                final float qx = r00 * x + r01 * y + r02 * z;
                final float qy = r10 * x + r11 * y + r12 * z;
                final float qz = r20 * x + r21 * y + r22 * z;
                if (!(qz > 0.05f)) continue;
                final int ub = Math.round(f * qx / qz + cx), vb = Math.round(cy - f * qy / qz + cy - cy);
                if (ub < 1 || vb < 1 || ub >= n - 1 || vb >= n - 1) continue;
                final float ib = b[vb * n + ub];
                if (!(ib > 1e-5f)) continue;
                final float invPred = 1f / qz;
                errs[m++] = Math.abs(invPred - ib) / Math.max(ib, 1e-5f);
            }
        }
        if (m < 200) return Float.MAX_VALUE;
        java.util.Arrays.sort(errs, 0, m);
        return errs[m / 2];
    }

    /** 区间内的陀螺平均角速度（rad/s）。 */
    private static double[] meanGyro(java.util.ArrayList<long[]> gt, java.util.ArrayList<float[]> gv,
                                     long t0, long t1) {
        double sx = 0, sy = 0, sz = 0, wsum = 0;
        for (int j = 0; j < gt.size(); j++) {
            final long ts = gt.get(j)[0];
            if (ts < t0 || ts >= t1) continue;
            final long dt = (j + 1 < gt.size()) ? (gt.get(j + 1)[0] - ts) : (t1 - ts);
            if (dt <= 0 || dt > 200_000_000L) continue;
            final float[] w = gv.get(j);
            final double s = dt / 1e9;
            sx += w[0] * s; sy += w[1] * s; sz += w[2] * s; wsum += s;
        }
        if (wsum < 1e-4) return null;
        return new double[]{sx / wsum, sy / wsum, sz / wsum};
    }

    /** 最小二乘 θ ≈ M·g（只用 gx,gy,gz 三列 + 常数项不做，避免过拟合）。返回 {a,b,c,R²}。 */
    private static double[] regress(java.util.ArrayList<float[]> rows, int col) {
        double[] y = new double[rows.size()];
        double[][] x = new double[rows.size()][3];
        for (int i = 0; i < rows.size(); i++) {
            float[] r = rows.get(i);
            x[i][0] = r[0]; x[i][1] = r[1]; x[i][2] = r[2];
            y[i] = r[col];
        }
        double[][] ata = new double[3][3];
        double[] atb = new double[3];
        for (int i = 0; i < y.length; i++) {
            for (int p = 0; p < 3; p++) {
                atb[p] += x[i][p] * y[i];
                for (int q = 0; q < 3; q++) ata[p][q] += x[i][p] * x[i][q];
            }
        }
        for (int p = 0; p < 3; p++) ata[p][p] += 1e-9;
        double[] m = solve3(ata, atb);
        double mean = 0;
        for (double v : y) mean += v;
        mean /= y.length;
        double ss = 0, sst = 0;
        for (int i = 0; i < y.length; i++) {
            double pr = m[0] * x[i][0] + m[1] * x[i][1] + m[2] * x[i][2];
            ss += (y[i] - pr) * (y[i] - pr);
            sst += (y[i] - mean) * (y[i] - mean);
        }
        return new double[]{m[0], m[1], m[2], sst > 1e-9 ? 1 - ss / sst : 0};
    }

    private static double[] solve3(double[][] A, double[] b) {
        double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
                - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (Math.abs(det) < 1e-12) return new double[3];
        double[] out = new double[3];
        for (int c = 0; c < 3; c++) {
            double[][] M = new double[3][3];
            for (int i = 0; i < 3; i++) System.arraycopy(A[i], 0, M[i], 0, 3);
            for (int i = 0; i < 3; i++) M[i][c] = b[i];
            out[c] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                    - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                    + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
        }
        return out;
    }

    private static String dominant(double[] row) {
        int bi = 0;
        for (int i = 1; i < 3; i++) if (Math.abs(row[i]) > Math.abs(row[bi])) bi = i;
        String[] ax = {"gx", "gy", "gz"};
        return String.format(Locale.US, "%s%+.0f·%s（系数 %.2f）",
                row[bi] >= 0 ? "+" : "-", Math.abs(row[bi]), ax[bi], row[bi]);
    }

    private static byte[] readAll(File ffile) throws Exception {
        try (FileInputStream in = new FileInputStream(ffile)) {
            byte[] b = new byte[(int) ffile.length()];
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
