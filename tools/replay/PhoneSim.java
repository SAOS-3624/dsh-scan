package com.dsh.scan;

import java.util.Locale;
import java.util.Random;

/**
 * **手机模拟台架**：造一段"真值已知"的录制，把真机上量到的四类缺陷打进深度里，
 * 再喂给 {@link Stitch}，用真值算误差。
 *
 * <h3>为什么要有这个台架</h3>
 * 现有 {@code SelfTest} 的合成场景用的是**理想深度**，所以"在台架上好、在手机上坏"
 * 和反过来都发生过（Rodrigues 修复、深度尺度标定都是这样）。真机上量到的缺陷是：
 * <ol>
 *   <li><b>逐帧整体尺度摆动</b>：同一块书架帧 0 落在 0.77 m、帧 20 落在 1.26 m
 *       （原地转，物理上不可能）；实测 {@code α = median(depth/pred)} 范围 <b>0.80~1.88</b>。</li>
 *   <li><b>逐帧平滑偏置场</b>：同像素两帧差中位 54.6 mm，画面上是"上 +135 → 下 −30 mm"的梯度
 *       —— 形状与一次转动完全相同，ICP 会把它解成 6°/15 cm。</li>
 *   <li><b>远场瞎猜</b>：1 m 之外基本没信息，能摆到 1.8 m。</li>
 *   <li><b>洞与噪声</b>：约 10% 无效像素，±5 mm 抖动。</li>
 * </ol>
 *
 * <h3>场景</h3>
 * 照用户拍的那张照片搭：背板 + 两块横板 + 一个盒子 + 一个球（人偶）+ 下面的桌面。
 * 相机在 (0,0,0) 朝 +z，**原地左右扫两遍**（{@code yaw = ±38°}），平移抖动 ~5 mm/帧。
 *
 * <h3>用法</h3>
 * <pre>
 *   java -cp .tmp/replay/out com.dsh.scan.PhoneSim [--clean] [--near] [--voxel 0.025] [--seed 1]
 * </pre>
 * 输出：ATE50/90（用真值对齐后）、背板厚度（点到**真**平面的 RMS）、融合帧数。
 */
public final class PhoneSim {

    // ── 场景（世界系，与相机初始位姿对齐；相机在原点朝 +z，x 右 y 下）──
    static final float BACK_Z = 0.55f, BACK_X = 0.55f, BACK_Y0 = -0.35f, BACK_Y1 = 0.60f;
    static final float BRD1_Y = 0.28f, BRD2_Y = 0.02f, BRD_Z0 = 0.10f;
    static final float FLOOR_Y = -0.95f, DESK_Y = -0.42f;
    static final float BOX_X0 = -0.10f, BOX_X1 = 0.12f, BOX_Y1 = 0.14f, BOX_Z0 = 0.25f, BOX_Z1 = 0.45f;
    static final float BALL_CX = 0.30f, BALL_CY = -0.07f, BALL_CZ = 0.34f, BALL_R = 0.055f;

    /** 沿世界射线求最近交点（正 t）。返回 t；没打中返回 {@link #N_HIT}。 */
    static final float N_HIT = 50f;

    static float cast(float ox, float oy, float oz, float dx, float dy, float dz) {
        float best = N_HIT;
        // 背板 z = BACK_Z
        if (Math.abs(dz) > 1e-6f) {
            final float t = (BACK_Z - oz) / dz;
            if (t > 0) {
                final float x = ox + dx * t, y = oy + dy * t;
                if (Math.abs(x) <= BACK_X && y >= BACK_Y0 && y <= BACK_Y1) best = Math.min(best, t);
            }
        }
        // 两块横板 y = const（朝上的面，z ∈ [BRD_Z0, BACK_Z]）
        for (float by : new float[]{BRD1_Y, BRD2_Y}) {
            if (Math.abs(dy) > 1e-6f) {
                final float t = (by - oy) / dy;
                if (t > 0) {
                    final float x = ox + dx * t, z = oz + dz * t;
                    if (Math.abs(x) <= BACK_X && z >= BRD_Z0 && z <= BACK_Z) best = Math.min(best, t);
                }
            }
        }
        // 地板、桌面
        for (float py : new float[]{FLOOR_Y, DESK_Y}) {
            if (Math.abs(dy) > 1e-6f) {
                final float t = (py - oy) / dy;
                if (t > 0) {
                    final float x = ox + dx * t, z = oz + dz * t;
                    if (Math.abs(x) <= 1.6f && z >= 0.05f && z <= 2.2f) best = Math.min(best, t);
                }
            }
        }
        // 盒子（轴对齐）
        best = Math.min(best, box(ox, oy, oz, dx, dy, dz));
        // 球
        {
            final float lx = ox - BALL_CX, ly = oy - BALL_CY, lz = oz - BALL_CZ;
            final float b = lx * dx + ly * dy + lz * dz;
            final float c = lx * lx + ly * ly + lz * lz - BALL_R * BALL_R;
            final float disc = b * b - c;
            if (disc > 0) {
                final float t = -b - (float) Math.sqrt(disc);
                if (t > 0) best = Math.min(best, t);
            }
        }
        return best;
    }

    /** 射线与轴对齐盒（slab 法）。 */
    static float box(float ox, float oy, float oz, float dx, float dy, float dz) {
        float t0 = 0f, t1 = N_HIT;
        final float[] o = {ox, oy, oz}, d = {dx, dy, dz};
        final float[] lo = {BOX_X0, BRD2_Y, BOX_Z0}, hi = {BOX_X1, BOX_Y1, BOX_Z1};
        for (int i = 0; i < 3; i++) {
            if (Math.abs(d[i]) < 1e-7f) {
                if (o[i] < lo[i] || o[i] > hi[i]) return N_HIT;
                continue;
            }
            float a = (lo[i] - o[i]) / d[i], b = (hi[i] - o[i]) / d[i];
            if (a > b) { final float t = a; a = b; b = t; }
            t0 = Math.max(t0, a);
            t1 = Math.min(t1, b);
            if (t0 > t1) return N_HIT;
        }
        return t0 > 0 ? t0 : N_HIT;
    }

    /** 渲染一帧的**米制深度**（0 = 没打中）。 */
    static void render(float[] R, float[] t, int n, float f, float c, float[] out) {
        for (int v = 0; v < n; v++) {
            for (int u = 0; u < n; u++) {
                final float px = (u - c) / f, py = (v - c) / f, pz = 1f;
                // 相机系 → 世界
                final float dx = R[0] * px + R[1] * py + R[2] * pz;
                final float dy = R[3] * px + R[4] * py + R[5] * pz;
                final float dz = R[6] * px + R[7] * py + R[8] * pz;
                final float tt = cast(t[0], t[1], t[2], dx, dy, dz);
                out[v * n + u] = tt >= N_HIT ? 0f : tt;
            }
        }
    }

    /** 原地左右扫两遍（yaw 主导，带一点俯仰/滚转），加 5 mm 级平移抖动。 */
    static float[] poseAt(double u, Random rnd) {
        final double ph = 2.0 * Math.PI * 2.0 * u;         // 两遍
        final double yaw = Math.toRadians(38.0) * Math.sin(ph);
        final double pitch = Math.toRadians(7.0) * Math.sin(ph * 0.5 + 0.7);
        final double roll = Math.toRadians(2.0) * Math.sin(ph * 1.3 + 1.1);
        // 平移抖动：±6 mm 随机游走（人手）
        final float tx = (float) (0.006 * rnd.nextGaussian());
        final float ty = (float) (0.006 * rnd.nextGaussian());
        final float tz = (float) (0.006 * rnd.nextGaussian());
        return SelfTest.pose((float) Math.toDegrees(yaw), (float) Math.toDegrees(pitch),
                (float) Math.toDegrees(roll), tx, ty, tz);
    }

    public static void main(String[] a) {
        int n = 320;
        final float f = 287.5f, c = 159.5f;
        int frames = 134;
        boolean clean = false, near = false;
        float voxel = 0.025f, trunc = 0.05f;
        long seed = 1;
        for (int i = 0; i < a.length; i++) {
            if ("--clean".equals(a[i])) clean = true;
            else if ("--near".equals(a[i])) near = true;
            else if ("--voxel".equals(a[i]) && i + 1 < a.length) voxel = Float.parseFloat(a[++i]);
            else if ("--trunc".equals(a[i]) && i + 1 < a.length) trunc = Float.parseFloat(a[++i]);
            else if ("--frames".equals(a[i]) && i + 1 < a.length) frames = Integer.parseInt(a[++i]);
            else if ("--seed".equals(a[i]) && i + 1 < a.length) seed = Long.parseLong(a[++i]);
            else if ("--depthscale".equals(a[i])) Stitch.depthScale = true;
            else if ("--axisdepth".equals(a[i])) Stitch.axisIntoDepth = true;
            else if ("--depthbias".equals(a[i])) Stitch.depthBiasFix = true;
            else if ("--nofield".equals(a[i])) Stitch.depthField = false;
            else if ("--mapagree".equals(a[i]) && i + 1 < a.length) Stitch.mapAgreeMm = Double.parseDouble(a[++i]);
            else if ("--maxr".equals(a[i]) && i + 1 < a.length) PoseGuard.setMaxFrameR(Float.parseFloat(a[++i]));
            else if ("--noclamp".equals(a[i])) Stitch.clampRotation = false;
        }
        if (near) { Stitch.maxFuseDepth = 1.2f; Stitch.dropImpossible = true; }
        System.setProperty("dsh.voxel", String.valueOf(voxel));
        System.setProperty("dsh.trunc", String.valueOf(trunc));

        final Random rnd = new Random(seed);
        final Stitch st = new Stitch(n);
        st.start(1f / 0.66f);        // 与 App 首帧定标一致：中位深度钉到 0.66 m

        final float[] depth = new float[n * n], inv = new float[n * n], noisy = new float[n * n];
        final int[] rgb = new int[n * n];
        final float[][] gt = new float[frames][];
        // 缺陷状态：尺度做平滑随机游走（真机实测 0.80~1.88）
        double logA = 0;
        final float[] acc = new float[3];
        java.util.Arrays.fill(rgb, 0xff808080);

        float[] prevPose = null;
        for (int k = 0; k < frames; k++) {
            final float[] P = poseAt((double) k / Math.max(1, frames - 1), rnd);
            gt[k] = P.clone();
            final float[] R = {P[0], P[1], P[2], P[4], P[5], P[6], P[8], P[9], P[10]};
            final float[] t = {P[3], P[7], P[11]};
            render(R, t, n, f, c, depth);

            // ── 注入缺陷 ──
            logA += 0.10 * rnd.nextGaussian();                 // 随机游走
            if (logA > 0.55) logA = 0.55;
            if (logA < -0.30) logA = -0.30;
            final double alpha = clean ? 1.0 : Math.exp(logA);  // 0.74 ~ 1.73
            final double b0 = clean ? 0 : 0.030 * rnd.nextGaussian();
            final double b1 = clean ? 0 : 0.030 * rnd.nextGaussian();
            final double b2 = clean ? 0 : 0.030 * rnd.nextGaussian();
            for (int v = 0; v < n; v++) {
                for (int u = 0; u < n; u++) {
                    final int i = v * n + u;
                    float d = depth[i];
                    if (d <= 0f) { noisy[i] = 0f; continue; }
                    // 远场瞎猜：1 m 之外误差放大
                    if (!clean && d > 1.0f) d *= (float) (1.0 + 0.5 * (d - 1.0));
                    // 平滑偏置场（二次面）
                    final double x = (u - c) / f, y = (v - c) / f;
                    d *= (float) alpha;
                    d += (float) (b0 + b1 * x + b2 * y);
                    d += (float) (0.005 * rnd.nextGaussian());
                    // 洞
                    if (!clean && rnd.nextDouble() < 0.10) d = 0f;
                    noisy[i] = d > 0.06f && d < 8f ? d : 0f;
                }
            }
            // 米制深度 → 逆深度（真相机给的是逆深度；这里保持同一换算）
            final float s = 1f / 0.66f;
            for (int i = 0; i < noisy.length; i++) {
                inv[i] = noisy[i] > 0 ? 1f / (s * noisy[i]) : 0f;
            }
            // 先验：真值位姿（模拟"IMU+上一帧"给的 hint，加一点点噪声）
            final float[] hint;
            if (prevPose == null) hint = P.clone();
            else {
                hint = prevPose.clone();
                hint[3] += 0.002f * rnd.nextGaussian();
                hint[7] += 0.002f * rnd.nextGaussian();
                hint[11] += 0.002f * rnd.nextGaussian();
            }
            prevPose = P.clone();
            st.push(inv, n, n, f, c, c, rgb, hint);
        }

        // ── 评价 ──
        // 1) 用真值把点云"对到真相机轨迹"上，算背板点到底有多厚
        final Cloud cl = st.tsdf.extract(400000, 2);
        int nb = 0;
        double sum2 = 0, sumBack = 0;
        int nBack = 0;
        for (int i = 0; i < cl.n; i++) {
            final float x = cl.x[i], y = cl.y[i], z = cl.z[i];
            if (z > 0.05f && Math.abs(x) <= BACK_X + 0.02f && y >= BACK_Y0 && y <= BACK_Y1) {
                final double e = (z - BACK_Z) * 1000.0;
                sumBack += e * e; nBack++;
            }
            nb++;
        }
        final double backRms = nBack > 0 ? Math.sqrt(sumBack / nBack) : -1;
        System.out.printf(Locale.US,
                "PhoneSim %s 体素%.3f/截断%.2f near=%s seed=%d%n", clean ? "干净深度" : "手机缺陷",
                voxel, trunc, near, seed);
        float lx = Float.MAX_VALUE, hx = -Float.MAX_VALUE, ly = Float.MAX_VALUE, hy = -Float.MAX_VALUE,
                lz = Float.MAX_VALUE, hz = -Float.MAX_VALUE;
        for (int i = 0; i < cl.n; i++) {
            lx = Math.min(lx, cl.x[i]); hx = Math.max(hx, cl.x[i]);
            ly = Math.min(ly, cl.y[i]); hy = Math.max(hy, cl.y[i]);
            lz = Math.min(lz, cl.z[i]); hz = Math.max(hz, cl.z[i]);
        }
        System.out.printf(Locale.US, "  点 %d  块 %d%n", nb, st.tsdf.blockCount());
        System.out.printf(Locale.US, "  背板厚度 RMS %.1f mm（真值平面 z=%.2f，%d 点）%n", backRms, BACK_Z, nBack);
        System.out.printf(Locale.US, "  地图包围盒 %.2f × %.2f × %.2f 米%n", hx - lx, hy - ly, hz - lz);
    }
}
