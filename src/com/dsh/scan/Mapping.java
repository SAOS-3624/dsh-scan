package com.dsh.scan;

/**
 * 累积建图：把逐帧点云按 ICP 算出的位姿搬到同一个世界坐标系里，体素去重，一直长。
 *
 * ## 这段话在做什么（人话版）
 * 1. 第一帧 → 世界系就是它自己，直接插进地图。
 * 2. 之后每一帧：
 *    - 拿它和**上一帧**做 ICP，得到"我相对上一帧动了多少"（δ）；
 *    - 世界位姿 = 上一帧的世界位姿 × δ（位姿会累积，所以叫"累积"）；
 *    - 把这一帧的点按世界位姿变换，插进地图（同一个 1.5 cm 小格子只留一个）。
 * 3. 地图越来越厚 —— 这才是"重建"，之前那个每帧独立点云只是"一帧的框"。
 *
 * ## 🔴 三条硬约束
 * 1. **尺度必须锁死**（`k` 只在第一帧定一次）。每帧按自己的 p50 重算 = 每帧换尺子，
 *    ICP 会把尺度变化当成相机移动，地图立刻糊。
 * 2. **ICP 失败的帧要整帧丢掉**，不能"凑合插进去" —— 一帧插歪，后面全跟着歪（位姿是累积的）。
 * 3. **漂移是物理事实**：帧到帧 ICP 每步 1 mm 误差，走 100 步就是 10 cm，绕柱一圈接不回来（闭环缺口）。
 *    要治得上回环检测，那是下一步；现在先把"能对齐、能长"跑通。
 */
final class Mapping {

    final VoxelMap map = new VoxelMap();
    final Icp icp = new Icp();

    /** 世界←相机 的 4×4（行优先）。 */
    float[] T = Icp.identity();
    /** 尺度：Z = k / inv。只在 start() 时定一次，之后不动。 */
    float k;
    /** 归一化区间的**冻结副本**（Lo/Hi）。同理：不冻结 = 每帧给几何换尺子。 */
    float lo0, hi0;
    /** 累积了几帧（成功对齐的）。 */
    int frames;
    /** 上一帧 ICP 的 RMS 残差（米）和内点比例。 */
    float residual, inlier;
    /** 上一帧是不是因为 ICP 失败被丢了。 */
    boolean lastDropped;
    boolean active;

    private final Frame fa, fb;
    private Frame cur, prev;

    Mapping(int n) {
        fa = new Frame(n);
        fb = new Frame(n);
        cur = fa;
        prev = fb;
    }

    /** 拿到"这一帧"的缓冲区（每次调用交替，写它就行）。 */
    Frame frame() { return cur; }

    void start(float p50, float lo, float hi) {
        map.clear();
        T = Icp.identity();
        k = CloudView.TARGET_Z * p50;
        lo0 = lo;
        hi0 = hi;
        frames = 0;
        prev = null;
        residual = 0;
        inlier = 0;
        lastDropped = false;
        active = true;
    }

    void stop() {
        active = false;
    }

    /**
     * 把当前帧配准好并插进地图。
     *
     * @param f      已经 build 好的当前帧（就是 {@link #frame()} 那张）
     * @param minN   内点比例低于它就当失败（太小的场景/太快的手）
     */
    void commit(Frame f, float minN, boolean inputOk) {
        if (!inputOk) {
            // 🔴 黑屏/深度整片平的时候，ICP 残差反而极小、内点 100% —— 它会"成功"，
            //    然后把一坨垃圾稳稳地拼进地图。这类帧必须在进 ICP 之前就挡住。
            lastDropped = true;
            residual = 0;
            inlier = 0;
            return;
        }
        if (prev == null) {
            // 第一帧：世界系就是它自己，直接进地图
            T = Icp.identity();
            insert(f);
            frames = 1;
            residual = 0;
            inlier = 1;
            lastDropped = false;
            prev = f;
            cur = (f == fa) ? fb : fa;
            return;
        }

        float[] d = Icp.identity();
        boolean ok = icp.align(prev, f, d);
        if (ok) {
            // 死区：手不动时 ICP 仍会算出 3~5 mm 的抖动，累积几十帧就变成厘米级漂移、
            // 地图上多出一堆"毛"。低于这个量当没动（真人扫房间不可能一步只走 4 mm）。
            float dt2 = d[3] * d[3] + d[7] * d[7] + d[11] * d[11];
            float tr = d[0] + d[5] + d[10];
            float deg = (float) Math.toDegrees(Math.acos(Math.max(-1f, Math.min(1f, (tr - 1) * 0.5f))));
            if (dt2 < 0.005f * 0.005f && deg < 0.3f) {
                d = Icp.identity();
            }
        }
        residual = icp.residual;
        inlier = icp.inlier;
        if (!ok || icp.inlier < minN) {
            lastDropped = true;                 // ICP 失败 ⇒ 整帧丢掉，绝不"凑合插"
        } else {
            // 🔴 顺序不能反：世界←这帧 = (世界←上一帧) · (上一帧←这帧) = T · d
            //    写成 d·T 是把"先搬到世界再搬到上一帧"的次序搞反了 —— 第一帧 T=I 时看不出，
            //    一旦有了旋转就全程歪，地图糊成一片（离线台架里 numpy 版是对的 `est = est @ T`，
            //    两版一比就露了）。
            T = Icp.mul(T, d);
            lastDropped = false;
            insert(f);
            frames++;
        }

        // 上一帧永远换成这一帧：下一帧跟"最新看到的"对齐，别卡在坏帧上
        prev = f;
        cur = (f == fa) ? fb : fa;
    }

    /** 按世界位姿插点（体素去重）。 */
    private void insert(Frame f) {
        final float[] T = this.T;
        for (int i = 0; i < f.count; i++) {
            float x = f.px[i], y = f.py[i], z = f.pz[i];
            float wx = T[0] * x + T[1] * y + T[2] * z + T[3];
            float wy = T[4] * x + T[5] * y + T[6] * z + T[7];
            float wz = T[8] * x + T[9] * y + T[10] * z + T[11];
            if (wz == 0) continue;
            map.add(wx, wy, wz, f.pcol[i]);
        }
    }

    /**
     * 合成位姿自测：把当前帧的顶点/法线图**人为**按一个已知的相机运动搬一遍，再让 ICP 还原。
     * 真机上一时半会儿走不了一圈，但"ICP 的数学对不对"必须先用已知答案验一遍
     * （真机走一圈只能验"看起来顺不顺"，验不出符号/轴向有没有写反）。
     *
     * 相机运动 (R, t) ⇒ 同一个空间点在**新相机**里的坐标 v' = Rᵀ(v - t)。
     * ICP 求的是"把 v' 搬到 v"的变换，所以期望还原出 [R | t]。
     */
    String selfTest(Frame src) {
        Frame dst = (src == fa) ? fb : fa;
        dst.f = src.f;
        dst.cx = src.cx;
        dst.cy = src.cy;
        dst.fRatio = src.fRatio;
        StringBuilder sb = new StringBuilder();

        // ① 纯平移 3 cm / -1.2 cm / 4.5 cm
        float tx = 0.030f, ty = -0.012f, tz = 0.045f;
        make(src, dst, 0, tx, ty, tz);
        float[] T1 = Icp.identity();
        boolean ok1 = icp.align(src, dst, T1);
        sb.append(String.format(java.util.Locale.US,
                "纯平移  期望 t=(%.1f, %.1f, %.1f) cm | 还原 (%.1f, %.1f, %.1f) cm | 残余 %.1f mm | 内点 %.0f%% | %s%n",
                tx * 100, ty * 100, tz * 100, T1[3] * 100, T1[7] * 100, T1[11] * 100,
                icp.residual * 1000, icp.inlier * 100, ok1 ? "ok" : "FAIL"));

        // ② 纯旋转 8°（绕 y）
        float ang = (float) Math.toRadians(8);
        make(src, dst, ang, 0, 0, 0);
        float[] T2 = Icp.identity();
        boolean ok2 = icp.align(src, dst, T2);
        float tr = T2[0] + T2[5] + T2[10];
        float gotDeg = (float) Math.toDegrees(Math.acos(Math.max(-1f, Math.min(1f, (tr - 1) * 0.5f))));
        sb.append(String.format(java.util.Locale.US,
                "纯旋转  期望 8.0° | 还原 %.1f° | 残余 %.1f mm | 内点 %.0f%% | %s%n",
                gotDeg, icp.residual * 1000, icp.inlier * 100, ok2 ? "ok" : "FAIL"));

        // ③ 平移 + 旋转
        make(src, dst, ang, tx, ty, tz);
        float[] T3 = Icp.identity();
        boolean ok3 = icp.align(src, dst, T3);
        sb.append(String.format(java.util.Locale.US,
                "平移+旋转 期望 t=(%.1f, %.1f, %.1f) cm / 8.0° | 还原 (%.1f, %.1f, %.1f) cm / %.1f° | 残余 %.1f mm | 内点 %.0f%% | %s%n",
                tx * 100, ty * 100, tz * 100, T3[3] * 100, T3[7] * 100, T3[11] * 100, gotDeg2(T3),
                icp.residual * 1000, icp.inlier * 100, ok3 ? "ok" : "FAIL"));
        return sb.toString();
    }

    private static float gotDeg2(float[] T) {
        float tr = T[0] + T[5] + T[10];
        return (float) Math.toDegrees(Math.acos(Math.max(-1f, Math.min(1f, (tr - 1) * 0.5f))));
    }

    /** 把 src 的顶点/法线图按"相机转 ang（绕 y）、平移 t"搬到 dst。 */
    private static void make(Frame src, Frame dst, float ang, float tx, float ty, float tz) {
        final int n = src.n;
        final float c = (float) Math.cos(ang), sn = (float) Math.sin(ang);
        for (int i = 0; i < n * n; i++) {
            if (!(src.vz[i] > 0)) { dst.vz[i] = 0; continue; }
            float x = src.vx[i] - tx, y = src.vy[i] - ty, z = src.vz[i] - tz;
            // v' = Rᵀ · (v - t)，R 是绕 y 转 ang
            dst.vx[i] = c * x - sn * z;
            dst.vy[i] = y;
            dst.vz[i] = sn * x + c * z;
            float nx2 = src.nx[i], ny2 = src.ny[i], nz2 = src.nz[i];
            dst.nx[i] = c * nx2 - sn * nz2;
            dst.ny[i] = ny2;
            dst.nz[i] = sn * nx2 + c * nz2;
        }
    }
}
