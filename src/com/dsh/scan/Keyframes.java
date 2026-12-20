package com.dsh.scan;

/**
 * **关键帧存储**（任务 E 的一半）：位姿 + 降采样深度图 + 降采样灰度图，容量有上限。
 *
 * <h3>为什么要关键帧</h3>
 * 位姿图优化的节点必须是"少数、分散、值得互相约束"的位姿，不能是全部 104 帧：
 * 相邻帧之间的相对位姿（几厘米）几乎不可观测，把它们全放进图里等于用 104 个几乎相同的
 * 约束去解 104 个未知量 —— 病态、慢、而且一点纠错力都没有。
 * 每 {@link #stride} 帧留一个，节点数 ≈ 帧数/9，回环边才有机会横跨整段。
 *
 * <h3>为什么降采样到 {@link #RES}²</h3>
 * 手机上存 104 张 320² 的深度图要 **42 MB**（104×320×320×4），GC 一抖就掉帧。
 * 关键帧只用来做**回环检测与相对位姿**，不需要全分辨率：
 * <ul>
 *   <li>深度 64² float = 16 KB；灰度 64² byte = 4 KB；位姿 64 B ⇒ **约 20 KB/帧**；</li>
 *   <li>容量上限 {@link #DEFAULT_CAP} = 32 帧 ⇒ **约 0.64 MB**，对手机是噪声级；</li>
 *   <li>32 × 9 帧 = 288 帧（4 fps 下 72 s）的覆盖，超出就丢最老的（滑窗）。
 *       长扫描想更大就加容量，代价是每帧 20 KB，线性。</li>
 * </ul>
 *
 * <h3>深度为什么取"块内中位"而不是平均</h3>
 * 320/64 = 5×5 的块里常常同时有"盒子正面"和"背板"（深度差 20 cm）。取平均会编出一个
 * **两都不在**的深度，回环 ICP 拿它当对应点就是在骗自己。中位数落在其中一片表面上，
 * 至少是真实观测到的值；有效点太少（&lt; {@link #MIN_BLOCK_VALID}）的块直接判无效（0）。
 */
final class Keyframes {

    /** 关键帧图像边长（深度 + 灰度都存这个分辨率）。 */
    static final int RES = 64;
    /** 容量上限（条）。手机内存 ≈ 20 KB/条，32 条 ≈ 0.64 MB。 */
    static final int DEFAULT_CAP = 32;
    /** 默认关键帧间隔（帧）。8~10 是方案给的范围，取中间。 */
    static final int DEFAULT_STRIDE = 9;
    /** 一个降采样块至少要这么多有效深度像素，否则判无效（防"编出来的深度"）。 */
    static final int MIN_BLOCK_VALID = 6;
    /** 有效深度范围（米）：和 {@link MonoScale#toDepth} 的放行区间一致。 */
    static final float Z_MIN = 0.30f, Z_MAX = 8.0f;

    final int cap;
    /** 关键帧间隔（帧）；由调用方设，{@link Stitch} 接线时也应尊重它。 */
    int stride = DEFAULT_STRIDE;

    private int n;
    private int[] frame;
    private float[][] pose;
    private float[][] depth;
    private byte[][] gray;
    private float[] medZ;
    /** 最近一次收关键帧的帧号（-1000 = 还没收过）。 */
    private int lastFrame = -1000;

    Keyframes() { this(DEFAULT_CAP); }

    Keyframes(int cap) {
        this.cap = Math.max(2, cap);
        frame = new int[this.cap];
        pose = new float[this.cap][];
        depth = new float[this.cap][];
        gray = new byte[this.cap][];
        medZ = new float[this.cap];
    }

    int size() { return n; }
    int cap() { return cap; }

    /** 这一帧该不该收（按间隔；第一帧总是收）。 */
    boolean due(int frameIndex) { return n == 0 || frameIndex - lastFrame >= stride; }

    /**
     * 收一帧关键帧。
     *
     * @param frameIndex 帧号（诊断用，也是"回环发生在哪两帧"的答案）
     * @param pose16     世界←相机 4×4 行优先（当时的位姿；位姿图优化后要 {@link #setPose} 回来）
     * @param grayFull   全分辨率灰度（0~255，长度 ≥ w·h），可为 null
     * @param depthFull  全分辨率深度（米，0=无效，长度 ≥ w·h）
     * @param w,h        全分辨率尺寸
     * @return 存进去的下标；容量满了会先丢最老的一条，下标恒为 {@code size()-1}
     */
    int add(int frameIndex, float[] pose16, float[] grayFull, float[] depthFull, int w, int h) {
        if (pose16 == null || pose16.length < 16 || depthFull == null) return -1;
        if (n == cap) dropOldest();
        final float[] d = new float[RES * RES];
        final byte[] g = new byte[RES * RES];
        downsampleDepth(depthFull, w, h, d);
        downsampleGray(grayFull, w, h, g);
        final int i = n++;
        frame[i] = frameIndex;
        pose[i] = pose16.clone();
        depth[i] = d;
        gray[i] = g;
        medZ[i] = medianPositive(d);
        lastFrame = frameIndex;
        return i;
    }

    /** 丢掉最老的一条（滑窗）。节点下标会整体前移 —— 调用方（位姿图）必须同时重建。 */
    private void dropOldest() {
        for (int i = 1; i < n; i++) {
            frame[i - 1] = frame[i];
            pose[i - 1] = pose[i];
            depth[i - 1] = depth[i];
            gray[i - 1] = gray[i];
            medZ[i - 1] = medZ[i];
        }
        n--;
        pose[n] = null; depth[n] = null; gray[n] = null;
    }

    int frameAt(int i) { return frame[i]; }
    float[] poseAt(int i) { return pose[i]; }
    float[] depthAt(int i) { return depth[i]; }
    byte[] grayAt(int i) { return gray[i]; }
    float medZAt(int i) { return medZ[i]; }
    void setPose(int i, float[] p) { pose[i] = p; }

    /** 这个分辨率下对应的焦距（像素）：全分辨率 f 按比例缩。 */
    static float focalAt(float f, int w) { return f * RES / (float) w; }
    /** 这个分辨率下的主点（像素）：块中心的加权（320→64 时 159.5 → 31.4）。 */
    static float centerAt(float c, int w) { return (c + 0.5f) * RES / (float) w - 0.5f; }

    // ── 降采样 ────────────────────────────────────────────────────────────

    /**
     * 深度降采样：块内**中位**（见类注释），有效点不足判 0。
     * 用插入排序（块 ≤ 5×5 = 25 个值，比快排快且无分配）。
     */
    static void downsampleDepth(float[] src, int w, int h, float[] dst) {
        final float sx = w / (float) RES, sy = h / (float) RES;
        final float[] buf = new float[64];
        for (int v = 0; v < RES; v++) {
            final int v0 = Math.round(v * sy), v1 = Math.max(v0 + 1, Math.round((v + 1) * sy));
            for (int u = 0; u < RES; u++) {
                final int u0 = Math.round(u * sx), u1 = Math.max(u0 + 1, Math.round((u + 1) * sx));
                int m = 0;
                for (int vv = v0; vv < v1 && vv < h; vv++) {
                    final int row = vv * w;
                    for (int uu = u0; uu < u1 && uu < w; uu++) {
                        final float z = src[row + uu];
                        if (z > Z_MIN && z < Z_MAX && m < buf.length) buf[m++] = z;
                    }
                }
                float val = 0f;
                if (m >= MIN_BLOCK_VALID) {
                    for (int i = 1; i < m; i++) {          // 插入排序
                        final float t = buf[i];
                        int j = i - 1;
                        while (j >= 0 && buf[j] > t) { buf[j + 1] = buf[j]; j--; }
                        buf[j + 1] = t;
                    }
                    val = buf[m / 2];
                }
                dst[v * RES + u] = val;
            }
        }
    }

    /** 灰度降采样：块内**均值**（亮度是线性的，平均没有"编值"问题）。 */
    static void downsampleGray(float[] src, int w, int h, byte[] dst) {
        if (src == null) { java.util.Arrays.fill(dst, (byte) 0); return; }
        final float sx = w / (float) RES, sy = h / (float) RES;
        for (int v = 0; v < RES; v++) {
            final int v0 = Math.round(v * sy), v1 = Math.max(v0 + 1, Math.round((v + 1) * sy));
            for (int u = 0; u < RES; u++) {
                final int u0 = Math.round(u * sx), u1 = Math.max(u0 + 1, Math.round((u + 1) * sx));
                double s = 0;
                int m = 0;
                for (int vv = v0; vv < v1 && vv < h; vv++) {
                    final int row = vv * w;
                    for (int uu = u0; uu < u1 && uu < w; uu++) { s += src[row + uu]; m++; }
                }
                dst[v * RES + u] = (byte) (m > 0 ? Math.round(s / m) : 0);
            }
        }
    }

    /** 有效深度（&gt;0）的中位数；没有就 0。 */
    static float medianPositive(float[] z) {
        final float[] c = new float[z.length];
        int m = 0;
        for (float x : z) if (x > 0f) c[m++] = x;
        if (m == 0) return 0f;
        java.util.Arrays.sort(c, 0, m);
        return c[m / 2];
    }

    // ── 点云（回环 ICP 用）────────────────────────────────────────────────

    /**
     * 从一张 {@link #RES}² 深度图造点云 + 法向（相机系，紧凑数组，3 float/点）。
     *
     * <p>法向用**深度邻域的三维差叉积**（和 {@code Tracker.buildSource} 同一套），
     * 四个邻居必须都有效 —— 少一个就是"编"法向，编出来的法向会把点-面 ICP 带歪。
     * 统一朝相机（{@code n·p > 0} 就取反），否则一半点把 ICP 往反方向推。
     *
     * @param xyz 输出：至少 3·RES² 个 float
     * @param nrm 输出：至少 3·RES² 个 float
     * @return 点数
     */
    static int buildCloud(float[] d, float f, float cx, float cy, float[] xyz, float[] nrm) {
        int m = 0;
        for (int v = 1; v < RES - 1; v++) {
            for (int u = 1; u < RES - 1; u++) {
                final int i = v * RES + u;
                final float z = d[i];
                if (!(z > Z_MIN)) continue;
                final float zl = d[i - 1], zr = d[i + 1], zu = d[i - RES], zd = d[i + RES];
                if (!(zl > Z_MIN && zr > Z_MIN && zu > Z_MIN && zd > Z_MIN)) continue;

                final float x = (u - cx) * z / f;
                final float y = (cy - v) * z / f;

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

                final int o = m * 3;
                xyz[o] = x; xyz[o + 1] = y; xyz[o + 2] = z;
                nrm[o] = nx; nrm[o + 1] = ny; nrm[o + 2] = nz;
                m++;
            }
        }
        return m;
    }

    /** 当前占用内存的粗估（字节）：给交接文档报"手机上花多少"。 */
    long bytes() {
        long b = 0;
        for (int i = 0; i < n; i++) {
            b += (depth[i] != null ? depth[i].length * 4L : 0)
                    + (gray[i] != null ? gray[i].length : 0)
                    + (pose[i] != null ? pose[i].length * 4L : 0);
        }
        return b;
    }
}
