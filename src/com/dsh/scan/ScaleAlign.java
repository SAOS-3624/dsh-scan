package com.dsh.scan;

/**
 * 尺度：首帧几何定标、逐帧分块对齐、以及"这一帧的单目和地图差多少"的诊断。
 *
 * <p>s 是**倒数尺度**：{@code Z = 1/(s·inv)}。绝对尺度只能在首帧用地面几何定一次
 * （{@link MonoScale#solveGroundScale}），之后整段冻结 —— 地图反推的 s 对 s 是恒等映射，
 * 靠它"收敛"只会随机游走。
 *
 * <p>冻结之后仍然要做的是**每帧分块尺度对齐**：单目网络每帧的整体偏差 ε 是成片的
 * （一片墙整体偏前、旁边偏后），零均值噪声能靠加权平均消掉，整体偏差不能。
 * 实测关掉这一步：24 帧 ATE 2.0→11.1 cm、路径压到 0.62×，rescan 接缝 2.7→110.8 mm。
 */
final class ScaleAlign {

    /** 尺度诊断的残差门限：超过它说明这帧单目和地图不一致（被挡/纯色），诊断量不可信。 */
    static final float RMS_MAX = 0.10f;
    /** 冻结后地图反推的 s 与当前 s 偏离超过这个比例就记日志（打 `s!` 标记），**不改 s**。 */
    static final float SCALE_REJECT = 0.04f;
    /**
     * 分块对齐的增益。默认 **0.68 而不是 1.0**：{@code k = median(预测/本帧深度)} 里混着相机
     * 自己的帧间位移，全量乘回去等于把这一帧的位移也吃掉 ⇒ 地图不前进、路径被压短。
     * 三档实测（60 帧）：0.6 → ATE 4.6 cm/倾角 1.88°；0.68 → 4.1/1.75；1.0 → 5.7/1.68。
     */
    static final float SCALE_GAIN = 0.68f;
    /** 分块数：8×8 在 320² 上每块 40×40 px，样本够且不至于碎。 */
    static final int KB = 8;
    /**
     * 每帧尺度对齐的限幅。可用 `-Ddsh.kLimit` 覆盖（台架 A/B 用）。
     *
     * <p>🔴 4% 是照着"仿真里网络每帧抖 1.5%"定的，**真机远远不止**：书架那段每帧中位深度
     * 是 2.64 2.62 2.52 2.55 2.50 2.66 2.77 2.83 **3.34 3.43 3.47 3.47 3.48** 3.37 2.93 2.41
     * —— 整帧尺度在 **±18%** 地"呼吸"（p90 相对跳变 17.5%）。限幅 4% 只修掉四分之一，
     * 剩下的 14% 被 ICP 当成"相机前后移动"去解释，于是每帧修出 13~27 cm 平移、位姿飞出 5.9 m。
     * **这是"乱扭"的最终根因**（比陀螺那一条更底层）。
     */
    static final float K_LIMIT = Float.parseFloat(System.getProperty("dsh.kLimit", "0.04"));
    /** 中位数缓冲（每帧复用）。 */
    private static final float[] RS_BUF = new float[60000];

    private final float[] kMap = new float[KB * KB];
    private final float[] kSmooth = new float[KB * KB];
    /** 本帧全局对齐系数（1 = 没动）与块间极差（大 = 偏差是成片的）。 */
    float lastKf = 1f, lastSpread = 0f;

    /**
     * 首帧几何定标：{@code s = 地面垂距 / 相机高度}。找不到可信地面就保持传入的 s。
     *
     * <p>只接受"和调用方先验同量级"（±3 倍）的结果：防止把桌面/天花板当地面时解出离谱的 s
     * 把首帧地图整个废掉。
     */
    float firstFrame(float[] inv, int w, int h, float f, float cx, float cy, float s) {
        if (!Stitch.groundScale) return s;
        final float sGeo = MonoScale.solveGroundScale(inv, w, h, f, cx, cy, MonoScale.CAMERA_HEIGHT_M);
        if (!(sGeo > 0)) return s;
        final float s0 = s > 0 ? s : 1f;
        /**
         * 🔴 接受窗口 3× → 2.5×（v0.11.4）。
         *
         * <p>地面定标假设"相机在地面上方 1.5 m"。扫书架时它会把**书架板**当成地面：
         * 书架板其实只在相机下方 0.3 m，解出来会把深度放大 1.5/0.3 = **5 倍**
         * ⇒ sGeo 只有真值的 1/5。默认起点（v0.11.4 起 TARGET_Z=0.35，离真值很近）下
         * 这种伪造解落在窗口外 ⇒ 被拒。窗口取 2.5×：既挡得住书架板，
         * 又给"真拍到地面但距离估得不准"留了余量。
         */
        return (sGeo > s0 / 2.5f && sGeo < s0 * 2.5f) ? sGeo : s;
    }

    /**
     * 诊断：地图反推的 s 与当前 s 的偏离（只记不改）。
     *
     * <p>这个数不是"s 该往哪走"，而是"这一帧的 inv 和地图差了多少"——主要成分是每帧尺度
     * 抖动 ε（台架 σ≈3%），其次是遮挡/外点。解不可信时返回 0。
     */
    float deviation(float[] inv, Raycast rc, int w, int h, float s) {
        final float sNew = MonoScale.solve(inv, rc, w, h);
        if (sNew > 0 && MonoScale.lastRms < RMS_MAX && MonoScale.lastCount > 500) {
            return sNew / s - 1f;
        }
        return 0f;
    }

    /**
     * **分块**尺度对齐：把画面切成 {@link #KB}×{@link #KB} 块，每块各估一个
     * {@code k = median(地图预测 / 本帧深度)}，双线性插值到每个像素，把这一帧缩回去。
     *
     * <p>整帧一个 k 只能消掉**全局**偏差；真实单目误差是成片的，换一帧又换位置，
     * 平均不掉、只会把面糊厚（台架加进成片偏差后，早期点存活率 91%→47%）。
     *
     * <p>块内样本 &lt;25 的块退回"有值块的均值"；k 图做两遍 3×3 平滑，否则块边界有台阶
     * （视觉上就是"补丁"）。{@code lim = 1.5μ} 之外的深度差不参与估计（那是遮挡/错值）。
     */
    void alignBlocks(float[] d, float[] pred, int w, int h, float f, float cx, float cy, float mu) {
        lastKf = 1f;
        lastSpread = 0f;
        final float lim = 1.5f * mu;
        final float[] buf = RS_BUF;
        int nValid = 0;
        float gmin = 9f, gmax = 0f;
        for (int by = 0; by < KB; by++) {
            final int y0 = by * h / KB, y1 = (by + 1) * h / KB;
            for (int bx = 0; bx < KB; bx++) {
                final int x0 = bx * w / KB, x1 = (bx + 1) * w / KB;
                int n = 0;
                for (int y = y0; y < y1; y++) {
                    final int row = y * w;
                    for (int x = x0; x < x1; x++) {
                        final float z = d[row + x];
                        final float p = pred[row + x];
                        if (!(z > 0.05f) || !(p > 0.05f)) continue;
                        if (Math.abs(z - p) > lim) continue;
                        if (n < buf.length) buf[n++] = p / z;
                    }
                }
                if (n >= 25) {
                    java.util.Arrays.sort(buf, 0, n);
                    float k = buf[n / 2];
                    if (k < 1f - K_LIMIT) k = 1f - K_LIMIT;
                    if (k > 1f + K_LIMIT) k = 1f + K_LIMIT;
                    k = 1f + SCALE_GAIN * (k - 1f);
                    kMap[by * KB + bx] = k;
                    if (k < gmin) gmin = k;
                    if (k > gmax) gmax = k;
                    nValid++;
                } else {
                    kMap[by * KB + bx] = 0f;      // 0 = 这块没数据，靠平滑补
                }
            }
        }
        if (nValid < KB * KB / 3) return;   // 支撑太少（地图还没盖到），这一帧不动
        float mean = 0f;
        int cnt = 0;
        for (int i = 0; i < kMap.length; i++) if (kMap[i] > 0f) { mean += kMap[i]; cnt++; }
        mean /= cnt;
        for (int i = 0; i < kMap.length; i++) if (kMap[i] <= 0f) kMap[i] = mean;
        for (int pass = 0; pass < 2; pass++) {
            for (int y = 0; y < KB; y++) {
                for (int x = 0; x < KB; x++) {
                    float sum = 0f;
                    int c = 0;
                    for (int dy = -1; dy <= 1; dy++) {
                        final int yy = y + dy;
                        if (yy < 0 || yy >= KB) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            final int xx = x + dx;
                            if (xx < 0 || xx >= KB) continue;
                            sum += kMap[yy * KB + xx];
                            c++;
                        }
                    }
                    kSmooth[y * KB + x] = sum / c;
                }
            }
            System.arraycopy(kSmooth, 0, kMap, 0, kMap.length);
        }
        final float scaleX = (KB - 1) / (float) Math.max(1, w - 1);
        final float scaleY = (KB - 1) / (float) Math.max(1, h - 1);
        for (int y = 0; y < h; y++) {
            final float fy = y * scaleY;
            final int y0 = (int) fy;
            final int y1 = Math.min(KB - 1, y0 + 1);
            final float ty = fy - y0;
            final int row = y * w;
            for (int x = 0; x < w; x++) {
                final float z = d[row + x];
                if (!(z > 0f)) continue;
                final float fx = x * scaleX;
                final int x0 = (int) fx;
                final int x1 = Math.min(KB - 1, x0 + 1);
                final float tx = fx - x0;
                final float k00 = kMap[y0 * KB + x0], k10 = kMap[y0 * KB + x1];
                final float k01 = kMap[y1 * KB + x0], k11 = kMap[y1 * KB + x1];
                final float k = (k00 * (1 - tx) + k10 * tx) * (1 - ty) + (k01 * (1 - tx) + k11 * tx) * ty;
                d[row + x] = z * k;
            }
        }
        lastKf = mean;
        lastSpread = gmax - gmin;
    }
}
