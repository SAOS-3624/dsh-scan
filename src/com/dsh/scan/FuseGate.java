package com.dsh.scan;

/**
 * 融合闸门：**像素闸**（和地图预测 + 四邻比）、**块闸**（委托 {@link Tsdf#gateBlocks}）、
 * **已建立体素保护**的判据。
 *
 * <p>三道闸挡的是不同的东西：
 * <ol>
 *   <li>像素闸挡**零星的坏像素**（轮廓、遮挡）—— 挡不住"自己跟自己一致的系统性错值"；</li>
 *   <li>块闸挡**整帧的一小块错位**（一个整帧内点率只能要么全融、要么全丢）；</li>
 *   <li>已建立保护挡**低置信度帧拖动既有表面**（只有视野内的像素会更新，
 *       重叠区被拖走、非重叠区留在原地 ⇒ 中间出现剪切）。</li>
 * </ol>
 */
final class FuseGate {

    /** 像素闸：和已建图预测 / 四邻差超过 {@code 3μ} 的像素不参与融合。 */
    private static final float PIX_MU = 3f;
    private final byte[] gate;
    /** 本帧被像素闸挡掉的采样比例（0~1），给状态条看。 */
    private float lastGatedPct;

    FuseGate(int n) {
        this.gate = new byte[n * n];
    }

    byte[] pixels() { return gate; }

    float gatedPct() { return lastGatedPct; }

    /**
     * 给每个像素打 {@code 0} 或"本帧权重"。
     *
     * <p>四邻比挡的是轮廓像素（前景背景在同一像素里打架，TSDF 最容易在这长出"贴在物体边上的
     * 幽灵面"）；和预测比挡的是"这一帧算错了/新露出的表面"。{@code pred == null}（首帧、硬融、
     * ICP 大改过位姿）时只做四邻比。
     */
    void buildPixels(float[] d, int w, int h, float[] pred, float mu, int wFrame) {
        final float thr = PIX_MU * mu;
        final int n2 = w * h;
        int nd = 0;
        for (int i = 0; i < n2; i++) {
            final float z = d[i];
            if (!(z > 0)) { gate[i] = 0; continue; }
            final int x = i % w;
            boolean bad = false;
            if (x > 0)      { float q = d[i - 1]; if (q > 0 && Math.abs(z - q) > thr) bad = true; }
            if (!bad && x + 1 < w) { float q = d[i + 1]; if (q > 0 && Math.abs(z - q) > thr) bad = true; }
            if (!bad && i >= w)    { float q = d[i - w]; if (q > 0 && Math.abs(z - q) > thr) bad = true; }
            if (!bad && i + w < n2) { float q = d[i + w]; if (q > 0 && Math.abs(z - q) > thr) bad = true; }
            if (!bad && pred != null) {
                float p = pred[i];
                if (p > 0 && Math.abs(z - p) > thr) bad = true;
            }
            gate[i] = (byte) (bad ? 0 : wFrame);
            if (bad) nd++;
        }
        lastGatedPct = nd / (float) n2;
    }

    /**
     * 块闸。
     *
     * <p>🔴 必须**每帧都调**（哪怕 {@code pred == null}）：它同时负责清 {@code bpass} 许可表，
     * 漏调会让上一帧的"拒绝"残留到这一帧——"某些块莫名其妙永远不长"。
     *
     * <p>三种情况传 null（全放行）：首帧（没有地图可比）、硬融（位姿不可信，门限让开会把
     * "连丢 10 帧"的出口堵死）、ICP 大改过位姿（{@code lastPred} 是 ICP 之前那个位姿打的，
     * 拿它判会把被修好的帧整片拒掉）。
     */
    void gateBlocks(Tsdf tsdf, float[] d, int w, int h, float f, float cx, float cy,
                    float[] pose, int stride, float[] pred) {
        tsdf.gateBlocks(d, w, h, f, cx, cy, pose, stride, pred, gate);
    }

    /**
     * 只有"高内点 + 低残差 + ICP 几乎没改位姿"的帧，才允许**改动已经建立的表面**；
     * 其余帧只能往空体素里长新东西。
     *
     * <p>判据用帧权重配合 ICP 修正量，而不是单看 inlier（inlier 会虚高）。
     * 实测关掉这条（所有帧都能拖动既有表面）：60 帧 ATE 2.9/9.5 → 4.0/11.9 cm、
     * 存活 96%→88%，rescan 接缝 2.7→46.8 mm。
     */
    static boolean hold(int frameW, float corrDeg, float corrMm) {
        return !(frameW >= 3 && Math.abs(corrDeg) <= 0.5f && Math.abs(corrMm) <= 10f);
    }
}
