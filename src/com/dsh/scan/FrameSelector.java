package com.dsh.scan;

/**
 * 挑帧：决定"这一帧要不要进地图、给多少权重"。
 *
 * <p>三条兜底：
 * <ol>
 *   <li>分数达到"最近最佳"的 {@link #KEEP_RATIO} ⇒ 融（近优即可）；</li>
 *   <li>视角挪了 {@link #MOVE_MUST_FUSE_M} 或 {@link #MOVE_MUST_FUSE_DEG} ⇒ 必须融
 *       （新区域没人能替代它）；</li>
 *   <li>连着 {@link #MAX_SKIP} 帧没融 ⇒ 强融一帧（防止挑帧挑到地图停止生长）。</li>
 * </ol>
 * 分数 = 内点 / 残差，量纲不重要（只和"最近最佳"比，基准缓慢衰减以跟得上场景变化）。
 *
 * <p>另有"静止重复视角不融"：视角没动（&lt;3 cm / &lt;2°）时每帧带来的是**成片的每帧偏差**，
 * 不是零均值噪声，加权平均消不掉、只会把面糊厚。所以同一个视角最多再精化
 * {@code Stitch.repeatFuseBudget} 次，之后每 {@link #REPEAT_MAX_SKIP} 帧留一个出口。
 * 实测关掉整条（`--no-repeat`）：60 帧地面 RMS 6.6→7.2 mm、倾角 1.63→1.91°、
 * 静止末帧 3.9→4.6 mm，rescan 不变。
 */
final class FrameSelector {

    /** 分数低于"最近最佳"的这个比例 ⇒ 这帧先不融。 */
    static final float KEEP_RATIO = 0.60f;
    /** 视角挪够了就必须融，否则地图永远不长这块。 */
    static final float MOVE_MUST_FUSE_M = 0.03f;
    /**
     * 视角挪够了的**转角**门限（度）。
     *
     * <p>🔴 **2.0 → 0.9（2026-12-14 按实测改）**。原来的 2.0° 正好压在真值逐帧转角中位数
     * **1.93°** 上（SIFT 本质矩阵量出，v14 录制 74 帧）：于是**位姿越准，越容易被判成"没动"**
     * 而被跳掉（那段 60 帧的台架里丢了 21 帧）。
     *
     * <p>0.9 的依据是同一次测量里的双峰：真正"手停住"的那一段（帧 66~73）逐帧只有
     * **0.4~0.7°**，而扫动段是 **1.4~4.4°** —— 0.9 落在两峰之间的谷里，两边都不误判。
     * 位置门限 3 cm 不动（那段逐帧位移中位 14 mm，静止段 &lt; 3 mm）。
     */
    static final float MOVE_MUST_FUSE_DEG = 0.9f;
    /** 连着这么多帧都没融 ⇒ 强融一帧。 */
    static final int MAX_SKIP = 3;
    /** 同一视角最多连跳这么多帧，然后放一帧进去。 */
    static final int REPEAT_MAX_SKIP = 8;

    /** 挑帧结果。{@code skip} 时 {@code why} 是给状态条的短标签。 */
    static final class Pick {
        boolean skip;
        String why;
        boolean sameView;
        int weight;
    }

    private float bestScore;
    private float[] lastFusePose = Icp.identity();
    private int sinceFuse;
    private int repeatFuses;
    private int failRun;

    void reset() {
        bestScore = 0f;
        sinceFuse = 0;
        repeatFuses = 0;
        failRun = 0;
        lastFusePose = Icp.identity();
    }

    /** 连续跳过/失败帧数：限住重定位开销，也是"硬融"出口的依据。 */
    int failRun() { return failRun; }

    /** 记一笔"这一帧没进地图"。 */
    void noteSkip() {
        sinceFuse++;
        failRun++;
    }

    /** 记一笔"这一帧进地图了"。 */
    void noteFuse(float[] pose) {
        sinceFuse = 0;
        failRun = 0;
        System.arraycopy(pose, 0, lastFusePose, 0, 16);
    }

    /**
     * 判这一帧的去留。
     *
     * <p>🔴 {@code bestScore} **每帧都要衰减**，哪怕这一帧被丢；否则场景一变，
     * "最近最佳"会一直挂在旧值上，好帧也被判成不够格。
     */
    Pick decide(boolean hasMap, boolean trackOk, boolean forcedFuse,
                float inlier, float residualMm, float coverage, int stride, float[] prior) {
        final Pick p = new Pick();
        final float score = residualMm > 0f
                ? inlier * 1000f / Math.max(residualMm, 1f) : 0f;
        bestScore = Math.max(score, bestScore * 0.97f);
        final boolean movedEnough = poseMovedEnough(prior);
        final boolean qualityOk = !hasMap || !trackOk || score >= KEEP_RATIO * bestScore;

        final boolean sameView = hasMap && trackOk && !movedEnough;
        if (!sameView) repeatFuses = 0;
        final boolean budgetUsed = sameView && repeatFuses >= Stitch.repeatFuseBudget;
        /**
         * 🔴 "同一视角"还必须**这一片地图已经建过**，否则会把新区域饿死。
         *
         * <p>踩过的坑：上屏门槛提到 minW=3（清鬼点）之后，如果用户慢慢转向**新区域**
         * 而每帧只转 1° 左右（`poseMovedEnough` 的 2° 判据认为"没动"），
         * 这里就会一路 `静` 跳帧 ⇒ 新区域要等 3 次融合才显示，最多 6 秒什么都看不到。
         * 所以：覆盖率低（这一视角地图里还没有）时**不算"同一视角"**，照常融。
         *
         * <p>🔴 **覆盖率必须先还原成"占全图的比例"**（2026-12-14 修）。`Tracker.coverage`
         * 的分母是**实际采样过的像素**，而 raycast 只填 `1/stride²`（stride=2 ⇒ 上限 0.25、
         * stride=4 ⇒ 上限 0.0625）。原来直接拿绝对量比 `MIN_COVERAGE*3 = 0.06`：
         * stride 2 时那是上限的 24%（合理的"新视角"判据），stride 4 时却是上限的 **96%**
         * ⇒ `freshView` 恒为真 ⇒ `stillSkip` 永远不触发，整条"静止重复不融"形同不存在。
         * 乘 `stride²` 之后两个 stride 下口径一致。
         */
        final float covFull = coverage * (float) Math.max(1, stride) * Math.max(1, stride);
        final boolean freshView = !trackOk || covFull < Tracker.MIN_COVERAGE * 3f;
        /**
         * 🔴 **预算用完不等于"永久跳过"**（2026-12-14 修）。
         *
         * <p>原来是 `budgetUsed || sinceFuse < REPEAT_MAX_SKIP`：一旦 `repeatFuses` 到达
         * `repeatFuseBudget`，`budgetUsed` 就恒为真 ⇒ 后半段 `sinceFuse < 8` 的出口**永远
         * 轮不到** ⇒ 同一视角从此一帧不融（"地图停止生长、只有重定位能救"）。
         * 现在两条件同为"最多连跳 8 帧"的出口：`budgetUsed` 只是把下限从 3 提到 8 之外的
         * 那个出口，仍然是**有限的**。
         */
        final boolean stillSkip = sameView && !freshView && Stitch.repeatGuard
                && (budgetUsed ? sinceFuse < REPEAT_MAX_SKIP : sinceFuse < MAX_SKIP);

        if (hasMap && trackOk
                && (stillSkip || (!qualityOk && !movedEnough && sinceFuse < MAX_SKIP))) {
            p.skip = true;
            p.why = stillSkip ? "静" : "挑帧";
            p.sameView = sameView;
            return p;
        }

        if (sameView) repeatFuses++;
        p.sameView = sameView;
        // 按质量给权重：内点高、残差小的帧给 3~4，一般的 1~2。
        // 配上 W_MAX=64：单帧最多把某个体素的平均值拉动 4/68 ≈ 6%，坏帧拉不歪已经建好的表面。
        p.weight = (sameView || forcedFuse || !hasMap) ? 1
                : (inlier >= 0.75f && residualMm <= 12f) ? 3
                : (inlier >= 0.50f && residualMm <= 25f) ? 2 : 1;
        return p;
    }

    /**
     * 视角有没有挪够（相对**上一次融合**的位姿）。
     *
     * <p>位移取相机中心差；转角用 trace(RᵀR)（见 {@link PoseGuard#angleBetween}）。
     */
    private boolean poseMovedEnough(float[] T) {
        final float dx = T[3] - lastFusePose[3];
        final float dy = T[7] - lastFusePose[7];
        final float dz = T[11] - lastFusePose[11];
        if (dx * dx + dy * dy + dz * dz > MOVE_MUST_FUSE_M * MOVE_MUST_FUSE_M) return true;
        return PoseGuard.angleBetween(T, lastFusePose) > MOVE_MUST_FUSE_DEG;
    }
}
