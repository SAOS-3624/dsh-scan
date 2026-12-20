package com.dsh.scan;

/**
 * 位姿可信度守卫：先验提示的合理性、单帧物理上限、以及"这张预测深度还作不作数"。
 *
 * <p>这一层不看残差，只看**物理可能**。原地转镜头时平移不可观测，ICP 会在零空间里
 * 随便跑而内点率依然很高 —— 残差/内点都拦不住，只能拦物理上限。
 */
final class PoseGuard {

    /**
     * 单帧位移的物理上限（米）。可用 `-Ddsh.maxT` 覆盖（台架 A/B 用）。
     *
     * <p>0.12 → **0.05**：0.12 m 是按"4 帧/秒 × 0.5 m/s 走得很快"定的，
     * 但用户实际是**站在原地转镜头**（真机实测逐帧图像位移 ~15 px ≈ 3°，位移很小）。
     * 于是 0.12 m 等于允许 ICP 把"转动"当成"横移"解出来（远、平、少视差时两者不可区分），
     * 实测每帧修出 110 mm 平移、位姿飞出 5.9 m。
     * **最终取 0.05（2026-12-12 晚定）**：真机书架 #2 背板 57.6 → **48.3 mm**（−16%），
     * 24/60/静止/天花板四道台架门不变；代价是合成"来回扫"从 12.6 → **28.7 cm**
     * （那个场景每帧真的走 5 cm，被误杀 —— 是**我的合成场景**与用户实际动作不符，
     * 不是真机退步）。用户是站在原地转镜头，一帧走不到 5 cm，所以按真机取 0.05。
     */
    static float MAX_FRAME_T = Float.parseFloat(System.getProperty("dsh.maxT", "0.05"));
    /** 离线 A/B 用：把单帧位移上限改成别的值（`tools/replay/Refilter --maxT`）。 */
    static void setMaxFrameT(float m) { MAX_FRAME_T = m; }
    /** 单帧转角的物理上限（度）：15° ≈ 4 帧/秒 × 60°/s。 */
    /** 单帧转角上限（度）。v0.11.6 起改成可调（离线 A/B 用）。 */
    static float MAX_FRAME_R = Float.parseFloat(System.getProperty("dsh.maxR", "3"));

    static void setMaxFrameR(float deg) { MAX_FRAME_R = deg; }
    /**
     * 陀螺先验的接受上限（度）：只允许"和上一帧相差 &lt; 25°"的提示。
     * 轴向/符号一旦映射错，先验就是错的，会主动把地图拧歪——宁可不转，不要转错。
     */
    static final float PRIOR_MAX_DEG = 25f;
    /**
     * 块闸的"预测还作数"判据：ICP 对位姿的修正超过这个量，{@code lastPred}
     * （ICP 之前那个位姿打的）就不再代表这一帧，块门限必须让开。
     *
     * <p>1.5°/40 mm 取在 {@code Tsdf.BLOCK_INLIER_MU}（30 mm）和"3° 错位在 2 m 处 ≈105 mm"
     * 之间：比门限本身的容差略宽，避免"被 ICP 修好了也判不过"。
     */
    static final float POSE_TRUST_DEG = 1.5f, POSE_TRUST_MM = 40f;

    private PoseGuard() {}

    /** 先验提示是否可用（只比旋转）。 */
    static boolean priorAcceptable(float[] prior, float[] hint) {
        return angleBetween(prior, hint) <= PRIOR_MAX_DEG;
    }

    /** 单帧修正量是否在物理可能范围内。超出 ⇒ 判"没咬住"，不要采纳。 */
    static boolean physicallyPossible(float corrDeg, float corrMm) {
        return Math.abs(corrMm) <= MAX_FRAME_T * 1000f && Math.abs(corrDeg) <= MAX_FRAME_R;
    }

    /** 块闸用的预测是否仍然代表这一帧（未跟踪成功的帧不看修正量）。 */
    static boolean predStillValid(boolean trackOk, float corrDeg, float corrMm) {
        return !trackOk
                || (Math.abs(corrDeg) <= POSE_TRUST_DEG && Math.abs(corrMm) <= POSE_TRUST_MM);
    }

    /**
     * 两个位姿之间的**旋转增量**（相机系，3×3，行主序）：{@code R_prev^T · R_new}。
     * 用于"等速转动"外推：下一帧的先验旋转 = 当前旋转 ∘ 这个增量。
     */
    static float[] rotDelta(float[] prev, float[] now) {
        float[] d = new float[9];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                float acc = 0;
                for (int q = 0; q < 3; q++) acc += prev[q * 4 + r] * now[q * 4 + c];
                d[r * 3 + c] = acc;
            }
        }
        return d;
    }

    /**
     * 两个位姿之间只比旋转差（度）：{@code trace(R1ᵀ·R2)}。
     *
     * <p>不能用 ypr 分量差：pitch 大时三个分量不独立，算出来的角度能差 5 倍
     * （实测 dRot=4.87° 算成 22.9°）。
     */
    static float angleBetween(float[] a, float[] b) {
        float t = 0;
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) t += a[r * 4 + c] * b[r * 4 + c];
        }
        float c0 = Math.max(-1f, Math.min(1f, (t - 1f) * 0.5f));
        return (float) Math.toDegrees(Math.acos(c0));
    }

    /** 两个位姿之间的平移差（米）。周期性重定位的"防呆"上限要用它。 */
    static float dist(float[] a, float[] b) {
        final float dx = a[3] - b[3], dy = a[7] - b[7], dz = a[11] - b[11];
        return (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
}
