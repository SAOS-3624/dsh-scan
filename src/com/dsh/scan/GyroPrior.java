package com.dsh.scan;

/**
 * 陀螺**软约束**：把「陀螺定死旋转」换成「陀螺只提供方向上的弱偏好」。
 *
 * <h3>要解的东西</h3>
 * <pre>
 *   minimize   Σ ( (p−q)·n )²  +  λ·‖ω − ω₀‖²
 * </pre>
 * ω 是 ICP 解出来的帧间转角（相机系，弧度），ω₀ 是这一帧的陀螺增量，λ 是**在线估**的权重。
 *
 * <h3>为什么不是「用陀螺 / 弃用陀螺」二选一</h3>
 * 真机（书架 #2，62 帧）实测：陀螺每帧 **4.04°**，而管线自己的旋转链每帧只有 **1.13°**，
 * 但把陀螺转角直接灌进先验后 ICP 每帧还要修 **3.22°**、平移 131 mm，位姿整段飞出 5.9 m。
 * 两头都不对：先验定死 ⇒ 那 1°~3° 的差必须由**平移**去凑（远、平、少视差时转角与横移在图像上
 * 几乎等价）；完全不用 ⇒ 每帧独立估转角，噪声把同一块板糊成两层。
 * <b>软约束是唯一能同时成立的写法</b>：数据能定的方向让数据定，数据定不了的方向才由陀螺兜底。
 *
 * <h3>λ 怎么定（可解释、单调、无魔数）</h3>
 * λ 必须和 H 同量纲，否则「多少个点、多远」一变就得重调。所以取
 * <pre>
 *   λ = ρ · sRot ,  sRot = (H_ωxωx + H_ωyωy + H_ωzωz) / 3
 * </pre>
 * sRot 是**数据自己对转动三个方向的平均曲率**：ρ=1 就是「陀螺说一句 = 数据说一句」，
 * ρ≫1 接近定死先验（旧行为），ρ=0 等于完全不用陀螺（旧行为）。
 * ρ 由三个 0~1 的因子相乘，每个因子都有独立读数：
 * <ul>
 *   <li>{@link #qInlier}：内点越高越信陀螺（内点低 ⇒ 对应点本身就不可信，谁也别信）；</li>
 *   <li>{@link #qResidual}：残差越小越信（残差大 ⇒ 数据与地图对不上，正是最需要陀螺兜底的时候？<b>不是</b>：
 *       残差大时连"哪一侧错"都不知道，加硬约束只会把错的先验刻进地图 —— 规格里定的就是这条）；</li>
 *   <li>{@link #qDegen}：退化（{@code weakDof} 大）时降权（规格：退化 ⇒ λ 小）。
 *       注意即便 ρ 小，只要 λ 大过那个方向的 λmin（实测可小到 λmax 的 1e-5），
 *       弱方向仍然由陀螺说了算 —— 这正是它该起作用的地方。</li>
 * </ul>
 * 三个因子逐轮重算（每轮 collect 之后都有新的 rms / 内点），所以 λ 是一条**逐帧逐轮**的曲线，
 * 而不是一个常数。诊断字段：{@link #rel}（ρ）、{@link #absLambda}（λ 的绝对值）、
 * {@link #sRot}（当时的 sRot），三者一起看才能复现。
 *
 * <h3>没有陀螺怎么办</h3>
 * {@code set(null, …)} ⇒ {@link #valid}=false ⇒ Tracker 不加正则项、dT 从单位阵出发，
 * 行为和改动前**逐位一致**（有 {@code -Ddsh.gyroRho=0} 可以当开关复现）。
 */
final class GyroPrior {

    // ═══════════════════ ① 权重参数（都可 -D 覆盖，便于做单变量对照）═══════════════════

    /**
     * ρ 的上限（λ / sRot）。默认 0.3（`-Ddsh.gyroRho`）。
     *
     * <p>默认 **0.3** 是实测选的（见 {@code docs/A-联合估计-20261212.md} 的 λ 曲线与五道门）：
     * ρ≥1 会把"往返扫"的 ATE 从 12.6 打到 14.9~24.5 cm、把 24 帧的 ATE p90 顶到 3.3（门槛 3.0）；
     * ρ=0.3 时五道门里 4 项不劣于改动前（往返扫的接缝还从 58.4 掉到 6.5 mm）。
     * 想更信陀螺就调大（ρ=1 就相当于"陀螺说一句 = 数据说一句"）。
     */
    static final double RHO_MAX = Double.parseDouble(System.getProperty("dsh.gyroRho", "0.3"));

    /** 内点比例低于它就完全不信陀螺（对应点本身没配上）。 */
    static final double IN_LO = 0.40, IN_HI = 0.85;
    /** 残差（米）低于它就完全信陀螺，高于它就完全不信。8 mm ≈ 深度噪声量级；60 mm ≈ 明显没咬住。 */
    static final double RES_LO = 0.008, RES_HI = 0.060;
    /** 退化的降权幅度：weakDof=3 时 ρ 乘 (1−0.7)=0.3。 */
    static final double DEG_DROP = 0.7;

    /**
     * **在线陀螺尺度标定**（默认开）。理由是真机数据（书架 #2）：
     * 陀螺每帧 **4.04°**、管线自己解出的帧间转角每帧 **1.13°** —— 差 3.6 倍，
     * 而且这个比值在整段里很稳（p10/p90 都在 3~4 之间），所以它不是噪声，是**量级偏差**
     * （帧时间戳与陀螺积分区间错配、或轴上多算了一次）。
     *
     * <p>用一个滑动窗口里的**比值中位数**：s = median(|ω_解| / |ω_陀螺|)，限幅
     * {@link #CAL_LO}~{@link #CAL_HI}。软约束的锚点用 s·ω₀，于是"陀螺给方向、数据定量级"。
     * 这一条不引入任何真值：ω_解 就是 ICP 自己解出来的，用的是同一份数据。
     *
     * <p>{@code -Ddsh.gyroCal=0} 可关掉（s 固定 1.0），做单变量对照。
     */
    static final boolean AUTO_SCALE = Boolean.getBoolean("dsh.gyroCal");
    /** 窗口帧数：12 帧 ≈ 4 s（真机 3 fps）。 */
    private static final int CAL_WIN = 12;
    /** 比值限幅：下限 0.2（陀螺最多信 1/5）、上限 1.2（不把陀螺放大）。 */
    static final double CAL_LO = 0.20, CAL_HI = 1.20;
    /** 样本少于这么多帧时用 1.0（还没标定）。 */
    private static final int CAL_MIN = 6;

    // ═══════════════════ ② 状态 ═══════════════════

    /** 陀螺增量（相机系，**度**）；null = 这一帧没有陀螺数据。 */
    float[] omegaDeg;
    /** 该增量对应的弧度（省得每轮转一次）。 */
    final double[] omegaRad = new double[3];
    /** 调用方给的权重提示（0~2，乘到 ρ 上）。 */
    float weightHint;
    boolean valid;

    // ── 诊断（每次 lambda() 更新；给日志/曲线用）──
    double qInlier, qResidual, qDegen;   // 三个因子（各 0~1）
    double rel;                          // ρ = λ / sRot
    double sRot;                         // 本轮的转动曲率基准（H 的对角均值）
    double absLambda;                    // λ 的绝对值（H/g 里真正加上去的那个数）

    /** 在线尺度 s（见 {@link #AUTO_SCALE}）：软约束锚点 = s·ω₀。没标定时是 1.0。 */
    double scale = 1.0;
    /** 诊断：窗口里最新的比值样本（未平滑）。 */
    double lastRatio;

    /**
     * 锚点坐标系：`pre`（默认）= ω₀ 已经在先验里；`abs` = 先验不含 ω₀。
     *
     * <p>为什么要区分：{@link Tracker} 的 ICP 解的是"相对先验位姿"的 δT，
     * 而 raycast/预测深度/尺度对齐**都吃先验位姿**。`abs` 模式下先验比"陀螺指的那个视角"
     * 少转 ω₀，实测（合成 24 帧 2.0→5.3 cm、往返扫 12.6→52.7 cm）伤在 pred 而不是伤在解，
     * 所以默认 `pre`：先验照旧含 ω₀，软约束压的是**残差转角** δ（在先验系里目标 = (s−1)·ω₀）。
     */
    static final boolean ABS_ANCHOR = "abs".equals(System.getProperty("dsh.gyroAnchor", "pre"));

    /** 这一帧陀螺说的转角（度）。 */
    double gyroDeg() {
        if (!valid) return 0.0;
        return Math.toDegrees(Math.sqrt(omegaRad[0] * omegaRad[0]
                + omegaRad[1] * omegaRad[1] + omegaRad[2] * omegaRad[2]));
    }

    /** 软约束的**目标转角**（弧度，第 k 个分量）：锚点在先验系里是多少。 */
    double targetRad(int k) {
        if (!valid) return 0.0;
        return ABS_ANCHOR ? scale * omegaRad[k] : (scale - 1.0) * omegaRad[k];
    }

    private final double[] calRing = new double[CAL_WIN];
    private int calN, calHead;

    /**
     * 记一笔"这一帧**解出来**的总转角"和"陀螺说的"，用于在线尺度标定（见 {@link #AUTO_SCALE}）。
     *
     * @param solvedDeg 解出来的总帧间转角（度，= |ω₀ ⊕ log dT| 的一阶近似）
     * @param gyroDeg   陀螺说的转角（度）
     */
    void observeSolution(double solvedDeg, double gyroDeg) {
        if (!valid || !AUTO_SCALE) return;
        if (!(gyroDeg > 0.5) || !(solvedDeg > 0.05)) return;   // 太小的样本比值没意义
        lastRatio = solvedDeg / gyroDeg;
        calRing[calHead] = lastRatio;
        calHead = (calHead + 1) % CAL_WIN;
        if (calN < CAL_WIN) calN++;
        if (calN < CAL_MIN) { scale = 1.0; return; }
        final double[] a = new double[calN];
        System.arraycopy(calRing, 0, a, 0, calN);
        java.util.Arrays.sort(a);
        scale = Math.max(CAL_LO, Math.min(CAL_HI, a[calN / 2]));
    }

    void reset() {
        omegaDeg = null;
        omegaRad[0] = omegaRad[1] = omegaRad[2] = 0;
        weightHint = 0f;
        valid = false;
        qInlier = qResidual = qDegen = 0;
        rel = sRot = absLambda = 0;
        scale = 1.0;
        lastRatio = 0;
        calN = 0;
        calHead = 0;
    }

    /**
     * 设这一帧的陀螺增量。
     *
     * @param deg        3 个分量（相机系，度）。null / 长度不足 / 含 NaN ⇒ 等于「没有陀螺」
     * @param weightHint 权重提示（0~2）。1 = 正常；0 = 关掉；调用方拿到"这一段陀螺明显不可信"
     *                   的证据时可以给 0.5
     */
    void set(float[] deg, float weightHint) {
        if (deg == null || deg.length < 3
                || !finite(deg[0]) || !finite(deg[1]) || !finite(deg[2])) {
            reset();
            return;
        }
        // 全零也当"没有数据"：0° 的增量说明这一帧陀螺没送来东西，不该拿它当"不许转"
        final float n2 = deg[0] * deg[0] + deg[1] * deg[1] + deg[2] * deg[2];
        if (!(n2 > 1e-8f)) {
            reset();
            return;
        }
        if (omegaDeg == null) omegaDeg = new float[3];
        omegaDeg[0] = deg[0];
        omegaDeg[1] = deg[1];
        omegaDeg[2] = deg[2];
        omegaRad[0] = Math.toRadians(deg[0]);
        omegaRad[1] = Math.toRadians(deg[1]);
        omegaRad[2] = Math.toRadians(deg[2]);
        this.weightHint = Math.max(0f, Math.min(2f, weightHint));
        valid = true;
    }

    /**
     * 算这一轮的 λ（绝对值），并把三个因子记进诊断字段。
     *
     * @param sRotIn 数据对转动的平均曲率（H 的转动对角均值，**加 λ 之前**）
     * @param rmsM   这一轮的 RMS 点到面残差（米）
     * @param inlier 这一轮的内点比例 0~1
     * @param weakDof 这一轮丢了几维平移自由度（0~3）
     * @return λ（和 H 同量纲）；返回 0 表示这一轮不加约束
     */
    double lambda(double sRotIn, double rmsM, float inlier, int weakDof) {
        this.sRot = sRotIn;
        if (!valid || !(sRotIn > 0.0)) { qInlier = qResidual = qDegen = 0; rel = 0; absLambda = 0; return 0.0; }

        qInlier = clamp01((inlier - IN_LO) / (IN_HI - IN_LO));
        // 残差越小越信：RES_LO 处 =1，RES_HI 处 =0（注意 rmsM 越小越好）
        qResidual = clamp01((RES_HI - rmsM) / (RES_HI - RES_LO));
        qDegen = 1.0 - DEG_DROP * clamp01(weakDof / 3.0);

        rel = RHO_MAX * (double) weightHint * qInlier * qResidual * qDegen;
        absLambda = rel * sRotIn;
        return absLambda;
    }

    /**
     * 当前 dT 的转角与**校准后的锚点**差多少（**度**）—— 这是"ICP 到底改动了陀螺多少"的唯一读数。
     * 比 {@code |log dT|} 有意义得多：后者在联合估计里是**总帧间转角**（真机那一段 4°），
     * 会把"这一帧本来就要转 4°"误读成"先验错了 4°"。
     */
    float deviationDeg(float[] T) {
        if (!valid || T == null || T.length < 16) return 0f;
        final double[] rv = new double[3];
        rotVec(T, rv);
        double s2 = 0;
        for (int k = 0; k < 3; k++) {
            final double d = rv[k] - targetRad(k);
            s2 += d * d;
        }
        return (float) Math.toDegrees(Math.sqrt(s2));
    }

    /** 这一帧**解出来**的总转角（度）：pre 锚点下是 ω₀+δ，abs 锚点下就是 δ。给在线尺度用。 */
    double solvedTotalDeg(float[] T) {
        if (!valid || T == null || T.length < 16) return 0;
        final double[] rv = new double[3];
        rotVec(T, rv);
        double s2 = 0;
        for (int k = 0; k < 3; k++) {
            final double d = ABS_ANCHOR ? rv[k] : rv[k] + omegaRad[k];
            s2 += d * d;
        }
        return Math.toDegrees(Math.sqrt(s2));
    }

    // ═══════════════════ ③ 小工具（纯函数，供 Tracker / Stitch 复用）═══════════════════

    /**
     * 4×4（行优先）旋转部分的**旋转向量** log(R)：轴 × 角（弧度），写进 out[0..2]。
     * 小角度用 atan2 形式，1e-9 附近不发散（{@code Imu.angleDeg} 同一套数学）。
     */
    static void rotVec(float[] T, double[] out) {
        final float r00 = T[0], r01 = T[1], r02 = T[2];
        final float r10 = T[4], r11 = T[5], r12 = T[6];
        final float r20 = T[8], r21 = T[9], r22 = T[10];
        final double sx = r21 - r12;      // R21−R12
        final double sy = r02 - r20;      // R02−R20
        final double sz = r10 - r01;      // R10−R01
        final double s = 0.5 * Math.sqrt(sx * sx + sy * sy + sz * sz);
        final double c = 0.5 * (r00 + r11 + r22 - 1.0);
        final double th = Math.atan2(s, c);
        if (s < 1e-12) {                  // 0 或 180°：0 就取 0；180° 无法定轴，按 0 处理（不会出现）
            out[0] = out[1] = out[2] = 0.0;
            return;
        }
        final double k = th / (2.0 * s);
        out[0] = sx * k;
        out[1] = sy * k;
        out[2] = sz * k;
    }

    /**
     * 3×3（行主序 9 个 float）→ 旋转向量（**度**）。给 {@code Stitch} 的接线用：
     * <pre>
     *   float[] w0 = GyroPrior.deltaToOmegaDeg(PoseGuard.rotDelta(prior, priorHint));
     *   tracker.setGyroPrior(w0, 1f);
     * </pre>
     */
    static float[] deltaToOmegaDeg(float[] R9) {
        if (R9 == null || R9.length < 9) return null;
        final float[] T = new float[16];
        T[0] = R9[0]; T[1] = R9[1]; T[2] = R9[2];
        T[4] = R9[3]; T[5] = R9[4]; T[6] = R9[5];
        T[8] = R9[6]; T[9] = R9[7]; T[10] = R9[8];
        T[15] = 1f;
        final double[] rv = new double[3];
        rotVec(T, rv);
        return new float[]{(float) Math.toDegrees(rv[0]),
                (float) Math.toDegrees(rv[1]),
                (float) Math.toDegrees(rv[2])};
    }

    private static double clamp01(double v) {
        return v < 0 ? 0 : (v > 1 ? 1 : v);
    }

    private static boolean finite(float v) {
        return !Float.isNaN(v) && !Float.isInfinite(v);
    }
}
