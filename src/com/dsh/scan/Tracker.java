package com.dsh.scan;

import java.util.Arrays;

/**
 * Tracker —— **帧到图**（frame-to-model / scan-to-map）位姿跟踪。
 *
 * <p>移植自 {@code dsh-play-now/packages/visual/tracking-map.mjs::ModelTracker.track}，已实测。
 *
 * <h3>帧到图 vs 帧到帧（一句话）</h3>
 * 帧到帧把当前帧对上**上一帧**，单步只错一丁点但误差**累乘**（实测 56 m 漂 6.5 m）；
 * 帧到图把当前帧对上**整张 TSDF 地图**，每帧重新咬住地图，误差**不累乘**。
 *
 * <h3>每帧流程（顺序不能反）</h3>
 * <pre>
 *   先验 T0 ──raycast──→ D_pred ──反投影──→ 目标点云 A（T0 的相机系）
 *   实拍 depth ──────反投影──────────→ 源点云 B（真实相机系）
 *                          ↓
 *              ICP(B → A) = δT（δT 把"真实相机系"搬到"T0 相机系"）
 *                          ↓
 *              T_new = T0 ∘ δT
 * </pre>
 *
 * <p>🔴 <b>必须先用旧地图跟踪、再融合这一帧</b>。反过来等于拿"刚被自己污染的模型"验证自己，
 * 那就是自我确认（PC 端 {@code tsdf.js::consistency} 的同一条警告）。
 *
 * <h3>这里踩过并已绕开的坑（方案 §4）</h3>
 * <ol>
 *   <li><b>位姿复合的平移要跟着转</b>：{@code t_new = R0·td + t0}。只乘 R 不换 t 的表现是
 *       "转对了但不往前走"，而 {@code t_new = t0 + td} 会在有旋转时把位移甩到错方向。</li>
 *   <li><b>raycast 点云的相机系坐标就是 {@code (xc·Z, yc·Z, Z)}</b>，不要再乘 right/up/fwd。
 *       那是"把世界系的三个相机轴当成相机系的坐标轴"。yaw=pitch=0 时两者恰好相近，
 *       正对墙的小测试能过；真实朝向下点全跑到相机背后（实测差 3 m，ICP 一个内点都配不上）。</li>
 *   <li><b>raycast 法向用 TSDF 梯度</b>（解析、比有限差分稳），再 {@code Rᵀ} 旋回相机系，
 *       并**统一翻成朝相机**（{@code n·p>0} 就取反）。否则一半点把 ICP 往反方向推。</li>
 *   <li><b>复合顺序</b>：世界←这帧 = (世界←先验)·(先验←这帧)，写成反过来第一帧看不出来，
 *       一有旋转全程歪。</li>
 * </ol>
 *
 * <p>ICP 的数学和 {@link Icp} 完全一致（point-to-plane：投影找对应 → 残差 {@code (p−q)·n}
 * → 雅可比 {@code [(p×n)ᵀ, nᵀ]} → 解 6×6），只是点云来源从 {@link Frame} 的顶点图换成了点云，
 * 所以不能直接调 {@link Icp#align}（它吃的是 Frame，而且找对应用的是像素索引）。
 */
final class Tracker {

    /** 上次 ICP 的 RMS 点到面残差（**毫米**）。大 ⇒ 位姿可疑，调用方应当丢弃这帧或重定位。 */
    float residualMm;

    /** 上次 ICP 的内点比例 0~1（投影进画面 + 找到目标像素 + 残差在门限内 的比例）。 */
    float inlier;

    /**
     * 上次 raycast 的**命中率**（地图覆盖了这个视角多少）。
     *
     * <p>这个数和 {@link #inlier} 必须分开看，它们是两种完全不同的"失败"：
     * <ul>
     *   <li><b>coverage 低</b>（&lt; 2%）：地图**没覆盖**这个视角 —— 刚转身、走进没扫过的区域。
     *       这时 ICP 没跑起来是**正常**的，位姿只能靠 IMU+上一帧，融合**必须照做**，
     *       否则地图永远长不出新区域。</li>
     *   <li><b>coverage 高但 inlier 低</b>：ICP 咬过了、和地图**对不上** —— 说明要么这张地图
     *       是歪的、要么这一帧深度是错的。这时融合就是往已经歪的地方再糊一层，
     *       **必须扔掉这一帧**（这是"面饼"的真凶，见 Stitch 里的注释）。</li>
     * </ul>
     */
    float coverage;

    /**
     * 上一帧**最后一次迭代**的 Hessian 条件数 {@code λmax/λmin}（**未加阻尼**的 H）。
     *
     * <p>为什么要它：只看 {@link #residualMm} / {@link #inlier} 分不出"解对了"和"沿平面滑走了"——
     * 台架 t4 里注入 5°/8°/12° 转角，转角误差 0.1~0.2°、inlier 0.92、rms 22 mm，
     * 但位置沿墙滑了 135/259/404 mm，三项指标全都"正常"。条件数才是这个失败模式的指纹：
     * 平面为主时 λmin 比 λmax 小好几个数量级。
     *
     * <p>调用方可以直接拿去写日志/状态条（Stitch、MainActivity 那边自己接，本类只负责填）。
     */
    float condNumber;

    /**
     * 上一帧**丢了几个自由度**（H 的弱约束方向里，落在平移子空间的那几个）。
     *
     * <p>0 = 这一帧 6 自由度全有观测（有角点/圆柱这类非平面特征）；
     * 1~3 = 平面/单面墙为主，这些方向上的位移**观测很弱**；先验还没对上时才会被投影掉
     * （见 {@link #projectWeak} 与 {@link #WEAK_ROT_GUARD}）。
     * 数值越大，这一帧的位姿越只能靠先验顶着，调用方应当更保守（少融、别拿它当重定位基准）。
     */
    int weakDof;

    /**
     * 诊断：最近一次迭代的 6 个特征值，**升序**（{@code eig[5] = λmax}），来自未加阻尼的 H。
     * 台架直接读它标定阈值；业务代码不用。
     */
    final double[] eig = new double[6];

    /**
     * 诊断：{@code eig} 对应的特征向量，{@code evec[j][k]} = 第 j 个特征向量的第 k 个分量。
     * 分量含义和 ξ 一致：{@code 0..2 = ωx,ωy,ωz}（弧度），{@code 3..5 = tx,ty,tz}（米）。
     */
    final double[][] evec = new double[6][6];

    private final Tsdf tsdf;

    // ── 参数 ────────────────────────────────────────────────────────────────
    /**
     * raycast 像素步长（**动态**，见 {@link #adaptStride}）。
     *
     * 2 ⇒ 320² 打 25.6k 根光线；3 ⇒ 11.4k。raycast 是 track 里最贵的一步，
     * 而真机上"帧率"比"精度"更要命：2.1 fps 时手持帧间转 21°、移 20 cm，
     * ICP 的 0.10 m 对应门限**物理上接不住**，怎么调都得失败 ⇒ 地图出现好几层。
     * 把帧率提上去、让帧间差变小，比把 ICP 调准更管用。
     */
    private int rayStride = 2;
    /** 源点云采样步长（同样动态）。2 ⇒ 320² 约 25.7k 点；3 ⇒ 11.4k。 */
    private int srcStride = 2;

    /**
     * 陀螺软约束（见 {@link GyroPrior}）。**每帧由调用方设一次**，没设 = 没有陀螺 = 旧行为。
     *
     * <p>语义：ICP 解出来的帧间转角 ω（相机系）被一个二次项 {@code λ‖ω−ω₀‖²} 拉向陀螺增量 ω₀，
     * 而不是像原来那样「先把 ω₀ 乘进先验、再让 ICP 去修」。区别在于**平移**：
     * 旧写法里先验转错的每一度都必须由 ICP 用平移去凑（远、平、少视差时两者在图像上几乎等价），
     * 于是每帧修出 13 cm；新写法里转角与平移是**同一个正规方程里一起解**的，谁的信息更强谁赢。
     */
    private final GyroPrior gyro = new GyroPrior();

    /**
     * 陀螺软约束的**锚点坐标系**：`pre`（默认）= ω₀ 已经在先验里；`abs` = 先验不含 ω₀。
     * 见 {@link GyroPrior#ABS_ANCHOR} 与 track 里 ④-0 的推导。
     */
    private static final boolean ABS_ANCHOR = GyroPrior.ABS_ANCHOR;
    /** 在线尺度标定只收内点 ≥ 此值的帧（60%：真机书架段 p50 内点 66.9%，能收到大半）。 */
    private static final float CAL_MIN_INLIER = 0.60f;

    /**
     * 设这一帧的陀螺增量（**软约束**的锚点）。
     *
     * @param omegaDeg   3 个分量，相机系，**度**（`Imu.applyTo` 消费掉的那个增量）。
     *                   null ⇒ 这一帧不用陀螺，行为与改动前逐位一致
     * @param weightHint 权重提示 0~2（1 = 正常；0 = 关）。详见 {@link GyroPrior#set}
     */
    void setGyroPrior(float[] omegaDeg, float weightHint) {
        gyro.set(omegaDeg, weightHint);
    }

    /** 诊断：本帧是否真的用了陀螺软约束。 */
    boolean gyroUsed;
    /** 诊断：本帧最后一轮的 ρ = λ / sRot（0 = 没用；≫1 = 接近定死先验）。 */
    double lastGyroRho;
    /** 诊断：本帧最后一轮的 λ 绝对值（与 H 同量纲）。 */
    double lastGyroLambda;
    /**
     * 诊断：ICP 把这一帧的转角**改动了陀螺多少**（度）。
     * 注意它**不是** {@code |log dT|} —— 后者在联合估计里是总帧间转角（真机那一段 4°/帧），
     * 拿它当"先验错了多少"会把"本来就该转 4°"读成"先验错了 4°"。
     */
    float lastGyroDevDeg;

    /**
     * ICP 自己解出的**修正量**（相对先验）：转角（度）/ 平移（毫米）。
     *
     * <p>这是验"陀螺仪先验到底帮了忙还是帮了倒忙"的唯一读数：把 IMU 给的那一帧转角
     * 和这里的修正量并排看 ——
     * <ul>
     *   <li>IMU 对：修正量**远小于**实际转动（它已经预先把大部分转过去了）；</li>
     *   <li>IMU 符号反：修正量 ≈ **两倍**实际转动（先验往反方向掰了 1 倍，ICP 要掰回来 2 倍）；</li>
     *   <li>IMU 没起作用：修正量 ≈ 实际转动（和没有先验一样）。</li>
     * </ul>
     */
    float lastCorrDeg, lastCorrMm;
    /**
     * ICP 迭代次数。可用 `-Ddsh.iters` 覆盖（台架 A/B 用）。
     * 实测 5 次已经收敛，再多只涨耗时。
     *
     * <p>真机实测（`tools/replay/FuseOnly`）：用录制位姿把 30 帧融成一张图，木背板 **58.7 mm**；
     * 只融**最后 8 帧**同样位姿却只有 **4.0 mm** ⇒ 板厚主要来自**慢漂移**（整段约 5 cm），
     * 不是每帧噪声。漂移只能靠"每帧把位姿解得更狠一点"或"对着地图重定位"来压。
     */
    private static final int ITERS = Integer.getInteger("dsh.iters", 5);
    /**
     * 对应点残差门限（米）——**由粗到细**，每轮迭代收紧一次。
     *
     * <p>🔴 为什么不能是常数（真机实测，2026-12-11 23:57，nova 11）：
     * 帧 973~975 用户挥了一下手（IMU 报 20.9°/46.4°/29.7° 每帧），此后 **inlier 恒为 0、
     * 连续 80 帧没恢复**。原因不是陀螺仪，是**帧间平移 0.3~0.5 m**：
     * 硬门限 0.10 m 把**所有**对应点都判成"对不上"⇒ `used < MIN_USED` ⇒ 直接 fail ⇒
     * 位姿再也不前进 ⇒ 下一帧差得更多 ⇒ **永久卡死**（只能重启）。
     *
     * <p>修法就是标准 ICP 的 coarse-to-fine：第 1 轮用 0.50 m 的大网把远点收进来，
     * 后面每轮收紧（0.50 → 0.25 → 0.15 → 0.10 → 0.10）。大网只用来"找到方向"，
     * 最后两轮仍然是 0.10 m 的严门限，所以静态精度不变。
     */
    private static final float MAX_RESIDUAL =
            Float.parseFloat(System.getProperty("dsh.maxResidual", "0.10"));
    /**
     * 逐轮收紧的粗→细门限是否启用（`-Ddsh.coarseGate=0` 一键关掉，恒用 {@link #MAX_RESIDUAL}）。
     *
     * <p>任务 A 的排查用：只跑"正常帧"时这三级大网（0.50/0.25/0.15）会把**远处的错对应**
     * 也收进来，而真运动只有 5 mm —— 先把网收到 0.10 看它是不是被错对应拖走的。
     */
    private static final boolean COARSE_GATE = !"0".equals(System.getProperty("dsh.coarseGate", "1"));
    /** 第 it 轮迭代用的残差门限（米）。 */
    private static float residualGate(int it) {
        if (!COARSE_GATE) return MAX_RESIDUAL;
        switch (it) {
            case 0: return 0.50f;
            case 1: return 0.25f;
            case 2: return 0.15f;
            default: return MAX_RESIDUAL;
        }
    }
    /** 当前轮的门限平方（热循环里只比较这个，省一次乘）。 */
    private float lim2 = MAX_RESIDUAL * MAX_RESIDUAL;
    /** 诊断（{@link #probeDiag}）：本轮投影命中 / 被颜色闸挡掉 / 被残差门限挡掉的点数。 */
    private int dbgProj, dbgRejColor, dbgRejGate;
    /** 诊断（{@link #probeDiag}）：本轮**带符号**的残差和（平均后 ≈ 系统性的法向偏差，而不是噪声）。 */
    private double dbgSumR;
    /** 当前轮的单步上限（米 / 弧度）：粗阶段放宽，细阶段回到常量。 */
    private float stepT = MAX_STEP_T, stepR = MAX_STEP_R;
    /** 本帧是不是复用了调用方的 raycast（见 track(...,shared)）。 */
    private boolean reusedRc;
    /** raycast 最远距离（米）。单目深度有效带上界也是 8 m，再远打了也没人用。 */
    private static final float T_MAX = 8f;
    /** 命中率低于这个值 ⇒ 地图没覆盖这个视角（刚转身、退回没扫过的区域），不跟踪。
     *  包级可见：Stitch 要靠它区分"没覆盖"（该融）和"咬不住"（不该融）。 */
    static final float MIN_COVERAGE = 0.02f;
    /** 内点少于此值直接判失败。`-Ddsh.minUsed` 可覆盖（任务 A 排查用）。 */
    private static final int MIN_USED = Integer.getInteger("dsh.minUsed", 200);
    /** 内点比例低于此值 ⇒ 这帧和地图对不上（遮挡、动的东西、尺度跳了）。 */
    private static final float MIN_INLIER = 0.20f;
    /** 单步位移/转角夹紧（每迭代）。点-面残差对"平面映到平面"完全不敏感，
     *  不夹紧时 ICP 会沿着地面/柱面滑到很远的假极小（PC 实测能滑到 dyaw≈179°）。 */
    private static final float MAX_STEP_T =
            Float.parseFloat(System.getProperty("dsh.maxStepT", "0.10"));
    private static final float MAX_STEP_R = 0.0524f;   // 3°/迭代
    /** 最终闸门：5 次迭代最多 0.5 m / 15°，超过说明先验崩了，宁可丢帧也不插错位姿。 */
    private static final float MAX_DT = Float.parseFloat(System.getProperty("dsh.maxDt", "0.5"));
    /** 单帧转角闸门（度）。同 {@link #MAX_DT}，台架可 -Ddsh.maxDeg=5 收紧做 A/B。 */
    private static final float MAX_DEG = Float.parseFloat(System.getProperty("dsh.maxDeg", "20"));
    /** 投影后半空间裁剪：变换后 z 小于它就算跑到相机背后了。 */
    private static final float Z_BEHIND = 0.20f;

    // ── 退化检测阈值（**实测标定**，标定过程见 docs/退化检测-20261212.md）──────────
    /**
     * 弱约束判据之一：{@code λ_j/λmax <} 此值。
     *
     * <p><b>实测标定</b>（Bench t9，320²、噪声 σ=2.5mm·Z²、场景 1 = 地面+两面墙+箱子）：
     * <table border="1">
     *   <tr><th>状态</th><th>λmin/λmax</th><th>cond</th></tr>
     *   <tr><td>0° 解对了（稳态）</td><td>1.6e-2 ~ 2.7e-2</td><td>37 ~ 62</td></tr>
     *   <tr><td>3° 先验偏差（第 1 轮，瞬时）</td><td>7.7e-4</td><td>1295</td></tr>
     *   <tr><td>5/8/12/16° 沿墙滑走</td><td>6.4e-4 ~ 1.9e-3</td><td>530 ~ 1570</td></tr>
     * </table>
     * "必须判弱"的上界 2.5e-3、"不许判弱"的下界 1.6e-2，两者几何中点 6.3e-3；
     * 取 5e-3 落在平台中央，两侧各有 ≥2 倍余量。端点敏感性实测：2.5e-3 与 1e-2 的
     * 5°/8°/12° 位移误差也都在验收线内（8.3/3.2/3.4 mm 与 3.7/3.2/12.0 mm），所以结论不靠这个数
     * 的第二位有效数字。
     */
    private static final double WEAK_RATIO = 5e-3;
    /**
     * 弱约束判据之二：特征向量必须**落在平移子空间**（{@code v[3..5]} 的平方和 ≥ 此值）。
     *
     * <p>0.5 ⇒ "平移分量比转动分量多"，即纯平移或平移为主的混合方向。
     * 依据（同一批 t9 数据）：被判弱的那些方向，平移权重实测 **0.75~0.99**（近乎纯 tx）；
     * 而转动为主的向量（哪怕它是最小的那一个）平移权重 ≤ **0.34**。0.5 取这两簇的中点。
     * <p>为什么**不**处理转动为主的弱方向：绕平面法向的转动、绕视线轴的滚转在平面上也退化，
     * 但投影掉转动会让"转对了还是没转对"这件事也失去读数，而实测转角本来就准（0.1~0.2°），
     * 没必要动它 —— 只掐真正会滑走的平移。
     */
    private static final double WEAK_TRANS_W = 0.5;

    /**
     * ④-c 的**转角守卫**：本轮解出的转角大于它（**度**）时，才认为"先验还没对上、
     * 对应点仍有偏"，于是压掉弱方向；否则弱方向就是真运动，放它走。
     *
     * <p>🔴 为什么"一律压掉"是错的（2026-12-12 的欠跟踪，见 docs/位姿欠跟踪-20261212.md）：
     * 这个走廊场景里 tx 的 λ 只有 λmax 的 1/200~1/1300，**每帧**都被判"弱"，
     * 于是真实存在的 20~55 mm 横移被抹成 3 mm，24 帧真走 82 cm、估只走 43 cm。
     * 逐轮打印证明 ξ 本身是对的（45 mm 每轮反复重现），是被这一步削掉的 ——
     * 属于诊断里的 (b)，不是 (a) 解得小、也不是 (c) 欠收敛。
     *
     * <p>为什么弱方向可以信：λ 小只说明"这一维被 24k 个点约束得松"，不等于"没有观测"。
     * 噪声 15 mm、λ=200 时 tx 的标准差约 1 mm。逐轮打印里那个 45 mm 在五轮里**一模一样**，
     * 说明它来自 g（数据），不是被噪声放大出来的。反证：把投影关掉，
     * 24 帧 ATE 从 7.2/34.7 cm 掉到 3.4/9.1 cm，60 帧从 54.2/60.6 掉到 7.9/11.1。
     *
     * <p>那什么时候真的该压：台架 t4 注入 5° 时，ICP 会把**转角误差**当成横移补偿
     * （5° × 1.4 m ≈ 122 mm），那是假解 —— 它的指纹就是"本轮转角很大"。
     * 所以判据用**转角**而不是残差：残差在弱方向上本来就是平的（λ 小），
     * 实测 5°/8°/12° 的假解只让 rms 变好 0.03%~2.5%，而真横移是 25%~43%，
     * **带噪声时更是只剩 0.1%~3.8%**，和假解完全重叠 ⇒ 残差判不了这个案子，转角能。
     *
     * <p>标定：1.0°~3.0° 是一段平台（24 帧 ATE 3.0~3.4 / 8.9~9.1 cm，t4 的 5/8/12° 全不变），
     * 取中间 1.5°。0.75° 才开始掉（5.6/10.3）—— 因为 SelfTest 有些帧的正常转角就有 0.9°。
     * 物理含义：4 fps 手持的帧间转角本来就在 1° 上下，超过 1.5° 说明先验确实没对上。
     *
     * <p>逐帧**粘住**（{@link #weakGuard}）：一旦本帧任一轮触发，后面几轮也一律压。
     * 不粘的话 t4 的 5/8/12° 会在后几轮（转角回到 1° 以下）把横移放进来，
     * 实测 3.9/3.1/2.0 → 8.4/11.1/18.6 mm。
     */
    private static final double WEAK_ROT_GUARD = Math.toRadians(
            Double.parseDouble(System.getProperty("dsh.weakRotDeg", "1.5")));

    /**
     * 诊断开关：逐轮打印每一轮解出的 ξ（6 个分量）、用到的对应点数、是否被夹紧/投影。
     *
     * <p>为什么要它（2026-12-12 定位"欠跟踪"）：只看 {@link #lastCorrMm}（累积修正量的模）
     * 分不清三种完全不同的失败 —— ① 解出来的 ξ 本身就小（门限/对应点问题）；
     * ② ξ 被 {@link #clampStep} 夹掉；③ ξ 被 {@link #projectWeak} 投影掉。
     * 三者在日志里长得一模一样，必须把**夹紧/投影之前**的 ξ 逐轮打出来才能分辨。
     *
     * <p>用系统属性（`-Ddsh.dbgIter=1`）开关而不是加字段，是为了**不碰 SelfTest**：
     * 自证工具那份代码一个字都不许动。
     */
    private static final boolean DBG_ITER = Boolean.getBoolean("dsh.dbgIter");
    /** 已跟踪的帧号（仅诊断打印用）。 */
    private static int dbgFrame;

    /**
     * 重定位选解时"rms 算同一档"的相对容差（见 {@link #isBetter}）。
     *
     * <p>标定依据（Bench t6/t4 实测）：同一帧、不同起点之间，正确解的 rms 落在 19.8~20.6 mm，
     * 而"沿墙滑走 260 mm"的解是 22.1~22.8 mm（差 8~11%）。取 5% 让"完全同档"的候选互相竞争，
     * 又不会把明显更差的解当成平局。台架 t6 的 5/12/20° 是这条的回归闸门。
     */
    private static final float RMS_TIE = 0.05f;


    // ── 复用缓冲（不每帧 new 大数组）───────────────────────────────────────
    private int bw, bh;             // 缓冲当前对应的分辨率，变了才重建
    private float[] tv, tn;         // 目标顶点图 / 法线图（T0 相机系，按像素索引，3 float/像素）
    private byte[] tok;             // 目标像素有效标记
    private float[] sv, sn;         // 源点云（真实相机系，紧凑，3 float/点）
    private int sn0;                // 源点个数
    /**
     * 本帧深度的**逐像素**法向（相机系，朝相机）。由 {@link #buildDepthNormals} 填
     * （只在 {@code NORMALS=2/3} 时调用），{@link #buildTarget} 按像素取 —— 
     * 这就是"目标法向来自本帧深度"。
     */
    private float[] pn;
    private byte[] pok;
    /**
     * 🔴 **颜色一致性闸**（v0.11.6，用户要求："对齐可以用上点的颜色嘛"）。
     *
     * <p>为什么：平面场景里点-面残差对沿平面的位移完全不敏感，ICP 会把"盒子正面"和
     * "背板"错配成同一点，一路滑走。颜色是**唯一不依赖几何**的判据 ——
     * 地图上这个点是什么颜色、这一帧这个点是什么颜色，对不上就不算对应点。
     *
     * <p>{@code tcol} 按目标像素索引（地图颜色），{@code spix} 记每个源点来自哪个像素
     * （用来查本帧颜色），{@code srgb} 是本帧的 ARGB（可为 null ⇒ 闸门自动关掉）。
     */
    private int[] tcol;
    private int[] spix;
    private int[] srgb;
    /** 颜色闸开关（默认开）与亮度差门限（0~255）。 */
    static boolean colorGate = true;
    static int COLOR_GATE_LUMA = 45;

    // ── 任务 A（2026-12-13）：目标点云法向来源 ──────────────────────────────
    /**
     * 目标点（地图侧）的法向从哪来。**默认 1 = 改动前逐位一致**。
     *
     * <ol>
     *   <li><b>1</b>：{@link Tsdf#gradient}（世界系梯度 → 旋回相机系）。现状。</li>
     *   <li><b>2</b>：**本帧实拍深度图**的邻域三维差叉积（{@link #buildSource} 已经算过，
     *       按像素索引复用）。帧到图时两帧位姿只差几毫米，同一像素上的表面法向几乎相同，
     *       而本帧深度是**稠密的真表面**，不会像单帧 TSDF 那样退化成视线方向。</li>
     *   <li><b>3</b>：两者按 {@link #NORMALS_FUSE_W} 加权融合（各自先翻成朝相机再混）。</li>
     * </ol>
     *
     * <p>走**系统属性**而不是构造参数，是为了让 `Refilter` 一行不改就能 A/B：`-DicpNormals=2`。
     */
    static int NORMALS = Integer.getInteger("icpNormals", 1);
    /** 融合时 TSDF 梯度占的权重（只在 {@code NORMALS==3} 用）。0.5 = 各一半。 */
    static float NORMALS_FUSE_W = Float.parseFloat(System.getProperty("icpNormalFuseW", "0.5"));

    /**
     * 台架诊断：逐轮打印"残差 / 内点 / 被门限拒掉的点数"（{@code IcpProbe} 直接置 true）。
     *
     * <p>为什么要单独一个开关：{@link #DBG_ITER} 打的是 ξ 的**修正量**，
     * 它回答"解出来多少"，但回答不了"数据到底告诉 ICP 什么" ——
     * 残差和内点数才是"目标法向对不对"的读数。
     */
    static boolean probeDiag = false;
    /** 诊断：本次 track 目标法向与视线的夹角（度，均值）；-1 = 没量。 */
    float tgtNormRadialDeg = -1f;
    /** 诊断：本次 track 目标法向与本帧深度法向的夹角（度，均值）；-1 = 没量。 */
    float tgtNormVsSrcDeg = -1f;
    /** 诊断：本次 track 目标点里法向来自 TSDF 梯度的个数 / 来自本帧深度的个数。 */
    int tgtNormGrad, tgtNormDepth;
    /** 诊断：本次 track 实际跑了多少轮迭代（提前收敛会少）。 */
    int lastIters;
    private final float[] dT = new float[16];     // 累积增量 δT
    private final float[] expM = new float[16];    // exp(ξ) 的临时矩阵
    private final float[] tmpM = new float[16];    // 矩阵乘的临时矩阵
    private final double[] H = new double[36];
    private final double[] g = new double[6];
    /**
     * 🔴 7 自由度（把每帧深度尺度 ρ 当第 7 个未知量一起解）的路不要走：它和沿光轴平移
     * 在单帧里不可分（正对的面：放大 z 1% 和沿 z 移 1%·z 是同一张深度图），每帧从
     * "没有速度的先验"出发会把真实前进吃掉一部分，实测 60 帧 ATE 从 2.9 cm 线性长到 33.6 cm。
     * 每帧的整体尺度抖动由 {@link ScaleAlign} 的分块对齐消。
     */
    private final double[] eigA = new double[36];
    private final float[] grad = new float[3];     // TSDF 梯度的输出缓冲
    private final double[] dbgXi = new double[6];   // 诊断：夹紧/投影之前的 ξ（DBG_ITER 才写）
    private final double[] rvTmp = new double[3];    // 陀螺软约束：dT 的旋转向量（每轮重算）
    private double sumSq;                          // collect() 的残差平方和
    /** 本帧是否已判出"先验还没对上"（见 {@link #WEAK_ROT_GUARD}）；逐帧粘住，不逐轮回摆。 */
    private boolean weakGuard;

    Tracker(Tsdf tsdf) {
        this.tsdf = tsdf;
    }

    /**
     * 正常路径是否也用"粗门限起步"（默认 false，由台架/仿真决定）。
     *
     * <p>细门限（0.10 m）在"帧间差只有几厘米"时精度最好；但它对**欠收敛**很敏感：
     * 先验差 5 cm 时，投影找对应点会配错，ICP 每轮只修回一部分，多帧之后轨迹被"压扁"。
     * 这个开关就是用来量"起步就宽松"值不值得的。
     */
    boolean alwaysCoarse;

    /**
     * 把这一帧"吸附"到地图上。
     *
     * @param depth    实拍前向深度（米，0 = 无效），长度 w·h
     * @param w,h      分辨率
     * @param f,cx,cy  内参（像素）
     * @param TwcPrior 先验位姿，世界←相机，4×4 **行优先**（IMU 旋转 + 上一帧位置，必须已进收敛域）
     * @return T_new = T0 ∘ δT（4×4 行优先，新数组）。失败时返回 <b>先验位姿的拷贝</b>，
     *         并把 {@link #inlier} 置低 —— 调用方看 inlier/residualMm 决定要不要融这一帧。
     */
    float[] track(float[] depth, int w, int h, float f, float cx, float cy, float[] TwcPrior) {
        return trackImpl(depth, w, h, f, cx, cy, TwcPrior, alwaysCoarse, null);
    }

    /**
     * 复用调用方已经打好的 raycast（**同一先验位姿**下）。
     *
     * <p>🔴 为什么值得专门开一个口子：`Stitch` 为了锚定尺度已经用先验位姿打过一次
     * `tsdf.raycast`，`track` 内部又打一次 —— 真机实测这一段的耗时 **108 ms**，
     * 比整个 ICP（62 ms）还贵，**每帧白烧一次全图 raycast**。
     * 两处参数不同（stride / tMax）时会各自退化成"自己打"（靠 {@link Raycast#stride} 对齐）。
     */
    float[] track(float[] depth, int w, int h, float f, float cx, float cy,
                  float[] TwcPrior, Raycast shared) {
        return trackImpl(depth, w, h, f, cx, cy, TwcPrior, alwaysCoarse, shared);
    }

    /**
     * **粗门限**版跟踪：对应点门限从 0.50 m 起步逐轮收紧。
     *
     * <p>只在"细门限已经失败"之后才用（见 {@link #trackRelocalize} 与 Stitch）：
     * 台架实测（T4/T6）—— 大平移（200/300 mm）从"滑走 104/183 mm"救到 **3.6/6.0 mm**；
     * 但对**大转角**（16°+）它会直接判失败（inlier 0），而细门限反而会给出"看起来还行、
     * 实际偏 400 mm"的解。两种失败模式各有各的用处，所以**谁先谁后不能反**：
     * 正常帧走细的（精度高），细的失败了才退粗的（能救）。
     */
    float[] trackCoarse(float[] depth, int w, int h, float f, float cx, float cy, float[] TwcPrior) {
        return trackImpl(depth, w, h, f, cx, cy, TwcPrior, true, null);
    }

    /** 本帧的 ARGB（给颜色闸用；null = 闸门自动关掉）。由调用方在 track 之前设。 */
    private int[] srcRgb;

    /** 设本帧颜色（{@link Stitch} 在 track 之前调）。 */
    void setSourceRgb(int[] rgb) { srcRgb = rgb; }

    private float[] trackImpl(float[] depth, int w, int h, float f, float cx, float cy,
                              float[] TwcPrior, boolean coarsePass, Raycast shared) {
        this.reusedRc = false;
        if (DBG_ITER) dbgFrame++;
        weakGuard = false;
        residualMm = 0f;
        inlier = 0f;
        coverage = 0f;
        condNumber = 0f;
        weakDof = 0;
        tgtNormRadialDeg = -1f;
        tgtNormVsSrcDeg = -1f;
        gyroUsed = gyro.valid;
        lastGyroRho = 0;
        lastGyroLambda = 0;
        lastGyroDevDeg = 0f;

        if (TwcPrior == null || TwcPrior.length < 16) return Icp.identity();
        if (depth == null || w < 16 || h < 16 || !(f > 0)) return fail(TwcPrior);
        if (tsdf == null) return fail(TwcPrior);

        ensure(w, h);
        srgb = srcRgb;

        // ① 用**旧地图** + 先验位姿，问"从这里应该看到什么"
        //    调用方已经用**同一个先验**打过就复用（见 track(...,shared) 的注释），否则自己打
        final boolean reuse = shared != null && shared.depth != null && shared.hit != null
                && shared.depth.length >= w * h && shared.hit.length >= w * h;
        Raycast rc = reuse ? shared : tsdf.raycast(TwcPrior, f, cx, cy, w, h, T_MAX, rayStride);
        this.reusedRc = reuse;
        if (rc == null || rc.depth == null || rc.hit == null || rc.depth.length < w * h || rc.hit.length < w * h) {
            return fail(TwcPrior);
        }

        int hits = 0;
        for (int i = 0, n = w * h; i < n; i++) if (rc.hit[i]) hits++;
        coverage = hits / (float) (w * h);
        if (hits < (int) (w * h * MIN_COVERAGE)) return fail(TwcPrior);   // 地图没覆盖这个视角

        // ② 先建**源**点云（这一帧的实拍深度）：它的逐像素法向是目标法向的备选来源（见 NORMALS）
        buildSource(depth, f, cx, cy, w, h);
        // ②b 逐像素法向图（全分辨率）：只有换了法向来源才需要，默认路径不付这个钱
        if (NORMALS != 1) buildDepthNormals(depth, f, cx, cy, w, h);
        // ② 目标点云：从 rc 的有效像素反投影，法向见 {@link #NORMALS}
        final int tgt = buildTarget(rc, TwcPrior, f, cx, cy, w, h);
        if (tgt < MIN_USED || sn0 < MIN_USED) return fail(TwcPrior);

        // ④ ICP：δT 从单位阵出发，5 轮"找对应 → 解 6×6 → 左乘更新"
        setIdentity(dT);
        /**
         * ④-0 **联合估计的起点**。
         *
         * <p>两种锚点坐标系，用 `-Ddsh.gyroAnchor` 选（默认 pre，理由见 GyroPrior 的注释与文档）：
         * <ul>
         *   <li>{@code pre}（默认）：调用方**已经把 ω₀ 乘进先验**（Stitch 现状就是这样），
         *       δT 从单位阵出发，约束 {@code λ‖δ‖²} —— 在先验系里陀螺的目标转角恰好是 0；</li>
         *   <li>{@code abs}：先验里**没有** ω₀，δT 从 {@code exp(ω₀)} 出发，约束 {@code λ‖ω−ω₀‖²}。</li>
         * </ul>
         * 两者的代价差在**raycast**：abs 模式下先验位姿比"陀螺指的那个视角"少转 ω₀，
         * 目标点云/预测深度都从错开 ω₀ 的视角打出来。实测（见 docs/A-联合估计-20261212.md）
         * abs 在合成 24 帧把 ATE 从 2.0 打到 5.3、往返扫从 12.6 打到 52.7 ——
         * 伤在 pred（尺度对齐/像素闸都吃它），不是伤在解。
         */
        if (gyroUsed && ABS_ANCHOR) {
            final double[] w0 = new double[6];
            w0[0] = gyro.targetRad(0);
            w0[1] = gyro.targetRad(1);
            w0[2] = gyro.targetRad(2);
            exp(w0, dT);                    // 纯旋转，平移 0（陀螺只说转角，不说走了多远）
        }
        int used = 0;
        lastIters = 0;
        for (int it = 0; it < ITERS; it++) {
            final float gateR = coarsePass ? residualGate(it) : MAX_RESIDUAL;
            lim2 = gateR * gateR;
            /**
             * 粗阶段允许更大的一步（0.15 m / 4°），否则 0.5 m 的帧间差要 5 轮 ×0.10 m 才追得上，
             * 而每轮都要重新找对应点。细阶段回到 0.10 m / 3°。
             */
            if (coarsePass && it < 2) { stepT = 0.15f; stepR = 0.0698f; } else { stepT = MAX_STEP_T; stepR = MAX_STEP_R; }
            used = collect(w, h, f, cx, cy, false);
            if (probeDiag) {
                final double rmsNow = used > 0 ? Math.sqrt(sumSq / used) : -1;
                System.out.printf(java.util.Locale.US,
                        "    it%d gate%.2fm used%5d proj%5d 拒门限%5d 拒颜色%5d rms%7.2fmm"
                                + " 均值%+7.2fmm inl%5.2f"
                                + " | 目标法向 梯度%5d 本帧%5d 与视线%5.1f° 与本帧%5.1f°%n",
                        it, Math.sqrt(lim2), used, dbgProj, dbgRejGate, dbgRejColor,
                        rmsNow * 1000.0, used > 0 ? dbgSumR / used * 1000.0 : 0.0,
                        dbgProj > 0 ? used / (float) dbgProj : 0f,
                        tgtNormGrad, tgtNormDepth, tgtNormRadialDeg, tgtNormVsSrcDeg);
            }
            if (used < MIN_USED) return fail(TwcPrior);

            // 对称矩阵：把上三角镜像下来
            for (int r = 0; r < 6; r++) for (int c = r + 1; c < 6; c++) H[c * 6 + r] = H[r * 6 + c];

            /**
             * ④-b **退化检测**：对**未加阻尼**的 H 做特征分解。
             *
             * <p>必须在加阻尼之前：λ 阻尼是 (1+1e-4)·diag，它把弱方向往 0 推，同时把谱一起糊了；
             * 拿加过阻尼的 H 判"哪个方向弱"= 用被污染的证据判案。
             *
             * <p>θ 的物理含义：点-面残差 {@code r = (p−q)·n} 只看得见**法向**上的差，
             * 平面场景里"沿面滑"对 r 完全不可见 ⇒ 那个方向的 λ 只剩噪声/边角几何贡献，
             * 比 λmax 小好几个数量级。这就是"转 θ 和滑 d 给出同一张深度图"在 H 上的样子。
             */
            eigenSym6(H);
            condNumber = condOf(eig);
            weakDof = countWeak();

            /**
             * ④-b2 **陀螺软约束：λ‖ω − ω₀‖²**（见 {@link GyroPrior}）。
             *
             * <p>加在**特征分解之后、阻尼之前**：
             * <ul>
             *   <li>之后：{@link #condNumber}/{@link #weakDof} 必须看**没被 λ 污染**的数据 H，
             *       否则"这一帧退化了没有"这个读数会被先验自己填平；</li>
             *   <li>之前：λ 必须参与求解，否则它只是个日志里的数字。</li>
             * </ul>
             *
             * <p>ω 取的是**当前 dT 的总转角** log(R_dT)（起点已经是 ω₀），
             * 于是这个二次项拉住的是"整帧转了多少"，不是"这一轮又挪了多少"：
             * 每轮重新线性化，等价于对最终解加一个锚（而不是对步长加摩擦）。
             * 梯度项写成 λ(ω₀−ω)：正规方程是 {@code (H+Λ)ξ = g + λ(ω₀−ω)}，
             * 解出来的 ξ 再被 clampStep/projectWeak 削过，下一轮重新按新的 ω 算。
             */
            if (gyroUsed) {
                final double rmsNow = used > 0 ? Math.sqrt(sumSq / used) : 9.0;
                final float inlNow = sn0 > 0 ? used / (float) sn0 : 0f;
                final double lamRot = gyro.lambda((H[0] + H[7] + H[14]) / 3.0, rmsNow, inlNow, weakDof);
                lastGyroRho = gyro.rel;
                lastGyroLambda = lamRot;
                if (lamRot > 0.0) {
                    GyroPrior.rotVec(dT, rvTmp);
                    for (int k = 0; k < 3; k++) {
                        H[k * 6 + k] += lamRot;
                        g[k] += lamRot * (gyro.targetRad(k) - rvTmp[k]);
                    }
                }
            }

            // 阻尼：地面/单面墙本来就欠约束，不加阻尼时退化方向会被噪声放大成几十米的平移
            final double lam = 1e-4;
            for (int k = 0; k < 6; k++) H[k * 6 + k] *= (1.0 + lam);
            final double[] xi = solve6(H, g);
            if (xi == null) break;                  // 奇异 ⇒ 保留已经走到的 dT

            /* 诊断快照：夹紧/投影**之前**的 ξ，用来分辨"解得小"和"被削掉"（见 DBG_ITER） */
            if (DBG_ITER) System.arraycopy(xi, 0, dbgXi, 0, 6);

            /**
             * ④-c **弱约束方向：只在"先验还没对上"时才压掉，平常让数据说话**。
             *
             * <p>判据是**本轮的转角**（见 {@link #WEAK_ROT_GUARD} 的推导与标定），
             * 不是残差 —— 弱方向上残差本来就是平的，rms 分不出"真横移"和"转角的假补偿"。
             * 触发后**逐帧粘住**：本帧后面几轮也一律压，否则 t4 的 5/8/12° 会在后几轮把横移放进来。
             */
            if (projectWeakDof && weakDof > 0) {
                final double wn = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
                if (wn > WEAK_ROT_GUARD) weakGuard = true;
                if (weakGuard) projectWeak(xi);
                if (DBG_ITER) System.out.printf(java.util.Locale.US,
                        "      [k%2d it%d] 弱方向 ω%5.2f° %s%n",
                        dbgFrame, it, Math.toDegrees(wn), weakGuard ? "→ 投影(本帧已触发)" : "→ 保留");
            }
            clampStep(xi);

            if (DBG_ITER) dbgPrint(it, used, xi);
            exp(xi, expM);
            mul(tmpM, expM, dT);                        // dT ← exp(ξ)·dT（ξ 在目标相机系里）
            System.arraycopy(tmpM, 0, dT, 0, 16);
            lastIters = it + 1;

            final double step = Math.abs(xi[0]) + Math.abs(xi[1]) + Math.abs(xi[2])
                    + Math.abs(xi[3]) + Math.abs(xi[4]) + Math.abs(xi[5]);
            if (step < 1e-5) break;                     // 收敛
        }

        // ⑤ 量"配上没有"：rms / 内点比例是位姿可不可信的唯一信号
        used = collect(w, h, f, cx, cy, true);
        if (used < MIN_USED || inlier < MIN_INLIER) return fail(TwcPrior);

        // ⑥ 修正量本身也是信号：几厘米/几度正常，几十厘米说明先验崩了
        float dt = (float) Math.sqrt(dT[3] * dT[3] + dT[7] * dT[7] + dT[11] * dT[11]);
        float tr = dT[0] + dT[5] + dT[10];
        float deg = (float) Math.toDegrees(Math.acos(clamp((tr - 1f) * 0.5f, -1f, 1f)));
        /**
         * 有陀螺时对外报的是**相对陀螺的偏差**，不是总转角。
         *
         * <p>下游拿 {@link #lastCorrDeg} 做的是「这一帧 ICP 改了多少」的判断
         * （块闸 {@code predStillValid} 1.5°、体素保护 {@code hold} 1°/10 mm、
         * 陀螺可信度统计），而联合估计里 {@code |log dT|} 是**总帧间转角**
         * （真机那一段 4°/帧，本来就该转这么多）—— 拿它当"修正量"会让
         * 块闸/体素保护全部误判成"这帧没咬住"。
         */
        lastGyroDevDeg = gyroUsed ? gyro.deviationDeg(dT) : deg;
        lastCorrDeg = lastGyroDevDeg;
        lastCorrMm = dt * 1000f;

        /**
         * ⑥b **在线尺度标定**：把"这一帧解出来的总转角"和"陀螺说的"记一笔（见 {@link GyroPrior#AUTO_SCALE}）。
         *
         * <p>只收高内点的帧：内点低说明这一帧本来就没咬住，它的转角不该拿去给陀螺定标
         * —— 这是"判据的样本不能只取通过判据的样本"的反面：**定标的样本必须是干净的**。
         */
        if (gyroUsed && inlier >= CAL_MIN_INLIER) gyro.observeSolution(gyro.solvedTotalDeg(dT), gyro.gyroDeg());

        // 物理上限看**总运动**（陀螺再准也不能让一帧走 0.5 m / 转 20°）
        if (dt > MAX_DT || deg > MAX_DEG) return fail(TwcPrior);

        /**
         * 🔴 **弱自由度高时，总平移修正要收紧**（等价于原来那条"单帧总修正信任域"）。
         *
         * <p>台架 T4 的判据最干净：往先验里注入 5°/8°/12° 转角误差，看 ICP 能不能修回来。
         * 没有这条限制时，ICP 会用**一个平移**去补偿转角误差（"假解"），实测滑
         * 8.4 / 41.2 / **85.9 mm**；有了它（`weakDof ≥ 1` 时总平移 ≤ {@link #WEAK_DOF_MAX_T}）
         * 才回到 3~4 mm 的量级。
         *
         * <p>只在 `weakDof ≥ 1` 时收紧：那正是"平移约束不足、ICP 可以随便滑"的情形；
         * 正常场景（`weakDof=0`）不受影响，走路时该走多远走多远。
         *
         * <p>🔴 **有陀螺软约束时这条闸门必须让开**（{@code gyroUsed}）：它成立的前提是
         * 「转角由先验定死，所以剩下的一切位移都只能是横移假解」。联合估计里转角是**可解的**，
         * 真机书架那段每帧真的走 5 cm、总转角 4°，按这条一刀切会**每帧都判失败**
         * （实测：开着它 62 帧里 36 帧 `跳·离谱`，背板 57.6 mm；让开后见文档的 λ 曲线）。
         * 它要防的那种"用平移凑转角"，现在由 λ 项在正规方程里按住 —— 一个机制不能上两次。
         */
        // 只在"同时在大改转角"时才收紧：正常走路每帧本来就该走 5 cm，一刀切会把正常帧全拒掉
        // （实测：单看 weakDof，24 帧 ATE 从 2.0 劣化到 6.6 cm）。
        if (!gyroUsed && weakDof >= 1 && deg > FALSE_SOL_DEG && dt > WEAK_DOF_MAX_T) return fail(TwcPrior);

        if (probeDiag) {
            System.out.printf(java.util.Locale.US,
                    "    ⇒ δT=(%+.1f,%+.1f,%+.1f)mm |t|%6.1fmm 转角%5.2f° rms%6.2fmm inl%5.2f cond%7.0f weak%d%n",
                    dT[3] * 1000, dT[7] * 1000, dT[11] * 1000, dt * 1000, deg, residualMm, inlier,
                    condNumber, weakDof);
        }

        // ⑦ 复合：T_new = T0 ∘ δT
        return composePose(TwcPrior, dT);
    }

    /**
     * 按上一帧耗时**自适应步长**，目标单帧 track ≤ 110 ms。
     *
     * <p>为什么值得：真机上 3D 视图的帧率是整条链路的瓶颈，而帧率直接决定"帧间差"——
     * 2.1 fps 时手持帧间转 21°、移 20 cm，ICP 的 0.10 m 对应门限**物理上接不住**，
     * 参数怎么调都会失败。粗一档换来帧率翻倍，得到的往往比失去的多。
     *
     * <p>回涨有滞后（只在明显宽裕时才细回来），避免在临界点上来回抖。
     * 调用方（Stitch）在**做了重定位的帧不要调**：那帧的耗时被 5 个起点摊掉了，不代表真实开销。
     */
    /**
     * 按耗时自适应采样步长（**带滞回，绝不来回抖**）。
     *
     * <p>🔴 这一条是"有时好有时坏"的直接原因（`SelfTest --rescan` 实测，同一份代码：
     * 接缝错位 **2.7 / 108.2 / 193.9 mm** 三种结果随机出现）。原来的写法是
     * ">110 ms 就加一档、<55 ms 就减一档"，而实测单帧耗时就落在这两个阈值附近
     * ⇒ 步长在 2↔3↔4 之间**反复横跳**，每一档又各自对应不同的 ICP 条件数，
     * 于是同一段动作有时稳、有时把板子撕成两半。
     *
     * <p>改法：**滞留计数**。慢要连续 {@link #SLOW_RUN} 帧才变粗；快也要连续
     * {@link #FAST_RUN} 帧才变细（不对称，偏向"别动"）。一旦定下来就基本不再改，
     * 抖动被吃在计数里。
     *
     * <p>注意：各档之间不是"越细越好"——实测来回扫接缝，步长 2 = 2.7 mm、3 = 32.3 mm、
     * 4 = 9.9 mm（非单调）。所以这里只保证**稳定**，不假装有一档是最优。
     */
    void adaptStride(float ms) {
        if (PIN_STRIDE > 0) { rayStride = PIN_STRIDE; srcStride = PIN_STRIDE; return; }
        if (ms > STRIDE_SLOW_MS) { slowRun++; fastRun = 0; }
        else if (ms < STRIDE_FAST_MS) { fastRun++; slowRun = 0; }
        else { slowRun = 0; fastRun = 0; }
        if (slowRun >= SLOW_RUN && rayStride < STRIDE_MAX) {
            rayStride++;
            srcStride++;
            slowRun = 0;
        } else if (fastRun >= FAST_RUN && rayStride > STRIDE_MIN) {
            rayStride--;
            srcStride--;
            fastRun = 0;
        }
    }

    /** 连续多少帧超时才变粗（8 帧 ≈ 2 秒，足够吃掉偶发卡顿）。 */
    private static final int SLOW_RUN = 8;
    /** 连续多少帧够快才变细（20 帧 ≈ 5 秒，偏向"别动"）。 */
    private static final int FAST_RUN = 20;
    private static final float STRIDE_SLOW_MS = 130f;
    private static final float STRIDE_FAST_MS = 70f;
    /** 步长上下限：2 = 全清的基线；4 = 再粗就没有对应点了。 */
    private static final int STRIDE_MIN = 2;
    private static final int STRIDE_MAX = 4;
    private int slowRun, fastRun;

    int strideNow() { return rayStride; }

    /**
     * 回到"刚开始跟踪"的状态（`Stitch.start()` 调）。
     *
     * <p>为什么需要：原来只有 `tsdf/selector/gyroTrust` 被 `start()` 复位，Tracker 的
     * 自适应计数和上一帧诊断**留着上一段扫描的值**。默认配置下它们不参与决策
     * （`pinStride=2`、重定位/等速先验都关），但一旦有人打开开关，
     * "开录那一刻"和"电脑重放（全新对象）"就不是同一个起点 —— 而这类分叉**只有真机才现形**。
     * 宁可现在把起点对齐。
     */
    void reset() {
        rayStride = PIN_STRIDE > 0 ? PIN_STRIDE : 2;
        srcStride = rayStride;
        slowRun = 0;
        fastRun = 0;
        inlier = 0f;
        residualMm = 0f;
        coverage = 0f;
        condNumber = 0f;
        weakDof = 0;
        lastCorrMm = 0f;
        lastCorrDeg = 0f;
        gyroUsed = false;
    }

    /**
     * 诊断：**钉住**采样步长（`-Ddsh.pinStride=2`），关掉按耗时自适应。
     *
     * <p>为什么需要：{@link #adaptStride} 读墙钟耗时，同一份代码同一份随机种子
     * 在电脑上两次跑出来的采样步长可能不同（2 或 3），A/B 数字就会在
     * 275↔279 mm 之间抖 —— 比我要看的那点差异还小。台架做**单变量**对照时必须可复现。
     * 默认 0 = 不干预（真机行为不变）。
     */
    /**
     * 固定采样步长（**默认 2 = 关掉自适应**）。
     *
     * <p>🔴 为什么默认钉死（`SelfTest --rescan` 实测，同一份代码、同一个场景）：
     * 自适应步长按**单帧耗时**选档，而耗时每次运行都不一样 ⇒ 同一段"来回扫同一块板"，
     * 接缝错位会在 **2.7 / 36.8 / 108.2 / 193.9 mm** 之间随机出现。
     * 用户的原话是"有时候还行、有时候莫名其妙就歪了"—— 就是这条。
     *
     * <p>画质不该依赖 CPU 当时忙不忙。慢一点可以接受（真机上单帧多 20~40 ms），
     * **同一个动作给出同一个结果**更重要。想恢复自适应：`-Ddsh.pinStride=0`。
     */
    private static final int PIN_STRIDE = Integer.getInteger("dsh.pinStride", 2);

    // ───────────────────── 诊断打印（DBG_ITER） ─────────────────────

    /**
     * 打印一轮的 ξ：**夹紧/投影之前**和**之后**并排，把"解得小 / 被夹 / 被削"分开。
     *
     * <p>读法：{@code 前} 是 6×6 正规方程解出来的原始 ξ；{@code 后} 是真正乘进 dT 的那个。
     * 两者差得多 ⇒ 问题在 {@link #clampStep}/{@link #projectWeak}，不在数据；
     * 两者一样小 ⇒ 问题在对应点/门限（数据没告诉 ICP 该走多远）。
     */
    private void dbgPrint(int it, int used, double[] xi) {
        final double t0 = Math.sqrt(dbgXi[3] * dbgXi[3] + dbgXi[4] * dbgXi[4] + dbgXi[5] * dbgXi[5]);
        final double t1 = Math.sqrt(xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
        final double w0 = Math.sqrt(dbgXi[0] * dbgXi[0] + dbgXi[1] * dbgXi[1] + dbgXi[2] * dbgXi[2]);
        final double w1 = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
        final double dt = dT[3] * dT[3] + dT[7] * dT[7] + dT[11] * dT[11];
        System.out.printf(java.util.Locale.US,
                "      [k%2d it%d] used%5d weak%d cond%6.0f | 前 ω%6.3f° t(%7.1f,%7.1f,%7.1f)mm |t|%7.1f"
                        + " | 后 ω%6.3f° t(%7.1f,%7.1f,%7.1f)mm |t|%7.1f | 累计|dt|%7.1fmm%n",
                dbgFrame, it, used, weakDof, condNumber,
                Math.toDegrees(w0),
                dbgXi[3] * 1000, dbgXi[4] * 1000, dbgXi[5] * 1000, t0 * 1000,
                Math.toDegrees(w1),
                xi[3] * 1000, xi[4] * 1000, xi[5] * 1000, t1 * 1000,
                Math.sqrt(dt) * 1000);
        /* 诊断：弱方向长什么样（v 的 6 个分量：ωx ωy ωz tx ty tz） */
        for (int j = 0; j < 6; j++) {
            if (!isWeak(j)) continue;
            final double[] v = evec[j];
            System.out.printf(java.util.Locale.US,
                    "          弱%d λ/λmax%.1e 平移权重%.2f v=(%+.2f,%+.2f,%+.2f | %+.2f,%+.2f,%+.2f)%n",
                    j, eig[j] / eig[5],
                    Math.sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5]),
                    v[0], v[1], v[2], v[3], v[4], v[5]);
        }
    }

    // ───────────────────── 多起点重定位 ─────────────────────

    /** 4×4 绕相机 x 轴（pitch）转 deg。 */
    static float[] rotX(float deg) {
        double r = Math.toRadians(deg), c = Math.cos(r), s = Math.sin(r);
        return new float[]{1, 0, 0, 0, 0, (float) c, (float) -s, 0, 0, (float) s, (float) c, 0, 0, 0, 0, 1};
    }

    /** 4×4 绕相机 y 轴（yaw）转 deg。 */
    static float[] rotY(float deg) {
        double r = Math.toRadians(deg), c = Math.cos(r), s = Math.sin(r);
        return new float[]{(float) c, 0, (float) s, 0, 0, 1, 0, 0, (float) -s, 0, (float) c, 0, 0, 0, 0, 1};
    }

    /**
     * **多起点重定位**：单起点只修得动几度（台架实测 3° 内必收敛、5° 就开始"滑走"），
     * 那就从几个"旋转候选"各跑一次完整 ICP，按 **rms** 选最好的那个。
     *
     * <h3>为什么必须是"绕自己的轴右乘"</h3>
     * 候选位姿写成 `prior ∘ RotY(θ)`（右乘 = 在当前相机坐标系里再转一点），
     * 和台架里验证过的那一种完全一致。写成左乘（世界系里转）在 yaw=0 时看不出差别，
     * 一有朝向就整片错位 —— 和 {@link #composePose} 里那个"平移要跟着转"是同一类坑。
     *
     * <h3>为什么按 rms 选、不按内点数选</h3>
     * 台架 + PC 端都实测过：反向/转 180° 的解**内点数也很高**（图像几乎自相似），
     * 按内点数选会选到 182° 那个解。rms 才是"贴合程度"。
     *
     * <h3>rms 相同怎么办：优先 weakDof 小的那个</h3>
     * 平面场景里"沿墙滑走 260 mm"的解 rms 只比正确解差 1~2 mm（t4 实测 22.1 vs 20.3 mm）——
     * 纯按 rms 排，噪声就能把滑走的解顶上来。滑走的解一定**丢更多自由度**（那个 tx 方向本来就是
     * 弱方向），所以同一档 rms（相差 ≤ {@link #RMS_TIE} 的相对量）里选 {@link #weakDof} 更小的。
     * 注意这只是**打破平局**：rms 差得多时仍然认 rms，否则会为了"看起来更满秩"去选一个明显贴不上的解。
     *
     * <h3>代价</h3>
     * 一个起点 ≈ 一次 {@link #track}（手机上 ~90 ms）。所以**只在两种时候调**：
     * 单起点失败时（本来这一帧就要丢，白捡）；每隔 N 帧体检一次（{@link Scn} 里看得见）。
     *
     * @param yawStepDeg  候选的 yaw 步长（**必须 ≤ 收敛域**，台架 8° 够用；12° 就跳过了能收敛的起点）
     * @param halfCount   yaw 每侧几个候选（2 ⇒ −16°、−8°、0、+8°、+16°）
     * @param pitchStepDeg pitch 每侧一个候选（0 = 不做）
     * @return 最佳位姿（新数组）；全部失败返回 null（并把 inlier 置 0）
     */
    float[] trackRelocalize(float[] depth, int w, int h, float f, float cx, float cy,
                            float[] prior, float yawStepDeg, int halfCount, float pitchStepDeg) {
        if (prior == null || prior.length < 16) return null;
        float[] bestT = null;
        float bestRms = Float.POSITIVE_INFINITY, bestIn = 0f, bestCov = 0f;
        int bestWeak = 6;

        /**
         * 🔴 重定位期间**临时把采样放粗到 ≥4**：这是"搜索"，不是最终跟踪。
         * 真机实测（2026-12-11 00:0x）：一次重定位最贵到 **1524 ms** —— 5 个起点 × 2 轮
         * 全是全分辨率 ICP，用户看到的是"卡住一秒半"。放粗 2.5 倍之后降到 ~500 ms，
         * 而**选解靠 rms 排序**，粗采样对"哪个起点更好"的判断几乎没有影响。
         * 退出时**还原**（自适应步长会继续按耗时调，别在这里抢走它的控制权）。
         */
        final int saveRay = rayStride, saveSrc = srcStride;
        if (rayStride < 4) rayStride = 4;
        if (srcStride < 4) srcStride = 4;

        /**
         * 两段式，为了**把最坏情况的耗时压住**：一个起点 ≈ 一次完整 track（手机上 ~90 ms）。
         * 第一段只扫 yaw（5 个起点 ≈ 450 ms）—— 手持走动时漂的主项就是 yaw。
         * 只有第一段**全军覆没**才补 pitch（6 个，≈540 ms）。正常帧一次都不跑，
         * 失败帧最多 11 次 ≈ 1 s（这一帧本来就要丢，慢一下好过丢一帧）。
         *
         * <p>**两轮**：第一轮全用细门限（精度高），一个都没成再整轮退粗门限。
         * 不能反过来：粗门限在小偏差上会让 ICP 沿平面滑得更远（台架 8° 时 259→350 mm）。
         */
        for (int pass = 0; pass < 2 && bestT == null; pass++) {
            final boolean coarse = pass == 1;
            /**
             * 粗轮**只试 identity 一个候选**：粗门限解决的是"帧间平移太大"（0.3~0.5 m），
             * 那是先验的**平移**在拖后腿，旋转已经被陀螺仪带过来了。再把 5 个旋转候选
             * 各跑一遍纯属浪费 —— 真机 1524 ms 里有一大半花在这儿。
             */
            final int ny = coarse ? 0 : Math.max(0, halfCount);
            for (int iy = -ny; iy <= ny; iy++) {
                final float[] cand = composePose(prior, mulRot(iy * yawStepDeg, 0f));
                final float[] out = coarse ? trackCoarse(depth, w, h, f, cx, cy, cand)
                        : track(depth, w, h, f, cx, cy, cand);
                if (out == null || inlier < MIN_INLIER) continue;
                if (isBetter(residualMm, weakDof, bestRms, bestWeak)) {
                    bestRms = residualMm; bestIn = inlier; bestCov = coverage; bestT = out;
                    bestWeak = weakDof;
                }
            }
            if (bestT != null) break;
        }
        if (bestT == null && pitchStepDeg > 0f) {
            for (int iy = 0; iy <= 0; iy++) {
                for (int ip = -1; ip <= 1; ip += 2) {
                    final float[] cand = composePose(prior, mulRot(iy * yawStepDeg, ip * pitchStepDeg));
                    final float[] out = trackCoarse(depth, w, h, f, cx, cy, cand);
                    if (out == null || inlier < MIN_INLIER) continue;
                    if (isBetter(residualMm, weakDof, bestRms, bestWeak)) {
                        bestRms = residualMm; bestIn = inlier; bestCov = coverage; bestT = out;
                        bestWeak = weakDof;
                    }
                }
            }
        }
        rayStride = saveRay;
        srcStride = saveSrc;
        if (bestT == null) {   // 全部失败：字段恢复成"没配上"，调用方照常丢帧
            residualMm = 9999f;
            inlier = 0f;
            return null;
        }
        residualMm = bestRms;
        inlier = bestIn;
        coverage = bestCov;
        return bestT;
    }

    /**
     * 重定位选解的比较器：**rms 为主，weakDof 只用来打破平局**。
     *
     * @param rms,weak      候选解的 rms（mm）与丢的自由度数
     * @param bestRms,bestWeak 当前最佳
     *
     * <p>包级可见是为了让台架（Bench t9c）能直接打真值表；业务不用。
     */
    static boolean isBetter(float rms, int weak, float bestRms, int bestWeak) {
        if (!(bestRms < Float.POSITIVE_INFINITY)) return true;      // 还没有最佳
        if (rms < bestRms * (1f - RMS_TIE)) return true;            // 明显更贴
        if (rms > bestRms * (1f + RMS_TIE)) return false;           // 明显更贴不上
        return weak < bestWeak;                                     // 同一档 rms ⇒ 少丢自由度者胜
    }

    /** RotY(yaw)·RotX(pitch) 的 4×4（相机系内右乘用）。 */
    private static float[] mulRot(float yawDeg, float pitchDeg) {
        if (yawDeg == 0f && pitchDeg == 0f) return Icp.identity();
        float[] a = rotY(yawDeg), b = rotX(pitchDeg), out = new float[16];
        mul(out, a, b);
        return out;
    }

    // ─────────────────────── 点云构建 ───────────────────────

    /**
     * 目标点云 = raycast 出来的预测深度反投影（T0 相机系）。
     *
     * <p>🔴 两条坑都在这一个方法里：
     * <ul>
     *   <li>相机系点就是 {@code (xc·Z, yc·Z, Z)}，不要再乘 right/up/fwd（坑 2）；</li>
     *   <li>法向 = TSDF 梯度（世界系）再 {@code Rᵀ} 旋回相机系，最后**统一翻成朝相机**（坑 3）。</li>
     * </ul>
     *
     * <p>raycast 是**稀疏**的（stride&gt;1 只填 1/stride² 的像素），而 ICP 要用"投影到像素再查表"
     * 找对应。所以每个命中像素把值铺满自己的 stride×stride 小方块 —— 比在每个点上做邻域搜索便宜得多，
     * 语义上等价于"这块像素属于同一个面片"。
     *
     * @return 有效目标点数
     */
    private int buildTarget(Raycast rc, float[] T0, float f, float cx, float cy, int w, int h) {
        Arrays.fill(tok, (byte) 0);
        tgtNormGrad = 0; tgtNormDepth = 0;
        double sumRadial = 0, sumVsSrc = 0;
        int nRadial = 0, nVsSrc = 0;

        final float r00 = T0[0], r01 = T0[1], r02 = T0[2], t0x = T0[3];
        final float r10 = T0[4], r11 = T0[5], r12 = T0[6], t0y = T0[7];
        final float r20 = T0[8], r21 = T0[9], r22 = T0[10], t0z = T0[11];

        int n = 0;
        // 用 rc.stride（可能来自复用的 rayoncast），而不是 rayStride —— 复用时两者不一致会漏点
        final int rstep = reusedRc ? rc.stride : rayStride;
        for (int v = 0; v < h; v += rstep) {
            final float yc = (cy - v) / f;
            for (int u = 0; u < w; u += rstep) {
                final int i = v * w + u;
                if (!rc.hit[i]) continue;
                final float Z = rc.depth[i];
                if (!(Z > 0.05f) || Z > T_MAX * 1.10f) continue;

                // 坑 2：相机系坐标，到此为止，不许再乘 right/up/fwd
                final float px = ((u - cx) / f) * Z;
                final float py = yc * Z;
                final float pz = Z;

                // 世界点 = t0 + R0·p_cam（只在查 TSDF 梯度时用）
                final float wx = r00 * px + r01 * py + r02 * pz + t0x;
                final float wy = r10 * px + r11 * py + r12 * pz + t0y;
                final float wz = r20 * px + r21 * py + r22 * pz + t0z;
                tsdf.gradient(wx, wy, wz, grad);

                // 坑 3：世界法向旋回相机系 n_cam = R0ᵀ·g
                float gx = r00 * grad[0] + r10 * grad[1] + r20 * grad[2];
                float gy = r01 * grad[0] + r11 * grad[1] + r21 * grad[2];
                float gz = r02 * grad[0] + r12 * grad[1] + r22 * grad[2];
                final float gl = (float) Math.sqrt(gx * gx + gy * gy + gz * gz);
                final boolean gOk = gl > 1e-9f;
                if (gOk) {
                    gx /= gl; gy /= gl; gz /= gl;
                    // 坑 3 的后半：统一朝相机（和源点云同一个符号约定），否则一半点把 ICP 往反方向推
                    if (gx * px + gy * py + gz * pz > 0f) { gx = -gx; gy = -gy; gz = -gz; }
                }

                /**
                 * 目标法向的三种来源（见 {@link #NORMALS}）。
                 * {@code pok[i]} = 同一像素上本帧深度算出的法向可用（{@link #buildDepthNormals} 填的）。
                 */
                float nx, ny, nz;
                boolean fromDepth = false;
                if (NORMALS != 1 && pok[i] != 0) {
                    final int q = i * 3;
                    final float dxn = pn[q], dyn = pn[q + 1], dzn = pn[q + 2];
                    if (NORMALS == 2 || !gOk) {
                        nx = dxn; ny = dyn; nz = dzn; fromDepth = true;
                    } else {
                        final float wa = NORMALS_FUSE_W, wb = 1f - wa;
                        nx = wa * gx + wb * dxn;
                        ny = wa * gy + wb * dyn;
                        nz = wa * gz + wb * dzn;
                        final float L = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
                        if (!(L > 1e-6f)) {                 // 两者几乎反向抵消 ⇒ 退回梯度，别归一化出 NaN
                            nx = gx; ny = gy; nz = gz;
                        } else {
                            nx /= L; ny /= L; nz /= L;
                            if (nx * px + ny * py + nz * pz > 0f) { nx = -nx; ny = -ny; nz = -nz; }
                        }
                    }
                } else if (NORMALS == 2) {
                    continue;       // 只信本帧深度法向：这个像素没有就丢点（口径干净，别偷偷混梯度）
                } else {
                    if (!gOk) continue;                 // 带外 / 空块：没有可信法向就丢点
                    nx = gx; ny = gy; nz = gz;
                }
                if (fromDepth) tgtNormDepth++; else tgtNormGrad++;

                if (probeDiag) {
                    // 诊断：这个法向跟"视线"差多少（单帧投影式 SDF 的梯度≈视线 ⇒ 这个角接近 0）
                    final float pl = (float) Math.sqrt(px * px + py * py + pz * pz);
                    if (pl > 1e-6f) {
                        float cs = (nx * px + ny * py + nz * pz) / pl;
                        if (cs < 0f) cs = -cs;             // 都朝相机，取绝对夹角
                        if (cs > 1f) cs = 1f;
                        sumRadial += Math.toDegrees(Math.acos(cs));
                        nRadial++;
                    }
                    if (pok[i] != 0) {
                        final int q = i * 3;
                        float cs = nx * pn[q] + ny * pn[q + 1] + nz * pn[q + 2];
                        if (cs > 1f) cs = 1f; else if (cs < -1f) cs = -1f;
                        sumVsSrc += Math.toDegrees(Math.acos(cs));
                        nVsSrc++;
                    }
                }

                final int ue = Math.min(u + rstep, w);
                final int ve = Math.min(v + rstep, h);
                for (int vv = v; vv < ve; vv++) {
                    final int row = vv * w;
                    for (int uu = u; uu < ue; uu++) {
                        final int px1 = row + uu;
                        final int o = px1 * 3;
                        tv[o] = px; tv[o + 1] = py; tv[o + 2] = pz;
                        tn[o] = nx; tn[o + 1] = ny; tn[o + 2] = nz;
                        tok[px1] = 1;
                        tcol[px1] = tsdf.colorAt(wx, wy, wz);
                    }
                }
                n++;
            }
        }
        tgtNormRadialDeg = probeDiag && nRadial > 0 ? (float) (sumRadial / nRadial) : -1f;
        tgtNormVsSrcDeg = probeDiag && nVsSrc > 0 ? (float) (sumVsSrc / nVsSrc) : -1f;
        return n;
    }

    /**
     * 源点云 = 这帧实拍深度反投影（真实相机系），法向由深度邻域的三维差叉积得到。
     *
     * <p>要求上下左右 4 个邻居都有效：少一个就是"编"法向，编出来的法向会把 ICP 带歪。
     * (raycast 那份**不能**做这个检查 —— 它是稀疏的，4 邻域几乎全无效，会得到 0 个点。)
     */
    private void buildSource(float[] depth, float f, float cx, float cy, int w, int h) {
        final int cap = sv.length / 3;
        int n = 0;
        for (int v = 1; v < h - 1 && n < cap; v += srcStride) {
            final int row = v * w;
            for (int u = 1; u < w - 1 && n < cap; u += srcStride) {
                final int i = row + u;
                final float z = depth[i];
                if (!(z > 0.30f) || z > 16f) continue;                  // NaN 在 !(…) 这里出局
                final float zl = depth[i - 1], zr = depth[i + 1];
                final float zu = depth[i - w], zd = depth[i + w];
                if (!(zl > 0.30f && zr > 0.30f && zu > 0.30f && zd > 0.30f)) continue;

                final float x = (u - cx) * z / f;
                final float y = (cy - v) * z / f;

                // du = P(u+1) − P(u−1)，dv = P(v−1) − P(v+1)（三维差，不是只差 z）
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
                if (nx * x + ny * y + nz * z > 0f) { nx = -nx; ny = -ny; nz = -nz; }   // 统一朝相机

                final int o = n * 3;
                sv[o] = x; sv[o + 1] = y; sv[o + 2] = z;
                sn[o] = nx; sn[o + 1] = ny; sn[o + 2] = nz;
                spix[n] = i;
                n++;
            }
        }
        sn0 = n;
    }

    /**
     * **全分辨率**逐像素法向图（本帧实拍深度，相机系，朝相机）。
     *
     * <p>为什么单独一张图而不是复用 {@link #buildSource}：源点云按 {@code srcStride} 采样、
     * 且从 1 开始（要 4 邻域），而 raycast 目标像素从 0 开始按 {@code rayStride} 采样 ——
     * 两组像素**奇偶不同、完全不相交**（实测：查表命中率 0/25404）。所以必须按每个像素都算一遍。
     *
     * <p>只在 {@code NORMALS != 1} 时调用，默认路径不付这个代价。
     * 法向公式与 {@link #buildSource} 逐项一致（三维差叉积 + 统一朝相机）。
     */
    private void buildDepthNormals(float[] depth, float f, float cx, float cy, int w, int h) {
        Arrays.fill(pok, (byte) 0);
        for (int v = 1; v < h - 1; v++) {
            final int row = v * w;
            for (int u = 1; u < w - 1; u++) {
                final int i = row + u;
                final float z = depth[i];
                if (!(z > 0.30f) || z > 16f) continue;
                final float zl = depth[i - 1], zr = depth[i + 1];
                final float zu = depth[i - w], zd = depth[i + w];
                if (!(zl > 0.30f && zr > 0.30f && zu > 0.30f && zd > 0.30f)) continue;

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
                final int q = i * 3;
                pn[q] = nx; pn[q + 1] = ny; pn[q + 2] = nz;
                pok[i] = 1;
            }
        }
    }

    // ───────────────────── ICP 内循环 ─────────────────────
    /**
     * 一轮对应点收集。
     *
     * <p>找对应用**投影**（不用 KD-tree）：源点经当前 δT 变到 T0 相机系 → 按内参投到像素 →
     * 直接查目标顶点图。前提是两帧位姿差不大，而这里差的只是 ICP 增量，够。
     *
     * <p>残差 {@code r = (p−q)·n}，雅可比 {@code J = [(p×n)ᵀ, nᵀ]} —— 和 {@link Icp#align} 逐项一致。
     *
     * @param stats true = 只统计 rms/内点比例；false = 累加 H/g（准备解方程）
     * @return 用到的对应点数
     */
    private int collect(int w, int h, float f, float cx, float cy, boolean stats) {
        if (!stats) {
            Arrays.fill(H, 0.0); Arrays.fill(g, 0.0);
        }
        sumSq = 0;
        dbgProj = 0; dbgRejColor = 0; dbgRejGate = 0; dbgSumR = 0;

        final float m00 = dT[0], m01 = dT[1], m02 = dT[2];
        final float m10 = dT[4], m11 = dT[5], m12 = dT[6];
        final float m20 = dT[8], m21 = dT[9], m22 = dT[10];
        final float m03 = dT[3], m13 = dT[7], m23 = dT[11];

        int used = 0, proj = 0;
        final int total = sn0;
        for (int k = 0; k < total; k++) {
            final int o = k * 3;
            final float x = sv[o], y = sv[o + 1], z = sv[o + 2];

            // 源点 → T0 相机系
            final float px = m00 * x + m01 * y + m02 * z + m03;
            final float py = m10 * x + m11 * y + m12 * z + m13;
            final float pz = m20 * x + m21 * y + m22 * z + m23;
            if (!(pz > Z_BEHIND)) continue;

            // 投到像平面（和 Icp 同一套符号：u 右、v 下）
            final int iu = (int) (f * px / pz + cx + 0.5f);
            final int iv = (int) (cy - f * py / pz + 0.5f);
            if (iu < 0 || iu >= w || iv < 0 || iv >= h) continue;
            final int j = iv * w + iu;
            if (tok[j] == 0) continue;
            proj++;
            dbgProj++;
            /**
             * 🔴 颜色一致性闸（见 {@link #colorGate}）：亮度差超过门限就**不算对应点**。
             * 只比亮度（三个通道按 77/150/29 合成），曝光整体变化不会误杀，
             * 而"盒子正面 vs 背板"这种错配的亮度差通常在 60 以上。
             */
            if (colorGate && srgb != null) {
                final int sc = srgb[spix[k]], tc = tcol[j];
                if (sc != 0 && tc != 0) {
                    final int ls = ((sc >> 16 & 0xff) * 77 + (sc >> 8 & 0xff) * 150 + (sc & 0xff) * 29) >> 8;
                    final int lt = ((tc >> 16 & 0xff) * 77 + (tc >> 8 & 0xff) * 150 + (tc & 0xff) * 29) >> 8;
                    if (Math.abs(ls - lt) > COLOR_GATE_LUMA) { dbgRejColor++; continue; }
                }
            }

            final int q3 = j * 3;
            final float qx = tv[q3], qy = tv[q3 + 1], qz = tv[q3 + 2];
            final float nx = tn[q3], ny = tn[q3 + 1], nz = tn[q3 + 2];

            final float dx = px - qx, dy = py - qy, dz = pz - qz;
            final float r = dx * nx + dy * ny + dz * nz;
            if (r * r > lim2) { dbgRejGate++; continue; }           // 硬门限：遮挡 / 错值 / 边缘，扔掉

            used++;
            // 两种模式都累加：陀螺软约束的 λ 要按**本轮**残差在线估（见 GyroPrior.lambda）
            sumSq += (double) r * r;
            dbgSumR += r;
            if (stats) continue;

            // 雅可比：旋转块 = p×n，平移块 = n
            final float j0 = py * nz - pz * ny;
            final float j1 = pz * nx - px * nz;
            final float j2 = px * ny - py * nx;
            g[0] -= (double) j0 * r; g[1] -= (double) j1 * r; g[2] -= (double) j2 * r;
            g[3] -= (double) nx * r; g[4] -= (double) ny * r; g[5] -= (double) nz * r;
            // 只累加上三角，后面镜像
            H[0] += (double) j0 * j0; H[1] += (double) j0 * j1; H[2] += (double) j0 * j2;
            H[3] += (double) j0 * nx; H[4] += (double) j0 * ny; H[5] += (double) j0 * nz;
            H[7] += (double) j1 * j1; H[8] += (double) j1 * j2;
            H[9] += (double) j1 * nx; H[10] += (double) j1 * ny; H[11] += (double) j1 * nz;
            H[14] += (double) j2 * j2;
            H[15] += (double) j2 * nx; H[16] += (double) j2 * ny; H[17] += (double) j2 * nz;
            H[21] += (double) nx * nx; H[22] += (double) nx * ny; H[23] += (double) nx * nz;
            H[28] += (double) ny * ny; H[29] += (double) ny * nz;
            H[35] += (double) nz * nz;
        }

        if (stats) {
            // 内点比例：分母用"投影进画面且目标像素有效"的点数（和 Icp.inlierRatio 同口径）
            residualMm = used > 0 ? (float) (Math.sqrt(sumSq / used) * 1000.0) : 9999f;
            inlier = proj > 0 ? used / (float) proj : 0f;
        }
        return used;
    }

    // ───────────────────── 位姿小工具 ─────────────────────

    /**
     * {@code T_new = T0 ∘ dT} —— 先经 dT 变到 T0 的相机系，再经 T0 变到世界。
     *
     * <p>🔴 <b>坑 1</b>：{@code R_new = R0·Rd} <b>和</b> {@code t_new = R0·td + t0} 两行合起来才叫复合。
     * 只乘 R 不换 t = "转对了但不往前走"；写成 {@code t0 + td} = 有旋转时位移甩到错方向。
     *
     * <p>最后做一次正交归一化（见 {@link #orthonormalize}）。
     */
    static float[] composePose(float[] T0, float[] dT) {
        final float[] out = new float[16];
        // R 部分：out = R0 · Rd
        for (int r = 0; r < 3; r++) {
            final float a0 = T0[r * 4], a1 = T0[r * 4 + 1], a2 = T0[r * 4 + 2];
            for (int c = 0; c < 3; c++) {
                out[r * 4 + c] = a0 * dT[c] + a1 * dT[4 + c] + a2 * dT[8 + c];
            }
        }
        // t 部分：t_new = R0·td + t0（平移要跟着转）
        final float dtx = dT[3], dty = dT[7], dtz = dT[11];
        for (int r = 0; r < 3; r++) {
            out[r * 4 + 3] = T0[r * 4] * dtx + T0[r * 4 + 1] * dty + T0[r * 4 + 2] * dtz + T0[r * 4 + 3];
        }
        out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f;
        orthonormalize(out);
        return out;
    }

    /**
     * 4×4（行优先）的旋转部分做 Gram–Schmidt 正交归一化，保持原手性，其余元素不动。
     *
     * <p>位姿是**链式累乘**的，任何一点非正交误差 δ 都会在下一步的 {@code RᵀR = I+2δ} 里翻倍，
     * 40 步后能从 1e-16 长到 0.17，然后一步跳 88 m（PC 实测）。归一化后 100 步仍稳定在 1e-15。
     */
    static void orthonormalize(float[] T) {
        if (T == null || T.length < 16) return;
        // 第 0 列 = (r00, r10, r20)
        float c0x = T[0], c0y = T[4], c0z = T[8];
        float L = (float) Math.sqrt(c0x * c0x + c0y * c0y + c0z * c0z);
        if (!(L > 1e-12f)) L = 1f;
        c0x /= L; c0y /= L; c0z /= L;

        float c1x = T[1], c1y = T[5], c1z = T[9];
        final float d01 = c1x * c0x + c1y * c0y + c1z * c0z;
        c1x -= d01 * c0x; c1y -= d01 * c0y; c1z -= d01 * c0z;
        L = (float) Math.sqrt(c1x * c1x + c1y * c1y + c1z * c1z);
        if (!(L > 1e-12f)) L = 1f;
        c1x /= L; c1y /= L; c1z /= L;

        float c2x = T[2], c2y = T[6], c2z = T[10];
        final float d02 = c2x * c0x + c2y * c0y + c2z * c0z;
        final float d12 = c2x * c1x + c2y * c1y + c2z * c1z;
        c2x -= d02 * c0x + d12 * c1x;
        c2y -= d02 * c0y + d12 * c1y;
        c2z -= d02 * c0z + d12 * c1z;
        L = (float) Math.sqrt(c2x * c2x + c2y * c2y + c2z * c2z);
        if (!(L > 1e-12f)) L = 1f;
        c2x /= L; c2y /= L; c2z /= L;

        T[0] = c0x; T[4] = c0y; T[8] = c0z;
        T[1] = c1x; T[5] = c1y; T[9] = c1z;
        T[2] = c2x; T[6] = c2y; T[10] = c2z;
        T[12] = 0f; T[13] = 0f; T[14] = 0f; T[15] = 1f;
    }

    /** 缓冲按分辨率一次分配，之后每帧复用（320² 目标图 3×2.4 MB，源点云 0.6 MB）。 */
    private void ensure(int w, int h) {
        if (w == bw && h == bh) return;
        bw = w; bh = h;
        final int npix = w * h;
        tv = new float[npix * 3];
        tn = new float[npix * 3];
        tok = new byte[npix];
        tcol = new int[npix];
        final int cap = (w / 2 + 1) * (h / 2 + 1);   // 按最细的 stride=2 开，动态变粗时够用
        sv = new float[cap * 3];
        sn = new float[cap * 3];
        spix = new int[cap];
        pn = new float[npix * 3];
        pok = new byte[npix];
        sn0 = 0;
    }

    /**
     * 失败收尾：信号置成"没配上"（residualMm=9999、inlier=0），把**先验原样**还回去。
     * 位姿是累积的，插一个歪的比少走一帧糟得多 —— 调用方看 inlier 决定要不要融这一帧。
     */
    private float[] fail(float[] T0) {
        residualMm = 9999f;
        inlier = 0f;
        return copyPose(T0);
    }

    private static float[] copyPose(float[] T) {
        final float[] out = new float[16];
        System.arraycopy(T, 0, out, 0, 16);
        orthonormalize(out);
        return out;
    }

    // ── 4×4 / 6×6 的小工具（和 Icp 同一套数学）──

    static void setIdentity(float[] T) {
        Arrays.fill(T, 0f);
        T[0] = 1f; T[5] = 1f; T[10] = 1f; T[15] = 1f;
    }

    /** dst = a·b（4×4 行优先）。dst 不能是 a 或 b 本身。 */
    static void mul(float[] dst, float[] a, float[] b) {
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                float s = 0f;
                for (int k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c];
                dst[r * 4 + c] = s;
            }
        }
        dst[12] = 0f; dst[13] = 0f; dst[14] = 0f; dst[15] = 1f;
    }

    /**
     * ξ = (ω, t) → ΔT。
     * 小角度用 {@code R = I + a[ω]× + b[ω]×²}（a = sinθ/θ、b = (1−cosθ)/θ²，即精确 Rodrigues）。
     */
    static void exp(double[] xi, float[] out) {
        final double wx = xi[0], wy = xi[1], wz = xi[2];
        final double tx = xi[3], ty = xi[4], tz = xi[5];
        final double th2 = wx * wx + wy * wy + wz * wz;
        final double a, b;
        if (th2 < 1e-12) { a = 1.0; b = 0.5; }
        else {
            final double th = Math.sqrt(th2);
            a = Math.sin(th) / th;
            b = (1.0 - Math.cos(th)) / th2;
        }
        final double xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final double xy = wx * wy, xz = wx * wz, yz = wy * wz;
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
        out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f;
    }

    /**
     * 单步夹紧（见 {@link #MAX_STEP_T}）。就地改 xi。
     * 用实例字段 `stepT/stepR` 而不是常量：粗阶段要允许更大的一步（见 track 里的注释）。
     */
    private void clampStep(double[] xi) {
        final double wn = Math.sqrt(xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]);
        if (wn > stepR) { final double k = stepR / wn; xi[0] *= k; xi[1] *= k; xi[2] *= k; }
        final double tn = Math.sqrt(xi[3] * xi[3] + xi[4] * xi[4] + xi[5] * xi[5]);
        if (tn > stepT) { final double k = stepT / tn; xi[3] *= k; xi[4] *= k; xi[5] *= k; }
    }

    // ───────────────────── 6×6 对称特征分解（退化检测）  ─────────────────────

    /**
     * 6×6 实对称矩阵的**循环 Jacobi** 特征分解（零依赖，手写）。
     *
     * <p>输入 {@code Ain}（行优先，36 个 double，只用上三角+对称），
     * 输出填 {@link #eig}（**升序**特征值）与 {@link #evec}（{@code evec[j]} = 对应单位特征向量）。
     * {@code Ain} 本身不被改（拷进 {@link #eigA} 再转）。
     *
     * <p>为什么是 Jacobi 而不是更"高级"的：6×6、要跑在手机上、每次迭代一次、矩阵还对称 ——
     * Jacobi 是 O(n³)·扫数，6³=216，比求逆本身还便宜；而且它**不用开方判秩**，
     * 对病态矩阵（本场景 λmax/λmin 能到 1e6）依然给出正交的特征向量，这正是我们要的东西。
     * 收敛判据是"非对角元全部可忽略"而不是固定扫数，最多 60 扫兜底（实测 6~9 扫收敛）。
     */
    private void eigenSym6(double[] Ain) {
        System.arraycopy(Ain, 0, eigA, 0, 36);
        for (int i = 0; i < 6; i++) {
            Arrays.fill(evec[i], 0.0);
            evec[i][i] = 1.0;
        }
        // 用 Frobenius 范数做相对判定，H 的量级随内点数变化（1e3~1e7）
        double scale = 0;
        for (int k = 0; k < 36; k++) scale = Math.max(scale, Math.abs(eigA[k]));
        final double offTol = scale * 1e-15;

        for (int sweep = 0; sweep < 60; sweep++) {
            double off = 0;
            for (int p = 0; p < 6; p++) for (int q = p + 1; q < 6; q++) off += eigA[p * 6 + q] * eigA[p * 6 + q];
            if (Math.sqrt(off) <= offTol) break;                 // 已对角

            for (int p = 0; p < 6; p++) {
                for (int q = p + 1; q < 6; q++) {
                    final double apq = eigA[p * 6 + q];
                    if (Math.abs(apq) <= offTol) continue;
                    final double app = eigA[p * 6 + p], aqq = eigA[q * 6 + q];
                    // 求旋转角：t = tan(φ)，取绝对值小的那个根（数值稳定式）
                    final double theta = (aqq - app) / (2.0 * apq);
                    final double t = (theta >= 0 ? 1.0 : -1.0)
                            / (Math.abs(theta) + Math.sqrt(theta * theta + 1.0));
                    final double c = 1.0 / Math.sqrt(t * t + 1.0), s = t * c;

                    eigA[p * 6 + p] = app - t * apq;
                    eigA[q * 6 + q] = aqq + t * apq;
                    eigA[p * 6 + q] = 0.0;
                    eigA[q * 6 + p] = 0.0;
                    for (int r = 0; r < 6; r++) {
                        if (r == p || r == q) continue;
                        final double arp = eigA[r * 6 + p], arq = eigA[r * 6 + q];
                        eigA[r * 6 + p] = c * arp - s * arq;
                        eigA[p * 6 + r] = eigA[r * 6 + p];
                        eigA[r * 6 + q] = s * arp + c * arq;
                        eigA[q * 6 + r] = eigA[r * 6 + q];
                    }
                    // 累计特征向量：E ← Gᵀ·E（E[j][k] = 第 j 个特征向量的第 k 个分量）
                    final double[] ep = evec[p], eq = evec[q];
                    for (int k = 0; k < 6; k++) {
                        final double a1 = ep[k], a2 = eq[k];
                        ep[k] = c * a1 - s * a2;
                        eq[k] = s * a1 + c * a2;
                    }
                }
            }
        }

        for (int k = 0; k < 6; k++) eig[k] = eigA[k * 6 + k];
        // 升序（选择排序，6 个元素；顺带同步列）
        for (int i = 0; i < 5; i++) {
            int m = i;
            for (int j = i + 1; j < 6; j++) if (eig[j] < eig[m]) m = j;
            if (m == i) continue;
            double tv = eig[i]; eig[i] = eig[m]; eig[m] = tv;
            final double[] tc = evec[m]; evec[m] = evec[i]; evec[i] = tc;
        }
    }

    /**
     * λmax/λmin（λmin 取绝对值：对称 PSD 矩阵的最小特征值在数值上可能是 −1e-14）。
     * λmin 的绝对值小到 λmax 的 1e-12 以下就按 1e-12 算 —— 条件数封顶 1e12，
     * 免得日志里出现 Infinity（真奇异和"差不多奇异"对调用方是同一件事：别信这一维）。
     */
    private static float condOf(double[] lam) {
        if (!(lam[5] > 0.0)) return 0f;
        final double lmin = Math.max(Math.abs(lam[0]), lam[5] * 1e-12);
        return (float) (lam[5] / lmin);
    }

    /**
     * 退化投影开关（**默认开**；台架/扫描仿真用它做 A/B）。
     *
     * <p>关掉之后行为回到"不管退化、ICP 爱走哪走哪"——台架 T4 里表现为"转对了但位置滑走 135/259/405 mm"。
     * 开着则反之：**真实沿平面横移也会被一起抹掉**（那条路上没有观测约束，抹掉是"不猜"）。
     * 两边各有各的代价，所以必须能一键对照，靠数据决定默认值。
     */
    boolean projectWeakDof = !Boolean.getBoolean("dsh.noWeakProj");   // -Ddsh.noWeakProj=true 可一键关掉做 A/B

    /** 第 j 个特征方向是不是"没有观测约束"（判据见 {@link #WEAK_RATIO} / {@link #WEAK_TRANS_W}）。 */
    private boolean isWeak(int j) {
        if (!(eig[5] > 0.0)) return false;                  // 谱全 0：没有数据，交给 fail 处理
        if (eig[j] / eig[5] >= WEAK_RATIO) return false;
        final double[] v = evec[j];
        return v[3] * v[3] + v[4] * v[4] + v[5] * v[5] >= WEAK_TRANS_W;
    }

    /** 数一下这一轮有几个弱约束的平移自由度。 */
    private int countWeak() {
        int n = 0;
        for (int j = 0; j < 6; j++) if (isWeak(j)) n++;
        return n;
    }

    /**
     * 弱方向的处理：**限幅**。三种做法都试过，代价都量过：
     * <ol>
     *   <li><b>抹成 0</b>：走廊/平面场景里真实横移被整段吃掉 ⇒ 轨迹被压成 0.53×
     *       （真值 66 cm 估计只走 22 cm，"跟不上"）。</li>
     *   <li><b>放任</b>：原地转镜头时平移**本来就不可观测**（实测条件数 23637、weakDof=3），
     *       ICP 的解在零空间里随便跑，**一帧改了 316.9 mm**，位姿随后飞出 60 cm 再没回来，
     *       地图被撕成两半（用户说的"像断了"）。</li>
     *   <li><b>限幅</b>：弱方向上最多走 {@link #WEAK_MAX_T}（2 cm/帧），
     *       给慢速横移留出口，又不可能出现"一帧跳 30 cm"。</li>
     * </ol>
     * 弱方向上的分量本来就没有观测支撑，任何非零值都是**噪声或零空间漂移**；
     * 把它限制在"一帧手能挪的距离"以内，是唯一不需要额外信息的做法。
     */
    private void projectWeak(double[] xi) {
        // 把 6 维增量拆成"旋转部分"和"平移部分"，逐弱方向限幅
        for (int j = 0; j < 6; j++) {
            if (!isWeak(j)) continue;
            final double[] v = evec[j];
            double d = 0;
            for (int k = 0; k < 6; k++) d += v[k] * xi[k];
            if (d == 0.0) continue;
            // 这个弱方向里"平移占多少"（v 的平移分量模长）
            double tw = 0;
            for (int k = 3; k < 6; k++) tw += v[k] * v[k];
            tw = Math.sqrt(tw);
            double keep = 1.0;
            if (tw > 0.5) {                       // 主要是平移方向 ⇒ 限幅
                // 每轮 2 cm 的预算是对的：一帧 5 轮再放 5 次就是 10 cm，60 帧能游走几米。
                final double maxD = WEAK_MAX_T / tw;
                if (Math.abs(d) > maxD) keep = maxD / Math.abs(d);
                else keep = 1.0;                  // 没超就不动它（慢速横移照常走）
            } else {
                keep = 0.0;                       // 主要是旋转方向且弱 ⇒ 没有支撑，抹掉
            }
            final double rem = d * (1.0 - keep);
            if (rem == 0.0) continue;
            for (int k = 0; k < 6; k++) xi[k] -= rem * v[k];
        }
    }

    /**
     * 弱平移方向上单帧允许的最大位移（米）。2 cm ≈ 4 帧/秒下 8 cm/s 的横移；
     * 再大就不是"手滑了一点"，而是零空间漂移。
     */
    static final double WEAK_MAX_T = 0.02;

    /**
     * "转角误差被横移补偿"的判据（度/轮）。超过它就把弱方向平移整段抹掉。
     * 台架 T4 实测：注入 5°/8°/12° 时若不抹，平移会滑 8.4/41.2/85.9 mm。
     */
    static final double FALSE_SOL_DEG = 1.5;

    /**
     * `weakDof ≥ 1`（平移约束不足）时允许的单帧总平移（米）。
     * 超过就判"这一帧没咬住"——因为在这种场景下，大平移几乎都是假解而不是真运动。
     */
    static final float WEAK_DOF_MAX_T = 0.02f;

    // 单帧总修正量的信任域（原 -Ddsh.rotBudgetDeg / -Ddsh.tBudgetMm）不要再加回来：
    // 默认就是"不限"，打开后五道门实测更差（60 帧 ATE 4.4/12.3、rescan 接缝 57.1 mm、存活 67%）。
    // 单帧跳变由 PoseGuard.physicallyPossible 的物理上限挡。

    /** n×n 对称方程：高斯消元 + 部分主元。奇异返回 null（和 Icp.solve6 同算法）。 */
    private static double[] solveN(double[] Ain, double[] bIn, int nn) {
        final double[][] m = new double[nn][nn + 1];
        for (int r = 0; r < nn; r++) {
            for (int c = 0; c < nn; c++) m[r][c] = Ain[r * nn + c];
            m[r][nn] = bIn[r];
        }
        for (int col = 0; col < nn; col++) {
            int piv = col;
            for (int r = col + 1; r < nn; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
            if (Math.abs(m[piv][col]) < 1e-12) return null;
            final double[] t = m[col]; m[col] = m[piv]; m[piv] = t;
            final double d = m[col][col];
            for (int c = col; c < nn + 1; c++) m[col][c] /= d;
            for (int r = 0; r < nn; r++) {
                if (r == col) continue;
                final double fa = m[r][col];
                if (fa == 0) continue;
                for (int c = col; c < nn + 1; c++) m[r][c] -= fa * m[col][c];
            }
        }
        final double[] x = new double[nn];
        for (int i = 0; i < nn; i++) x[i] = m[i][nn];
        return x;
    }

    /** 6×6：保持原调用点不变。 */
    private static double[] solve6(double[] Ain, double[] bIn) {
        return solveN(Ain, bIn, 6);
    }

    private static float clamp(float v, float lo, float hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    }
}
