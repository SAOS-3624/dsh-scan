package com.dsh.scan;

/**
 * 一帧的编排：**尺度 → 帧到图跟踪 → 挑帧 → 闸门 → TSDF 融合 → 提取**。
 *
 * <p>顺序写死，不能反：{@code raycast(先验) → 尺度 → track → integrate → extract}。
 * 🔴 反过来（先融合再跟踪）等于拿"刚被自己污染的模型"验证自己，误差会自我确认、越跑越偏。
 *
 * <p>各类各管一段，{@code Stitch} 只负责顺序和状态：
 * <ul>
 *   <li>{@link ScaleAlign}：首帧几何定标 + 每帧分块尺度对齐；</li>
 *   <li>{@link Tracker}：帧到图 ICP、退化处理、多起点重定位；</li>
 *   <li>{@link FrameSelector}：挑帧 / 同视角预算 / 权重；</li>
 *   <li>{@link PoseGuard}：先验合理性、单帧物理上限、预测可信度；</li>
 *   <li>{@link FuseGate}：像素闸 · 块闸 · 已建立体素保护；</li>
 *   <li>{@link Tsdf}：体素存储与提取。</li>
 * </ul>
 *
 * <p>s 是**倒数尺度**（{@code Z = 1/(s·inv)}）：首帧用地面几何定标一次，之后整段冻结。
 * 恒定的尺度误差只是整图统一缩放（形状不变）；逐帧漂移才会把同一面墙放到不同距离。
 */
final class Stitch {

    /**
     * 计时源：**刻意不用 {@code android.os.SystemClock}**，改用 {@code System.nanoTime()}。
     *
     * <p>{@code Stitch} 是唯一"能代表真机行为"的管线；只要它依赖安卓，电脑上就没法跑同一份代码，
     * 台架只能另写一套，最后"台架很好、真机很歪"永远对不上。毫秒级计时用哪种时钟无所谓。
     */
    static long nowMs() { return System.nanoTime() / 1_000_000L; }

    static final float ZMAX = 8f;
    static final int STITCH_STRIDE = 2;      // 融合/射线步长
    static final int EXTRACT_MAX = 150_000;  // 提取点数上限（上屏用不了更多）

    /**
     * ICP 咬住地图的内点下限。低于它 = ICP 跑过了但没咬住 ⇒ **这一帧不许融**。
     *
     * 🔴 真机实测（2026-12-11）：静止时 inlier 93%、rms 38 mm；手持快速扫动
     * （2.1 fps，帧间转 21°）inlier 掉到 20%、rms 51 mm。八成对应点对不上不是咬住，是撞上了。
     * 0.45 让静止/慢速照常融、快速扫动直接丢，避免同一片表面被塞进不同体素叠成"面饼"。
     */
    static final float MIN_FUSE_INLIER = 0.45f;
    /**
     * 连着这么多帧**跟踪失败** ⇒ 硬融一帧当"新视角"。
     *
     * <p>🔴 真机实测（2026-12-11 23:57）：用户挥了一下手（46°/帧），位姿偏离 0.3~0.5 m，
     * ICP 从此 inlier 恒 0，连续 80 帧（≈27 s）没恢复，整个扫描永久卡死只能重启。
     * 失败帧被丢、位姿不前进 ⇒ 下一帧差得更多，没有出口。所以连丢 10 帧就按先验低权重
     * 硬融一帧：可能放偏一点，但比扫描死掉好。
     */
    static final int MAX_FAIL_RUN = 10;
    /** 周期性重定位间隔（帧）；0 = 关。`-Ddsh.relocEvery` 覆盖。 */
    static final int RELOC_EVERY = Integer.getInteger("dsh.relocEvery", 0);
    /** 周期性重定位的采纳闸：转角 / 位移不许超过这么多，否则视为"找了个错的解"。 */
    static final float RELOC_MAX_DEG = Float.parseFloat(System.getProperty("dsh.relocDeg", "8"));
    static final float RELOC_MAX_M = Float.parseFloat(System.getProperty("dsh.relocM", "0.15"));
    /** 显示权重的斜坡：前这么多帧用 minW=1（不然第一帧什么都看不见）。 */
    static final int SHOW_MINW_FRAMES = 8;
    /**
     * 成熟期的显示权重下限（默认 3）。
     *
     * <p>🔴 这一条是"板上/墙上有鬼点、看着像撕开"的直接原因（`SelfTest --rescan` 实测）：
     * 提取门槛 minW=1/2/3/4 时，后墙面 RMS 分别是 **119.1 / 105.0 / 43.9 / 38.4 mm**，
     * 接缝错位 2.7 / 1.0 / **0.7** / 0.7 mm。也就是说被"撕开"的观感主要来自
     * **只被 1~2 帧看到的体素**（它们多半来自位姿还没咬住的那一两帧）。
     *
     * <p>代价：新扫到的区域要等 <b>3 次观测</b>才显示（4 帧/秒下约 0.75 s）。
     * 这比"立刻显示但可能是鬼影"值得 —— 用户的原话是"原来还不错的数据被覆盖掉"，
     * 宁可晚半秒出现，也不要先出一层错的再改。
     */
    static final int SHOW_MINW_MATURE = 3;

    /** 提取结果少于这么多点就退回 minW=1 重提（防"一屏空白"）。 */
    static final int SHOW_FALLBACK_MIN_POINTS = 2000;
    /** 失败后重定位的采纳门槛：比普通帧更严（它是在"失败"之后找的）。 */
    static final float RELOC_ACCEPT_INLIER = 0.55f;

    // ── 被 SelfTest 写入的开关（自证工具不许改，所以这些名字是契约）───────────────

    /**
     * 每帧分块尺度对齐（**必须开**）。
     *
     * <p>用户原话：「我就算拿着不动，它也会把原来还不错的数据给覆盖掉」。根因之一：单目网络
     * 每帧的深度有一个整体偏差 ε。零均值噪声能靠加权平均消掉，整体偏差不行——平均只会把面糊厚。
     *
     * <p>🔴 关掉它五道门全崩：24 帧 ATE 2.0→11.1 cm、路径压成 0.62×，rescan 接缝 2.7→110.8 mm。
     */
    static boolean frameScaleAlign = true;
    /** 首帧是否做地面几何定标。关掉（-Ddsh.forceS）五道门实测：静止末帧 3.9→6.7 mm、倾角 0.48→4.01°。 */
    static boolean groundScale = true;
    /** 同视角重复融合的预算（见 {@link FrameSelector}）。SelfTest 的 `--repeat-budget` 会写。 */
    static int repeatFuseBudget = Integer.getInteger("dsh.repeatBudget", 1);
    /** 同视角跳过（`--no-repeat` 会写它；实测关掉 60 帧地面 6.6→7.2 mm、静止末帧 3.9→4.6 mm）。 */
    static boolean repeatGuard = true;

    /**
     * 仅为 SelfTest 编译兼容保留：常量速度外推、跟踪后尺度对齐这两条实验路径已删除
     * （实测常量速度 24 帧 ATE 9.8 cm、rescan 存活 0%；跟踪后对齐 24 帧 ATE 11.1 cm、
     * rescan 接缝 81.8 mm）。它们不再被任何代码读取，写入无效。
     */
    static boolean constantVelocity = false;
    static boolean scaleAfterTrack = false;

    final Tsdf tsdf;
    final Tracker tracker;

    boolean active;
    int frames;
    /** 当前尺度（倒数）。 */
    float s = 1f;
    /** 世界←相机（4×4 行优先）。 */
    float[] prior = Icp.identity();
    /** 诊断：本帧尺度。 */
    float lastS;
    long msTrack, msFuse, msExtract;
    /** 本帧被闸门挡掉的采样比例（0~1），给状态条看。 */
    float lastGatedPct;
    /** 本帧给融合的权重（1~4）；**0 = 这一帧没融合**。 */
    int lastFrameW = 1;
    /** 本帧融合决策的一行解释（状态条直接显示，别让用户猜"为什么点数不涨"）。 */
    String lastTag = "—";
    /** 本帧地图 raycast 的命中率（区分"没覆盖"和"咬不住"）。 */
    float lastCoverage;
    /** 累计被丢掉的帧数（ICP 没咬住 / 挑帧挑掉），给状态条看。 */
    int skipped;
    /** 本帧分块尺度对齐的系数与块间极差（1.0 = 没动；极差大 = 偏差是成片的）。 */
    float lastScaleKf = 1f;
    float lastScaleKfSpread = 0f;

    // ── 录制用的**逐帧决策快照**（只写不读：给 Recorder 落盘，不参与任何判断）──
    //
    // 为什么不让 Recorder 去猜：原来 frames.csv 只有一个 tag 字符串（"无陀螺融1"/"s!融2"/"重融1"…），
    // 组合一多就得靠人读，而且**"这一帧到底融没融"要靠前缀匹配**才能算出来。
    // 录制的目的是"拿到所有需要的数据"，那就把决策本身也当数据录下来。
    /** 本帧是否真的融合进了地图（= lastFrameW > 0）。 */
    boolean lastFused;
    /** 本帧被判定为"同一视角"（重复视角）。 */
    boolean lastSameView;
    /** 本帧融合时 carve 是否开着（同一视角时会被关掉）。 */
    boolean lastCarve;
    /** 本帧是否启用了"已建立体素不许拖动"保护。 */
    boolean lastHold;
    /** 本帧是"连丢 10 帧后硬融"的。 */
    boolean lastForced;
    /** 本帧是靠多起点重定位救回来的。 */
    boolean lastReloc;
    /** 本帧用了陀螺先验。 */
    boolean lastUsedGyro;
    /** 本帧的尺度拟合被判离群（拒绝）。 */
    boolean lastSJump;
    /** 本帧被弃的原因（没被弃 = null）。 */
    String lastSkipWhy;
    /** 「物理不可能」的帧是否真的弃掉（默认关，见 push 里的注释）。 */
    static boolean dropImpossible = "1".equals(System.getProperty("dsh.drop"));
    /**
     * 单帧平移修正是否夹在物理上限之内。
     *
     * <p>🔴 **v0.11.5 起默认开**：离线在同一段录制上量过 —— 平面场景里 ICP 沿平面滑走
     * （修正 150~200 mm/帧，真实位移 0.3~5 cm/帧）。夹住之后轨迹 16.5 m → 8.2 m，
     * 配合视差先验 → 4.9 m。而"超限就弃帧"没用（几乎每帧都超限，靠硬融硬塞）。
     */
    static boolean clampCorrection = true;
    /** 是否禁止 ICP 沿光轴方向移动位姿（默认关，见 push 里的注释）。 */
    static boolean freezeForward = false;
    /**
     * 🔴 **陀螺先验开关**：v0.11.6 关过（当时它把朝向带歪），**v0.11.8 重新打开** ——
     * 因为查清了"陀螺不可用"其实是**焦距算错**（漏了正方裁剪的宽高比，f 被低估 1.58 倍）。
     * 用纯旋转段重新标定后：yaw = −0.94·gy、pitch = +0.88·gx，R²=0.95。
     */
    static boolean useGyroPrior = true;
    /**
     * 🔴 **单帧旋转修正是否夹在 {@link PoseGuard#MAX_FRAME_R} 之内（v0.11.7 默认开）**。
     * 不夹的话朝向会一路翻（实测 84 帧翻到 174.8°，完全朝后）。
     */
    static boolean clampRotation = true;
    /**
     * 视差先验开关（默认关）：离线量出来只是中性偏正，没坏处但也没用，先不开。
     */
    static boolean useFlowPrior = false;

    /** 陀螺先验的在线信任判断（见 {@link GyroTrust}）。 */
    private final GyroTrust gyroTrust = new GyroTrust();
    /**
     * 是否启用「陀螺软约束」（`-Ddsh.softGyro=1` 打开，**默认关**）。
     *
     * <p>🔴 为什么默认关：机制本身是对的（A 路实现并验过：静止 4.5→3.9、60 帧 p90 9.5→8.0、
     * 接缝 58.4→6.5），但**接上之后整体回退**：来回扫 ATE **12.6→20.4 cm**、接缝 2.7→6.5、
     * 静止 3.9→4.6。也就是说它在"多帧重叠"的场景里把陀螺的错方向带了进来。
     * 台架（`tools/regress.sh`）是硬门槛，所以先关着；等拿到"陀螺方向到底错在哪"再开。
     */
    private static final boolean SOFT_GYRO = "1".equals(System.getProperty("dsh.softGyro"));

    /**
     * 是否启用「等速转动先验」（`-Ddsh.constRot=1` 打开，**默认关**）。
     *
     * <p>🔴 为什么默认关：它在真机数据上让水平面 36.4→**14.8 mm**（好），
     * 但在台架里让「来回扫」接缝 **2.7→58.4 mm**、面 RMS 365 mm（坏）。
     * 两个场景结论相反 ⇒ 证据不足，不能当默认行为；留开关做 A/B。
     */
    private static final boolean CONST_ROT = "1".equals(System.getProperty("dsh.constRot"));
    /** 上一帧 ICP 解出的旋转增量（相机系），用于"等速转动"外推；见 push 里的注释。 */
    private float[] lastRotDelta;
    /**
     * 每帧对位姿旋转做一次 Gram-Schmidt（**默认关**，`-Ddsh.orthoPose=1` 打开）。
     *
     * <p>本来是想给 `clampRotation` 那个 Rodrigues 缺陷兜底的；缺陷修好后（见 push 里的注释）
     * 它就是纯冗余了。实测两种口径各赢一半：60 帧台架 ATE50 **4.5→4.2 cm**（开更好），
     * 来回扫 60 帧 **3.6→4.8 cm / 接缝 31.7→53.4 mm**（关更好）⇒ 证据不足，按纪律默认关。
     */
    static boolean orthoPose = "1".equals(System.getProperty("dsh.orthoPose"));

    /**
     * 🔴 **flow 当平移主估计**（**默认关**；`-Ddsh.flowPrimary=1` / `Refilter --flowprimary 1` 打开）。
     *
     * <p>为什么（任务 A 的结论）：单目深度**逐帧不一致**（同一像素两帧差中位 54.6 mm，画面上是平滑
     * 梯度 ≈ 一次转动），所以深度 ICP 每帧都会"看见"一个约 200 mm 的假位移并把它吃掉 ——
     * 而位移场（{@link MotionField}）在同一对帧上残差只有 0.22 px、解出的 0.5 cm 与真值一致。
     * 把真值当先验喂给 ICP 它也照样解出 223 mm ⇒ **换先验救不了，必须换估计源**。
     *
     * <p>只接管**平移**：旋转仍走原链条（陀螺 + ICP），因为位移场的 ω 是小基线估计、
     * 逐帧累加会漂。
     *
     * <p>🔴 **为什么默认还是关**（不许只在好看的场景上赢）：
     * <pre>
     *   v9（本次目标录制）   轨迹 2.05 → **0.65 m**（真实约 1 m）修正中位 80 → 5 mm   朝向 19.7 → 21.1°
     *   书架 #2（真实录制）  背板 RMS **34 → 52 mm**（变差，门槛 15）
     *   24 帧台架            ATE90 **2.9 → 3.8 cm**（变差）
     *   60 帧台架            ATE50 **4.5 → 3.7 cm**（变好）/ 绕轴 0.6 m 46.4 → 6.8（大幅变好）
     * </pre>
     * 一边赢一边输 ⇒ 证据不足，按项目纪律默认关，等"什么时候该信 flow"的判据做出来再开
     * （方向：拿深度自洽性当门，或两路互相校验后取一致解）。开关留着，随时能量。
     */
    static boolean flowPrimary = "1".equals(System.getProperty("dsh.flowPrimary"));
    /**
     * 位移场解的平移符号：`T_camera = −T_flow`。
     *
     * <p>不是调出来的，是推出来的：{@code flow_feasibility.py} 的模型里平移项是
     * {@code (f·Tx − u·Tz)/Z}，而"相机自身以 T_cam 平移"推出的图像运动是
     * {@code (−f·T_cam,x + u·T_cam,z)/Z} ⇒ 两者差一个负号；旋转项两边同号（{@code −f·ω_y}）。
     * 任务 C 的实测（"ω 同号、T 取负最有利"）与这个推导一致。
     */
    static int flowSignT = Integer.getInteger("dsh.flowSignT", -1);
    /** 位移场残差上限（像素）。超过它说明"这两帧不是刚性小运动"，不予采信。 */
    static double flowMaxResidual = 0.60;
    /** 位移场最少方程数。6 个未知量，40 是保守下限。 */
    static int flowMinInliers = 40;
    /** 位移场单帧平移上限（米）。超了就是解飞了。 */
    static double flowMaxT = 0.25;
    /**
     * **软**先验开关（默认关，`-Ddsh.flowPrior=1`）：只把位移场的平移喂给 ICP 当初值，
     * 不接管最终位姿。A 的实测：给真值当先验 ICP 仍解出 223 mm ⇒ 软先验救不了，
     * 留着它是为了能随时量"到底差在初值还是差在估计源"。
     */
    static boolean flowPrior = "1".equals(System.getProperty("dsh.flowPrior"));
    /** 位移场实例（懒建：n 只有 push 时才知道）。 */
    private MotionField flow;
    /** 当前帧灰度（n×n，0~255）；与 `prevGray` 每帧交换指针，不拷贝。 */
    private float[] grayBuf;
    /** 上一帧的灰度（n×n，0~255）与**米制**深度（n×n）。位移场的位移是 k−1→k，深度必须取源帧。 */
    private float[] prevGray, prevDepth;
    /** `prevGray/prevDepth` 里是否已经是"上一帧"（第 0 帧之后才为 true）。 */
    private boolean flowPrimed;
    /**
     * 🔴 **逐帧深度偏置场修正**（默认关，`-Ddsh.depthBias=1` / `Refilter --depthbias 1`）。
     *
     * <p>为什么需要它：位姿修得再准，**每帧深度自身带一个平滑偏置**（A 实测：同一像素两帧差
     * 中位 54.6 mm、均值 +59.9 mm，画面上是"上 +135 → 下 −30 mm"的梯度；手机自带的
     * `rawinv.f32` 也是 53.8 mm，不是滤波造成的）。这个偏置的**形状与一次转动完全相同**，
     * 于是 ICP 把它解成 6°/15 cm 的位姿修正；而它对每帧都不一样 ⇒ 多帧点云永远对不齐
     * ——这正是"每帧一条楔形、拼成一把扇子"的来源（`tools/map_view.py` 的图）。
     *
     * <p>做法：拿"上一帧地图在当前位姿下的预测深度"(`lastPred`) 与实测深度作差，
     * 在 {@code 1, x, y, xy, x², y²}（{@code x=(u−cx)/f}）上做两次带外点剔除的最小二乘，
     * 把拟合出的低阶面从深度里扣掉（限幅 ±8 cm）。不动位姿、不动 ICP。
     */
    static boolean depthBiasFix = "1".equals(System.getProperty("dsh.depthBias"));
    /** 上一次偏置修正的诊断：拟合前/后的残差 RMS（mm）。 */
    float lastBiasRmsBefore, lastBiasRmsAfter;
    /**
     * 帧级"深度自洽"闸的阈值（**米**）。`0` = 关（默认）；`>0` 时实测深度与地图预测的
     * **中位绝对差**超过它就整帧不融。`-Ddsh.mapAgree=0.02` / `Refilter --mapagree 0.02`。
     */
    static double mapAgreeMm = Double.parseDouble(System.getProperty("dsh.mapAgree", "0"));
    /** 本帧实测值与地图预测的中位绝对差（米，NaN = 没有预测）。 */
    float lastMapAgreeMm = Float.NaN;
    /**
     * 🔴🔴 **纯视觉里程计：位姿（旋转+平移）全部由图像位移场给**（`-Ddsh.flowPose=1`）。
     *
     * <p>为什么（2026-12-13 夜，`.tmp/rec/v10` 实测）：这段录制用户是**原地左右扫两遍**。
     * 图像位移场（残差 0.1~0.5 px）说：**净转角 −19°、来回路径 160°、平移中位 0.5 cm/帧**。
     * 而 IMU 累积给出 **55°**（漂 36°）、手机自己那条 ICP 链给出 **78°**。
     * 旋转漂 → 把 0.5~1.5 m 深的点扫成 4.5 m 的扇子 = 用户说的"完全没规律"。
     *
     * <p>所以把**旋转也交给位移场**：{@code flowPose ← flowPose ∘ exp(ω, −T)} 逐帧累积，
     * 与 ICP/陀螺都无关。ICP 剩下的职责只有"把深度和地图对齐"用于融合判据。
     * 代价：ω 的逐帧小误差也会累积（0.1°/帧 ⇒ 134 帧 13°），但比 36° 好一个量级。
     */
    static boolean flowPose = "1".equals(System.getProperty("dsh.flowPose"));
    /** 位移场累积出来的位姿（世界←相机，16 float）。 */
    private float[] flowPoseW;
    /** 把 ICP 的轴向平移折算成深度偏移；见 push 里的注释。`-Ddsh.axisIntoDepth=1`。 */
    static boolean axisIntoDepth = "1".equals(System.getProperty("dsh.axisIntoDepth"));
    /** 折算的轴向上限（米）：超过它就认定是真的前后走，不折算。`-Ddsh.axisMax=0.08`。 */
    static float axisMaxM = Float.parseFloat(System.getProperty("dsh.axisMax", "0.08"));
    /** 上一帧被折算掉的轴向位移（mm，诊断用）。 */
    float lastAxisMm;
    /** 上一帧深度相对地图的尺度比（1 = 不用改；诊断用）。 */
    float lastDepthAlpha = 1f;
    /** 融合前把这一帧深度标到地图尺度上；见 raycast 后面的注释。`-Ddsh.depthScale=1`。 */
    static boolean depthScale = "1".equals(System.getProperty("dsh.depthScale"));
    /** 「跳过融合但保留位姿」的标记；见 dropImpossible 分支里的注释。 */
    private boolean skipFuseNow;
    /** `dropImpossible` 命中时是否保留位姿修正（默认**开**）。`-Ddsh.dropKeepPose=0` 复现旧行为。 */
    static boolean dropKeepsPose = !"0".equals(System.getProperty("dsh.dropKeepPose"));
    /** 是否允许自由空间侵蚀（默认开）。`-Ddsh.carve=0` 关：位姿错时它会削掉正确的面。 */
    static boolean carveOn = !"0".equals(System.getProperty("dsh.carve"));
    /** ICP 之前扣掉低阶面偏置（跟随近景模式）。`-Ddsh.depthField=0` 关。 */
    static boolean depthField = "1".equals(System.getProperty("dsh.depthField"));
    /** 远场深度截断（米）。`0` = 不截。见 raycast 后面的注释。`-Ddsh.maxDepth=1.2`。 */
    static float maxFuseDepth = Float.parseFloat(System.getProperty("dsh.maxDepth", "0"));
    /** 本帧位移场的输出（世界系平移目标）与可信标志；诊断用。 */
    final float[] flowT = new float[3];
    boolean flowOk;
    double flowRes;    /** 上一帧的内点率（周期性重定位的采纳判据要用）。 */
    private float lastInlier;
    private final ScaleAlign scale = new ScaleAlign();
    private final FrameSelector selector = new FrameSelector();
    private final FuseGate fuseGate;
    private float[] depth;
    /** 本帧用先验 raycast 出来的地图预测深度（米，0=没打中）。 */
    private float[] lastPred;

    /**
     * 体素边长与截断（**米**），以及块池上限。构造 Tsdf 时读一次。
     *
     * <p>为什么是可变静态：近景模式要更细的体素（5 cm → 2.5 cm，实测用户那段书架的
     * 背板厚度 176 → **141 mm**、点数 5.2k → 12.8k），但粗体素对大场景更省更稳
     * ⇒ 由 App 在 {@code alloc()} 之前设定，离线仍用 {@code -Ddsh.voxel}。
     */
    static float voxelM = Float.parseFloat(System.getProperty("dsh.voxel", "0.05"));
    static float truncM = Float.parseFloat(System.getProperty("dsh.trunc", "0.10"));
    static int maxBlocks = Integer.getInteger("dsh.blocks", 4000);

    Stitch(int n) {
        this.depth = new float[n * n];
        this.fuseGate = new FuseGate(n);
        // 5 cm 体素、10 cm 截断、4000 块（约 14 MB）
        /**
         * 体素 5 cm / 截断 10 cm。可用 `-Ddsh.voxel` / `-Ddsh.trunc` 覆盖（台架 A/B 用）。
         *
         * <p>🔴 截断距离的单位是**地图米**，而地图的绝对尺度由首帧 `s = 1/(2.5·中位inv)` 定死。
         * 如果真实场景只有 0.8 m、被放到 2.5 m（书架实测 s=5.4），截断 10 cm 实际只对应
         * **3.3 cm 真值**；而 3°/帧 的转动在 0.8 m 处让表面移动 4 cm ⇒ **超出截断、关联断掉**。
         */
        this.tsdf = new Tsdf(voxelM, truncM, maxBlocks);
        this.tracker = new Tracker(tsdf);
    }

    void start(float s0) {
        tsdf.reset();
        tracker.reset();                 // 见 Tracker.reset：自适应计数与诊断不能带着上一段的值
        prior = Icp.identity();
        s = s0 > 0 ? s0 : 1f;
        lastS = s;
        frames = 0;
        msTrack = msFuse = msExtract = 0;
        lastFrameW = 1;
        lastTag = "起";
        gyroTrust.reset();
        lastCoverage = 0f;
        skipped = 0;
        lastInlier = 0f;                 // 重定位的采纳判据要读它，不能留着上一段的值
        lastRotDelta = null;             // 等速转动外推同理
        lastFused = false; lastSameView = false; lastHold = false;
        lastForced = false; lastReloc = false; lastUsedGyro = false; lastSJump = false;
        lastSkipWhy = null;
        selector.reset();
        active = true;
    }

    void stop() {
        active = false;
    }

    /**
     * 喂一帧。
     *
     * @param inv 原始逆深度（近=大），长度 n*n
     * @param rgb 同尺寸颜色（0xAARRGGBB），null 也可以（只是点云没颜色）
     * @return 提取出的世界系点云（内部复用对象，下次调用会覆写）
     */
    Cloud push(float[] inv, int w, int h, float f, float cx, float cy, int[] rgb,
               float[] priorHint) {
        // 用 `blockCount() > 0` 而不是 `liveVoxels() > 0`：后者每帧要扫块数×512 个体素。
        final boolean hasMap = tsdf.blockCount() > 0;
        // 录制快照复位（见字段注释）：默认"这一帧什么都没发生"
        lastFused = false; lastSameView = false; lastHold = false;
        lastForced = false; lastReloc = false; lastUsedGyro = false; lastSJump = false;
        lastCarve = tsdf.carve; lastSkipWhy = null;
        // IMU 已经把旋转推到当前帧了 ⇒ 用它当先验（ICP 只修平移和残差）。
        // 没有 IMU 就沿用上一帧位姿（= 恒速假设），这是漂移的主要来源。
        /**
         * 🔴 **陀螺先验要"先证明自己可信"才用**（见 {@link GyroTrust} 的注释）。
         *
         * <p>真机书架那段实测：用陀螺先验时背板 RMS 61.6 mm（567 点），
         * 不用时 6.7 mm（3042 点）—— 先验错了 8 倍（ICP 每帧修 3.2°，实际只转 0.4°）。
         * 与其赌一次"转 90° 看 Σ"的人工确认，不如让它自己判断：
         * 窗口内 ICP 转角修正的中位数一旦超阈值，就**本次会话弃用陀螺**。
         */
        boolean usedGyro = false;
        if (hasMap && priorHint != null && priorHint.length >= 16
                && PoseGuard.priorAcceptable(prior, priorHint) && gyroTrust.trusted()) {
            usedGyro = PoseGuard.angleBetween(prior, priorHint) > 0.05f;
            if (usedGyro && SOFT_GYRO) {
                /**
                 * 陀螺转角照旧乘进先验（raycast / 预测深度 / 分块尺度对齐都吃它），
                 * 同时交给 {@link Tracker} 当**软约束的锚点**：
                 * {@code minimize Σr² + λ‖ω−ω₀‖²}，λ 由 {@link GyroPrior} 在线定。
                 *
                 * <p>🔴 为什么是"软"的：真机数据（`tools/replay/Solve6`）显示陀螺转角与
                 * 几何解出来的 ω **夹角中位 96.9°**、48 种轴向映射全都不比"不转"更好 ——
                 * 陀螺的旋转方向本身不可靠。硬先验会把错误直接灌进地图（实测一半帧被判
                 * "物理不可能"丢掉）；软约束让它只在"几何没把握"时才起作用。
                 */
                tracker.setGyroPrior(
                        GyroPrior.deltaToOmegaDeg(PoseGuard.rotDelta(prior, priorHint)), 1f);
            }
            System.arraycopy(priorHint, 0, prior, 0, 16);
        } else {
            tracker.setGyroPrior(null, 0f);   // 没有陀螺 ⇒ 不约束（与改动前逐位一致）
        }
        lastUsedGyro = usedGyro;               // 录制快照
        /**
         * **等速转动先验**：用"上一帧 ICP 解出来的转动量"外推这一帧的旋转。
         *
         * <p>为什么需要它（真机实测，`tools/replay/Calib.java`）：
         * 拿陀螺转角去把前一帧的点云对齐到这一帧，残差 **0.0427**；
         * 干脆**不旋转**去对齐，残差反而只有 **0.0303** —— 也就是说按当前的换算，
         * 陀螺给的方向让它比"不转"还差。
         *
         * <p>而 ICP 自己解出来的转动量（真机 1.1~2°/帧）虽然可能偏小，但**是连续的**：
         * 用它外推下一帧的旋转，比"旋转不变"和"陀螺"都更接近真相。
         * 这就是经典的恒速模型，只不过只用在**旋转**上（平移用手持的先验 = 上一帧）。
         */
        if (hasMap && !usedGyro && lastRotDelta != null && CONST_ROT) {
            final float[] h2 = prior.clone();
            final float[] R = lastRotDelta;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    float acc = 0;
                    for (int q = 0; q < 3; q++) acc += prior[r * 4 + q] * R[q * 3 + c];
                    h2[r * 4 + c] = acc;
                }
            }
            if (PoseGuard.priorAcceptable(prior, h2)) System.arraycopy(h2, 0, prior, 0, 16);
        }

        final float[] priorIn = prior.clone();     // 进 push 时的位姿，用于量本帧转动增量（见下）
        // ── ① 尺度：首帧定标一次，之后整段不动 ──
        boolean sJump = false;
        lastPred = null;
        Raycast rc = null;
        if (!hasMap) {
            s = scale.firstFrame(inv, w, h, f, cx, cy, s);
        } else {
            // 这张预测深度图**同时给"尺度诊断"和"跟踪"用**：raycast 是这一段最贵的操作
            // （真机实测 108 ms/帧，比整个 ICP 62 ms 还贵），不能每帧打两遍。
            // 步长必须取 strideNow()，否则两边的采样网格对不上。
            rc = tsdf.raycast(prior, f, cx, cy, w, h, ZMAX, tracker.strideNow());

            /**
             * 🔴🔴 **先把这一帧的深度尺度标到地图上，再让 ICP 去对齐**（`depthScale`，默认关）。
             *
             * <p>为什么顺序必须是这里（raycast 之后、track 之前）：单目深度**逐帧尺度会摆**
             * —— 同一块书架实测帧 0 落在 0.77 m、帧 20 落在 1.26 m（相机是原地转的，物理上
             * 不可能），比值 1.6~2.2 倍。尺度不对的时候，ICP 会把这个"深度变小"解释成
             * "相机沿光轴前移"，于是每帧前进几十毫米、134 帧走成一条 4.8 m 的直线
             * （`tools/cloud3d.py` 画出来的那条斜条）。
             *
             * <p>标定用地图预测 {@code rc.depth} 当参考：{@code α = median(depth/pred)}，
             * 深度除以 α。标完再 track，ICP 面对的才是"尺度一致"的深度。
             * **这是唯一一处能在融合前用上地图的地方。**
             */
            /**
             * 🔴 **必须拷贝**（v0.11.3 修）。`rc.depth` 是 {@code Tsdf} 的**复用缓存**，
             * 而 `Stitch.lastPred` 一直直接指它 —— 于是 `trackRelocalize` 里每试一个起点
             * 都会 `tsdf.raycast(...)` 把这块数组覆盖掉。等到后面像素闸/块闸拿 `lastPred`
             * 去比"这一帧和地图预测差多少"时，它已经是**别的位姿**的预测了。
             * 拷贝 102k 个 float ≈ 0.05 ms，值。
             */
            lastPred = rc.depth.clone();
            if (Math.abs(scale.deviation(inv, rc, w, h, s)) > ScaleAlign.SCALE_REJECT) sJump = true;
        }
        lastSJump = sJump;                      // 录制快照
        lastS = s;
        MonoScale.toDepth(inv, s, depth);
        if (depthScale && rc != null && rc.depth != null) {
            lastDepthAlpha = calibrateDepthScale(depth, rc.depth);
        }
        /**
         * 🔴 **ICP 之前把"低阶面偏置"也标掉**（`depthField`，默认跟随 depthScale）。
         *
         * <p>真机上量到：同像素两帧差中位 54.6 mm，画面上是"上 +135 → 下 −30 mm"的梯度。
         * 这个形状**和一次转动完全相同** ⇒ ICP 每帧都会解出 6~14° 的假转角（设备日志实测
         * 10~14°/帧），然后被夹到 3°，位姿一路错到底。
         *
         * <p>必须在 **track 之前**扣：这里用的是"当前先验位姿"的预测深度，与这一帧的深度
         * 是同一个口径；放到 ICP 之后再用同一个 pred 去拟合，就会把"位姿已经动过"的那部分
         * 也当成偏置扣掉（实测模拟台架 313 → 399 mm，更差）。
         */
        if (depthField && rc != null && rc.depth != null) {
            removeDepthBias(depth, rc.depth, w, h, f, cx, cy);
        }
        /**
         * **远场截断**（`maxFuseDepth > 0`）：书架/桌面这种近场景，1 m 之外的深度基本都是
         * 网络在"没信息"区域的瞎猜（实测同一书架在帧间摆到 1.8 m）。置 0 让它既不进地图、
         * 也不参与 ICP 和尺度标定。
         */
        if (maxFuseDepth > 0f) {
            for (int i = 0; i < depth.length; i++) {
                if (depth[i] > maxFuseDepth) depth[i] = 0f;
            }
        }

        // ── ①b 位移场（flow）：给平移一个**独立于深度 ICP** 的估计 ──
        // 字段注释里写了为什么必须换估计源：单目深度逐帧不一致 ⇒ 深度 ICP 每帧编出约 200 mm
        // 的假位移并把它吃掉；位移场在同一对帧上残差 0.22 px、解出的 0.5 cm 与真值一致。
        // 这里只接管**平移**，旋转仍走原链条（陀螺 + ICP）。
        flowOk = false;
        flowRes = 0;
        if (rgb != null && w > MotionField.PATCH && (flowPrimary || flowPrior || flowPose)) {
            if (grayBuf == null || grayBuf.length != w * w) {
                grayBuf = new float[w * w];
                prevGray = new float[w * w];
                prevDepth = new float[w * w];
                flow = new MotionField(w);
                flowPrimed = false;      // 还没有"源帧"
            }
            for (int i = 0; i < grayBuf.length; i++) {
                final int c = rgb[i];
                grayBuf[i] = ((c >> 16 & 0xff) * 77 + (c >> 8 & 0xff) * 150 + (c & 0xff) * 29) >> 8;
            }
            if (hasMap && flowPrimed && flow != null) {
                if (flow.solve(prevGray, grayBuf, prevDepth, f, cx, cy)) {
                    final double[] tf = flow.trans;
                    final double nT = Math.sqrt(tf[0] * tf[0] + tf[1] * tf[1] + tf[2] * tf[2]);
                    flowRes = flow.residualPx;
                    if (flow.residualPx <= flowMaxResidual
                            && flow.inliers >= flowMinInliers && nT <= flowMaxT) {
                        // 位姿 = 上一帧位姿 ∘ exp(0, T)：composePose 会做 t = R·T + t_prev
                        final float[] dT = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
                        dT[3] = (float) (flowSignT * tf[0]);
                        dT[7] = (float) (flowSignT * tf[1]);
                        dT[11] = (float) (flowSignT * tf[2]);
                        final float[] fp = Tracker.composePose(prior, dT);
                        flowT[0] = fp[3]; flowT[1] = fp[7]; flowT[2] = fp[11];
                        flowOk = true;
                        if (flowPose) {
                            // 纯视觉里程计：flowPose ← flowPose ∘ exp(ω, −T)
                            // ⚠️ `MotionField.omega` **本来就是弧度**，别再 toRadians 一次（会小 57 倍）
                            final double[] xi = {
                                    flow.omega[0], flow.omega[1], flow.omega[2],
                                    flowSignT * tf[0], flowSignT * tf[1], flowSignT * tf[2]};
                            final float[] d = new float[16];
                            Tracker.exp(xi, d);
                            flowPoseW = flowPoseW == null ? d.clone() : Tracker.composePose(flowPoseW, d);
                            System.arraycopy(flowPoseW, 0, prior, 0, 16);
                        }
                    }
                }
            }
            // 本帧变成下一帧的"源帧"：灰度直接交换指针，深度必须拷贝（`depth` 下帧会被覆写）
            final float[] g = prevGray;
            prevGray = grayBuf;
            grayBuf = g;
            System.arraycopy(depth, 0, prevDepth, 0, depth.length);
            flowPrimed = true;
        }
        // 软先验：让 raycast/跟踪都从这个平移起步（硬接管在 ICP 之后，见 flowPrimary）
        if (flowOk) {
            prior[3] = flowT[0];
            prior[7] = flowT[1];
            prior[11] = flowT[2];
        }

        // ── ②a 每帧分块尺度对齐 ──
        lastScaleKf = 1f;        lastScaleKfSpread = 0f;
        if (frameScaleAlign && lastPred != null) {
            scale.alignBlocks(depth, lastPred, w, h, f, cx, cy, tsdf.truncMu());
            lastScaleKf = scale.lastKf;
            lastScaleKfSpread = scale.lastSpread;
        }

        // ── ② 位姿：帧到图（用旧地图）──
        long t0 = nowMs();
        boolean trackOk = false;
        boolean relocalized = false;
        boolean forcedFuse = false;
        if (hasMap) {
            tracker.setSourceRgb(rgb);      // 颜色一致性闸（v0.11.6）
            float[] tn = tracker.track(depth, w, h, f, cx, cy, prior, rc);
            /**
             * 🔴 这里**不**"内点低也照用旧先验融合"：位姿错了根本落不到同一体素，
             * 同一片表面写到不同体素上，一层层叠起来就是用户说的"面饼"，加权平均救不了。
             * 分三种情况（{@link Tracker#coverage} 是关键）：咬住了⇒用 ICP 位姿；
             * 没咬住但覆盖够⇒扔掉这一帧；地图没覆盖⇒新视角，必须用先验融。
             */
            lastCoverage = tracker.coverage;
            final boolean covered = tracker.coverage >= Tracker.MIN_COVERAGE;
            if (tn != null && tracker.inlier >= MIN_FUSE_INLIER) {
                prior = tn;
                trackOk = true;
                /**
                 * 🔴 **flow 硬接管平移**（`flowPrimary`）：ICP 在这一分量上的解被丢弃。
                 *
                 * <p>为什么能直接丢：A 的受控实验证明深度 ICP 的平移误差来自**逐帧深度不一致**
                 * （同一对帧、给真值先验、仍解出 223 mm），不是初值问题；而位移场残差 0.22 px、
                 * 在 k=0→1 上与 python 真值逐位一致。旋转不动它 —— 位移场的小基线 ω 逐帧累加会漂，
                 * 那一分量继续走陀螺 + ICP。
                 *
                 * <p>覆盖之后要**重算** `lastCorr*`：下游的物理闸/块闸/陀螺可信度都在读它，
                 * 留着 ICP 那个假偏差会把好帧判成"离谱"。
                 */
                if (flowPose && flowOk && flowPoseW != null) {
                    // 纯视觉里程计：整帧位姿（旋转+平移）都由位移场定，ICP 只用来判融合
                    System.arraycopy(flowPoseW, 0, prior, 0, 16);
                    tracker.lastCorrMm = 1000f * PoseGuard.dist(priorIn, prior);
                    tracker.lastCorrDeg = PoseGuard.angleBetween(priorIn, prior);
                }
                if (flowPrimary && flowOk) {
                    prior[3] = flowT[0];
                    prior[7] = flowT[1];
                    prior[11] = flowT[2];
                    tracker.lastCorrMm = 1000f * PoseGuard.dist(priorIn, prior);
                    tracker.lastCorrDeg = PoseGuard.angleBetween(priorIn, prior);
                }
                /**
                 * 🔴 **把单帧平移修正夹在物理上限之内**（`clampCorrection`，默认关）。
                 *
                 * <p>为什么不是"超限就弃帧"：平面场景里 ICP 会**沿平面滑走**，实测修正量
                 * 150~200 mm/帧而真实位移只有 0.3~5 cm/帧 —— 弃帧的话几乎每帧都弃，
                 * 扫描会卡死（离线实测：弃帧后靠"硬融"每 10 帧硬塞一帧，位姿照样滑）。
                 *
                 * <p>夹住则不同：**位姿最多走 maxT**，滑走被限制在可预期范围内，
                 * 地图照常生长，剩下的误差靠先验（视差 / 陀螺）和以后的关键帧位姿图去压。
                 */
                if (clampRotation) {
                    /**
                     * 🔴 **把单帧旋转修正也夹住**（v0.11.7）。
                     *
                     * <p>真机实测（`.tmp/rec/rec-1797098999657`，已经关掉陀螺先验）：
                     * 相机朝向在 24 帧内翻了 **105°**、84 帧时 **174.8°（完全朝后）**，
                     * 而用户只是左右扫 ±20°。**平移夹住了，旋转没夹** ——
                     * `Tracker` 每帧最多能转 15~20°，平面场景里绕法向的旋转又几乎不可观测，
                     * 于是一路翻过去。
                     *
                     * <p>做法：把 ΔR = R_inᵀ·R_out 的转角超过上限的部分按比例缩回去
                     * （Rodrigues：R_new = R_in·exp(θ_max·axis)），转轴方向不变。
                     */
                    final float[] dR = PoseGuard.rotDelta(priorIn, prior);
                    final float tr = dR[0] + dR[4] + dR[8];
                    final float cs = Math.max(-1f, Math.min(1f, (tr - 1f) * 0.5f));
                    final float th = (float) Math.acos(cs);
                    final float thMax = (float) Math.toRadians(PoseGuard.MAX_FRAME_R);
                    if (th > thMax && th > 1e-6f) {
                        final float sx = dR[7] - dR[5], sy = dR[2] - dR[6], sz = dR[3] - dR[1];
                        final float sn = (float) Math.sqrt(sx * sx + sy * sy + sz * sz);
                        if (sn > 1e-6f) {
                            final float k = thMax / th;
                            final float ax = sx / sn, ay = sy / sn, az = sz / sn;
                            /**
                             * 🔴🔴 **2026-12-13 修：这里原来是 `1 − bq·(ay²+az²)`，
                             * 其中 `bq=(1−cosθ)/θ²` 是给「旋转向量」用的，而 ax/ay/az 是
                             * 已经归一化的「单位轴」⇒ 配的系数应该是 `(1−cosθ)`。**
                             *
                             * <p>θ = MAX_FRAME_R = 3° 时 bq ≈ 0.4997：轴如果接近 (0,0,1)，
                             * 对角项就变成 **0.5**（正确值 cos3° = 0.9986）。于是"夹一下转角"
                             * 这一步把位姿的旋转矩阵**压成非正交矩阵**（实测 det = 1.25，
                             * `|R|` 最大元素 0.875）。
                             *
                             * <p>后果极隐蔽：之后所有 raycast / 点-面残差都在"被缩放过的基"上算，
                             * 残差依然很小、ICP 自认拟合良好，但解出来的位姿是错的
                             * （这正是"0.5 cm 解成 22 cm、内点还 0.85"的一个直接原因）。
                             * v9 里 ICP 每帧想转 6° > 3°，所以**几乎每帧都触发**。
                             *
                             * <p>现在改成标准 Rodrigues（单位轴 + cos/sin 形式），并在末尾
                             * 正交归一化一次兜底。与任务 B 在 `Refilter.exp9` 修的是同一个 bug。
                             */
                            final float cth = (float) Math.cos(thMax), sth = (float) Math.sin(thMax);
                            final float vth = 1f - cth;
                            final float[] e = {
                                    cth + vth * ax * ax, vth * ax * ay - sth * az, vth * ax * az + sth * ay,
                                    vth * ax * ay + sth * az, cth + vth * ay * ay, vth * ay * az - sth * ax,
                                    vth * ax * az - sth * ay, vth * ay * az + sth * ax, cth + vth * az * az};
                            // R_new = R_in · e
                            final float[] ri = {priorIn[0], priorIn[1], priorIn[2], priorIn[4], priorIn[5], priorIn[6],
                                    priorIn[8], priorIn[9], priorIn[10]};
                            final float[] rn = new float[9];
                            for (int r = 0; r < 3; r++) {
                                for (int c = 0; c < 3; c++) {
                                    rn[r * 3 + c] = ri[r * 3] * e[c] + ri[r * 3 + 1] * e[3 + c]
                                            + ri[r * 3 + 2] * e[6 + c];
                                }
                            }
                            prior[0] = rn[0]; prior[1] = rn[1]; prior[2] = rn[2];
                            prior[4] = rn[3]; prior[5] = rn[4]; prior[6] = rn[5];
                            prior[8] = rn[6]; prior[9] = rn[7]; prior[10] = rn[8];
                        }
                    }
                    // 兜底：位姿是链式累乘的，任何非正交误差都会翻倍（见 Tracker.orthonormalize）
                    if (orthoPose) Tracker.orthonormalize(prior);
                }
                if (freezeForward) {
                    /**
                     * 🔴 **不许沿光轴走**（v0.11.6，离线 A/B 用）。
                     *
                     * <p>真机实测（`.tmp/rec/board3`）：位姿的 z **单调往前走 1.2 m**，
                     * 地图变成一条隧道（1.86 m 深），而用户只是左右扫。
                     * 原因是点-面残差沿光轴**很敏感**（垂直于平面的位移残差直接等于位移），
                     * 所以只要"这一帧的深度比地图近一点点"，ICP 就往前走一点把它吃掉，
                     * 地图跟着往后退 ⇒ 自洽的失控。
                     *
                     * <p>这里把修正量在**光轴方向**上的分量直接去掉（R 的第三列 = fwd）。
                     * 代价：真的往前走/往后退时地图跟不上（要靠视差/回环补）。
                     */
                    final float fx = prior[2], fy = prior[6], fz = prior[10];
                    final float dxc = prior[3] - priorIn[3], dyc = prior[7] - priorIn[7],
                            dzc = prior[11] - priorIn[11];
                    final float along = dxc * fx + dyc * fy + dzc * fz;
                    prior[3] -= along * fx;
                    prior[7] -= along * fy;
                    prior[11] -= along * fz;
                }
                if (clampCorrection) {
                    final float dx = prior[3] - priorIn[3], dy = prior[7] - priorIn[7],
                            dz = prior[11] - priorIn[11];
                    final float d = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                    if (d > PoseGuard.MAX_FRAME_T) {
                        final float k = PoseGuard.MAX_FRAME_T / d;
                        prior[3] = priorIn[3] + dx * k;
                        prior[7] = priorIn[7] + dy * k;
                        prior[11] = priorIn[11] + dz * k;
                    }
                }
            }
            // 单起点失败（覆盖够但咬不住）时多试几个起点——这一帧本来要丢，多试是白捡。
            // 只在"失败串"的前 2 帧试：快速扫动会连着失败几十帧，每帧烧 5 个起点只会把帧率
            // 越拖越低、帧间差越拖越大（台架：先验偏 20° 时单起点 6.7°，7 个起点 0.02°）。
            /**
             * **周期性重定位**（默认关，`-Ddsh.relocEvery=N` 打开）：每 N 帧对着地图重解一次，
             * 用来压**慢漂移**。
             *
             * <p>为什么需要：`tools/replay/FuseOnly` 实测 —— 用录制位姿把 30 帧融成一张图，
             * 木背板 **58.7 mm**；只融**最后 8 帧**同样位姿只有 **4.0 mm**。位姿短窗内自洽、
             * 整段漂了约 5 cm ⇒ 板厚是**漂移**造成的，靠调 ICP 迭代（5/8/12 次：48.3/53.6/48.2）
             * 和调上限都压不下去，只能让位姿回头对着地图再咬一次。
             *
             * <p>采纳闸很严（`RELOC_ACCEPT_INLIER` + 多起点），错了不收 —— 早先有一次
             * 周期性重定位采纳了 14.95° 的错解，就是闸不够严。
             */
            if (covered && RELOC_EVERY > 0 && frames > 0 && frames % RELOC_EVERY == 0) {
                float[] rl = tracker.trackRelocalize(depth, w, h, f, cx, cy, prior, 8f, 2, 8f);
                /**
                 * 采纳判据：**内点必须比这一帧正常跟踪时更好，且距离变化在防呆范围内**。
                 * 原来只卡 3°/5 cm 距离 —— 但漂移本身就是 5 cm 量级，等于把该修的全拒了
                 * （实测 `relocEvery` 6/10 完全没生效、板厚一动不动）。
                 */
                if (rl != null && tracker.inlier >= RELOC_ACCEPT_INLIER
                        && tracker.inlier >= lastInlier + 0.03f
                        && PoseGuard.angleBetween(prior, rl) <= RELOC_MAX_DEG
                        && PoseGuard.dist(prior, rl) <= RELOC_MAX_M) {
                    prior = rl;
                    trackOk = true;
                    relocalized = true;
                }
            }
            if (covered && !trackOk && selector.failRun() < 2) {
                float[] rl = tracker.trackRelocalize(depth, w, h, f, cx, cy, prior, 8f, 2, 8f);
                if (rl != null && tracker.inlier >= RELOC_ACCEPT_INLIER) {
                    prior = rl;
                    trackOk = true;
                    relocalized = true;
                }
            }

            if (covered && !trackOk) {
                if (selector.failRun() < MAX_FAIL_RUN) {
                    // ICP 跑过（含多起点）但没咬住 ⇒ 不融合：深度要么是错的，要么地图是歪的
                    skipFrame("咬不住");
                    msTrack = nowMs() - t0;
                    msFuse = 0;
                    frames++;
                    return extractNow(w, h);
                }
                // 连丢 MAX_FAIL_RUN 帧：不再丢，硬融一帧当新视角（否则扫描永久卡死）
                forcedFuse = true;
            }
        }
        msTrack = nowMs() - t0;
        lastReloc = relocalized;                // 录制快照
        lastForced = forcedFuse;                // 录制快照
        if (!relocalized) tracker.adaptStride(msTrack);   // 按耗时自动粗/细采样

        // ── ③ 挑帧 ──
        long t1 = nowMs();
        final FrameSelector.Pick pick = selector.decide(
                hasMap, trackOk, forcedFuse, tracker.inlier, tracker.residualMm,
                tracker.coverage, tracker.strideNow(), prior);
        if (pick.skip) {
            lastSameView = pick.sameView;       // 录制快照
            skipFrame(pick.why);
            msFuse = nowMs() - t1;
            frames++;
            return extractNow(w, h);
        }

        /**
         * 重复视角这一帧要融（达到了 REPEAT_MAX_SKIP）时关掉 carve：
         * 视角没动 ⇒ 没有"东西被拿走了"的新证据，carve 只会削掉已建好的面。
         * 实测整段关掉 carve：rescan 接缝 2.7→62.3 mm（同一面被两趟观测叠成两层）。
         */
        // 侵蚀（carve）可以用 `-Ddsh.carve=0` 关掉：位姿一错，后续帧会把首帧的面削掉
        tsdf.carve = carveOn && !pick.sameView;
        lastFrameW = pick.weight;
        lastFused = true;                       // 录制快照（到这儿就一定融）
        lastSameView = pick.sameView;           // 录制快照
        lastCarve = tsdf.carve;                 // 录制快照
        lastTag = forcedFuse ? "硬融"
                : pick.sameView ? "静融"
                : (!hasMap) ? "首"
                : (lastCoverage < Tracker.MIN_COVERAGE) ? "新"      // 新视角，必须长
                : (lastFrameW >= 3 ? "融3" : lastFrameW == 2 ? "融2" : "融1");
        if (!gyroTrust.trusted()) lastTag = "无陀螺" + lastTag;   // 一眼看得出"这一段没用陀螺"
        if (relocalized) lastTag = "重" + lastTag;   // 这一帧是靠多起点救回来的
        if (sJump) lastTag = "s!" + lastTag;         // 这一帧的尺度拟合是离群，被拒了

        /**
         * 🔴 **把"ICP 沿光轴的那一步"折算成深度偏移**（`axisIntoDepth`，默认关）。
         *
         * <p>为什么（2026-12-13 夜，拿 v0.11.10 真机录制定位）：单目深度每帧带一个**整体偏移**，
         * 而"整幅深度同时变小"在点-面残差里与"相机沿光轴前移"**完全等价** ⇒ ICP 每帧都会
         * 忠实地解出一步前移（实测 raw corr 200 mm、夹紧后 ~36 mm/帧）。
         * 134 帧一路走下来就是一条 **4.8 m 的直线** —— 这正是 `cloud3d.py` 画出来的那个
         * 从 (-4.5, 2.2) 连到 (0.5, -0.8) 的斜条，也是用户说的"完全没规律"。
         *
         * <p>做法：把最终位姿相对先验的**轴向分量 a** 从深度里扣掉（平面场景里 Z→Z−a 精确成立），
         * 同时把位姿的平移**退回先验**——相机不动，改深度。轴向位移不超过 `maxT` 才做
         * （真的大步前移还是要让它走）。
         */
        if (axisIntoDepth && hasMap) {
            final float fx = prior[2], fy = prior[6], fz = prior[10];
            final float dx = prior[3] - priorIn[3], dy = prior[7] - priorIn[7], dz = prior[11] - priorIn[11];
            final float along = dx * fx + dy * fy + dz * fz;
            lastAxisMm = along * 1000f;
            if (Math.abs(along) <= axisMaxM) {
                for (int i = 0; i < depth.length; i++) {
                    final float z = depth[i];
                    if (z > 0.05f) {
                        final float zn = z - along;
                        depth[i] = zn > Tsdf.Z_MIN ? zn : 0f;
                    }
                }
                prior[3] = priorIn[3];
                prior[7] = priorIn[7];
                prior[11] = priorIn[11];
            }
        }

        // ── ②c 逐帧深度偏置场修正（见 depthBiasFix 注释）──
        if (skipFuseNow) {
            skipFuseNow = false;
            lastFused = false;
            lastTag = "跳·离谱";
            skipFrame("离谱");
            frames++;
            return extractNow(w, h);
        }
        lastBiasRmsBefore = lastBiasRmsAfter = 0f;
        lastMapAgreeMm = Float.NaN;
        if ((depthBiasFix || mapAgreeMm > 0) && !forcedFuse) {
            lastMapAgreeMm = measureMapAgree(depth, lastPred);
            if (depthBiasFix) removeDepthBias(depth, lastPred, w, h, f, cx, cy);
        }
        /**
         * 🔴 **帧级"深度自洽"闸**（`mapAgreeMm > 0`，默认关）：`>0` 时只让"实测深度和中图预测
         * 整体对得上"的帧进地图。理由：单目深度**每帧各带一个平滑偏差**（中位 54 mm），
         * 位姿再准也压不平 —— 硬融百来帧的结果就是"每帧一条楔形"拼成扇子。
         * 宁可少融、融得准。判据用**中位绝对差**而不是均值（抗局部遮挡）。
         */
        if (mapAgreeMm > 0 && lastMapAgreeMm == lastMapAgreeMm && lastMapAgreeMm > mapAgreeMm) {
            lastFused = false;
            lastTag = "跳·偏置";
            skipFrame("偏置");
            frames++;
            return extractNow(w, h);
        }

        // 硬融时位姿本来就不可信 ⇒ 地图一致性闸必须让开，只剩轮廓闸
        fuseGate.buildPixels(depth, w, h, forcedFuse ? null : lastPred, tsdf.truncMu(), lastFrameW);        lastGatedPct = fuseGate.gatedPct();

        /**
         * 🔴 **物理不可能**闸门：一帧之内手持设备走不了那么远。
         *
         * <p>实测（`--rescan`，原地左右转镜头 ±22°）：第 13 帧 ICP 一拍子改了 316.9 mm
         * （条件数 23637、weakDof=3），随后位姿一路飞到 60 cm 外再没回来，地图被撕成两半
         * ——用户说的「往回再扫一遍，中间歪了一点、像断了」。那一下 inlier 还是 99%：
         * 原地转镜头时平移不可观测，ICP 在零空间里随便跑，唯一能挡的是物理上限。
         */
        /**
         * 🔴🔴 **闸门必须判"夹紧之后真正施加的修正量"**（v0.11.14 修）。
         *
         * <p>原来判的是 {@code tracker.lastCorrDeg/Mm}（ICP 的**原始**解）。可是紧接着的
         * {@code clampRotation / clampCorrection} 已经把真正施加的修正夹到 MAX_FRAME_R / MAX_FRAME_T
         * 之内了 —— 于是出现一个荒谬的耦合：**把上限调更严，闸门反而更严**，帧被丢得更多
         * （实测 maxR 3→0.5：融合 13→3 帧）。
         *
         * <p>现在按 {@code priorIn → prior} 的**实际位移**判；原始值仍留给 {@code gyroTrust}
         * （它要看的是"ICP 想改多少"，用来看陀螺可信度）。
         */
        final float appMm = 1000f * PoseGuard.dist(priorIn, prior);
        final float appDeg = PoseGuard.angleBetween(priorIn, prior);
        if (trackOk && !PoseGuard.physicallyPossible(appDeg, appMm)) {
            /**
             * 🔴 **v0.11.5：这道闸原来只改标签、帧照样融合**（它在挑帧/弃帧决策之后才执行）。
             * 真机实测（`.tmp/rec/board`）116 帧里 68 帧标着"跳·离谱"却全融进了地图，
             * 而这些帧正是把已建好的表面拖走几十毫米的元凶。
             *
             * <p>现在由 {@link #dropImpossible} 控制"真的弃帧"。默认**先关**，因为弃掉之后
             * 扫描会不会卡死要靠离线台架（`tools/replay/Refilter --drop 1 --maxT …`）先量清楚：
             * 平面场景里 ICP 会沿平面滑走（修正量 60~240 mm/帧，而真实位移只有 7.6 mm），
             * 上限设太小会把整段扫描都判掉。**先量再改默认值**，这是这轮学到的规矩。
             */
            if (dropImpossible) {
                /**
                 * 🔴 **只"不融合"，别"不修位姿"**（v0.11.13 修，用户实测：往回扫错位、同一物体出现两次）。
                 *
                 * <p>原来这里直接 {@code return}：位姿停在先验上、ICP 的修正被丢掉。代价是
                 * **漂移再也拉不回来** —— 第二遍扫回来时位姿已经偏了 5 cm，而每一帧都因为
                 * "修正量超限"被丢掉，于是同一块背板被写成两层（实测 z 双峰相距 51 mm、
                 * 两个峰高几乎相等 = 两遍各写一半）。
                 *
                 * <p>现在：位姿照常吃 ICP 的（已被夹紧到 3°/5 cm 的）修正，只是这一帧**不进地图**。
                 * 这样回扫时位姿能自己收敛回去，而不是一路错到底。
                 */
                lastFused = false;
                lastTag = "跳·离谱";
                if (dropKeepsPose) {
                    laterSkip("离谱");          // 位姿保留，融合阶段再跳过
                } else {
                    skipFrame("离谱");
                    frames++;
                    return extractNow(w, h);
                }
            }
            trackOk = false;
            lastTag = "跳·离谱";       // 日志里能一眼看出是这一条挡下的
        }
        /**
         * 🔴 **每一帧的跟踪结果都要参与"陀螺可信度"判断**，哪怕这一帧最后被弃。
         *
         * <p>第一版只在"跟踪成功且要融"的帧上统计，把证据过滤掉了：书架那段 82 帧里
         * 36 帧因修正离谱被判弃，而这 36 帧正是"陀螺先验错了"的证据 —— 只看剩下的 28 帧，
         * 中位数落到阈值以下，判断永远不触发（实测：改了没有任何反应）。
         */
        if (tracker.lastCorrDeg > 0f || tracker.lastCorrMm > 0f) {
            gyroTrust.observe(usedGyro, tracker.lastCorrDeg, frames);
        }

        /**
         * **③b 块级门限**（见 {@code Tsdf.gateBlocks}）：一帧里"咬得住的表面"和"没咬住的边角"
         * 混在一起，按块分开后，内点够的块照常精化，不够的块这一帧连 carve 都不许动。
         * 实测关掉块闸：rescan 接缝 2.7→31.3 mm、静止末帧 3.9→4.2 mm。
         */
        final boolean predValid = PoseGuard.predStillValid(
                trackOk, tracker.lastCorrDeg, tracker.lastCorrMm);
        fuseGate.gateBlocks(tsdf, depth, w, h, f, cx, cy, prior, STITCH_STRIDE,
                (forcedFuse || !predValid) ? null : lastPred);

        tsdf.holdEstablished = FuseGate.hold(
                lastFrameW, tracker.lastCorrDeg, tracker.lastCorrMm);
        lastHold = tsdf.holdEstablished;        // 录制快照
        tsdf.integrate(depth, w, h, f, cx, cy, prior, STITCH_STRIDE, rgb, fuseGate.pixels());
        tsdf.holdEstablished = false;
        frames++;
        selector.noteFuse(prior);
        lastInlier = tracker.inlier;
        msFuse = nowMs() - t1;
        // 记下本帧的旋转增量（相机系）：R_delta = R_in^T · R_out，供下一帧"等速转动"外推
        lastRotDelta = PoseGuard.rotDelta(priorIn, prior);

        // ── ④ 提取（按帧数给显示权重斜坡） ──
        return extractNow(w, h);
    }

    /** 提取一次（上屏用）。显示权重下限按帧数给斜坡：前几帧必须看得见东西。 */
    private Cloud extractNow(int w, int h) {
        long t2 = nowMs();
        final int minW = frames < SHOW_MINW_FRAMES ? 1 : SHOW_MINW_MATURE;
        Cloud c = tsdf.extract(EXTRACT_MAX, minW);
        /**
         * 🔴 **兜底：不许出现"一屏空白"**。
         *
         * <p>门槛提到 3 之后，如果这一段本来就没融几帧（实测真机录制 55 帧里 48 帧是"静止跳过"，
         * 只融了 7 帧），minW=3 的提取结果可能是 **0 个点** —— 用户会以为 App 坏了。
         * 所以点太少时退回 minW=1 重提一次：正常场景仍然看不见鬼点，
         * 稀疏场景至少让人看到东西。
         */
        if (c.n < SHOW_FALLBACK_MIN_POINTS && minW > 1) {
            c = tsdf.extract(EXTRACT_MAX, 1);
        }
        msExtract = nowMs() - t2;
        return c;
    }

    /** 记一笔"这一帧没进地图"。 */
    private void skipFrame(String why) {
        lastFrameW = 0;
        lastTag = "跳·" + why;
        lastSkipWhy = why;                      // 录制快照
        skipped++;
        selector.noteSkip();
    }

    int liveVoxels() { return (int) Math.min(Integer.MAX_VALUE, tsdf.liveVoxels()); }
    /** 本帧 ICP 修正量（度 / 毫米），给日志和状态条用。 */
    private void laterSkip(String why) { skipFuseNow = true; lastSkipWhy = why; }

    float corrDeg() { return tracker.lastCorrDeg; }
    float corrMm()  { return tracker.lastCorrMm; }

    /**
     * 从 {@code depth} 里扣掉"相对地图预测的平滑偏置"（低阶面拟合）。见 {@link #depthBiasFix}。
     *
     * <p>只用"两路都有效、且差得不太离谱（&lt;25 cm）"的像素；两次最小二乘（第二轮按 2.5σ 剔外点）。
     * 扣掉时**限幅 ±8 cm** —— 拟合本身可以很大（地图还没建好时会这样），但不能一次把整帧深度拖走。
     */
    private void removeDepthBias(float[] depth, float[] pred, int w, int h, float f, float cx, float cy) {
        if (pred == null || pred.length != depth.length) return;
        /**
         * 🔴 **先标尺度，再标形状**（2026-12-13 夜，`pair-0-20.png` 定位）。
         *
         * <p>两帧各自都是"书架形状"（说明深度结构是对的），但**同一块书架在帧 20 里落在 2.0 m、
         * 帧 0 里落在 1.0 m** —— 逐帧深度尺度差 1.5~2 倍。只扣一个常数偏置救不了，
         * 必须先把这一帧的**比例**标到地图上：{@code α = median(d/pred)}，再扣形状。
         */
        double alpha = 1.0;
        {
            final float[] r = new float[depth.length];
            int n = 0, valid = 0;
            for (int i = 0; i < depth.length; i++) {
                final float d = depth[i], pp = pred[i];
                if (d > 0.05f) valid++;
                if (d > 0.05f && pp > 0.05f && Math.abs(d - pp) < 1.5f) r[n++] = d / pp;
            }
            /**
             * **两道门槛：覆盖率不够、或者比例分布太散，就不要校正。**
             *
             * <p>为什么加：α 的样本是"这一帧深度 vs 地图射线预测"的重叠区。地图刚建、或者这一帧
             * 转出了已有覆盖时，重叠区可能只占很小一部分，α 就在那点子集上被算出来，
             * 然后**整帧深度按它缩放** —— 一个数把全图改掉。
             * 门槛：① 有效比例像素 ≥ 40%；② 比值四分位距 ≤ 0.35·α（分布集中才叫"整帧尺度差"）。
             *
             * <p>⚠️ 诚实记录（2026-12-13 夜）：加完后在模拟台架与真机 v14 上**数字逐位不变**
             * （α 实测只有 1.012，本来就没触发）。所以它不是任何已知问题的修复，
             * 只是把"会用整帧深度去赌一个小样本"这条路堵上。
             */
            final boolean enough = n >= 200 && n >= 0.40 * valid;
            if (enough) {
                java.util.Arrays.sort(r, 0, n);
                alpha = r[n / 2];
                final double q1 = r[n / 4], q3 = r[(3 * n) / 4];
                if (!(alpha > 0.4)) alpha = 0.4;
                if (alpha > 2.5) alpha = 2.5;
                if ((q3 - q1) > 0.35 * alpha) alpha = 1.0;   // 分布太散 ⇒ 不可信，别动
            }
            lastDepthAlpha = (float) alpha;
            if (Math.abs(alpha - 1.0) > 0.01) {
                for (int i = 0; i < depth.length; i++) {
                    if (depth[i] > 0.05f) depth[i] /= (float) alpha;
                }
            }
        }
        final double[] a = new double[36], b = new double[6];
        final float[] r = new float[depth.length];
        // 第一轮：全部有效像素
        int n = 0;
        for (int v = 0; v < h; v++) {
            for (int u = 0; u < w; u++) {
                final int i = v * w + u;
                final float d = depth[i], p = pred[i];
                if (!(d > 0.05f) || !(p > 0.05f)) { r[i] = Float.NaN; continue; }
                final float e = d - p;
                if (Math.abs(e) > 0.25f) { r[i] = Float.NaN; continue; }
                r[i] = e;
                accumulate(a, b, basis(u, v, f, cx, cy), e);
                n++;
            }
        }
        if (n < 200) return;
        if (!solve6(a, b)) return;
        // 第二轮：按第一轮残差的 2.5σ 剔外点
        java.util.Arrays.fill(a, 0);
        java.util.Arrays.fill(b, 0);
        double s2 = 0;
        for (float e : r) if (e == e) s2 += e * e;
        final double sig = Math.sqrt(s2 / Math.max(1, n));
        int n2 = 0;
        for (int v = 0; v < h; v++) {
            for (int u = 0; u < w; u++) {
                final int i = v * w + u;
                final float e = r[i];
                if (e != e || Math.abs(e) > 2.5 * sig + 1e-3) continue;
                accumulate(a, b, basis(u, v, f, cx, cy), e);
                n2++;
            }
        }
        if (n2 < 200 || !solve6(a, b)) return;
        /**
         * 扣掉（限幅），并统计前后 RMS。
         *
         * 🔴 **限幅从 ±8 cm 收到 ±2 cm，并且"收益不够就不扣"**（2026-12-13 夜）。
         * 八参数/六参数拟合在"预测只覆盖一小片"时可以把整帧深度拖走 8 cm。
         * 现在的规则：扣完必须把残差能量至少降 10%，否则一点都不扣（宁可不改，不要改坏）。
         * ⚠️ 与 α 门槛一样：在台架与真机 v14 上数字逐位不变，属于"堵路"而不是"治病"。
         */
        final float[] fitBuf = new float[depth.length];
        double before = 0, after = 0;
        int m = 0;
        for (int v = 0; v < h; v++) {
            for (int u = 0; u < w; u++) {
                final int i = v * w + u;
                final float e = r[i];
                if (e != e) continue;
                double fit = 0;
                final double[] g = basis(u, v, f, cx, cy);
                for (int k = 0; k < 6; k++) fit += b[k] * g[k];
                if (fit > 0.02) fit = 0.02;
                if (fit < -0.02) fit = -0.02;
                fitBuf[i] = (float) fit;
                before += e * e;
                after += (e - fit) * (e - fit);
                m++;
            }
        }
        if (m > 0) {
            lastBiasRmsBefore = (float) (1000 * Math.sqrt(before / m));
            lastBiasRmsAfter = (float) (1000 * Math.sqrt(after / m));
        }
        if (m > 0 && after < 0.90 * before) {
            for (int i = 0; i < depth.length; i++) {
                if (fitBuf[i] != 0f && depth[i] > 0.05f) depth[i] -= fitBuf[i];
            }
        }
    }

    /**
     * 把 {@code depth} 的**整体尺度**标到地图预测上：{@code α = median(depth/pred)}，
     * 然后 {@code depth /= α}。返回 α（1 = 没改）。样本不足原样返回。
     *
     * <p>只用"两路都有效、比值不离谱"的像素，取**中位**（抗局部遮挡/前景）。
     * α 夹在 [0.4, 2.5]：超出这个范围说明这一帧根本对不上，别硬拉。
     */
    private static float calibrateDepthScale(float[] depth, float[] pred) {
        if (pred == null || pred.length != depth.length) return 1f;
        final float[] r = new float[depth.length];
        int n = 0;
        for (int i = 0; i < depth.length; i++) {
            final float d = depth[i], pp = pred[i];
            if (d > 0.05f && pp > 0.05f && Math.abs(d - pp) < 1.2f) r[n++] = d / pp;
        }
        if (n < 200) return 1f;
        java.util.Arrays.sort(r, 0, n);
        float a = r[n / 2];
        if (!(a > 0.4f)) a = 0.4f;
        if (a > 2.5f) a = 2.5f;
        if (Math.abs(a - 1f) < 0.01f) return 1f;
        for (int i = 0; i < depth.length; i++) {
            if (depth[i] > 0.05f) depth[i] /= a;
        }
        return a;
    }

    /** 实测深度与地图预测深度的**中位绝对差**（米）；样本不足返回 NaN。 */
    private static float measureMapAgree(float[] depth, float[] pred) {
        if (pred == null || pred.length != depth.length) return Float.NaN;
        int n = 0;
        for (int i = 0; i < depth.length; i++) {
            if (depth[i] > 0.05f && pred[i] > 0.05f && Math.abs(depth[i] - pred[i]) < 1.0f) n++;
        }
        if (n < 200) return Float.NaN;
        final float[] r = new float[n];
        int k = 0;
        for (int i = 0; i < depth.length; i++) {
            if (depth[i] > 0.05f && pred[i] > 0.05f && Math.abs(depth[i] - pred[i]) < 1.0f) {
                r[k++] = Math.abs(depth[i] - pred[i]);
            }
        }
        java.util.Arrays.sort(r, 0, n);
        return r[n / 2];
    }

    /** 6 个基函数：1, x, y, xy, x², y²（归一化坐标）。 */
    private static double[] basis(int u, int v, float f, float cx, float cy) {
        final double x = (u - cx) / f, y = (v - cy) / f;
        return new double[]{1, x, y, x * y, x * x, y * y};
    }

    private static void accumulate(double[] a, double[] b, double[] g, double e) {
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) a[i * 6 + j] += g[i] * g[j];
            b[i] += g[i] * e;
        }
    }

    /** 6×6 高斯消元（带主元）。顺序太小，不值得上库。 */
    private static boolean solve6(double[] a, double[] b) {
        for (int c = 0; c < 6; c++) {
            int piv = c;
            for (int r = c + 1; r < 6; r++) if (Math.abs(a[r * 6 + c]) > Math.abs(a[piv * 6 + c])) piv = r;
            if (Math.abs(a[piv * 6 + c]) < 1e-12) return false;
            if (piv != c) {
                for (int k = 0; k < 6; k++) { final double t = a[c * 6 + k]; a[c * 6 + k] = a[piv * 6 + k]; a[piv * 6 + k] = t; }
                final double t = b[c]; b[c] = b[piv]; b[piv] = t;
            }
            for (int r = 0; r < 6; r++) {
                if (r == c) continue;
                final double m = a[r * 6 + c] / a[c * 6 + c];
                if (m == 0) continue;
                for (int k = c; k < 6; k++) a[r * 6 + k] -= m * a[c * 6 + k];
                b[r] -= m * b[c];
            }
        }
        for (int i = 0; i < 6; i++) b[i] /= a[i * 6 + i];
        return true;
    }
    int blocks() { return tsdf.blockCount(); }
    float residualMm() { return tracker.residualMm; }
    float inlier() { return tracker.inlier; }
}
