package com.dsh.scan;

import java.util.Arrays;
import java.util.Locale;

/**
 * TSDF（截断符号距离场）：8³ 体素块 + 块哈希 + 滚动窗口 + LRU。
 *
 * 移植自 `dsh-play-now/packages/visual/tsdf.js`（PC 端已实测跑通，857 行）。
 * **接口与算法照抄，不改公式**；注释里标 🔴 的都是范本用实测数字换来的坑，
 * 改任何一条都会静默退化（不报错、只是地图变差），所以先读再动。
 *
 * ## 为什么手机上要用 TSDF（而不是现在的点云去重）
 *
 * 点云去重只能回答"这个 2 cm 格子里有没有点"，回答不了"这个格子离表面有多远"。
 * 于是同一个面被看到 30 次，就在这个面上堆出 30 层壳（每帧的噪声都各留一份），
 * 相邻帧稍微有点位姿误差就是"边缘对不上"。
 * TSDF 把 30 次观测**加权平均到同一个体素里**，噪声按 √N 收敛，一个面就是一层；
 * 而且它自带"空/实"符号，零交叉就是表面 —— 这才是"拼"而不是"叠"。
 *
 * ## 三个写死的约定
 *
 * 1. **符号**：`s > 0` = 空（表面之前），`s < 0` = 实（表面之后）。梯度朝外。
 * 2. **坐标**：世界系（米），和 `Twc` 同一个系；`integrate` 的入参、`extract` 的
 *    出参都是这个系。相机系只出现在"像素 → 射线"这一步里。
 * 3. **`Twc` 是 4×4 行优先（世界 ← 相机）**：世界点 = Twc · (x_cam, y_cam, z_cam, 1)。
 *    相机系 = x 右、y 上、z 前（和 `CloudView` / `Icp` 一致）。
 *    ⇒ R 的**三列**分别是 right / up / fwd。
 *
 * ## 内存账（为什么是 8³ 而不是范本的 16³）
 *
 * 一块 8³ = 512 体素：sdf 2 B + 权重 1 B + 颜色 4 B = 3.5 KB/块。
 * 4000 块 = 14 MB，手机上可以接受。16³ 一块就是 28 KB，4000 块 = 112 MB —— 装不下。
 * 代价是"块"这个粒度更细 ⇒ 同一条光线穿过的块数多 2 倍（哈希探测多），
 * 但块内步进少 2 倍，总量差不多，内存却省 8 倍。这是手机端唯一划算的取舍。
 *
 * ## 每帧顺序（由 Stitch 保证，这里只提醒）
 *
 * ```
 * raycast(先验位姿) → D_pred → solveScale → Z → ICP → integrate(Z, T_new) → extract
 * ```
 * 🔴 **先融合再跟踪 = 拿刚被自己污染的模型验证自己**（自我确认，越跑越偏）。
 */
final class Tsdf {

    // ─────────────────────────────── 常量 ───────────────────────────────

    /** 块边长（体素）。8³ = 512 体素/块。理由见类注释的"内存账"。 */
    static final int BLOCK = 8;
    static final int BVOX = BLOCK * BLOCK * BLOCK;      // 512
    static final int SHIFT = 3;                          // log2(BLOCK)
    static final int MASK = BLOCK - 1;

    /** 权重上限（0..64）。64 意味着"最近 64 帧等权"，再老的观测就不再压新观测。 */
    static final int W_MAX = 64;

    /** sdf 归一化：s ∈ [-1,1] 存成 short 的 ±32767（分辨率约 3 µm @μ=0.1m）。 */
    static final float SDF_SCALE = 32767f;

    /**
     * 有效深度区间（米）。比范本的 [0.3, 16] 收紧到 [0.25, 12]：
     * 手机单目在 12 m 外的深度 σ ∝ Z² 已经烂到不能用，收进来只会往地图里灌噪声。
     */
    /**
     * 🔴 **v0.11.4：Z_MIN 0.25 → 0.06**。
     *
     * <p>地图米在 v0.11.4 整体缩小了约 4 倍（`CloudView.TARGET_Z` 2.5 → 0.6），
     * 这个"近处不要"的门限必须跟着缩，否则**近处物体整片被丢**（实测手持扫书架时
     * 最近的物体约 0.2 m 真值 ⇒ 旧门限下直接出局）。
     */
    static final float Z_MIN = 0.06f, Z_MAX = 12f;

    /**
     * 滚动窗口边长（米）。范本是 100 m（等于关掉），手机上没必要：
     * 真正的容量上限是 `maxBlocks`，窗口只负责挡住"位姿跳变/瞬移"把整张图拖走。
     * 12 m ⇒ 半窗 15 块（块边长 0.4 m），一个人举着手机扫一间屋子够用。
     */
    static final float WINDOW_M = 12f;

    /**
     * 掠射面放宽的下限（见 {@link #integrate} 里 slopeK 那段）。
     * 范本实测：0.15 会让远处掠射面拿到过大放宽（P90 到 24 cm），0.50 最稳。
     */
    static final float OBLIQUE_MIN = 0.5f;

    /** raycast 的最近起点（米）。更近的东西是"贴脸"，深度网本来也不可信。 */
    static final float T_NEAR = 0.3f;

    /**
     * 深度权重参考距离（米）：**σ ∝ Z²** ⇒ 对精度加权就是 **w ∝ 1/Z²**。
     *
     * 这是"按有用程度更新"的落点（范本 `tsdf.js` 的 `weightOf(Z)`，移植时漏了）：
     * 同一个体素被 1 m 的观测和 6 m 的观测各看一次时，等权平均等于让噪声大 36 倍的那个
     * 说了算。改成 1/Z² 之后，2 m 以内保持原权重（那里深度网的相对误差最小），
     * 远处按平方衰减 —— 而且**只降不升**（`dq = min(1, zRef/Z)`），
     * 免得近处的权重被放大到把 W_MAX 顶满、把老数据完全挤掉。
     *
     * 3.5 m 是这个数的一倍半：dq=0.33 ⇒ 好帧（w=3）在 3.5 m 只剩 w=1，
     * 8 m 处 dq 已经低于 0.25，被 `Math.max(1, ...)` 兜底成 1（不再继续降到 0）。
     */
    static final float DEPTH_W_REF = 2.0f;

    // ───────────────────────── 融合保护（"别把清楚的数据弄乱"）─────────────────────────

    /**
     * carve 保护阈值：**权重到这个数就算"被很多帧反复确认过"**，一帧掠射光不许把它打折。
     *
     * <p>台架扫描（FuseBench sweep C，W = 8/16/32/48 × AGE=2，F2 带抖动 100 帧 + F3）：
     * <pre>
     *   W≥ 8  carved 6513   F3 幽灵 3      W≥32  carved 23709  F3 幽灵 3
     *   W≥16  carved 15165  F3 幽灵 3      W≥48  carved 27967  F3 幽灵 2
     *   平均权重四组全是 58.9（已经顶到 W_MAX=64），w<32 的体素数 4555~4571（差 16 个）
     * </pre>
     * ⇒ 在这个以 3 m 墙面为主体、权重早就饱和的合成场景里，**W 取多少量不出收益差**。
     * 取 32 的理由是语义而不是数字：32 = W_MAX 的一半，"被十几帧确认过"才配得上
     * "不相信某一帧的单条光线"；取 8 会把刚长出来、本该继续被修正的表面也一起保护住
     * （那正是 docs 里写的反例），所以不取更小的。
     */
    static final int CARVE_PROTECT_W = 32;

    /**
     * carve 保护的"最近确认窗口"（帧），**按体素**判（见 {@link #qage} 的打包）。
     *
     * <p>为什么要它：如果只判"这一帧有没有被正面覆盖"，那么一个**东西真的被搬走**之后，
     * 旧表面正好永远不被覆盖 ⇒ 永远受保护 ⇒ 幽灵清不掉。
     *
     * <p>🔴 不能用块级的 `mlast` 近似（实测 F3 幽灵 331 只）：一块 0.4 m
     * 会同时装下箱子的侧面和它脚下的地板，地板一直在被看 ⇒ 块级"最近确认"永远新鲜
     * ⇒ 箱子幽灵永远受保护。必须落到体素。
     *
     * <p>取值 2 的依据（sweep C，W=32）：F3 幽灵 AGE=1 → 1、2 → 3、3 → 4；
     * F1 裸融的存活率对 AGE 不敏感（都是 40.2%，因为 F1 的伤害通路是加权平均，不是 carve）。
     * ⇒ AGE 越小幽灵清得越快、越大保护越久。取 2 是"给静止重扫留两帧余量"与
     * "幽灵仍 ≤ 5"的交点。
     */
    static final int CARVE_PROTECT_AGE = 2;

    /**
     * 块内点的判据：这一帧的深度和地图预测深度差在 {@code BLOCK_INLIER_MU}·μ 以内算内点。
     *
     * <p>🔴 <b>不能用逐像素闸那个 3μ（0.3 m）</b>。台架 F1 实测：融合位姿偏 3°/2° 时，
     * 3 m 处的表面整体错位 ≈ 3·sin3° = 157 mm，**远小于 300 mm** —— 逐像素闸一条都拦不住，
     * 块内点率也接近 1.0，于是这 10 帧全部融进去，原来清楚的面被加权平均拖走
     * 47 mm（p50），建图阶段那批点只有 40% 还在 1 cm 内。3μ 只够抓"离群像素"，
     * 抓不住"整帧系统性错位"——后者恰恰就是"一动就乱"。
     *
     * <p>0.3μ = 30 mm 的依据（FuseBench F1s 扫描 0.3/0.5/0.8/1.5μ × 内点率 0.45/0.55/0.65）：
     * 偏 3°/2° 那 10 帧的存活率是 91.3 / 80.8 / 65.5 / 42.4（内点率 0.55），单调 ⇒ 阈值就是标尺。
     * 另一头（F2s 好帧走完整 Stitch 通路）0.3μ 时 300 多块里误杀 0~2 块、壳厚不变
     * ⇒ 30 mm 卡在"噪声上限（3 m 处 σ=22 mm）"和"错位下限（3° 在 2 m 处 105 mm）"之间。
     */
    static final float BLOCK_INLIER_MU = 0.3f;

    /**
     * 块内点率下限。整帧一个 0.45（Stitch.MIN_FUSE_INLIER）的问题是**一个数管全图**：
     * 一帧里一半表面咬得很死、一半（刚露出来的边角）对不上时，取平均会把两半都判成"能融"
     * 或都判成"不能融"。
     *
     * <p>0.55 是量出来的（FuseBench F1s 扫描 0.45/0.55/0.65，mu=0.3μ）：
     * 存活率 86.6 / 91.3 / 95.8。0.65 更保险，但它也会把"刚露出来的边界块"一起判掉，
     * 而边界块正是新区域的第一排邻居；0.55 已经过线（≥90%）且留了余量，所以取 0.55。
     * 只在块内样本数 ≥ {@link #MIN_BLOCK_SAMPLES} 时才判，样本太少的块一律放行
     * （小块样本的比率噪声大，宁可放行也别误杀新区域）。
     */
    static final float MIN_BLOCK_INLIER = 0.55f;

    /** 块内点率的最小样本数（像素数）。低于它不判（见 {@link #MIN_BLOCK_INLIER}）。 */
    static final int MIN_BLOCK_SAMPLES = 12;

    // ─────────────────────────────── 配置 ───────────────────────────────
    final float voxel;
    final float trunc;
    final int maxBlocks;

    private final float invVoxel;

    // ─────────────────────────────── 块池 ───────────────────────────────
    // 一块一条：sdf（short，归一化）、wht（byte，权重）、col（打包 ARGB）。
    // 三份平行数组 + 槽位号，避免每块一个对象的 GC 抖动（范本同样理由）。
    private short[] sdf;
    private byte[] wht;
    private int[] col;
    /**
     * 每体素"历史最好观测质量 + 最近被正面覆盖的帧号"（打包在一个字节里）。
     *
     * <pre>
     *   bit 0..2 : 历史最好质量 q（1..4，0 = 没有数据）
     *   bit 3..7 : 最近一次被融合带正面覆盖时的 {@code frame & 31}
     * </pre>
     *
     * <p>为什么打包：两件事都要**逐体素**、又都值 1 B/体素（4000 块 × 512 = 2 MB）。
     * 拆成两个数组就是 4 MB。5 位帧号在 32 帧后回绕，`age` 只在 0..AGE 这个小窗口里
     * 有意义（AGE=2），回绕造成的误判最多是"一个 32 帧没被看过的老体素偶尔多保护 2 帧"，
     * 代价可接受（F3 实测幽灵 3 只，基线 1 只）。
     *
     * <p>🔴 它和 {@code sdf/wht/col} 是同一个池的平行数组：`grow()` 扩容要一起搬、
     * `allocBlock()` 要一起清、`reset()` 要一起清零。漏任何一处都会读到上一个块的垃圾
     * （这个坑项目里踩过：扩容之后新半区全是 0，表现为"新扫的区域怎么扫都不清楚"）。
     */
    private byte[] qage;
    /**
     * 每块这一帧的融合许可（0 = 未判/新块 = 放行，1 = 通过，2 = 拒绝）。
     * 按**槽位**索引（不是池下标），所以只有 maxBlocks 字节。
     */
    private byte[] bpass;
    /** 块级门限的统计缓冲（按槽位）。4 KB × 2。 */
    private final int[] bIn, bTot;
    private int cap;          // 池槽位数（会翻倍扩容，上限 maxBlocks）
    private int used;         // 分配到的最高槽位（0..used-1）

    // 每槽元数据（按 maxBlocks 一次性开好，扩容时不用搬家）
    private final int[] mbx, mby, mbz, mlast;
    private final boolean[] live;
    private int nBlocks;

    // 空闲槽位（栈）
    private final int[] freeStack;
    private int freeN;

    // ─────────────────────────── 块哈希（key → slot） ───────────────────────────
    /**
     * 开放寻址，**双数组**：`tKey` 放 32 位块 key，`tSlot` 放槽位号。
     * 不用 `HashMap<Long,Integer>`：4000 块 × (entry 对象头 + 装箱 Long + 装箱 Integer)
     * 就是几千个对象，每次淘汰/新建都产生垃圾；两条裸 int 数组 64 KB 搞定。
     *
     * 🔴 为什么不是范本那样的"key → slot 单数组"：key 已经用满 32 位，塞不下槽位号了。
     */
    private final int[] tKey;
    private final int[] tSlot;
    private final int tMask;

    /**
     * 单条块查询缓存（`slotOf` 用）。
     *
     * 为什么值得：`sdfWorld` 一次三线性插值要查 8 个角，而**采样点落在块内部**时
     * 8 个角全在同一个块里 —— 8 次哈希探测塌成 1 次。这是 raycast 能从"每像素几十
     * 次探测"降到"十几次"的关键。0 = 空（key 不可能是 0，见 {@link #keyOf}）。
     * 🔴 分配/释放块时**必须清**，因为它也会缓存"这个 key 不存在"。
     */
    private int cacheKey;
    private int cacheSlot;

    // ─────────────────────────────── 状态 ───────────────────────────────
    private int frame;
    private float centerX, centerY, centerZ;

    /** raycast / extract 复用的对象（不每帧 new，见各自类注释）。 */
    private Raycast rcCache;
    private final Cloud cloud = new Cloud(0);

    // ─────────────────── 诊断：上一帧对地图做了什么（**纯统计，不参与任何写入决策**）───────────────────
    //
    // 为什么要有：用户的症状是「扫完一个地方，**再回去扫一次**，原来的数据就变得特别乱」。
    // 要在电脑上回答"乱是怎么发生的"，必须知道**每一帧动了地图的哪一部分、动了多少**：
    // 是长出了新体素（正常）、还是把已建好的表面拖走了（位移）、还是把它削掉了（carve）。
    // 没有这几个数，录制里只有位姿，重放出来只能看"最后糊了"，看不出"哪一帧开始糊、为什么"。
    //
    // 🔴 纪律：这些计数器**只读**，不许任何判据读它们（否则统计就变成了策略，行为会变）。

    /** 上一帧**新建**的体素数（原来 w=0，这一帧第一次有数据）。 */
    int lastNew;
    /** 上一帧走"加权平均"分支（**真的拖动了表面**）的体素数。 */
    int lastRefined;
    /** 上一帧被 {@link #holdEstablished} 冻住（只加权、不动表面）的体素数。 */
    int lastHeld;
    /** 上一帧触发"强矛盾砍半"（新旧符号相反且旧值很自信）的体素数。 */
    int lastConflict;
    /** 上一帧被 carve 打折的体素数；{@link #lastCarvedEst} 是其中"已建立"（w ≥ holdMinW）的。 */
    int lastCarved, lastCarvedEst;
    /**
     * 上一帧在**已建立**体素（w0 ≥ {@link #EST_W}）上造成的表面位移（米）：样本数 / 合计 / 最大。
     *
     * <p>这就是"原来的数据被拖乱"的**直接量**：新建体素不算，能长出东西是本分；
     * 已建立的表面被一帧拖走 3 cm 才是病。
     */
    int lastEstN;
    double lastEstMoveSum;
    float lastEstMoveMax;
    /**
     * 上一帧里"单条光线步数触到安全网上限"的次数（正常恒为 0）。
     * <p>非 0 就是**有病的数据**（位姿或深度出现 Inf/NaN，或截断宽度 muK 爆掉），
     * 见 {@code integrate} 里 {@code for(;;)} 开头的那段注释。留给调用方当健康指标用。
     */
    int badRays;
    /** "已建立"的下限（权重）。8 ≈ 被 3~4 帧确认过，比 holdMinW=24 宽，能抓到"正在被拖走"的过程。 */
    static final int EST_W = 8;

    // ─────────────────────────── 融合保护（三条，恒开；关掉的实测代价见各自注释） ───────────────────────────

    /**
     * 自由空间侵蚀（"东西被拿走/被挖掉"能不能跟上，全靠它）。
     *
     * TSDF 只在表面 ±μ 的壳子里更新。物体消失之后，那块体素离**新**表面 1 m 远，
     * 永远落不进带子 ⇒ 没有任何观测能改它 ⇒ 点云里留着一层幽灵壳，**不会自己消失**。
     * 加权、遗忘因子、提高权重上限都救不了 —— 因为根本没有观测进来。
     * 所以必须显式清：沿每条光线把"表面前方"的**已存在**体素往下打折，
     * 连续几次才清零（一次坏观测不该抹掉一堵真墙）。
     */
    boolean carve = true;

    /**
     * **已建立体素不许被低置信度的观测拖动**（默认关，由 `Stitch` 按帧开启）。
     *
     * <p>用户的描述是判据：「我一转镜头，一部分不在视野里了，新更新的东西就会把这个矩形
     * **位移一点**，导致它看起来被压扁」。这正是"只有视野内的像素会更新"的后果：
     * 重叠区被新位姿（哪怕只差 1°）一点点拖走，非重叠区留在原地 ⇒ 两者之间出现剪切。
     *
     * <p>做法：`W >= holdMinW`（默认 24，"被十几帧确认过"）的体素，在帧置信度不足时
     * **只增加权重、不改变表面位置**。这样新观测进不来的是"既有面"的位移，
     * 而不是新信息本身 —— 新区域仍然是空体素，照常长出来。
     */
    boolean holdEstablished = false;

    /** 多重视为"已建立"的权重下限（和 {@link #CARVE_PROTECT_W} 同一语义）。 */
    static final int holdMinW = 24;

    /*
     * **carve 保守化**（恒开，见 {@code carveFree}）：{@code w ≥ CARVE_PROTECT_W} 且最近
     * {@link #CARVE_PROTECT_AGE} 帧内**被融合带正面确认过**的体素**不打折**（原样留着）。
     *
     * <p>为什么不是"这一帧没被覆盖才保护"：台架 F2 实测那样写等于没写 —— 掠射面上相邻像素的
     * 深度差很大，一个体素经常**同时**被 A 光线正面覆盖、被旁边 B 光线当成"表面前方"。
     * 让"猜测"赢没有道理。改成"最近确认过就保护"之后，F2 带抖动那组的 carve 命中数
     * 31358 → 23709（−24%），而 F3 的幽灵照样清得掉（1 → 3，仍 ≤5）——
     * 因为东西真搬走之后没有观测再落到它身上，age 两三帧就超窗。
     *
     * <p>⚠️ 实测边界（写在这里免得下次误判）：F2 的**平均权重不动**（61.0 → 61.0 / 58.9 → 58.9），
     * 因为权重早就顶到 W_MAX=64，被削的几乎都是低权重的边缘体素。这条保护的价值是
     * "不再多削"，不是"把权重推高"。
     */
    /*
     * **体素级只升不降保护**（默认开）：新观测质量低于该体素的历史最好质量时，
     * 权重增量压到 1（仍然更新，但拉不动）。
     *
     * <p>为什么不是"不更新"：完全不更新会让"东西真的变了"永远改不动（幽灵面永久化）。
     * 压到 1 时一帧最多拉 {@code 1/(w+1)}：w=64 时 1.5%，几十帧也翻不过来 ⇒ 相当于冻结，
     * 但保留了"慢慢跟上"的能力。
     *
     * <p>⚠️ 实测边界：这条保护的收益**取决于帧权重分布**。`DEPTH_W_REF=2 m` 那一步已经把
     * 3 m 外的帧压到 1，而台架 F1 的低质量专项（建图 w=3、坏帧 w=2，40 帧）量出来是
     * 35.8% → 36.0% —— **没有可测差别**。它真正起作用的场景是近场（1~2 m）同一个体素
     * 同时被 w=4 的好帧和 w=2 的中等帧覆盖。所以：默认开（代价只有一个字节的读改），
     * 但别指望它在远景为主的走廊/大厅里救回什么。
     */
    /*
     * **块级融合门限**：{@link #gateBlocks} 按块统计内点率，只让够格的块参与更新，
     * 其余块这一帧一个体素都不动（连 carve 也不许动 —— 位姿不可信的帧没资格抹东西）。
     * <p>实测关掉：`--rescan` 接缝 2.7→31.3 mm、静止末帧 3.9→4.2 mm。
     */

    /** extract 的显示权重下限（1 = 只看"有没有数据"；2 以上会滤掉只看过一眼的点）。 */
    private int showMinW = 1;

    // ─────────────────────────────── 构造 ───────────────────────────────

    /**
     * @param voxel     体素边长（米），建议 0.05
     * @param truncMu   截断距离 μ（米），建议 2 个体素 = 0.10
     *                  （范本实测：2 体素比教科书的 4 体素覆盖率更高、P90 更小 ——
     *                   我们的观测比 Kinect 密，宽带子只会把前景/背景糊进同一批体素）
     * @param maxBlocks 块数硬上限，建议 4000（≈14 MB）
     */
    Tsdf(float voxel, float truncMu, int maxBlocks) {
        if (!(voxel > 0f)) voxel = 0.05f;
        if (!(truncMu > 0f)) truncMu = 0.10f;
        if (maxBlocks < 1) maxBlocks = 4000;

        this.voxel = voxel;
        this.trunc = truncMu;
        this.maxBlocks = maxBlocks;
        this.invVoxel = 1f / voxel;

        this.cap = Math.min(maxBlocks, 256);
        this.sdf = new short[cap * BVOX];
        this.wht = new byte[cap * BVOX];
        this.col = new int[cap * BVOX];
        this.qage = new byte[cap * BVOX];

        // 按槽位的元数据：一次开满 maxBlocks（和 mbx/mby/mbz 一样，扩容不搬家）
        this.bpass = new byte[maxBlocks];
        this.bIn = new int[maxBlocks];
        this.bTot = new int[maxBlocks];

        this.mbx = new int[maxBlocks];
        this.mby = new int[maxBlocks];
        this.mbz = new int[maxBlocks];
        this.mlast = new int[maxBlocks];
        this.live = new boolean[maxBlocks];
        this.freeStack = new int[maxBlocks];

        int t = 1024;
        while (t < maxBlocks * 2) t <<= 1;
        this.tKey = new int[t];
        this.tSlot = new int[t];
        this.tMask = t - 1;

        this.cacheKey = 0;
        this.cacheSlot = -1;
    }

    /**
     * 清空地图。**池数组保留**（不重新 new）—— 这样"扫完一间屋子再扫下一间"
     * 不会在手机上触发一次 14 MB 的分配（那一下必然掉帧）。
     */
    void reset() {
        Arrays.fill(tKey, 0);
        Arrays.fill(tSlot, 0);
        // 槽位 0..used-1 的体素数据不逐个清：`live` 全清之后没人会读它们，
        // 下次分配时会按块 memset（见 allocBlock）。
        Arrays.fill(live, false);
        Arrays.fill(qage, (byte) 0);
        Arrays.fill(bpass, (byte) 0);
        nBlocks = 0;
        used = 0;
        freeN = 0;
        frame = 0;
        centerX = centerY = centerZ = 0f;
        cacheKey = 0;
        cacheSlot = -1;
        cloud.clear();
        if (rcCache != null) {
            Arrays.fill(rcCache.depth, 0f);
            Arrays.fill(rcCache.hit, false);
        }
    }

    // ─────────────────────────────── 键 / 哈希 ───────────────────────────────

    /**
     * 块坐标 → 32 位 key。越界返回 -1（当"块不存在"，不报错）。
     *
     * 🔴🔴 **key 必须是正数，最高位不许用**。
     *
     * 🔴 不能用范本的 11/10/11 位排法（x 放在第 21 位）：
     * `bx >= 0`（世界 x > 0，也就是**半个世界**）时 `x<<21` 正好顶到符号位，
     * key 变成负数 —— 而下游一律用 `key < 0` 表示"无效"、`key > 0` 表示"有效"，
     * 结果 x>0 的所有块被**静默丢弃**：不报错、不崩，只是地图只有左半边。
     * （范本跑在 JS 里，Number 是 53 位整数，压根没有这个问题。）
     *
     * 修法：总位宽压到 31 位 —— x 11 位（±409 m）、y 10 位（±205 m）、
     * z 10 位（±205 m），一块 0.4 m，窗口才 12 m，这个范围绰绰有余。
     *
     * 🔴 key==0 与哈希表的"空槽哨兵"冲突，而 key==0 恰好只对应
     * (-1024,-512,-512) 这一个远在天边的块 ⇒ 直接返回 -1 丢掉它。
     */
    private static int keyOf(int bx, int by, int bz) {
        int x = bx + 1024, y = by + 512, z = bz + 512;
        if (x < 0 || x >= 2048 || y < 0 || y >= 1024 || z < 0 || z >= 1024) return -1;
        int k = (x << 20) | (y << 10) | z;
        return k == 0 ? -1 : k;
    }

    private static int hash(int k) {
        k ^= k >>> 16;
        k *= 0x7feb352d;
        k ^= k >>> 15;
        k *= 0x846ca68b;
        k ^= k >>> 16;
        return k;
    }

    private int findSlot(int key) {
        int h = hash(key) & tMask;
        for (int n = 0; n < tKey.length; n++) {
            int k = tKey[h];
            if (k == 0) return -1;
            if (k == key) return tSlot[h];
            h = (h + 1) & tMask;
        }
        return -1;
    }

    /** 带单条缓存的 {@link #findSlot}。见 {@link #cacheKey}。 */
    private int slotOf(int key) {
        if (key < 0) return -1;
        if (key == cacheKey) return cacheSlot;
        int s = findSlot(key);
        cacheKey = key;
        cacheSlot = s;
        return s;
    }

    private void insertKey(int key, int slot) {
        int h = hash(key) & tMask;
        while (tKey[h] != 0) h = (h + 1) & tMask;
        tKey[h] = key;
        tSlot[h] = slot;
    }

    /**
     * 从哈希表删一个 key。
     *
     * 🔴 不能只把槽置 0：开放寻址的链是在 0 处断的，中间挖洞会让**后面的条目再也
     * 找不到**（表现为"某些块明明在，raycast 却当它不存在"，随机的、难以复现）。
     * 用回填（backward-shift）删法：把后面那些"因为冲突才排到这里"的条目逐个挪回来。
     */
    private void removeKey(int key) {
        int h = hash(key) & tMask;
        int i = -1;
        for (int n = 0; n < tKey.length; n++) {
            int k = tKey[h];
            if (k == 0) return;               // 链断了 = 本来就不在
            if (k == key) { i = h; break; }
            h = (h + 1) & tMask;
        }
        if (i < 0) return;
        tKey[i] = 0;
        tSlot[i] = 0;

        int j = i;
        for (;;) {
            j = (j + 1) & tMask;
            int k = tKey[j];
            if (k == 0) break;
            int home = hash(k) & tMask;
            // 这个条目"能否直接待在 i 之前"：能就把它挪回来，填掉洞。
            boolean movable = (j > i) ? (home <= i || home > j) : (home <= i && home > j);
            if (movable) {
                tKey[i] = k;
                tSlot[i] = tSlot[j];
                tKey[j] = 0;
                tSlot[j] = 0;
                i = j;
            }
        }
    }

    // ─────────────────────────────── 块池 ───────────────────────────────

    private float blockMeters() {
        return voxel * BLOCK;
    }

    /**
     * 池扩容。
     *
     * 🔴🔴 **扩容会换掉 `sdf/wht/col` 三个数组引用**。任何"在扩容之前抓了数组引用"
     * 的地方（integrate 的主循环就是）必须在分配块之后重取，否则那一帧剩下的体素
     * 全写进已经没人读的旧数组 —— 不报错、不抛异常、只是地图上少一块。
     * 范本实测这个洞一直在吃数据：修好窗口之后覆盖率反而从 74.1% 掉到 68.5%，
     * 因为它一直是靠"数据写丢了"在掩盖别的问题。
     */
    private void grow(int want) {
        int c = Math.min(maxBlocks, Math.max(want, cap + 64));
        if (c <= cap) return;
        short[] ns = new short[c * BVOX];
        byte[] nw = new byte[c * BVOX];
        int[] nc = new int[c * BVOX];
        byte[] nq = new byte[c * BVOX];
        int copy = used * BVOX;
        if (copy > 0) {
            System.arraycopy(sdf, 0, ns, 0, copy);
            System.arraycopy(wht, 0, nw, 0, copy);
            System.arraycopy(col, 0, nc, 0, copy);
            // 🔴 四条平行数组缺一不可：漏搬 qage 的表现是"扩容之后老体素的保护
            //    和年龄突然失真"，不报错、只是新扫的区域没被保护。
            System.arraycopy(qage, 0, nq, 0, copy);
        }
        sdf = ns;
        wht = nw;
        col = nc;
        qage = nq;
        cap = c;
    }

    /**
     * (bx,by,bz) 在不在滚动窗口外。
     * 用块中心比：rand（范本）比的是"块左下角"，会让窗口斜着一个块，没必要。
     */
    private boolean outOfWindow(int bx, int by, int bz) {
        float bm = blockMeters();
        float half = WINDOW_M * 0.5f / bm;      // 块单位
        float cxB = centerX / bm, cyB = centerY / bm, czB = centerZ / bm;
        return Math.abs(bx + 0.5f - cxB) > half
                || Math.abs(by + 0.5f - cyB) > half
                || Math.abs(bz + 0.5f - czB) > half;
    }

    /**
     * 扫一遍窗口淘汰（单次最多 512 块，摊到多帧做，别卡一帧）。
     *
     * 为什么不是"每次分配块都扫"：范本在 `slot(create)` 里无条件调用，2445 块时
     * 一帧就是几百万次比较。这里只在"新块本身在窗外"时才扫 —— 正常扫描里
     * 一块都不会出窗，等于零成本；真的走远了才扫，而且那时块本来就要被淘汰。
     * 另外每 8 帧兜底一次（见 integrate 末尾）。
     */
    private void sweepWindow() {
        if (nBlocks == 0) return;
        int n = 0;
        for (int s = 0; s < used; s++) {
            if (!live[s]) continue;
            if (outOfWindow(mbx[s], mby[s], mbz[s])) {
                freeSlot(s);
                if (++n > 512) break;
            }
        }
    }

    /**
     * 超上限时淘汰最久未见的一批块。
     *
     * 为什么批量（64）而不是一次一块：一次一块时，池满之后**每次分配**都要扫一遍
     * 4000 个槽位找最小 flast，一帧几万次分配就是上亿次比较。批量淘汰把这次扫描
     * 摊到 64 次分配上。
     */
    private void evictLRU(int batch) {
        for (int b = 0; b < batch && nBlocks > 0; b++) {
            int best = -1, bestLast = Integer.MAX_VALUE;
            for (int s = 0; s < used; s++) {
                if (live[s] && mlast[s] < bestLast) { bestLast = mlast[s]; best = s; }
            }
            if (best < 0) return;
            freeSlot(best);
        }
    }

    private void freeSlot(int slot) {
        int key = keyOf(mbx[slot], mby[slot], mbz[slot]);
        if (key > 0) removeKey(key);
        live[slot] = false;
        nBlocks--;
        if (freeN < freeStack.length) freeStack[freeN++] = slot;
        cacheKey = 0;                 // 缓存里可能记着"这块在/不在"，一律作废
        cacheSlot = -1;
    }

    /**
     * 拿一个块槽位：有就返回，没有就建。槽位号是**池内全局下标**，
     * 体素池下标 = slot * BVOX + (z<<6 | y<<3 | x)。
     *
     * @return -1 = 越界（x 超 ±409 m / y,z 超 ±205 m）或池真的满了
     */
    private int allocBlock(int bx, int by, int bz) {
        int key = keyOf(bx, by, bz);
        if (key < 0) return -1;
        int s = slotOf(key);
        if (s >= 0) return s;

        // 新块本身出窗 ⇒ 顺手把窗口扫一遍（正常扫描时这块判断为 false，零成本）
        if (outOfWindow(bx, by, bz)) sweepWindow();

        int slot;
        if (freeN > 0) {
            slot = freeStack[--freeN];
        } else if (used < maxBlocks) {
            if (used >= cap) grow(cap * 2);       // 🔴 这一句会换数组引用
            slot = used++;
        } else {
            evictLRU(64);
            if (freeN <= 0) return -1;
            slot = freeStack[--freeN];
        }

        int base = slot * BVOX;
        Arrays.fill(sdf, base, base + BVOX, (short) 0);
        Arrays.fill(wht, base, base + BVOX, (byte) 0);
        Arrays.fill(col, base, base + BVOX, 0);
        // 🔴 新块必须把"历史质量/年龄"清干净，否则会读到上一个块残留下的 qage
        //    （保护立刻生效、永远学不动）。
        Arrays.fill(qage, base, base + BVOX, (byte) 0);
        bpass[slot] = 0;

        mbx[slot] = bx; mby[slot] = by; mbz[slot] = bz;
        mlast[slot] = frame;
        live[slot] = true;
        nBlocks++;
        insertKey(key, slot);
        cacheKey = 0;                  // 可能刚把"这个 key 不存在"缓存进去了
        cacheSlot = -1;
        return slot;
    }

    int blockCount() {
        return nBlocks;
    }

    /** 有数据的体素数（权重 > 0）。用来判断"地图到底长出来没有"，别拿块数糊弄。 */
    long liveVoxels() {
        long n = 0;
        for (int s = 0; s < used; s++) {
            if (!live[s]) continue;
            int base = s * BVOX;
            for (int i = 0; i < BVOX; i++) {
                if (wht[base + i] != 0) n++;
            }
        }
        return n;
    }

    /**
     * 把整张体素地图**原样**写进一个二进制文件（诊断用；电脑上 {@code tools/replay/MapDiff} 读它）。
     *
     * <p>为什么必须有：录制里原来只有"喂进去的深度 + 位姿"，**没有手机上的最终地图**。
     * 于是"用户看到的乱"只能靠重放去猜 —— 而重放和手机**不是同一条轨迹**（实测 shelf2：
     * 首次分叉在第 2 帧、最大位置差 350 mm）。有了地图快照，就能直接回答
     * "回到原处再扫一遍之后，**原来那些体素**被改成了什么样"，不依赖重放保真。
     *
     * <p>格式（**大端**，DataOutputStream）：
     * <pre>
     *   "DSHMAP1\n"
     *   float voxel, float trunc, int frame, int nBlocks
     *   每块：int bx, int by, int bz, int mlast,
     *         512 × short sdf（归一化，×SDF_SCALE）, 512 × byte wht, 512 × byte qage
     * </pre>
     *
     * @return 写出的块数
     */
    int dumpMap(java.io.File f) throws java.io.IOException {
        try (java.io.DataOutputStream o = new java.io.DataOutputStream(
                new java.io.BufferedOutputStream(new java.io.FileOutputStream(f)))) {
            o.writeBytes("DSHMAP2\n");       // v2：块尾追加每体素 RGB565（2 字节）
            o.writeFloat(voxel);
            o.writeFloat(trunc);
            o.writeInt(frame);
            o.writeInt(nBlocks);
            int nb = 0;
            for (int s = 0; s < used; s++) {
                if (!live[s]) continue;
                o.writeInt(mbx[s]); o.writeInt(mby[s]); o.writeInt(mbz[s]); o.writeInt(mlast[s]);
                final int base = s * BVOX;
                for (int i = 0; i < BVOX; i++) o.writeShort(sdf[base + i]);
                for (int i = 0; i < BVOX; i++) o.writeByte(wht[base + i]);
                for (int i = 0; i < BVOX; i++) o.writeByte(qage[base + i]);
                // 颜色（RGB565）：网页/工具要"带颜色"就靠它。C 里是 0xAARRGGBB
                if (col != null) {
                    for (int i = 0; i < BVOX; i++) {
                        final int c = col[base + i];
                        final int r = (c >> 16) & 0xff, g = (c >> 8) & 0xff, bl = c & 0xff;
                        o.writeShort(((r & 0xf8) << 8) | ((g & 0xfc) << 3) | (bl >> 3));
                    }
                } else {
                    for (int i = 0; i < BVOX; i++) o.writeShort(0);
                }
                nb++;
            }
            o.flush();
            return nb;
        }
    }

    /**
     * 读回 {@link #dumpMap} 写出的文件（诊断/对比用）。
     *
     * <p>为什么要有：只有把手机上的地图**原样搬回电脑**，才能回答"回扫之后原来那些体素
     * 变成什么样了"，而且能直接对它做提取/量面厚/做差分 —— 不依赖重放保真。
     *
     * <p>注意：读进来的 {@code voxel / trunc} 是**文件头里的值**，调用方应当用同一个值
     * 构造 Tsdf（{@code MapDiff} 就是先读文件头再建 Tsdf 的），否则 sdf 的米制含义会错。
     */
    void loadMap(java.io.File f) throws java.io.IOException {
        reset();
        try (java.io.DataInputStream in = new java.io.DataInputStream(
                new java.io.BufferedInputStream(new java.io.FileInputStream(f)))) {
            final byte[] magic = new byte[8];
            in.readFully(magic);
            final String m = new String(magic, "US-ASCII");
            final boolean v2 = m.startsWith("DSHMAP2");
            if (!v2 && !m.startsWith("DSHMAP1")) throw new java.io.IOException("不是 DSHMAP1/2 文件：" + m);
            in.readFloat();                 // voxel（调用方已按它建好 Tsdf）
            in.readFloat();                 // trunc
            final int fr = in.readInt();
            final int nb = in.readInt();
            final short[] ts = new short[BVOX];
            final byte[] tw = new byte[BVOX], tq = new byte[BVOX];
            for (int b = 0; b < nb; b++) {
                final int bx = in.readInt(), by = in.readInt(), bz = in.readInt();
                in.readInt();               // mlast（LRU 依据，读回来不需要）
                for (int i = 0; i < BVOX; i++) ts[i] = in.readShort();
                in.readFully(tw);
                in.readFully(tq);
                if (v2) in.skipBytes(BVOX * 2);      // RGB565（读图不需要颜色，跳过）
                final int slot = allocBlock(bx, by, bz);
                if (slot < 0) continue;     // 池满/越界：字节已经读完，跳过即可
                final int base = slot * BVOX;
                System.arraycopy(ts, 0, sdf, base, BVOX);
                System.arraycopy(tw, 0, wht, base, BVOX);
                System.arraycopy(tq, 0, qage, base, BVOX);
            }
            frame = fr;
        }
    }

    /** 读 {@link #dumpMap} 文件头里的 voxel / trunc / 帧号 / 块数（不加载体素）。 */
    static float[] peekMapHeader(java.io.File f) throws java.io.IOException {
        try (java.io.DataInputStream in = new java.io.DataInputStream(
                new java.io.BufferedInputStream(new java.io.FileInputStream(f)))) {
            final byte[] magic = new byte[8];
            in.readFully(magic);
            final String m = new String(magic, "US-ASCII");
            if (!m.startsWith("DSHMAP1") && !m.startsWith("DSHMAP2"))
                throw new java.io.IOException("不是 DSHMAP1/2 文件：" + m);
            return new float[]{in.readFloat(), in.readFloat(), in.readInt(), in.readInt()};
        }
    }

    // ─────────────────────────────── 融合 ───────────────────────────────

    /**
     * 带**逐像素权重**的融合：{@code gate[i]==0} 的像素整根光线都不参与，>0 的值就是权重增量。
     *
     * 这是"更新前先比对"的落点：调用方（Stitch）在融合之前把这一帧和
     * ①地图 raycast 出来的预测深度 ②相邻像素的深度连续性 比一遍，
     * 不一致/在轮廓上的像素直接判 0。
     *
     * 🔴 它挡的是**零星的坏像素/坏帧**，挡不住"自己跟自己一致的系统性错值"
     *    （重复纹理锁错周期就是这种）—— 那种要靠前端，地图做多大都救不回来。
     */
    int integrate(float[] depth, int w, int h, float f, float cx, float cy,
                  float[] Twc, int stride, int[] rgb, byte[] gate) {
        if (stride < 1) stride = 1;

        final float ox = Twc[3], oy = Twc[7], oz = Twc[11];
        /**
         * 🔴🔴 **窗口中心必须在分配任何块之前设定**。
         *
         * `allocBlock` 里的 `sweepWindow()` 读的就是这三个字段。它们默认是 (0,0,0)：
         * 如果场景不在原点附近（真机上相机通常在几米外），第 0 帧每分配一块就会
         * 把上一块判成"出窗"淘汰掉 —— 表现为"地图永远只剩 0~1 块"，
         * 而且日志刷屏（范本实测 27 万行，每行都写"剩 0 块"）。合成场景在原点附近，
         * 所以这个坑只有上真机才现形。
         */
        centerX = ox; centerY = oy; centerZ = oz;

        // R 的三列 = right / up / fwd（行优先：Twc[i*4+j] 是第 i 行第 j 列）
        final float rgX = Twc[0], rgY = Twc[4], rgZ = Twc[8];
        final float upX = Twc[1], upY = Twc[5], upZ = Twc[9];
        final float fwX = Twc[2], fwY = Twc[6], fwZ = Twc[10];

        final float vs = voxel, invVs = invVoxel, mu0 = trunc;

        /**
         * 🔴 坑 6 的执行点：`grow()` 会换掉这三个数组。所以用局部引用跑热循环
         * （省字段访问），但**每次分配块之后**都要比一下引用有没有变。
         */
        short[] S = sdf;
        byte[] W = wht;
        int[] C = col;
        byte[] Q = qage;

        int updates = 0;
        // 诊断计数器归零（只读统计，见字段注释）
        lastNew = lastRefined = lastHeld = lastConflict = 0;
        lastEstN = 0; lastEstMoveSum = 0; lastEstMoveMax = 0;
        badRays = 0;

        for (int v = 0; v < h; v += stride) {
            // 相机系 y 向上、图像 v 向下 ⇒ 差一个负号
            final float vv = (cy - v) / f;
            final int row = v * w;

            for (int u = 0; u < w; u += stride) {
                final int i = row + u;
                // 逐像素权重（0~4）：0 = 这一帧的该像素不参与；>0 = 权重增量（好帧给得多）
                int wIncPix = (gate == null) ? 1 : gate[i];
                if (wIncPix <= 0) continue;
                final float Z = depth[i];
                if (!(Z >= Z_MIN && Z <= Z_MAX)) continue;   // NaN/0 也走这里（NaN 比较恒 false）

                /**
                 * **按深度给权重**（w ∝ 1/σ²，σ ∝ Z²）。见 {@link #DEPTH_W_REF}。
                 *
                 * 这一行就是"有用的数据权重更大"的真实落点：移植时漏了范本的 `weightOf(Z)`，
                 * 于是 6 m 外的观测和 1 m 内的观测在同一个体素里等权 —— 而前者的噪声大 36 倍。
                 * 只降不升（`dq ≤ 1`），近处保持原样，免得把 W_MAX 顶满。
                 */
                {
                    final float dq = Z > DEPTH_W_REF ? DEPTH_W_REF / Z : 1f;
                    final int wq = (int) (wIncPix * dq * dq + 0.5f);
                    wIncPix = wq < 1 ? 1 : (wq > 4 ? 4 : wq);
                }

                final float uu = (u - cx) / f;

                /**
                 * 轮廓像素剔除。这是范本 `edgeMask(rel=0.08, absMin=0.12)` 的内联版，
                 * 阈值随深度走（`0.08·Z + 0.12`）：用固定米数的话，5 m 处的掠射地面
                 * 相邻像素本来就能差 6 cm，会被整片毙掉；16 m 处又能差 0.6 m。
                 *
                 * 为什么必须有：轮廓上相邻两个像素一个在近物、一个在远墙，两者都融进去
                 * 会在两个表面之间**插出一层假墙面**（silhouette bleed），表现为"物体
                 * 边缘长出一圈裙边、和背后的墙糊在一起"。范本实测这一步把"离真值 5 cm
                 * 以外的顶点"从 5.9% 压到 1%（room 场景）。
                 * Java 的 integrate 契约里没有 mask 参数（范本是 opts.mask 传的），
                 * 所以直接内联 —— 代价只是 4 次相邻像素读，而且下面算 slopeK 本来
                 * 就要读同一批。NaN 的邻居（=没数据）也算"跳变"，直接毙。
                 */
                {
                    final float th = 0.08f * Z + 0.12f;
                    if (u > 0 && !(Math.abs(depth[i - 1] - Z) <= th)) continue;
                    if (u + 1 < w && !(Math.abs(depth[i + 1] - Z) <= th)) continue;
                    if (v > 0 && !(Math.abs(depth[i - w] - Z) <= th)) continue;
                    if (v + 1 < h && !(Math.abs(depth[i + w] - Z) <= th)) continue;
                }

                /**
                 * 世界系方向 D = R·(uu, vv, 1)。**不归一化**：
                 * 相机系里 (uu,vv,1)·(0,0,1) = 1 ⇒ 参数 t 直接就是前向深度，
                 * 全程少一次除法和一次 sqrt（每帧 2.5 万条光线 × 几十步）。
                 */
                final float dx = uu * rgX + vv * upX + fwX;
                final float dy = uu * rgY + vv * upY + fwY;
                final float dz = uu * rgZ + vv * upZ + fwZ;

                /**
                 * 🔴🔴 坑 5：截断带必须折成**垂直距离**，不能拿深度差直接比。
                 *
                 * 掠射面（脚底下的地面、头顶的天花板）上，0.1 m 的垂直空间对应
                 * 0.1/sinθ 的深度差：θ=9° 时是 0.64 m，早就超出 μ=0.1 ——
                 * 于是那一片**只有一侧有数据、出不了零交叉**，地面成片漏。
                 *
                 * 修法：用深度梯度估表面倾角
                 *   Z = Z(u,v) ⇒ n ∝ (−f·∂Z/∂u, −f·∂Z/∂v, 1)
                 *   垂直距离 dist⊥ = ΔZ·|n·r|/|n|，r = (u',v',1)（r 的模长自己约掉了）
                 * 夹在 [0.5, 1]：只允许把带宽"折回"垂直方向，**不允许把深度不连续处
                 * 的噪声放大成更大的带**（范本试过再加"局部共面"门控，实测更差 ——
                 * 它恰好让最不可靠的远处掠射面拿到最大放宽量）。
                 */
                float slopeK = 1f;
                {
                    float du = 0f, dv = 0f;
                    if (u > 0 && u + 1 < w) {
                        float a = depth[i + 1], b = depth[i - 1];
                        if (a == a && b == b && a > 0f && b > 0f) du = (a - b) * 0.5f;
                    }
                    if (v > 0 && v + 1 < h) {
                        float a = depth[i + w], b = depth[i - w];
                        if (a == a && b == b && a > 0f && b > 0f) dv = (a - b) * 0.5f;
                    }
                    if (du != 0f || dv != 0f) {
                        float nx = -du * f, ny = -dv * f;
                        float nn = (float) Math.sqrt(nx * nx + ny * ny + 1f);
                        float nd = Math.abs(nx * uu + ny * vv + 1f) / nn;
                        slopeK = nd > OBLIQUE_MIN ? (nd < 1f ? nd : 1f) : OBLIQUE_MIN;
                    }
                }

                final float muK = mu0 / slopeK;       // 深度差形式的截断宽度
                float ta = Z - muK;
                if (ta < 0f) ta = 0f;

                /**
                 * 🔴🔴 坑 4：上界必须**相对起点**。
                 *
                 * `tmx/tmy/tmz` 是"从当前位置再走多远到下一个体素边界"，
                 * 而起点在 `Z − μK` 处。上界写成绝对深度 `Z + μ` 的话，每根光线都要
                 * 往前走 `Z+μ` 米（≈ 到表面距离的两倍多），一百多步全在表面之后的
                 * 空区里空转 —— 范本实测 **112.8 次迭代/光线，只有 ~12 次落在带内**，
                 * 融合白慢 5~10 倍。
                 *
                 * ⚠️ 也**不能简单写成 2μK**：带子判据用的是**体素中心**的前向深度，
                 * t 是光线参数，两者差一个 ≤ 半个体素的偏移 δ。严格上界是
                 * `0.5·vs·(|fwX|+|fwY|+|fwZ|)`（≈ 0.087 m @5cm），代价是每条光线多走
                 * 不到一格，换"带子边缘那一层不被削掉"。
                 */
                final float tb = Z + muK - ta
                        + 0.5f * vs * (Math.abs(fwX) + Math.abs(fwY) + Math.abs(fwZ));

                // ── Amanatides & Woo 体素遍历的准备 ──
                final float px = ox + dx * ta, py = oy + dy * ta, pz = oz + dz * ta;
                int vx = (int) Math.floor(px * invVs);
                int vy = (int) Math.floor(py * invVs);
                int vz = (int) Math.floor(pz * invVs);

                final float ddx = dx * invVs, ddy = dy * invVs, ddz = dz * invVs;
                final int sx = ddx > 0f ? 1 : -1;
                final int sy = ddy > 0f ? 1 : -1;
                final int sz = ddz > 0f ? 1 : -1;
                final float adx = Math.abs(ddx), ady = Math.abs(ddy), adz = Math.abs(ddz);
                final float tdx = adx > 1e-12f ? 1f / adx : Float.POSITIVE_INFINITY;
                final float tdy = ady > 1e-12f ? 1f / ady : Float.POSITIVE_INFINITY;
                final float tdz = adz > 1e-12f ? 1f / adz : Float.POSITIVE_INFINITY;
                float tmx = adx > 1e-12f ? ((sx > 0 ? vx + 1 : vx) - px * invVs) / ddx : Float.POSITIVE_INFINITY;
                float tmy = ady > 1e-12f ? ((sy > 0 ? vy + 1 : vy) - py * invVs) / ddy : Float.POSITIVE_INFINITY;
                float tmz = adz > 1e-12f ? ((sz > 0 ? vz + 1 : vz) - pz * invVs) / ddz : Float.POSITIVE_INFINITY;
                // 起点可能因为浮点落在格边界左侧 → 距离为负，兜一下（否则会原地打转）
                if (tmx < 0f) tmx = 0f;
                if (tmy < 0f) tmy = 0f;
                if (tmz < 0f) tmz = 0f;

                /**
                 * 体素前向深度的**增量**维护：沿轴 k 走一格，dot(V−C, fwd) 变化
                 * vs·fwd[k]·sign。每格只剩一次加法 —— 这比每格三次乘加省一半算术，
                 * 而这一步在融合里要做几百万次。
                 */
                float depthV = ((vx + 0.5f) * vs - ox) * fwX
                        + ((vy + 0.5f) * vs - oy) * fwY
                        + ((vz + 0.5f) * vs - oz) * fwZ;
                final float stepX = vs * fwX * sx;
                final float stepY = vs * fwY * sy;
                final float stepZ = vs * fwZ * sz;

                final int colr = rgb != null ? rgb[i] : 0;

                int curKey = 0;
                int curBase = 0;
                int curSlot = -1;
                boolean haveCur = false;
                int guard = 0;                    // 本光线的步数（安全网用）

                for (;;) {
                    /**
                     * 🔴 安全网（2026-12-13，主代理）：**这一步进循环没有任何上界保证**。
                     *
                     * <p>正常时靠 `tm <= tb` 收尾。但只要 `tb` 变成 `Infinity`（`Z` 是 Inf、
                     * 或 `muK` 是 Inf），或者 `tmx/tmy/tmz` 停在 0 而 `depthV` 又涨不动，
                     * 这个 `for(;;)` 就会**真的转不出来** —— 表现是"某帧之后整条管线永久卡住"，
                     * 而 CPU 满、日志一个字没有。实测：`--absrot` 在 v9 的 k=63 撞上它。
                     *
                     * <p>上限取 1<<20：正常帧实测**每条光线最多几十到几百步**，
                     * 三个数量级的余量；触到上限只可能是有病的数据，那就别把整台手机挂死。
                     */
                    if (++guard > (1 << 20)) {
                        if (badRays++ == 0) {
                            System.out.printf(Locale.US,
                                    "  ⚠ Tsdf.integrate 单条光线超 %d 步已强制退出（位姿 t=(%.3f,%.3f,%.3f) fwd=(%.3f,%.3f,%.3f) Z=%.3f tb=%.3f）%n",
                                    1 << 20, Twc[3], Twc[7], Twc[11], fwX, fwY, fwZ, Z, tb);
                        }
                        break;
                    }
                    final float tm = tmx < tmy ? (tmx < tmz ? tmx : tmz) : (tmy < tmz ? tmy : tmz);
                    if (!(tm <= tb)) break;

                    final float dist = (Z - depthV) * slopeK;      // 折成垂直距离（带符号）
                    if (dist < mu0 && dist > -mu0) {
                        final int bx = vx >> SHIFT, by = vy >> SHIFT, bz = vz >> SHIFT;
                        final int key = keyOf(bx, by, bz);

                        if (key > 0) {
                            if (!haveCur || key != curKey) {
                                final int slot = allocBlock(bx, by, bz);
                                if (slot < 0) break;
                                // 🔴 坑 6：池可能刚扩容过，引用必须重取
                                if (S != sdf) { S = sdf; W = wht; C = col; Q = qage; }
                                curKey = key;
                                curBase = slot * BVOX;
                                curSlot = slot;
                                haveCur = true;
                            }

                            /**
                             * **块级门限**：这一块被判"这一帧没咬住"⇒ 一个体素都不动。
                             *
                             * 🔴 这里**不能 `continue`**：步进代码在循环末尾，continue 会让
                             * 光线原地打转（无限循环）。所以用 `if (放行)` 包住更新块。
                             *
                             * 也**不刷新 `mlast`**（放在放行分支里）：被拒的块不算"看见过"，
                             * 否则 LRU 和 carve 的"最近确认"判据都会被坏帧骗过去。
                             */
                            if (bpass[curSlot] != 2) {
                                mlast[curSlot] = frame;

                                // 8³ 块：池下标 = x + z*8 + y*64（块内 x 连续、z 次之、y 最外）
                                final int idx = curBase
                                        | ((vy & MASK) << 6) | ((vz & MASK) << 3) | (vx & MASK);

                                /**
                                 * 归一化：dist 严格在 (−μ, μ) 里 ⇒ `dist/μ ∈ (−1,1)` ⇒
                                 * 乘 32767 后必然落在 short 的 ±32767 之内，不需要 clamp
                                 * （热循环里每体素两次比较，几百万次就是一秒里的蚊子腿）。
                                 */
                                final short sNew = (short) (dist / mu0 * SDF_SCALE);

                                int w0 = W[idx] & 0xff;

                                /**
                                 * **体素级"只升不降"**：这一帧给这个像素的质量（1~4）如果低于
                                 * 这个体素见过的**历史最好**质量，就把 `wInc` 压到 1。
                                 *
                                 * <p>压到 1 而不是 0：仍然能更新，
                                 * 但 `1/(w+1)` 的拉动量在 w=64 时只有 1.5% ⇒ 好帧建起来的表面
                                 * 不会被一个远距离/低质量帧慢慢拽歪。
                                 */
                                final int q0 = Q[idx] & 7;                          // 低 3 位 = 历史最好质量
                                /**
                                 * 这个体素**这一帧是不是第一次被碰**（0 = 已经在这一帧里被别的射线更新过）。
                                 * 只给诊断用（见下面"已建立表面被拖动"的注释），不参与任何写入决策。
                                 */
                                final int age0 = (frame - ((Q[idx] & 0xff) >> 3)) & 31;
                                final int wInc = (q0 > wIncPix) ? 1 : wIncPix;

                                /**
                                 * 强矛盾打折：新观测和旧信念**符号相反**、且旧值很自信
                                 * （|s| > 0.45，离表面远）时，把旧权重砍半再平均。
                                 * 不然一个被看过 20 次的体素要 20 次相反观测才能翻过来
                                 * （几十秒），而前 2 秒地图里会一直挂着一堵不存在的墙。
                                 * 只在"深处"打折：靠近表面的插值区（|s| ≤ 0.45）照常平均。
                                 */
                                if (w0 > 0 && (sNew > 0) != (S[idx] > 0)
                                        && Math.abs(S[idx]) > 14745) {
                                    w0 >>= 1;
                                    W[idx] = (byte) w0;
                                    lastConflict++;
                                }

                                if (w0 == 0) {
                                    S[idx] = sNew;
                                    W[idx] = (byte) Math.min(W_MAX, wInc);
                                    lastNew++;
                                } else if (holdEstablished && w0 >= holdMinW) {
                                    // 已建立 + 本帧置信度不足 ⇒ 只加权、不动表面（见 holdEstablished 的注释）
                                    int w2 = w0 + wInc;
                                    W[idx] = (byte) (w2 > W_MAX ? W_MAX : w2);
                                    lastHeld++;
                                } else {
                                    /**
                                     * **加权平均**（不是覆盖）：`S ← (S·w0 + sNew·wInc) / (w0+wInc)`。
                                     *
                                     * 这就是"重扫同一片区域只会被微调、不会被整片替换"的机制本体：
                                     * `wInc` 是这一帧这一像素的权重（帧质量 1~4，再按 1/Z² 衰减），
                                     * `w0` 有 `W_MAX = 64` 的上限 ⇒ 单帧最多把旧值拉动 4/68 ≈ 6%。
                                     * 平均值必然落在两者的区间内 ⇒ 不需要 clamp。
                                     *
                                     * 🔴 "每体素每帧只更新一次"必须靠**每条光线只走一遍**来保证
                                     * （Amanatides-Woo，见循环末尾）。相邻像素的射线各自更新同一
                                     * 个体素是**正常的多视图融合**（320² 下 z=2 m 处一个 5 cm
                                     * 体素会被十几条射线覆盖），不是重复累加；重复累加是"同一条
                                     * 光线把同一格走了两遍"，那是系统性偏差。
                                     */
                                    final int den = w0 + wInc;
                                    /**
                                     * 诊断：这一下把**以前建好的**表面拖走了多远（米）。
                                     *
                                     * 🔴 必须先看 {@code qage}：**同一帧里多条射线会先后打到同一个体素**
                                     * （第一下是"新建"，后面几下是"精化"）。把后面这些算进来，量到的就不是
                                     * "这一帧把老数据拖走了多少"，而是"帧内的多视图融合"——冒烟录制里
                                     * 第 0 帧（空地图）居然报出 32740 个"已建立体素被拖动"，就是这个错。
                                     * {@code age0 ≠ 0} ⇒ 这一帧是**第一次**碰它 ⇒ 它承载的确实是以前帧建的东西。
                                     *
                                     * 必须在写回之前读旧值 —— 写完就看不出来了。
                                     */
                                    if (w0 >= EST_W && age0 != 0) {
                                        final float mv = Math.abs(sNew - S[idx]) / SDF_SCALE * mu0;
                                        lastEstN++;
                                        lastEstMoveSum += mv;
                                        if (mv > lastEstMoveMax) lastEstMoveMax = mv;
                                    }
                                    S[idx] = (short) ((S[idx] * w0 + sNew * wInc) / den);
                                    W[idx] = (byte) (den > W_MAX ? W_MAX : den);
                                    if (age0 != 0) lastRefined++;
                                }
                                if (colr != 0) C[idx] = colr;
                                /**
                                 * 一格两用（见 {@link #qage}）：质量只升不降 + 帧号每次覆盖。
                                 *
                                 * 🔴 帧号必须**每次**都写，不能"只在质量刷新时写"：carve 保护读的
                                 * 是"最近一次被正面覆盖"的时刻，只在质量刷新时写会让 age 永远是 0
                                 * ⇒ 保护永不失效 ⇒ 幽灵清不掉（F3 会掉回几百）。
                                 */
                                Q[idx] = (byte) (((frame & 31) << 3) | (wInc > q0 ? wInc : q0));
                                updates++;
                            }   // ← if (bpass[curSlot] != 2)
                        }
                        // key<0（x 超 ±409 m / y,z 超 ±205 m，实际不可能）只是跳过这一格
                    }

                    /**
                     * 🔴 坑 6（算法侧）：**同一条光线对每个体素只访问一次**。
                     * 这里是 Amanatides-Woo 的骨架：每次只跨一个体素面，绝不会重复
                     * 落到同一格。如果偷懒改成"固定 0.5 体素步进"，近处体素一帧里
                     * 会被加两次权 —— 那是**系统性偏差**（同一帧的数据被算成两帧），
                     * 不是小误差，表现为表面往相机方向鼓出一个壳。
                     */
                    if (tmx <= tmy && tmx <= tmz) {
                        vx += sx; tmx += tdx; depthV += stepX;
                    } else if (tmy <= tmz) {
                        vy += sy; tmy += tdy; depthV += stepY;
                    } else {
                        vz += sz; tmz += tdz; depthV += stepZ;
                    }
                }
            }
        }

        frame++;
        // 兜底窗口清理：正常不会命中（新块入窗时才扫），但位姿慢慢漂出窗时靠它收尾
        if ((frame & 7) == 0) sweepWindow();

        // 自由空间侵蚀（单独一趟、单独抽稀）：融合是延迟敏感路径，这部分可以慢一点
        lastCarvedEst = 0;
        lastCarved = carve ? carveFree(depth, w, h, f, cx, cy, Twc, stride) : 0;

        /**
         * 🔴 **用完就清** `bpass`：这张"按块许可表"只对**紧挨着的那一次 integrate** 有效。
         * 不清的话，任何"直接调 integrate、没先调 gateBlocks"的调用方（台架、以后的
         * 离线建图）都会被动继承上一帧的拒绝结果 —— 表现为"某些块永远不长"，且只在
         * 特定调用顺序下复现。
         */
        Arrays.fill(bpass, (byte) 0);

        return updates;
    }

    /**
     * **块级融合门限**：按块统计"这一帧和地图预测深度咬不咬得住"，写进 {@link #bpass}。
     *
     * <p>为什么需要（用户原话："一动就会把原来清楚的数据变乱"）：{@code Stitch} 的
     * {@code MIN_FUSE_INLIER} 是**整帧一个数**。一帧里"咬得住的表面"（正对着、地图有覆盖）
     * 和"咬不住的"（刚转出来的边角、掠射的桌面）混在一起，取平均只会得到两种结果：
     * 整帧都融（边角被污染）或整帧都不融（咬得住的那部分白白丢掉一次精化机会）。
     * 按块分开判之后，同一帧可以"这里精化、那里不动"。
     *
     * <p>🔴🔴 <b>判据必须是"垂直距离"，不能是"深度差"</b>。这一条是台架 F1 逼出来的：
     * 位姿偏 3°/2° 时，正对相机的墙在**深度**上几乎不变（旋转不改变法向距离），
     * 但掠射的地面会差 0.5~0.8 m —— 用深度差判，正对墙的块全放行（那时它们确实无害），
     * 而真正被拖歪的地面块也判不出来，除非把阈值放到 0.8 m（等于没闸）。
     * 用 `(Z − pred)·slopeK`（和 {@link #integrate} 里折截断带同一条公式）折成垂直方向之后，
     * 地面的 0.8 m 深度差变成 ~0.14 m 的垂直错位，和正对墙的 ~0 差得开。
     *
     * <p>没判到的块（样本 < {@link #MIN_BLOCK_SAMPLES}）和新块一律**放行** —— 新区域没有
     * 预测可比，拒掉它地图就永远长不出新东西（这和"coverage 低必须融"是同一条道理）。
     *
     * @param pred    地图在**本帧位姿**下的预测深度（{@code tsdf.raycast(...).depth}），
     *                0 = 那里没有预测（视为"没得比"，该像素不计入统计）
     * @param pixGate 逐像素闸（{@link #integrate} 的同一个数组），0 的像素不计入统计；
     *                null = 不筛
     */
    void gateBlocks(float[] depth, int w, int h, float f, float cx, float cy,
                    float[] Twc, int stride, float[] pred, byte[] pixGate) {
        Arrays.fill(bpass, (byte) 0);
        if (pred == null || depth == null) return;
        if (stride < 1) stride = 1;

        final float ox = Twc[3], oy = Twc[7], oz = Twc[11];
        final float rgX = Twc[0], rgY = Twc[4], rgZ = Twc[8];
        final float upX = Twc[1], upY = Twc[5], upZ = Twc[9];
        final float fwX = Twc[2], fwY = Twc[6], fwZ = Twc[10];
        final float bm = blockMeters(), invBm = 1f / bm;
        final float thr = BLOCK_INLIER_MU * trunc;

        for (int s = 0; s < used; s++) {
            if (live[s]) { bIn[s] = 0; bTot[s] = 0; }
        }

        for (int v = 0; v < h; v += stride) {
            final float vv = (cy - v) / f;
            final int row = v * w;
            for (int u = 0; u < w; u += stride) {
                final int i = row + u;
                if (pixGate != null && pixGate[i] <= 0) continue;
                final float Z = depth[i];
                if (!(Z >= Z_MIN && Z <= Z_MAX)) continue;
                final float pd = pred[i];
                if (!(pd > 0f)) continue;               // 地图这里没有预测 ⇒ 没得比

                final float uu = (u - cx) / f;
                /**
                 * 预测表面的局部倾角（和 integrate 的 slopeK 同一条推导，只是换成 pred 图）：
                 * n ∝ (−f·∂Z/∂u, −f·∂Z/∂v, 1)，垂直距离 = ΔZ·|n·r|/|n|。
                 * 夹在 [OBLIQUE_MIN,1] 的理由同 integrate：只把带宽折回垂直方向，不放大幅度差。
                 */
                float slopeK = 1f;
                if (u > 0 && u + 1 < w && v > 0 && v + 1 < h) {
                    float a = pred[i + 1], b = pred[i - 1], c2 = pred[i + w], e = pred[i - w];
                    if (a > 0f && b > 0f && c2 > 0f && e > 0f) {
                        float du = (a - b) * 0.5f, dv = (c2 - e) * 0.5f;
                        if (du != 0f || dv != 0f) {
                            float nx = -du * f, ny = -dv * f;
                            float nn = (float) Math.sqrt(nx * nx + ny * ny + 1f);
                            float nd = Math.abs(nx * uu + ny * vv + 1f) / nn;
                            slopeK = nd > OBLIQUE_MIN ? (nd < 1f ? nd : 1f) : OBLIQUE_MIN;
                        }
                    }
                }
                final float dist = (Z - pd) * slopeK;

                // 射线不归一化（d·fwd = 1）⇒ 乘 Z 就是表面点的世界坐标
                final float px = ox + (uu * rgX + vv * upX + fwX) * Z;
                final float py = oy + (uu * rgY + vv * upY + fwY) * Z;
                final float pz = oz + (uu * rgZ + vv * upZ + fwZ) * Z;
                final int key = keyOf((int) Math.floor(px * invBm),
                        (int) Math.floor(py * invBm), (int) Math.floor(pz * invBm));
                if (key <= 0) continue;
                // 🔴 用 findSlot 而不是 slotOf：后者会写单条缓存，把 raycast 的快路径冲掉
                final int slot = findSlot(key);
                if (slot < 0) continue;                  // 新块 ⇒ 放行（bpass 留 0）

                bTot[slot]++;
                if (Math.abs(dist) <= thr) bIn[slot]++;
            }
        }

        for (int s = 0; s < used; s++) {
            if (!live[s] || bTot[s] < MIN_BLOCK_SAMPLES) continue;
            bpass[s] = (byte) (bIn[s] >= MIN_BLOCK_INLIER * bTot[s] ? 1 : 2);
        }
    }

    /**
     * 光线从块 (bx,by,bz) 穿出的**参数 t**（`pos = C + D·t`，t 就是前向深度）。
     * 三个轴取最早的那个；平行于某轴时该轴给 Infinity。
     */
    private static float blockExitT(float px, float py, float pz,
                                    float dx, float dy, float dz,
                                    int bx, int by, int bz, float bm) {
        float best = Float.POSITIVE_INFINITY;
        float lo = bx * bm, hi = lo + bm, v;
        if (dx > 1e-12f) { v = (hi - px) / dx; if (v > 1e-9f && v < best) best = v; }
        else if (dx < -1e-12f) { v = (lo - px) / dx; if (v > 1e-9f && v < best) best = v; }
        lo = by * bm; hi = lo + bm;
        if (dy > 1e-12f) { v = (hi - py) / dy; if (v > 1e-9f && v < best) best = v; }
        else if (dy < -1e-12f) { v = (lo - py) / dy; if (v > 1e-9f && v < best) best = v; }
        lo = bz * bm; hi = lo + bm;
        if (dz > 1e-12f) { v = (hi - pz) / dz; if (v > 1e-9f && v < best) best = v; }
        else if (dz < -1e-12f) { v = (lo - pz) / dz; if (v > 1e-9f && v < best) best = v; }
        return best;
    }

    /**
     * **自由空间侵蚀**：沿每条光线把"表面之前"的已分配体素打折。
     *
     * <p>为什么必须有：TSDF 只在表面 ±μ 的壳子里更新，所以一个**已经不在那里**的旧表面
     * （东西被拿走、被挖掉、或者当初位姿错了画歪了一层）离新表面太远，永远落不进带子 ⇒
     * 没有任何观测能改它 ⇒ 点云里那层壳**永远留着**。加权平均、遗忘因子、提高 W_MAX 都救不了，
     * 因为根本没有观测进来。
     *
     * <p>三个设计点（照范本 {@code tsdf.js::_carve}）：
     * <ul>
     *   <li>只处理**已经分配**的体素 —— 自由空间本来就不分配块，绝大多数步数只是"跳过空块"；
     *       空块用射线-盒求交一步跳到出口（不跳的话每步都要做三次 floor + 拼 key）；</li>
     *   <li>光线抽稀：相邻光线的覆盖是重叠的，不必每条都清（每 {@code stride} 条取 1 条）；</li>
     *   <li><b>打折而不是清零</b>：一次坏观测不该抹掉一堵真墙，连续 4~5 次才清零。</li>
     * </ul>
     *
     * <p>🔴 清成的是**未知（W=0, S=0）**，不是"自由（S=+1）"。把实体改成自由会在实体内部
     * 造出符号翻转，提取时在那儿长出一层新面 —— 范本实测幽灵顶点从 570 涨到 765，越清越多。
     * W=0 是"没数据"，几何直接消失。
     *
     * @return 本次被侵蚀的体素次数
     */
    private int carveFree(float[] depth, int w, int h, float f, float cx, float cy,
                          float[] Twc, int stride) {
        final int step = stride;
        final float ox = Twc[3], oy = Twc[7], oz = Twc[11];
        final float rgX = Twc[0], rgY = Twc[4], rgZ = Twc[8];
        final float upX = Twc[1], upY = Twc[5], upZ = Twc[9];
        final float fwX = Twc[2], fwY = Twc[6], fwZ = Twc[10];
        final float vs = voxel, invVs = invVoxel, mu = trunc;
        final float bm = blockMeters();
        final short[] S = sdf;
        final byte[] W = wht;
        int n = 0;

        for (int v = 0; v < h; v += step) {
            final float vv = (cy - v) / f;
            final int row = v * w;
            for (int u = 0; u < w; u += step) {
                final float Z = depth[row + u];
                if (!(Z >= Z_MIN && Z <= Z_MAX)) continue;
                final float uu = (u - cx) / f;
                final float dx = uu * rgX + vv * upX + fwX;
                final float dy = uu * rgY + vv * upY + fwY;
                final float dz = uu * rgZ + vv * upZ + fwZ;
                // 🔴 d 不归一化（d·fwd = 1）⇒ t 就是前向深度；长度 L 只用来把
                //    "1.2 个体素"折算成 t 的步长。
                final float L = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                // 只清"表面前方"：走到 Z 前 1.5μ 就停（带子内归融合管）
                final float tEnd = Z - 1.5f * mu;
                if (tEnd <= 0f) continue;
                final float tStep = (1.2f * vs) / L;

                int curKey = 0, curBase = -1, curSlot = -1;
                float t = 0.25f;
                while (t < tEnd) {
                    final float px = ox + dx * t, py = oy + dy * t, pz = oz + dz * t;
                    final int vx = (int) Math.floor(px * invVs);
                    final int vy = (int) Math.floor(py * invVs);
                    final int vz = (int) Math.floor(pz * invVs);
                    final int bx = vx >> SHIFT, by = vy >> SHIFT, bz = vz >> SHIFT;
                    final int key = keyOf(bx, by, bz);
                    if (key <= 0) break;               // 越界（实际不可能）：别在这里打转
                    if (key != curKey) {
                        curKey = key;
                        // 🔴 用 `findSlot` 而不是 `slotOf`：后者会写单条缓存，
                        //    侵蚀一通扫会把 raycast 的快路径缓存冲掉（raycast 会变慢一倍以上）。
                        final int slot = findSlot(key);
                        curSlot = slot;
                        curBase = slot < 0 ? -1 : slot * BVOX;
                        /**
                         * 🔴 这里**不动** `mlast`。
                         *
                         * 范本用**单独的 `wr`** 记"被写过"，就是为了不碰 LRU 依据 ——
                         * 侵蚀是"光线扫过"，不是"看见了这个块"，让它改 `mlast` 会把
                         * "哪些块该被淘汰"整个改掉（范本实测 room 场景可走格 5359→5247）。
                         * 手机端没有走行图，`mlast` 只服务 LRU ⇒ 干脆不记。
                         */
                    }
                    if (curBase < 0) {
                        // 空块：一步跳到块出口之后（跳过整块，不碰体素）
                        final float exit = blockExitT(px, py, pz, dx, dy, dz, bx, by, bz, bm);
                        final float lim = exit < tEnd ? exit : tEnd;
                        final float t0 = t;
                        while (t < lim) t += tStep;
                        if (t == t0) t += tStep;       // 防御：出口算到当前位置之前时别卡死
                        curKey = 0;
                        curBase = -1;
                        curSlot = -1;
                        continue;
                    }
                    /**
                     * 🔴 **位姿不可信的帧不许抹东西**。
                     *
                     * 块级门限判"这一块这一帧根本没咬住地图"时，它的深度要么是错的、要么
                     * 地图是歪的。这种帧的"表面前方"不是自由空间，是一条**画错的射线** ——
                     * 拿它去打折，等于让坏帧把好数据抹掉（这正是"一动就变糊"最快的路径）。
                     * 融合不更新 + 侵蚀不动，才是"这帧在这块上完全没发生"。
                     */
                    if (bpass[curSlot] == 2) { t += tStep; continue; }
                    final int idx = curBase | ((vy & MASK) << 6) | ((vz & MASK) << 3) | (vx & MASK);
                    final int w0 = W[idx] & 0xff;
                    if (w0 == 0) { t += tStep; continue; }
                    if (S[idx] >= 0) { t += tStep; continue; }   // 已经是空的，不用清
                    /**
                     * **高权重 + 最近被正面确认过 ⇒ 不打折**（关掉实测 rescan 接缝 2.7→54.5 mm）。
                     *
                     * <p>`w ≥ 32` 是"被十几帧反复确认过"的意思；`qage >> 3` 是"这个体素
                     * 最近一次被融合带正面覆盖的帧号"（见 {@link #qage}）。
                     *
                     * <p>两条同时成立时，它已经是一个**被反复确认过的表面**。此时"某条光线
                     * 说它在表面前方"只有两种可能：那条光线是掠射擦过去的（噪声），或者
                     * 那个表面真的没了（幽灵）。所以不能一票否决，要看**确认有多新**：
                     * 还在 AGE 帧窗口内 ⇒ 是噪声，留着；超窗 ⇒ 是幽灵，恢复正常力度打折。
                     */
                    final byte qb = qage[idx];
                    final int age = (frame - ((qb & 0xff) >> 3)) & 31;
                    if (w0 >= CARVE_PROTECT_W && age <= CARVE_PROTECT_AGE) {
                        t += tStep;
                        continue;
                    }
                    W[idx] = (byte) (w0 >> 1);
                    if ((W[idx] & 0xff) <= 1) {
                        W[idx] = 0;
                        S[idx] = 0;
                        qage[idx] = 0;      // 清成"没数据"⇒ 历史质量也要归零，否则重建时学不动
                    }
                    n++;
                    // 诊断：被削的是不是"已经建好的面"（这正是"回去再扫一遍，老数据变乱"的直接证据）
                    if (w0 >= holdMinW) lastCarvedEst++;
                    t += tStep;
                }
            }
        }
        return n;
    }

    // ─────────────────────────────── 查询 ───────────────────────────────

    /**
     * 地图在某个世界点上的颜色（0xAARRGGBB）；没有数据返回 0。
     *
     * <p>给 {@link Tracker} 的**颜色一致性闸**用（v0.11.6）：对齐时把"地图上这个点是什么颜色"
     * 和"这一帧这个点是什么颜色"比一下，颜色对不上的对应点直接不算 ——
     * 平面场景里深度 ICP 沿平面滑走，靠的就是把盒子正面和背板错配成"同一点"。
     */
    int colorAt(float x, float y, float z) {
        final int ix = (int) Math.floor(x * invVoxel);
        final int iy = (int) Math.floor(y * invVoxel);
        final int iz = (int) Math.floor(z * invVoxel);
        final int p = poolIndexOf(ix, iy, iz);
        if (p < 0) return 0;
        if (wht[p] == 0) return 0;
        return col[p];
    }

    /** 单个体素的 sdf（米）。块不存在或权重 0 → NaN（"没数据"，不是"距离 0"）。 */
    private float sdfVoxel(int ix, int iy, int iz) {
        int p = poolIndexOf(ix, iy, iz);
        if (p < 0) return Float.NaN;
        if (wht[p] == 0) return Float.NaN;
        return (sdf[p] / SDF_SCALE) * trunc;
    }

    /** 体素坐标 → 池下标（-1 = 块不在）。走单条块缓存。 */
    private int poolIndexOf(int ix, int iy, int iz) {
        int bx = ix >> SHIFT, by = iy >> SHIFT, bz = iz >> SHIFT;   // 负数右移 = floor ✓
        int key = keyOf(bx, by, bz);
        if (key < 0) return -1;
        int slot = slotOf(key);
        if (slot < 0) return -1;
        return slot * BVOX + (((iy & MASK) << 6) | ((iz & MASK) << 3) | (ix & MASK));
    }

    /**
     * 世界点的三线性插值 sdf（米）。有数据的角参与归一化；几乎全无 → NaN。
     *
     * 为什么允许"缺角"：射线上总有一半采样点落在表面另一侧，那些体素权重还小，
     * 但它们的符号是**有用**的（找零交叉全靠它）。硬要求 8 角齐全等于把带子削窄一半。
     */
    private float sdfWorld(float x, float y, float z) {
        final float gx = x * invVoxel - 0.5f;
        final float gy = y * invVoxel - 0.5f;
        final float gz = z * invVoxel - 0.5f;
        final int x0 = (int) Math.floor(gx), y0 = (int) Math.floor(gy), z0 = (int) Math.floor(gz);
        final float fx = gx - x0, fy = gy - y0, fz = gz - z0;

        /**
         * 快路径：8 个角**全在同一个块里**时（采样点离块边界超过半个体素，raycast 里
         * 八成的采样都是这样），只需要一次块查询 + 8 次数组读。
         *
         * 为什么值得单独写：通用路径每个角都要算一次块坐标、拼一次 key、探一次哈希
         * （哪怕有单条缓存命中，也是一串移位/比较）。实测 raycast 里这一项占了一半
         * 以上的时间 —— 每条光线几十个采样 × 8 个角，乘法一放大就是几百万次。
         */
        if ((x0 & MASK) != MASK && (y0 & MASK) != MASK && (z0 & MASK) != MASK) {
            final int slot = slotOf(keyOf(x0 >> SHIFT, y0 >> SHIFT, z0 >> SHIFT));
            if (slot >= 0) {
                final int base = (slot * BVOX)
                        | ((y0 & MASK) << 6) | ((z0 & MASK) << 3) | (x0 & MASK);
                return trilerp(base, fx, fy, fz);
            }
            return Float.NaN;
        }
        return sdfWorldSlow(x0, y0, z0, fx, fy, fz);
    }

    /**
     * 三线性插值 · 同一块内的 8 个角。
     *
     * 块内下标 = `x + z·8 + y·64`（= 写入方 integrate 的 `x | z<<3 | y<<6`）。
     * 所以角偏移是 **+1 / +64 / +8**（x / y / z），写反成 +1/+8/+64 就是 y/z 互换。
     *
     * 🔴 这个坑很阴：写反了**不报错、不崩**，只是 8 个角被读到别的格子上，于是
     * 「块里明明有数据 → 读回来 NaN」。raycast 拿不到值就当"这里没数据"跳过，
     * 结果是大部分采样点被静默丢掉 —— 表面还在（带子有 4 个体素厚，剩下那部分也够
     * 找到零交叉），所以深度几乎不变、只有边角变糊，肉眼和自检都很难发现。
     * 判断标准：把快路径关掉，两条路径的结果必须**逐像素一致**（差一点点就是这里错了）。
     */
    private float trilerp(int base, float fx, float fy, float fz) {
        float acc = 0f, wsum = 0f;
        final float iv = trunc / SDF_SCALE;
        for (int c = 0; c < 8; c++) {
            final int p = base + (c & 1)
                    + ((c >> 1) & 1) * (BLOCK * BLOCK)
                    + ((c >> 2) & 1) * BLOCK;
            if (wht[p] == 0) continue;
            final float wgt = ((c & 1) != 0 ? fx : 1f - fx)
                    * (((c >> 1) & 1) != 0 ? fy : 1f - fy)
                    * (((c >> 2) & 1) != 0 ? fz : 1f - fz);
            acc += sdf[p] * iv * wgt;
            wsum += wgt;
        }
        return wsum > 0.05f ? acc / wsum : Float.NaN;
    }

    /** 慢路径：8 个角可能分散在相邻块里（采样点贴块边界时）。 */
    private float sdfWorldSlow(int x0, int y0, int z0, float fx, float fy, float fz) {
        float acc = 0f, wsum = 0f;
        final float iv = trunc / SDF_SCALE;
        for (int c = 0; c < 8; c++) {
            final int ix = x0 + (c & 1), iy = y0 + ((c >> 1) & 1), iz = z0 + ((c >> 2) & 1);
            final int p = poolIndexOf(ix, iy, iz);
            if (p < 0) continue;
            if (wht[p] == 0) continue;
            final float wgt = ((c & 1) != 0 ? fx : 1f - fx)
                    * (((c >> 1) & 1) != 0 ? fy : 1f - fy)
                    * (((c >> 2) & 1) != 0 ? fz : 1f - fz);
            acc += sdf[p] * iv * wgt;
            wsum += wgt;
        }
        return wsum > 0.05f ? acc / wsum : Float.NaN;
    }

    /** 截断距离 μ（米），闸门阈值要用它。 */
    float truncMu() { return trunc; }

    /**
     * 世界点处的 TSDF 梯度（**朝外**的单位向量），写进 `out3`。
     *
     * 用中心差分而不是单侧：单侧差分会把零交叉偏半个体素，ICP 的残差直接吃到这个
     * 偏移上（表现为"跟踪看着收敛了，但地图一直在慢慢平移"）。
     * 任一侧没数据 → 返回 (0,0,0)，调用方（Tracker）必须能识别这个哨兵，
     * **别把零向量拿去归一化**（那会得到 NaN 并污染整轮 ICP）。
     */
    void gradient(float x, float y, float z, float[] out3) {
        final float e = voxel;
        final float gx = sdfWorld(x + e, y, z) - sdfWorld(x - e, y, z);
        final float gy = sdfWorld(x, y + e, z) - sdfWorld(x, y - e, z);
        final float gz = sdfWorld(x, y, z + e) - sdfWorld(x, y, z - e);
        if (gx != gx || gy != gy || gz != gz) {          // 有一侧 NaN
            out3[0] = 0f; out3[1] = 0f; out3[2] = 0f;
            return;
        }
        final float n = (float) Math.sqrt(gx * gx + gy * gy + gz * gz);
        if (!(n > 1e-6f)) {
            out3[0] = 0f; out3[1] = 0f; out3[2] = 0f;
            return;
        }
        out3[0] = gx / n; out3[1] = gy / n; out3[2] = gz / n;
    }

    // ─────────────────────────────── raycast ───────────────────────────────

    private Raycast obtainRaycast(int w, int h, int stride) {
        if (rcCache == null || rcCache.w != w || rcCache.h != h || rcCache.stride != stride) {
            rcCache = new Raycast(w, h, stride);
        } else {
            Arrays.fill(rcCache.depth, 0f);
            Arrays.fill(rcCache.hit, false);
        }
        return rcCache;
    }

    /**
     * 从 `Twc` 出发沿每条光线找零交叉，得到"地图认为从这儿看应该多深"。
     *
     * 这是**帧到图跟踪的地基**：拿它和实拍深度做点-面 ICP，得到的是"相对整张地图"的
     * 位姿，而不是"相对上一帧" —— 误差不再逐帧累乘（帧到帧实测 360° 闭环能飘几十 cm，
     * 帧到图能压到几 cm）。同时也是单目尺度 `s` 的唯一锚点（没有它，s 只能瞎猜）。
     *
     * ## 为什么先按块跳、再按体素走
     * 按体素步进（0.025 m 步长、8 m 射程）= 每光线 320 步，每步一次三线性插值
     * （8 次块查询）。320²/4 = 2.5 万条光线就是**上千万次插值**，手机上几百毫秒。
     * 而地图是**稀疏**的（只有被看到过的表面附近才分配块）⇒ 绝大多数步走在空块里。
     * 所以先按块走：块不存在就一次射线-盒求交跳到块出口（O(1)），
     * 只有真进了有数据的块才降到体素粒度。
     *
     * @param tMax   最远前向深度（米），建议 8.0
     * @param stride 像素步长；返回的 depth/hit 在其余像素上是 0/false
     * @return 复用的 {@link Raycast}（下一次调用会覆写，要用就当场用）
     */
    Raycast raycast(float[] Twc, float f, float cx, float cy,
                    int w, int h, float tMax, int stride) {
        if (stride < 1) stride = 1;
        final Raycast rc = obtainRaycast(w, h, stride);
        final float[] dd = rc.depth;
        final boolean[] hit = rc.hit;

        final float ox = Twc[3], oy = Twc[7], oz = Twc[11];
        final float rgX = Twc[0], rgY = Twc[4], rgZ = Twc[8];
        final float upX = Twc[1], upY = Twc[5], upZ = Twc[9];
        final float fwX = Twc[2], fwY = Twc[6], fwZ = Twc[10];

        final float vs = voxel, invBm = 1f / blockMeters();
        final float near = T_NEAR;

        for (int v = 0; v < h; v += stride) {
            final float vv = (cy - v) / f;
            final int row = v * w;

            for (int u = 0; u < w; u += stride) {
                final float uu = (u - cx) / f;
                final float dx = uu * rgX + vv * upX + fwX;
                final float dy = uu * rgY + vv * upY + fwY;
                final float dz = uu * rgZ + vv * upZ + fwZ;
                final float L = (float) Math.sqrt(dx * dx + dy * dy + dz * dz);
                if (!(L > 1e-9f)) continue;

                // 步长 = 0.5 体素 **按弧长**，换算成 t 要除以 L（D 没归一化）
                final float dt = 0.5f * vs / L;
                final float eps = 0.02f * vs / L;

                float t = near;
                float prevS = Float.NaN, prevT = 0f;
                boolean found = false;

                while (t < tMax) {
                    final float px = ox + dx * t, py = oy + dy * t, pz = oz + dz * t;
                    final int bx = (int) Math.floor(px * invBm);
                    final int by = (int) Math.floor(py * invBm);
                    final int bz = (int) Math.floor(pz * invBm);

                    final float tn = blockExit(px, py, pz, dx, dy, dz, bx, by, bz);
                    final int slot = slotOf(keyOf(bx, by, bz));

                    if (slot < 0) {
                        // 空块：直接跳到块出口，块内一步都不走
                        if (!(tn > 0f) || tn == Float.POSITIVE_INFINITY) break;
                        t += tn + eps;
                        prevS = Float.NaN;          // 🔴 跳过了空间，符号链断了，不能拿来插值
                        continue;
                    }

                    float tBlockEnd = t + tn;
                    if (!(tn > 0f) || tn == Float.POSITIVE_INFINITY || tBlockEnd > tMax) tBlockEnd = tMax;

                    while (t < tBlockEnd) {
                        final float s = sdfWorld(ox + dx * t, oy + dy * t, oz + dz * t);
                        if (s == s) {                               // 非 NaN = 这里有数据
                            if (s <= 0f) {                          // 进到实体内 = 穿过表面
                                float tz;
                                if (prevS == prevS && prevS > 0f) {
                                    /**
                                     * 线性插值出零交叉，再在交点附近**细分**（regula falsi）。
                                     * 只做二分也行，但线性插值利用了 s 的幅值，同样迭代次数
                                     * 精度高一个量级（表面两侧 s 未必对称）。
                                     */
                                    float lo = prevT, hi = t, sLo = prevS, sHi = s;
                                    tz = lo + (hi - lo) * (sLo / (sLo - sHi));
                                    for (int k = 0; k < 3; k++) {
                                        final float sm = sdfWorld(ox + dx * tz, oy + dy * tz, oz + dz * tz);
                                        if (sm != sm) break;
                                        if (sm > 0f) { lo = tz; sLo = sm; } else { hi = tz; sHi = sm; }
                                        tz = lo + (hi - lo) * (sLo / (sLo - sHi));
                                    }
                                } else {
                                    // 进块第一个采样点就已经是负的（贴着表面进来的）：
                                    // 没有上一个正样本可插值，只能取当前 t。
                                    tz = t;
                                }
                                if (tz >= near && tz <= tMax) {
                                    dd[row + u] = tz;       // t 就是前向深度（d·fwd = 1）
                                    hit[row + u] = true;
                                }
                                found = true;
                                break;
                            }
                            prevS = s;
                            prevT = t;
                        }
                        t += dt;
                    }

                    if (found) break;
                    t += eps;      // 出块后抖一点，别停在块边界上反复进同一个块
                }
            }
        }

        return rc;
    }

    /**
     * 光线从 (px,py,pz) 沿 d 走到块 (bx,by,bz) 盒外的参数增量（t 的单位与前向深度一致）。
     *
     * 🔴 返回的是**相对起点的增量**，不是绝对 t。当成绝对 t 用（`t = tn`）时
     * `tn=0.14 > t=1.46` 为假 ⇒ 当场 break ⇒ **一条射线都打不中**，
     * 而测试只报"应该有命中"，根本看不出是这一步错的。
     */
    private float blockExit(float px, float py, float pz,
                            float dx, float dy, float dz, int bx, int by, int bz) {
        final float bm = blockMeters();
        float best = Float.POSITIVE_INFINITY;
        if (dx > 1e-12f) {
            float v = ((bx + 1) * bm - px) / dx;
            if (v > 1e-9f && v < best) best = v;
        } else if (dx < -1e-12f) {
            float v = (bx * bm - px) / dx;
            if (v > 1e-9f && v < best) best = v;
        }
        if (dy > 1e-12f) {
            float v = ((by + 1) * bm - py) / dy;
            if (v > 1e-9f && v < best) best = v;
        } else if (dy < -1e-12f) {
            float v = (by * bm - py) / dy;
            if (v > 1e-9f && v < best) best = v;
        }
        if (dz > 1e-12f) {
            float v = ((bz + 1) * bm - pz) / dz;
            if (v > 1e-9f && v < best) best = v;
        } else if (dz < -1e-12f) {
            float v = (bz * bm - pz) / dz;
            if (v > 1e-9f && v < best) best = v;
        }
        return best;
    }

    // ─────────────────────────────── 提取 ───────────────────────────────

    /**
     * 零交叉提取：遍历**有块的**体素，找符号变化的那条边，线性插值出交点。
     *
     * ## 每条边只数一次
     * 遍历时只看体素到自己 +x/+y/+z 邻居的那条边，所以每条边**天然只被访问一次**
     * （它的低索引端），不需要额外去重。
     * 🔴 但不能用"只看 s(a)<0 且 s(b)>=0"来去重 —— 那等于只收背面、把正面全丢掉：
     * 一堵正对相机的墙在 +z 方向上是"由空变实"，会整片消失（实测提取出 0 个点）。
     * 判据必须是 `(s(a)<0) != (s(b)<0)`。
     *
     * ## 为什么三轴都做
     * 只做 x 的话，**垂直于 x 的面上一个点都没有**（那个面沿 x 无零交叉）——
     * 一堵正对相机的墙会整片消失。三轴都做才是各向同性的。
     *
     * ## 抽稀
     * 先数一遍（只判符号，不插值），再按 `ceil(count/maxPoints)` 的步长挑点。
     * 两趟而不是"装满就停"：装满了就停会让点云只覆盖**前几个块**（空间上有偏，
     * 表现为"地图只有左半边"）。两趟保证最大点数**由构造保证**，永远不截断。
     *
     * ## 成本
     * 与**块数**成正比，与点数无关：≈512 体素/块 × 3 次邻居判断。实测 938 块
     * 12 ms、3000 块约 40 ms（桌面）。所以"点数封顶 15 万"并不能省这一步的时间。
     *
     * @param maxPoints 点数上限（建议 15 万：再多的细节在手机屏上看不出来）
     * @param minW 显示权重下限：1 = 只看"有没有数据"；2~3 会滤掉"只看过一眼、
     *             还没被平均值降噪过"的点（头几帧点会变少，所以调用方按帧数给斜坡）。
     * @return **世界坐标**点云。🔴 返回的是内部复用对象，下次 extract 会覆写。
     *
     * <p>`minW = 1` 时看过 1 帧的点和看过 64 帧的点
     * 长得一模一样，用户看到的是"全都一样可信"。
     *
     * <p>为什么不直接按权重调不透明度：{@link Cloud} 只有位置+颜色，没有逐点 alpha，
     * 加一路 alpha 要动渲染器和提取两处，收益不抵这个复杂度。
     */
    Cloud extract(int maxPoints, int minW) {
        if (maxPoints < 1) maxPoints = 1;
        showMinW = minW < 1 ? 1 : (minW > W_MAX ? W_MAX : minW);
        cloud.clear();

        // ── 第 1 趟：数交点 ──
        int count = 0;
        for (int slot = 0; slot < used; slot++) {
            if (!live[slot]) continue;
            final int base = slot * BVOX;
            final int ox0 = mbx[slot] << SHIFT, oy0 = mby[slot] << SHIFT, oz0 = mbz[slot] << SHIFT;
            for (int lz = 0; lz < BLOCK; lz++) {
                for (int ly = 0; ly < BLOCK; ly++) {
                    // 🔴 块内下标 = x + z*8 + y*64（和 integrate / poolIndexOf 必须逐位一致）。
                    // 写成 z*64 + y*8 就是把 y/z 换了位 ⇒ 提取出一张"转置"的地图，
                    // 交点几乎全丢（实测五万多像素的墙只出 260 个点）。
                    final int lrow = (ly << 6) | (lz << 3);
                    for (int lx = 0; lx < BLOCK; lx++) {
                        count += countVox(base, lrow | lx, lx, ly, lz,
                                ox0 + lx, oy0 + ly, oz0 + lz);
                    }
                }
            }
        }
        if (count == 0) return cloud;

        final int stride = count > maxPoints ? (count + maxPoints - 1) / maxPoints : 1;
        cloud.ensureCapacity(count / stride + 1);

        // ── 第 2 趟：按步长挑点，插值 + 上色 + 便宜法向 ──
        int seen = 0;
        for (int slot = 0; slot < used; slot++) {
            if (!live[slot]) continue;
            final int base = slot * BVOX;
            final int ox0 = mbx[slot] << SHIFT, oy0 = mby[slot] << SHIFT, oz0 = mbz[slot] << SHIFT;
            for (int lz = 0; lz < BLOCK; lz++) {
                for (int ly = 0; ly < BLOCK; ly++) {
                    // 🔴 块内下标 = x + z*8 + y*64（和 integrate / poolIndexOf 必须逐位一致）。
                    // 写成 z*64 + y*8 就是把 y/z 换了位 ⇒ 提取出一张"转置"的地图，
                    // 交点几乎全丢（实测五万多像素的墙只出 260 个点）。
                    final int lrow = (ly << 6) | (lz << 3);
                    for (int lx = 0; lx < BLOCK; lx++) {
                        seen = emitVox(base, lrow | lx, lx, ly, lz,
                                ox0 + lx, oy0 + ly, oz0 + lz, seen, stride);
                    }
                }
            }
        }
        return cloud;
    }

    /**
     * 一个体素沿 +x/+y/+z 三条边有几次符号变化（"实↔空"都算，这才是表面）。
     *
     * 🔴 判据必须是 `(sa<0) != (sb<0)`，不能写成 `sa<0 && sb>=0`：
     * 后者只认"朝 +轴 由实变空"，等于**只收背面、丢掉全部正面** ——
     * 一堵正对相机的墙在 +z 方向上正是"由空变实"，会整片消失（实测提取出 0 个点）。
     * 也不会数重：每条边只在它的**低索引端**被访问一次。
     */
    private int countVox(int base, int l, int lx, int ly, int lz, int ix, int iy, int iz) {
        if ((wht[base + l] & 0xff) < showMinW) return 0;
        final short sa = sdf[base + l];

        int n = 0;
        int ni = (lx < BLOCK - 1) ? base + l + 1 : poolIndexOf(ix + 1, iy, iz);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)) n++;
        ni = (ly < BLOCK - 1) ? base + l + BLOCK * BLOCK : poolIndexOf(ix, iy + 1, iz);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)) n++;
        ni = (lz < BLOCK - 1) ? base + l + BLOCK : poolIndexOf(ix, iy, iz + 1);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)) n++;
        return n;
    }

    /** 同上的"发射"版本；返回新的全局已计数（用来做等间隔抽稀）。 */
    private int emitVox(int base, int l, int lx, int ly, int lz,
                        int ix, int iy, int iz, int seen, int stride) {
        if ((wht[base + l] & 0xff) < showMinW) return seen;
        final short sa = sdf[base + l];

        final int c = col[base + l] != 0 ? col[base + l] : 0xffcfcfcf;
        final float vs = voxel;

        int ni = (lx < BLOCK - 1) ? base + l + 1 : poolIndexOf(ix + 1, iy, iz);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)
                && (seen++ % stride) == 0) {
            addCrossVoxel(ix, iy, iz, sa, sdf[ni], 0, c, vs);
        }
        ni = (ly < BLOCK - 1) ? base + l + BLOCK * BLOCK : poolIndexOf(ix, iy + 1, iz);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)
                && (seen++ % stride) == 0) {
            addCrossVoxel(ix, iy, iz, sa, sdf[ni], 1, c, vs);
        }
        ni = (lz < BLOCK - 1) ? base + l + BLOCK : poolIndexOf(ix, iy, iz + 1);
        if (ni >= 0 && (wht[ni] & 0xff) >= showMinW && (sa < 0) != (sdf[ni] < 0)
                && (seen++ % stride) == 0) {
            addCrossVoxel(ix, iy, iz, sa, sdf[ni], 2, c, vs);
        }
        return seen;
    }

    /**
     * 把体素 a 与 +axis 邻居之间的零交叉点写进 cloud。
     *
     * 位置：体素 a 的**中心** + frac·vs 沿轴（frac = s_a/(s_a−s_b) ∈ (0,1]）。
     * 法向：体素 a 处的**前向差分**（三个 +1 邻居，其中两个通常落在块缓存里）。
     * 不用 6 点中心差分：那是提取 15 万点 × 6 次插值，白花 20 ms；
     * 打光只要方向对，半个体素的偏置看不出来。真要精确法向就调 {@link #gradient}。
     */
    private void addCrossVoxel(int ix, int iy, int iz,
                               short sa, short sb, int axis, int c, float vs) {
        final float frac = sa / (float) (sa - sb);      // sa<0, sa-sb<0 ⇒ frac ∈ (0,1]
        float wx = (ix + 0.5f) * vs, wy = (iy + 0.5f) * vs, wz = (iz + 0.5f) * vs;
        if (axis == 0) wx += frac * vs;
        else if (axis == 1) wy += frac * vs;
        else wz += frac * vs;

        final float saM = (sa / SDF_SCALE) * trunc;
        float gx = sdfVoxel(ix + 1, iy, iz) - saM;
        float gy = sdfVoxel(ix, iy + 1, iz) - saM;
        float gz = sdfVoxel(ix, iy, iz + 1) - saM;
        if (gx != gx) gx = 0f;
        if (gy != gy) gy = 0f;
        if (gz != gz) gz = 0f;
        float nn = (float) Math.sqrt(gx * gx + gy * gy + gz * gz);
        if (nn > 1e-6f) {
            gx /= nn; gy /= nn; gz /= nn;
        } else {
            // 退化（三条前向邻居都没数据）：退回"穿越轴"当法向，至少方向朝外
            gx = axis == 0 ? 1f : 0f;
            gy = axis == 1 ? 1f : 0f;
            gz = axis == 2 ? 1f : 0f;
        }
        cloud.add(wx, wy, wz, gx, gy, gz, c);
    }
}
