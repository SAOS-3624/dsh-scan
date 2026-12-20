package com.dsh.scan;

import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;

/**
 * Imu —— 陀螺仪先验：把「两帧之间转了多少」直接量出来，ICP 只负责修平移。
 *
 * <h3>为什么要它（台架已量化）</h3>
 * 帧到图单步误差 ≈ 1 cm / 0.6°（{@code docs/台架结论-TSDF与帧到图-20261211.md} 表 4），
 * 而且旋转在对称场景里本身是<b>退化</b>的：绕柱无箱时位姿误差中位 170 cm / 117°。
 * 陀螺仪一次积分就可靠（50 Hz、1 s 内漂 &lt; 0.1°），所以：
 * <pre>
 *   先验 T0 ──Imu.applyTo──→ T0'（旋转已更新）──ICP──→ T_new（只信它的平移）
 * </pre>
 *
 * <h3>每帧怎么用（3 行）</h3>
 * <pre>
 *   imu.start();                        // 开始时一次
 *   float[] prior = imu.applyTo(last);  // 每帧：拿到「转过之后」的先验
 *   if (imu.lastAngleDeg &gt; 2f) ...      // 状态条；同时也是「有没有动」的判据
 * </pre>
 * 没有陀螺仪（{@code available()==false}）就整段跳过，退回纯 ICP，行为和现在一模一样。
 *
 * <h3>加速度计为什么在</h3>
 * 只用来判「静止」以标定零偏。二次积分误差 ∝ t²，秒级就飘到米，所以<b>不做</b>速度/位移积分。
 *
 * <hr>
 *
 * <h3>🔴 坐标映射推导（最容易错的地方，逐行看）</h3>
 *
 * 设备系（{@link Sensor} 文档给的定义）：x 右、y 上（朝手机顶部）、z 朝屏幕外（朝用户），<b>右手系</b>。<br>
 * 本工程的相机系（{@code Cam}/{@code Frame}/{@code Icp} 的投影）：x 右、y 上、z 朝前（后置摄像头看出去）。
 * 证据在代码里：{@code u = f·x/z + cx}、{@code v = cy − f·y/z} —— x 增大向右、y 增大向上、z 增大在前。
 *
 * <p>两者只差一个 z 的方向，所以<b>位置/速度这类极向量</b>（polar vector）的换算是：
 * <pre>
 *   v_cam = S · v_dev ,  S = diag(+1, +1, −1)
 * </pre>
 * ⚠️ <b>det(S) = −1：这是「镜面」不是「旋转」。</b>「绕 y 轴 180°」是 diag(−1,+1,−1)，不是它；
 * 之所以只能说「x、y 相同、z 取反」，是因为本工程的相机系（x 右、y 上、z 前）本身就是
 * <b>左手系</b>（右手定则下 x×y 指向用户，而 z 指向景物）。这不是 bug —— {@code Icp/Tracker/Tsdf}
 * 全部按这个约定写的，改了反而全错。
 *
 * <p>左手系不影响旋转矩阵本身的运算（R 仍是 det=+1 的正交阵，复合/求逆/正交化照旧），
 * 只影响<b>「从设备系搬到相机系」这一步</b>，而且极向量和轴向量（axial vector）的搬法不同：
 * <pre>
 *   旋转矩阵：R_cam = S · R_dev · S            （S⁻¹ = S，因为 S 对称且正交）
 *   角速度：  ω_cam = det(S) · S · ω_dev       （轴向量要多乘一个 det(S)）
 * </pre>
 * 代入 S = (1,1,−1)、det = −1 得到本文件用的式子：
 * <pre>
 *   ω_cam = ( −ωx , −ωy , +ωz )
 * </pre>
 * <b>不是</b>直接 (ωx, ωy, −ωz)。举个能对得上的例子：把手机立着正对前方，绕竖直轴（设备 +y）
 * 按右手定则转 +θ，手机右边缘被推离自己 ⇒ 摄像头是往<b>左</b>pan；而在相机系里「往左 pan」
 * 正是绕 cam +y 转 −θ。所以 y 分量必须取反。用错（直接搬极向量的符号）的后果：
 * yaw 方向整个反了，越转地图越拧，症状和「越跑越远」叠在一起，很难查。
 *
 * <p>🔧 <b>真机验一次（30 秒，一步操作）</b>：
 * 手机竖直正对前方、屏幕朝自己，像「摇头说不是」那样绕竖直轴匀速转 90°，
 * 看 {@link #lastAngleDeg} —— 应该报 ≈ 90（只关心大小和轴向，不关心正负；
 * 正负取决于你往哪边转）。<br>
 * · 若<b>转 yaw 却报到 roll/pitch 上</b>（角度跑到别的轴）⇒ 是 {@link #DEVICE_TO_CAM} 的轴对错了，
 * 检查是不是被谁改成了 (1,−1,−1) 之类；<br>
 * · 若<b>整体符号反</b>（往左转报正、往右转报负）⇒ 只改 {@code step()} 里三行 {@code s0/s1/s2}
 * 前面的 {@code DET} 为 {@code -DET}，一处即可，三个轴一起翻，不会破坏右手关系。
 *
 * <hr>
 *
 * <h3>🔴 左乘还是右乘（为什么是 R_new = R_prev · P）</h3>
 * 陀螺仪给的是<b>机体系</b>角速度：{@code Ṙ = R·[ω]×}，离散化后
 * {@code R(t+dt) = R(t)·exp([ω dt]×)} —— 增量永远写在<b>右边</b>，因为它描述的是
 * 「相机自己这个坐标系又转了一点」，不是「世界坐标系转了一点」。
 *
 * <p>所以回调里累加也用右乘：{@code pending ← pending · ΔR_i}（每个 ΔR_i 在它自己那一瞬间的
 * 机体系里），整条链正好等于 {@code R_prev⁻¹·R_now}。{@code applyTo} 再把它右乘到先验上：
 * {@code R_new = R_prev · pending = R_now}。
 *
 * <p>若写成左乘 {@code R_new = P · R_prev}，等于把「机身转了 30°」解释成「世界转了 30°」：
 * 手机已经转过 90° 朝右之后，再绕<b>手机自己的</b>竖直轴转头，左乘会变成绕<b>世界的</b>竖直轴转，
 * 轴向立刻错 90°。单帧看不出来，连续十几帧就把地图甩开 —— 这正是本类要消灭的病。
 */
final class Imu implements SensorEventListener {

    // ═══════════════════════ ① 现场可改的常量 ═══════════════════════

    /** 采样周期：GAME ≈ 50 Hz（20 ms）。陀螺积分不怕密，怕疏。 */
    private static final int DELAY = SensorManager.SENSOR_DELAY_GAME;

    /**
     * 设备系 → 相机系 的<b>轴符号</b>（作用在位置/速度这类极向量上）。
     * x 相同（都朝右）、y 相同（都朝上）、z 取反（设备朝用户 / 相机朝景物）。
     * 推导与「为什么不是绕 y 转 180°」见类注释。
     *
     * <p>🔴 v0.11.10：常量**搬到 {@link GyroStill}**（离线工具也要用同一份），这里只留别名，
     * 免得两处各写一遍 —— v0.11.8 的双重映射事故就是这么来的。
     */
    private static final float[] DEVICE_TO_CAM = GyroStill.DEV_TO_CAM;

    /** det(S)：S 是镜面（−1）时，角速度这个<b>轴向量</b>要多乘它一次。 */
    private static final float DET = GyroStill.DET;

    // ═══════════════════════ ② 数值与判据 ═══════════════════════

    /**
     * 死区与"安静"门限<b>已经搬到 {@link GyroStill}</b>（连同静止判据与零偏估计）。
     *
     * <p>为什么搬：这两条门限以前只活在这个类里，而本类依赖 {@code android.hardware.*}
     * ⇒ 离线重跑（{@code Refilter}）根本碰不到它，"判据吃掉了多少转动"只能在真机上猜。
     * 现在 App 与离线工具跑的是<b>同一份纯 Java 实现</b>，{@link GyroStill#TIGHT}
     * （0.05/0.02 → 0.02/0.01）与 {@link GyroStill#ACCEL_STILL}（用含重力加速度计判静）
     * 是两个独立开关，默认关。
     */

    /** 单步 dt 上限在 {@link GyroStill#DT_MAX}（判据与积分步长必须用同一个值）。 */


    // ═══════════════════════ ③ 传感器与状态 ═══════════════════════

    /** 判据 + 零偏估计（纯 Java，App 与 {@code tools/replay/Refilter} 共用，见 {@link GyroStill}）。 */
    private final GyroStill still = new GyroStill();

    private final SensorManager sm;
    private final Sensor gyro;
    private final Sensor linAcc;          // 可能为 null（很多低端机没有）

    /** 回调线程写、applyTo 读：volatile 只保证「看到新引用」，元素级一致性靠 lock。 */
    private volatile float[] pendingR = new float[9];
    /** 陀螺映射用的临时缓冲（避免每样本分配）。 */
    private final float[] scratch2 = new float[3];
    /** 一个样本的处理结果 {@code {dt, wx, wy, wz}}（{@link GyroStill#step} 的输出）。 */    private final float[] stillOut = new float[4];
    /** 线性加速度（**已去重力**）的模长；NaN = 这一路没有/还没送数。 */
    private float linMag = Float.NaN;
    /** applyTo 取走的快照（只有推理线程碰，不需要锁）。 */
    private final float[] takenR = new float[9];
    /** 回调里 Rodrigues 的临时 3×3（只在 lock 内用）。 */
    private final float[] scratch = new float[9];
    /** applyTo 里复合+正交化的临时 3×3（只有推理线程碰）。 */
    private final float[] comp = new float[9];
    /** 回调与 applyTo 的唯一共享可变状态，临界区只有 9 个 float 的拷贝。 */
    private final Object lock = new Object();

    private int pendingN;                 // 自上次 applyTo 以来积了几个样本（锁内）
    private boolean running;

    // ═══════════════════════ ④ 契约字段（给状态条看的）═══════════════════════

    /** 本次 applyTo 消费掉的转角（度）。没有新数据时为 0。 */
    float lastAngleDeg;

    /**
     * 自 {@link #start} 以来的**累计转角**（度，每次增量取绝对值累加）。
     *
     * 为什么要它：{@link #lastAngleDeg} 是"上一帧到这一帧"的增量，2 fps 时一次 90° 的转动
     * 会被摊成 40~45°×2 —— 光看它**没法判断"我转了 90°，它有没有报 90"**。
     * 有了累计值，真机验轴向就变成一句话：**手转 90°，看 Σ 是不是也涨 90。**
     */
    float accumDeg;

    /**
     * 上一次增量的**转轴**（相机系单位向量）。这是验"轴向映射有没有串轴"的唯一读数：
     * 手持竖直、像摇头那样绕竖轴转 ⇒ 这里应该 y≈±1（x、z 接近 0）。
     * 若报成 x≈1 ⇒ 把 yaw 认成 pitch 了，{@link #DEVICE_TO_CAM} 的轴顺序错了。
     */
    float lastAxisX, lastAxisY, lastAxisZ;

    /**
     * 上一次 {@link #applyTo} 消费掉的增量，**旋转向量**（相机系，**度**，3 个分量）。
     *
     * <p>为什么不能只给 {@link #lastAngleDeg}：联合估计要的是**带方向的锚点** ω₀
     * （正规方程里加 {@code λ‖ω−ω₀‖²}），只知道"转了几度"没法把两个轴分开。
     * 这个向量的模就等于 {@code lastAngleDeg}，方向等于 {@code (lastAxisX,Y,Z)}，
     * 直接喂 {@link Tracker#setGyroPrior} 即可（没有新数据时三个分量都是 0）。
     *
     * <p>⚠️ 顺序：它描述的是"从上一帧到现在"的增量，**必须在 applyTo 里取**，
     * 取完 pendingR 就被清零了。想下一帧再用一次就得自己存一份。
     */
    final float[] lastOmegaDeg = new float[3];

    /** 主轴的单字母标签（状态条一个字符）：x = 抬头低头、y = 左右摇头、z = 侧倾。 */
    String axisTag() {
        final float ax = Math.abs(lastAxisX), ay = Math.abs(lastAxisY), az = Math.abs(lastAxisZ);
        if (ax >= ay && ax >= az) return "x";
        if (ay >= az) return "y";
        return "z";
    }

    /** 陀螺零偏估计（rad/s，三轴，<b>设备系</b>原始读数下的偏置）。由 {@link GyroStill} 维护。 */
    final float[] bias = still.bias;

    /** 判据 + 零偏估计的全部状态与诊断（见 {@link GyroStill}）。 */
    GyroStill stillState() { return still; }

    /** 诊断：真正参与了积分的时长（秒）—— 死区内的时间不算。 */
    float accumulatedSec;

    /** 诊断：收到的陀螺样本数（含死区内、含丢帧）。 */
    long samples;

    // ═══════════════════════ ⑤ 生命周期 ═══════════════════════

    Imu(Context ctx) {
        SensorManager m = null;
        Sensor g = null, la = null;
        if (ctx != null) {
            m = (SensorManager) ctx.getSystemService(Context.SENSOR_SERVICE);
            if (m != null) {
                g = m.getDefaultSensor(Sensor.TYPE_GYROSCOPE);
                la = m.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION);
            }
        }
        sm = m;
        gyro = g;
        linAcc = la;
        setIdentity(pendingR);
    }

    /** 传感器在不在。没有陀螺仪就返回 false，调用方退回纯 ICP（本类其余方法都变成空操作）。 */
    boolean available() {
        return gyro != null;
    }

    void start() {
        if (sm == null || gyro == null) return;

        synchronized (lock) {
            setIdentity(pendingR);
            pendingN = 0;
        }
        // 门限/零偏/标定窗口全在 GyroStill 里；restart() 有意**保留** bias
        // （上次的估计比 0 更接近真值，标定窗口 ≤1 s 里还能继续用）。
        still.restart();
        linMag = Float.NaN;
        lastAngleDeg = 0f;
        accumDeg = 0f;
        lastAxisX = 0f; lastAxisY = 1f; lastAxisZ = 0f;
        accumulatedSec = 0f;
        samples = 0;

        // 已经在跑了（App 启动时就注册过一次）⇒ 只重置状态，别再注册一遍
        if (running) return;

        running = true;
        sm.registerListener(this, gyro, DELAY);
        if (linAcc != null) sm.registerListener(this, linAcc, DELAY);
        /**
         * 🔴 **含重力的加速度计**（v0.11.8 新增，用户要求）：
         * 重力方向是**绝对姿态参考** —— 能锁住陀螺在 roll/pitch 上的长期漂移；
         * 而线性加速度（已去重力）实测基本是噪声，做不了静止检测。
         * 现在两个都录：{@code lx,ly,lz} = 线性加速度，{@code ax,ay,az} = 含重力。
         */
        Sensor raw = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
        if (raw != null) sm.registerListener(this, raw, DELAY);
        /**
         * **磁力计**（v0.11.17）：录下来。它现在不参与姿态（手机周围铁件太多，实测航向不可靠），
         * 但"事后想拿它约束 yaw 漂移"必须有原始数据 —— 而重新录一次的成本远大于多存 12 字节。
         */
        Sensor mag = sm.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);
        if (mag != null) sm.registerListener(this, mag, DELAY);
    }

    /**
     * 这台机器到底有哪些传感器（写进 meta.txt）。
     * 为什么要有：以前只能靠"imu.csv 里那几列是不是 NaN"反推，等于猜。
     */
    String sensorSummary() {
        if (sm == null) return "no-sensor-manager";
        final StringBuilder sb = new StringBuilder();
        if (sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE) != null) sb.append("gyro,");
        if (sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) != null) sb.append("accel,");
        if (sm.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION) != null) sb.append("linacc,");
        if (sm.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD) != null) sb.append("mag,");
        if (sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) != null) sb.append("rotvec,");
        if (sm.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR) != null) sb.append("gamerot,");
        return sb.length() == 0 ? "none" : sb.substring(0, sb.length() - 1);
    }

    void stop() {
        if (sm == null) return;
        if (running) {
            sm.unregisterListener(this);   // 一次摘掉本 listener 的所有传感器
            running = false;
        }
        // 暂停期间的转动不属于「上一帧到这一帧」，丢掉，别在恢复时当作一次大跳
        synchronized (lock) {
            setIdentity(pendingR);
            pendingN = 0;
        }
        still.resetTimeBase();
    }

    // ═══════════════════════ ⑥ 传感器回调（sensor 线程，不许做重活）═══════════════════════

    @Override
    public void onSensorChanged(SensorEvent e) {
        final int type = e.sensor.getType();
        if (type == Sensor.TYPE_MAGNETIC_FIELD) {
            if (Recorder.isRecording()) {
                Recorder.imu(e.timestamp, Float.NaN, Float.NaN, Float.NaN,
                        Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN,
                        e.values[0], e.values[1], e.values[2]);
            }
            return;
        }
        if (type == Sensor.TYPE_ACCELEROMETER) {
            // 含重力：重力方向 = 归一化后的 (ax,ay,az)
            if (Recorder.isRecording()) {
                Recorder.imu(e.timestamp, Float.NaN, Float.NaN, Float.NaN,
                        Float.NaN, Float.NaN, Float.NaN,
                        e.values[0], e.values[1], e.values[2]);
            }
            // 含重力：交给 GyroStill 判「|a|≈g 且重力方向稳」（它自己维护单位向量平滑值）
            still.onGravity(e.values[0], e.values[1], e.values[2]);
            return;
        }
        if (type == Sensor.TYPE_LINEAR_ACCELERATION) {
            // 只存模长给老判据用（{@link GyroStill#ACCEL_STILL}=false 时那条路）；
            // 加速度**不参与**姿态（二次积分秒级就飘）
            linMag = (float) Math.sqrt(e.values[0] * e.values[0]
                    + e.values[1] * e.values[1] + e.values[2] * e.values[2]);
            still.onLinear(linMag);
            // 录制：加速度计也记下来（用户要求"陀螺 + 加速度计都录"；
            // 它不参与姿态，但能用来判断"这段是不是拿着不动"，这对复盘很关键）
            if (Recorder.isRecording()) {
                Recorder.imu(e.timestamp, Float.NaN, Float.NaN, Float.NaN,
                        e.values[0], e.values[1], e.values[2],
                        Float.NaN, Float.NaN, Float.NaN);
            }
            return;
        }
        if (type != Sensor.TYPE_GYROSCOPE) return;
        if (Recorder.isRecording()) {
            Recorder.imu(e.timestamp, e.values[0], e.values[1], e.values[2],
                    Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN);
        }
        onGyro(e.values[0], e.values[1], e.values[2], e.timestamp);
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // 陀螺仪的 accuracy 只有「需要校准/不可信」两档，真机上没可执行的动作
    }

    /**
     * 一个陀螺样本：判静 → 标定/跟随零偏 → 去零偏 → 死区 → 累乘。
     *
     * <p>🔴 v0.11.10：前四步**全部搬进 {@link GyroStill}**（纯 Java）。原因见
     * {@link GyroStill} 的类注释：这段逻辑原来只活在这里，而离线重跑根本调不到它，
     * 于是"静止判据到底吃掉了多少真实转动"只能在真机上猜 —— 这正是任务 B 的病根。
     * 现在 App 与 {@code tools/replay/Refilter --gyrobias 1} 跑的是同一份代码。
     *
     * <p>⚠️ **这里不要做任何轴映射**（v0.11.9 的教训）：映射只在 {@link #step} 里做一次
     * （{@code DEVICE_TO_CAM} × {@code DET}，常量已搬到 {@link GyroStill#DEV_TO_CAM}）。
     * v0.11.8 在这里多加了一层 {@code gyroToCamera}，双重映射把陀螺整体反向：
     * 实测喂给 ICP 的增量与图像 yaw 的相关 **−0.892**（符号反）。
     */
    private void onGyro(float rx, float ry, float rz, long ns) {
        // 判静/零偏/死区：与离线完全同一份实现。返回 0 ⇒ 这一样本不参与积分
        final int take = still.step(ns, rx, ry, rz, stillOut);
        accumulatedSec = still.integratedSec;      // 诊断（状态条读）
        samples = still.nTotal;
        if (take == 0) return;

        // 累乘（右乘，见类注释）；映射在 step 里，只此一处
        synchronized (lock) {
            step(pendingR, stillOut[1], stillOut[2], stillOut[3], stillOut[0], scratch);
            pendingN++;
        }
    }

    // ═══════════════════════ ⑦ 对外：把增量贴到先验位姿上 ═══════════════════════

    /**
     * 取「自上次调用以来」的旋转增量，把上一帧的世界位姿推到当前帧。
     * 只改旋转，平移原样保留（相机是绕光心转的，位置这帧还算旧值，交给 ICP 修）。
     *
     * @param TwcPrev 世界←相机 4×4（行优先），不会被修改
     * @return 新的 4×4；没有新数据时是 TwcPrev 的拷贝（看 {@link #lastAngleDeg}）
     */
    float[] applyTo(float[] TwcPrev) {
        int n;
        synchronized (lock) {
            System.arraycopy(pendingR, 0, takenR, 0, 9);   // 取走快照
            setIdentity(pendingR);                          // 从下一帧重新累
            n = pendingN;
            pendingN = 0;
        }

        final float deg = angleDeg(takenR);
        // 小于 0.005° 的增量没有信息量（浮点噪声量级），当「没数据」
        lastAngleDeg = (n > 0 && deg > 0.005f) ? deg : 0f;
        lastOmegaDeg[0] = lastOmegaDeg[1] = lastOmegaDeg[2] = 0f;
        if (lastAngleDeg > 0f) {
            accumDeg += lastAngleDeg;
            // 转轴 = 反对称部分（R32−R23, R13−R31, R21−R12），归一化。见字段注释。
            final float ax = takenR[7] - takenR[5];
            final float ay = takenR[2] - takenR[6];
            final float az = takenR[3] - takenR[1];
            final float an = (float) Math.sqrt(ax * ax + ay * ay + az * az);
            if (an > 1e-6f) {
                lastAxisX = ax / an; lastAxisY = ay / an; lastAxisZ = az / an;
                // 旋转向量 = 轴 × 角：联合估计的锚点（见 lastOmegaDeg 的注释）
                lastOmegaDeg[0] = lastAxisX * lastAngleDeg;
                lastOmegaDeg[1] = lastAxisY * lastAngleDeg;
                lastOmegaDeg[2] = lastAxisZ * lastAngleDeg;
            }
        }

        // 每帧 new 16 个 float（64 B）是刻意的：返回的数组归调用方，不会被下次调用覆写
        float[] out = new float[16];
        System.arraycopy(TwcPrev, 0, out, 0, 16);
        if (lastAngleDeg == 0f) return out;

        applyRotation(out, takenR, comp);
        return out;
    }

    // ═══════════════════════ ⑧ 数学（static，纯函数，自检脚本直接调）═══════════════════════

    /**
     * 一个陀螺样本的完整增量：ω 设备系 → 相机系 → Rodrigues → 右乘 → 正交化。
     *
     * @param R       3×3 累加器（行优先），原地更新
     * @param wxDev   设备系角速度（rad/s，已去零偏）
     * @param dt      积分步长（秒）
     * @param scratch 调用方复用的 9-float 缓冲（回调里不分配内存）
     */
    static void step(float[] R, float wxDev, float wyDev, float wzDev, float dt, float[] scratch) {
        // 设备系 → 相机系：极向量乘 S，轴向量（角速度）再乘 det(S)。见类注释。
        // 现场若验证出「整体符号反」，把这三行的 DET 改成 -DET 即可（一处，三轴同翻）。
        final float s0 = DET * DEVICE_TO_CAM[0];
        final float s1 = DET * DEVICE_TO_CAM[1];
        final float s2 = DET * DEVICE_TO_CAM[2];

        exp(s0 * wxDev * dt, s1 * wyDev * dt, s2 * wzDev * dt, scratch);

        // R ← R · ΔR：增量在机体系里，必须右乘（类注释有反例）
        final float r00 = R[0], r01 = R[1], r02 = R[2];
        final float r10 = R[3], r11 = R[4], r12 = R[5];
        final float r20 = R[6], r21 = R[7], r22 = R[8];
        final float m00 = scratch[0], m01 = scratch[1], m02 = scratch[2];
        final float m10 = scratch[3], m11 = scratch[4], m12 = scratch[5];
        final float m20 = scratch[6], m21 = scratch[7], m22 = scratch[8];

        R[0] = r00 * m00 + r01 * m10 + r02 * m20;
        R[1] = r00 * m01 + r01 * m11 + r02 * m21;
        R[2] = r00 * m02 + r01 * m12 + r02 * m22;
        R[3] = r10 * m00 + r11 * m10 + r12 * m20;
        R[4] = r10 * m01 + r11 * m11 + r12 * m21;
        R[5] = r10 * m02 + r11 * m12 + r12 * m22;
        R[6] = r20 * m00 + r21 * m10 + r22 * m20;
        R[7] = r20 * m01 + r21 * m11 + r22 * m21;
        R[8] = r20 * m02 + r21 * m12 + r22 * m22;

        orthonormalize(R);   // 每步都收一次，50 Hz × 几分钟也不会跑成非旋转矩阵
    }

    /**
     * Rodrigues：旋转向量 w（rad，已含 dt）→ 3×3，行优先。零分配。
     * <pre>R = I + (sinθ/θ)[w]× + ((1−cosθ)/θ²)[w]×²</pre>
     */
    static void exp(float wx, float wy, float wz, float[] out) {
        final float th2 = wx * wx + wy * wy + wz * wz;
        final float a, b;           // a = sinθ/θ, b = (1−cosθ)/θ²
        if (th2 < 1e-8f) {          // 小角度二阶展开，避免 0/0
            a = 1f;
            b = 0.5f;
        } else {
            final float th = (float) Math.sqrt(th2);
            a = (float) (Math.sin(th) / th);
            b = (float) ((1.0 - Math.cos(th)) / th2);
        }
        final float c = 1f - b * th2;                     // cosθ
        final float xx = wx * wx, yy = wy * wy, zz = wz * wz;
        final float xy = wx * wy, xz = wx * wz, yz = wy * wz;

        out[0] = c + b * xx;
        out[1] = -a * wz + b * xy;
        out[2] = a * wy + b * xz;
        out[3] = a * wz + b * xy;
        out[4] = c + b * yy;
        out[5] = -a * wx + b * yz;
        out[6] = -a * wy + b * xz;
        out[7] = a * wx + b * yz;
        out[8] = c + b * zz;
    }

    /** Gram-Schmidt：行 0 归一 → 行 1 去掉行 0 分量后归一 → 行 2 = 行 0 × 行 1。 */
    static void orthonormalize(float[] R) {
        float n = (float) Math.sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2]);
        if (n < 1e-8f) { setIdentity(R); return; }
        final float k0 = 1f / n;
        R[0] *= k0; R[1] *= k0; R[2] *= k0;

        float d = R[0] * R[3] + R[1] * R[4] + R[2] * R[5];
        R[3] -= d * R[0]; R[4] -= d * R[1]; R[5] -= d * R[2];
        n = (float) Math.sqrt(R[3] * R[3] + R[4] * R[4] + R[5] * R[5]);
        if (n < 1e-8f) { setIdentity(R); return; }
        final float k1 = 1f / n;
        R[3] *= k1; R[4] *= k1; R[5] *= k1;

        // 行 2 用叉积重建，顺带保证 det=+1（不会被数值噪声翻成镜像）
        final float x0 = R[1] * R[5] - R[2] * R[4];
        final float x1 = R[2] * R[3] - R[0] * R[5];
        final float x2 = R[0] * R[4] - R[1] * R[3];
        n = (float) Math.sqrt(x0 * x0 + x1 * x1 + x2 * x2);
        if (n < 1e-8f) { setIdentity(R); return; }
        final float k2 = 1f / n;
        R[6] = x0 * k2; R[7] = x1 * k2; R[8] = x2 * k2;
    }

    /**
     * 只替换 4×4 的旋转块：{@code R_new = R_prev · P}，平移与末行原样保留。
     * 复合后再正交化一次（P 是几百次累乘出来的，误差会随帧数往里渗）。
     */
    /**
     * 🔴 **陀螺轴映射（设备系 → 相机系）**，v0.11.8 用纯旋转标定段实测出来：
     * <pre>
     *   相机 pitch(ωx) = +gx · 0.88      相机 yaw(ωy) = −gy · 0.94      相机 roll(ωz) = −gz（未验证）
     * </pre>
     * （R² 0.95 / 0.72；标定用的 f 是修正后的 341 px，见 {@code Cam.cropAspect}。）
     *
     * <p>为什么以前"陀螺不可用"：标定时用的 f 错了 1.45 倍，于是量级差 1.45 倍、方向也对不上。
     * **f 修对之后陀螺是准的** —— 这条结论推翻之前"陀螺方向不可信"的说法。
     *
     * <p>roll 这一轴图像位移测不出来（滚转不产生全局位移），暂按 −gz；
     * 真正的约束来自**重力方向**（{@code TYPE_ACCELEROMETER}），它能锁住 roll/pitch 的绝对值。
     */
    @Deprecated
    static void gyroToCamera(float[] w) {
        final float gx = w[0], gy = w[1], gz = w[2];
        w[0] = GX_TO_PITCH * gx;
        w[1] = GY_TO_YAW * gy;
        w[2] = -gz;
    }

    /** 标定系数（纯旋转段最小二乘，见上）。 */
    static final float GX_TO_PITCH = 0.88f;
    static final float GY_TO_YAW = -0.94f;

    static void applyRotation(float[] T, float[] P, float[] scratch) {
        final float r00 = T[0], r01 = T[1], r02 = T[2];
        final float r10 = T[4], r11 = T[5], r12 = T[6];
        final float r20 = T[8], r21 = T[9], r22 = T[10];

        scratch[0] = r00 * P[0] + r01 * P[3] + r02 * P[6];
        scratch[1] = r00 * P[1] + r01 * P[4] + r02 * P[7];
        scratch[2] = r00 * P[2] + r01 * P[5] + r02 * P[8];
        scratch[3] = r10 * P[0] + r11 * P[3] + r12 * P[6];
        scratch[4] = r10 * P[1] + r11 * P[4] + r12 * P[7];
        scratch[5] = r10 * P[2] + r11 * P[5] + r12 * P[8];
        scratch[6] = r20 * P[0] + r21 * P[3] + r22 * P[6];
        scratch[7] = r20 * P[1] + r21 * P[4] + r22 * P[7];
        scratch[8] = r20 * P[2] + r21 * P[5] + r22 * P[8];

        orthonormalize(scratch);

        T[0] = scratch[0]; T[1] = scratch[1]; T[2] = scratch[2];
        T[4] = scratch[3]; T[5] = scratch[4]; T[6] = scratch[5];
        T[8] = scratch[6]; T[9] = scratch[7]; T[10] = scratch[8];
    }

    /**
     * 3×3 的转角（度）。用 atan2(veesin, cos) 而不是 acos，小角度下不发散
     * （acos 在 1 附近会把 1e-7 的噪声放大成几度）。
     */
    static float angleDeg(float[] R) {
        final float sx = R[7] - R[5];      // R32 − R23
        final float sy = R[2] - R[6];      // R13 − R31
        final float sz = R[3] - R[1];      // R21 − R12
        final float s = 0.5f * (float) Math.sqrt(sx * sx + sy * sy + sz * sz);
        final float c = 0.5f * (R[0] + R[4] + R[8] - 1f);
        return (float) (Math.atan2(s, c) * 180.0 / Math.PI);
    }

    static void setIdentity(float[] R) {
        R[0] = 1f; R[1] = 0f; R[2] = 0f;
        R[3] = 0f; R[4] = 1f; R[5] = 0f;
        R[6] = 0f; R[7] = 0f; R[8] = 1f;
    }
}
