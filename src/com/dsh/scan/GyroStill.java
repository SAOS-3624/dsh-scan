package com.dsh.scan;

/**
 * 陀螺的**静止判据 + 零偏估计**（纯 Java，无安卓依赖，离线工具与 App 共用同一份实现）。
 *
 * <h3>为什么要把它从 {@link Imu} 里拆出来</h3>
 * 这段逻辑只在 {@code Imu.onGyro} 里，而 {@code Imu} 依赖 {@code android.hardware.*}，
 * **离线重跑（{@code tools/replay/Refilter}）根本碰不到它**。于是"判据到底吃掉了多少转动"
 * 只能在真机上猜 —— 这正是这次要消灭的：{@code Refilter --gyrobias 1} 与 App 跑的是同一段代码，
 * 量出来的数字可以直接搬。
 *
 * <h3>被修的病（v0.11.9 的现场数字）</h3>
 * <pre>
 *   扫描时陀螺 |ω| 中位 0.052 rad/s；CALIB_QUIET = 0.05 ⇒ 48% 的样本被判"静止"
 *   ⇒ 零偏的滑动均值跟着真实转动跑（v9 实测收敛到 (−4.8, +6.2, −2.8) mrad/s）
 *   ⇒ 再去死区 0.02 ⇒ 喂给 ICP 的增量被砍掉一截。
 * </pre>
 * 判"静止"的正确含义是<b>"相机没动"</b>，不是"角速度小"：慢速扫动时 |ω| 也小，
 * 但那是<b>真实的运动</b>，把它当零偏吃掉就等于把运动交给了 ICP 去瞎猜。
 *
 * <h3>三个判据（都在这里，逐条独立可开关）</h3>
 * <ol>
 *   <li>{@link #TIGHT}：{@code CALIB_QUIET} 0.05→0.02、{@code DEADBAND} 0.02→0.01。</li>
 *   <li>{@link #ACCEL_STILL}：静止改为用**含重力的加速度计**判 ——
 *       {@code |a|≈g} <b>且</b>重力方向稳定 <b>且</b> |ω| 小。
 *       老代码用的是 {@code TYPE_LINEAR_ACCELERATION}（已去重力）的模长 &lt; 0.8，
 *       而那一路实测基本是噪声（用户原话），起不到判别作用。</li>
 *   <li>零偏只在"真静止"时才慢速跟随（{@link #BIAS_GAIN}），标定窗口用同样宽松的门限。</li>
 * </ol>
 *
 * <h3>⚠️ 含重力判据能做什么、不能做什么（v9 实测，别指望它更多）</h3>
 * <pre>
 *   |a| 中位 9.83，p5~p95 = 9.74~9.93  ⇒ 模长判据在 v9 上一次都没拒绝；
 *   重力方向逐样本变化中位 0.72°        ⇒ 方向判据只在"猛抖"时才拒绝。
 *   绕竖轴（yaw）转动时重力方向在机体系里**根本不变** ⇒ 重力对 yaw 不可观测。
 * </pre>
 * 所以它是**保险**（防止手抖/磕碰时把运动学成零偏），不是"慢速扫动"的解药；
 * 解药是 {@link #TIGHT} 那条门限。yaw 的零偏只能靠"真的静置一段"来标。
 *
 * <h3>坐标映射只有一个来源</h3>
 * {@link #DEV_TO_CAM} 就是 {@code Imu.DEVICE_TO_CAM}（x 同、y 同、z 反），{@code Imu.step}
 * 与离线工具都用这里的 {@link #camSign(int)} —— 免得"两处各写一遍，改一处漏一处"
 * （v0.11.8 的双重映射事故就是这么来的）。
 */
final class GyroStill {

    // ═══════════════════════ ① 开关（默认关，量出有效再改默认）═══════════════════════

    /**
     * 收紧门限。{@code false} = v0.11.9 的现场行为（0.05 / 0.02），{@code true} = 0.02 / 0.01。
     *
     * <p>为什么默认还是 {@code false}：v9 上它把"死区吃掉的样本"从 8.9% 降到 1.1%、
     * 把零偏从 (−4.8,+6.2,−2.8) mrad/s 压回 0，但**没有把 ICP 修好**（corrMm 226 → 见交接文档），
     * 单变量证据不足以改默认值。要改就改这一行（或 `-Ddsh.gyroTight=1`）。
     */
    static boolean TIGHT = Boolean.getBoolean("dsh.gyroTight");

    /** 用含重力加速度计判静止。{@code false} = 老行为（线性加速度模长 < {@link #STILL_LIN}）。 */
    static boolean ACCEL_STILL = Boolean.getBoolean("dsh.gyroAcc");

    // ═══════════════════════ ② 常量 ═══════════════════════

    /** 标定/"安静"门限（rad/s）。宽的那档是 v0.11.9 现场值，紧的那档是这次的修正。 */
    static final float CALIB_QUIET_WIDE = 0.05f, CALIB_QUIET_TIGHT = 0.02f;
    /** 死区（rad/s）：去完零偏后小于它就不积分。 */
    static final float DEADBAND_WIDE = 0.02f, DEADBAND_TIGHT = 0.01f;
    /** 老判据：线性加速度（已去重力）模长门限，m/s²。给得宽是有意的（手持抖动本身 0.3~0.6）。 */
    static final float STILL_LIN = 0.8f;
    /** 新判据：|a| 与 g 的容差，m/s²（手持时真实的线性加速度可到 1~2）。 */
    static final float ACC_MAG_TOL = 1.5f;
    /** 新判据：归一化重力方向与上一 ACC 样本的夹角上限（cos 值）。1.5° ≈ 只挡"猛抖"。 */
    static final float ACC_DIR_COS = (float) Math.cos(Math.toRadians(1.5));
    /** 参考重力，m/s²。 */
    static final float G_REF = 9.81f;
    /** 标定最少样本数（50 Hz 下 0.3 s）。 */
    static final int CALIB_MIN_N = 15;
    /** 静止时零偏的慢速跟随增益（1/4096 ⇒ 50 Hz 下时间常数 ≈ 82 s）。 */
    static final float BIAS_GAIN = 1f / 4096f;
    /** 单步 dt 上限（秒）。 */
    static final float DT_MAX = 0.1f;

    /** 设备系 → 相机系（= {@code Imu.DEVICE_TO_CAM}，见 {@link Imu} 类注释的推导）。 */
    static final float[] DEV_TO_CAM = {+1f, +1f, -1f};
    /** det(S)：S 是镜面（−1）时角速度这个轴向量要多乘一次。 */
    static final float DET = +1f * +1f * -1f;   // = det(DEV_TO_CAM)，必须与上一行同时改

    /** 相机系第 i 轴的符号系数：{@code DET · DEV_TO_CAM[i]} ⇒ (−1, −1, +1)。 */
    static float camSign(int i) {
        return DET * DEV_TO_CAM[i];
    }

    // ═══════════════════════ ③ 状态 ═══════════════════════

    /** 零偏估计（rad/s，**设备系**原始读数下的偏置）。 */
    final float[] bias = new float[3];
    boolean calibrated;

    private final float[] calSum = new float[3];
    private int calN;
    private long stillSinceNs, startNs, tPrevNs;

    /** 含重力加速度计的原始读数（设备系）与它的单位向量平滑值。 */
    private final float[] grav = new float[3];
    private final float[] gunit = new float[3];
    private boolean gravOk, gunitOk;
    /** 最近一次 ACC 判据的结果（给诊断）。 */
    private boolean accQuiet = true;
    /** 老判据用的线性加速度模长（NaN = 没有这一路）。 */
    private float linMag = Float.NaN;

    // ── 诊断 ──
    /** 收到的陀螺样本数 / 真正参与积分的样本数 / 被死区吃掉 / 被 ACC 判据拒绝。 */
    long nTotal, nIntegrated, nDeadband, nAccReject;
    /** 累计积分时长（秒）。 */
    float integratedSec;

    // ═══════════════════════ ④ 生命周期 ═══════════════════════

    void reset() {
        bias[0] = bias[1] = bias[2] = 0f;      // 注意：Imu.start 有意**不清** bias（见 Imu.start）
        calibrated = false;
        calSum[0] = calSum[1] = calSum[2] = 0f; calN = 0;
        stillSinceNs = 0; startNs = 0; tPrevNs = 0;
        gravOk = false; gunitOk = false; accQuiet = true; linMag = Float.NaN;
        nTotal = nIntegrated = nDeadband = nAccReject = 0;
        integratedSec = 0f;
    }

    /** 只重开时间基准与标定窗口，**保留** bias（对应 {@code Imu.start} 的"bias 不清零"）。 */
    void restart() {
        calSum[0] = calSum[1] = calSum[2] = 0f; calN = 0;
        stillSinceNs = 0; startNs = 0; tPrevNs = 0;
        calibrated = false;
        nTotal = nIntegrated = nDeadband = nAccReject = 0;
        integratedSec = 0f;
    }

    /** 只清时间基准（{@code Imu.stop} 用）：暂停期间的转动不属于"上一帧到这一帧"。 */
    void resetTimeBase() {
        tPrevNs = 0;
    }

    // ═══════════════════════ ⑤ 传感器输入 ═══════════════════════

    /** 含重力的加速度（{@code TYPE_ACCELEROMETER}，m/s²）。由传感器回调调用。 */
    void onGravity(float ax, float ay, float az) {
        grav[0] = ax; grav[1] = ay; grav[2] = az;
        gravOk = !(Float.isNaN(ax) || Float.isNaN(ay) || Float.isNaN(az));
        if (!gravOk) return;
        final float n = (float) Math.sqrt(ax * ax + ay * ay + az * az);
        if (!(n > 1e-3f)) { gravOk = false; return; }
        final float ux = ax / n, uy = ay / n, uz = az / n;
        if (!gunitOk) {
            gunit[0] = ux; gunit[1] = uy; gunit[2] = uz; gunitOk = true;
        } else {
            // 与上一 ACC 样本比对方向（判"稳不稳"），再慢速跟随（0.97 的窗 ≈ 0.66 s @50 Hz）
            final float dot = gunit[0] * ux + gunit[1] * uy + gunit[2] * uz;
            accQuiet = dot > ACC_DIR_COS;
            float sx = 0.97f * gunit[0] + 0.03f * ux;
            float sy = 0.97f * gunit[1] + 0.03f * uy;
            float sz = 0.97f * gunit[2] + 0.03f * uz;
            final float sn = (float) Math.sqrt(sx * sx + sy * sy + sz * sz);
            if (sn > 1e-3f) { gunit[0] = sx / sn; gunit[1] = sy / sn; gunit[2] = sz / sn; }
        }
    }

    /** 线性加速度（已去重力）的模长；NaN = 这一路不可用。 */
    void onLinear(float mag) {
        linMag = mag;
    }

    // ═══════════════════════ ⑥ 核心：一个陀螺样本 ═══════════════════════

    /**
     * 处理一个陀螺样本：判静 → 标定/跟随零偏 → 去零偏 → 死区。
     *
     * @param ns 传感器时间戳（ns）
     * @param rx,ry,rz 设备系原始角速度（rad/s）
     * @param out4 输出 {@code {dt, wx, wy, wz}}，**设备系、已去零偏**（长度 ≥ 4）
     * @return 1 = 这一样本该参与积分（调用方负责 {@code R ← R·exp(camSign·w·dt)}）；0 = 跳过
     */
    int step(long ns, float rx, float ry, float rz, float[] out4) {
        nTotal++;
        if (tPrevNs == 0) {              // 第一个样本只定时间基准
            tPrevNs = ns;
            startNs = ns;
            return 0;
        }
        final float dt = (ns - tPrevNs) * 1e-9f;
        tPrevNs = ns;
        if (dt <= 0f || dt > DT_MAX) return 0;   // 时钟乱序 / 丢帧

        // ── ① 静止判据：|ω| 小 **且** 加速度说"没动" ──
        final boolean accSay;
        if (ACCEL_STILL) {
            final float amag = gravOk
                    ? (float) Math.sqrt(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2])
                    : Float.NaN;
            // |a| ≈ g  且  重力方向稳定（accQuiet 由 onGravity 维护）
            accSay = !gravOk || (Math.abs(amag - G_REF) < ACC_MAG_TOL && accQuiet);
            if (!accSay) nAccReject++;
        } else {
            // 老行为：线性加速度模长 < 0.8；没有这一路时只信陀螺
            accSay = Float.isNaN(linMag) || linMag < STILL_LIN;
        }
        final float cq = TIGHT ? CALIB_QUIET_TIGHT : CALIB_QUIET_WIDE;
        final boolean quiet = rx * rx + ry * ry + rz * rz < cq * cq && accSay;

        if (quiet) {
            if (stillSinceNs == 0) {             // 新的一段安静窗口：从头平均
                stillSinceNs = ns;
                calSum[0] = calSum[1] = calSum[2] = 0f;
                calN = 0;
            }
            calSum[0] += rx; calSum[1] += ry; calSum[2] += rz;
            calN++;
            // ── ② 标定：启动 1 秒内攒够样本，或连续安静 0.5 s，就用窗口均值当零偏 ──
            if (!calibrated && calN >= CALIB_MIN_N
                    && (ns - stillSinceNs >= 500000000L || ns - startNs >= 1000000000L)) {
                bias[0] = calSum[0] / calN;
                bias[1] = calSum[1] / calN;
                bias[2] = calSum[2] / calN;
                calibrated = true;
            }
            // 标定完成后，静止时让零偏慢慢跟着温度漂
            if (calibrated && ns - stillSinceNs >= 500000000L) {
                bias[0] += (rx - bias[0]) * BIAS_GAIN;
                bias[1] += (ry - bias[1]) * BIAS_GAIN;
                bias[2] += (rz - bias[2]) * BIAS_GAIN;
            }
        } else {
            stillSinceNs = 0;
        }

        // ── ③ 去零偏 + 死区（**设备系**做完，映射留给调用方，见 {@link #camSign}）──
        final float wx = rx - bias[0];
        final float wy = ry - bias[1];
        final float wz = rz - bias[2];
        final float db = TIGHT ? DEADBAND_TIGHT : DEADBAND_WIDE;
        if (wx * wx + wy * wy + wz * wz < db * db) { nDeadband++; return 0; }

        out4[0] = dt; out4[1] = wx; out4[2] = wy; out4[3] = wz;
        nIntegrated++;
        integratedSec += dt;
        return 1;
    }

    /** 被死区/判据吃掉的样本比例（0~1），给交接与日志用。 */
    float suppressedFrac() {
        return nTotal <= 0 ? 0f : (nTotal - nIntegrated) / (float) nTotal;
    }
}
