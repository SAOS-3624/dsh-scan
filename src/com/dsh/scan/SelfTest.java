package com.dsh.scan;

import java.io.FileOutputStream;
import java.io.IOException;
import java.util.Locale;

/**
 * SelfTest —— **在电脑上跑真机管线**的整段扫描仿真。
 *
 * <p>为什么需要它（这是整个方案的地基）：用户说"拼接歪歪扭扭"，但手上只有一台手机、
 * 而且不能每次都让人举着手机扫。合成台架（`Bench.java`）是"单帧/单关节"的测试，
 * 从来没有把**整条链路**（尺度锚定 → 帧到图 → 闸门 → 融合 → 提取）连起来跑过。
 * 于是"台架全绿、真机还是歪"这个局面反复出现。
 *
 * <p>这里做的关键一件事：**直接 new 一个 `Stitch` 来驱动**，和手机上跑的是同一份代码
 * （`Stitch` 已经去掉了 `android.os.SystemClock`）。仿真只负责"喂什么"：
 * 场景 → 真值轨迹 → 单目深度（带每帧尺度抖动 + σ∝Z² 噪声）→ IMU（带**延迟** /零偏/噪声）
 * → `stitch.push(inv, ..., priorHint)`。
 *
 * <h3>仿真里必须有的传感器缺陷（用户点名要考虑的）</h3>
 * <ul>
 *   <li><b>陀螺延迟 L</b>：先验旋转用的是 {@code R(t-L)}，不是 {@code R(t)}。
 *       这是"转角总有偏差"的第一嫌疑；L 越大偏得越多，而且是**系统性**的。</li>
 *   <li><b>零偏 + 随机游走 + 白噪声</b>：静止时慢慢漂 → 整面倾斜。</li>
 *   <li><b>加速度计</b>：只喂"判静止"，带线性加速度噪声（手持时 0.3~0.6 m/s²）。</li>
 *   <li><b>每帧深度尺度抖动 ε</b>：同一个面每帧被放到稍微不同的深度 —— "波浪面"的头号嫌疑。</li>
 * </ul>
 *
 * <h3>指标怎么对着症状说话</h3>
 * <pre>
 *   平面度（RMS/倾角/厚度）  ←→ "歪、波浪"
 *   ATE（位置/角度）         ←→ "越走越歪"
 *   存活率                   ←→ "一动就把原来清楚的数据变乱"
 *   两张 PPM（俯视/侧视）    ←→ 肉眼确认"歪在哪、什么时候开始的"
 * </pre>
 *
 * <p>用法：
 * <pre>
 *   java -cp out com.dsh.scan.SelfTest                 # 默认档（L=60ms, ε=1.5%）
 *   java -cp out com.dsh.scan.SelfTest --sweep         # 扫 L 与 ε 的消融表
 *   java -cp out com.dsh.scan.SelfTest --delay 0 --eps 0 --no-imu --truth
 * </pre>
 * `--truth` = 用真值位姿当先验（这是"天花板"：任何改动都不可能比它更好）。
 */
public final class SelfTest {

    // ─────────────────────────── 相机 / 深度 ───────────────────────────

    static final int N = 320;                       // 深度分辨率（和 App 一致）
    static final float F = 0.8f * N;                // Cam.focalRatio() = 0.8
    static final float CX = (N - 1) * 0.5f;
    static final float CY = CX;
    static final float TARGET_Z = 2.5f;             // CloudView.TARGET_Z（App 里定首帧尺度用的）

    /** 帧间隔（秒）。真机 v0.6.3 实测 3.8 帧/秒 ⇒ 0.263 s，这里取 0.25 s。 */
    static final double DT_FRAME = 0.25;
    /** 轨迹总时长（秒）。60 帧 × 0.25 = 15 s。 */
    static int FRAMES = 60;

    // ─────────────────────────── 传感器缺陷参数 ───────────────────────────

    /** 陀螺**延迟**（毫秒）：先验用的旋转是 R(t − L)。 */
    static float imuDelayMs = 60f;
    /** 每帧深度尺度抖动 σ（%）：一个面每帧被放到 (1±ε) 倍深度上。 */
    static float epsPct = 1.5f;
    /** 手抖幅度倍数（1.0 = 轻握；2.0 = 走动着拿）。 */
    static float shake = 1.0f;
    /** 陀螺零偏（deg/s，三轴，机身系常数部分）。 */
    static float gyroBiasDegPerSec = 0.15f;
    /** 陀螺白噪声（deg/s/√Hz）。 */
    static float gyroNoise = 0.05f;
    /** 陀螺零偏随机游走（deg/s/√s）。 */
    static float gyroWalk = 0.01f;

    /** 用真值位姿当先验（天花板）。 */
    static boolean truthPose = false;
    /** 完全不喂 IMU（等价于"只用上一帧位姿"）。 */
    static boolean noImu = false;
    /** 关掉 Tracker 的退化投影（A/B 用）。 */
    static boolean noDegen = false;
    /** 逐帧打印（诊断漂移从哪一帧开始）。 */
    static boolean trace = false;
    /**
     * **拿着不动**模式：整段扫描相机位姿不变（只手抖），用来复现用户说的
     * 「我就算拿着不动，它也会把原来还不错的数据覆盖掉」。
     * 开着的时候 `runScan` 会把真值位姿钉在 t=0，并在第 10/30/N 帧各量一次平面度。
     */
    static boolean still = false;
    /**
     * **来回扫同一块板**模式：先向一侧扫过去（板在画面里），再扫回来。
     * 用来复现用户说的「一开始是直的，往回再扫一遍，中间歪了一点，像断了」。
     * 判据是 {@link #fitHalves}：把同一面按位置劈成两半，各自拟合，看**接缝处的错位**和**两半的夹角**。
     */
    static boolean rescan = false;
    /**
     * **绕相机外 R 米的竖直轴转**（`--pivot <R>`），默认 0 = 关（= 现有行为，逐位不变）。
     *
     * <p>为什么必须有这个场景：现有合成轨迹（{@link #poseAt}）是"绕相机中心转 + 单独平移"，
     * 而用户真机上的动作是**绕身体（或手肘）转手机** —— 在相机看来旋转和平移是**耦合**的：
     * 每转 4° 就必然伴随 R·4° 的平移（R = 手机到身体轴的距离）。耦合恰好是现有场景绕过去的东西。
     *
     * <p>实现：把基准位姿（{@link #poseAt}(0)）整体绕"过轴心 P 的竖直轴"转 ψ，其中
     * {@code P = 相机位置 + R·(−前向)}（轴心在相机**背后**，所以相机始终朝向轴心的相反侧）。
     * 于是位移与转角严格满足 {@code |Δt| = 2R·sin(ψ/2) ≈ R·|Δψ|} —— 耦合系数就是 R 本身，
     * 这是"造出来的耦合对不对"的直接验收量。
     */
    static float pivot = 0f;
    /** `--pivot` 下每帧绕轴心转多少度（真机实测约 4°/帧）。 */
    static float pivotDegPerFrame = 4f;
    /** `--pivot` 下摆到多少度折返（房间只有三面墙，摆幅太大镜头会扫到没有结构的空域）。 */
    static float pivotAmpDeg = 40f;
    /**
     * `--pivot-smooth`：ψ 改用**正弦**（一个完整往返铺满整段），峰值转角仍是
     * {@link #pivotDegPerFrame}°/帧。
     *
     * <p>为什么两种都要：三角波在折返点速度**瞬间反向**，这是人做不到的极端；
     * 它能把"折返处直接咬不住"这个现象放大到看得见（诊断用）。正弦更像真人——
     * 但它在折返点附近每帧转角趋近 0，于是"每帧 4°"的耦合只在半个行程里成立。
     * 两个都给，才能说清"到底是被耦合弄死的，还是被急折返弄死的"。
     */
    static boolean pivotSmooth = false;
    /** `--kv`：额外打印 `KV key=value`，给 `tools/regress.sh` 解析（不影响任何数字）。 */
    static boolean kvMode = false;

    /** 提取时要求的最小权重（用来看"鬼点"是不是低权重的单次观测）。 */
    static int extractMinW = 1;
    /**
     * `--emitRec <目录>`：把这一段扫描**按真机录制的格式**写出来
     * （inv.u16 / frames.csv / meta.txt），用来验证 `tools/replay` 那条链路 ——
     * 没有这个就没法在"手机扣在桌上画面全黑"的情况下自测重放器。
     */
    static String emitRecDir;
    static boolean alwaysCoarse = false;

    /**
     * **结构化偏差幅度**（%，每帧随机、空间上成片）。
     *
     * <p>为什么必须建它：我原来只有"白噪声 + 每帧一个整体 ε"，两者都**是零均值的**，
     * 加权平均能消掉，于是仿真里"拿着不动看 60 帧"几乎不劣化（4.3→5.3 mm）——
     * 而用户实测是"越对着越糊"。真实的单目网络误差是**成片**的（一片墙整体偏前/偏后、
     * 边缘附近系统性偏差），且**每帧不同**；这种误差平均不掉，只会把面糊厚。
     * 加进来之后仿真才有资格评价"防糊"的改动。
     */
    static float biasPct = 0f;

    /**
     * 深度噪声倍数：0 = 完全无噪声。
     * 用来把「ICP 欠跟踪」和「深度噪声」两个原因**分开**（这是本轮最关键的诊断开关）。
     */
    static float noiseScale = 1.0f;

    static long seed = 20261212L;

    // ─────────────────────────── 场景 ───────────────────────────

    /** 地面 y=-1.2、后墙 z=3.0、左墙 x=-1.5、箱子、柱子。返回前向深度 t。 */
    static float hit(float ox, float oy, float oz, float dx, float dy, float dz) {
        float best = Float.POSITIVE_INFINITY;
        if (dy < -1e-6f) {
            float t = (-1.2f - oy) / dy;
            if (t > 0.2f && t < best) best = t;
        }
        if (dz > 1e-6f) {
            float t = (3.0f - oz) / dz;
            if (t > 0.2f && t < best) best = t;
        }
        if (dx < -1e-6f) {
            float t = (-1.5f - ox) / dx;
            if (t > 0.2f && t < best) best = t;
        }
        float t = boxHit(ox, oy, oz, dx, dy, dz);
        if (t > 0.2f && t < best) best = t;
        t = pillarHit(ox, oy, oz, dx, dy, dz);
        if (t > 0.2f && t < best) best = t;
        return best == Float.POSITIVE_INFINITY ? 0f : best;
    }

    static float boxHit(float ox, float oy, float oz, float dx, float dy, float dz) {
        float lo = 0f, hi = Float.POSITIVE_INFINITY;
        float[] o = {ox, oy, oz}, d = {dx, dy, dz};
        float[] mn = {-0.55f, -1.2f, 1.35f}, mx = {0.65f, -0.25f, 2.05f};
        for (int k = 0; k < 3; k++) {
            if (Math.abs(d[k]) < 1e-9f) {
                if (o[k] < mn[k] || o[k] > mx[k]) return 0f;
                continue;
            }
            float t1 = (mn[k] - o[k]) / d[k], t2 = (mx[k] - o[k]) / d[k];
            if (t1 > t2) { float tmp = t1; t1 = t2; t2 = tmp; }
            if (t1 > lo) lo = t1;
            if (t2 < hi) hi = t2;
            if (lo > hi) return 0f;
        }
        return lo > 0.2f ? lo : 0f;
    }

    /** 竖直圆柱：中心 (1.0, ·, 2.3)、半径 0.30、y ∈ [-1.2, 0.15]。 */
    static float pillarHit(float ox, float oy, float oz, float dx, float dy, float dz) {
        final float cx = 1.0f, cz = 2.3f, r = 0.30f;
        final float fx = ox - cx, fz = oz - cz;
        final float a = dx * dx + dz * dz;
        if (a < 1e-9f) return 0f;
        final float b = 2f * (fx * dx + fz * dz);
        final float c = fx * fx + fz * fz - r * r;
        final float disc = b * b - 4f * a * c;
        if (disc < 0f) return 0f;
        final float sq = (float) Math.sqrt(disc);
        float t = (-b - sq) / (2f * a);
        if (t < 0.2f) t = (-b + sq) / (2f * a);
        if (t < 0.2f) return 0f;
        final float y = oy + dy * t;
        if (y < -1.2f || y > 0.15f) return 0f;
        return t;
    }

    // ─────────────────────────── 真值轨迹 ───────────────────────────

    /**
     * 世界←相机（4×4 行优先）。手持扫房间：慢速横移 + 缓慢转体 + 手抖。
     *
     * <p>手抖刻意做成**多个正弦叠加**（0.8~3.2 Hz），而不是随机噪声：
     * 真实手抖是准周期的，而且它和"帧率"互动会产生拍频 —— 那是"歪歪扭扭"最典型的样子。
     */
    /** still 模式下真值位姿恒为 t=0（只保留深度噪声/尺度抖动，完全不动）。 */
    static float[] truePoseAt(double t) {
        if (still) return poseAt(0.0);
        if (rescan) return poseRescan(t);
        if (pivot > 0f) return posePivot(t);
        return poseAt(t);
    }

    /**
     * **绕身体转**：把基准位姿（= 原点位姿 <b>poseAt(0)</b>）整体绕一根**竖直轴**转 ψ(t)。
     *
     * <p>轴心 {@code P = C₀ + R·(−f₀)}（C₀ = 基准相机位置，f₀ = 基准前向），即轴心在相机背后 R 米。
     * 转 ψ 之后：
     * <ul>
     *   <li>位置 {@code C = P + RotY(ψ)·(C₀ − P)} ⇒ 在半径 R 的水平圆弧上走，
     *       {@code |Δt| = 2R·sin(Δψ/2)}；</li>
     *   <li>朝向 {@code R = RotY(ψ)·R₀} ⇒ 相机依然朝向轴心的**相反侧**（用户就是举着手机往外看）。</li>
     * </ul>
     * 所以"转 4°"和"移 R·4°"是同一个自由度的两面 —— 这正是真机上"旋转+平移耦合"的成因。
     *
     * <p>ψ 用**三角波**（每帧恒转 {@link #pivotDegPerFrame}°，摆到 ±{@link #pivotAmpDeg} 折返），
     * 而不是正弦：正弦在折返点附近每帧转角趋近 0，会把"每帧 4°"这个关键量变成一串变速数字，
     * 也不像人来回扫。叠加一个 0.15° 的抖动（{@link #shake} 可放大）当作手抖：
     * 沿圆弧的抖动只改 ψ，所以耦合系数仍然严格 = R。
     *
     * <p>🔴 {@code pivot == 0} 时**不进入本函数**（见 {@link #truePoseAt}），保证现有五道门逐位不变。
     */
    static float[] posePivot(double t) {
        final float[] B = poseAt(0.0);                       // 基准位姿：起点与旧场景完全一致
        // 前向 = 旋转矩阵第三列；轴心在相机背后
        final float fx = B[2], fy = B[6], fz = B[10];
        final double px = B[3] - pivot * fx;
        final double py = B[7] - pivot * fy;
        final double pz = B[11] - pivot * fz;

        // 三角波：u = 帧序号（延迟采样时是小数，仍然连续）
        final double u = t / DT_FRAME;
        final double amp = pivotAmpDeg, d = pivotDegPerFrame;
        double psi;
        if (pivotSmooth) {
            // 正弦：**幅值就是 amp**，周期按"峰值斜率 = d°/帧"反解 ⇒ T = amp·2π·DT/d
            final double period = amp * 2 * Math.PI * DT_FRAME / Math.max(1e-6, d);
            psi = amp * Math.sin(2 * Math.PI * t / period);
        } else {
            final double phase = u * d;
            final double per = 4.0 * amp;                    // 一个完整往返 = 4·amp 度
            double m = phase + amp;
            m -= per * Math.floor(m / per);                  // 折进 [0, 4·amp)
            psi = m < 2 * amp ? m - amp : 3 * amp - m;
        }
        // 手抖（沿圆弧，1.6 mm 量级）：只改 ψ，不改耦合系数
        psi += 0.15 * shake * Math.sin(2 * Math.PI * 2.3 * t + 0.4);
        if (Math.abs(psi) < 1e-12) return B.clone();         // ψ=0 时**逐位**返回基准位姿

        final double r = Math.toRadians(psi), c = Math.cos(r), s = Math.sin(r);
        float[] T = B.clone();
        // 朝向：R' = RotY(ψ)·R
        for (int j = 0; j < 3; j++) {
            final float r0 = B[j], r2 = B[8 + j];
            T[j] = (float) (c * r0 + s * r2);
            T[8 + j] = (float) (-s * r0 + c * r2);
        }
        // 位置：C' = P + RotY(ψ)·(C₀ − P)
        final double dx = B[3] - px, dy = B[7] - py, dz = B[11] - pz;
        T[3] = (float) (px + c * dx + s * dz);
        T[7] = (float) (py + dy);
        T[11] = (float) (pz - s * dx + c * dz);
        return T;
    }

    /**
     * 来回扫：`u = t/T` 在 [0,1] 里，前半程 yaw 从 −22° 匀速转到 +22°，后半程转回来。
     * 位置几乎不动（用户描述的是"转镜头"，不是走动），所以两趟看到的是**同一个面**。
     */
    static float[] poseRescan(double u) {
        final double tri = u < 0.5 ? (u * 2) : (2 - u * 2);      // 0→1→0
        final double yaw = -22 + 44 * tri;
        final double s = shake;
        double x = 0.15 + 0.010 * s * Math.sin(2 * Math.PI * 1.9 * u * 6);
        double y = 0.18 + 0.010 * s * Math.sin(2 * Math.PI * 2.4 * u * 6 + 0.7);
        double z = -0.55 + 0.008 * s * Math.sin(2 * Math.PI * 3.0 * u * 6);
        double pitch = -6 + 2.5 * Math.sin(2 * Math.PI * 0.9 * u)
                + 0.20 * s * Math.sin(2 * Math.PI * 2.2 * u * 6 + 0.3);
        double roll = 0.18 * s * Math.sin(2 * Math.PI * 1.7 * u * 6 + 2.1);
        return pose((float) yaw, (float) pitch, (float) roll, (float) x, (float) y, (float) z);
    }

    static float[] poseAt(double t) {
        final double s = shake;
        double x = 0.45 * Math.cos(2 * Math.PI * 0.055 * t) + 0.010 * s * Math.sin(2 * Math.PI * 1.9 * t);
        double y = 0.18 + 0.012 * s * Math.sin(2 * Math.PI * 2.6 * t + 0.7);
        double z = -0.30 + 0.18 * Math.sin(2 * Math.PI * 0.042 * t) + 0.008 * s * Math.sin(2 * Math.PI * 3.1 * t);
        double yaw = 16 * Math.sin(2 * Math.PI * 0.05 * t)
                + 0.32 * s * Math.sin(2 * Math.PI * 1.3 * t)
                + 0.16 * s * Math.sin(2 * Math.PI * 3.2 * t + 1.1);
        double pitch = -8 + 4 * Math.sin(2 * Math.PI * 0.07 * t)
                + 0.22 * s * Math.sin(2 * Math.PI * 2.2 * t + 0.3);
        double roll = 0.20 * s * Math.sin(2 * Math.PI * 1.7 * t + 2.1);
        return pose((float) yaw, (float) pitch, (float) roll, (float) x, (float) y, (float) z);
    }

    // ─────────────────────────── 数学小工具 ───────────────────────────

    static float[] pose(float yawDeg, float pitchDeg, float rollDeg, float tx, float ty, float tz) {
        double y = Math.toRadians(yawDeg), p = Math.toRadians(pitchDeg), r = Math.toRadians(rollDeg);
        double cy = Math.cos(y), sy = Math.sin(y);
        double cp = Math.cos(p), sp = Math.sin(p);
        double cr = Math.cos(r), sr = Math.sin(r);
        // Ry(yaw)·Rx(pitch)·Rz(roll)
        double[][] A = {{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};
        double[][] B = {{1, 0, 0}, {0, cp, -sp}, {0, sp, cp}};
        double[][] C = {{cr, -sr, 0}, {sr, cr, 0}, {0, 0, 1}};
        double[][] M = new double[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double sum = 0;
                for (int k = 0; k < 3; k++) {
                    for (int l = 0; l < 3; l++) sum += A[i][l] * B[l][k] * C[k][j];
                }
                M[i][j] = sum;
            }
        }
        float[] T = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) T[i * 4 + j] = (float) M[i][j];
        T[3] = tx; T[7] = ty; T[11] = tz;
        return T;
    }

    static float[] mul(float[] A, float[] B) {
        float[] C = new float[16];
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 4; c++) {
                float s = 0;
                for (int k = 0; k < 3; k++) s += A[r * 4 + k] * B[k * 4 + c];
                if (c == 3) s += A[r * 4 + 3];
                C[r * 4 + c] = s;
            }
        }
        C[15] = 1f;
        return C;
    }

    static float[] transpose3(float[] T) {
        float[] R = new float[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[i * 3 + j] = T[j * 4 + i];
        return R;
    }

    /** 3×3 行优先：R^T·R2（把"世界←相机"的旋转相对量取出来）。 */
    static float[] relRot(float[] Ta, float[] Tb) {
        float[] out = new float[9];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float s = 0;
                for (int k = 0; k < 3; k++) s += Ta[k * 4 + i] * Tb[k * 4 + j];
                out[i * 3 + j] = s;
            }
        }
        return out;
    }

    /** 3×3 → 旋转向量（rad），用 atan2 形式避免小角度发散。 */
    static void rotVec(float[] R, float[] out3) {
        float sx = R[7] - R[5], sy = R[2] - R[6], sz = R[3] - R[1];
        float s = 0.5f * (float) Math.sqrt(sx * sx + sy * sy + sz * sz);
        float c = 0.5f * (R[0] + R[4] + R[8] - 1f);
        float th = (float) Math.atan2(s, c);
        float k = s > 1e-9f ? th / (2f * s) : 0f;
        out3[0] = sx * k; out3[1] = sy * k; out3[2] = sz * k;
    }

    /** Rodrigues：旋转向量（rad）→ 3×3。 */
    static float[] expSo3(float wx, float wy, float wz) {
        float th2 = wx * wx + wy * wy + wz * wz;
        float a, b;
        if (th2 < 1e-12f) { a = 1f; b = 0.5f; }
        else {
            float th = (float) Math.sqrt(th2);
            a = (float) (Math.sin(th) / th);
            b = (float) ((1 - Math.cos(th)) / th2);
        }
        float c = 1 - b * th2;
        return new float[]{
                c + b * wx * wx, -a * wz + b * wx * wy, a * wy + b * wx * wz,
                a * wz + b * wx * wy, c + b * wy * wy, -a * wx + b * wy * wz,
                -a * wy + b * wx * wz, a * wx + b * wy * wz, c + b * wz * wz};
    }

    static double dpos(float[] A, float[] B) {
        double dx = A[3] - B[3], dy = A[7] - B[7], dz = A[11] - B[11];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }

    static double drot(float[] A, float[] B) {
        double tr = 0;
        for (int i = 0; i < 3; i++) for (int k = 0; k < 3; k++) tr += A[i * 4 + k] * B[i * 4 + k];
        return Math.toDegrees(Math.acos(Math.max(-1, Math.min(1, (tr - 1) * 0.5))));
    }

    // ─────────────────────────── 随机源（固定种子，可复现） ───────────────────────────

    static long rndState = seed;

    static float u01() {
        rndState = rndState * 6364136223846793005L + 1442695040888963407L;
        return ((rndState >>> 11) & ((1L << 53) - 1)) / (float) (1L << 53);
    }

    /** 标准正态（Box–Muller）。 */
    static float gauss() {
        float u1 = Math.max(1e-7f, u01()), u2 = u01();
        return (float) (Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
    }

    // ─────────────────────────── 一帧深度 ───────────────────────────

    /**
     * 渲染一帧，返回 `inv`（单目逆深度，近=大；0=无效）与 `rgb`。
     *
     * <p>三个刻意加进去的缺陷：
     * <ol>
     *   <li><b>每帧尺度抖动 ε</b>：整帧乘 (1+ε)。网络每帧独立归一化就会这样；</li>
     *   <li><b>σ(Z)=0.0025·Z²</b>：单目深度的噪声随距离平方涨（真机 rms 20~35 mm 就是它）；</li>
     *   <li><b>轮廓无效</b>：和邻居差 > 0.08Z+0.12 的像素置 0（真实网络在边缘也没有值）。</li>
     * </ol>
     */
    static float[] renderInv(float[] T, int[] rgbOut) {
        final float[] inv = new float[N * N];
        final float eps = (float) (gauss() * epsPct / 100.0);
        // 每帧一张**平滑**偏差场（低频正弦 × 3，相位随机）：成片、每帧不同、平均不掉
        final float bA = biasPct / 100f;
        final double p1 = u01() * 6.283, p2 = u01() * 6.283, p3 = u01() * 6.283;
        final double f1 = 0.6 + u01(), f2 = 0.6 + u01(), f3 = 1.2 + u01();
        final float ox = T[3], oy = T[7], oz = T[11];
        for (int v = 0; v < N; v++) {
            final float vv = (CY - v) / F;
            final int row = v * N;
            for (int u = 0; u < N; u++) {
                final float uu = (u - CX) / F;
                final float dx = T[0] * uu + T[1] * vv + T[2];
                final float dy = T[4] * uu + T[5] * vv + T[6];
                final float dz = T[8] * uu + T[9] * vv + T[10];
                final float t = hit(ox, oy, oz, dx, dy, dz);
                if (t <= 0.05f) continue;
                final float sigma = 0.0025f * t * t * noiseScale;
                float z = t * (1f + eps) + sigma * gauss();
                if (bA > 0f) {
                    final double bx = Math.sin(2 * Math.PI * f1 * (u / (double) N) + p1);
                    final double by = Math.sin(2 * Math.PI * f2 * (v / (double) N) + p2);
                    final double bz = Math.sin(2 * Math.PI * f3 * (u / (double) N + v / (double) N) + p3);
                    z *= (1f + bA * (float) (0.6 * bx * by + 0.4 * bz));
                }
                z = Math.max(0.3f, z);
                inv[row + u] = 1f / z;
                if (rgbOut != null) {
                    // 纹理：按世界位置的抖动哈希上色（给将来的光度 ICP 用，也能看出"同一个面"）
                    final float wx = ox + dx * z, wy = oy + dy * z, wz = oz + dz * z;
                    int h = (int) (Math.floor(wx * 6) * 73856093L) ^ (int) (Math.floor(wy * 6) * 19349663L)
                            ^ (int) (Math.floor(wz * 6) * 83492791L);
                    h = (h ^ (h >>> 13)) * 0x5bd1e995;
                    rgbOut[row + u] = 0xff000000 | (h & 0x00ffffff);
                }
            }
        }
        // 轮廓置无效（真实网络在深度跳变处给不出好值）
        for (int v = 0; v < N; v++) {
            for (int u = 0; u < N; u++) {
                final int i = v * N + u;
                final float z = inv[i] > 0 ? 1f / inv[i] : 0f;
                if (z <= 0) continue;
                final float th = 0.08f * z + 0.12f;
                boolean bad = false;
                if (u > 0) { float q = inv[i - 1]; if (q > 0 && Math.abs(1f / q - z) > th) bad = true; }
                if (!bad && u + 1 < N) { float q = inv[i + 1]; if (q > 0 && Math.abs(1f / q - z) > th) bad = true; }
                if (!bad && v > 0) { float q = inv[i - N]; if (q > 0 && Math.abs(1f / q - z) > th) bad = true; }
                if (!bad && v + 1 < N) { float q = inv[i + N]; if (q > 0 && Math.abs(1f / q - z) > th) bad = true; }
                if (bad) inv[i] = 0f;
            }
        }
        return inv;
    }

    // ─────────────────────────── 指标 ───────────────────────────

    /** 平面拟合结果：RMS（米）、倾角（度）、点数。 */
    static final class Fit {
        float rms, tiltDeg; int n;
        /** 拟合出的平面参数（axis=0 时 z = ka·x + kb·y + kc；其余轴按键位对应换位）。 */
        float ka, kb, kc;
        public String toString() {
            return String.format(Locale.US, "RMS %5.1f mm / 倾角 %4.2f° / %,d 点", rms * 1000, tiltDeg, n);
        }
    }

    /** 平面 z = a·x + b·y + c 的最小二乘（y 或 x 当自变量时调用方自己换轴）。 */
    static Fit fitPlane(float[][] pts, int n, int axis) {
        // axis: 0→拟合 z(x,y)  1→拟合 y(x,z)  2→拟合 x(y,z)
        double s11 = 0, s12 = 0, s22 = 0, s1 = 0, s2 = 0, sy = 0, s1y = 0, s2y = 0, syy = 0;
        int m = 0;
        for (int i = 0; i < n; i++) {
            float p0 = pts[i][0], p1 = pts[i][1], p2 = pts[i][2];
            double a, b, d;
            if (axis == 0) { a = p0; b = p1; d = p2; }        // 拟合 z
            else if (axis == 1) { a = p0; b = p2; d = p1; }   // 拟合 y
            else { a = p1; b = p2; d = p0; }                  // 拟合 x
            s11 += a * a; s12 += a * b; s22 += b * b;
            s1 += a; s2 += b; sy += d;
            s1y += a * d; s2y += b * d; syy += d * d;
            m++;
        }
        if (m < 20) { Fit f = new Fit(); f.n = m; return f; }
        // 解 3×3：[s11 s12 s1; s12 s22 s2; s1 s2 m] · [ka kb kc] = [s1y s2y sy]
        double det = s11 * (s22 * m - s2 * s2) - s12 * (s12 * m - s2 * s1) + s1 * (s12 * s2 - s22 * s1);
        if (Math.abs(det) < 1e-12) { Fit f = new Fit(); f.n = m; return f; }
        double ka = (s1y * (s22 * m - s2 * s2) - s12 * (s2y * m - s2 * sy) + s1 * (s2y * s2 - s22 * sy)) / det;
        double kb = (s11 * (s2y * m - s2 * sy) - s1y * (s12 * m - s2 * s1) + s1 * (s12 * sy - s2y * s1)) / det;
        double kc = (s11 * (s22 * sy - s2y * s2) - s12 * (s12 * sy - s2y * s1) + s1y * (s12 * s2 - s22 * s1)) / det;
        double se = 0, cnt = 0;
        for (int i = 0; i < n; i++) {
            float p0 = pts[i][0], p1 = pts[i][1], p2 = pts[i][2];
            double a, b, d;
            if (axis == 0) { a = p0; b = p1; d = p2; }
            else if (axis == 1) { a = p0; b = p2; d = p1; }
            else { a = p1; b = p2; d = p0; }
            double e = d - (ka * a + kb * b + kc);
            se += e * e; cnt++;
        }
        Fit f = new Fit();
        f.n = m;
        f.ka = (float) ka; f.kb = (float) kb; f.kc = (float) kc;
        f.rms = (float) Math.sqrt(se / cnt);
        f.tiltDeg = (float) Math.toDegrees(Math.atan(Math.hypot(ka, kb)));
        return f;
    }

    static float sceneDist(float px, float py, float pz) {
        float d = Math.abs(py + 1.2f);
        d = Math.min(d, Math.abs(pz - 3.0f));
        d = Math.min(d, Math.abs(px + 1.5f));
        float bx = Math.max(0f, Math.max(-0.55f - px, px - 0.65f));
        float by = Math.max(0f, Math.max(-1.2f - py, py - -0.25f));
        float bz = Math.max(0f, Math.max(1.35f - pz, pz - 2.05f));
        d = Math.min(d, (float) Math.sqrt(bx * bx + by * by + bz * bz));
        float rr = (float) Math.sqrt((px - 1.0f) * (px - 1.0f) + (pz - 2.3f) * (pz - 2.3f));
        float pyy = Math.max(0f, Math.max(-1.2f - py, py - 0.15f));
        d = Math.min(d, (float) Math.sqrt((rr - 0.30f) * (rr - 0.30f) + pyy * pyy));
        return d;
    }

    // ─────────────────────────── 一次完整扫描 ───────────────────────────

    static final class Result {
        Fit floor, backWall, leftWall;
        double atePos50, atePos90, ateRot50, ateRot90;
        /** 分轴位置误差 p50（cm，尺度归一后）——**平移不可辨识**时要看是哪一根轴在漂。 */
        double ateX50, ateY50, ateZ50;
        /** 路径长度比（真值 ÷ 估计）：即"尺度差几倍"，也就是单目那个任意的尺度自由度。 */
        float scaleK, pathLen;
        int frames, alivePct;
        double msPerFrame;
    }

    /** 第 10 帧 / 第 30 帧的平面度（still 模式用来观察"继续融合会不会把好数据刷坏"）。 */
    static Fit fitAt10, fitAt30;
    /** 来回扫模式下的接缝结论（见 {@link #fitHalves}）。 */
    static Seam lastSeam;
    /** `--pivot` 场景的伴随指标（见 {@link #collectPivotMotion} / {@link #collectPivotDiag}）。 */
    static PivotStat lastPivot;

    /**
     * `--pivot` 的**伴随指标**：一边验证"耦合真的造出来了"，一边量"这一路平移到底能不能解"。
     *
     * <ul>
     *   <li><b>耦合</b>：逐帧真值 {@code |Δt|}（cm）与 {@code |Δθ|}（°）。
     *       绕轴心转时 {@code |Δt| = 2R sin(Δθ/2)}，所以"系数 = |Δt|/Δθ(rad)"必须 ≈ R。
     *       这是仿真**自证**：要是系数不等于 R，说明轨迹写错了，"4°+5cm"根本没造出来。</li>
     *   <li><b>可辨识性</b>：直接读 Tracker 的 6×6 信息矩阵谱 ——
     *       {@code λmin/λmax}（越小越不可辨识）、{@code condNumber}、{@code weakDof} 的比例，
     *       以及**最弱方向是哪一个自由度**（同事在真机上量到的是"纯 t_x"，
     *       合成台架如果能复现同一件事，才有资格用来评价 A 路的改动）。</li>
     * </ul>
     */
    static final class PivotStat {
        int n;
        final java.util.ArrayList<Double> dtCm = new java.util.ArrayList<>();
        final java.util.ArrayList<Double> dthDeg = new java.util.ArrayList<>();
        final java.util.ArrayList<Double> lamRat = new java.util.ArrayList<>();
        final java.util.ArrayList<Double> cond = new java.util.ArrayList<>();
        int weakFrames, diagFrames;
        final java.util.TreeMap<String, Integer> weakAxis = new java.util.TreeMap<>();
        double dtMed, dtMin, dtMax, dthMed, dthMin, dthMax, coefMed;
        double lamMed, condMed;
        int weakPct;
        String axisMode = "—";

        public String toString() {
            return String.format(Locale.US,
                    "耦合 真值 |Δt| %4.2f cm（%.2f~%.2f） |Δθ| %4.2f°（%.2f~%.2f） 系数 %.3f m（轴心 R=%.2f）%n"
                            + "  可辨识 λmin/λmax 中位 %.2e | cond 中位 %.0f | weakDof>0 占 %d%% | 最弱方向 %s",
                    dtMed, dtMin, dtMax, dthMed, dthMin, dthMax, coefMed, pivot, lamMed, condMed, weakPct, axisMode);
        }
    }

    static double med(java.util.ArrayList<Double> a) {
        if (a.isEmpty()) return 0;
        java.util.ArrayList<Double> c = new java.util.ArrayList<>(a);
        java.util.Collections.sort(c);
        return c.get(c.size() / 2);
    }

    /** 每帧真值的运动量：|Δt| 与 |Δθ|（耦合验证用）。 */
    static void collectPivotMotion(float[] prev, float[] cur, double t) {
        if (lastPivot == null) lastPivot = new PivotStat();
        if (prev == null) return;
        final double dt = dpos(prev, cur) * 100.0, dth = drot(prev, cur);
        lastPivot.dtCm.add(dt);
        lastPivot.dthDeg.add(dth);
        if (dth > 1e-6) lastPivot.coefMed = dt / 100.0 / Math.toRadians(dth);   // 留给中位数覆盖
    }

    /**
     * 读 Tracker 本帧的 6×6 谱（**只读**，不参与任何计算，也不会动随机数）。
     *
     * <p>{@code eig[0]} 是 λmin、{@code eig[5]} 是 λmax；{@code evec[0]} 是最弱方向，
     * 分量 3..5 是 (t_x, t_y, t_z)。只统计"确实收敛了"的帧（λmax>0 且 inlier 过门限），
     * 失败帧的谱没有意义，混进来会把中位数拉歪。
     */
    static void collectPivotDiag(Stitch st) {
        if (lastPivot == null) lastPivot = new PivotStat();
        if (!(st.tracker.eig[5] > 0.0) || st.tracker.inlier < 0.2f) return;
        final double lr = st.tracker.eig[0] / st.tracker.eig[5];
        lastPivot.lamRat.add(lr);
        lastPivot.cond.add((double) st.tracker.condNumber);
        lastPivot.diagFrames++;
        if (st.tracker.weakDof > 0) lastPivot.weakFrames++;
        final double[] v = st.tracker.evec[0];
        final double tt = v[3] * v[3] + v[4] * v[4] + v[5] * v[5];
        String a;
        if (tt >= 0.5) {
            final double ax = Math.abs(v[3]), ay = Math.abs(v[4]), az = Math.abs(v[5]);
            a = ax >= ay && ax >= az ? "t_x" : (ay >= az ? "t_y" : "t_z");
        } else {
            final double ax = Math.abs(v[0]), ay = Math.abs(v[1]), az = Math.abs(v[2]);
            a = ax >= ay && ax >= az ? "ω_x" : (ay >= az ? "ω_y" : "ω_z");
        }
        lastPivot.weakAxis.put(a, lastPivot.weakAxis.containsKey(a) ? lastPivot.weakAxis.get(a) + 1 : 1);
    }

    /** 把每帧指标收成一行结论（在 runScan 末尾调用，此时所有帧都跑完了）。 */
    static void finishPivot() {
        PivotStat p = lastPivot;
        if (p == null) return;
        p.n = p.dtCm.size();
        p.dtMed = med(p.dtCm); p.dtMin = min(p.dtCm); p.dtMax = max(p.dtCm);
        p.dthMed = med(p.dthDeg); p.dthMin = min(p.dthDeg); p.dthMax = max(p.dthDeg);
        // 系数取 |Δt|/|Δθ(rad)| 的中位数（逐帧算，避免用两头的极值）
        java.util.ArrayList<Double> coef = new java.util.ArrayList<>();
        for (int i = 0; i < p.n; i++) {
            final double th = Math.toRadians(p.dthDeg.get(i));
            if (th > 1e-9) coef.add(p.dtCm.get(i) / 100.0 / th);
        }
        p.coefMed = med(coef);
        p.lamMed = med(p.lamRat);
        p.condMed = med(p.cond);
        p.weakPct = p.diagFrames > 0 ? (int) Math.round(100.0 * p.weakFrames / p.diagFrames) : 0;
        int best = 0;
        for (java.util.Map.Entry<String, Integer> e : p.weakAxis.entrySet()) {
            if (e.getValue() > best) { best = e.getValue(); p.axisMode = e.getKey(); }
        }
        if (p.diagFrames > 0 && best > 0) {
            p.axisMode = String.format(Locale.US, "%s（%d/%d 帧）", p.axisMode, best, p.diagFrames);
        }
    }

    static double min(java.util.ArrayList<Double> a) {
        double m = Double.MAX_VALUE;
        for (double v : a) m = Math.min(m, v);
        return a.isEmpty() ? 0 : m;
    }

    static double max(java.util.ArrayList<Double> a) {
        double m = -Double.MAX_VALUE;
        for (double v : a) m = Math.max(m, v);
        return a.isEmpty() ? 0 : m;
    }

    /** 把点云从"估计坐标系"转进真值世界系（只转不平移，和 ATE 用的是同一个对齐）。 */
    static void alignToTruth(Cloud c, float[] T0) {
        for (int i = 0; i < c.n; i++) {
            final float x = c.x[i], y = c.y[i], z = c.z[i];
            c.x[i] = T0[0] * x + T0[1] * y + T0[2] * z;
            c.y[i] = T0[4] * x + T0[5] * y + T0[6] * z;
            c.z[i] = T0[8] * x + T0[9] * y + T0[10] * z;
            final float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            c.nx[i] = T0[0] * nx + T0[1] * ny + T0[2] * nz;
            c.ny[i] = T0[4] * nx + T0[5] * ny + T0[6] * nz;
            c.nz[i] = T0[8] * nx + T0[9] * ny + T0[10] * nz;
        }
    }

    static Result runScan() {
        rndState = seed;
        lastPivot = null;
        final Stitch st = new Stitch(N);
        st.tracker.projectWeakDof = !noDegen;
        st.tracker.alwaysCoarse = alwaysCoarse;
        final float[] inv0 = renderInv(poseAt(0), null);
        // 首帧尺度：和 App 一样，用"中位深度 = TARGET_Z"定标
        float[] tmp = new float[inv0.length];
        int c = 0;
        for (float v : inv0) if (v > 0) { tmp[c++] = v; }
        java.util.Arrays.sort(tmp, 0, c);
        final float p50inv = c > 0 ? tmp[c / 2] : 0.5f;
        float sInit = 1f / (TARGET_Z * p50inv);
        // 诊断用：-Ddsh.forceS=1.0 跳过首帧几何定标、直接用给定 s，量"绝对尺度"的敏感性。
        final String fs = System.getProperty("dsh.forceS");
        if (fs != null) { sInit = Float.parseFloat(fs); Stitch.groundScale = false; }
        st.start(sInit);

        final int[] rgb = new int[N * N];
        final float[] T0truth = truePoseAt(0);            // 首帧真值：单目地图的原点就是它，比较必须相对它
        // 🔴 求逆矩阵必须**连平移一起**：T0⁻¹ = [Rᵀ | −Rᵀ·t0]。
        // 第一版只写了 Rᵀ、忘了平移那一列，于是"相对首帧"的真值仍带着 |t0|≈57 cm 的常数偏置，
        // 让 ATE p50 永远降不到 57 cm 以下（把三个代理和我自己都误导了一轮）。
        final float[] T0inv = new float[16];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) T0inv[i * 4 + j] = T0truth[j * 4 + i];
        for (int i = 0; i < 3; i++) {
            T0inv[i * 4 + 3] = -(T0inv[i * 4] * T0truth[3] + T0inv[i * 4 + 1] * T0truth[7]
                    + T0inv[i * 4 + 2] * T0truth[11]);
        }
        T0inv[12] = 0f; T0inv[13] = 0f; T0inv[14] = 0f; T0inv[15] = 1f;
        final float[] estPos = new float[FRAMES * 3];
        final float[] estRot = new float[FRAMES];
        final float[] truthPos = new float[FRAMES * 3];

        // 陀螺状态（机身系）
        double bx = 0, by = 0, bz = 0;      // 零偏（deg/s）
        float[] imuPrevPose = truePoseAt(-imuDelayMs / 1000.0);
        float[] prevEst = st.prior;
        long t0 = System.nanoTime();
        int alive0 = 0;
        float[][] earlyPts = null;
        float[] prevTtrue = null;

        for (int k = 0; k < FRAMES; k++) {
            final double t = k * DT_FRAME;
            final float[] Ttrue = truePoseAt(t);
            // 真值位置换成"首帧相机系"（和估计轨迹同一个原点，不然 57 cm 的常数偏移会吃掉所有信号）
            final float[] Tr = mul(T0inv, Ttrue);
            truthPos[k * 3] = Tr[3]; truthPos[k * 3 + 1] = Tr[7]; truthPos[k * 3 + 2] = Tr[11];

            // ── 先验：真值 / 无 IMU / 仿真 IMU（带延迟与零偏）──
            float[] hint;
            if (truthPose) {
                hint = Ttrue.clone();
            } else if (noImu) {
                hint = st.prior.clone();
            } else {
                final double L = imuDelayMs / 1000.0;
                final float[] Tlag = truePoseAt(t - L);
                // 延迟后的机体系增量 = R(t_prev−L)⁻¹ · R(t−L)
                float[] dR = relRot(imuPrevPose, Tlag);
                imuPrevPose = Tlag;
                float[] w = new float[3];
                rotVec(dR, w);
                // 零偏 + 白噪声 + 随机游走（dt 取帧间隔）
                final double dt = DT_FRAME;
                bx += gyroWalk * gauss() * Math.sqrt(dt);
                by += gyroWalk * gauss() * Math.sqrt(dt);
                bz += gyroWalk * gauss() * Math.sqrt(dt);
                final double r2d = Math.PI / 180.0;
                w[0] += (float) ((bx * r2d) * dt + gyroNoise * Math.sqrt(dt) * gauss() * r2d);
                w[1] += (float) ((by * r2d) * dt + gyroNoise * Math.sqrt(dt) * gauss() * r2d);
                w[2] += (float) ((bz * r2d) * dt + gyroNoise * Math.sqrt(dt) * gauss() * r2d);
                float[] dRm = expSo3(w[0], w[1], w[2]);
                // 右乘到上一帧位姿：R_new = R_prev · dR（和 Imu.applyTo 完全同构）
                hint = st.prior.clone();
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        float s = 0;
                        for (int q = 0; q < 3; q++) s += st.prior[i * 4 + q] * dRm[q * 3 + j];
                        hint[i * 4 + j] = s;
                    }
                }
            }

            final float[] inv = renderInv(Ttrue, rgb);
            st.push(inv, N, N, F, CX, CY, rgb, hint);
            if (emitRecDir != null) emitRecFrame(inv, st, hint, F, CX);
            // 伴随指标：**只读**（不碰随机数、不改位姿），所以 pivot=0 时五道门数字逐位不变。
            // 有意对所有场景都收：老场景的"每帧 |Δt| / |Δθ|"正是**对照数字** ——
            // 它能量化地说清"旧合成轨迹凭什么绕过了这个病根"。
            collectPivotMotion(prevTtrue, Ttrue, t);
            collectPivotDiag(st);
            prevTtrue = Ttrue;

            estPos[k * 3] = st.prior[3];
            estPos[k * 3 + 1] = st.prior[7];
            estPos[k * 3 + 2] = st.prior[11];
            estRot[k] = (float) drot(T0rel(st.prior), Tr);   // 同样相对首帧

            if (trace) {
                float dt = (float) dpos(st.prior, Ttrue);
                System.out.printf(Locale.US,
                        "  k=%2d 真(%.3f,%.3f) 估(%.3f,%.3f) 差%5.1fcm | 修正 %5.1fmm/%4.2f° inl%3.0f%% weak%d cond%5.0f s%.3f kf%.4f±%.4f W%d %s%n",
                        k, Ttrue[3], Ttrue[11], st.prior[3], st.prior[11], dt * 100,
                        st.corrMm(), st.corrDeg(), st.inlier() * 100, st.tracker.weakDof,
                        st.tracker.condNumber, st.lastS, st.lastScaleKf, st.lastScaleKfSpread,
                        st.lastFrameW, st.lastTag);
            }
            if (still && (k == 9 || k == 29)) {
                Cloud mid = st.tsdf.extract(400000, extractMinW);
                alignToTruth(mid, T0truth);
                Fit f = fitSel(mid, 0);
                if (k == 9) fitAt10 = f; else fitAt30 = f;
            }
            if (k == 12) {
                Cloud cc = st.tsdf.extract(400000, extractMinW);
                alive0 = cc.n;
                earlyPts = new float[cc.n][];
                for (int i = 0; i < cc.n; i++) earlyPts[i] = new float[]{cc.x[i], cc.y[i], cc.z[i]};
            }
        }
        final double ms = (System.nanoTime() - t0) / 1e6 / FRAMES;

        // ── 指标 ──
        Result r = new Result();
        r.frames = FRAMES;
        r.msPerFrame = ms;
        Cloud fin = st.tsdf.extract(400000, extractMinW);
        /**
         * 🔴 拟合平面之前必须把点云**转进真值世界系**（只转不平移，就是 ATE 用的那个对齐）。
         *
         * <p>估计地图的原点是"首帧相机"，它的朝向 = 首帧真值位姿的朝向；而真值场景是
         * 以世界坐标定义的（地面在 y=−1.2）。不摆正的话，地面在估计系里天生就带着
         * **首帧俯仰角**（本例 −8°），于是"倾角 6.6°"其实是坐标系差异，不是建歪了 ——
         * 我差点把它当成新 bug 去追。
         */
        alignToTruth(fin, T0truth);
        if (rescan) {
            // 接缝指标：把后墙按 x 劈两半各自拟合，量"夹角 + 接缝错位"（见 fitHalves 注释）
            float sumX = 0, sumZ = 0;
            for (int i = 0; i < fin.n; i++) { sumX += fin.x[i]; sumZ += fin.z[i]; }
            lastSeam = fitHalves(fin, 1, 0, fin.n > 0 ? sumX / fin.n : 0f, fin.n > 0 ? sumZ / fin.n : 3f);
        }
        // 存活率用的早期点也要搬到同一个系里比，否则存活率会掉到 1%（踩过一次）
        if (earlyPts != null) {
            for (float[] p : earlyPts) {
                final float x = p[0], y = p[1], z = p[2];
                p[0] = T0truth[0] * x + T0truth[1] * y + T0truth[2] * z;
                p[1] = T0truth[4] * x + T0truth[5] * y + T0truth[6] * z;
                p[2] = T0truth[8] * x + T0truth[9] * y + T0truth[10] * z;
            }
        }
        r.floor = fitSel(fin, 0);
        r.backWall = fitSel(fin, 1);
        r.leftWall = fitSel(fin, 2);

        // 存活率：早期点还在最终地图 1 cm 内
        int alive = 0;
        if (earlyPts != null && earlyPts.length > 0) {
            java.util.HashMap<Long, Boolean> hash = new java.util.HashMap<>();
            for (int i = 0; i < fin.n; i++) hash.put(cellKey(fin.x[i], fin.y[i], fin.z[i]), Boolean.TRUE);
            for (float[] p : earlyPts) {
                boolean ok = false;
                for (int dx = -1; dx <= 1 && !ok; dx++) {
                    for (int dy = -1; dy <= 1 && !ok; dy++) {
                        for (int dz = -1; dz <= 1 && !ok; dz++) {
                            if (hash.containsKey(cellKey(p[0] + dx * 0.01f, p[1] + dy * 0.01f, p[2] + dz * 0.01f))) ok = true;
                        }
                    }
                }
                if (ok) alive++;
            }
            r.alivePct = (int) (100.0 * alive / earlyPts.length);
        }
        // ATE
        double[] pe = new double[FRAMES], re = new double[FRAMES];
        for (int k = 0; k < FRAMES; k++) {
            pe[k] = Math.sqrt(sq(estPos[k * 3] - truthPos[k * 3])
                    + sq(estPos[k * 3 + 1] - truthPos[k * 3 + 1])
                    + sq(estPos[k * 3 + 2] - truthPos[k * 3 + 2]));
            re[k] = estRot[k];
        }
        // 🔴 单目系统的 ATE 必须先对齐尺度：地图原点就是首帧相机，尺度由「中位深度=2.5 m」
        //    这个**任意**假设定下（实测 s≈1.27 ⇒ 整条轨迹被缩放 21%）。直接用米算 ATE，
        //    会把「尺度任意」误读成「轨迹错 21%」，然后去追一个永远追不到的量。
        //    这里按**路径长度比**把估计轨迹归一化到真值尺度，剩下的才是真正的形状误差。
        double estLen = 0, truthLen = 0;
        for (int k = 1; k < FRAMES; k++) {
            estLen += Math.sqrt(sq(estPos[k * 3] - estPos[(k - 1) * 3])
                    + sq(estPos[k * 3 + 1] - estPos[(k - 1) * 3 + 1])
                    + sq(estPos[k * 3 + 2] - estPos[(k - 1) * 3 + 2]));
            truthLen += Math.sqrt(sq(truthPos[k * 3] - truthPos[(k - 1) * 3])
                    + sq(truthPos[k * 3 + 1] - truthPos[(k - 1) * 3 + 1])
                    + sq(truthPos[k * 3 + 2] - truthPos[(k - 1) * 3 + 2]));
        }
        final double kScale = estLen > 1e-6 ? truthLen / estLen : 1.0;
        for (int k = 0; k < FRAMES; k++) {
            pe[k] = Math.sqrt(sq(estPos[k * 3] * kScale - truthPos[k * 3])
                    + sq(estPos[k * 3 + 1] * kScale - truthPos[k * 3 + 1])
                    + sq(estPos[k * 3 + 2] * kScale - truthPos[k * 3 + 2]));
        }
        r.scaleK = (float) kScale;
        r.pathLen = (float) truthLen;
        r.atePos50 = pct(pe, 0.5); r.atePos90 = pct(pe, 0.9);
        r.ateRot50 = pct(re, 0.5); r.ateRot90 = pct(re, 0.9);
        // 分轴：绕身体转时"最弱方向 = 纯 t_x"（真机实测），分轴误差能直接看出它漂了多少
        double[] ex = new double[FRAMES], ey = new double[FRAMES], ez = new double[FRAMES];
        for (int k = 0; k < FRAMES; k++) {
            ex[k] = Math.abs(estPos[k * 3] * kScale - truthPos[k * 3]) * 100;
            ey[k] = Math.abs(estPos[k * 3 + 1] * kScale - truthPos[k * 3 + 1]) * 100;
            ez[k] = Math.abs(estPos[k * 3 + 2] * kScale - truthPos[k * 3 + 2]) * 100;
        }
        r.ateX50 = pct(ex, 0.5); r.ateY50 = pct(ey, 0.5); r.ateZ50 = pct(ez, 0.5);
        finishPivot();
        // 诊断（只读）：逐帧 ATE 曲线，看"偏差是从哪一帧开始长起来的"。
        if (trace) {
            StringBuilder sb = new StringBuilder("  逐帧ATE(cm): ");
            for (int k = 0; k < FRAMES; k++) sb.append(String.format(Locale.US, "%d:%.1f ", k, pe[k] * 100));
            System.out.println(sb);
        }

        writePpm(fin, "sim-top.ppm", true);
        writePpm(fin, "sim-side.ppm", false);
        return r;
    }

    /** 估计位姿的"首帧相对量"：`T0est⁻¹ · T_est`。首帧估计恒为单位阵，所以直接返回入参。 */
    static float[] T0rel(float[] T) { return T; }

    static double sq(double v) { return v * v; }

    static long cellKey(float x, float y, float z) {
        long a = (long) Math.floor(x / 0.01), b = (long) Math.floor(y / 0.01), c = (long) Math.floor(z / 0.01);
        return (a & 0x1FFFFF) | ((b & 0x1FFFFF) << 21) | ((c & 0x1FFFFF) << 42);
    }

    static double pct(double[] v, double q) {
        double[] c = v.clone();
        java.util.Arrays.sort(c);
        int i = (int) Math.round(q * (c.length - 1));
        return c[Math.max(0, Math.min(c.length - 1, i))];
    }

    /** 按"离真值多远"挑点并拟合：0=地面、1=后墙、2=左墙。 */
    static Fit fitSel(Cloud c, int which) {
        /**
         * 🔴 **不许用绝对米数框选**：单目的尺度是任意的，地图可能整体缩放到 0.6 或 1.6 倍，
         * 用 `|y+1.2|<0.06` 这种窗口会在尺度一变时一个点都选不到（实测就是 0 点）。
         * 改成**尺度无关**的两步：先按**法向**分面（法向不受缩放影响），
         * 再在面内按"平面上偏移量的直方图"取最大那个簇（把箱顶、桌面这类同向平面排除掉）。
         */
        final int axis = which == 0 ? 1 : (which == 1 ? 0 : 2);
        int n0 = 0;
        float[][] cand = new float[c.n][];
        for (int i = 0; i < c.n; i++) {
            float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            nx /= nn; ny /= nn; nz /= nn;
            boolean ok;
            if (which == 0) ok = Math.abs(ny) > 0.90f;                 // 水平面（地面/桌/箱顶）
            else if (which == 1) ok = Math.abs(nz) > 0.90f && nz < 0f;  // 后墙（法向朝 −z，朝相机）
            else ok = Math.abs(nx) > 0.90f && nx > 0f;                  // 左墙（法向朝 +x，朝相机）
            if (ok) cand[n0++] = new float[]{c.x[i], c.y[i], c.z[i]};
        }
        if (n0 < 30) return emptyFit(n0);

        // 面内偏移量（沿该轴）直方图 → 最大簇的中心
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (int i = 0; i < n0; i++) {
            float d = cand[i][axis];
            if (d < lo) lo = d;
            if (d > hi) hi = d;
        }
        final int BIN = 40;
        final float w = (hi - lo) / BIN;
        if (!(w > 1e-6f)) return emptyFit(n0);
        int[] h = new int[BIN + 1];
        for (int i = 0; i < n0; i++) {
            int b = (int) ((cand[i][axis] - lo) / w);
            if (b < 0) b = 0;
            if (b > BIN) b = BIN;
            h[b]++;
        }
        int bestB = 0;
        for (int b = 1; b <= BIN; b++) if (h[b] > h[bestB]) bestB = b;
        final float ctr = lo + (bestB + 0.5f) * w;
        final float tol = Math.max(0.08f, w * 1.5f);     // 尺度无关：跟着直方图宽度走

        int n = 0;
        float[][] pts = new float[n0][];
        for (int i = 0; i < n0; i++) {
            if (Math.abs(cand[i][axis] - ctr) <= tol) pts[n++] = cand[i];
        }
        Fit f = fitPlane(pts, n, axis);
        /**
         * 拟合出来的平面如果**离该轴超过 20°**，说明这个簇根本不是那一面
         * （多半是墙角/箱体边缘把法向相近但位置不同的点混进来了）。
         * 这种情况下报 0 点（"—"），而不是报一个 346 mm / 43° 的假数字 ——
         * 假数字比没数字更糟：它会让人去修一个不存在的 bug。
         */
        if (f.n < 40 || f.tiltDeg > 12f || f.rms > 0.06f) return emptyFit(f.n);
        return f;
    }

    /** 接缝错位的结论。 */
    static final class Seam {
        Fit fit;
        int points, nL, nR;
        /** 沿面法向看，两半的**平均残差之差**（度）——粗估"折了一个角"。 */
        float angleDeg;
        /** 两半平均残差之差（毫米）= **接缝错位**，直板应当 < 3 mm。 */
        float stepMm;
        /** 残差 p90（毫米）= 这一面糊到什么程度。 */
        float p90Mm;
        public String toString() {
            return String.format(Locale.US,
                    "面 RMS %4.1f mm / 残差p90 %5.1f mm / 接缝错位 %5.1f mm (≈%.1f°) | %,d 点(左 %,d / 右 %,d)",
                    fit == null ? 0 : fit.rms * 1000, p90Mm, stepMm, angleDeg, points, nL, nR);
        }
    }

    /**
     * 把某一面**按位置劈成两半**分别拟合，量"接缝"。
     *
     * <p>为什么这个指标能对上用户的描述：他说「一开始是直的，往回扫一遍，**中间**歪了一点、
     * 像断了」。整面拟合只会给一个 RMS，把"中间错开"平均掉；劈两半之后，
     * 两半的**夹角**和接缝处的**高差**就是那个"断"的直接数字。
     *
     * @param which 0=地面 1=后墙 2=左墙
     * @param axis  沿哪根轴劈（0=x 1=z …）
     */
    /**
     * **同一面上的"两层表面"判据**（这才是"像断了"的直接数字）。
     *
     * <p>用户说：「一开始是直的，往回再扫一遍，中间歪了一点，就像这板子有点断了」。
     * "断了"在点云上就是：同一个面存在**两片错开的薄层** —— 早期那趟建的一片、
     * 回扫时另一片。整面拟合的 RMS 会把它平均掉，所以必须量**双峰**。
     *
     * <p>做法：先按法向取"朝 −z 的面"（后墙），做一次**鲁棒平面拟合**（迭代剔 3σ 外点），
     * 然后把点按位置劈成两半，各自算**平均残差**。两半均值之差 = 接缝错位（"断"的幅度），
     * 残差 p90 = 这一面的"糊"的程度。
     */
    static Seam fitHalves(Cloud c, int which, int splitAxis, float splitAt, float splitAt2) {
        final Seam sm = new Seam();
        java.util.ArrayList<float[]> all = new java.util.ArrayList<>();
        for (int i = 0; i < c.n; i++) {
            final float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            final float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            final boolean ok;
            if (which == 0) ok = Math.abs(ny / nn) > 0.92f;
            else if (which == 1) ok = nz / nn < -0.92f;
            else ok = nx / nn > 0.92f;
            if (!ok) continue;
            all.add(new float[]{c.x[i], c.y[i], c.z[i]});
        }
        if (all.size() < 120) { sm.fit = emptyFit(all.size()); sm.points = all.size(); return sm; }

        // 鲁棒平面拟合：先全体拟合，再剔 3σ 重拟合两轮
        final int axis = which == 0 ? 1 : (which == 1 ? 0 : 2);
        float[][] pts = all.toArray(new float[0][]);
        Fit f = fitPlane(pts, pts.length, axis);
        for (int it = 0; it < 2 && f.rms > 0f; it++) {
            final float lim = 3f * f.rms;
            java.util.ArrayList<float[]> keep = new java.util.ArrayList<>();
            for (float[] p : pts) {
                final float d = axisVal(p, which);
                final float pred = (axis == 0) ? (f.ka * p[0] + f.kb * p[1] + f.kc)
                        : (axis == 1) ? (f.ka * p[0] + f.kb * p[2] + f.kc)
                        : (f.ka * p[1] + f.kb * p[2] + f.kc);
                if (Math.abs(d - pred) <= lim) keep.add(p);
            }
            if (keep.size() < 120 || keep.size() == pts.length) break;
            pts = keep.toArray(new float[0][]);
            f = fitPlane(pts, pts.length, axis);
        }
        sm.fit = f;
        sm.points = pts.length;

        // 两半的平均残差（残差 = 点沿该轴与该平面的差）
        double sL = 0, sR = 0; int nL = 0, nR = 0;
        java.util.ArrayList<Float> resAll = new java.util.ArrayList<>();
        for (float[] p : pts) {
            final float pred = (axis == 0) ? (f.ka * p[0] + f.kb * p[1] + f.kc)
                    : (axis == 1) ? (f.ka * p[0] + f.kb * p[2] + f.kc)
                    : (f.ka * p[1] + f.kb * p[2] + f.kc);
            final float r = axisVal(p, which) - pred;
            resAll.add(r);
            final float key = splitAxis == 0 ? p[0] : p[2];
            if (key < splitAt) { sL += r; nL++; } else { sR += r; nR++; }
        }
        sm.angleDeg = nL > 0 && nR > 0
                ? (float) Math.toDegrees(Math.atan(Math.abs(sL / nL - sR / nR) * 2)) : 0f;
        sm.stepMm = nL > 0 && nR > 0 ? (float) Math.abs(sL / nL - sR / nR) * 1000f : 0f;
        float[] arr = new float[resAll.size()];
        for (int i = 0; i < arr.length; i++) arr[i] = resAll.get(i);
        java.util.Arrays.sort(arr);
        sm.p90Mm = arr.length > 0 ? Math.abs(arr[(int) (arr.length * 0.9)]) * 1000f : 0f;
        sm.nL = nL; sm.nR = nR;
        return sm;
    }

    /** 取"沿该面法向那个轴"的分量：0=地面取 y，1=后墙取 z，2=左墙取 x。 */
    static float axisVal(float[] p, int which) {
        return which == 0 ? p[1] : (which == 1 ? p[2] : p[0]);
    }

    static Fit emptyFit(int n) {
        Fit f = new Fit();
        f.n = n;
        return f;
    }

    /**
     * 出图：PPM（P6）。红 = 离真值远（5 mm 绿 → 100 mm 红），用来一眼看出"歪在哪"。
     * top=true 俯视（x 横、z 纵），否则侧视（x 横、y 纵）。
     */
    static void writePpm(Cloud c, String file, boolean top) {
        final int W = 640, H = 480;
        final byte[] px = new byte[W * H * 3];
        for (int i = 0; i < W * H; i++) { px[i * 3] = 18; px[i * 3 + 1] = 18; px[i * 3 + 2] = 22; }
        final float x0 = -1.7f, x1 = 1.4f;
        final float y0 = top ? 0.6f : -1.4f, y1 = top ? 3.2f : 0.6f;
        for (int i = 0; i < c.n; i++) {
            float a = c.x[i], b = top ? c.z[i] : c.y[i];
            int u = (int) ((a - x0) / (x1 - x0) * (W - 1));
            int v = (int) ((b - y0) / (y1 - y0) * (H - 1));
            if (u < 0 || u >= W || v < 0 || v >= H) continue;
            v = H - 1 - v;
            float e = sceneDist(c.x[i], c.y[i], c.z[i]);
            int r, g;
            if (e < 0.005f) { r = 60; g = 200; }
            else if (e > 0.100f) { r = 240; g = 40; }
            else {
                float f = (e - 0.005f) / 0.095f;
                r = (int) (60 + 180 * f); g = (int) (200 - 160 * f);
            }
            int o = (v * W + u) * 3;
            px[o] = (byte) r; px[o + 1] = (byte) g; px[o + 2] = 60;
        }
        try (FileOutputStream fo = new FileOutputStream(file)) {
            fo.write(("P6\n" + W + " " + H + "\n255\n").getBytes("US-ASCII"));
            fo.write(px);
        } catch (IOException e) {
            System.err.println("写图失败 " + file + ": " + e);
        }
    }


    /**
     * **天花板**：绕开估计器，直接用**真值位姿**融合同一批深度，量"平面度最好能到哪里"。
     *
     * <p>为什么要它：`--truth` 只是把真值当**旋转先验**喂给 `Stitch`，最终位姿仍然由 ICP 决定 ——
     * 所以它不是天花板（实测 ATE 仍有 16 cm）。真正的天花板必须把位姿估计这一步整个拿掉，
     * 只留"深度噪声 + 融合 + 提取"。**它不代表能达到，只代表不可能超过。**
     */
    static Result runCeiling() {
        rndState = seed;
        Tsdf tsdf = new Tsdf(0.05f, 0.10f, 4000);
        final int[] rgb = new int[N * N];
        for (int k = 0; k < FRAMES; k++) {
            double t = k * DT_FRAME;
            float[] T = rescan ? poseRescan(FRAMES > 1 ? k / (double) (FRAMES - 1) : 0.0)
                    : (pivot > 0f ? posePivot(t) : poseAt(t));
            float[] inv = renderInv(T, rgb);
            // inv = 1/Z ⇒ 直接反演回深度（不做尺度估计：天花板里尺度是真值 1）
            float[] depth = new float[inv.length];
            for (int i = 0; i < inv.length; i++) depth[i] = inv[i] > 0 ? 1f / inv[i] : 0f;
            tsdf.integrate(depth, N, N, F, CX, CY, T, 2, rgb, null);
        }
        Result r = new Result();
        r.frames = FRAMES;
        Cloud fin = tsdf.extract(400000, extractMinW);
        r.floor = fitSel(fin, 0);
        r.backWall = fitSel(fin, 1);
        r.leftWall = fitSel(fin, 2);
        lastCloudN = fin.n;
        lastZ = zHist(fin);
        return r;
    }

    static int lastCloudN;
    static String lastZ;

    /** z 的粗直方图（每 0.5 m 一格），用来看"墙到底有没有被建出来"。 */
    static String zHist(Cloud c) {
        int[] h = new int[24];
        for (int i = 0; i < c.n; i++) {
            int b = (int) (c.z[i] / 0.5f);
            if (b >= 0 && b < 24) h[b]++;
        }
        StringBuilder sb = new StringBuilder();
        for (int b = 0; b < 24; b++) if (h[b] > 0) sb.append(String.format(Locale.US, "%.1f:%d ", b * 0.5, h[b]));
        return sb.toString();
    }

    // ─────────────────────────── 入口 ───────────────────────────

    static void printOne(String tag, Result r) {
        System.out.printf(Locale.US,
                "%-14s 地面 %s | 左墙 %s | ATE %.1f/%.1f cm(尺度归一) 转 %.2f/%.2f° | 路径 %.0f cm k=%.3f | 存活 %d%% | %.0f ms/帧%n",
                tag, r.floor, r.leftWall,
                r.atePos50 * 100, r.atePos90 * 100, r.ateRot50, r.ateRot90,
                r.pathLen * 100, r.scaleK, r.alivePct, r.msPerFrame);
    }

    // ─────────────────────── 机器可读输出（给 regress.sh） ───────────────────────

    static void kv(String k, double v) {
        if (!kvMode) return;
        System.out.printf(Locale.US, "KV %s=%.6g%n", k, v);
    }

    static void kvs(String k, String v) {
        if (!kvMode) return;
        System.out.printf(Locale.US, "KV %s=%s%n", k, v);
    }

    /** 一档扫描的公共指标（`KV key=value`，给 `tools/regress.sh` 解析，见该脚本用法）。 */
    static void emitKv(String scene, Result r) {
        if (!kvMode) return;
        kvs("scene", scene);
        kv("frames", r.frames);
        kv("ate50", r.atePos50 * 100);
        kv("ate90", r.atePos90 * 100);
        kv("rot50", r.ateRot50);
        kv("rot90", r.ateRot90);
        kv("ax", r.ateX50);
        kv("ay", r.ateY50);
        kv("az", r.ateZ50);
        kv("floorRms", r.floor == null ? -1 : r.floor.rms * 1000);
        kv("floorN", r.floor == null ? 0 : r.floor.n);
        kv("backRms", r.backWall == null ? -1 : r.backWall.rms * 1000);
        kv("backN", r.backWall == null ? 0 : r.backWall.n);
        kv("leftRms", r.leftWall == null ? -1 : r.leftWall.rms * 1000);
        kv("leftN", r.leftWall == null ? 0 : r.leftWall.n);
        kv("alive", r.alivePct);
        kv("path", r.pathLen * 100);
        kv("k", r.scaleK);
        kv("msf", r.msPerFrame);
        if (lastPivot != null) {
            final PivotStat p = lastPivot;
            kv("pvtTcm", p.dtMed);
            kv("pvtTmin", p.dtMin);
            kv("pvtTmax", p.dtMax);
            kv("pvtDeg", p.dthMed);
            kv("pvtDegMin", p.dthMin);
            kv("pvtDegMax", p.dthMax);
            kv("pvtCoef", p.coefMed);
            kv("pvtLam", p.lamMed);
            kv("pvtCond", p.condMed);
            kv("pvtWeakPct", p.weakPct);
            kvs("pvtAxis", p.axisMode);
        }
    }

    /**
     * 给 App 用的入口：跑一档"真机同款参数"的仿真，返回一行结论（写文件 + 显示）。
     * 全程不需要人拿手机、不需要相机 —— 这就是"手机端一键自检"。
     */
    /** 「拿着不动」档的一行结论（给 App 的「自检」用）。 */
    static String stillReport() {
        still = true;
        try {
            Result r = runScan();
            return String.format(java.util.Locale.US,
                    "静止自检 ε=%.1f%% | 第10帧 %s | 末帧 %s | 存活 %d%%",
                    epsPct, fitAt10, r.floor, r.alivePct);
        } finally {
            still = false;
        }
    }

    /**
     * 按真机 {@code Recorder} 的格式写一帧（`inv` 用 uint16 量化、LF 换行、逗号分隔）。
     * 只用于自测重放链路，不进 App。
     */
    static void emitRecFrame(float[] inv, Stitch st, float[] hint, float f, float cx) {
        try {
            final java.io.File dir = new java.io.File(emitRecDir);
            dir.mkdirs();
            final java.io.File bin = new java.io.File(dir, "inv.u16");
            final boolean fresh = !bin.exists();
            java.io.FileOutputStream fo = new java.io.FileOutputStream(bin, true);
            java.nio.ByteBuffer bb = java.nio.ByteBuffer.allocate(N * N * 2)
                    .order(java.nio.ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < N * N; i++) {
                float v = inv[i];
                int u = v > 0f ? (int) (v * 20000f + 0.5f) : 0;
                if (u > 65535) u = 65535;
                bb.putShort((short) u);
            }
            fo.write(bb.array());
            fo.close();
            final java.io.File csv = new java.io.File(dir, "frames.csv");
            if (fresh) {
                java.io.FileOutputStream cf = new java.io.FileOutputStream(csv, false);
                cf.write(("k,tNs,f,hint[16],out[16],tag,inlier,corrMm,corrDeg,s,kf,stride,msPush\n").getBytes("UTF-8"));
                cf.close();
            }
            StringBuilder sb = new StringBuilder();
            sb.append(String.format(java.util.Locale.US, "%d,%d,%.3f,", recK,
                    System.nanoTime(), f));
            for (int i = 0; i < 16; i++) {
                if (i > 0) sb.append(' ');
                sb.append(String.format(java.util.Locale.US, "%.7g", hint == null ? 0f : hint[i]));
            }
            sb.append(',');
            for (int i = 0; i < 16; i++) {
                if (i > 0) sb.append(' ');
                sb.append(String.format(java.util.Locale.US, "%.7g", st.prior[i]));
            }
            sb.append(String.format(java.util.Locale.US, ",%s,%.3f,%.2f,%.3f,%.5f,%.4f,%d,0\n",
                    st.lastTag, st.tracker.inlier, st.tracker.lastCorrMm, st.tracker.lastCorrDeg,
                    st.lastS, st.lastScaleKf, st.tracker.strideNow()));
            java.io.FileOutputStream cf2 = new java.io.FileOutputStream(csv, true);
            cf2.write(sb.toString().getBytes("UTF-8"));
            cf2.close();
            if (recK == 0) {
                java.io.FileOutputStream mf = new java.io.FileOutputStream(new java.io.File(dir, "meta.txt"), false);
                mf.write(("w=" + N + "\nh=" + N + "\nf=" + f + "\ncx=" + cx + "\ncy=" + cx
                        + "\ninvScale=20000\ndevice=synthetic\napp=dsh-scan\n").getBytes("UTF-8"));
                mf.close();
            }
            recK++;
        } catch (Throwable ignore) {
        }
    }

    static int recK;

    static String selfTestReport() {
        final boolean savedTruth = truthPose, savedNoImu = noImu, savedNoDegen = noDegen;
        final float savedL = imuDelayMs, savedEps = epsPct;
        try {
            imuDelayMs = 60f; epsPct = 1.5f; truthPose = false; noImu = false; noDegen = false;
            Result r = runScan();
            return String.format(java.util.Locale.US,
                    "自检 L=60ms ε=1.5%% | 地面 %s | 左墙 %s | ATE %.1f/%.1f cm 转 %.2f/%.2f° | 存活 %d%%",
                    r.floor, r.leftWall, r.atePos50 * 100, r.atePos90 * 100, r.ateRot50, r.ateRot90, r.alivePct);
        } finally {
            truthPose = savedTruth; noImu = savedNoImu; noDegen = savedNoDegen;
            imuDelayMs = savedL; epsPct = savedEps;
        }
    }

    /** `--pivot` 的一行总账：先自证耦合，再报估计质量（顺序就是"先验场景、再看差距"）。 */
    static void printPivot(Result r) {
        System.out.printf(Locale.US,
                "── 绕身体转（轴心离相机 %.2f m，每帧 %.1f°，摆幅 ±%.0f°）──%n",
                pivot, pivotDegPerFrame, pivotAmpDeg);
        System.out.println("  " + (lastPivot == null ? "—" : lastPivot.toString()));
        System.out.printf(Locale.US,
                "  估计结果 地面 %s | 左墙 %s%n", r.floor, r.leftWall);
        System.out.printf(Locale.US,
                "            ATE %.1f/%.1f cm（分轴 p50 x %.1f / y %.1f / z %.1f cm）转 %.2f/%.2f° | 路径 %.0f cm k=%.3f | 存活 %d%%%n",
                r.atePos50 * 100, r.atePos90 * 100, r.ateX50, r.ateY50, r.ateZ50,
                r.ateRot50, r.ateRot90, r.pathLen * 100, r.scaleK, r.alivePct);
    }

    public static void main(String[] args) {
        boolean doSweep = false, doCeiling = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--delay": imuDelayMs = Float.parseFloat(args[++i]); break;
                case "--eps": epsPct = Float.parseFloat(args[++i]); break;
                case "--shake": shake = Float.parseFloat(args[++i]); break;
                case "--frames": FRAMES = Integer.parseInt(args[++i]); break;
                case "--gyro-bias": gyroBiasDegPerSec = Float.parseFloat(args[++i]); break;
                case "--truth": truthPose = true; break;
                case "--no-imu": noImu = true; break;
                case "--no-degen": noDegen = true; break;
                case "--trace": trace = true; break;
                case "--no-cv": Stitch.constantVelocity = false; break;
                case "--no-falign": Stitch.frameScaleAlign = false; break;
                case "--no-repeat": Stitch.repeatGuard = false; break;
                case "--repeat-budget": Stitch.repeatFuseBudget = Integer.parseInt(args[++i]); break;
                case "--scale-before": Stitch.scaleAfterTrack = false; break;
                case "--coarse": alwaysCoarse = true; break;
                case "--no-noise": noiseScale = 0f; epsPct = 0f; break;
                /**
                 * 🔴 不能在这里直接 `sweep(); return;` —— `--ceiling --frames 24` 这种写法
                 * 会让 `--frames` 根本没被解析，**静默按默认 60 帧跑**（诊断时踩过：
                 * 24 帧和 60 帧的天花板数字一模一样，差点以为是缓存）。改成置标志、
                 * 全部参数解析完再分派。
                 */
                case "--sweep": doSweep = true; break;
                case "--ceiling": doCeiling = true; break;
                case "--still": still = true; break;
                case "--rescan": rescan = true; break;
                case "--minw": extractMinW = Integer.parseInt(args[++i]); break;
                case "--emitRec": emitRecDir = args[++i]; break;
                case "--bias": biasPct = Float.parseFloat(args[++i]); break;
                // ── 新增：绕身体转（pivot）与机器可读输出 ──
                case "--pivot": pivot = Float.parseFloat(args[++i]); break;
                case "--pivot-deg": pivotDegPerFrame = Float.parseFloat(args[++i]); break;
                case "--pivot-amp": pivotAmpDeg = Float.parseFloat(args[++i]); break;
                case "--pivot-smooth": pivotSmooth = true; break;
                case "--kv": kvMode = true; break;
                default: break;
            }
        }
        if (doSweep) { sweep(); return; }
        if (doCeiling) { ceiling(); return; }
        if (rescan) {
            Result r = runScan();
            System.out.println("── 来回扫同一块板 ──");
            System.out.printf(Locale.US, "  后墙(整面) %s%n", r.backWall == null ? "—" : r.backWall.toString());
            System.out.printf(Locale.US, "  后墙劈两半 %s%n", lastSeam == null ? "—" : lastSeam.toString());
            System.out.printf(Locale.US, "  ATE %.1f/%.1f cm | 存活 %d%%%n",
                    r.atePos50 * 100, r.atePos90 * 100, r.alivePct);
            emitKv("rescan", r);
            if (lastSeam != null) {
                kv("seamStep", lastSeam.stepMm);
                kv("seamP90", lastSeam.p90Mm);
                kv("seamPts", lastSeam.points);
            }
            return;
        }
        if (still) {
            Result r = runScan();
            System.out.println("── 拿着不动（ε=" + epsPct + "%, 深度噪声×" + noiseScale + "）──");
            System.out.printf(Locale.US, "  第10帧 地面 %s%n", fitAt10 == null ? "—" : fitAt10.toString());
            System.out.printf(Locale.US, "  第30帧 地面 %s%n", fitAt30 == null ? "—" : fitAt30.toString());
            System.out.printf(Locale.US, "  末帧(%d) 地面 %s | 存活 %d%%%n", FRAMES,
                    r.floor == null ? "—" : r.floor.toString(), r.alivePct);
            emitKv("still", r);
            if (fitAt10 != null) kv("floorAt10", fitAt10.rms * 1000);
            if (fitAt30 != null) kv("floorAt30", fitAt30.rms * 1000);
            return;
        }
        if (pivot > 0f) {
            Result r = runScan();
            printPivot(r);
            emitKv(String.format(Locale.US, "pivot%.2g", pivot), r);
            return;
        }
        System.out.println("── SelfTest 单档（L=" + imuDelayMs + "ms, ε=" + epsPct + "%, 手抖×" + shake
                + (truthPose ? ", 真值位姿" : noImu ? ", 无 IMU" : "") + "）──");
        Result r0 = runScan();
        printOne("默认", r0);
        emitKv("default", r0);
    }

    static void ceiling() {
        System.out.println("── 天花板：真值位姿直接融合（L/ε 都无意义，只剩深度噪声+融合）──");
        for (float e : new float[]{0f, 1.5f}) {
            epsPct = e;
            Result r = runCeiling();
            System.out.printf(Locale.US, "  ε=%.1f%%  地面 %s | 后墙 %s | 左墙 %s | 点 %,d | z分布 %s%n",
                    e, r.floor, r.backWall, r.leftWall, lastCloudN, lastZ);
            final String p = e < 0.1f ? "c0" : "c15";
            kv(p + "FloorRms", r.floor == null ? -1 : r.floor.rms * 1000);
            kv(p + "BackRms", r.backWall == null ? -1 : r.backWall.rms * 1000);
            kv(p + "BackN", r.backWall == null ? 0 : r.backWall.n);
            kv(p + "LeftRms", r.leftWall == null ? -1 : r.leftWall.rms * 1000);
            kv(p + "Pts", lastCloudN);
        }
        kvs("scene", pivot > 0f ? String.format(Locale.US, "pivot%.2g-ceiling", pivot) : "ceiling");
    }

    static void sweep() {
        System.out.println("── 消融：陀螺延迟 L（ε=0%，先只看传感器）──");
        epsPct = 0f;
        for (float L : new float[]{0, 30, 60, 120}) {
            imuDelayMs = L;
            printOne("L=" + (int) L + "ms", runScan());
        }
        System.out.println("── 消融：每帧深度尺度抖动 ε（L=0）──");
        imuDelayMs = 0f;
        for (float e : new float[]{0, 0.5f, 1.5f, 3f}) {
            epsPct = e;
            printOne("ε=" + e + "%", runScan());
        }
        System.out.println("── 消融：常量速度平移预测 开/关（L=60, ε=1.5）──");
        Stitch.constantVelocity = true;  printOne("常量速度开", runScan());
        Stitch.constantVelocity = false; printOne("常量速度关", runScan());
        Stitch.constantVelocity = false;   // 恢复真实默认（默认就是关）

        System.out.println("── 消融：退化投影 开/关（L=60, ε=1.5）──");
        imuDelayMs = 60f; epsPct = 1.5f;
        noDegen = false; printOne("投影开(现默认)", runScan());
        noDegen = true;  printOne("投影关", runScan());
        noDegen = false;

        System.out.println("── 组合（L=60, ε=1.5）+ 对照 ──");
        imuDelayMs = 60f; epsPct = 1.5f;
        noImu = false; truthPose = false;
        printOne("有 IMU", runScan());
        noImu = true;
        printOne("无 IMU", runScan());
        // 注意：不要在这里跑 `--truth` —— 它把**真值位姿整块**灌进先验（含平移），
        // 既违反"真值只能用于统计"，又和"地图原点=首帧"冲突，实测直接跑飞（ATE 15 m）。
        // 真正的天花板是 {@link #runCeiling()}。
    }
}
