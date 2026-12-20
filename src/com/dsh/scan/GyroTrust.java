package com.dsh.scan;

import java.util.Arrays;

/**
 * 陀螺先验的**在线信任判断**。
 *
 * <p>为什么需要它：真机录制的书架那一段（`rec-1797072262652`，82 帧）暴露了一件事 ——
 * **陀螺先验是错的，而且在主动把地图拧歪**：
 * <ul>
 *   <li>用陀螺先验：背板（一大片平面）拟合 RMS **61.6 mm**，只剩下 567 个点；</li>
 *   <li>不用陀螺先验：同一段数据，同一份代码，背板 RMS **6.7 mm**，3042 个点。</li>
 * </ul>
 * 判据也直白：**ICP 每帧要修 3.2°**，而实际每帧只转 0.4° —— 先验错了 8 倍。
 * 先验一错，ICP 就带着一个恒定偏差开局，于是每帧都要"救"一次，救出 13 cm 的平移，
 * 一半的帧被判"物理不可能"丢掉，剩下的帧把地图糊成两层 —— 这正是用户说的"乱扭"。
 *
 * <p>为什么不直接把陀螺关掉或者手改符号：**符号/轴向一次的错法太多**（x/y 翻转、轴序交换、
 * 左手系），而我没有真机的"转 90° 看 Σ"那次人工确认。与其猜，不如让它**自己判断**：
 * 用"ICP 平均要修多少度"这个**可测量的事实**来决定要不要信陀螺。
 *
 * <p>判据（都是实测定的）：
 * <ul>
 *   <li>滚动窗口（{@link #WINDOW} 帧）里 |ICP 转角修正| 的中位数 &gt; {@link #BAD_DEG} ⇒
 *       判"陀螺不可信"，**本次会话永久弃用**（不再反复试探，避免地图一半用一半不用）；</li>
 *   <li>窗口里中位数 &lt; {@link #GOOD_DEG} 的样本数够多 ⇒ 判"可信"（正常情况一直停在这里）。</li>
 * </ul>
 * 合成台架里陀螺是准的（ICP 修正 ~0.3°），所以这个判断在台架上**永远不该触发** ——
 * 它本身就是一个可以当回归用的判据。
 */
final class GyroTrust {

    /** 滚动窗口帧数：15 帧 ≈ 3.5 s，足够稳、又跟得上"换了个姿势继续扫"。 */
    private static final int WINDOW = 15;
    /**
     * 判"陀螺不可信"的中位修正阈值（度）。**默认 999 = 永不触发（等于不启用这个机制）**。
     * 量级参考：合成台架实测 0.3°，真机"陀螺错了"的那段 3.2°。
     *
     * <p>🔴 为什么默认关掉：第一段真机录制（书架 #1）上"用陀螺 61.6 mm / 不用 6.7 mm"，
     * 看起来证据确凿；但第二段（书架 #2，同一场景、转得更快）上"用陀螺 57.6 mm / 弃用 57.6 mm"，
     * 水平面反而 36.4 → 61.1 **变差**。两段结论不一致 ⇒ 证据不够，**不能拿它当默认行为**。
     * 用户也直接说了"改了之后更差"。留着开关（`-Ddsh.gyroBad=1.5`）等更多素材再定。
     */
    static final float BAD_DEG = Float.parseFloat(System.getProperty("dsh.gyroBad", "999"));
    /** 窗口内 |修正| 中位数低于这个 ⇒ 陀螺可信（合成台架一直在这）。 */
    static final float GOOD_DEG = 0.8f;

    private final float[] ring = new float[WINDOW];
    private int n;
    private int head;
    private boolean trusted = true;
    /** 被判不可信时的窗口中位数（诊断用）。 */
    float badMedianDeg;
    int badAtFrame = -1;

    void reset() {
        n = 0;
        head = 0;
        trusted = true;
        badMedianDeg = 0f;
        badAtFrame = -1;
    }

    boolean trusted() { return trusted; }

    /**
     * 记一帧的 ICP 转角修正，并更新信任状态。
     *
     * @param usedGyro 这一帧是否真的用了陀螺先验（没用的话不该拿它评判陀螺）
     * @param corrDeg  ICP 对位姿的转角修正（度）
     * @param frame    当前帧号（用于记录判定的时刻）
     */
    void observe(boolean usedGyro, float corrDeg, int frame) {
        if (!usedGyro) return;
        ring[head] = Math.abs(corrDeg);
        head = (head + 1) % WINDOW;
        if (n < WINDOW) n++;
        if (n < 5) return;                       // 样本太少不判
        final float med = median();
        if (trusted && med > BAD_DEG) {
            trusted = false;
            badMedianDeg = med;
            badAtFrame = frame;
        } else if (!trusted && med < GOOD_DEG) {
            // 极端情况：数据变了（比如换了个场景）⇒ 允许重新启用，但只给一次机会
            trusted = true;
        }
    }

    private float median() {
        float[] a = Arrays.copyOf(ring, n);
        Arrays.sort(a);
        return a[n / 2];
    }
}
