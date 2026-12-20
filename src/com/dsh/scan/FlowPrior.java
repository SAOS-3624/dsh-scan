package com.dsh.scan;

/**
 * **用相邻帧的图像视差当平移先验**（替代"零平移"）。
 *
 * <p>为什么需要：手机端原来给 ICP 的平移先验是"上一帧位姿"（= 零位移）。场景以平面为主时
 * （书架背板 + 盒子正面），沿平面的平移**不可观测**，ICP 就一路滑走 ——
 * 真机实测（`.tmp/rec/board2`）：用图像互相关量出来的真实相机位移只有 **0.3~5 cm/帧**，
 * 而 ICP 每帧"修正" **150~200 mm**、内点率却 1.00，整段轨迹跑了 16 m（真实约 2 m）。
 *
 * <p>做法：相邻两帧灰度做**相位相关**求全局视差 → 用中位深度换算成相机平移 → 加到先验上。
 * 它不完美（视差里混着旋转；大面积无纹理时峰值会乱跳），所以：
 * <ul>
 *   <li>峰值太弱（相关峰不突出）就**不用**这一帧的先验；</li>
 *   <li>位移超过物理上限就按上限截断（不指望着它扛住快速甩动）。</li>
 * </ul>
 *
 * <p>🔴 符号（用合成图验证过）：`R = F(a)·conj(F(b))` 的峰值在**内容位移的相反数**上
 * （内容右移 10 px ⇒ 峰值 −10）。所以内容位移 = −peak；相机位移 = −内容位移·Z/f
 * ⇒ {@code ΔX = +peak_u·Z/f}；图像 y 向下、相机 y 向上 ⇒ {@code ΔY = −peak_v·Z/f}。
 *
 * <p>纯 Java（无安卓依赖），手机和电脑重放（{@code tools/replay/Refilter}）共用同一份。
 */
final class FlowPrior {

    /**
     * 相关峰至少要高于背景这么多倍才算"有可靠视差"。
     * 离线 A/B 可调（`Refilter --flowgate`）；太小会把白墙/重复纹理的乱跳峰值也当成位移。
     */
    static double PEAK_MIN_RATIO = 8;
    /** 诊断：被这个闸挡掉（= 没给先验）的帧数。 */
    int rejected;

    /** FFT 边长（2 的幂）。320 的输入会中心裁剪到 256 —— 相位相关只要主体内容。 */
    private final int m;
    private final int n;
    private final float[] prev;
    private final double[] ar, ai, br, bi;
    private boolean has;

    FlowPrior(int n) {
        this.n = n;
        int p = 1;
        while (p * 2 <= n) p *= 2;
        this.m = p;
        this.prev = new float[n * n];
        this.ar = new double[m * m];
        this.ai = new double[m * m];
        this.br = new double[m * m];
        this.bi = new double[m * m];
    }

    void reset() { has = false; }

    /**
     * 喂一帧灰度，返回相对上一帧的视差峰值 {@code [du, dv]}（**已按上面的符号约定**，即内容位移）。
     * 没有上一帧、或相关峰不突出时返回 {@code null}。
     *
     * @param gray 本帧灰度（n×n，0~255）
     */
    int[] shift(float[] gray) {
        if (!has) {
            System.arraycopy(gray, 0, prev, 0, Math.min(gray.length, prev.length));
            has = true;
            return null;
        }
        final int m2 = m * m, off = (n - m) / 2;
        double ma = 0, mb = 0;
        for (int y = 0; y < m; y++) {
            for (int x = 0; x < m; x++) {
                ma += prev[(y + off) * n + x + off];
                mb += gray[(y + off) * n + x + off];
            }
        }
        ma /= m2; mb /= m2;
        for (int y = 0; y < m; y++) {
            for (int x = 0; x < m; x++) {
                final int i = y * m + x;
                ar[i] = prev[(y + off) * n + x + off] - ma;
                ai[i] = 0;
                br[i] = gray[(y + off) * n + x + off] - mb;
                bi[i] = 0;
            }
        }
        fft2(ar, ai, m, false);
        fft2(br, bi, m, false);
        for (int i = 0; i < m2; i++) {
            final double re = ar[i] * br[i] + ai[i] * bi[i];
            final double im = ai[i] * br[i] - ar[i] * bi[i];
            final double mod = Math.sqrt(re * re + im * im) + 1e-9;
            ar[i] = re / mod;
            ai[i] = im / mod;
        }
        fft2(ar, ai, m, true);
        int best = 0;
        double bv = -1e18, sum = 0;
        for (int i = 0; i < m2; i++) {
            if (ar[i] > bv) { bv = ar[i]; best = i; }
            sum += Math.abs(ar[i]);
        }
        System.arraycopy(gray, 0, prev, 0, Math.min(gray.length, prev.length));
        // 相关峰必须明显高于背景，否则是"没有可靠视差"（白墙 / 全黑 / 重复纹理）
        final double mean = sum / m2;
        if (!(bv > PEAK_MIN_RATIO * mean)) { rejected++; return null; }
        int dy = best / m, dx = best % m;
        if (dx > m / 2) dx -= m;
        if (dy > m / 2) dy -= m;
        // 峰值在"内容位移的相反数"上 ⇒ 内容位移 = −peak（见类注释）
        return new int[]{-dx, -dy};
    }

    /**
     * 把视差换算成相机平移并加进先验位姿（世界←相机，4×4 行优先）。
     *
     * @param hint 先验位姿（**原地改**）
     * @param du,dv 内容位移（像素）：内容右移 du、下移 dv
     * @param z    中位深度（地图米）
     * @param f    焦距（像素）
     * @param maxT 单帧位移上限（米）：超过就按比例截断，别让一个乱跳的峰值把位姿甩飞
     * @return 实际加进去的位移（米）；没加返回 0
     */
    static float applyTo(float[] hint, int du, int dv, float z, float f, float maxT) {
        if (hint == null || hint.length < 16 || !(z > 0f) || !(f > 0f)) return 0f;
        // 内容右移 ⇒ 相机左移；内容下移 ⇒ 相机上移（图像 y 向下、相机 y 向上）
        float dx = -du * z / f;
        float dy = dv * z / f;
        final float d = (float) Math.sqrt(dx * dx + dy * dy);
        if (d > maxT) {
            final float k = maxT / d;
            dx *= k; dy *= k;
        }
        // 相机系平移 → 世界系：R 的第 1/2 列 = right / up
        hint[3] += hint[0] * dx + hint[1] * dy;
        hint[7] += hint[4] * dx + hint[5] * dy;
        hint[11] += hint[8] * dx + hint[9] * dy;
        return Math.min(d, maxT);
    }

    // ── FFT ────────────────────────────────────────────────────────────────

    /**
     * m×m 二维原位 FFT（行 → 列，逐行/列调 {@link #fft1}）。
     *
     * <p>包级 static 是为了给 {@link MotionField}（图块 48×48 的相位相关）复用同一套实现：
     * 两份 FFT 各写一遍，迟早会「离线量出来是一回事、上机又是另一回事」。
     * 36 行还是 48 行都要能在手机上跑，所以不引第三方库。
     *
     * @param re,im 长度 ≥ m·m，行优先；本方法**不归一化**（逆变换不用除 m²，峰值定位不受影响）
     * @param m      边长，**必须是 2 的幂**（{@link #fft1} 是 radix-2）
     */
    static void fft2(double[] re, double[] im, int m, boolean inv) {
        final double[] tr = new double[m], ti = new double[m];
        for (int y = 0; y < m; y++) {
            System.arraycopy(re, y * m, tr, 0, m);
            System.arraycopy(im, y * m, ti, 0, m);
            fft1(tr, ti, inv);
            System.arraycopy(tr, 0, re, y * m, m);
            System.arraycopy(ti, 0, im, y * m, m);
        }
        for (int x = 0; x < m; x++) {
            for (int y = 0; y < m; y++) { tr[y] = re[y * m + x]; ti[y] = im[y * m + x]; }
            fft1(tr, ti, inv);
            for (int y = 0; y < m; y++) { re[y * m + x] = tr[y]; im[y * m + x] = ti[y]; }
        }
    }

    /**
     * 一维原位 radix-2 FFT（DIT，位反转）。{@code inv} 只改符号、**不除 n**
     * （相位相关只关心峰的位置，归一化与否不影响 argmax）。
     *
     * @param re,im 长度 = n，**n 必须是 2 的幂**
     */
    static void fft1(double[] re, double[] im, boolean inv) {
        final int n = re.length;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                double t = re[i]; re[i] = re[j]; re[j] = t;
                t = im[i]; im[i] = im[j]; im[j] = t;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            final double ang = 2 * Math.PI / len * (inv ? 1 : -1);
            final double wr = Math.cos(ang), wi = Math.sin(ang);
            for (int i = 0; i < n; i += len) {
                double cr = 1, ci = 0;
                for (int k = 0; k < len / 2; k++) {
                    final int a = i + k, b = a + len / 2;
                    final double xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
                    re[b] = re[a] - xr; im[b] = im[a] - xi;
                    re[a] += xr; im[a] += xi;
                    final double t = cr * wr - ci * wi;
                    ci = cr * wi + ci * wr;
                    cr = t;
                }
            }
        }
    }
}
