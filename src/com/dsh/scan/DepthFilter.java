package com.dsh.scan;

/**
 * 深度图去闪 —— 三个独立的抖动源，分别治。
 *
 * ┌ 抖动源 ────────────────────────────┬ 治法 ────────────────────────────────────┐
 * │ ① 网络逐帧独立推理，同场景每帧结果 │ 时域 EMA（α 随运动量自适应）+ 逐像素突变  │
 * │    都不同（白噪声）                │ 检测（变化太大就当成真运动，不复用旧值）  │
 * │ ② 单帧里的块状噪声 / 小块误判      │ 空域**引导滤波**：用同帧亮度当引导，只在  │
 * │                                    │ 亮度平坦处平滑，边沿直接穿过去            │
 * │ ③ 每帧重算 p2/p98 当归一化区间 ⇒   │ 归一化区间本身也做 EMA（很慢的 α），      │
 * │    整幅亮度"呼吸"，最像"闪烁"      │ 亮度就不会随单帧噪点跳                     │
 * └────────────────────────────────────┴──────────────────────────────────────────┘
 *
 * 为什么是引导滤波而不是高斯/均值：高斯会把桌沿、人腿的边界抹平，深度图上就"糊成一坨"。
 * 引导滤波（He et al.）是线性时间，用亮度做引导：平坦区 a→0 变成均值，边沿处 a→1 原样穿过去。
 *
 * 为什么不用"多帧平均（滑动窗口）"：要存 N 帧（320²×N×4B），而且一移动就拖影。
 * Kinect SDK 那套（加权 FIFO + 突变检测）本质也是 EMA 的离散版，EMA 只占一个数组。
 *
 * 🔴 平均**不能**提高绝对精度：它降的是方差（噪声），不是偏差。真实的尺度误差要靠
 *    P1 的双目几何 + P2 的 TSDF 融合来解决。EMA 只是让"看"起来不闪、让单帧噪点
 *    不要以 1/帧 的密度污染后面的融合。
 */
final class DepthFilter {

    final int n;
    final float[] out;      // 滤波后的归一化逆深度 [0,1]，直接拿去渲染

    private final float[] u;      // 本帧归一化原始值
    private final float[] g;      // 亮度引导（0~1）
    private final float[] mI, mP; // 引导滤波中间量
    private final float[] tI, tP;
    private final float[] work, tmp;
    private final float[] disp;   // 显示用的归一化值（见 displayOut）
    private final float[] prev;   // 上帧滤波结果
    private final float[] prevU;  // 上帧原始值（只为统计抖动）
    private final int[] prevRgb;

    /** 归一化区间（EMA 稳过的）。 */
    float lo, hi, p2, p50, p98;
    /** 运动分数：RGB 帧差均值，0~255。0~2 = 静止，>8 = 明显移动。 */
    float move;
    /** 整帧平均亮度（0~255）。<20 基本就是镜头被挡住/黑屏，这种帧进地图只会糊。 */
    float luma;
    /** 本帧实际使用的时间权重（新帧占比）。1 = 完全不平滑。 */
    float alpha = 1f;
    /** 抖动指标：原始 / 输出，单位 = 显示灰阶（0~255）。 */
    float instRaw, instOut;
    /** 单帧粗糙度（相邻像素差的均值，归一化域）；本帧有没有真的做空域滤波。 */
    float rough;
    boolean spatialOn;
    /**
     * 本帧落在归一化区间**外**的像素比例（<0 = 比区间下限还远；>1 = 比上限还近）。
     *
     * <p>🔴 这两个数是 v0.11.3 那次事故的直接指标：旧代码把它们**压成同一个值**（深度图变成两值图），
     * 现在只统计、不压。录制里逐帧记着 —— 以后再出现"深度图没结构"，一眼就能看出来。
     */
    float outLoPct, outHiPct;

    boolean smooth = true;
    /**
     * 冻结模式（累积建图时开）。归一化直接用固定区间，不再 EMA。
     * 🔴 这是为了和 {@link #toRawInv(float[], float, float)} 严格配套：
     *    之前 out 用**在跑的** lo/hi 归一化、还原却用**冻结的** lo/hi，
     *    两边一旦不一致，同一块表面的 Z 就在慢慢变 —— 地图上的东西会"融化"、
     *    越走越歪（这就是"乱七八糟"的来源之一）。
     */
    boolean frozen;
    float fixLo = 0, fixHi = 1;
    /** 无视粗糙度闸门，强制跑空域滤波（自测用：平坦场景走不到那条分支，等于没测过）。 */
    boolean forceSpatial;
    private boolean has;

    DepthFilter(int n) {
        this.n = n;
        int nn = n * n;
        out = new float[nn];
        u = new float[nn];
        g = new float[nn];
        mI = new float[nn];
        mP = new float[nn];
        tI = new float[nn];
        tP = new float[nn];
        work = new float[nn];
        tmp = new float[nn];
        prev = new float[nn];
        prevU = new float[nn];
        prevRgb = new int[nn];
        disp = new float[nn];
    }

    /**
     * 给屏幕看的归一化值（0~1，近=亮）。
     *
     * <p>为什么不能直接画 {@link #out}：v0.11.3 起冻结区间被放宽了 3 倍（见 {@link #freeze}），
     * {@code out} 的取值范围会被压到中间一小段，深度预览会灰成一片。这里按**本帧的 p2/p98**
     * 重新铺满 [0,1] —— 只影响显示，不影响任何进管线的几何。
     */
    float[] displayOut() {
        final float a = lo, b = hi - lo;
        final float d2 = p98 - p2;
        final float k = d2 > 1e-6f ? 1f / d2 : 0f;
        for (int i = 0; i < n * n; i++) {
            final float v = ((a + out[i] * b) - p2) * k;
            disp[i] = v < 0 ? 0 : (v > 1 ? 1 : v);
        }
        return disp;
    }

    void reset() {
        has = false;
    }

    /** 累积开始时调用：把当前区间钉死。 */
    void freeze() {
        /**
         * 🔴🔴 **冻结区间必须放宽**（v0.11.3 修）。
         *
         * <p>踩到的坑（用户 2026-12-13 的真机录制，`.tmp/rec/board`）：
         * 冻结的是**按下「累积/录制」那一刻**的 p2/p98。扫出去之后场景的深度范围一变，
         * 落在区间外的像素全部被 `u = clamp((inv-lo)/(hi-lo), 0, 1)` **压成同一个值** ——
         * 实测那一段 **57% 的像素被压在下限、12% 压在上限**，整张深度图变成"两个值"。
         * 后果是灾难性的：ICP 没有梯度可咬 ⇒ 沿平面滑走 ⇒ 同一块板子被摊成 8 m 宽的斜片
         * （用户说的"歪 / 压缩 / 重复"）。**这不是融合策略的问题，是深度图在进管线之前就废了。**
         *
         * <p>为什么原来要冻结：区间 EMA 会慢慢漂，等于每帧换一把尺子，静止场景的地图也会"长"。
         * 所以"冻结"是对的，**错的是把尺子做这么短**。逆深度空间里放宽 3 倍
         * （= 允许比冻结时看到的**远 3 倍 / 近 3 倍**），尺子仍然是同一把，只是量程够用。
         */
        fixLo = lo / WIDE_INV;
        fixHi = hi * WIDE_INV;
        frozen = true;
        has = false;                 // 时域滤波丢掉旧状态，避免区间跳变时拖影
    }

    /**
     * 冻结区间的放宽倍数（逆深度空间）。3 ⇒ 深度允许比冻结时看到的远 3 倍 / 近 3 倍。
     * 太大也不行：归一化域被拉得太宽，时域"突变检测"的 0.30 阈值对应的物理变化就变大，
     * 拖影会变重；3 是"够用又不至于让归一化域失真"的折中（实测那段录制的真实范围约 2.5 倍）。
     */
    static float WIDE_INV = 3f;
    /**
     * 硬钳位开关（**默认关**）。打开就是 v0.11.2 的行为：区间外的像素被压成同一个值。
     * 只给 `tools/replay/Refilter` 做 A/B 用 —— 它能在**同一段录制**上分别跑
     * "钳位 + 旧尺度"和"不钳位 + 新尺度"，不用让人反复录。
     */
    static boolean HARD_CLAMP = false;

    /**
     * 用**指定**的区间冻结（给离线重跑用）。
     *
     * <p>为什么需要：手机上冻结的是"按下录制那一刻"的 EMA 区间，重跑时没有那段历史。
     * 但录制里逐帧记了 {@code fLo/fHi}（手机实际用的冻结区间），除以手机当时的放宽倍数
     * 就能还原出原始区间，再按自己要的倍数重新放宽 —— 于是"改滤波参数"可以在**同一段录制**上做。
     */
    void freezeTo(float lo0, float hi0) {
        fixLo = lo0 / WIDE_INV;
        fixHi = hi0 * WIDE_INV;
        frozen = true;
        has = false;
    }

    void unfreeze() {
        frozen = false;
        has = false;
    }

    /**
     * 把**滤波后**的归一化值还原成"和原始逆深度同量纲"的值：inv = lo + out·(hi-lo)。
     * 反投影/ICP 必须吃这个，不能吃原始 inv —— 原始 inv 每帧有 3~4 cm 的抖动，
     * 直接拿去建图，点云会在真实表面两侧铺出一层"毛"，体素地图很快就满。
     */
    void toRawInv(float[] dst) {
        toRawInv(dst, lo, hi);
    }

    /**
     * 用**指定的**归一化区间还原（累积建图时用）。
     * 🔴 不能用在跑的 lo/hi：它们是 EMA 的，会慢慢漂，等于每帧给几何换一点尺子 ——
     *    静止场景下地图也会一直"长"，体素被一点点挤爆（实测 107 帧涨到 64 万点）。
     */
    void toRawInv(float[] dst, float lo0, float hi0) {
        float a = lo0, b = hi0 - lo0;
        for (int i = 0; i < n * n; i++) {
            float v = a + out[i] * b;
            dst[i] = v > 1e-6f ? v : 1e-6f;
        }
    }

    /**
     * @param inv 网络原始逆深度（近=大），长度 n*n
     * @param rgb 同一帧的 RGB（0xAARRGGBB），长度 n*n，用来做引导和运动检测
     */
    void apply(float[] inv, int[] rgb) {
        final int nn = n * n;

        // ── ③ 归一化区间：先算本帧分位，再和上一帧的区间做 EMA（α=0.08 ≈ 12 帧记忆）──
        stats(inv);
        if (frozen) {
            lo = fixLo;
            hi = fixHi;
        } else if (!has) {
            lo = p2;
            hi = p98;
        } else {
            lo += 0.06f * (p2 - lo);
            hi += 0.06f * (p98 - hi);
        }
        if (!(hi > lo + 1e-5f)) hi = lo + 1e-5f;
        float k = 1f / (hi - lo);
        /**
         * 🔴 **不许硬钳位**（v0.11.3 修，见 {@link #freeze} 的注释）。
         *
         * 原来是 `v < 0 ? 0 : (v > 1 ? 1 : v)`：区间外的像素被压成同一个值，深度图直接变成
         * 两值图。现在只做**安全边界**（±8 倍区间宽，防止异常值把时域 EMA 带到天上去），
         * 区间外的像素**保留真实值** —— 还原时 `lo + out·(hi-lo)` 仍然精确等于原始逆深度。
         *
         * 同时统计"落在区间外"的比例（{@link #outLoPct} / {@link #outHiPct}）：
         * 这两个数直接告诉你"这一帧有多少像素的尺子量程不够"，录制里逐帧记着。
         */
        int nLo = 0, nHi = 0;
        for (int i = 0; i < nn; i++) {
            float v = (inv[i] - lo) * k;
            if (v < 0) nLo++;
            else if (v > 1) nHi++;
            u[i] = HARD_CLAMP ? (v < 0 ? 0 : (v > 1 ? 1 : v)) : (v < -8f ? -8f : (v > 9f ? 9f : v));
        }
        outLoPct = nLo / (float) nn;
        outHiPct = nHi / (float) nn;

        // ── 运动分数：只在 RGB 上隔点采样（1600 个点够了，别每像素都算）──
        move = 0;
        if (has) {
            int step = 8, cnt = 0, sum = 0;
            for (int i = 0; i < nn; i += step) {
                int a = rgb[i], b = prevRgb[i];
                sum += Math.abs((a & 0xff) - (b & 0xff))
                        + Math.abs((a >> 8 & 0xff) - (b >> 8 & 0xff))
                        + Math.abs((a >> 16 & 0xff) - (b >> 16 & 0xff));
                cnt += 3;
            }
            move = cnt == 0 ? 0 : sum / (float) cnt;
        }
        // 平均亮度：隔 16 点采样就够（判黑屏不需要逐像素）
        int ls = 0, lc = 0;
        for (int i = 0; i < nn; i += 16) {
            int c = rgb[i];
            ls += ((c >> 16 & 0xff) * 77 + (c >> 8 & 0xff) * 150 + (c & 0xff) * 29) >> 8;
            lc++;
        }
        luma = lc == 0 ? 0 : ls / (float) lc;

        // ── ② 空域：引导滤波（亮度当引导）──
        //     🔴 先量一下这帧到底糙不糙：ZipDepth 的输出本身就非常平（实测相邻像素差只有 1/255），
        //        这时候做引导滤波是纯白花 8~12 ms。用粗糙度当闸门，只在真有块状噪声时才跑。
        rough = 0;
        for (int y = 1; y < n; y++) {
            int o = y * n;
            for (int x = 1; x < n; x++) {
                rough += Math.abs(u[o + x] - u[o + x - 1]) + Math.abs(u[o + x] - u[o + x - n]);
            }
        }
        rough /= (float) ((n - 1) * (n - 1) * 2);   // 归一化域，0~1 量级

        spatialOn = smooth && (forceSpatial || rough > 0.012f);
        float[] base;
        if (spatialOn) {
            for (int i = 0; i < nn; i++) {
                int c = rgb[i];
                g[i] = (((c >> 16 & 0xff) * 77 + (c >> 8 & 0xff) * 150 + (c & 0xff) * 29) >> 8) * (1f / 255f);
            }
            base = guide();
        } else {
            base = u;
        }

        // ── ① 时域：运动自适应 EMA + 逐像素突变检测 ──
        //     静止时 α 小（重平滑）；一动 α 立刻上去（不留拖影）。
        // 静止时 α 压到 0.12（时间常数 ~8 帧）：抖动只剩原来的 1/5 左右；
        // 一动 α 立刻爬到 0.85，几乎不平均 —— 拖影由下面的逐像素突变检测兜底。
        alpha = !smooth ? 1f : (float) Math.min(0.85,
                0.12 + 0.73 * Math.max(0, Math.min(1, (move - 1.5f) / 6.5f)));

        float dr = 0, dq = 0;
        if (!has || alpha >= 0.999f) {
            System.arraycopy(base, 0, out, 0, nn);
        } else {
            for (int i = 0; i < nn; i++) {
                float v = base[i], p = prev[i];
                // 突变 = 真运动/遮挡变化，这一像素直接重置（这行是 Kinect 那套的精髓：
                // 不加它的话，物体一掠过，EMA 会在原地留几十帧的"鬼影"）
                out[i] = (Math.abs(v - p) > 0.30f) ? v : alpha * v + (1f - alpha) * p;
            }
        }
        if (has) {
            for (int i = 0; i < nn; i++) {
                dr += Math.abs(u[i] - prevU[i]);
                dq += Math.abs(out[i] - prev[i]);
            }
            instRaw = dr * (255f / nn);
            instOut = dq * (255f / nn);
        } else {
            instRaw = instOut = 0;
        }

        System.arraycopy(out, 0, prev, 0, nn);
        System.arraycopy(u, 0, prevU, 0, nn);
        System.arraycopy(rgb, 0, prevRgb, 0, nn);
        has = true;
    }

    // ───────────────────────── 引导滤波 ─────────────────────────
    /** q = a·I + b，a/b 是 I 与 p 的局部线性系数。全是 box filter，O(N)。 */
    private float[] guide() {
        final int nn = n * n, r = 4;
        final float eps = 1e-3f;         // 归一化域里，std≈0.032 以下视为平坦

        mul(g, g, work);
        box(work, tI, tmp, n, r);       // corr_I
        mul(g, u, work);
        box(work, tP, tmp, n, r);       // corr_Ip
        box(g, mI, tmp, n, r);          // mean_I
        box(u, mP, tmp, n, r);          // mean_p

        for (int i = 0; i < nn; i++) {
            float mi = mI[i], mp = mP[i];
            float var = tI[i] - mi * mi;
            float cov = tP[i] - mi * mp;
            tP[i] = cov / (var + eps);   // a
            mP[i] = mp - tP[i] * mi;     // b
        }
        box(tP, tI, tmp, n, r);         // mean_a
        box(mP, mI, tmp, n, r);         // mean_b

        for (int i = 0; i < nn; i++) {
            float v = tI[i] * g[i] + mI[i];
            work[i] = v < 0 ? 0 : (v > 1 ? 1 : v);
        }
        return work;
    }

    private static void mul(float[] a, float[] b, float[] dst) {
        for (int i = 0; i < a.length; i++) dst[i] = a[i] * b[i];
    }

    /** 可分离 box filter（滑动窗口），边界夹紧。两趟，每趟 O(N)。 */
    private static void box(float[] src, float[] dst, float[] tmp, int n, int r) {
        final float inv = 1f / (2 * r + 1);
        // 横向
        for (int y = 0; y < n; y++) {
            int o = y * n;
            float s = 0;
            for (int x = -r; x <= r; x++) s += src[o + clamp(x, n)];
            for (int x = 0; x < n; x++) {
                tmp[o + x] = s * inv;
                s += src[o + clamp(x + r + 1, n)] - src[o + clamp(x - r, n)];
            }
        }
        // 纵向
        for (int x = 0; x < n; x++) {
            float s = 0;
            for (int y = -r; y <= r; y++) s += tmp[clamp(y, n) * n + x];
            for (int y = 0; y < n; y++) {
                dst[y * n + x] = s * inv;
                s += tmp[clamp(y + r + 1, n) * n + x] - tmp[clamp(y - r, n) * n + x];
            }
        }
    }

    private static int clamp(int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }

    /** 2% / 50% / 98% 分位（256 档直方图，别排序：10 万个数排序要 10 ms 以上）。 */
    private void stats(float[] inv) {
        float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
        for (float v : inv) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (!(mx > mn)) mx = mn + 1e-6f;
        int[] hist = new int[256];
        float sc = 255f / (mx - mn);
        for (float v : inv) {
            int b = (int) ((v - mn) * sc);
            hist[b < 0 ? 0 : (b > 255 ? 255 : b)]++;
        }
        int total = inv.length;
        float d = (mx - mn) / 255f;
        p2 = pick(hist, total, 0.02f) * d + mn;
        p50 = pick(hist, total, 0.50f) * d + mn;
        p98 = pick(hist, total, 0.98f) * d + mn;
    }

    private static int pick(int[] hist, int total, float q) {
        int want = (int) (total * q), acc = 0;
        for (int i = 0; i < 256; i++) {
            acc += hist[i];
            if (acc >= want) return i;
        }
        return 255;
    }
}
