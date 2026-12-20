package com.dsh.scan;

import java.util.Arrays;

/**
 * MonoScale —— 用**地图 raycast 出来的预测深度**给单目逆深度定尺度。
 *
 * <p>移植自 {@code dsh-play-now/packages/visual/mono-pipeline.mjs::solveScale / invToDepth}，已实测。
 *
 * <h3>解决的到底是什么</h3>
 * 单目网络每帧独立输出的逆深度（近=大）尺度是漂的（实测 ZipDepth 在 5.26~7.69 之间跳）。
 * 尺度一漂，同一面墙每帧被放到不同距离 ⇒ 投进 TSDF 就互相打架 ⇒ 幽灵 + 碎片 + "边缘对不上"。
 * 所以尺度**不逐帧独立求**，而是问地图："从这个位姿看出去，这里应该多深？"
 * 求 s 使 {@code s·inv ≈ 1/D_pred}，这就是一次过原点的最小二乘：
 *
 * <pre>
 *   s = Σ(w·inv·(1/D_pred)) / Σ(w·inv²)
 *   Z = 1/(s·inv)                    ← 这一步才得到"有真实尺度"的米制深度
 * </pre>
 *
 * <h3>为什么权重是 1/z²</h3>
 * <b>坑（方案 §4 第 8 条）</b>：单目误差在**逆深度**空间里大致均匀，折回深度空间后被放大 z² 倍。
 * 不按 1/z² 降权的话，6 m 外那几个像素会主导整个拟合，近处一大片墙的意见全被否掉 ⇒ s 被带跑。
 * 权重用**地图给的** z（不是单目的 z，单目的 z 还是待求量）。
 *
 * <h3>顺序不能反</h3>
 * 先解尺度 → 再修正位姿 → 再融合。先融合再解尺度 = 拿"刚被自己污染的模型"验证自己（自我确认）。
 *
 * <h3>🔴 {@link #solve} 只能测"相对"，不能测"绝对"（2026-12-12 结论）</h3>
 * 地图是用当前 s 建出来的：某个像素的预测深度就是 {@code D_pred = 1/(s_cur·inv)}。
 * 代回最小二乘：
 * <pre>
 *   s* = Σ(w·a·(1/D_pred)) / Σ(w·a²) = Σ(w·a·s_cur·a) / Σ(w·a²) = s_cur
 * </pre>
 * 也就是说——**{@code solve} 对 s 是恒等映射（不动点）**。它衡量的是"这一帧的
 * `inv` 和地图对不对得上"（也就是每帧的尺度抖动 ε、遮挡、外点），**不是绝对尺度**。
 * 想靠"多跑几帧让它收敛"是做不到的：起点 s0 是多少，它就停在哪；有噪声时它只是在
 * 那个值附近**随机游走**（台架实测 1.34→1.25→1.27，20 帧内 ±7%）。
 * 绝对尺度必须来自**地图之外的米制先验**：{@link #solveGroundScale}（首帧地面 +
 * 已知相机高度）或调用方给的 s0。给出之后就必须**整段恒定**。
 *
 * <h3>已知的风险（留给调用方处理）</h3>
 * 尺度是**全局常数**，不能在整条轨迹上一直改（实测 PC 上从 7.5 漂到 20~29）。
 * 调用方应当在开头**只定标一次**，之后冻结；{@link #lastRms}/{@link #lastCount}
 * 只用来判断"这一帧的地图和单目还一致吗"，不用来改 s。
 */
final class MonoScale {

    /**
     * 上次 {@link #solve} 的残差（**逆深度空间**的 RMS，单位 1/m）。
     * 残差大 ⇒ 这帧单目和地图对不上（被挡住了、动的东西、地图还没建到那儿），调用方应当丢弃这帧。
     */
    static float lastRms;

    /** 上次 {@link #solve} 真正参与拟合的像素数。太少说明地图没覆盖这个视角，s 不可信。 */
    static float lastCount;

    /** inv 大于它才算有效像素（0 / 负 / NaN 全在门外）。 */
    private static final float INV_MIN = 1e-6f;
    /** 深度带下界（米）：比这更近的多半是遮挡、桌面、镜头前的头发。 */
    /**
     * 🔴 v0.11.4：0.4 → 0.04（跟着地图米整体缩小约 7 倍，见 {@code Tsdf.Z_MIN} 的注释）。
     * 原来这个门限会把 0.4 m 以内的像素全部排除，而手持扫东西时中位深度才 0.6 m。
     */
    private static final float Z_MIN = 0.04f;
    /** 深度带上界（米）：再远 raycast 基本打不中，而且 σ∝z²，远点没有发言权。 */
    private static final float Z_MAX = 8f;
    /** 有效像素少于此值就**返回 0**（失败），不要硬解 —— 200 个像素解 1 个未知量是最低要求。 */
    private static final int MIN_N = 200;

    private MonoScale() {}

    /**
     * 用地图预测深度锚定单目尺度。
     *
     * @param inv 单目逆深度（近=大，&gt;0），长度 w·h，和 rc 的像素索引对齐
     * @param rc  先验位姿 raycast 出来的预测深度（只有 {@code hit[i]=true} 的像素可信）
     * @return 成功返回 s &gt; 0；失败（有效像素太少 / 解无意义）返回 0，调用方应退回上一帧的 s
     */
    static float solve(float[] inv, Raycast rc, int w, int h) {
        lastRms = 0f;
        lastCount = 0f;
        if (inv == null || rc == null || rc.depth == null || rc.hit == null || w <= 0 || h <= 0) return 0f;

        final int npix = w * h;
        final int lim = Math.min(npix, Math.min(inv.length, rc.depth.length));
        if (lim <= 0) return 0f;

        /**
         * Tsdf.raycast 的约定是 depth/hit 都是 **w·h 全分辨率**（未采样的像素 hit=false），
         * 此时 stride 只是"每 stride 根光线打一根"的提示，索引仍然是 u+vw。
         * 但为了不把另一份实现的稀疏版（depth 只有 w/stride · h/stride）静默算错，
         * 这里留了一条回退路径：数组长度不够全分辨率时才按稀疏索引折算。
         */
        final boolean dense = rc.depth.length >= npix && rc.hit.length >= npix;
        final int rs = Math.max(1, rc.stride);
        final int rcw = Math.max(1, rc.w);

        double num = 0, den = 0;   // 最小二乘的两项（double：320² 个 float 累加，float 会掉精度）
        int cnt = 0;
        for (int i = 0; i < lim; i++) {
            final int j = dense ? i : ((i / w) / rs) * rcw + (i % w) / rs;
            if (j < 0 || j >= rc.depth.length || j >= rc.hit.length) continue;
            if (!rc.hit[j]) continue;                 // 地图这里没打中 ⇒ 没有预测，不能当监督信号
            final float a = inv[i];
            if (!(a > INV_MIN)) continue;             // 顺手挡掉 NaN（NaN 的任何比较都是 false）
            final float z = rc.depth[j];
            if (!(z >= Z_MIN && z <= Z_MAX)) continue; // 同上：NaN 在这里出局
            final float wi = 1f / (z * z);            // 坑 8：远处 σ∝z²，按 1/z² 降权
            num += wi * a * (1.0 / z);
            den += wi * a * a;
            cnt++;
        }
        if (cnt < MIN_N || !(den > 0)) {
            lastCount = cnt;
            return 0f;
        }

        double s = num / den;      // 后面稳健化会重解，所以不是 final
        if (!(s > 0) || Double.isNaN(s) || Double.isInfinite(s)) {
            lastCount = cnt;
            return 0f;
        }

        // 🔴 稳健化第二遍：轮廓像素的地图预测会比真实深度**小很多**（射线穿过去看到了背景），
        //    而 w=1/z² 恰好把这种小 z 的权重放大 ⇒ 解出的 s 偏大 ⇒ 地图变近 ⇒ 预测更近，正反馈。
        //    台架实测这种正反馈能到 1.2%/帧，几十帧就把地图缩放掉一倍（"越跑越远"）。
        //    这里用 MAD 估尺度、剔除 >3σ 的像素后再解一次，把这条路堵住。
        for (int pass = 0; pass < 2; pass++) {
            double sigma = madSigma(inv, rc, w, (float) s, dense, rs, rcw, lim);
            if (!(sigma > 1e-7)) break;
            final double thr = 3.0 * 1.4826 * sigma;
            double n2 = 0, d2 = 0;
            int c2 = 0;
            for (int i = 0; i < lim; i++) {
                final int j = dense ? i : ((i / w) / rs) * rcw + (i % w) / rs;
                if (j < 0 || j >= rc.depth.length || j >= rc.hit.length) continue;
                if (!rc.hit[j]) continue;
                final float a = inv[i];
                if (!(a > INV_MIN)) continue;
                final float z = rc.depth[j];
                if (!(z >= Z_MIN && z <= Z_MAX)) continue;
                if (Math.abs((float) s * a - 1.0 / z) > thr) continue;   // 野值
                final float wi = 1f / (z * z);
                n2 += wi * a * (1.0 / z);
                d2 += wi * a * a;
                c2++;
            }
            if (c2 < MIN_N || !(d2 > 0)) break;
            s = (float) (n2 / d2);
        }

        // rms 是"解得多好"：残差大 ⇒ 这帧单目和地图不一致，调用方应当把这帧丢掉
        double sq = 0;
        for (int i = 0; i < lim; i++) {
            final int j = dense ? i : ((i / w) / rs) * rcw + (i % w) / rs;
            if (j < 0 || j >= rc.depth.length || j >= rc.hit.length) continue;
            if (!rc.hit[j]) continue;
            final float a = inv[i];
            if (!(a > INV_MIN)) continue;
            final float z = rc.depth[j];
            if (!(z >= Z_MIN && z <= Z_MAX)) continue;
            final double r = (float) s * a - 1.0 / z;
            sq += r * r;
        }

        lastCount = cnt;
        lastRms = (float) Math.sqrt(sq / cnt);
        return (float) s;
    }

    // ───────────────────── 首帧几何定标（绝对尺度） ─────────────────────

    /**
     * 🔴 定标时**假定**的相机离地高度（米）。这是整套尺度里**唯一**的米制先验。
     *
     * <p>取 1.40 m：成年人手持扫房间时镜头离地大致 1.2~1.6 m，取中间值。
     * 它错了会怎样：**整张图统一缩放同样的比例**（s 反比变），几何形状不受影响、
     * ATE 下车尺度归一后不受影响；只有"量出来的米数"会整体偏 —— 和无害的尺度误差同类。
     * 它只在 `s=1` 时量出来的垂距 d 上做一次除法，不参与任何逐帧状态更新。
     */
    static final float CAMERA_HEIGHT_M = 1.40f;

    /** RANSAC 迭代次数：4 抽 1 采样下 400 次足够把"地面"从地面+四壁+家具里挑出来。 */
    private static final int RANSAC_ITER = 400;
    /** 可信机位区间（米）：低于它多半是桌面/箱子顶，高于它多半是天花板。 */
    private static final float GROUND_MIN_D = 0.70f, GROUND_MAX_D = 2.50f;
    /**
     * 只认"相机下方"的平面：法向与相机 +y（图像上方向）的夹角必须 &gt; 150°。
     * 这一条同时把天花板（法向朝上）排除 —— 两者都在水平面上，只能靠上下分。
     */
    private static final float GROUND_COS = 0.866f;   // cos 30°
    /** 内点占有效采样的最低比例：太少说明这一帧没有可信的地面（正对墙、俯拍桌面）。 */
    private static final float GROUND_MIN_PCT = 0.05f;
    /**
     * 平面内点阈值（米）：`max(2.5 cm, 垂距的 3%)`。
     * 定得太紧（&lt;1.5%）在真实噪声下连地面本身都凑不够点；太松（&gt;5 倍噪声）会把
     * 几十度倾斜的"墙面切面"也算进来 —— 首帧正对箱子时实测会挑到一个偏 29° 的平面，
     * 把 s 抬高 10%（这也是 {@link #CAMERA_HEIGHT_M} 之外第二个误差源，见 docs）。
     */
    private static final double GROUND_EPS0 = 0.025, GROUND_EPS_R = 0.03;

    /**
     * **首帧一次性几何定标**：找地面平面，用已知相机高度反解倒数尺度。
     *
     * <p>为什么必须这么做（见类注释）：{@link #solve} 对 s 是恒等映射，靠地图永远
     * 得不到绝对尺度。地图之外唯一可用的米制信息就是"相机在离地多高处看这个场景"。
     *
     * <p>做法：把首帧按 `s=1` 反投影成点云（`z=1/inv`），RANSAC 找**法向朝下**、
     * 垂距在 {@link #GROUND_MIN_D}~{@link #GROUND_MAX_D} 之间的最大平面，再用内点做
     * 一次最小二乘细化。垂距 d 就是"相机到地面"的米数（`s=1` 时），于是
     * <pre>
     *   s = d / CAMERA_HEIGHT_M        （垂距 ∝ 1/s，所以 s 越大图越小）
     * </pre>
     *
     * <p>**只在首帧调用一次**，结果整段冻结。找不到地面就返回 0，调用方回退到
     * 中位深度先验（那也是一个常数，只是米制含义更弱）。
     *
     * @return 成功返回 s &gt; 0；找不到可信地面返回 0
     */
    static float solveGroundScale(float[] inv, int w, int h, float f, float cx, float cy, float camH) {
        if (inv == null || w < 16 || h < 16 || !(f > 0) || !(camH > 0)) return 0f;

        final int npix = Math.min(inv.length, w * h);
        // 4 抽 1：320² ⇒ 6400 个采样点。RANSAC 一个平面用不到全分辨率。
        final int cap = npix / 4 + 8;
        if (gp == null || gp.length < cap * 3) gp = new float[cap * 3];
        final float[] p = gp;
        int np = 0;
        for (int i = 0; i < npix; i += 4) {
            final float a = inv[i];
            if (!(a > INV_MIN)) continue;
            final float z = 1f / a;
            if (!(z >= 0.3f && z <= 16f)) continue;
            final int u = i % w, v = i / w;
            p[np * 3] = (u - cx) / f * z;        // 相机系 x（右）
            p[np * 3 + 1] = (cy - v) / f * z;    // 相机系 y（上）
            p[np * 3 + 2] = z;                   // 相机系 z（前）
            np++;
        }
        if (np < 400) return 0f;   // 有效点太少，不值得定标

        // ── RANSAC：法向朝下 + 垂距可信 的最大平面 ──
        int bestCnt = 0;
        double bnx = 0, bny = 0, bnz = 0, bd = 0;
        long rnd = 0x9E3779B97F4A7C15L;   // 固定种子 ⇒ 同一帧每次定标结果完全一致
        for (int it = 0; it < RANSAC_ITER; it++) {
            rnd = rnd * 6364136223846793005L + 1442695040888963407L;
            final int i0 = (int) ((rnd >>> 17) % np);
            rnd = rnd * 6364136223846793005L + 1442695040888963407L;
            final int i1 = (int) ((rnd >>> 17) % np);
            rnd = rnd * 6364136223846793005L + 1442695040888963407L;
            final int i2 = (int) ((rnd >>> 17) % np);
            if (i0 == i1 || i1 == i2 || i0 == i2) continue;
            final double ax = p[i1 * 3] - p[i0 * 3], ay = p[i1 * 3 + 1] - p[i0 * 3 + 1], az = p[i1 * 3 + 2] - p[i0 * 3 + 2];
            final double bx = p[i2 * 3] - p[i0 * 3], by = p[i2 * 3 + 1] - p[i0 * 3 + 1], bz = p[i2 * 3 + 2] - p[i0 * 3 + 2];
            double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
            final double L = Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(L > 1e-9)) continue;             // 三点共线
            nx /= L; ny /= L; nz /= L;
            double d = nx * p[i0 * 3] + ny * p[i0 * 3 + 1] + nz * p[i0 * 3 + 2];
            if (d < 0) { nx = -nx; ny = -ny; nz = -nz; d = -d; }
            if (ny > -GROUND_COS) continue;        // 法向不朝下 ⇒ 墙/天花板/斜顶，不要
            if (d < GROUND_MIN_D || d > GROUND_MAX_D) continue;
            final double eps = Math.max(GROUND_EPS0, GROUND_EPS_R * d);
            int c = 0;
            for (int k = 0; k < np; k++) {
                final double r = nx * p[k * 3] + ny * p[k * 3 + 1] + nz * p[k * 3 + 2] - d;
                if (r > -eps && r < eps) c++;
            }
            if (c > bestCnt) { bestCnt = c; bnx = nx; bny = ny; bnz = nz; bd = d; }
        }
        if (bestCnt < Math.max(200, (int) (np * GROUND_MIN_PCT))) return 0f;

        // ── 最小二乘细化：内点的协方差最小特征向量（用 (tr·I − C) 的幂迭代拿） ──
        final double eps = Math.max(GROUND_EPS0, GROUND_EPS_R * bd);
        double mx = 0, my = 0, mz = 0;
        int m = 0;
        for (int k = 0; k < np; k++) {
            final double r = bnx * p[k * 3] + bny * p[k * 3 + 1] + bnz * p[k * 3 + 2] - bd;
            if (r > -eps && r < eps) {
                mx += p[k * 3]; my += p[k * 3 + 1]; mz += p[k * 3 + 2];
                m++;
            }
        }
        if (m < 200) return 0f;
        mx /= m; my /= m; mz /= m;
        double cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
        for (int k = 0; k < np; k++) {
            final double r = bnx * p[k * 3] + bny * p[k * 3 + 1] + bnz * p[k * 3 + 2] - bd;
            if (!(r > -eps && r < eps)) continue;
            final double x = p[k * 3] - mx, y = p[k * 3 + 1] - my, z = p[k * 3 + 2] - mz;
            cxx += x * x; cxy += x * y; cxz += x * z;
            cyy += y * y; cyz += y * z; czz += z * z;
        }
        cxx /= m; cxy /= m; cxz /= m; cyy /= m; cyz /= m; czz /= m;
        final double tr = cxx + cyy + czz;
        // (tr·I − C) 的最大特征向量 = C 的最小特征向量
        double vx = 0, vy = -1, vz = 0;   // 初值取"朝下"，避开与它正交的退化
        for (int it = 0; it < 48; it++) {
            final double nx2 = (tr - cxx) * vx - cxy * vy - cxz * vz;
            final double ny2 = -cxy * vx + (tr - cyy) * vy - cyz * vz;
            final double nz2 = -cxz * vx - cyz * vy + (tr - czz) * vz;
            final double L = Math.sqrt(nx2 * nx2 + ny2 * ny2 + nz2 * nz2);
            if (!(L > 1e-12)) break;
            vx = nx2 / L; vy = ny2 / L; vz = nz2 / L;
        }
        double d = vx * mx + vy * my + vz * mz;
        if (d < 0) { vx = -vx; vy = -vy; vz = -vz; d = -d; }
        // 细化后的平面必须仍然"朝下 + 垂距可信"，否则宁可回退
        if (vy > -GROUND_COS) return 0f;
        if (!(d >= GROUND_MIN_D && d <= GROUND_MAX_D)) return 0f;

        return (float) (d / camH);
    }

    private static float[] gp;

    /** 残差的稳健尺度（MAD），按 1/4 采样估，不存全量数组。 */
    private static double madSigma(float[] inv, Raycast rc, int w, float s,
                                  boolean dense, int rs, int rcw, int lim) {
        if (scr == null || scr.length < (lim / 4 + 8)) scr = new float[lim / 4 + 8];
        int n = 0;
        for (int i = 0; i < lim; i += 4) {
            final int j = dense ? i : ((i / w) / rs) * rcw + (i % w) / rs;
            if (j < 0 || j >= rc.depth.length || j >= rc.hit.length) continue;
            if (!rc.hit[j]) continue;
            final float a = inv[i];
            if (!(a > INV_MIN)) continue;
            final float z = rc.depth[j];
            if (!(z >= Z_MIN && z <= Z_MAX)) continue;
            scr[n++] = (float) ((float) s * a - 1.0 / z);
        }
        if (n < 16) return 0;
        float[] sub = scr;
        java.util.Arrays.sort(sub, 0, n);
        double med = sub[n / 2];
        for (int i = 0; i < n; i++) sub[i] = (float) Math.abs(sub[i] - med);
        java.util.Arrays.sort(sub, 0, n);
        return sub[n / 2];
    }

    private static float[] scr;

    /**
     * {@code Z = 1/(s·inv)} —— 把逆深度折成米制深度。
     *
     * <p>越界（z&lt;0.3 或 z&gt;16）与无效输入一律写 <b>0</b>。
     * <b>绝不能写 NaN / Inf</b>：TSDF 的 {@code sdf=wavg·t·…} 会把 NaN 存进体素，
     * 并且 {@code 1/(0·inv)} 出来的 Inf 会让权重累加变 NaN，整块地图从此报废（"毒掉 TSDF"）。
     *
     * @param inv 逆深度（长度 w·h）
     * @param s   尺度；&lt;=0 / NaN / Inf 时视为失败，整幅置 0
     * @param dst 输出深度（米），可以被 inv 复用
     */
    static void toDepth(float[] inv, float s, float[] dst) {
        if (dst == null) return;
        if (inv == null) { Arrays.fill(dst, 0f); return; }
        // s 不可用 ⇒ 整幅置 0。否则 1/(0·inv) = Inf 会顺着 integrate 一路毒进体素
        if (!(s > 0) || s == Float.POSITIVE_INFINITY) { Arrays.fill(dst, 0f); return; }

        final int n = Math.min(inv.length, dst.length);
        for (int i = 0; i < n; i++) {
            final float a = inv[i];
            if (!(a > INV_MIN)) { dst[i] = 0f; continue; }
            final float z = 1f / (s * a);
            // 只在这里放行 [0.3, 16]：两端越界（以及 Inf / NaN）全部落 0
            dst[i] = (z >= 0.3f && z <= 16f) ? z : 0f;
        }
        // dst 比 inv 长（正常不会）时尾巴也要清 0 —— 绝不留上一帧的陈旧值/NaN
        for (int i = n; i < dst.length; i++) dst[i] = 0f;
    }
}
