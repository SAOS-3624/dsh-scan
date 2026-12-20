package com.dsh.scan;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.FileWriter;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;

/**
 * **用外部位姿（纹理 SfM）融合单目深度** —— 2026-12-14。
 *
 * <p>为什么必须要有这个工具：{@link FuseOnly} 只能吃录制里 `out` 的位姿（= 手机 ICP 当场
 * 认为的），而 {@link Replay} 重跑 ICP 又会把位姿再算一遍 —— 两条路都以单目深度为输入，
 * 于是"位姿错"和"深度错"永远分不开。`tools/sfm_ba.py` 给出了一条**完全不吃深度**的轨迹
 * （SIFT + 本质矩阵 + 旋转平均 + 深度线性平移 + 位姿图，重投影 0.36 px），
 * 本工具把它接回地图：位姿固定，只让深度进来。
 *
 * <p>第二个作用更重要：**逐帧深度仿射自校正**（交接 §5.2）。
 * 位姿一旦可信，"同一块表面被多帧看到"就变成可用信息：
 * <ol>
 *   <li>用当前位姿把地图 raycast 成每帧的预测深度 `pred`；</li>
 *   <li>对该帧的实测深度跟 `pred` 拟合一条稳健直线 `d_raw ≈ a·pred + b`（IRLS + 3σ）；</li>
 *   <li>反向修正 `d_corr = (d_raw − b)/a`，重新融合；</li>
 *   <li>迭代 2~3 轮。</li>
 * </ol>
 * 以前这一步做不出来，因为位姿本身由深度推出来 —— 修深度 = 改位姿 = 改地图，三件事互相咬。
 *
 * <p>用法：
 * <pre>
 *   java -cp .tmp/replay/out com.dsh.scan.FuseSfm &lt;录制目录&gt; --poses poses-sfm.csv \
 *        [--voxel 0.02] [--trunc 0.05] [--stride 1] [--iters 3] [--minw 2] [--out map]
 * </pre>
 * 输出：`--out` 指定的前缀 + `.pts`（点云二进制，见 {@code tools/fsf_view.py}）
 *       + `.frames.csv`（每帧的 a/b 与拟合点数，用来判"哪几帧深度不可信"）。
 */
final class FuseSfm {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) {
            System.out.println("用法: FuseSfm <录制目录> --poses <csv> [--voxel 0.02] [--trunc 0.05]"
                    + " [--stride 1] [--iters 3] [--minw 2] [--out 前缀] [--maxdepth 2.5]"
                    + " [--noaffine] [--dumpat k1,k2]");
            return;
        }
        final File dir = new File(a[0]);
        String posesPath = null, outPrefix = null;
        float voxel = 0.02f, trunc = 0.05f, maxDepth = 1.2f;
        int stride = 1, iters = 3, minW = 2, kFrom = 0, kTo = 1 << 30;
        String depthNpy = null;
        float gscale = 1f;
        boolean affine = true;
        for (int i = 1; i < a.length; i++) {
            if ("--poses".equals(a[i]) && i + 1 < a.length) posesPath = a[++i];
            else if ("--voxel".equals(a[i]) && i + 1 < a.length) voxel = Float.parseFloat(a[++i]);
            else if ("--trunc".equals(a[i]) && i + 1 < a.length) trunc = Float.parseFloat(a[++i]);
            else if ("--stride".equals(a[i]) && i + 1 < a.length) stride = Integer.parseInt(a[++i]);
            else if ("--iters".equals(a[i]) && i + 1 < a.length) iters = Integer.parseInt(a[++i]);
            else if ("--minw".equals(a[i]) && i + 1 < a.length) minW = Integer.parseInt(a[++i]);
            else if ("--maxdepth".equals(a[i]) && i + 1 < a.length) maxDepth = Float.parseFloat(a[++i]);
            else if ("--out".equals(a[i]) && i + 1 < a.length) outPrefix = a[++i];
            else if ("--from".equals(a[i]) && i + 1 < a.length) kFrom = Integer.parseInt(a[++i]);
            else if ("--to".equals(a[i]) && i + 1 < a.length) kTo = Integer.parseInt(a[++i]);
            else if ("--depthnpy".equals(a[i]) && i + 1 < a.length) depthNpy = a[++i];
            else if ("--scale".equals(a[i]) && i + 1 < a.length) gscale = Float.parseFloat(a[++i]);
            else if ("--noaffine".equals(a[i])) affine = false;
        }
        if (outPrefix == null) outPrefix = new File(dir, "fusesfm").getPath();

        // ── meta ──
        int n = 0;
        float invScale = 20000f;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                final int eq = ln.indexOf('=');
                if (eq < 0) continue;
                final String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("invScale".equals(k)) invScale = Float.parseFloat(v);
            }
        }
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }
        float cx = Rec.metaF(dir, "cx", 0f), cy = Rec.metaF(dir, "cy", 0f);
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // ── poses.csv（k, R9（world←camera）, t3（相机中心，米））──
        final HashMap<Integer, float[]> pose = new HashMap<>();
        if (posesPath != null) {
            try (BufferedReader r = new BufferedReader(new FileReader(posesPath))) {
                r.readLine();
                String ln;
                while ((ln = r.readLine()) != null) {
                    final String[] c = ln.split(",");
                    if (c.length < 13) continue;
                    final float[] p = new float[16];
                    for (int i = 0; i < 9; i++) {
                        // 行优先 3×3 → 4×4 的前三行前三列
                        final int rr = i / 3, cc = i % 3;
                        p[rr * 4 + cc] = Float.parseFloat(c[1 + i].trim());
                    }
                    /**
                     * 🔴 **相机系约定转换**（必做，否则地图会被各帧按各自朝向"扭"一遍）。
                     *
                     * `sfm_ba.py` 输出的是 OpenCV 系（x 右 / **y 下** / z 前）；
                     * {@link Tsdf#integrate} 里写死 {@code vv = (cy − v)/f}，即 **y 上**。
                     * 直接喂的话，每帧的云会绕自己的 x 轴镜像一次 —— 而镜像与 R 有关，
                     * 不是全局刚体变换，多帧叠起来必然糊成一团（实测包围盒 2.6×3.0×3.3 m）。
                     *
                     * 转换就是右乘 `S = diag(1,−1,1)`：`D = R·S·(uu,vv,1) = R·(uu,−vv,1)`
                     * 而 `−vv = (v−cy)/f` 正是 OpenCV 的 y。S 的 det = −1，所以 R·S 不是
                     * 旋转矩阵 —— 这里**有意为之**，Tsdf 只是拿它当三个基向量用，不要求正交性。
                     * 相机中心 t 不受影响（同一个点）。
                     */
                    // 第二列（R01,R11,R21）取负。R9 行优先：R01=i1→p[1]、R11=i4→p[5]、R21=i7→p[9]
                    p[1] = -p[1];
                    p[5] = -p[5];
                    p[9] = -p[9];
                    p[3] = Float.parseFloat(c[10].trim()) * gscale;
                    p[7] = Float.parseFloat(c[11].trim()) * gscale;
                    p[11] = Float.parseFloat(c[12].trim()) * gscale;
                    p[15] = 1f;
                    pose.put(Integer.parseInt(c[0].trim()), p);
                }
            }
        }
        if (pose.isEmpty()) { System.out.println("没读到位姿（--poses）"); return; }

        // ── frames.csv / inv ──
        final ArrayList<Float> fs = new ArrayList<>();
        final ArrayList<Float> sc = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                final String[] c = ln.split(",", -1);
                if (c.length < 12) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                sc.add(Float.parseFloat(c[9].trim()));       // s：inv → 深度
            }
        }
        // 颜色（色号让"图对不对"一眼就能看：黑显示器、金发手办、蓝色收纳箱）
        final java.io.File rgbFile = new java.io.File(dir, "rgb.u16");
        final byte[] rgb565 = rgbFile.isFile() ? Rec.readAll(rgbFile) : null;
        final int[] rgb = new int[n * n];
        final byte[] grayAll = new byte[0];
        if (rgb565 == null) System.out.println("  ⚠ 没有 rgb.u16 ⇒ 地图只有灰度");
        final boolean f32 = Rec.hasF32(dir);
        final byte[] all = Rec.invBytes(dir);
        final int nf = Math.min(Math.min(Rec.framesIn(all, n, f32), fs.size()), pose.size());
        System.out.printf(Locale.US, "录制 %s：%d 帧，位姿 %d 个，体素 %.3f / 截断 %.3f，步长 %d%n",
                dir.getName(), nf, pose.size(), voxel, trunc, stride);

        // 外部深度：**裸 float32**（nf×n×n，小端，米）。npy 的头部解析太脆，先在 Python 里 tofile。
        byte[] dnpy = null;
        if (depthNpy != null) {
            final byte[] b = Rec.readAll(new File(depthNpy));
            if (b.length >= n * n * 4 * nf) {
                dnpy = b;
                System.out.printf(Locale.US, "  深度源：%s（%d 帧 float32，米）×%.2f%n",
                        new File(depthNpy).getName(), b.length / (n * n * 4), gscale);
            } else {
                System.out.printf(Locale.US, "  ⚠ --depthnpy 长度不够（%d < %d），退回 inv%n",
                        b.length, n * n * 4 * nf);
            }
        }
        final float[] inv = new float[n * n];
        final float[] depth = new float[n * n];
        // 逐帧仿射：d_corr = (d_raw − b)/a；初值恒等
        final float[] afA = new float[nf], afB = new float[nf];
        for (int k = 0; k < nf; k++) { afA[k] = 1f; afB[k] = 0f; }

        Cloud c = null;
        Tsdf tsdf = null;
        for (int it = 0; it < Math.max(1, iters); it++) {
            tsdf = new Tsdf(voxel, trunc, 4000);
            int fused = 0;
            for (int k = Math.max(0, kFrom); k < Math.min(nf, kTo + 1); k++) {
                final float[] P = pose.get(k);
                if (P == null) { continue; }
                Rec.readInv(all, f32, n, k, invScale, inv);
                final float s = sc.get(k);
                if (!(s > 1e-6f)) continue;
                if (dnpy != null) {
                    final int base = k * n * n * 4;
                    for (int i = 0; i < n * n; i++) {
                        final int p4 = base + i * 4;
                        final float v = Float.intBitsToFloat((dnpy[p4] & 0xff) | ((dnpy[p4 + 1] & 0xff) << 8)
                                | ((dnpy[p4 + 2] & 0xff) << 16) | ((dnpy[p4 + 3] & 0xff) << 24));
                        final float d = v * gscale;
                        depth[i] = (d > 0.05f && d < maxDepth) ? d : 0f;
                    }
                } else {
                    for (int i = 0; i < n * n; i++) {
                        depth[i] = inv[i] > 1e-5f ? 1f / (s * inv[i]) : 0f;
                    }
                }
                if (afA[k] > 1e-3f) {
                    for (int i = 0; i < n * n; i++) {
                        if (depth[i] <= 0f) continue;
                        final float d = (depth[i] - afB[k]) / afA[k];
                        depth[i] = (d > 0.10f && d < maxDepth) ? d : 0f;
                    }
                }
                fillRgb(rgb565, k, n, rgb);
                tsdf.integrate(depth, n, n, fs.get(k), cx, cy, P, stride,
                        rgb565 != null ? rgb : null, null);
                fused++;
            }
            c = tsdf.extract(600000, minW);
            if (c.n < 2000) c = tsdf.extract(600000, 1);
            System.out.printf(Locale.US, "  第 %d 轮：融合 %d 帧 / %d 块 / %d 点%n",
                    it + 1, fused, tsdf.blockCount(), c.n);
            if (!affine || it == Math.max(1, iters) - 1) break;
            // ── 逐帧仿射自校正 ──
            int upd = 0;
            final StringBuilder csvb = new StringBuilder("k,a,b,n,medMm,predMm\n");
            float worst = 0f;
            for (int k = Math.max(0, kFrom); k < Math.min(nf, kTo + 1); k++) {
                final float[] P = pose.get(k);
                if (P == null) continue;
                Rec.readInv(all, f32, n, k, invScale, inv);
                final float s = sc.get(k);
                if (!(s > 1e-6f)) continue;
                Raycast rc = tsdf.raycast(P, fs.get(k), cx, cy, n, n, 6f, 2);
                // 收集 (pred, raw)
                int m = 0;
                final float[] pr = new float[n * n], rw = new float[n * n];
                for (int v = 0; v < n; v += 2) {
                    for (int u = 0; u < n; u += 2) {
                        final int i = v * n + u;
                        if (!rc.hit[i]) continue;
                        final float p = rc.depth[i];
                        if (!(p > 0.15f && p < maxDepth)) continue;
                        if (!(inv[i] > 1e-5f)) continue;
                        final float d = 1f / (s * inv[i]);
                        if (!(d > 0.15f && d < maxDepth)) continue;
                        pr[m] = p; rw[m] = d; m++;
                    }
                }
                if (m < 120) { csvb.append(k).append(',').append(afA[k]).append(',').append(afB[k])
                        .append(",0,0,0\n"); continue; }
                float aa = 1f, bb = 0f;
                for (int r = 0; r < 5; r++) {
                    // 加权最小二乘 raw = a*pred + b，权 = 1/(1+(res/2σ)²)
                    double sw = 0, sp = 0, sr = 0, spp = 0, spr = 0;
                    for (int i = 0; i < m; i++) {
                        final double e = rw[i] - (aa * pr[i] + bb);
                        final double w = 1.0;
                        sw += w; sp += w * pr[i]; sr += w * rw[i];
                        spp += w * pr[i] * pr[i]; spr += w * pr[i] * rw[i];
                    }
                    final double den = sw * spp - sp * sp;
                    if (Math.abs(den) < 1e-9) break;
                    final double na = (sw * spr - sp * sr) / den;
                    final double nb = (sr - na * sp) / sw;
                    // 用残差做硬截断（比 Huber 更狠，抗"整片墙对错位"）
                    double[] res = new double[m];
                    double med = 0;
                    for (int i = 0; i < m; i++) res[i] = Math.abs(rw[i] - (na * pr[i] + nb));
                    final double[] tmp = res.clone();
                    java.util.Arrays.sort(tmp);
                    med = tmp[m / 2];
                    if (med < 1e-6) { aa = (float) na; bb = (float) nb; break; }
                    final double lim = Math.max(0.03, 2.5 * med);
                    double sw2 = 0, sp2 = 0, sr2 = 0, spp2 = 0, spr2 = 0;
                    for (int i = 0; i < m; i++) {
                        if (res[i] > lim) continue;
                        final double w = 1.0;
                        sw2 += w; sp2 += w * pr[i]; sr2 += w * rw[i];
                        spp2 += w * pr[i] * pr[i]; spr2 += w * pr[i] * rw[i];
                    }
                    final double d2 = sw2 * spp2 - sp2 * sp2;
                    if (Math.abs(d2) < 1e-9) break;
                    aa = (float) ((sw2 * spr2 - sp2 * sr2) / d2);
                    bb = (float) ((sr2 - aa * sp2) / sw2);
                }
                // 保险：离谱的仿射不采纳（否则一帧就能把地图搞烂）
                /**
                 * 🔴 门限原来写 (0.60, 1.60)，**把真正该修的帧全拒了**（实测 74 帧只更新 29 帧）。
                 * 依据：用 SfM 三角化点当真值量"单目/SfM 深度比"，这一段跨帧从 **1.56 摆到 3.13
                 * （2.01 倍）**，而归一到中位数后需要的 a 落在 **0.53~1.07** —— 下界 0.60 正好把
                 * 最需要修的那几帧挡在外面。现在放到 (0.35, 2.5)，同时仍卡 |b| < 0.8 m
                 * （深度是正值、量程 0.2~1.5 m，偏置超过 0.8 m 一定是拟合跑飞）。
                 */
                if (!(aa > 0.35f && aa < 2.50f) || Math.abs(bb) > 0.8f) {
                    csvb.append(k).append(',').append(afA[k]).append(',').append(afB[k])
                            .append(",0,0,0\n");
                    continue;
                }
                afA[k] = aa; afB[k] = bb; upd++;
                // 诊断：拟合后残差中位（mm）
                double[] rr = new double[m];
                for (int i = 0; i < m; i++) rr[i] = Math.abs(rw[i] - (aa * pr[i] + bb));
                java.util.Arrays.sort(rr);
                csvb.append(k).append(',').append(String.format(Locale.US, "%.4f", aa)).append(',')
                        .append(String.format(Locale.US, "%.4f", bb)).append(',').append(m).append(',')
                        .append(String.format(Locale.US, "%.1f", rr[m / 2] * 1000)).append(',')
                        .append(String.format(Locale.US, "%.1f", pr[m / 2] * 1000)).append('\n');
            }
            System.out.printf(Locale.US, "  深度仿射：更新 %d/%d 帧%n", upd, nf);
            try (BufferedWriter w = new BufferedWriter(new FileWriter(outPrefix + ".frames.csv"))) {
                w.write(csvb.toString());
            }
        }

        // ── 报告 ──
        float lo0 = Float.MAX_VALUE, hi0 = -Float.MAX_VALUE, lo1 = Float.MAX_VALUE, hi1 = -Float.MAX_VALUE,
                lo2 = Float.MAX_VALUE, hi2 = -Float.MAX_VALUE;
        for (int i = 0; i < c.n; i++) {
            lo0 = Math.min(lo0, c.x[i]); hi0 = Math.max(hi0, c.x[i]);
            lo1 = Math.min(lo1, c.y[i]); hi1 = Math.max(hi1, c.y[i]);
            lo2 = Math.min(lo2, c.z[i]); hi2 = Math.max(hi2, c.z[i]);
        }
        System.out.printf(Locale.US, "包围盒 x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f] 米（尺寸 %.2f×%.2f×%.2f）%n",
                lo0, hi0, lo1, hi1, lo2, hi2, hi0 - lo0, hi1 - lo1, hi2 - lo2);
        report(c, -1, 0);    // 朝 −z 竖面
        report(c, +1, 0);    // 朝 +x 竖面
        report(c, 0, 1);     // 水平面

        // ── 落盘：FSF1 点云 ──
        try (DataOutputStream o = new DataOutputStream(
                new java.io.BufferedOutputStream(new FileOutputStream(outPrefix + ".pts")))) {
            o.writeBytes("FSF1");
            o.writeInt(c.n);
            for (int i = 0; i < c.n; i++) { o.writeFloat(c.x[i]); o.writeFloat(c.y[i]); o.writeFloat(c.z[i]); }
            for (int i = 0; i < c.n; i++) { o.writeFloat(c.nx[i]); o.writeFloat(c.ny[i]); o.writeFloat(c.nz[i]); }
            for (int i = 0; i < c.n; i++) {
                final int v = c.col == null ? 0x808080 : c.col[i];
                o.writeByte((v >> 16) & 0xff); o.writeByte((v >> 8) & 0xff); o.writeByte(v & 0xff);
            }
        }
        System.out.println("已写 " + outPrefix + ".pts（" + c.n + " 点）");
    }

    /** 按法向挑最大簇，3σ 迭代后报 RMS / 倾角（与 Replay / FuseOnly 同一套口径）。 */
    private static void report(Cloud c, int sign, int axis) {
        final ArrayList<float[]> pts = new ArrayList<>();
        for (int i = 0; i < c.n; i++) {
            final float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            final float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            final boolean ok = axis == 1 ? Math.abs(ny / nn) > 0.92f
                    : (sign > 0 ? nx / nn > 0.92f : nz / nn < -0.92f);
            if (ok) pts.add(new float[]{c.x[i], c.y[i], c.z[i]});
        }
        final String name = axis == 1 ? "水平面" : (sign > 0 ? "朝+x 竖面" : "朝−z 竖面");
        if (pts.size() < 200) { System.out.printf(Locale.US, "  %-10s 点太少(%d)%n", name, pts.size()); return; }
        final int key = axis == 1 ? 1 : 2;
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (float[] p : pts) { final float d = p[key]; lo = Math.min(lo, d); hi = Math.max(hi, d); }
        final int NB = 40;
        final float w = (hi - lo) / NB;
        if (w > 1e-5f) {
            final int[] h = new int[NB + 1];
            for (float[] p : pts) h[Math.max(0, Math.min(NB, (int) ((p[key] - lo) / w)))]++;
            int best = 0;
            for (int b = 1; b <= NB; b++) if (h[b] > h[best]) best = b;
            final float ctr = lo + (best + 0.5f) * w, tol = Math.max(0.06f, w * 1.5f);
            final ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(p[key] - ctr) <= tol) keep.add(p);
            if (keep.size() >= 200) pts.clear();
            if (keep.size() >= 200) pts.addAll(keep);
        }
        double[] pl = fit(pts, key);
        for (int it = 0; it < 3; it++) {
            final double lim = 3 * pl[3];
            final ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(res(p, pl, key)) <= lim) keep.add(p);
            if (keep.size() < 200 || keep.size() == pts.size()) break;
            pts.clear();
            pts.addAll(keep);
            pl = fit(pts, key);
        }
        System.out.printf(Locale.US, "  %-10s RMS %6.1f mm / 倾斜 %4.1f° / %,d 点%n",
                name, pl[3] * 1000, pl[4], pts.size());
    }

    /** rgb.u16（RGB565 小端）→ 0xAARRGGBB。与 {@code Refilter.fillRgb} 同一份口径。 */
    private static void fillRgb(byte[] rgb565, int k, int n, int[] rgb) {
        if (rgb565 == null) return;
        final int b2 = k * n * n * 2;
        if (b2 + n * n * 2 > rgb565.length) return;
        for (int i = 0; i < n * n; i++) {
            final int v = (rgb565[b2 + i * 2] & 0xff) | ((rgb565[b2 + i * 2 + 1] & 0xff) << 8);
            final int r = ((v >> 11) & 0x1f) * 255 / 31;
            final int g = ((v >> 5) & 0x3f) * 255 / 63;
            final int bl = (v & 0x1f) * 255 / 31;
            rgb[i] = 0xff000000 | (r << 16) | (g << 8) | bl;
        }
    }

    /** 平面写成 `p[key] = a·x + b·v + c`：水平面用 v=z（不能拿 y 当自变量，会退化），其余用 v=y。 */
    private static double res(float[] p, double[] pl, int key) {
        final double v = key == 1 ? p[2] : p[1];
        final double pred = pl[0] * p[0] + pl[1] * v + pl[2];
        return p[key] - pred;
    }

    private static double[] fit(ArrayList<float[]> pts, int key) {
        double sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sz = 0, sxz = 0, syz = 0;
        final int m = pts.size();
        for (float[] p : pts) {
            final double u = p[0], v = key == 1 ? p[2] : p[1], t = p[key];
            sxx += u * u; sxy += u * v; syy += v * v; sx += u; sy += v; sz += t;
            sxz += u * t; syz += v * t;
        }
        final double det = sxx * syy - sxy * sxy;
        double a = 0, b = 0, c = sz / m;
        if (Math.abs(det) > 1e-9) {
            a = (sxz * syy - syz * sxy) / det;
            b = (syz * sxx - sxz * sxy) / det;
            c = (sz - a * sx - b * sy) / m;
        }
        double s2 = 0, maxd = 0;
        for (float[] p : pts) {
            final double pred = a * p[0] + b * (key == 1 ? p[2] : p[1]) + c;
            final double d = p[key] - pred;
            s2 += d * d;
            maxd = Math.max(maxd, Math.abs(d));
        }
        final double rms = Math.sqrt(s2 / m);
        // 倾角：平面 z = a·x + b·y + c 的法向与 +z 的夹角
        final double nn = Math.sqrt(a * a + b * b + 1);
        final double tilt = Math.toDegrees(Math.acos(Math.min(1, Math.abs(1 / nn))));
        return new double[]{a, b, c, rms, tilt};
    }
}
