package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.Locale;

/**
 * **只做融合、不做 ICP**：用录制里记录的位姿把这些帧直接融进一张 TSDF，然后量面厚。
 *
 * <p>为什么要这个工具：真机上"木板厚度 48~57 mm"这个数字，可能来自三处
 * （① 网络深度噪声、② 融合算法没真正平均、③ 位姿误差）。用 `push()` 重放时这三者
 * 绑在一起，永远说不清是谁。这里**跳过跟踪**，直接用录制里 `out` 的位姿融合 ⇒
 * 位姿是"当时管线认为的"，但至少**不再由 ICP 现场生成**，而且可以换成任何别的位姿做对照。
 *
 * <p>判读方式：
 * <ul>
 *   <li>用录制位姿融合，板厚仍然几十 mm ⇒ 问题在**噪声或融合**；</li>
 *   <li>板厚明显变薄 ⇒ 问题在**位姿**（ICP 每帧的修正把面推来推去）。</li>
 * </ul>
 *
 * <p>用法：`java -cp <out> com.dsh.scan.FuseOnly <录制目录> [--minw N]`
 */
final class FuseOnly {

    public static void main(String[] a) throws Exception {
        if (a.length < 1) { System.out.println("用法: FuseOnly <录制目录> [--minw N]"); return; }
        final File dir = new File(a[0]);
        int minW = 3;
        /**
         * `--all`：**不按 tag 跳帧**，和手机实际做的一样。
         *
         * 🔴 为什么需要：手机上 `tag=跳·离谱` 的帧**照样融合了**（那道"物理不可能"闸在弃帧
         * 决策之后才执行，只改了标签）。而这个工具原来按 `tag.startsWith("跳")` 跳过它们 ——
         * 于是"用录制位姿融合"量出来的地图，和用户手机上真正看到的地图**不是同一个东西**。
         * 交接文档里"30 帧 58.7 mm / 末 8 帧 4.0 mm"那些结论都是在这个偏差下量的。
         */
        boolean fuseAll = false;
        for (int i = 1; i < a.length; i++) {
            if ("--all".equals(a[i])) fuseAll = true;
            if ("--minw".equals(a[i]) && i + 1 < a.length) minW = Integer.parseInt(a[i + 1]);
        }

        int n = 0; float invScale = 20000f;
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                int eq = ln.indexOf('=');
                if (eq < 0) continue;
                String k = ln.substring(0, eq).trim(), v = ln.substring(eq + 1).trim();
                if ("w".equals(k)) n = Integer.parseInt(v);
                else if ("invScale".equals(k)) invScale = Float.parseFloat(v);
            }
        }
        if (n <= 0) { System.out.println("meta 里没有 w"); return; }

        ArrayList<float[]> outs = new ArrayList<>();
        ArrayList<Float> fs = new ArrayList<>();
        ArrayList<Float> sc = new ArrayList<>();
        ArrayList<String> tags = new ArrayList<>();
        try (BufferedReader r = new BufferedReader(new FileReader(new File(dir, "frames.csv")))) {
            r.readLine();
            String ln;
            while ((ln = r.readLine()) != null) {
                String[] c = ln.split(",", -1);
                if (c.length < 12) continue;
                fs.add(Float.parseFloat(c[2].trim()));
                outs.add(Rec.vecOrNull(c[4]));
                tags.add(c[5]);
                sc.add(Float.parseFloat(c[9].trim()));      // s：inv → 深度
            }
        }
        // 🔴 优先读 f32（原样）；只有 u16 的老录制会在这里被标出来（见 Rec 的注释）
        final boolean f32 = Rec.hasF32(dir);
        final byte[] all = Rec.invBytes(dir);
        final int nf = Math.min(Rec.framesIn(all, n, f32), outs.size());
        if (!f32) System.out.println("  ⚠ 只有 u16 量化版 inv：与手机不是同一条轨迹");
        // 🔴 主点用手机的 (n-1)/2，不是 n/2（差半个像素 ⇒ 整张图的光线都偏）
        float cx = Rec.metaF(dir, "cx", 0f), cy = Rec.metaF(dir, "cy", 0f);
        if (!(cx > 0f)) cx = (n - 1) * 0.5f;
        if (!(cy > 0f)) cy = (n - 1) * 0.5f;

        // 体素 5 cm / 截断 10 cm：与 App 一致
        Tsdf tsdf = new Tsdf(0.05f, 0.10f, 4000);
        float[] inv = new float[n * n];
        float[] depth = new float[n * n];
        int fused = 0;
        for (int k = 0; k < nf; k++) {
            Rec.readInv(all, f32, n, k, invScale, inv);
            final float s = sc.get(k);
            if (!(s > 1e-6f)) continue;
            // 深度 = 1/(s·inv)；s 是"每帧同一个尺度"（App 里首帧定标后不动）
            for (int i = 0; i < n * n; i++) depth[i] = inv[i] > 1e-5f ? 1f / (s * inv[i]) : 0f;
            // 跳过当时被判"没咬住/离谱"的帧：它们的位姿本来就不可信（对照用）
            final String tag = tags.get(k);
            if (!fuseAll && tag.startsWith("跳")) continue;
            if (outs.get(k) == null) continue;
            tsdf.integrate(depth, n, n, fs.get(k), cx, cy, outs.get(k), 2, null, null);
            fused++;
        }
        System.out.printf(Locale.US, "录制 %s: %d 帧, 融合 %d 帧（跳过被判弃的）, 块 %d%n",
                dir.getName(), nf, fused, tsdf.blockCount());

        Cloud c = tsdf.extract(400000, minW);
        if (c.n < 2000) c = tsdf.extract(400000, 1);
        System.out.printf(Locale.US, "点云 %d 点%n", c.n);
        {
            float lo0 = Float.MAX_VALUE, hi0 = -Float.MAX_VALUE, lo1 = Float.MAX_VALUE, hi1 = -Float.MAX_VALUE,
                    lo2 = Float.MAX_VALUE, hi2 = -Float.MAX_VALUE;
            for (int i = 0; i < c.n; i++) {
                lo0 = Math.min(lo0, c.x[i]); hi0 = Math.max(hi0, c.x[i]);
                lo1 = Math.min(lo1, c.y[i]); hi1 = Math.max(hi1, c.y[i]);
                lo2 = Math.min(lo2, c.z[i]); hi2 = Math.max(hi2, c.z[i]);
            }
            System.out.printf(Locale.US, "  包围盒 x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f] 米（尺寸 %.2f×%.2f×%.2f）%n",
                    lo0, hi0, lo1, hi1, lo2, hi2, hi0 - lo0, hi1 - lo1, hi2 - lo2);
        }
        report(c, +1, 1);    // 水平面
        report(c, -1, 0);    // 朝 −z 竖面（木背板）
        report(c, +1, 0);    // 朝 +x 竖面

        // 另一组：把每帧的深度**再做一次平均**（同一体素多帧加权）已经由 Tsdf 做了，
        // 这里再给一个"极端对照"——只用最后 8 帧融合，看厚度是否随帧数下降
        Tsdf t8 = new Tsdf(0.05f, 0.10f, 4000);
        int start = Math.max(0, nf - 8);
        for (int k = start; k < nf; k++) {
            if (!fuseAll && tags.get(k).startsWith("跳")) continue;
            Rec.readInv(all, f32, n, k, invScale, inv);
            final float s = sc.get(k);
            if (!(s > 1e-6f)) continue;
            for (int i = 0; i < n * n; i++) depth[i] = inv[i] > 1e-5f ? 1f / (s * inv[i]) : 0f;
            if (outs.get(k) == null) continue;
            t8.integrate(depth, n, n, fs.get(k), cx, cy, outs.get(k), 2, null, null);
        }
        Cloud c8 = t8.extract(400000, minW);
        if (c8.n < 2000) c8 = t8.extract(400000, 1);
        System.out.printf(Locale.US, "%n—— 对照：只融最后 8 帧（%d 点）——%n", c8.n);
        report(c8, -1, 0);
    }

    /** 按法向挑最大簇，3σ 迭代后报 RMS/倾角。与 Replay 里同一套口径。 */
    private static void report(Cloud c, int sign, int axis) {
        ArrayList<float[]> pts = new ArrayList<>();
        for (int i = 0; i < c.n; i++) {
            float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            boolean ok = axis == 1 ? Math.abs(ny / nn) > 0.92f
                    : (sign > 0 ? nx / nn > 0.92f : nz / nn < -0.92f);
            if (ok) pts.add(new float[]{c.x[i], c.y[i], c.z[i]});
        }
        final String name = axis == 1 ? "水平面" : (sign > 0 ? "朝+x 竖面" : "朝−z 竖面");
        if (pts.size() < 200) { System.out.printf(Locale.US, "  %-10s 点太少(%d)%n", name, pts.size()); return; }
        final int key = axis == 1 ? 1 : 0;
        // 先按"沿法向偏移"分箱，取最大簇（不然会把地面和桌面混在一起）
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (float[] p : pts) { float d = axisVal(p, key); lo = Math.min(lo, d); hi = Math.max(hi, d); }
        final int NB = 40;
        final float w = (hi - lo) / NB;
        if (w > 1e-5f) {
            int[] h = new int[NB + 1];
            for (float[] p : pts) h[Math.max(0, Math.min(NB, (int) ((axisVal(p, key) - lo) / w)))]++;
            int best = 0;
            for (int b = 1; b <= NB; b++) if (h[b] > h[best]) best = b;
            final float ctr = lo + (best + 0.5f) * w, tol = Math.max(0.06f, w * 1.5f);
            ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(axisVal(p, key) - ctr) <= tol) keep.add(p);
            if (keep.size() >= 200) pts = keep;
        }
        double[] pl = fit(pts, key);
        for (int it = 0; it < 3; it++) {
            double lim = 3 * pl[3];
            ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(res(p, pl, key)) <= lim) keep.add(p);
            if (keep.size() < 200 || keep.size() == pts.size()) break;
            pts = keep;
            pl = fit(pts, key);
        }
        System.out.printf(Locale.US, "  %-10s RMS %6.1f mm / 倾斜 %4.1f° / %,d 点%n",
                name, pl[3] * 1000, pl[4], pts.size());
    }

    private static float axisVal(float[] p, int key) { return key == 1 ? p[1] : p[2]; }

    private static double res(float[] p, double[] pl, int key) {
        final double pred = key == 1 ? pl[0] * p[0] + pl[1] * p[2] + pl[2] : pl[0] * p[0] + pl[1] * p[1] + pl[2];
        final double d = key == 1 ? p[1] : p[2];
        return d - pred;
    }

    private static double[] fit(ArrayList<float[]> pts, int key) {
        double sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sz = 0, sxz = 0, syz = 0;
        final int m = pts.size();
        for (float[] p : pts) {
            final double u = p[0], v = key == 1 ? p[2] : p[1], t = key == 1 ? p[1] : p[2];
            sxx += u * u; sxy += u * v; syy += v * v; sx += u; sy += v; sz += t;
            sxz += u * t; syz += v * t;
        }
        double det = sxx * (syy * m - sy * sy) - sxy * (sxy * m - sy * sx) + sx * (sxy * sy - syy * sx);
        if (Math.abs(det) < 1e-12) return new double[]{0, 0, 0, 0, 0};
        double aa = (sxz * (syy * m - sy * sy) - sxy * (syz * m - sy * sz) + sx * (syz * sy - syy * sz)) / det;
        double bb = (sxx * (syz * m - sy * sz) - sxz * (sxy * m - sy * sx) + sx * (sxy * sz - syz * sx)) / det;
        double cc = (sxx * (syy * sz - syz * sy) - sxy * (sxy * sz - syz * sx) + sxz * (sxy * sy - syy * sx)) / det;
        double se = 0;
        for (float[] p : pts) {
            final double u = p[0], v = key == 1 ? p[2] : p[1], t = key == 1 ? p[1] : p[2];
            final double r = t - (aa * u + bb * v + cc);
            se += r * r;
        }
        return new double[]{aa, bb, cc, Math.sqrt(se / m), Math.toDegrees(Math.atan(Math.hypot(aa, bb)))};
    }

    private static float[] vec(String s) {
        float[] v = new float[16];
        if (s == null || "-".equals(s.trim())) { v[0] = v[5] = v[10] = v[15] = 1f; return v; }
        String[] t = s.trim().split("\\s+");
        for (int i = 0; i < Math.min(16, t.length); i++) {
            try { v[i] = Float.parseFloat(t[i]); } catch (NumberFormatException ignore) { }
        }
        return v;
    }

    private static byte[] readAll(File f) throws Exception {
        try (FileInputStream in = new FileInputStream(f)) {
            byte[] b = new byte[(int) f.length()];
            int off = 0;
            while (off < b.length) {
                int r = in.read(b, off, b.length - off);
                if (r < 0) break;
                off += r;
            }
            return b;
        }
    }
}
