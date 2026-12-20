package com.dsh.scan;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;

/**
 * 两张地图快照（{@code map-kNNNN-*.bin}，由 App 的「标记」/「停录」产生）的**体素级差分**。
 *
 * <p>它回答的正是用户那句话：「扫完一个地方，**再回去扫一次**，原来的数据就变得特别乱」——
 * 也就是"回扫**之后**，回扫**之前**那些体素被改成了什么样"。
 *
 * <p>为什么不用重放来回答：实测重放和手机**不是同一条轨迹**（shelf2：首次分叉在第 2 帧、
 * 最大位置差 350 mm），所以"重放出来的地图"和"用户看到的地图"不是一回事。
 * 快照是手机上的地图**原样拷贝**，两张一比就是结论，不依赖任何假设。
 *
 * <p>用法：
 * <pre>
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out com.dsh.scan.MapDiff &lt;A.bin&gt; &lt;B.bin&gt;
 *   # A = 回扫前（标记点），B = 回扫后 / 最终
 * </pre>
 *
 * <p>输出三件事：
 * <ol>
 *   <li><b>体素账</b>：A 里有数据的体素，在 B 里是没了 / 权重掉了 / 表面被拖走了多少；</li>
 *   <li><b>已建立表面（w ≥ 24）被拖动的分布</b> —— "老数据被弄乱"的直接量；</li>
 *   <li><b>同一批平面在 A / B 里的 RMS</b>（用 Tsdf.extract，口径与 Replay 一致）。</li>
 * </ol>
 */
final class MapDiff {

    private static final int BVOX = Tsdf.BVOX;
    private static final float SDF_SCALE = Tsdf.SDF_SCALE;
    /** "已建立"的权重下限：与 Tsdf.holdMinW 同一个语义（被十几帧确认过）。 */
    private static final int EST_W = 24;

    /** 一块的原始体素。 */
    private static final class Blk {
        int bx, by, bz;
        short[] sdf = new short[BVOX];
        byte[] w = new byte[BVOX];
        byte[] q = new byte[BVOX];
    }

    public static void main(String[] a) throws Exception {
        if (a.length < 2) {
            System.out.println("用法: MapDiff <回扫前.bin> <回扫后.bin>");
            return;
        }
        final File fa = new File(a[0]), fb = new File(a[1]);
        final float[] ha = Tsdf.peekMapHeader(fa), hb = Tsdf.peekMapHeader(fb);
        System.out.printf(Locale.US, "A = %s（voxel %.3f / trunc %.3f / frame %d / %d 块）%n",
                fa.getName(), ha[0], ha[1], (int) ha[2], (int) ha[3]);
        System.out.printf(Locale.US, "B = %s（voxel %.3f / trunc %.3f / frame %d / %d 块）%n",
                fb.getName(), hb[0], hb[1], (int) hb[2], (int) hb[3]);
        if (Math.abs(ha[0] - hb[0]) > 1e-6f || Math.abs(ha[1] - hb[1]) > 1e-6f) {
            System.out.println("  ⚠ 两张图的 voxel/trunc 不一样，sdf 的米制含义不同，位移数字不可比");
        }
        final float trunc = ha[1];

        final HashMap<Long, Blk> A = load(fa), B = load(fb);

        // ── ① 体素账 ──
        long aLive = 0, bLive = 0, destroyed = 0, created = 0, wDrop = 0, wDropEst = 0;
        long estAll = 0, estDestroyed = 0;
        double estMoveSum = 0; float estMoveMax = 0;
        long estMoved1cm = 0, estMoved3cm = 0;
        // A 里贴近零交叉的体素（= 用户**看得见的那层面**）在 B 里被拖了多少
        long surfN = 0, surfGone = 0;
        double surfMoveSum = 0; float surfMoveMax = 0;
        long surfMoved1cm = 0, surfMoved3cm = 0;
        // 逐块统计，找"哪一块被毁得最狠"
        final HashMap<Long, double[]> blkStat = new HashMap<>();

        for (java.util.Map.Entry<Long, Blk> e : A.entrySet()) {
            final Blk ba = e.getValue();
            final Blk bb = B.get(e.getKey());
            double[] st = blkStat.get(e.getKey());
            if (st == null) { st = new double[4]; blkStat.put(e.getKey(), st); }
            for (int i = 0; i < BVOX; i++) {
                final int wa = ba.w[i] & 0xff;
                if (wa == 0) continue;
                aLive++;
                final boolean est = wa >= EST_W;
                if (est) estAll++;
                final boolean surf = Math.abs(ba.sdf[i]) <= 0.5f * SDF_SCALE;   // 离零交叉半截断以内
                final int wb = bb == null ? 0 : (bb.w[i] & 0xff);
                if (wb == 0) {
                    destroyed++;
                    if (est) { estDestroyed++; st[1]++; }
                    if (surf) surfGone++;
                    continue;
                }
                if (wb < wa) {
                    wDrop++;
                    if (est) { wDropEst++; st[2]++; }
                }
                // 表面位移（米）：两个快照的 sdf 都是"归一化 × trunc"
                final float mv = Math.abs(bb.sdf[i] - ba.sdf[i]) / SDF_SCALE * trunc;
                if (est) {
                    estMoveSum += mv;
                    if (mv > estMoveMax) estMoveMax = mv;
                    if (mv > 0.01f) estMoved1cm++;
                    if (mv > 0.03f) estMoved3cm++;
                    st[0] += mv; st[3]++;
                }
                if (surf) {
                    surfN++;
                    surfMoveSum += mv;
                    if (mv > surfMoveMax) surfMoveMax = mv;
                    if (mv > 0.01f) surfMoved1cm++;
                    if (mv > 0.03f) surfMoved3cm++;
                }
            }
        }
        for (Blk bb : B.values()) {
            for (int i = 0; i < BVOX; i++) if ((bb.w[i] & 0xff) != 0) bLive++;
        }
        for (Blk ba : A.values()) {
            for (int i = 0; i < BVOX; i++) {
                if ((ba.w[i] & 0xff) != 0) continue;
                final Blk bb = B.get(key(ba.bx, ba.by, ba.bz));
                if (bb != null && (bb.w[i] & 0xff) != 0) created++;
            }
        }

        System.out.printf(Locale.US, "%n① 体素账%n");
        System.out.printf(Locale.US, "  A 有数据 %d / B 有数据 %d / 新建 %d%n", aLive, bLive, created);
        System.out.printf(Locale.US, "  **被抹掉**（A 有 → B 没了）%d（其中已建立的 %d）%n", destroyed, estDestroyed);
        System.out.printf(Locale.US, "  权重被削（A 有 → B 变小）%d（其中已建立的 %d）%n", wDrop, wDropEst);

        System.out.printf(Locale.US, "%n② 已建立的表面（w ≥ %d）被拖动%n", EST_W);
        System.out.printf(Locale.US, "  样本 %d（其中被抹掉 %d）%n", estAll, estDestroyed);
        if (estAll - estDestroyed > 0) {
            final long n = estAll - estDestroyed;
            System.out.printf(Locale.US, "  平均位移 %.2f mm / 最大 %.1f mm%n",
                    estMoveSum / n * 1000, estMoveMax * 1000);
            System.out.printf(Locale.US, "  位移 >1 cm 的有 %d（%.1f%%）/ >3 cm 的有 %d（%.1f%%）%n",
                    estMoved1cm, 100.0 * estMoved1cm / n, estMoved3cm, 100.0 * estMoved3cm / n);
        }
        System.out.printf(Locale.US, "%n   贴近零交叉的体素（用户真正看得见的那层面）%n");
        System.out.printf(Locale.US, "  样本 %d（其中被抹掉 %d）%n", surfN, surfGone);
        if (surfN - surfGone > 0) {
            final long n = surfN - surfGone;
            System.out.printf(Locale.US, "  平均位移 %.2f mm / 最大 %.1f mm / >1 cm %d（%.1f%%）/ >3 cm %d（%.1f%%）%n",
                    surfMoveSum / n * 1000, surfMoveMax * 1000,
                    surfMoved1cm, 100.0 * surfMoved1cm / n, surfMoved3cm, 100.0 * surfMoved3cm / n);
        }

        // ── ③ 被毁得最狠的 10 块（定位用）──
        ArrayList<java.util.Map.Entry<Long, double[]>> list =
                new ArrayList<>(blkStat.entrySet());
        list.sort((x, y) -> Double.compare(y.getValue()[1] * 10 + y.getValue()[0],
                x.getValue()[1] * 10 + x.getValue()[0]));
        System.out.printf(Locale.US, "%n③ 受损最重的块（块坐标 → 已建立体素: 被抹掉 / 权重被削 / 平均位移 mm）%n");
        int shown = 0;
        for (java.util.Map.Entry<Long, double[]> e : list) {
            final double[] st = e.getValue();
            if (st[3] < 1 && st[1] < 1) continue;
            final long k = e.getKey();
            System.out.printf(Locale.US, "  (%d,%d,%d)  n=%d  抹掉 %d  削权 %d  平均位移 %.2f mm%n",
                    bx(k), by(k), bz(k), (int) st[3], (int) st[1], (int) st[2],
                    st[3] > 0 ? st[0] / st[3] * 1000 : 0);
            if (++shown >= 10) break;
        }

        // ── ④ 两张图各自的平面 RMS（同一口径）──
        System.out.printf(Locale.US, "%n④ 平面 RMS（同一口径；A=回扫前，B=回扫后）%n");
        for (int i = 0; i < 2; i++) {
            final File f = i == 0 ? fa : fb;
            final float[] h = i == 0 ? ha : hb;
            final Tsdf t = new Tsdf(h[0], h[1], 4000);
            t.loadMap(f);
            Cloud c = t.extract(400000, 3);
            if (c.n < 2000) c = t.extract(400000, 1);
            System.out.printf(Locale.US, "  %s: %d 点 / %d 块%n", i == 0 ? "A" : "B", c.n, t.blockCount());
            report(c, +1, 1);
            report(c, -1, 0);
            report(c, +1, 0);
        }
    }

    private static long key(int bx, int by, int bz) {
        return ((long) (bx + 2048) << 42) | ((long) (by + 2048) << 21) | (bz + 2048);
    }
    private static int bx(long k) { return (int) ((k >> 42) & 0x1fffff) - 2048; }
    private static int by(long k) { return (int) ((k >> 21) & 0x1fffff) - 2048; }
    private static int bz(long k) { return (int) (k & 0x1fffff) - 2048; }

    private static HashMap<Long, Blk> load(File f) throws IOException {
        final HashMap<Long, Blk> m = new HashMap<>();
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(new FileInputStream(f)))) {
            final byte[] magic = new byte[8];
            in.readFully(magic);
            final String mg = new String(magic, "US-ASCII");
            if (!mg.startsWith("DSHMAP1")) throw new IOException("不是 DSHMAP1：" + mg);
            in.readFloat(); in.readFloat(); in.readInt();
            final int nb = in.readInt();
            for (int b = 0; b < nb; b++) {
                final Blk k = new Blk();
                k.bx = in.readInt(); k.by = in.readInt(); k.bz = in.readInt();
                in.readInt();
                for (int i = 0; i < BVOX; i++) k.sdf[i] = in.readShort();
                in.readFully(k.w);
                in.readFully(k.q);
                m.put(key(k.bx, k.by, k.bz), k);
            }
        }
        return m;
    }

    /** 与 Replay.planeReport 同一套口径：按法向挑面 → 沿法向分箱取最大簇 → 3σ 迭代 → 报 RMS。 */
    private static void report(Cloud c, int sign, int axis) {
        ArrayList<float[]> pts = new ArrayList<>();
        for (int i = 0; i < c.n; i++) {
            final float nx = c.nx[i], ny = c.ny[i], nz = c.nz[i];
            final float nn = (float) Math.sqrt(nx * nx + ny * ny + nz * nz);
            if (!(nn > 0.5f)) continue;
            final boolean ok = axis == 1 ? Math.abs(ny / nn) > 0.92f
                    : (sign > 0 ? nx / nn > 0.92f : nz / nn < -0.92f);
            if (ok) pts.add(new float[]{c.x[i], c.y[i], c.z[i]});
        }
        final String name = axis == 1 ? "水平面" : (sign > 0 ? "朝+x 竖面" : "朝−z 竖面");
        if (pts.size() < 200) { System.out.printf(Locale.US, "    %-10s 点太少(%d)%n", name, pts.size()); return; }
        final int k = axis == 1 ? 1 : 0;
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        for (float[] p : pts) { final float d = ax(p, k); lo = Math.min(lo, d); hi = Math.max(hi, d); }
        final int NB = 40;
        final float w = (hi - lo) / NB;
        if (w > 1e-5f) {
            final int[] h = new int[NB + 1];
            for (float[] p : pts) h[Math.max(0, Math.min(NB, (int) ((ax(p, k) - lo) / w)))]++;
            int best = 0;
            for (int b = 1; b <= NB; b++) if (h[b] > h[best]) best = b;
            final float ctr = lo + (best + 0.5f) * w, tol = Math.max(0.06f, w * 1.5f);
            final ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(ax(p, k) - ctr) <= tol) keep.add(p);
            if (keep.size() >= 200) pts = keep;
        }
        double[] pl = fit(pts, k);
        for (int it = 0; it < 3; it++) {
            final double lim = 3 * pl[3];
            final ArrayList<float[]> keep = new ArrayList<>();
            for (float[] p : pts) if (Math.abs(res(p, pl, k)) <= lim) keep.add(p);
            if (keep.size() < 200 || keep.size() == pts.size()) break;
            pts = keep;
            pl = fit(pts, k);
        }
        System.out.printf(Locale.US, "    %-10s RMS %6.1f mm / 倾斜 %4.1f° / %,d 点%n",
                name, pl[3] * 1000, pl[4], pts.size());
    }

    private static float ax(float[] p, int k) { return k == 1 ? p[1] : p[2]; }

    private static double res(float[] p, double[] pl, int k) {
        final double pred = k == 1 ? pl[0] * p[0] + pl[1] * p[2] + pl[2] : pl[0] * p[0] + pl[1] * p[1] + pl[2];
        return (k == 1 ? p[1] : p[2]) - pred;
    }

    private static double[] fit(ArrayList<float[]> pts, int k) {
        double sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sz = 0, sxz = 0, syz = 0;
        final int m = pts.size();
        for (float[] p : pts) {
            final double u = p[0], v = k == 1 ? p[2] : p[1], t = k == 1 ? p[1] : p[2];
            sxx += u * u; sxy += u * v; syy += v * v; sx += u; sy += v; sz += t;
            sxz += u * t; syz += v * t;
        }
        final double det = sxx * (syy * m - sy * sy) - sxy * (sxy * m - sy * sx) + sx * (sxy * sy - syy * sx);
        if (Math.abs(det) < 1e-12) return new double[]{0, 0, 0, 0, 0};
        final double aa = (sxz * (syy * m - sy * sy) - sxy * (syz * m - sy * sz) + sx * (syz * sy - syy * sz)) / det;
        final double bb = (sxx * (syz * m - sy * sz) - sxz * (sxy * m - sy * sx) + sx * (sxy * sz - syz * sx)) / det;
        final double cc = (sxx * (syy * sz - syz * sy) - sxy * (sxy * sz - syz * sx) + sxz * (sxy * sy - syy * sx)) / det;
        double se = 0;
        for (float[] p : pts) {
            final double u = p[0], v = k == 1 ? p[2] : p[1], t = k == 1 ? p[1] : p[2];
            final double r = t - (aa * u + bb * v + cc);
            se += r * r;
        }
        return new double[]{aa, bb, cc, Math.sqrt(se / m), Math.toDegrees(Math.atan(Math.hypot(aa, bb)))};
    }
}
