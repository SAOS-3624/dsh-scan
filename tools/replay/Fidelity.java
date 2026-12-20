package com.dsh.scan;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Locale;

/**
 * **保真校验：离线 `Refilter` 是不是跑出了手机当时那条轨迹**（任务 D 第 3 项，v0.11.10）。
 *
 * <p>为什么要有它：`Refilter` 的用途是"改滤波/改尺度不用重录"，整条逻辑都建立在
 * **"离线复现手机"** 这个前提上。而这个前提以前只有人的眼睛：
 * 跑一遍 `--table`，拿屏幕上 k=1 的 `corr=226mm` 和 `frames.csv` 的 `215.48` 心算一下。
 * 一旦哪天 `Refilter` 被改成"默认用 `--recpose`"或忽略了某一路输入，
 * 数字会安静地漂走，没人发现 —— 那之后所有 A/B 都是垃圾。
 *
 * <p>做法：逐帧比两个量（都与"解得好不好"直接相关，且**每帧都有值**，不依赖 fused）：
 * <ul>
 *   <li>{@code corrMm}：本帧 ICP 修正量（mm）—— 最有判别力，改任何输入它都会动；</li>
 *   <li>{@code inlier}：本帧内点率（0~1）。</li>
 * </ul>
 * 偏差超阈值就**非零退出**并打印前 5 个超差帧，可以进回归脚本。
 *
 * <h3>用法</h3>
 * <pre>
 *   # 1) 让 Refilter 把逐帧结果写成 CSV（默认关，不影响它自己的输出）
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-d com.dsh.scan.Refilter .tmp/rec/v9 \
 *        --wide 3 --clamp 0 --targetz 0.66 --clampt 1 --maxT 0.05 --colorgate 1 \
 *        --clampr 1 --maxR 1 --gyrofromimu 1 --csv .tmp/replay/fid-v9.csv
 *   # 2) 和手机 frames.csv 逐帧对拍
 *   java -Dfile.encoding=UTF-8 -cp .tmp/replay/out-d com.dsh.scan.Fidelity .tmp/rec/v9 \
 *        --ref .tmp/replay/fid-v9.csv
 * </pre>
 * 可选：{@code --corrPct 5}（相对容差，%）、{@code --corrAbs 0}（绝对容差，mm，
 * 取两者较大的那个当门限）、{@code --inlAbs 0.02}（内点率绝对容差）、
 * {@code --maxK N}（只比前 N 帧）、{@code --fusedOnly 1}（只比两边都 fused 的帧）、
 * {@code --rows 20}（明细打印多少行）。
 *
 * <h3>⚠️ 这个工具**能**说什么、**不能**说什么</h3>
 * <ul>
 *   <li><b>能</b>：`Refilter` 的输入/默认参数被改动时报警（它的 k 与手机 k 的偏差变大会立刻红）。</li>
 *   <li><b>能</b>：给出"离线与手机从第几帧开始分叉"这个数（`--maxK` 扫一下就知道）。</li>
 *   <li><b>不能</b>：它<b>不是</b>"轨迹保真度"。`Refilter` 默认用的是**自己那条轨迹**的位姿
 *       （只从录制里取陀螺旋转增量，见 `Refilter` 里那段注释），平移是它自己积的；
 *       手机则是用手机自己的位姿当先验。两者从第 1 帧起就有微小差异，ICP 是**闭环**，
 *       差异会随时间放大 ⇒ 后段偏差大是**设计如此**，不是 bug。判据只对**前若干帧**有意义
 *       （v9 实测：k=1 差 4%，k≥3 开始超 5%，见交接文档）。</li>
 *   <li><b>不能</b>：它不检查 inv/gray 的字节内容（那是 `Replay`/`IcpProbe` 的事）。</li>
 * </ul>
 */
final class Fidelity {

    public static void main(String[] a) throws Exception {
        File dir = null;
        String refPath = null, basePath = null;
        float corrPct = 5f, corrAbsMm = 0f, inlAbs = 0.02f;
        int maxK = Integer.MAX_VALUE;
        boolean fusedOnly = false;
        int rows = 10;
        for (int i = 0; i < a.length; i++) {
            if ("--ref".equals(a[i]) && i + 1 < a.length) refPath = a[++i];
            else if ("--base".equals(a[i]) && i + 1 < a.length) basePath = a[++i];
            else if ("--corrPct".equals(a[i]) && i + 1 < a.length) corrPct = Float.parseFloat(a[++i]);
            else if ("--corrAbs".equals(a[i]) && i + 1 < a.length) corrAbsMm = Float.parseFloat(a[++i]);
            else if ("--inlAbs".equals(a[i]) && i + 1 < a.length) inlAbs = Float.parseFloat(a[++i]);
            else if ("--maxK".equals(a[i]) && i + 1 < a.length) maxK = Integer.parseInt(a[++i]);
            else if ("--fusedOnly".equals(a[i]) && i + 1 < a.length) fusedOnly = "1".equals(a[++i]);
            else if ("--rows".equals(a[i]) && i + 1 < a.length) rows = Integer.parseInt(a[++i]);
            else if (a[i].startsWith("--")) {
                System.out.println("不认识的参数 " + a[i]);
                usage();
                System.exit(2);
            } else if (dir == null) dir = new File(a[i]);
        }
        if (dir == null || refPath == null) {
            usage();
            System.exit(2);
        }
        /**
         * 左边可以是手机 `frames.csv`（默认），也可以是**上一次 Refilter 的 --csv**（`--base`）。
         * 后者就是"金标准回归"：同一份代码重跑，偏差必须是 0；改了默认参数就立刻报红。
         */
        final File baseF = basePath == null ? new File(dir, "frames.csv") : new File(basePath);
        final Table phone = read(baseF);
        final Table off = read(new File(refPath));
        if (phone.n == 0) { System.out.println(baseF + " 没有帧"); System.exit(2); }
        if (off.n == 0) { System.out.println(refPath + " 没有帧（Refilter 的 --csv 输出）"); System.exit(2); }

        System.out.printf(Locale.US, "保真校验 %s%n", dir.getName());
        /** 实际会比多少帧：受 --maxK 与两份 CSV 的较短者限制。 */
        final int lim = Math.min(Math.min(phone.n, off.n),
                maxK == Integer.MAX_VALUE ? Integer.MAX_VALUE : maxK + 1);
        System.out.printf(Locale.US, "  基准 %s %d 帧 · 离线 %s %d 帧 · 对比 %d 帧%s%n",
                baseF.getName(), phone.n, new File(refPath).getName(), off.n, lim,
                maxK == Integer.MAX_VALUE ? "" : "（--maxK " + maxK + "）");

        final ArrayList<Integer> bad = new ArrayList<>();
        int n = 0;
        double maxC = 0, maxI = 0;
        int kMaxC = 0, kMaxI = 0;
        final ArrayList<Double> devC = new ArrayList<>(), devI = new ArrayList<>();
        int printed = 0;
        for (int k = 0; k < phone.n; k++) {
            if (k > maxK) break;
            // 离线索引 = 第 k 个数据行（帧号列必须对得上，否则整份 CSV 不是同一段）
            if (k >= off.n) break;
            final int pk = phone.i(k), ok = off.i(k);
            if (pk != ok) {
                System.out.printf(Locale.US, "  ✗ 第 %d 行帧号对不上（手机 %d / 离线 %d）——不是同一段录制？%n",
                        k, pk, ok);
                System.exit(2);
            }
            if (fusedOnly && !(phone.fused(k) && off.fused(k))) continue;
            if (!phone.hasC || !off.hasC) continue;
            n++;
            final float pc = phone.corr(k), oc = off.corr(k);
            final double dc = Math.abs(oc - pc);
            final double limitC = Math.max(corrAbsMm, corrPct * 0.01 * Math.abs(pc));
            final boolean hasI = phone.hasI && off.hasI;
            final float pi = hasI ? phone.inl(k) : 0f, oi = hasI ? off.inl(k) : 0f;
            final double di = hasI ? Math.abs(oi - pi) : 0;
            devC.add(dc);
            if (hasI) devI.add(di);
            if (dc > maxC) { maxC = dc; kMaxC = k; }
            if (hasI && di > maxI) { maxI = di; kMaxI = k; }
            final boolean vc = dc > limitC, vi = hasI && di > inlAbs;
            if (vc || vi) bad.add(k);
            if (printed < rows) {
                printed++;
                System.out.printf(Locale.US,
                        "  %-3d %-10s|%-10s fused %d|%d  基准 %7.1fmm %.3f | 离线 %7.1fmm %.3f"
                                + "  Δ%+6.1fmm(%+.1f%%) Δinl%+.3f%s%n",
                        k, phone.tag(k), off.tag(k), phone.fused(k) ? 1 : 0, off.fused(k) ? 1 : 0,
                        pc, pi, oc, oi, oc - pc, pc != 0 ? 100.0 * (oc - pc) / pc : 0, oi - pi,
                        (vc || vi) ? "  ←超差" : "");
            }
        }
        if (n == 0) {
            System.out.println("  没有可比帧（--fusedOnly 过滤掉全部？）");
            System.exit(2);
        }

        System.out.printf(Locale.US, "%n── 偏差（%d 帧）──%n", n);
        System.out.printf(Locale.US, "  corrMm ：最大 %.1fmm @k=%d，中位 %.1fmm%n",
                maxC, kMaxC, med(devC));
        if (kMaxI >= 0) {
            System.out.printf(Locale.US, "  inlier ：最大 %.3f @k=%d，中位 %.3f%n", maxI, kMaxI, med(devI));
        }
        System.out.printf(Locale.US, "  阈值：corr ≤ max(%.1fmm, %.1f%%×基准值)，inl ≤ %.3f%n",
                corrAbsMm, corrPct, inlAbs);
        if (bad.isEmpty()) {
            System.out.printf(Locale.US, "  ✓ 通过：%d 帧全部在阈值内%n", n);
            return;
        }
        System.out.printf(Locale.US, "  ✗ 超差 %d / %d 帧，第一个 k=%d（下面最多列 5 个）%n",
                bad.size(), n, bad.get(0));
        for (int j = 0; j < Math.min(5, bad.size()); j++) {
            final int k = bad.get(j);
            final float pc = phone.corr(k), oc = off.corr(k);
            System.out.printf(Locale.US,
                    "     k=%-3d 手机 %7.1fmm %.3f %-10s | 离线 %7.1fmm %.3f %-10s  Δ%+7.1fmm Δinl%+.3f%n",
                    k, pc, phone.inl(k), phone.tag(k), oc, off.inl(k), off.tag(k),
                    oc - pc, off.inl(k) - phone.inl(k));
        }
        System.exit(1);
    }

    private static void usage() {
        System.out.println("用法: Fidelity <录制目录> --ref <Refilter 的 --csv 输出>"
                + " [--base <基准 CSV，默认 录制目录/frames.csv>]"
                + " [--corrPct 5] [--corrAbs 0] [--inlAbs 0.02] [--maxK N] [--fusedOnly 0|1] [--rows 10]");
        System.out.println("  逐帧比 corrMm / inlier；超阈值非零退出（1=超差，2=用法或数据问题）。");
        System.out.println("  · 对手机：--ref 用 Refilter 的 --csv，基准默认 frames.csv（只对前几帧有意义）");
        System.out.println("  · 金标准回归：--base 上一次的 --csv，阈值 0 ⇒ 数字必须逐位不变");
    }

    private static double med(ArrayList<Double> v) {
        if (v.isEmpty()) return 0;
        final double[] s = new double[v.size()];
        for (int i = 0; i < s.length; i++) s[i] = v.get(i);
        java.util.Arrays.sort(s);
        return s[s.length / 2];
    }

    /** 一份按列名取值的 CSV（帧号 / tag / fused / inlier / corrMm）。 */
    private static final class Table {
        int n;
        final ArrayList<String[]> rows = new ArrayList<>();
        final HashMap<String, Integer> col = new HashMap<>();
        boolean hasC, hasI;

        String cell(int k, String name) {
            final Integer i = col.get(name);
            if (i == null || i >= rows.get(k).length) return "";
            return rows.get(k)[i].trim();
        }

        int i(int k) {
            try { return Integer.parseInt(cell(k, "k")); } catch (NumberFormatException e) { return k; }
        }

        String tag(int k) { final String s = cell(k, "tag"); return s.isEmpty() ? "?" : s; }

        boolean fused(int k) { return "1".equals(cell(k, "fused")); }

        float corr(int k) { try { return Float.parseFloat(cell(k, "corrMm")); } catch (Exception e) { return 0f; } }

        /** 列名两种写法都认：手机 `frames.csv` 叫 `inlier`，Refilter 的 `--csv` 叫 `inl`。 */
        float inl(int k) {
            try { return Float.parseFloat(cell(k, cell(k, "inl").isEmpty() ? "inlier" : "inl")); }
            catch (Exception e) { return 0f; }
        }

        boolean hasInl() { return col.containsKey("inlier") || col.containsKey("inl"); }
    }

    private static Table read(File f) throws Exception {
        final Table t = new Table();
        if (!f.isFile()) return t;
        try (BufferedReader r = new BufferedReader(new FileReader(f))) {
            final String head = r.readLine();
            if (head == null) return t;
            final String[] h = head.split(",", -1);
            for (int i = 0; i < h.length; i++) t.col.put(h[i].trim(), i);
            t.hasC = t.col.containsKey("corrMm");
            t.hasI = t.hasInl();
            String ln;
            while ((ln = r.readLine()) != null) {
                if (ln.trim().isEmpty()) continue;
                t.rows.add(ln.split(",", -1));
            }
            t.n = t.rows.size();
        }
        return t;
    }
}
