package com.dsh.scan;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;

/**
 * 录制目录的读取（Replay / FuseOnly / Solve6 / Calib 共用）。
 *
 * <p>为什么抽出来：四个工具各自读一遍 {@code inv.u16}，于是"优先读 f32"这条规则要改四处，
 * 漏一处就会出现"两个工具读的不是同一份数据"——那是最难查的一类错。
 *
 * <p>🔴 两条规则（都是踩出来的）：
 * <ol>
 *   <li><b>有 inv.f32 就必须读它</b>。u16 是 1/20000 量化的，而手机管线吃的是 float；
 *       闭环反馈（ICP + TSDF）会把这点误差放大到"重放和手机不是同一条轨迹"
 *       （实测 shelf2：首次分叉第 2 帧、最大位置差 350 mm）。</li>
 *   <li><b>hint 为 "-" 表示 null</b>（手机当时没有陀螺先验 ⇒ 用上一帧位姿），
 *       <b>不是</b>单位矩阵。老代码把 "-" 解析成单位阵，等于凭空塞了个"相机回到原点"的先验。</li>
 * </ol>
 */
final class Rec {

    /** 录制里有没有 float32 版的 inv（v0.11.2 起都有）。 */
    static boolean hasF32(File dir) {
        final File f = new File(dir, "inv.f32");
        return f.isFile() && f.length() > 0;
    }

    static byte[] readAll(File f) throws IOException {
        try (FileInputStream in = new FileInputStream(f)) {
            final byte[] b = new byte[(int) f.length()];
            int off = 0;
            while (off < b.length) {
                final int r = in.read(b, off, b.length - off);
                if (r < 0) break;
                off += r;
            }
            return b;
        }
    }

    /** inv 数据的总字节数（优先 f32）。 */
    static byte[] invBytes(File dir) throws IOException {
        return hasF32(dir) ? readAll(new File(dir, "inv.f32")) : readAll(new File(dir, "inv.u16"));
    }

    /** 每帧字节数。 */
    static int perFrame(int n, boolean f32) {
        return n * n * (f32 ? 4 : 2);
    }

    /** 这份字节里一共有几帧 inv。 */
    static int framesIn(byte[] all, int n, boolean f32) {
        return all.length / perFrame(n, f32);
    }

    /**
     * 读第 k 帧的逆深度到 {@code out}（长度 ≥ n²）。
     *
     * @param f32 true = 按 float32 小端原样读；false = 按小端 uint16 × invScale 读
     */
    static void readInv(byte[] all, boolean f32, int n, int k, float invScale, float[] out) {
        final int base = k * perFrame(n, f32);
        if (f32) {
            for (int i = 0, p = base; i < n * n; i++, p += 4) {
                out[i] = Float.intBitsToFloat(
                        (all[p] & 0xff) | ((all[p + 1] & 0xff) << 8)
                                | ((all[p + 2] & 0xff) << 16) | ((all[p + 3] & 0xff) << 24));
            }
        } else {
            for (int i = 0, p = base; i < n * n; i++, p += 2) {
                out[i] = ((all[p] & 0xff) | ((all[p + 1] & 0xff) << 8)) / invScale;
            }
        }
    }

    /**
     * 解析 frames.csv 里的 16 float；{@code "-"} ⇒ 返回 <b>null</b>（= 手机当时没有先验）。
     */
    static float[] vecOrNull(String s) {
        if (s == null) return null;
        final String t = s.trim();
        if (t.isEmpty() || "-".equals(t)) return null;
        final String[] p = t.split("\\s+");
        final float[] v = new float[16];
        for (int i = 0; i < Math.min(16, p.length); i++) {
            try { v[i] = Float.parseFloat(p[i]); } catch (NumberFormatException ignore) { }
        }
        return v;
    }

    /** 读 meta.txt 的一个 float 键（没有或写坏了返回 {@code def}）。 */
    static float metaF(File dir, String key, float def) {
        final String v = meta(dir, key);
        if (v == null) return def;
        try { return Float.parseFloat(v); } catch (NumberFormatException e) { return def; }
    }

    /**
     * 🔴 **把录制里快照的「手机当时实际生效的配置」回放到本进程**（2026-12-14）。
     *
     * <p>为什么必须有：{@code meta.txt} 从 v0.11.3 起就逐项记了 {@code st.*} / {@code pg.*}
     * （手机当时**真正**用的值），但 {@link Replay} / {@link Refilter} 一直拿**代码默认值**跑。
     * 真机 nearMode 会把体素改成 25 / 截断 50 mm，而离线默认 50 / 100 mm
     * ⇒ 第 0 帧地图块数 **26 vs 82**，回放保真从第一帧起就不是同一条轨迹
     * （实测最大位置差 **97 mm / 转角 5.9°**）。那之后所有"离线 A/B"都在调一个手机上不存在的配置。
     *
     * <p>**必须在 {@code new Stitch(n)} 之前调用**（{@link Stitch#voxelM} / {@link Stitch#truncM}
     * 在构造函数里读一次）。
     *
     * @return 实际应用到的键数；0 = 老录制没这些键（保持代码默认，行为与改前逐位相同）
     */
    static int applyMeta(File dir) {
        int hit = 0;
        final float vox = metaF(dir, "st.voxelM", -1f);
        if (vox > 0f) { Stitch.voxelM = vox; hit++; }
        final float tru = metaF(dir, "st.truncM", -1f);
        if (tru > 0f) { Stitch.truncM = tru; hit++; }
        final float blk = metaF(dir, "st.maxBlocks", -1f);
        if (blk > 0f) { Stitch.maxBlocks = (int) blk; hit++; }
        final float mfd = metaF(dir, "st.maxFuseDepth", -1f);
        if (mfd >= 0f) { Stitch.maxFuseDepth = mfd; hit++; }
        hit += bool(dir, "st.dropImpossible", v -> Stitch.dropImpossible = v);
        hit += bool(dir, "st.dropKeepsPose", v -> Stitch.dropKeepsPose = v);
        hit += bool(dir, "st.depthScale", v -> Stitch.depthScale = v);
        hit += bool(dir, "st.depthField", v -> Stitch.depthField = v);
        hit += bool(dir, "st.depthBiasFix", v -> Stitch.depthBiasFix = v);
        hit += bool(dir, "st.clampRotation", v -> Stitch.clampRotation = v);
        hit += bool(dir, "st.clampCorrection", v -> Stitch.clampCorrection = v);
        hit += bool(dir, "st.carveOn", v -> Stitch.carveOn = v);
        hit += bool(dir, "st.orthoPose", v -> Stitch.orthoPose = v);
        final float mag = metaF(dir, "st.mapAgreeMm", -1f);
        if (mag >= 0f) { Stitch.mapAgreeMm = mag; hit++; }
        final float axm = metaF(dir, "st.axisMaxM", -1f);
        if (axm > 0f) { Stitch.axisMaxM = axm; hit++; }
        final float pr = metaF(dir, "pg.maxFrameR", -1f);
        if (pr > 0f) { PoseGuard.MAX_FRAME_R = pr; hit++; }
        final float pt = metaF(dir, "pg.maxFrameT", -1f);
        if (pt > 0f) { PoseGuard.MAX_FRAME_T = pt; hit++; }
        return hit;
    }

    /** 读一个 boolean 键；不存在就什么都不做（**不要**当成 false 写回去）。 */
    private static int bool(File dir, String key, java.util.function.Consumer<Boolean> set) {
        final String v = meta(dir, key);
        if (v == null || v.isEmpty()) return 0;
        set.accept("true".equalsIgnoreCase(v));
        return 1;
    }

    /** 读 meta.txt 的一个键（没有返回 null）。 */
    static String meta(File dir, String key) {
        try (java.io.BufferedReader r = new java.io.BufferedReader(
                new java.io.FileReader(new File(dir, "meta.txt")))) {
            String ln;
            while ((ln = r.readLine()) != null) {
                final int eq = ln.indexOf('=');
                if (eq < 0) continue;
                if (key.equals(ln.substring(0, eq).trim())) return ln.substring(eq + 1).trim();
            }
        } catch (IOException ignore) { }
        return null;
    }
}
