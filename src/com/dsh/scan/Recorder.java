package com.dsh.scan;

import android.os.Build;
import android.os.SystemClock;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.OutputStreamWriter;
import java.io.Writer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;

/**
 * 真机录制器：把「每帧喂给管线的输入」和「管线吐出的结果」一起落盘，供电脑上原样重放。
 *
 * <p>为什么需要它：用户说「效果很差」，而我在电脑上只能用**合成场景**评价 —— 合成场景和
 * 他真实的房间、真实的手持动作、真实的网络误差不是一回事。有了这一段录制，
 * 就能把「他觉得歪」的那一段**原封不动搬到电脑上**，改完立刻在**同一段数据**上看效果，
 * 而不是靠猜。
 *
 * <p>录什么（每帧）：
 * <ul>
 *   <li><b>inv.f32</b>（n×n 的逆深度，**float32 原样**）—— 这是 {@code Stitch.push} 的第一个参数，
 *       有了它就能完整重放"深度推理之后"的一切；</li>
 *   <li><b>rawinv.f32</b>（网络原始逆深度，滤波之前）—— 🔴 v0.11.10 起**只录前 30 帧**
 *       （见 {@link #RAW_FRAMES}：为了帧率；它是唯一"重放不用、只给 Refilter 重跑滤波"的大头）；</li>
 *   <li><b>hint</b>（16 float，陀螺推出来的先验，**null 也照实记成 "-"，不等于"没先验"**）；</li>
 *   <li><b>out</b>（16 float，管线输出位姿）+ 逐帧诊断；</li>
 *   <li><b>gray.u8</b>（n×n 灰度）—— 相机这一帧**到底看见了什么**；</li>
 *   <li><b>决策与地图改动量</b>（fused / carve / hold / 新建 / 拖动 / 削掉了多少已建立的体素）。</li>
 * </ul>
 * 🔴 v0.11.10 起**不写 inv.u16**：所有工具都优先读 f32，u16 从 v0.11.2 起零消费者，
 * 停写它是任务 F（录制开销）的一半。老录制里的 inv.u16 仍然能被 {@code Rec} 读，不受影响。
 * 另录 {@code imu.csv}（原始陀螺/加速度计，带时间戳），这样以后想在电脑上**换一种先验**
 * 重放（比如"陀螺完全准"的上界）也有素材。
 *
 * <p>🔴 <b>为什么从 u16 改成 f32</b>（v0.11.2）：原来只录 uint16 量化值，而手机管线吃的是
 * float。1/20000 的相对量化误差看起来很小，但 ICP + TSDF 是**闭环反馈**，误差会放大。
 * 实测 shelf2（62 帧）重放**首次分叉在第 2 帧**、最大位置差 **350 mm** —— 也就是说
 * 之前所有基于这份录制的 A/B，量的都不是手机当时跑的那条轨迹。f32 体积翻倍
 * （320² × 4 = 410 KB/帧，100 帧 ≈ 41 MB），换来"重放 == 手机"这件事，值得。
 *
 * <p>🔴 <b>为什么 hint 的 null 必须照实记</b>：手机上 {@code hint == null} 的语义是
 * "没有陀螺 ⇒ 用上一帧位姿当先验"；而重放工具以前把 "-" 解析成**单位矩阵**，
 * 等于凭空塞了一个"相机回到原点"的先验。这两种情况天差地别。
 *
 * <p>🔴 <b>为什么必须录 gray</b>：不看画面就没法判断"这一帧的深度是不是整片平的"
 * （黑屏 / 手挡住镜头 / 对着白墙），而那种帧在 ICP 里残差极小、内点极高，
 * 会"成功"地把垃圾拼进地图。
 *
 * <p>落盘位置：`dump/rec-<毫秒时间戳>/`。用 `adb pull` 取回即可。
 */
final class Recorder {
    private static final String TAG = "DshScanRec";
    /**
     * `inv.u16` 的量化比例：uint16 × (1/20000) → inv ∈ [0, 3.2765] 对应 z ∈ [0.305 m, ∞)。
     *
     * <p>🔴 v0.11.10 起**不再落盘 u16 文件**（见 {@link #RAW_FRAMES} 的注释），但这个常数还留着：
     * 一是 {@code meta.txt} 的 {@code invScale} 行要写它（老工具按它解析 u16 的老录制），
     * 二是给"只有 u16 的历史录制"当读取比例，别让老数据失效。
     */
    static final float INV_SCALE = 20000f;

    /**
     * 🔴 **`rawinv.f32` 只录前多少帧**（v0.11.10，任务 F）。
     *
     * <p>为什么：录制每帧要写 4 份 n² 数据，320² 时是
     * {@code inv.f32 410 KB + inv.u16 205 KB + rawinv.f32 410 KB + gray.u8 102 KB ≈ 1.08 MB/帧}
     * （n=384 时 1.62 MB）。实测只有 4.3 帧/秒，而 ICP 需要 ≥5.5 ⇒ **写盘就是瓶颈之一**。
     *
     * <p>砍掉的两块，理由不一样：
     * <ul>
     *   <li><b>inv.u16（205 KB/帧，19%）</b>：所有离线工具都是"有 f32 就读 f32"（{@code Rec} 里
     *       写死了这条规则），u16 从 v0.11.2 起就没有消费者 ⇒ **整份停写**。</li>
     *   <li><b>rawinv.f32（410 KB/帧，38%）</b>：它是"滤波之前"的网络原始输出，只给
     *       {@code Refilter} 重跑滤波用。而重跑滤波要回答的问题（区间放宽、钳位、冻结）
     *       集中在开头几帧，后 70 帧再录一遍原始值没有信息量 ⇒ **只录前 30 帧**。</li>
     * </ul>
     * 合计 **543 KB/帧不再写（约 48%）**，另外省掉 n²=102400 次 {@code putShort}。
     *
     * <p>⚠️ 代价（已同步改 {@code Refilter}）：录制里 rawinv 只有 30 帧，第 30 帧以后
     * 只能拿手机上**已滤波**的 {@code inv.f32} 顶替，"改滤波重跑全段"这件事对新录制只到第 30 帧。
     * 需要全量 raw 时用 intent：{@code --ei rawFrames 100000}（{@code MainActivity} 会改这个字段）。
     */
    static int RAW_FRAMES = Integer.getInteger("dsh.rawFrames", 1000000);

    private static Recorder active;
    /** 上一次录制的目录（停录之后还要往里写地图快照）。 */
    private static File lastDir;

    /** 当前是否在录（UI 用）。 */
    static boolean isRecording() { return active != null; }
    /** 已录帧数（UI 用）。 */
    static int frameCount() { return active == null ? 0 : active.k; }
    /** 当前/最近一次录制的目录（UI 与地图快照用）。 */
    static File dir() { return active != null ? active.dir : lastDir; }
    /** 已标记的次数（UI 用）。 */
    static int markCount() { return active == null ? 0 : active.marks; }

    /**
     * 录制目录的总字节数（UI 用）。
     *
     * <p>为什么要有它：用户点了「停录」之后最想知道的是"到底存了多少东西"。
     * 只有帧数没有 MB 数时，"录了 0 帧"和"录了 900 帧"看起来一样可疑
     * （inv 的体积才是真正落盘的大头）。**要在 {@link #stop()} 之后调**，
     * 那时 csv/inv 都已 flush 关闭，数出来的才是最终值。
     */
    static long dirBytes(File d) {
        if (d == null || !d.exists()) return 0;
        File[] fs = d.listFiles();
        if (fs == null) return 0;
        long sum = 0;
        for (File f : fs) sum += f.isDirectory() ? dirBytes(f) : f.length();
        return sum;
    }

    private final File dir;
    private FileOutputStream f32Out, grayOut, rawOut, rgbOut, yuvOut;
    /** 原始相机 YUV 的快照（每帧由相机线程打包后交过来；只在录制时才有值）。 */
    private byte[] rawYuv;
    /** RGB565 缓冲（每帧 n²×2 字节）：给"带颜色的重建"用。 */
    private byte[] cb;
    private Writer csv, imuCsv, markCsv;
    /** 已录帧数。推理线程写、UI 线程读（按钮上的「● 录制 N 帧」），所以是 volatile。 */
    private volatile int k;
    /** 已处理的标记数。 */
    private volatile int marks;
    /** UI 线程请求、推理线程消费的标记（null = 没有）。 */
    private volatile String pendingMark;
    /** float32 / 灰度 的量化缓冲（复用；尺寸变了要重开）。 */
    private byte[] fb, gb;
    /** 缓冲对应的边长。 */
    private int bufN;
    /** 首帧才写得出来的元信息（内参、s0、版本…）。 */
    private final String extraMeta;
    private boolean metaDone;

    private Recorder(File dir, int n, String extraMeta) throws IOException {
        this.dir = dir;
        this.extraMeta = extraMeta == null ? "" : extraMeta;
        dir.mkdirs();
        /**
         * 🔴 v0.11.10：**不再创建 inv.u16**（任务 F）。台架/离线工具一律优先读 {@code inv.f32}
         * （{@code Rec.hasF32}），u16 从 v0.11.2 起就没有消费者，每帧还占 205 KB 写量。
         * 停写的直接好处是"每帧少一次 n²=102400 的 putShort + 205 KB 顺序写"。
         */
        f32Out = new FileOutputStream(new File(dir, "inv.f32"), true);
        grayOut = new FileOutputStream(new File(dir, "gray.u8"), true);
        /**
         * **rgb.u16（RGB565，n²×2 = 200 KB/帧）**：新增（v0.11.16）。
         * 为什么必须录：地图里每个体素是有颜色的（`Tsdf.col`），但离线工具拿不到相机颜色，
         * 出来的点云只能按深度上色 —— 用户原话"点的颜色在哪呢，箱子和手办根本看不到"。
         * 200 KB/帧 对 76 帧就是 15 MB，换"能认出东西"值得。
         */
        rgbOut = new FileOutputStream(new File(dir, "rgb.u16"), true);
        /**
         * **raw.yuv（原始相机数据，未缩放未裁剪）**：v0.11.17。
         * 每帧格式：[int 长度][int yRow][int yPix][int uRow][int uPix][int vRow][int vPix][int ny][int nu][int nv][平面字节]
         * 为什么必须存：所有"事后想换一种处理"的可能都依赖它（重新裁剪、换网络输入尺寸、
         * 重算灰度、验证引导滤波…）。每帧约 640×480×1.5 = 460 KB。
         */
        yuvOut = new FileOutputStream(new File(dir, "raw.yuv"), true);
        // 网络**原始**逆深度（滤波之前）。为什么必须录：v0.11.3 查到"深度图在进管线之前
        // 就被滤波器的区间钳位压成两值图"，只有把滤波前后的都留下，才能一眼区分
        // "网络本身没结构" 和 "我们的后处理把结构毁了"。
        // ⚠️ v0.11.10：只写**前 {@link #RAW_FRAMES} 帧**（见该字段的注释）。
        rawOut = new FileOutputStream(new File(dir, "rawinv.f32"), true);
        csv = new OutputStreamWriter(new FileOutputStream(new File(dir, "frames.csv")), "UTF-8");
        imuCsv = new OutputStreamWriter(new FileOutputStream(new File(dir, "imu.csv")), "UTF-8");
        markCsv = new OutputStreamWriter(new FileOutputStream(new File(dir, "marks.csv")), "UTF-8");
        bufN = n;
        fb = new byte[n * n * 4];
        gb = new byte[n * n];
        // 🔴 表头：前 15 列**不许动**（Replay/FuseOnly/Solve6/Calib 按下标读），新列一律往后加。
        csv.write("k,tNs,f,hint[16],out[16],tag,inlier,corrMm,corrDeg,s,kf,stride,msPush,weak,cond,"
                + "fused,wFrame,sameView,carve,hold,forced,reloc,usedGyro,sJump,skipWhy,cov,resid,"
                + "gated,kfSpread,blocks,voxNew,voxRef,voxHeld,voxConf,voxCarve,voxCarveEst,"
                + "estN,estMoveSumMm,estMoveMaxMm,"
                // ── v0.11.3：滤波诊断（见 DepthFilter.freeze 的注释）──
                + "tCamMs,fLo,fHi,fP2,fP50,fP98,fLuma,fMove,fAlpha,fRough,fOutLo,fOutHi\n");
        // lx,ly,lz = 线性加速度（已去重力）；ax,ay,az = 含重力的加速度计（v0.11.8 新增）
        imuCsv.write("tNs,gx,gy,gz,lx,ly,lz,ax,ay,az,mx,my,mz\n");
        markCsv.write("k,tNs,label,mapFile\n");
        writeMeta(0f, 0f, 0f);     // 先落一份最小的：万一一帧都没录到，也知道"录过"
    }

    /** 写 meta.txt（首帧会用真内参重写一次）。 */
    private void writeMeta(float f, float cx, float cy) throws IOException {
        Writer m = new OutputStreamWriter(new FileOutputStream(new File(dir, "meta.txt")), "UTF-8");
        m.write("w=" + bufN + "\nh=" + bufN + "\nf=" + f + "\ncx=" + cx + "\ncy=" + cy + "\n"
                + "invScale=" + INV_SCALE + "\ndevice=" + Build.MODEL + "\napp=dsh-scan\n"
                + "recFormat=2\n"
                // 🔴 v0.11.10 两个"这份录制里到底有什么"的声明，离线工具必须看它降级：
                //   rawFrames  rawinv.f32 里一共几帧（0 = 没有）。Refilter 用它决定
                //              "前几帧能重跑滤波、第几帧起退回手机已滤波的 inv.f32"。
                //   u16        有没有 inv.u16（0 = 没有；老录制是 1）。
                + "rawFrames=" + RAW_FRAMES + "\nu16=0\n" + extraMeta);
        m.close();
    }

    /**
     * 开始一次录制。
     *
     * @param n         深度图边长（录的过程中如果变了，{@link #frame} 会自动重开缓冲）
     * @param extraMeta 额外写进 meta.txt 的 `key=value` 行（版本、s0、模型、滤波参数…）
     */
    static void start(File root, int n, String extraMeta) {
        stop();
        try {
            File dir = new File(root, "rec-" + System.currentTimeMillis());
            active = new Recorder(dir, n, extraMeta);
            lastDir = dir;
        } catch (IOException e) {
            // 建目录/开文件失败 ⇒ 这一整次录制作废。**必须落日志**：用户只看到
            // "点了录制但帧数一直是 0"，没有这一行就完全无从下手。
            active = null;
            Log.w(TAG, "开始录制失败（目录/文件开不了）", e);
        }
    }

    static void stop() {
        Recorder r = active;
        active = null;
        if (r == null) return;
        // 收尾期的 IOException 没法补救（进程退出后内核会 flush），但吞掉它会让
        // "最后几帧没写进去"变成无迹可查 —— 一律留日志。
        try { r.flush(); } catch (IOException e) { Log.w(TAG, "flush 失败", e); }
        for (FileOutputStream fo : new FileOutputStream[]{r.f32Out, r.grayOut, r.rawOut, r.rgbOut, r.yuvOut}) {
            try { if (fo != null) fo.close(); } catch (IOException e) { Log.w(TAG, "关二进制流失败", e); }
        }
        for (Writer w : new Writer[]{r.csv, r.imuCsv, r.markCsv}) {
            try { if (w != null) w.close(); } catch (IOException e) { Log.w(TAG, "关 csv 失败", e); }
        }
    }

    /**
     * 请求打一个标记（UI 线程调）。
     *
     * <p>标记有两个用途：① 在 {@code marks.csv} 里记下"用户认为的节点"（比如"这里开始回扫"）；
     * ② 触发一次**地图快照**（{@code map-k<帧号>.bin`）—— 有了"回扫前 / 回扫后"两张快照，
     * 就能直接比"原来那些体素被改成了什么样"，不用靠重放去猜。
     *
     * <p>为什么不在 UI 线程里直接写：地图在推理线程手里，跨线程读会看到半融合的地图。
     * 所以 UI 只置一个标志，**下一帧**推理线程自己写（代价是那一帧慢 ~100 ms，可接受）。
     */
    static void requestMark(String label) {
        Recorder r = active;
        if (r == null) return;
        r.pendingMark = label == null ? "标记" : label;
    }

    /** 立刻把地图快照写进录制目录（停录前调；推理线程或 UI 线程都可以，停录时管线已停）。 */
    static String snapshot(Stitch st, String label) {
        Recorder r = active;
        File d = r != null ? r.dir : lastDir;
        if (d == null || st == null) return null;
        try {
            final int kNow = r != null ? r.k : st.frames;
            final String name = String.format(Locale.US, "map-k%04d-%s.bin", kNow, label);
            final long t0 = SystemClock.elapsedRealtime();
            final int nb = st.tsdf.dumpMap(new File(d, name));
            final long ms = SystemClock.elapsedRealtime() - t0;
            if (r != null) {
                r.markCsv.write(String.format(Locale.US, "%d,%d,%s,%s\n",
                        kNow, SystemClock.elapsedRealtimeNanos(), label, name));
                r.markCsv.flush();
            }
            Log.i(TAG, "地图快照 " + name + "：" + nb + " 块，" + ms + " ms");
            return name;
        } catch (IOException e) {
            Log.w(TAG, "写地图快照失败", e);
            return null;
        }
    }

    /**
     * 记一帧。
     *
     * @param inv  喂给管线的逆深度（原样，不做任何滤波）
     * @param n    边长
     * @param f    焦距（像素）
     * @param cx,cy 主点（像素）—— 🔴 必须和喂给 {@code Stitch.push} 的**同一个值**，
     *             以前这里写死 n/2，而真机用的是 (n-1)/2 ⇒ 重放永远差半个像素
     * @param rgb  喂给管线的那张颜色图（n×n ARGB），用来落 gray.u8；可为 null
     * @param hint 喂给管线的先验（可为 null，**null 照实记成 "-"**）
     * @param out  管线输出位姿
     * @param st   管线（取诊断量与地图改动统计）
     */
    /** 相机线程交过来的原始 YUV（一帧一块，自带头）。 */
    static void setRawYuv(byte[] b) { final Recorder rr = active; if (rr != null) rr.rawYuv = b; }

    static void frame(float[] inv, int n, float f, float cx, float cy, int[] rgb,
                      float[] hint, float[] out, Stitch st, long msPush,
                      float[] rawInv, DepthFilter filt, long tCamMs) {
        Recorder r = active;
        if (r == null || inv == null || out == null) return;
        if (inv.length < n * n) {
            Log.w(TAG, "inv 长度 " + inv.length + " < " + n + "²，这一帧不录");
            return;
        }
        // 🔴 尺寸变了（录制途中换了模型）⇒ 重开缓冲。原来的写法会把 ByteBuffer 写爆，
        //    而 BufferOverflowException **不是** IOException，catch 不到 ⇒ 推理线程直接死。
        if (n != r.bufN) {
            r.bufN = n;
            r.fb = new byte[n * n * 4];
            r.gb = new byte[n * n];
            Log.i(TAG, "录制尺寸变为 " + n + "，缓冲已重开");
        }
        // 只打包 float32（原样）；u16 那条量化从 v0.11.10 起彻底删掉（任务 F）
        final ByteBuffer bf = ByteBuffer.wrap(r.fb).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n * n; i++) {
            bf.putFloat(inv[i]);
        }
        // 灰度（BT.601 luma）；rgb 为 null 时写 0（= 明确"这一帧没有颜色"）
        final byte[] g = r.gb;
        if (rgb != null && rgb.length >= n * n) {
            for (int i = 0; i < n * n; i++) {
                final int c = rgb[i];
                final int y = (((c >> 16) & 0xff) * 299 + ((c >> 8) & 0xff) * 587 + (c & 0xff) * 114) / 1000;
                g[i] = (byte) y;
            }
        } else {
            java.util.Arrays.fill(g, 0, n * n, (byte) 0);
        }
        try {
            if (!r.metaDone) {
                // 内参在 start() 时还不可知（逐帧算的）⇒ 第一帧补写
                r.writeMeta(f, cx, cy);
                r.metaDone = true;
            }
            r.f32Out.write(r.fb, 0, n * n * 4);
            r.grayOut.write(g, 0, n * n);
            // 原始相机数据（自带头，含长度）
            if (r.yuvOut != null && r.rawYuv != null) {
                r.yuvOut.write(r.rawYuv, 0, r.rawYuv.length);
                r.rawYuv = null;
            }
            // RGB565：带颜色的重建靠它
            if (r.rgbOut != null) {
                if (r.cb == null || r.cb.length != n * n * 2) r.cb = new byte[n * n * 2];
                for (int i2 = 0, o2 = 0; i2 < n * n; i2++, o2 += 2) {
                    final int c2 = rgb != null ? rgb[i2] : 0;
                    final int v = (((c2 >> 16) & 0xf8) << 8) | (((c2 >> 8) & 0xfc) << 3) | ((c2 & 0xff) >> 3);
                    r.cb[o2] = (byte) (v & 0xff);
                    r.cb[o2 + 1] = (byte) ((v >> 8) & 0xff);
                }
                r.rgbOut.write(r.cb, 0, n * n * 2);
            }
            /**
             * 🔴 原始深度用 **f32 原样**录：u16 量化会把"网络输出只有 256 级"这种问题
             * 和"我们自己的量化"混在一起（实测 u16 下 raw 只有 673 个唯一值 = 量化本身的上限）。
             *
             * <p>v0.11.10：只写**前 {@link #RAW_FRAMES} 帧**（任务 F）。第 30 帧之后
             * 这里**什么都不写**（不是写 0）—— 写 0 一样要占 410 KB/帧的带宽，等于没省。
             * 离线侧靠 {@code meta.txt} 的 {@code rawFrames} 认出"raw 只有前 N 帧"。
             */
            if (rawInv != null && rawInv.length >= n * n && r.k < RAW_FRAMES) {
                final ByteBuffer br = ByteBuffer.wrap(r.fb).order(ByteOrder.LITTLE_ENDIAN);
                for (int i = 0; i < n * n; i++) br.putFloat(rawInv[i]);
                r.rawOut.write(r.fb, 0, n * n * 4);
            }
            final boolean fused = st.lastFused;
            final Tsdf t = st.tsdf;
            r.csv.write(String.format(Locale.US,
                    "%d,%d,%.3f,%s,%s,%s,%.3f,%.2f,%.3f,%.5f,%.4f,%d,%d,%d,%.0f,"
                            + "%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%.3f,%.2f,%.3f,%.4f,%d,"
                            + "%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,"
                            + "%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.2f,%.3f,%.5f,%.4f,%.4f\n",
                    r.k, SystemClock.elapsedRealtimeNanos(), f,
                    vec(hint), vec(out), st.lastTag, st.tracker.inlier,
                    st.tracker.lastCorrMm, st.tracker.lastCorrDeg, st.lastS, st.lastScaleKf,
                    st.tracker.strideNow(), msPush,
                    st.tracker.weakDof, st.tracker.condNumber,
                    // ── 以下是 v0.11.2 新增 ──
                    fused ? 1 : 0, st.lastFrameW,
                    st.lastSameView ? 1 : 0, st.lastCarve ? 1 : 0, st.lastHold ? 1 : 0,
                    st.lastForced ? 1 : 0, st.lastReloc ? 1 : 0, st.lastUsedGyro ? 1 : 0,
                    st.lastSJump ? 1 : 0,
                    st.lastSkipWhy == null ? "-" : st.lastSkipWhy,
                    st.lastCoverage, st.tracker.residualMm, st.lastGatedPct,
                    st.lastScaleKfSpread, t.blockCount(),
                    // 地图改动统计：只有真融合的帧才有意义（没融 ⇒ 计数器是上一帧的残留）
                    fused ? t.lastNew : 0, fused ? t.lastRefined : 0, fused ? t.lastHeld : 0,
                    fused ? t.lastConflict : 0, fused ? t.lastCarved : 0,
                    fused ? t.lastCarvedEst : 0,
                    fused ? t.lastEstN : 0,
                    fused ? t.lastEstMoveSum * 1000.0 : 0.0,
                    fused ? t.lastEstMoveMax * 1000.0 : 0.0,
                    // ── 滤波诊断（filt 可能为 null ⇒ 写 0，但那时这一列就没意义）──
                    tCamMs,
                    filt == null ? 0f : filt.lo, filt == null ? 0f : filt.hi,
                    filt == null ? 0f : filt.p2, filt == null ? 0f : filt.p50,
                    filt == null ? 0f : filt.p98, filt == null ? 0f : filt.luma,
                    filt == null ? 0f : filt.move, filt == null ? 0f : filt.alpha,
                    filt == null ? 0f : filt.rough,
                    filt == null ? 0f : filt.outLoPct, filt == null ? 0f : filt.outHiPct));
            r.k++;
            if ((r.k & 15) == 0) r.csv.flush();
            // 标记：用户点了「标记」⇒ 落一行 + 存一张地图快照
            final String mk = r.pendingMark;
            if (mk != null) {
                r.pendingMark = null;
                snapshot(st, mk);
                r.marks++;
            }
        } catch (IOException e) {
            // 🔴 写盘失败（存储满 / 目录被删）时**绝不能静默**：这一帧的 inv 已经丢了，
            // 而 frames.csv 还在往后写 ⇒ 重放时会错位，却没有任何提示。
            Log.w(TAG, "写帧失败（第 " + r.k + " 帧）", e);
        }
    }

    /** IMU 原始样本（由 {@link Imu} 的回调转发）。 */
    static void imu(long tNs, float gx, float gy, float gz, float lx, float ly, float lz,
                    float ax, float ay, float az) {
        imu(tNs, gx, gy, gz, lx, ly, lz, ax, ay, az, Float.NaN, Float.NaN, Float.NaN);
    }

    /** 全量版：多三个磁力计分量（v0.11.17）。 */
    static void imu(long tNs, float gx, float gy, float gz, float lx, float ly, float lz,
                    float ax, float ay, float az, float mx, float my, float mz) {
        Recorder r = active;
        if (r == null) return;
        try {
            r.imuCsv.write(String.format(Locale.US, "%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f\n",
                    tNs, gx, gy, gz, lx, ly, lz, ax, ay, az, mx, my, mz));
            if ((r.k & 15) == 0) r.imuCsv.flush();
        } catch (IOException e) {
            // 同上：imu.csv 写失败会让"这一段有没有陀螺"变成猜的，绝不能静默
            Log.w(TAG, "写 IMU 失败", e);
        }
    }

    /** 16 个 float 打包成一行（重放时按它还原，避免任何精度损失）。null → "-"。 */
    private static String vec(float[] v) {
        if (v == null) return "-";
        StringBuilder sb = new StringBuilder(200);
        for (int i = 0; i < 16; i++) {
            if (i > 0) sb.append(' ');
            sb.append(String.format(Locale.US, "%.7g", v[i]));
        }
        return sb.toString();
    }

    private void flush() throws IOException {
        csv.flush();
        imuCsv.flush();
        markCsv.flush();
        f32Out.flush();
        grayOut.flush();
        if (rgbOut != null) rgbOut.flush();
        if (yuvOut != null) yuvOut.flush();
        rawOut.flush();
    }
}
