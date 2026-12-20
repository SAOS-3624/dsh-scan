package com.dsh.scan;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Typeface;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.Locale;

/**
 * 扫描 · P0 —— 一帧进、一张深度图出。
 *
 * 屏幕布局（竖屏）：
 *   ┌ 状态条：尺寸 / 引擎 / 推理 ms / fps / 逆深度范围
 *   ├ 左：相机实时预览（SurfaceView）  右：深度图（灰度，近=亮）
 *   └ 按钮：存帧 / 暂停 / 尺寸 / 引擎 / 跑分
 *
 * 线程模型（只有两种，别再加）：
 *   · 相机回调线程（Cam 内）——只做 YUV→RGB，绝不做推理
 *   · 推理线程（infH）——旋转裁切缩放 + ORT + 着色，一帧算完才接下一帧
 * 忙的时候在 `wants()` 里就把帧丢掉：宁可掉帧，也不让相机队列堆积（堆积会延迟 1 秒以上）。
 */
public class MainActivity extends Activity implements SurfaceHolder.Callback, Cam.Sink {

    private static final String TAG = "DshScan";
    private static final String MODEL = "zipdepth_fp32.onnx";

    // ── UI ──
    private TextView status;
    private AspectSurface preview;
    /** 取景框遮罩：预览是 4:3，而重建只用中心正方形（见 {@link CropGuide}）。 */
    private CropGuide cropGuide;
    private CloudView cloud;
    private TextView tag;
    private boolean showDepth;
    private ImageView depthView;
    private Button bDump, bPause, bSize, bEngine, bAcc, bSmooth, bNear;
    /**
     * **近景模式**（默认开）：只信任 1.2 m 以内的深度，并且"对不齐的帧不进地图"。
     *
     * <p>为什么要有（2026-12-13 夜，`.tmp/rec/v10` 那段书架录制）：书架的深度在 0.4~1.0 m，
     * 而单目深度在 1 m 之外的区域基本是网络瞎猜的（同一块书架逐帧能摆到 1.8 m，尺度摆动
     * 0.80~1.88 倍）。这些远点会把 1 m 宽的书架摊成 4.5 m 的一团扇子。
     * 打开后实测同一段录制：地图 **4.5 m → 1.85 m**，主平面厚度 **276 → 176 mm**，
     * 三维图从"放射扇"变成一个成形的角落。
     *
     * <p>代价：扫大房间/远处的场景会基本什么都建不出来 ⇒ 有开关。
     */
    private boolean nearOn = true;

    // ── 状态 ──
    private int n = 320;
    private String provider = DepthNet.XNN;
    private int threads = 4;
    private volatile DepthNet net;
    private volatile boolean busy;      // 推理线程正在用共享数组
    private volatile boolean paused;
    private volatile int dumpReq;       // 1 = 下一帧顺手存盘
    private volatile boolean benchReq;
    private volatile boolean icpTest;
    private volatile boolean selfTest;   // 起始参数里带的：抓到第一帧就自动跑分
    private boolean selfTestDone;
    private boolean icpTestDone;
    private boolean smoothOn = true;     // 去闪开关（intent 可预设，自动化对比要用）
    private boolean aeLock;              // 锁 AE/AWB：曝光别来回呼吸
    private boolean forceSpatial;        // 强制走空域滤波（自测用）
    private double accRaw, accOut, accAlpha, accMove;
    private int accN;

    private HandlerThread infTh;
    private Handler infH;
    private Cam cam;

    // ── 复用数组（每帧新建 400 KB 会把 GC 唤醒）──
    private float[] chw;
    private float[] invF;
    private int[] inRgb;
    private int[] invArgb;
    private float[] inv;
    private DepthFilter filt;
    private Mapping mapper;          // 单帧显示用（同一个 Frame 的反投影，走不通累积）
    private Stitch stitcher;         // 累积建图：尺度锚定 + 帧到图 + TSDF
    private Imu imu;                 // 陀螺仪：给帧到图一个准的旋转先验
    private boolean selfTesting;
    /** 录制按钮。 */
    private Button bRec;
    /** 录制中的「标记」按钮（存地图快照用；不录的时候隐藏）。 */
    private Button bMark;
    /** 这一次自检跑"拿着不动"档（`--ez still true`）。 */
    private boolean stillRequested;
    /** 缓存的有数据体素数：状态条在 **UI 线程**读它，绝不能在那儿扫 blocks×512 个体素。 */
    private long liveVoxCached;
    /** 本帧整条 infer 的耗时（ms），和 推理/跟踪/融合/提取分项一起看才知道时间去哪了。 */
    private int msFrame;
    /**
     * 连续多少帧 "inputOk == false"（亮度/对比度不够，拿不到可用深度）。
     * 推理线程写、UI 线程读 ⇒ volatile。到 {@link #DARK_FRAMES} 就在状态条报「画面太暗」。
     */
    private volatile int darkRun;
    /** 判"画面太暗"的帧数门槛：连续这么多帧没有可用输入才报，避免一闪而过的暗帧就报警。 */
    private static final int DARK_FRAMES = 20;
    /**
     * 录制期间**处理过**的帧数（不等于落盘帧数：暗帧/不可用帧不进 {@link Recorder#frame}）。
     * 只用来决定"按钮文字每 10 帧刷一次"，这样即使一帧都没录上，按钮也在跳。
     */
    private int recTick;
    /**
     * 「开录那一刻把**在飞的那一帧**丢掉」的开关（任务 D #1，v0.11.10）。
     *
     * <p>为什么需要它：`toggleRecord` 里 {@code stitcher.start()} 与 {@code Recorder.start()}
     * 之间有一个窗口，推理线程如果正好在跑上一帧，它会把那一帧推进**刚清空的新地图** ⇒
     * 那一帧独占 `Stitch` 的「首帧」标签（但没被录下来），于是录制的 k=0 变成「新」。
     * v0.9.9 的 `.tmp/rec/v9` 就是这么来的（k=0 tag=新、inlier=0、corrMm=0）。
     *
     * <p>主修法不是它（见 `toggleRecord` 里的"先等推理线程空下来"），它只是**兜底**：
     * 推理线程 2 s 内没跑完（极端卡顿/换模型）才置位，宁可白丢一帧，也不让 k=0 拿到「新」。
     *
     * <p>复位点（三个都要）：开录路径里 ① {@code Recorder.start()} 失败 → 立刻清；
     * ② 用户停录 → 清；③ 连续第二次开录 → 进 `toggleRecord()` 第一行就清。
     * 消费点只有 `infer()` 开头一处（一次消费即清），所以不会连着吃掉两帧。
     */
    private volatile boolean recSkipFrame;
    private float lastP50 = 0;
    private Bitmap invBmp;

    // ── 计时 ──
    private long msPre, msRun, msFilt, msMap, lastFrameAt;
    /**
     * 分段计时（**只加计时，不改任何算法**）。真机上 推理78+跟踪66+融合34+提取21≈200 ms，
     * 整帧却 400~900 ms ⇒ 一半时间掉在这些没人计时的缝里。下面这些就是那些缝：
     *   msRawInv  f.toRawInv(invF)          反投影前的逆深度搬运
     *   msHeat    Heat.render               102400 次查表着色
     *   msPix     invBmp.setPixels          102400 像素过 JNI 进 Bitmap
     *   msCloud   cloud.setCloud(cc)        点云数组拷贝（可能十几万点）
     *   msVox     t.liveVoxels()            扫 块数×512 个体素（工作线程，但仍算在整帧里）
     *   msLog     map.txt 拼串 + 落盘
     *   msUiWait  runOnUiThread 投递 → UI 线程真正开始跑（UI 排队/GPU 抢占）
     *   msUiRun   UI 线程里 invalidate + refresh() 的耗时
     *   msUiLag   投递 → refresh() 返回（= msUiWait + msUiRun）
     *   msOther   整帧减去上面所有已知分项剩下的"没人认领"的时间
     */
    private long msRawInv, msHeat, msPix, msCloud, msVox, msLog, msPush, msOther;
    /**
     * **本帧录制落盘耗时**（`Recorder.frame` 整条，含 n² 次 float 打包 + 3 次 write）。
     *
     * <p>为什么必须单独计时（任务 F）：这段原来落在"剩余"里没人认领 —— 而任务 F 的判据
     * （录制时 ≥5.5 帧/秒）要看的就是它。写进 {@code map.txt} 第 **28** 列（只往后追加，
     * 前 27 列的下标不变）。不录的时候是 0。
     */
    private long msRec;
    /** 上一帧 UI 侧三个数：投递时还不知道，只能下一行日志里报（有 1 帧偏移，见 docs）。 */
    private volatile long msUiWait, msUiRun, msUiLag;
    /** 状态条只显示最大的那一项，别把状态条撑爆。 */
    private volatile String hotTag = "-";
    private volatile long hotMs;
    /** 本帧 map.txt 的前 15 列（在 logMap 里拼好），帧末追加新列再落盘。 */
    private String pendingLine;
    private double fps;
    private String err = "";
    private String loadInfo = "加载中…";

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        // 自动化跑分入口：adb shell am start -n com.dsh.scan/.MainActivity \
        //   --es provider nnapi --ei n 384 --ez selftest true
        if (getIntent() != null) {
            String p = getIntent().getStringExtra("provider");
            if (p != null) provider = p;
            n = getIntent().getIntExtra("n", n);
            threads = getIntent().getIntExtra("threads", threads);
            selfTest = getIntent().getBooleanExtra("selftest", false);
            icpTest = getIntent().getBooleanExtra("icptest", false);
            smoothOn = getIntent().getBooleanExtra("smooth", true);
            aeLock = getIntent().getBooleanExtra("aelock", false);
            forceSpatial = getIntent().getBooleanExtra("spatial", false);
            /**
             * 任务 F（v0.11.10）：{@code rawinv.f32} 默认只录**前 30 帧**（每帧 410 KB，是唯一
             * "只为排查、重放不用"的大头）。要全量就 {@code --ei rawFrames 100000}。
             * 见 {@link Recorder#RAW_FRAMES}。
             */
            final int rf = getIntent().getIntExtra("rawFrames", 0);
            if (rf > 0) Recorder.RAW_FRAMES = rf;
        }
        buildUi();
        alloc(n);

        infTh = new HandlerThread("inf");
        infTh.start();
        infH = new Handler(infTh.getLooper());

        cam = new Cam(this, this);
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            // 真正 open 要等 Surface 就绪（surfaceCreated）
        } else {
            requestPermissions(new String[] { Manifest.permission.CAMERA }, 7);
        }
        loadModel();
    }

    /**
     * 回到前台：**不动视图**。
     *
     * <p>切前后台时 Surface 会被销毁/重建（`surfaceDestroyed` 关相机、`surfaceCreated` 重开），
     * 但地图还在，视图冻结就该继续冻结 —— 否则"切一下微信再回来"就把用户拖好的视角重置了。
     *
     * <p>唯一的例外：地图是空的（`frames == 0`）而视图可能已经锁上（开录清图那一刻正好切后台），
     * 这时没有"合理的中心/半径"可言，放开拟合让下一帧自己找，回到前台才不是一屏黑。
     */
    @Override protected void onResume() {
        super.onResume();
        if (cloud != null && stitcher != null && stitcher.active && stitcher.frames == 0) {
            cloud.refit();
        }
        updateRecLabel();
    }

    @Override public void onRequestPermissionsResult(int code, String[] p, int[] r) {
        super.onRequestPermissionsResult(code, p, r);
        if (code == 7) {
            if (r.length > 0 && r[0] == PackageManager.PERMISSION_GRANTED) {
                startCamIfReady();
            } else {
                err = "没给相机权限";
                refresh();
            }
        }
    }

    // ─────────────────────────── UI ───────────────────────────
    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(0xff0a0d11);
        root.setPadding(dp(4), dp(4), dp(4), dp(4));
        // 预览按 4:3 收窄后要居中，靠这个 gravity（深度图是满宽，不受影响）
        root.setGravity(Gravity.CENTER_HORIZONTAL);

        status = new TextView(this);
        status.setTypeface(Typeface.MONOSPACE);
        status.setTextColor(0xff6fd8f5);
        status.setTextSize(10);
        status.setText("启动中…");
        root.addView(status, new LinearLayout.LayoutParams(-1, -2));

        // 上面这块**二合一**：同一个位置既显示相机画面，也显示深度图，点一下切换。
        // 深度图不销毁 Surface（只盖在上面）—— 否则一切换就等于关一次相机，回来要重开 1 秒。
        FrameLayout pane = new FrameLayout(this);
        preview = new AspectSurface(this);
        preview.getHolder().addCallback(this);
        pane.addView(preview, new FrameLayout.LayoutParams(-1, -1, Gravity.CENTER));
        cropGuide = new CropGuide(this);
        pane.addView(cropGuide, new FrameLayout.LayoutParams(-1, -1, Gravity.CENTER));

        depthView = new ImageView(this);
        depthView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        depthView.setBackgroundColor(0xff101418);
        depthView.setVisibility(View.GONE);
        // 切到深度图时遮罩要跟着藏，否则会盖在深度图上（见下方切换逻辑）
        pane.addView(depthView, new FrameLayout.LayoutParams(-1, -1));

        tag = new TextView(this);
        tag.setTextSize(11);
        tag.setTypeface(Typeface.MONOSPACE);
        tag.setTextColor(0xff9fe8ff);
        tag.setBackgroundColor(0x66000000);
        tag.setPadding(dp(8), dp(3), dp(8), dp(3));
        tag.setText("相机 ⇄ 深度");
        FrameLayout.LayoutParams tlp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.START);
        tlp.setMargins(dp(6), dp(6), 0, 0);
        pane.addView(tag, tlp);
        tag.setOnClickListener(v -> togglePane());
        pane.setOnClickListener(v -> togglePane());

        root.addView(pane, new LinearLayout.LayoutParams(-1, 0, 1.35f));

        // 空出来的位置：3D 点云（可拖动旋转 / 双指缩放 / 双击复位）
        cloud = new CloudView(this);
        root.addView(cloud, new LinearLayout.LayoutParams(-1, 0, 1f));

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        bDump = btn("存帧", v -> dumpReq = 1);
        bPause = btn("暂停", v -> {
            paused = !paused;
            bPause.setText(paused ? "继续" : "暂停");
        });
        applyNear();                    // 按钮创建前先落到 Stitch，第一帧就按近景走
        bSmooth = btn("去闪开", v -> {
            if (filt != null) {
                filt.smooth = !filt.smooth;
                smoothOn = filt.smooth;
                filt.reset();            // 切换时清时域状态，否则会留下一次跳变
                bSmooth.setText(filt.smooth ? "去闪开" : "去闪关");
                refresh();
            }
        });
        bNear = btn("近景开", v -> {
            nearOn = !nearOn;
            applyNear();
            bNear.setText(nearOn ? "近景开" : "近景关");
            if (paused) alloc(n);          // 体素在构造时定死 ⇒ 暂停时切换立刻就生效
            else toast("下次开始扫描生效");
            refresh();
        });
        bSize = btn("320", v -> {
            n = (n == 320) ? 384 : 320;
            bSize.setText(String.valueOf(n));
            reload("换尺寸 " + n);
        });
        bEngine = btn(shortProvider(), v -> {
            provider = DepthNet.XNN.equals(provider) ? DepthNet.CPU
                    : (DepthNet.CPU.equals(provider) ? DepthNet.NNAPI : DepthNet.XNN);
            bEngine.setText(shortProvider());
            reload("换引擎 " + provider);
        });
        bAcc = btn("累积关", v -> toggleAccumulate());
        // 「自检」：在设备上跑一整段**合成扫描**（和电脑台架同一份代码 SelfTest），
        // 全程不需要相机、不需要人拿手机。结果写 dump/selftest.txt 并显示在状态行。
        Button bSelf = btn("自检", v -> runSelfTest());
        bRec = btn("录制", v -> toggleRecord());
        // 这一行有 8 个按钮，每个只分到约 45 dp；`● 录制 128 帧` 用 12sp 会被挤成三行。
        // 10sp 刚好折成两行（"● 录制" / "128 帧"），状态和数字都看得见。
        bRec.setTextSize(10);
        /**
         * 「标记」：只在**录制中**出现。点一下会在 marks.csv 记一行，并**存一张地图快照**
         * （map-kNNNN-*.bin）。用途：用户要复现的是"扫完一个地方、**再回去扫一遍**"，
         * 有了"回扫前 / 回扫后"两张地图快照，就能直接比"原来那些体素被改成了什么样"，
         * 而不用靠重放去猜（重放和手机不是同一条轨迹，见 Recorder 的注释）。
         */
        bMark = btn("标记", v -> {
            if (!Recorder.isRecording()) return;
            Recorder.requestMark("标记");
            toast("已标记，下一帧存地图快照");
        });
        bMark.setTextSize(10);
        bMark.setVisibility(View.GONE);
        for (Button x : new Button[] { bDump, bPause, bSmooth, bNear, bSize, bEngine, bAcc, bSelf, bRec, bMark }) {
            row.addView(x, new LinearLayout.LayoutParams(0, -2, 1f));
        }
        root.addView(row, new LinearLayout.LayoutParams(-1, -2));

        setContentView(root);
        // 外部触发自检（adb 一行命令，不需要人碰手机）
        if (getIntent() != null && getIntent().getBooleanExtra("selftest", false)) {
            stillRequested = getIntent().getBooleanExtra("still", false);
            root.postDelayed(this::runSelfTest, 1500);
        }
        // 远程/定时录制（`--ez record true --ei recordSec 20`）：方便"没人碰手机"的自测与取证
        if (getIntent() != null && getIntent().getBooleanExtra("record", false)) {
            final int sec = Math.max(3, getIntent().getIntExtra("recordSec", 20));
            root.postDelayed(() -> {
                toggleRecord();
                root.postDelayed(() -> {
                    if (Recorder.isRecording()) toggleRecord();
                }, sec * 1000L);
            }, 1500);
        }
        bSize.setText(String.valueOf(n));
        bEngine.setText(shortProvider());
    }

    /** 相机 ⇄ 深度（同一块屏）。只切可见性，不动 Surface。 */
    private void togglePane() {
        showDepth = !showDepth;
        depthView.setVisibility(showDepth ? View.VISIBLE : View.GONE);
        if (cropGuide != null) cropGuide.setVisibility(showDepth ? View.GONE : View.VISIBLE);
        tag.setText(showDepth ? "深度 ⇄ 相机" : "相机 ⇄ 深度");
    }

    /**
     * 累积建图开关。开：从现在这一帧起定尺度、清空地图，之后每帧 ICP 对齐后往里长。
     * 关：回到"只看这一帧"。
     */
    private void toggleAccumulate() {
        if (stitcher == null) return;
        if (stitcher.active) {
            stitcher.stop();
            if (filt != null) filt.unfreeze();
            bAcc.setText("累积关");
            darkRun = 0;
        } else {
            if (!(lastP50 > 0)) {
                toast("还没拿到深度，等一下再开");
                return;
            }
            if (filt != null) filt.freeze();
            // 第一帧没有地图 ⇒ 解不出尺度，用"中位深度 = 2.5 m"定标（Z = 1/(s·inv)）
            stitcher.start(1f / (CloudView.TARGET_Z * lastP50));
            // 地图刚被清空（start 里 tsdf.reset()）⇒ 旧的视图中心/半径对新地图没意义，
            // 不放开拟合就会停在旧视野里（表现为"看不到东西"）。见 CloudView.refit()。
            if (cloud != null) cloud.refit();
            darkRun = 0;
            // 本次累积从"现在"开始算转角：Σ 清零，验轴向时读数才对得上（手转 90° ⇒ Σ≈90°）
            if (imu != null && imu.available()) imu.start();
            bAcc.setText("累积开");
        }
        refresh();
    }

    private Button btn(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextSize(12);
        b.setAllCaps(false);
        b.setPadding(0, dp(6), 0, dp(6));
        b.setOnClickListener(l);
        return b;
    }

    /** 第三行：累积模式下报帧数/点数/ICP 质量，否则报相机。 */
    private String mapText() {
        Stitch t = stitcher;
        if (t != null && t.active) {
            // IMU 两个数一起看：`21°` 是本帧增量，`Σ315°` 是自本次累积开始的总转角。
            // 验轴向就看最后那个字母：绕竖轴摇头应该是 y，报成 x 就是把 yaw 认成 pitch。
            final String imuTxt = (imu != null && imu.available())
                    ? String.format(Locale.US, "%.0f°/Σ%.0f°·%s", imu.lastAngleDeg, imu.accumDeg, imu.axisTag())
                    : "无";
            return String.format(Locale.US,
                    "IMU %s · %s · 挡%.0f%% · s %.3f · %d 帧/%d丢 · %d 体素/%d 块 · ICP %.1f mm/%.0f%% · %d/%d/%d ms",
                    imuTxt, tagZh(t.lastTag), t.lastGatedPct * 100f, t.lastS, t.frames, t.skipped,
                    liveVoxCached, t.blocks(), t.residualMm(), t.inlier() * 100f,
                    t.msTrack, t.msFuse, t.msExtract);
        }
        return cam == null ? "相机未就绪" : cam.info();
    }

    /**
     * 把 {@code Stitch.lastTag} 翻译成中文短标签（**只影响状态条显示，日志里仍写原始 tag**）。
     *
     * <p>为什么：原始 tag 是给脚本/日志看的缩写（`无陀螺` / `融2` / `s!` / `跳·离谱`），
     * 用户复述现象时说不出这些符号；翻译成 `[无陀螺] 融合2` 这种，用户一看就能说
     * "屏幕左上写着无陀螺"。状态条一行放不下长句，所以一律 2~5 个字。
     *
     * <p>拼接顺序由 {@code Stitch} 决定：`s!` 在最外层，然后 `重`，然后 `无陀螺`，最后是基础模式。
     */
    private static String tagZh(String raw) {
        if (raw == null || raw.isEmpty()) return "—";
        String s = raw;
        StringBuilder pre = new StringBuilder();
        // 多个前缀同时出现时（`s!重无陀螺融3`）用空格隔开，状态条上更好读
        if (s.startsWith("s!")) { pre.append("[尺度离群]"); s = s.substring(2); }
        if (s.startsWith("重")) { if (pre.length() > 0) pre.append(' '); pre.append("[重定位]"); s = s.substring(1); }
        if (s.startsWith("无陀螺")) { if (pre.length() > 0) pre.append(' '); pre.append("[无陀螺]"); s = s.substring(3); }
        // 原始 tag 里没有分隔符；这里兼容"无陀螺·融2"这种带点的写法
        while (s.startsWith("·") || s.startsWith(" ")) s = s.substring(1);
        String base;
        if (s.startsWith("跳·")) {
            String why = s.substring(2);
            base = "离谱".equals(why) ? "[物理越界]"
                    : "静".equals(why) ? "[静止跳过]"
                    : "挑帧".equals(why) ? "[挑帧跳过]"
                    : "咬不住".equals(why) ? "[ICP没咬住]"
                    : "[" + why + "跳过]";
            return pre.length() > 0 ? pre + " " + base : base;
        }
        switch (s) {
            case "起": base = "起始"; break;
            case "首": base = "首帧"; break;
            case "新": base = "新视角"; break;
            case "硬融": base = "硬融合"; break;
            case "静融": base = "静止融合"; break;
            case "—": base = "—"; break;
            default:
                base = s.startsWith("融") ? "融合" + s.substring(1) : s;
        }
        return pre.length() > 0 ? pre + " " + base : base;
    }

    private String shortProvider() {
        return DepthNet.XNN.equals(provider) ? "XNN"
                : (DepthNet.CPU.equals(provider) ? "CPU" : "NNAPI");
    }

    /**
     * 把"近景模式"落到 {@link Stitch} 的静态开关上。
     *
     * <p>为什么不改代码默认值：离线台架（`tools/regress.sh` 的 24/60 帧、绕轴）都是**大场景**，
     * 全局截到 1.2 m 会让它们"存活 0%"——那等于把回归闸弄瞎。所以默认值保持中性，
     * **由 App 在启动时打开**，离线要复现就用 `-Ddsh.drop=1 -Ddsh.maxDepth=1.2`。
     */
    private void applyNear() {
        Stitch.maxFuseDepth = nearOn ? 1.2f : 0f;
        Stitch.dropImpossible = nearOn;
        // 逐帧深度尺度标定：只在近景模式下开（真机上实测 313→164 mm，合成大场景上中性）
        Stitch.depthScale = nearOn;
        Stitch.depthField = nearOn;       // ICP 之前扣低阶面偏置（真机实测让假转角从 14° 降下来）
        Stitch.depthField = nearOn;       // ICP 之前扣低阶面偏置（真机实测让假转角从 14° 降下来）
        // 体素：近景 2.5 cm / 截断 5 cm（用户实测：背板 176→141 mm、点数 ×2.5）；远景回到 5/10
        Stitch.voxelM = nearOn ? 0.025f : 0.05f;
        Stitch.truncM = nearOn ? 0.05f : 0.10f;
        if (bNear != null) bNear.setText(nearOn ? "近景开" : "近景关");
    }

    private void refresh() {
        DepthFilter f = filt;
        String st = f == null ? "—" : String.format(Locale.US,
                "抖动 %.1f→%.1f · α%.2f · 运动%.1f · 粗糙%.3f%s", f.instRaw, f.instOut,
                f.alpha, f.move, f.rough, f.spatialOn ? " · 空域" : "");
        // 只报最大的那一项（新的计时一共 7 项，全铺出来状态条就没眼看了）
        final String hotTxt = hotMs > 0 ? String.format(Locale.US, " · 最大%s %d", hotTag, hotMs) : "";
        /**
         * 低光/黑屏提示：连续 {@link #DARK_FRAMES} 帧没有可用输入就明说。
         *
         * <p>为什么必须显式：以往"录了 0 帧"的现象里，最常见的原因就是画面太暗
         * （`inputOk = 亮度>22 && 对比度>0.18` 不成立 ⇒ 这一帧压根没进 Stitch、更没进录制）。
         * 不写出来时用户只会觉得"App 坏了"，写出来至少能说"我这儿太暗"。
         */
        final String darkTxt;
        if (darkRun >= DARK_FRAMES) {
            darkTxt = Recorder.isRecording()
                    ? " · 画面太暗 · 录制中但没有可用帧"
                    : " · 画面太暗";
        } else {
            darkTxt = "";
        }
        String s = String.format(Locale.US,
                "%s %d · 预处理 %d · 推理 %d · 去闪 %d · 3D %d ms · %.1f 帧/秒%s%n"
                        + "去闪%s · %s%n"
                        + "%s%s%s",
                shortProvider(), n, msPre, msRun, msFilt, cloud == null ? 0 : cloud.lastDrawMs, fps, hotTxt,
                (f != null && f.smooth) ? "开" : "关", st,
                mapText(), darkTxt,
                err.isEmpty() ? "" : " · ⚠ " + err);
        status.setText(s);
    }

    private void toast(final String s) {
        runOnUiThread(() -> Toast.makeText(this, s, Toast.LENGTH_SHORT).show());
    }

    // ─────────────────────── 模型加载 ───────────────────────
    private void loadModel() {
        final String pv = provider;
        final int size = n;
        infH.post(() -> {
            long t0 = SystemClock.elapsedRealtime();
            try {
                byte[] m = DepthNet.readAll(getAssets().open(MODEL));
                long t1 = SystemClock.elapsedRealtime();
                DepthNet d = new DepthNet(m, size, pv, threads);
                long t2 = SystemClock.elapsedRealtime();
                d.warmup();
                long t3 = SystemClock.elapsedRealtime();
                DepthNet old = net;
                net = d;
                inv = null;
                if (old != null) old.close();
                loadInfo = String.format(Locale.US, "读模型 %d ms · 建会话 %d ms · 预热 %d ms",
                        t1 - t0, t2 - t1, t3 - t2);
                err = "";
                Log.i(TAG, loadInfo + " | " + d.describe());
                runOnUiThread(this::refresh);
            } catch (Throwable e) {
                err = "模型加载失败 " + e;
                loadInfo = "加载失败";
                Log.e(TAG, "loadModel", e);
                runOnUiThread(this::refresh);
            }
        });
    }

    private void reload(String why) {
        paused = true;
        busy = true;                 // 挡住新帧，等老会话关掉
        alloc(n);                    // 尺寸变了要换数组/位图，必须赶在下一帧之前
        DepthNet old = net;
        net = null;
        if (old != null) {
            infH.post(old::close);
        }
        Log.i(TAG, why);
        infH.post(() -> {
            busy = false;
            loadModel2();
        });
    }

    /** reload 里已经在推理线程上，直接建会话。 */
    private void loadModel2() {
        long t0 = SystemClock.elapsedRealtime();
        try {
            byte[] m = DepthNet.readAll(getAssets().open(MODEL));
            long t1 = SystemClock.elapsedRealtime();
            DepthNet d = new DepthNet(m, n, provider, threads);
            long t2 = SystemClock.elapsedRealtime();
            d.warmup();
            net = d;
            loadInfo = String.format(Locale.US, "读模型 %d ms · 建会话 %d ms", t1 - t0, t2 - t1);
            err = "";
            Log.i(TAG, "reload " + d.describe());
        } catch (Throwable e) {
            err = "重建会话失败 " + e;
            Log.e(TAG, "reload", e);
        }
        paused = false;
        bPause.setText("暂停");
        runOnUiThread(this::refresh);
    }

    private void alloc(int size) {
        chw = new float[3 * size * size];
        invF = new float[size * size];
        inRgb = new int[size * size];
        invArgb = new int[size * size];
        filt = new DepthFilter(size);
        filt.smooth = smoothOn;
        mapper = new Mapping(size);
        stitcher = new Stitch(size);
        imu = new Imu(this);
        if (imu.available()) imu.start();
        filt.forceSpatial = forceSpatial;
        if (bSmooth != null) bSmooth.setText(filt.smooth ? "去闪开" : "去闪关");
        invBmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888);
        depthView.setImageBitmap(invBmp);
    }

    // ─────────────────────── 相机 ───────────────────────
    private void startCamIfReady() {
        // 🔴 必须自己再查一遍权限：Surface 的回调比 requestPermissions 的结果早到，
        //    不看这一行就是 "cannot open camera without camera permission" 直接把 App 打死。
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
        if (preview != null && preview.getHolder().getSurface() != null && preview.getHolder().getSurface().isValid()) {
            cam.setAeLock(aeLock);
            cam.open(preview.getHolder().getSurface());
            // 尺寸在 open() 里同步就定好了 ⇒ 立刻按流宽高比约束控件，避免被拉伸
            preview.setAspect(cam.previewAspect());
            if (cropGuide != null) cropGuide.setAspect(cam.previewAspect());
        }
    }

    @Override public void surfaceCreated(SurfaceHolder h) { startCamIfReady(); }

    @Override public void surfaceChanged(SurfaceHolder h, int f, int w, int ht) { startCamIfReady(); }

    @Override public void surfaceDestroyed(SurfaceHolder h) {
        if (cam != null) cam.close();
    }

    // ─────────────────────── 帧回调（相机线程）───────────────────────
    @Override public boolean wants() {
        return !paused && !busy && net != null;
    }

    @Override public void onRgb(int[] rgb, int w, int h, int rot, long tMs) {
        busy = true;
        final DepthNet d = net;
        /**
         * 🔴 **相机的取帧时间必须一路传下去**（v0.11.3）。
         * 原来只把 rgb 传进 {@link #infer}，tMs 丢了 ⇒ 录制里只有"这一帧处理完的时间"，
         * 于是任何"把 IMU 积分窗口对齐到图像"的尝试都差了一整个推理+建图耗时
         * （实测 ~100-190 ms）。这正是"陀螺/加速度计怎么和深度图耦合"里第一个必须修的东西。
         */
        camTMs = tMs;
        infH.post(() -> infer(d, rgb, w, h, rot));
    }

    /** 最近一帧相机取帧时间（毫秒，elapsedRealtime）。 */
    private volatile long camTMs;
    /** 视差先验（见 {@link FlowPrior}）；尺寸跟着深度网络走。 */
    private FlowPrior flow;
    private int flowN;
    /** 灰度缓冲（视差用，复用）。 */
    private float[] grayF = new float[0];
    /** 上一帧视差先验实际加进去的位移（米），给状态条/录制看。 */
    private float lastFlowM;

    private void infer(DepthNet d, int[] rgb, int w, int h, int rot) {
        final long inferT0 = SystemClock.elapsedRealtime();
        /**
         * 🔴 **开录时的丢帧兜底**（任务 D #1）：见 {@link #recSkipFrame} 的注释。
         *
         * <p>在**最前面**返回（连推理都不做）：这一帧是"开录之前就开始拍"的老帧，
         * 喂进新地图只会污染 k=0。{@code busy} 必须在这里自己放掉 —— 走到了这一行就说明
         * 下面那个 {@code try/finally} 不会执行。
         */
        if (recSkipFrame) {
            recSkipFrame = false;
            busy = false;
            Log.i(TAG, "开录：跳过一帧在飞的旧帧（保 k=0 的首帧标签）");
            return;
        }
        // 每帧清零分段计时：跳帧时别把上一帧的数当成本帧的报出去
        msRawInv = msHeat = msPix = msCloud = msVox = msPush = msRec = 0;
        hotMs = 0;
        hotTag = "-";
        try {
            if (d == null) return;
            if (invArgb.length < d.n * d.n) return;   // 换尺寸的瞬间到期的老帧，丢掉
            DepthFilter f = filt;
            if (f == null || f.n != d.n) return;
            long t0 = SystemClock.elapsedRealtime();
            Yuv.warp(rgb, w, h, rot, d.n, inRgb, chw);
            long t1 = SystemClock.elapsedRealtime();
            inv = d.run(chw);
            long t2 = SystemClock.elapsedRealtime();
            f.apply(inv, inRgb);                      // 空域引导滤波 + 时域 EMA + 归一化稳区间
            long t3 = SystemClock.elapsedRealtime();
            msPre = t1 - t0;
            msRun = t2 - t1;
            msFilt = t3 - t2;

            long now = SystemClock.elapsedRealtime();
            if (lastFrameAt > 0) {
                double dt = (now - lastFrameAt) / 1000.0;
                fps = fps == 0 ? 1.0 / dt : fps * 0.8 + (1.0 / dt) * 0.2;
            }
            lastFrameAt = now;

            /**
             * 录制按钮文字每 10 帧刷一次（见 {@link #updateRecLabel()}）。
             * 这里数的是**处理过的帧**而不是落盘帧，所以"画面太暗、一帧都没录上"时
             * 按钮上的数字会停住不动 —— 这正是要让人一眼看到的现象。
             */
            if (Recorder.isRecording()) {
                recTick++;
                if (recTick == 1 || (recTick % 10) == 0) {
                    runOnUiThread(this::updateRecLabel);
                }
            }

            accRaw += f.instRaw;
            accOut += f.instOut;
            accAlpha += f.alpha;
            accMove += f.move;
            if (++accN >= 50) {
                logInst(d);
            }

            Heat.render(f.displayOut(), d.n, invArgb);   // 冻结区间放宽后要重新铺满显示（见 displayOut）
            long t4 = SystemClock.elapsedRealtime();
            msHeat = t4 - t3;

            // 🔴 反投影必须喂**原始逆深度**（inv），不能喂 f.out：
            //    f.out 是给屏幕看的归一化值（0~1 且被 clamp），Z = k/d 对"归一化后的 d"不是仿射关系，
            //    再取倒数几何整个歪掉（一坨鼓起来的塑料膜）。
            lastP50 = f.p50;
            /**
             * 🔴 **焦距必须乘上裁剪宽高比**（v0.11.8）：网络吃的是中心正方裁剪后的图，
             * 原来的 {@code fRatio·n} 漏了这个因子 ⇒ f 被低估 1.33~1.78 倍 ⇒ 横向坐标被高估、
             * 地图被拉宽。详见 {@link Cam#cropAspect()} 的注释（纯旋转标定段验证出来的）。
             */
            final float fRatio = cam == null ? 0.8f : cam.focalRatio();
            final float crop = cam == null ? 1f : cam.cropAspect();
            final float fpx = fRatio * d.n * crop;
            final float ctr = (d.n - 1) * 0.5f;
            if (flow == null || flowN != d.n) { flow = new FlowPrior(d.n); flowN = d.n; }
            if (stitcher != null && stitcher.active) {
                // 累积：尺度锚定 → 帧到图跟踪 → TSDF 融合 → 提取（顺序写死在 Stitch 里）
                float spread = f.p50 > 0 ? (f.p98 - f.p2) / f.p50 : 0;
                boolean inputOk = f.luma > 22f && spread > 0.18f;
                // 连续不可用帧计数：给状态条的「画面太暗 / 录制中但没有可用帧」用
                darkRun = inputOk ? 0 : Math.min(darkRun + 1, 100000);
                Cloud cc = null;
                if (inputOk) {
                    // 🔴 喂**滤波后**的深度：原始 inv 每帧抖 3~4 cm，直接融合会在表面铺一层"毛"
                    long tr0 = SystemClock.elapsedRealtime();
                    f.toRawInv(invF);
                    msRawInv = SystemClock.elapsedRealtime() - tr0;
                    /**
                     * 🔴 **陀螺先验默认关**（v0.11.6）。
                     *
                     * <p>真机录制（`.tmp/rec/board3`）里相机朝向在 24 帧内翻了 **141°**，
                     * 而用户只是左右扫 ±20°。原因是陀螺给的方向与几何解出来的转角**近乎正交**
                     * （R²=0.055、48 种轴映射最好夹角中位 82.7°），平面场景里 ICP 又修不回旋转。
                     * 离线同一段数据：关掉陀螺先验后地图从 2.57×2.94×1.85 缩到 1.85×1.34×1.26 米。
                     * （合成台架里陀螺是"对的"，所以那条结论不能直接搬到真机。）
                     */
                    float[] hint = (imu != null && imu.available() && Stitch.useGyroPrior)
                            ? imu.applyTo(stitcher.prior) : null;
                    /**
                     * 🔴 **视差当平移先验**（v0.11.5）：原来平移先验是"零位移"，
                     * 平面场景里 ICP 会沿平面滑走（实测真实 0.3~5 cm/帧，ICP 却"修正"200 mm）。
                     * 这里用相邻帧的图像视差给一个像样的平移起点，剩下的交给 ICP。
                     * 离线验证（`tools/replay/Refilter --imgprior 1`）：轨迹 16.5 m → 9.8 m，
                     * 再配合"夹住修正"→ 4.9 m（真实约 2 m）。
                     */
                    if (flow != null && flowN == d.n && Stitch.useFlowPrior) {
                        if (hint == null) hint = stitcher.prior.clone();
                        if (grayF.length < d.n * d.n) grayF = new float[d.n * d.n];
                        for (int i = 0; i < d.n * d.n; i++) {
                            final int c = inRgb[i];
                            grayF[i] = (((c >> 16) & 0xff) * 299 + ((c >> 8) & 0xff) * 587
                                    + (c & 0xff) * 114) * 0.001f;
                        }
                        final int[] sh = flow.shift(grayF);
                        if (sh != null) {
                            final float zMed = 1f / (stitcher.s * f.p50);
                            lastFlowM = FlowPrior.applyTo(hint, sh[0], sh[1], zMed, fpx,
                                    PoseGuard.MAX_FRAME_T);
                        }
                    }
                    // 🔴 量**整条 push**，不只它内部那三个分项：Stitch 里的 tsdf.raycast()
                    //    和 MonoScale 尺度拟合都在 msTrack/msFuse/msExtract **之外**，
                    //    正是"整帧 900、分项加起来 200"的嫌疑之一。
                    long tpu0 = SystemClock.elapsedRealtime();
                    cc = stitcher.push(invF, d.n, d.n, fpx, ctr, ctr, inRgb, hint);
                    msPush = SystemClock.elapsedRealtime() - tpu0;
                    // 录制：把「喂进去的 inv + 先验」和「吐出来的位姿」一起落盘，供电脑原样重放
                    if (Recorder.isRecording()) {
                        // 🔴 cx/cy 必须传**同一个 ctr**（(n-1)/2），不能让它自己猜 n/2 ——
                        //    差半个像素，重放就永远不是同一条轨迹。
                        final long trc0 = SystemClock.elapsedRealtime();
                        Recorder.setRawYuv(cam == null ? null : cam.takeRawYuv());
                        Recorder.frame(invF, d.n, fpx, ctr, ctr, inRgb,
                                hint, stitcher.prior, stitcher, msPush,
                                inv, f, camTMs);
                        msRec = SystemClock.elapsedRealtime() - trc0;   // map.txt 第 28 列
                    }
                    msMap = stitcher.msTrack + stitcher.msFuse;
                    logMap();
                }
                if (cloud != null && cc != null) {
                    long tc0 = SystemClock.elapsedRealtime();
                    cloud.setCloud(cc);
                    msCloud = SystemClock.elapsedRealtime() - tc0;
                }
            } else if (mapper != null) {
                darkRun = 0;        // 单帧模式没有"进不进图"这回事，暗帧提示只对累积/录制有意义
                Frame fr = mapper.frame();
                // 🔴 用**滤波后**的深度反投影：原始 inv 每帧抖 3~4 cm，直接建图会在真实表面
                //    两侧铺一层"毛"，点云数量暴涨、ICP 残差也跟着涨（实测 43 mm）。
                long tr0 = SystemClock.elapsedRealtime();
                f.toRawInv(invF);
                msRawInv = SystemClock.elapsedRealtime() - tr0;
                fr.build(invF, inRgb, fRatio, CloudView.TARGET_Z * f.p50);
                if (cloud != null) {
                    long tc0 = SystemClock.elapsedRealtime();
                    cloud.setCloud(fr);
                    msCloud = SystemClock.elapsedRealtime() - tc0;
                }
                if (icpTest && !icpTestDone) {
                    icpTestDone = true;
                    try {
                        String r = mapper.selfTest(fr);
                        java.io.File f2 = new java.io.File(Dump.dir(this), "icp.txt");
                        try (java.io.FileOutputStream fo = new java.io.FileOutputStream(f2)) {
                            fo.write(r.getBytes("UTF-8"));
                        }
                        Log.i(TAG, "ICP 自测:" + r);
                    } catch (Throwable e) {
                        Log.e(TAG, "icpTest", e);
                    }
                }
            }

            if (dumpReq > 0) {
                dumpReq = 0;
                try {
                    String meta = String.format(Locale.US,
                            "n=%d\nprovider=%s\npre_ms=%d\nrun_ms=%d\nsrc=%dx%d\nrot=%d\nsession=%s\n",
                            d.n, d.provider, msPre, msRun, w, h, rot, loadInfo.replace('\n', ' '));
                    File dir = Dump.save(MainActivity.this, Dump.stamp(), d.n, inv, inRgb, invArgb, meta);
                    toast("已存 " + dir.getAbsolutePath());
                } catch (Throwable e) {
                    err = "存帧失败 " + e;
                    toast(err);
                }
            }

            if (benchReq) {
                benchReq = false;
                bench(d);
            }
            if (selfTest && !selfTestDone) {
                selfTestDone = true;
                bench(d);                       // 跑分结果写 dump/bench.txt
            }

            if (d.n == invBmp.getWidth()) {
                long tp0 = SystemClock.elapsedRealtime();
                invBmp.setPixels(invArgb, 0, d.n, 0, 0, d.n, d.n);
                msPix = SystemClock.elapsedRealtime() - tp0;
                // 投递时刻记下来：UI 线程什么时候真正开始跑、跑来花多久，都从这里量。
                // （真正的 GPU 合成在下一个 vsync，不在这个数里；那部分看 CloudView.lastDrawMs）
                final long tPost = SystemClock.elapsedRealtime();
                runOnUiThread(() -> {
                    long u0 = SystemClock.elapsedRealtime();
                    depthView.invalidate();
                    refresh();
                    long u1 = SystemClock.elapsedRealtime();
                    // volatile 写：下一帧 infer 落盘时会把这三个数一起写进 map.txt（-1 帧偏移）
                    msUiWait = u0 - tPost;
                    msUiRun = u1 - u0;
                    msUiLag = u1 - tPost;
                });
            }
        } catch (Throwable e) {
            err = "推理失败 " + e;
            Log.e(TAG, "infer", e);
            runOnUiThread(this::refresh);
        } finally {
            long tEnd = SystemClock.elapsedRealtime();
            msFrame = (int) (tEnd - inferT0);
            // 状态条只挂一项：谁最大就报谁（落盘/UI 两列是上一帧的，见 logMap 注释）。
            // 比的是**"失踪嫌疑"**这几段，不比 push 总额 —— 后者一定最大，会把别的都盖住。
            hot("反投", msRawInv);
            hot("着色", msHeat);
            hot("像素", msPix);
            hot("点云", msCloud);
            hot("体素", msVox);
            hot("tsdf", pushGap());
            hot("落盘", msLog);
            hot("录制", msRec);
            hot("UI", msUiLag);
            // 本帧的 map.txt 行要等 msFrame 定下来才能算"剩余"，所以落盘挪到帧末。
            flushMapLog();
            busy = false;
        }
    }

    /** 记"当前最大的那一项"，供状态条显示。 */
    private void hot(String tag, long ms) {
        if (ms > hotMs) {
            hotMs = ms;
            hotTag = tag;
        }
    }

    /**
     * `push` 里**没被它自己计时**的那一段：`tsdf.raycast()` + `MonoScale` 尺度拟合。
     *
     * 这是"整帧 900、分项 200"最像的洞 —— Stitch 里这两步都在它自己的 t0 之前，
     * 所以既不在 msTrack 也不在 msFuse/msExtract。Stitch 不许改，只能从外面相减。
     */
    private long pushGap() {
        Stitch t = stitcher;
        if (t == null || msPush <= 0) return 0;
        long gap = msPush - (t.msTrack + t.msFuse + t.msExtract);
        return gap > 0 ? gap : 0;
    }

    /**
     * 录制开关：录「每帧的 inv + 先验 + 输出位姿 + 诊断」和「原始 IMU 样本」到
     * {@code dump/rec-<时间戳>/}。用 `adb pull /sdcard/Android/data/com.dsh.scan/files/dump/` 取回。
     *
     * <p>为什么录 inv 而不是深度：`inv = 1/z` 的量化误差对深度是**相对**的（1/20000），
     * 在 1 m 处只有 50 µm、3 m 处 0.45 mm；录深度则会在远处放大误差。
     */
    private void toggleRecord() {
        // ③ 连续两次录制：上一次留下的丢帧标志不能带到这一次（它会白吃一帧）
        recSkipFrame = false;
        if (Recorder.isRecording()) {
            java.io.File d = Recorder.dir();
            int n = Recorder.frameCount();
            /**
             * 🔴 停录前先落一张**最终地图快照**，但**必须等推理线程空下来**再读地图：
             * 地图是推理线程的共享数组，UI 线程直接读会拿到"融了一半"的版本
             * —— 那样这张快照本身就是脏的，拿它做差分等于自己骗自己。
             * 做法：先 `paused` 挡住新帧，再等 `busy` 落回 false（最多 2 s）。
             */
            final boolean wasPaused = paused;
            paused = true;
            for (int i = 0; i < 200 && busy; i++) SystemClock.sleep(10);
            final String mapName = Recorder.snapshot(stitcher, "final");
            Recorder.stop();
            // ② 用户中止录像：把丢帧标志清掉，否则下一次开录会白丢一帧
            recSkipFrame = false;
            paused = wasPaused;
            // 🔴 目录大小要**停完之后**再算：stop() 里才 flush/close，之前数到的是半截。
            final long bytes = Recorder.dirBytes(d);
            bRec.setText("录制");
            if (bMark != null) bMark.setVisibility(View.GONE);
            darkRun = 0;
            toast(String.format(Locale.US, "已停止：%s · %.1f MB · %d 帧%s",
                    d == null ? "?" : d.getName(), bytes / 1048576.0, n,
                    mapName == null ? "" : " · 地图 " + mapName));
        } else {
            /**
             * 🔴 录制**必须**在累积管线上：单帧模式不走 `Stitch.push`，录不到任何帧
             * （第一次自测就踩到了：imu.csv 有 1200 行、frames.csv 只有表头）。
             * 所以开始录制时如果累积是关的，**自动打开**，并告诉用户。
             */
            if (!(lastP50 > 0)) {
                toast("还没拿到深度，等一秒再点录制");
                return;
            }
            /**
             * 🔴 **录制必须从"空地图"开始**，否则录下来的那一段在电脑上永远重放不回来。
             *
             * <p>踩到的：录制按钮是 App 已经跑了 1.5 s 之后才点，那时手机上已经建了一段地图
             * ⇒ 重放从头开始 ⇒ **第 0 帧就分叉**（实测重放保真 200 mm / 7.1°，等于整段作废）。
             * 所以开录时把管线**重启一次**（`start()` 会 `tsdf.reset()`），
             * 代价是屏幕上地图清空 —— 录制本来就是"从头扫一遍"，这个语义是对的。
             *
             * <p>🔴 **v0.11.10 补的第二层（任务 D #1）：不只是"地图空"，还得"没人在往新地图里推"**。
             * 老代码 `stitcher.start()` 之后紧接着 `Recorder.start()`，中间如果推理线程正好在
             * 跑上一帧，它会把那一帧推进**新地图**：那一帧占掉了 `Stitch` 的「首」标签却没被录下来，
             * 于是录制的 k=0 写成「新」（v9 就是这样，k=0 inlier=0 / corrMm=0）。
             * 修法分两步：
             * <ol>
             *   <li><b>先把门关上再清图</b>：`paused=true` 挡住相机新帧（`wants()` 立刻为 false），
             *       再等 `busy` 落回 false（最多 2 s）—— 在飞的那一帧跑完，它的 push 落在**旧**地图上，
             *       随后跟着 `stop()` 一起扔掉。等不到也不会死锁：推理线程从不阻塞等 UI 线程
             *       （`runOnUiThread` 是异步投递），所以 `busy` 一定会在 `infer` 的 finally 里放掉。
             *       这条和停录分支用的是同一套"先 pause 再等 busy"的办法。</li>
             *   <li><b>兜底跳帧</b>：真等不到（2 s 超时）才置 {@link #recSkipFrame}，让下一帧在
             *       `infer` 开头直接返回。排干净了**不置位**，否则会白丢一帧真正的新帧。</li>
             * </ol>
             */
            final boolean wasPaused = paused;
            paused = true;                                 // ① 先关门：相机不再交新帧
            for (int i = 0; i < 200 && busy; i++) SystemClock.sleep(10);
            /**
             * ② 多等 20 ms 再判一次：相机线程可能**正好在 `paused=true` 前后**过了
             * {@code wants()}（它先 set `busy` 再 post）。这 20 ms 把那一帧暴露出来；
             * 暴露了就继续等，没暴露就说明真的空了。**不需要**担心"新帧混进来"——
             * 门已经关了，任何迟到的 `busy` 都只可能是老帧。
             */
            SystemClock.sleep(20);
            for (int i = 0; i < 200 && busy; i++) SystemClock.sleep(10);
            final boolean drained = !busy;                 // 在飞的那一帧是否真的跑完了
            stitcher.stop();
            if (filt != null) filt.freeze();
            final float s0 = 1f / (CloudView.TARGET_Z * lastP50);
            stitcher.start(s0);
            recSkipFrame = !drained;                       // ③ 兜底：没排干净就丢下一帧
            // 地图被 start() 清空了 ⇒ 视图必须重新拟合，否则会停在旧中心/旧半径里"看不到东西"
            if (cloud != null) cloud.refit();
            if (imu != null && imu.available()) imu.start();
            bAcc.setText("累积开");
            int n = (filt != null && filt.n > 0) ? filt.n : 320;
            Recorder.start(Dump.dir(this), n, recMeta(s0));
            /**
             * 🔴 开文件失败（存储满 / 目录不可写）⇒ 这一次录制作废（`Recorder.start` 里已
             * 把 `active` 置 null，只留了一行日志）。这里必须**显式**告诉用户并把门重新关上：
             * 否则表现为"点了录制、帧数一直是 0"，而且 `recSkipFrame` 还会白吃掉一帧。
             */
            if (!Recorder.isRecording()) {
                recSkipFrame = false;                      // ① 启动失败 → 复位
                paused = wasPaused;
                toast("开始录制失败：写不了文件（存储满了？）");
                refresh();
                return;
            }
            paused = wasPaused;                            // ④ 放行：下一帧就是空地图上的第一帧
            recTick = 0;
            darkRun = 0;
            if (bMark != null) bMark.setVisibility(View.VISIBLE);
            updateRecLabel();
            // 说清楚"屏幕会清空"：不是坏了，是录制的语义要求从头建图（见上面那段）
            toast("开始录制：从头建图，屏幕会清空（有意设计）");
        }
        refresh();
    }

    /**
     * 录制的额外元信息（写进 meta.txt 的 `key=value` 行）。
     *
     * <p>为什么要有：重放要"和手机一致"，就得知道手机当时**用的是哪一版、哪种配置**。
     * 尤其是 {@code s0}（开录那一刻的尺度起点）—— 重放现在靠"第 0 帧的 lastS"反推，
     * 但那是 firstFrame 之后的值；把 s0 也录下来，将来能查"是不是起点就不一样"。
     */
    /**
     * **把"以后可能会用到"的一切都写进 meta.txt**（v0.11.17，用户要求"别老让我录"）。
     *
     * <p>原则：凡是会影响重建结果、或事后需要用来复现/校准的量，一律落盘。
     * 这些值以后可以变，但录下来的必须是**当时实际生效的那一份**，否则离线重跑等于猜。
     */
    private void dumpAllMeta(StringBuilder sb) {
        sb.append("recFormat=3\n");
        // 设备
        sb.append("device=").append(android.os.Build.MANUFACTURER).append(' ').append(android.os.Build.MODEL).append('\n');
        sb.append("android=").append(android.os.Build.VERSION.RELEASE).append(" (SDK ").append(android.os.Build.VERSION.SDK_INT).append(")\n");
        sb.append("abi=").append(android.os.Build.SUPPORTED_ABIS.length > 0 ? android.os.Build.SUPPORTED_ABIS[0] : "?").append('\n');
        // 相机
        if (cam != null) {
            sb.append("camInfo=").append(cam.info().replace('\n', ' ')).append('\n');
            sb.append("focalRatio=").append(String.format(Locale.US, "%.8f", cam.focalRatio())).append('\n');
            sb.append("previewAspect=").append(String.format(Locale.US, "%.6f", cam.previewAspect())).append('\n');
        }
        sb.append("n=").append(n).append('\n');
        sb.append("targetZ=").append(String.format(Locale.US, "%.4f", CloudView.TARGET_Z)).append('\n');
        sb.append("nearMode=").append(nearOn).append('\n');
        // 管线开关（实际值，不是"用户设了什么"）
        sb.append("st.voxelM=").append(String.format(Locale.US, "%.4f", Stitch.voxelM)).append('\n');
        sb.append("st.truncM=").append(String.format(Locale.US, "%.4f", Stitch.truncM)).append('\n');
        sb.append("st.maxBlocks=").append(Stitch.maxBlocks).append('\n');
        sb.append("st.maxFuseDepth=").append(String.format(Locale.US, "%.3f", Stitch.maxFuseDepth)).append('\n');
        sb.append("st.dropImpossible=").append(Stitch.dropImpossible).append('\n');
        sb.append("st.dropKeepsPose=").append(Stitch.dropKeepsPose).append('\n');
        sb.append("st.depthScale=").append(Stitch.depthScale).append('\n');
        sb.append("st.depthField=").append(Stitch.depthField).append('\n');
        sb.append("st.depthBiasFix=").append(Stitch.depthBiasFix).append('\n');
        sb.append("st.mapAgreeMm=").append(String.format(Locale.US, "%.4f", Stitch.mapAgreeMm)).append('\n');
        sb.append("st.axisIntoDepth=").append(Stitch.axisIntoDepth).append('\n');
        sb.append("st.axisMaxM=").append(String.format(Locale.US, "%.3f", Stitch.axisMaxM)).append('\n');
        sb.append("st.flowPrimary=").append(Stitch.flowPrimary).append('\n');
        sb.append("st.flowPose=").append(Stitch.flowPose).append('\n');
        sb.append("st.flowPrior=").append(Stitch.flowPrior).append('\n');
        sb.append("st.flowSignT=").append(Stitch.flowSignT).append('\n');
        sb.append("st.clampRotation=").append(Stitch.clampRotation).append('\n');
        sb.append("st.clampCorrection=").append(Stitch.clampCorrection).append('\n');
        sb.append("st.carveOn=").append(Stitch.carveOn).append('\n');
        sb.append("st.orthoPose=").append(Stitch.orthoPose).append('\n');
        sb.append("pg.maxFrameR=").append(String.format(Locale.US, "%.3f", PoseGuard.MAX_FRAME_R)).append('\n');
        sb.append("pg.maxFrameT=").append(String.format(Locale.US, "%.3f", PoseGuard.MAX_FRAME_T)).append('\n');
        // 传感器可用性（"这段有没有加速度/磁力"不该靠猜）
        sb.append("sensorHas=").append(imu == null ? "?" : imu.sensorSummary()).append('\n');
        // 文件清单（离线工具按它决定读什么）
        sb.append("files=inv.f32,rawinv.f32,gray.u8,rgb.u16,raw.yuv,imu.csv,frames.csv,marks.csv,meta.txt\n");
    }

    private String recMeta(float s0) {
        StringBuilder sb = new StringBuilder(256);
        try {
            android.content.pm.PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
            sb.append("versionCode=").append(Build.VERSION.SDK_INT >= 28 ? pi.getLongVersionCode()
                    : pi.versionCode).append('\n');
            sb.append("versionName=").append(pi.versionName).append('\n');
        } catch (Throwable ignore) {
            sb.append("versionCode=?\n");
        }
        sb.append("s0=").append(String.format(Locale.US, "%.6f", s0)).append('\n');
        sb.append("p50AtStart=").append(String.format(Locale.US, "%.6f", lastP50)).append('\n');
        sb.append("netN=").append(net == null ? 0 : net.n).append('\n');
        sb.append("frameW=").append(cam == null ? 0 : cam.frameW()).append('\n');
        sb.append("frameH=").append(cam == null ? 0 : cam.frameH()).append('\n');
        sb.append("cropAspect=").append(cam == null ? 1 : cam.cropAspect()).append('\n');
        sb.append("provider=").append(provider).append('\n');
        sb.append("filterSmooth=").append(filt != null && filt.smooth).append('\n');
        sb.append("accumOn=true\n");
        // 复现用的开关快照（默认都没设 ⇒ 记成 default，将来一眼能看出"这段录是在什么配置下跑的"）
        for (String k : new String[]{"dsh.maxT", "dsh.iters", "dsh.voxel", "dsh.trunc", "dsh.kLimit",
                "dsh.softGyro", "dsh.constRot", "dsh.relocEvery", "dsh.gyroBad", "dsh.pinStride",
                "dsh.repeatBudget"}) {
            final String v = System.getProperty(k);
            sb.append(k).append('=').append(v == null ? "default" : v).append('\n');
        }
        sb.append("pinStrideNow=").append(stitcher == null ? 0 : stitcher.tracker.strideNow()).append('\n');
        dumpAllMeta(sb);
        return sb.toString();
    }

    /**
     * 录制按钮文字：`● 录制 N 帧` / `录制`。
     *
     * <p>为什么要带帧数：之前出现过"录了 0 帧"，而按钮只写「停录」，用户无从判断
     * 到底录上没有。帧数直接写在按钮上，0 就是 0，藏不住。
     * 由 {@link #infer} 每 10 帧（录制期间处理过的帧）刷一次，避免每帧 setText 触发布局。
     */
    private void updateRecLabel() {
        if (bRec == null) return;
        if (Recorder.isRecording()) {
            bRec.setText(String.format(Locale.US, "● 录制 %d 帧", Recorder.frameCount()));
        } else if (!"录制".contentEquals(bRec.getText())) {
            bRec.setText("录制");
        }
    }

    /**
     * 设备内自检：跑一整段合成扫描（`SelfTest.runScan`），把指标写进 `dump/selftest.txt`。
     *
     * <p>为什么要有它：**验收不能要求用户举着手机**。这套自检用的是和电脑台架、和真机管线
     * **同一份 `Stitch`/`Tracker`/`Tsdf`**，只是"喂"的是合成场景 + 带延迟/零偏的陀螺。
     * 于是"装机后到底行不行"变成一条 adb 命令就能拿到数字的事：
     * <pre>adb shell am broadcast -a com.dsh.scan.SELFTEST</pre>
     * 或直接点界面上的「自检」。
     */
    private void runSelfTest() {
        if (selfTesting) return;
        selfTesting = true;
        refresh();
        new Thread(() -> {
            String line;
            try {
                long t0 = SystemClock.elapsedRealtime();
                // 上一次自检可能改过这些静态开关，跑之前先复位（它们是 static，不复位就是粘的）
                SelfTest.still = stillRequested;
                SelfTest.imuDelayMs = 60f;
                SelfTest.epsPct = 1.5f;
                SelfTest.noiseScale = 1f;
                SelfTest.truthPose = false;
                SelfTest.noImu = false;
                SelfTest.noDegen = false;
                line = stillRequested ? SelfTest.stillReport() : SelfTest.selfTestReport();
                SelfTest.still = false;
                line = String.format(Locale.US, "%s | %d ms | %s",
                        line, SystemClock.elapsedRealtime() - t0, Build.MODEL);
            } catch (Throwable e) {
                line = "自检失败: " + e;
            }
            try (java.io.FileOutputStream fo = new java.io.FileOutputStream(
                    new java.io.File(Dump.dir(this), "selftest.txt"), true)) {
                fo.write((line + "\n").getBytes("UTF-8"));
            } catch (Throwable ignore) {
                // 自检结果文件写不进去不影响本次自检的结论（结果已经在下面的 Toast 里），
                // 但要让 adb logcat 里看得到"为什么 dump/selftest.txt 没更新"。
                Log.w(TAG, "写 selftest.txt 失败");
            }
            final String out = line;
            selfTesting = false;
            runOnUiThread(() -> {
                toast(out.length() > 90 ? out.substring(0, 90) + "…" : out);
                refresh();
            });
        }, "selftest").start();
    }

    /**
     * 外部触发自检（**不需要人碰手机**）：
     * `adb shell am start -n com.dsh.scan/.MainActivity --ez selftest true`
     */
    @Override
    protected void onNewIntent(android.content.Intent it) {
        super.onNewIntent(it);
        setIntent(it);
        if (it != null && it.getBooleanExtra("selftest", false)) {
            stillRequested = it.getBooleanExtra("still", false);
            runSelfTest();
        }
    }

    /**
     * 每帧落一行建图日志到 `files/dump/map.txt`（华为这机器 logcat 吞日志，只能写文件）。
     *
     * 为什么要逐帧：屏幕上的状态条只显示**最新一帧**，而"地图为什么糊"要看的是
     * **一串**帧的 (IMU 增量, s, inlier, rms, tag) —— 糊之前通常有一段 inlier 掉下去、
     * 或者 s 在飘。截图看不出来，只能落盘再对着看。
     *
     * 前 15 列格式**不许动**（有分析脚本按列号取值）：
     * ```
     * 1帧号 2IMU增量 3累计 4轴 5s 6inlier% 7rms(mm) 8覆盖% 9tag 10挡% 11块
     * 12跟踪ms 13融合ms 14提取ms 15ICP修正(°/mm) 16整帧ms
     * ```
     * 后面追加的 12 列是"耗时归因"（见 {@link #flushMapLog()}）：
     * ```
     * 17反投 18着色 19取像素 20点云 21体素 22落盘* 23UI等* 24UI做* 25UI总* 26push总 27剩余 28录制帧
     * ```
     * （带 * 的 4 列是**上一帧**的数：它们要等本帧写完之后才知道，只能滞后一行报。）
     * **26 push总** 是 `stitch.push()` 的整条耗时：它减去 12/13/14 三列，剩下的就是
     * Stitch 里 `tsdf.raycast()` + 尺度拟合那段从来没被计时过的时间 —— 这正是"失踪部分"。
     * **28 录制帧**（v0.11.10 追加）是 `Recorder.frame` 自己的耗时：任务 F 的"录制时 ≥5.5 帧/秒"
     * 到底卡在哪，就看这一列和 16 列（整帧）的差。不录的时候是 0。
     * 只描述事实，不影响任何算法。
     */
    private void logMap() {
        Stitch t = stitcher;
        if (t == null || !t.active) return;
        try {
            // 这活只在工作线程做一次（UI 线程每帧扫 55 万个体素就是白送的掉帧）。
            // 但它本身就吃时间 —— 计时，别让它躲在"整帧"里当无名氏。
            long tv0 = SystemClock.elapsedRealtime();
            liveVoxCached = t.liveVoxels();
            msVox = SystemClock.elapsedRealtime() - tv0;
            pendingLine = String.format(Locale.US,
                    "%d %.2f %.1f %s %.4f %.0f %.1f %.1f %s %.0f %d %d/%d/%d %.2f %.0f %d",
                    t.frames,
                    imu == null ? 0f : imu.lastAngleDeg,
                    imu == null ? 0f : imu.accumDeg,
                    imu == null ? "-" : imu.axisTag(),
                    t.lastS, t.inlier() * 100f, t.residualMm(), t.lastCoverage * 100f,
                    t.lastTag, t.lastGatedPct * 100f, t.blocks(),
                    t.msTrack, t.msFuse, t.msExtract,
                    t.corrDeg(), t.corrMm(), msFrame);
        } catch (Throwable e) {
            // 拼串/取数出错不该让整帧挂掉（map.txt 只是诊断），但要留痕：
            // 否则"map.txt 少了这一段"会被误读成"那段没跑"。
            Log.w(TAG, "logMap 失败", e);
        }
    }

    /**
     * 帧末把本帧那行日志补完并落盘：在 15 列之后追加计时列。
     *
     * 为什么挪到帧末：`msFrame`（整帧）和"剩余"只有整条 infer 跑完才有；UI 侧的三个数
     * 更要等 UI 线程跑完（下一帧才读得到，所以那三列是**上一帧**的，有 1 帧偏移）。
     * 单写者（推理线程），行序 = 帧序，不破坏按列解析。
     */
    private void flushMapLog() {
        final String head = pendingLine;
        if (head == null) return;
        pendingLine = null;
        try {
            long tl0 = SystemClock.elapsedRealtime();
            // 已知分项之和（UI 那几项和整帧是并行关系，不算进"剩余"）
            long known = msPre + msRun + msFilt + msRawInv + msHeat + msPix + msCloud
                    + msVox + msLog + msRec
                    + (msPush > 0 ? msPush : msMap + (stitcher == null ? 0 : stitcher.msExtract));
            msOther = msFrame - known;
            final String line = head + String.format(Locale.US,
                    " %d %d %d %d %d %d %d %d %d %d %d %d",
                    msRawInv, msHeat, msPix, msCloud, msVox, msLog,
                    msUiWait, msUiRun, msUiLag, msPush, msOther, msRec);
            try (java.io.FileOutputStream fo = new java.io.FileOutputStream(
                    new java.io.File(Dump.dir(this), "map.txt"), true)) {
                fo.write((line + "\n").getBytes("UTF-8"));
            }
            msLog = SystemClock.elapsedRealtime() - tl0;   // 下一行才报得到（同样是 -1 帧偏移）
        } catch (Throwable e) {
            // 同上：这一行 map.txt 丢了要能从 logcat 认出来，不能静默
            Log.w(TAG, "flushMapLog 失败", e);
        }
    }

    /** 每 50 帧落一行抖动统计（华为这机器 logcat 吞日志，只能写文件）。 */
    private void logInst(DepthNet d) {
        try {
            String line = String.format(Locale.US,
                    "%s n=%d 去闪=%s 帧=%d 抖动 原始=%.1f 输出=%.1f α=%.2f 运动=%.1f",
                    d.provider, d.n, smoothOn ? "开" : "关", accN,
                    accRaw / accN, accOut / accN, accAlpha / accN, accMove / accN);
            try (java.io.FileOutputStream fo = new java.io.FileOutputStream(
                    new java.io.File(Dump.dir(this), "inst.txt"), true)) {
                fo.write((line + "\n").getBytes("UTF-8"));
            }
            Log.i(TAG, line);
        } catch (Throwable e) {
            // 抖动统计只是诊断，写不进去不中断推理；但"每 50 帧一行"突然没了要能查
            Log.w(TAG, "logInst 失败", e);
        }
        accRaw = accOut = accAlpha = accMove = 0;
        accN = 0;
    }

    /** 同一份输入连跑 30 次，报 min/p50/p95 —— 「<150 ms」这条验收要拿它说话。 */
    private void bench(DepthNet d) {
        try {
            d.run(chw);   // 预热一次（第一次要分配 arena）
            int k = 30;
            long[] t = new long[k];
            for (int i = 0; i < k; i++) {
                long a = SystemClock.elapsedRealtimeNanos();
                d.run(chw);
                t[i] = (SystemClock.elapsedRealtimeNanos() - a) / 1000000L;
            }
            long[] s = t.clone();
            java.util.Arrays.sort(s);
            long min = s[0], p50 = s[k / 2], p95 = s[(int) (k * 0.95)];
            double avg = 0;
            for (long x : t) avg += x;
            avg /= k;
            String line = String.format(Locale.US,
                    "%s n=%d threads=%d min=%d p50=%d p95=%d avg=%.1f",
                    d.provider, d.n, threads, min, p50, p95, avg);
            // 落到文件：华为这台机器的 logcat 会吞掉应用日志，Toast 又看不清数字
            try (java.io.FileOutputStream fo = new java.io.FileOutputStream(
                    new java.io.File(Dump.dir(this), "bench.txt"), true)) {
                fo.write((line + "\n").getBytes("UTF-8"));
            }
            Log.i(TAG, "跑分 " + line);
            toast(line);
        } catch (Throwable e) {
            toast("跑分失败 " + e);
        }
    }

    @Override protected void onDestroy() {
        if (imu != null) imu.stop();
        if (cam != null) cam.close();
        if (infTh != null) infTh.quitSafely();
        super.onDestroy();
    }
}
