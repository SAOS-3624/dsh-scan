package com.dsh.scan;

import android.app.Activity;
import android.graphics.ImageFormat;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.util.Range;
import android.util.Size;
import android.view.Surface;

import java.util.ArrayList;
import java.util.List;

/**
 * Camera2 采集：直接把 YUV_420_888 交出来，不经过 JPEG。
 *
 * 为什么不用 dsh-eye 那条「硬件 JPEG」的路：JPEG 是**有损**的，而 P1 的 SGBM 靠
 * 逐像素灰度匹配，压缩噪点会直接变成视差噪点；而且编解码一来一回要多花 ~18 ms/帧。
 *
 * 三种尺寸分开理解，别混：
 *   · readerSize —— 分析用，固定挑接近 640×480 的 YUV（够 SGBM，又不太慢）
 *   · previewSize —— 只影响屏幕上那半边的清晰度，和分析无关
 *   · rot —— sensorOrientation，后摄一般 90（画面横躺），要顺时针转正
 */
final class Cam {

    interface Sink {
        /** 相机线程回调前先问一句：还要不要这一帧？（不要就别解码，白花 4 ms） */
        boolean wants();

        /** 已经转成 RGB int[]（0xAARRGGBB）。**数组所有权归 Cam**，下一帧会被覆盖。 */
        void onRgb(int[] rgb, int w, int h, int rot, long tMs);
    }

    private static final String TAG = "DshScanCam";

    private final Activity act;
    private final Sink sink;
    private final Yuv yuv = new Yuv();
    /** 上一帧打包好的原始 YUV（录制时才有；取走即清）。 */
    private byte[] rawYuv;

    /** 取走这一帧的原始 YUV（没有就是 null）。 */
    byte[] takeRawYuv() { final byte[] b = rawYuv; rawYuv = null; return b; }

    private HandlerThread th;
    private Handler h;
    private CameraManager mgr;

    private CameraDevice dev;
    private CameraCaptureSession session;
    private ImageReader reader;
    private Surface preview;

    private int[] rgb = new int[0];
    private int rw, rh;
    private int rot = 90;
    private String camId = "0";
    private Size readerSize, previewSize;
    private volatile boolean opening;
    private boolean aeLock;
    /** focal_px / crop_px：焦距折算比，3D 反投影要用（拿不到就 0 = 让调用方用兜底值）。 */
    private float focalRatio;
    private String lastErr = "";

    Cam(Activity a, Sink s) {
        this.act = a;
        this.sink = s;
        th = new HandlerThread("cam");
        th.start();
        h = new Handler(th.getLooper());
    }

    /** 预览流的宽高比（已按 sensor 旋转折算成"屏幕上看到的方向"）。0 = 还没就绪。 */
    float previewAspect() {
        if (previewSize == null) return 0f;
        int pw = previewSize.getWidth(), ph = previewSize.getHeight();
        return (rot == 90 || rot == 270) ? (float) ph / pw : (float) pw / ph;
    }

    /** 焦距折算比 f_mm / sensorW_mm（= 焦距的像素数 / 图像宽度像素数）。0 = 这台机器没报。 */
    float focalRatio() { return focalRatio; }

    /** 分析用的取帧尺寸（YUV reader 的宽高，未旋转）。 */
    int frameW() { return rw; }
    int frameH() { return rh; }

    /**
     * 🔴 **网络输入是"中心正方裁剪"**（见 {@code Yuv.warp}：{@code s = min(dw,dh)} 再缩放到 n×n）。
     *
     * <p>所以网络图像里的焦距不是 {@code focalRatio × n}，而是
     * {@code focalRatio × max(W,H) × n / min(W,H)} —— 原代码漏了这个宽高比，
     * **焦距被低估了 1.33~1.78 倍**。
     *
     * <p>怎么发现的：纯旋转标定段上，陀螺积分出来的转角和图像位移（= f·Δθ，与深度无关）
     * 差 **1.45 倍**；把 f 改成 341（= 215.6 × 640/480）之后，陀螺的映射系数变成
     * yaw = −0.94·gy、pitch = +0.88·gx —— **标准映射、尺度≈1**。所以那 1.45 倍整个是焦距的锅。
     *
     * <p>影响面极大：横向坐标 x = (u−cx)/f·Z 被高估 1.33~1.78 倍 ⇒ 整张地图被横向拉宽，
     * 而且"地图尺度"这个之前手调的常数（TARGET_Z）也是在错的 f 下标定的。
     */
    int rotDeg() { return rot; }

    float cropAspect() {
        if (rw <= 0 || rh <= 0) return 1f;
        return (float) Math.max(rw, rh) / Math.min(rw, rh);
    }

    /** 锁住 AE/AWB：手机对着固定场景时，自动曝光会来回"呼吸"，网络吃到的输入就一直在变。 */
    void setAeLock(boolean on) { aeLock = on; }

    String info() {
        if (readerSize == null) return "相机未就绪" + (lastErr.isEmpty() ? "" : "（" + lastErr + "）");
        return rw + "×" + rh + " YUV · rot " + rot + " · 预览 " + previewSize;
    }

    void open(Surface previewSurface) {
        if (opening || dev != null) return;
        opening = true;
        this.preview = previewSurface;
        mgr = (CameraManager) act.getSystemService(Activity.CAMERA_SERVICE);
        try {
            camId = pickBack();
            CameraCharacteristics ch = mgr.getCameraCharacteristics(camId);
            float[] fl = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
            android.util.SizeF phys = ch.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
            if (fl != null && fl.length > 0 && phys != null && phys.getWidth() > 0) {
                focalRatio = fl[0] / phys.getWidth();
            }
            Integer so = ch.get(CameraCharacteristics.SENSOR_ORIENTATION);
            rot = so == null ? 90 : so;
            StreamConfigurationMap map = ch.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            readerSize = pickYuv(map, 640, 480);
            previewSize = pickSurface(map, readerSize.getWidth(), readerSize.getHeight());
            rw = readerSize.getWidth();
            rh = readerSize.getHeight();
            rgb = new int[rw * rh];
            Log.i(TAG, "open cam=" + camId + " yuv=" + readerSize + " preview=" + previewSize + " rot=" + rot);
            mgr.openCamera(camId, cb, h);
        } catch (Exception e) {
            opening = false;
            lastErr = e.getClass().getSimpleName() + ":" + e.getMessage();
            Log.e(TAG, "open 失败", e);
        }
    }

    void close() {
        opening = false;
        // 关闭期三个 close 都可能抛（相机已被系统抢走/设备已断），此时没有可做的补救动作，
        // 但**必须留一行日志**：否则"关不掉→下次 open 失败"这条链会一点痕迹都查不到。
        try { if (session != null) session.close(); } catch (Exception e) { Log.w(TAG, "关会话失败", e); }
        session = null;
        try { if (dev != null) dev.close(); } catch (Exception e) { Log.w(TAG, "关设备失败", e); }
        dev = null;
        try { if (reader != null) reader.close(); } catch (Exception e) { Log.w(TAG, "关 Reader 失败", e); }
        reader = null;
    }

    private String pickBack() throws CameraAccessException {
        String fallback = null;
        for (String id : mgr.getCameraIdList()) {
            CameraCharacteristics c = mgr.getCameraCharacteristics(id);
            Integer f = c.get(CameraCharacteristics.LENS_FACING);
            if (f != null && f == CameraCharacteristics.LENS_FACING_BACK) return id;
            if (fallback == null) fallback = id;
        }
        return fallback == null ? "0" : fallback;
    }

    /** 挑一盏「面积最接近目标、但不超过」的 YUV 尺寸；没有就取最小的。 */
    private static Size pickYuv(StreamConfigurationMap map, int tw, int th) {
        Size[] all = map.getOutputSizes(ImageFormat.YUV_420_888);
        if (all == null || all.length == 0) return new Size(640, 480);
        Size best = all[0];
        long target = (long) tw * th;
        long bestScore = Long.MAX_VALUE;
        for (Size s : all) {
            // 只考虑 4 档常见分辨率附近，别选到 4000×3000 那种（一帧 12 MB，GC 会抖）
            if (s.getWidth() > 1920 || s.getHeight() > 1080) continue;
            long area = (long) s.getWidth() * s.getHeight();
            long score = Math.abs(area - target);
            if (score < bestScore) { bestScore = score; best = s; }
        }
        return best;
    }

    private static Size pickSurface(StreamConfigurationMap map, int w, int h) {
        Size[] all = map.getOutputSizes(Surface.class);
        if (all == null || all.length == 0) return new Size(w, h);
        long target = (long) w * h;
        Size best = all[0];
        long bestScore = Long.MAX_VALUE;
        for (Size s : all) {
            if (s.getWidth() > 1920 || s.getHeight() > 1080) continue;
            long score = Math.abs((long) s.getWidth() * s.getHeight() - target);
            if (score < bestScore) { bestScore = score; best = s; }
        }
        return best;
    }

    private final CameraDevice.StateCallback cb = new CameraDevice.StateCallback() {
        @Override public void onOpened(CameraDevice d) {
            dev = d;
            opening = false;
            try { startSession(); } catch (Exception e) {
                lastErr = "建会话失败 " + e.getMessage();
                Log.e(TAG, "startSession 失败", e);
            }
        }

        @Override public void onDisconnected(CameraDevice d) {
            Log.w(TAG, "相机被抢走（onDisconnected）");
            d.close();
            if (dev == d) dev = null;
            opening = false;
        }

        @Override public void onError(CameraDevice d, int code) {
            lastErr = "相机错误 " + code;
            Log.e(TAG, "onError " + code);
            d.close();
            if (dev == d) dev = null;
            opening = false;
        }
    };

    private void startSession() throws CameraAccessException {
        reader = ImageReader.newInstance(rw, rh, ImageFormat.YUV_420_888, 3);
        reader.setOnImageAvailableListener(onImage, h);

        List<Surface> outs = new ArrayList<>();
        if (preview != null && preview.isValid()) outs.add(preview);
        outs.add(reader.getSurface());

        dev.createCaptureSession(outs, new CameraCaptureSession.StateCallback() {
            @Override public void onConfigured(CameraCaptureSession s) {
                session = s;
                try {
                    CaptureRequest.Builder b = dev.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
                    if (preview != null && preview.isValid()) b.addTarget(preview);
                    b.addTarget(reader.getSurface());
                    b.set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);
                    b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON);
                    if (aeLock) {
                        b.set(CaptureRequest.CONTROL_AE_LOCK, Boolean.TRUE);
                        b.set(CaptureRequest.CONTROL_AWB_LOCK, Boolean.TRUE);
                    }
                    // 30 fps 上限：既省电，也避免连续出帧把采集线程占满
                    b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, new Range<>(15, 30));
                    s.setRepeatingRequest(b.build(), null, h);
                    Log.i(TAG, "会话就绪");
                } catch (Exception e) {
                    lastErr = "下发请求失败 " + e.getMessage();
                    Log.e(TAG, "setRepeatingRequest 失败", e);
                }
            }

            @Override public void onConfigureFailed(CameraCaptureSession s) {
                lastErr = "onConfigureFailed（这台机器的输出组合不支持？）";
                Log.e(TAG, lastErr);
            }
        }, h);
    }

    private final ImageReader.OnImageAvailableListener onImage = new ImageReader.OnImageAvailableListener() {
        @Override public void onImageAvailable(ImageReader r) {
            Image img = null;
            try { img = r.acquireNextImage(); } catch (Exception e) { Log.w(TAG, "取帧失败", e); return; }
            if (img == null) return;
            try {
                if (!sink.wants()) return;                 // 上一帧还在算，直接丢
                if (!yuv.load(img)) return;
                if (com.dsh.scan.Recorder.isRecording()) rawYuv = yuv.packRaw(rawYuv);   // 原始数据
                yuv.toRgb(rgb, rw, rh);
                /**
                 * 🔴 必须用**单调时钟**（v0.11.4）：`frames.csv` 的 tNs 和 `imu.csv` 的时间戳
                 * 都是 elapsedRealtime 系，原来这里给的是墙钟 ⇒ 两个时间轴差了一个固定偏移，
                 * 任何"把 IMU 积分窗口对齐到图像"的做法都要先减偏移（实测那两段录制就是靠
                 * 减偏移才让 |a_pose| 与 |a_imu| 的相关系数从 −0.005 变成 0.55）。
                 */
                sink.onRgb(rgb, rw, rh, rot, android.os.SystemClock.elapsedRealtime());
            } catch (Exception e) {
                Log.e(TAG, "取帧失败", e);
            } finally {
                img.close();                                // 必须关，否则 3 张满了就不再回调
            }
        }
    };
}
