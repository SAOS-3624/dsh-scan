package com.dsh.scan;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.View;

import java.util.Arrays;

/**
 * 3D 点云预览：把当前这帧深度的**每一个像素**反投影成三维点，软件光栅化到一张位图上。
 *
 * ## 为什么不用 OpenGL
 * 纯 Java 一条 z-buffer + 点 splat 就够（320² = 10.2 万点，实测约 20 ms）。
 * 上 GLSurfaceView 要管 context/shader/生命周期，手工编译里还要多挂一套 GL 配置，
 * 换来的只是"省十几毫秒"。等 P2 上 TSDF 网格（几十万面片）时再换 GL 不迟。
 *
 * ## 坐标与尺度
 * 相机系：x 右、y 上、z 前。逆深度是**相对的**（近=大），反投影按「中位深度 = {@link #TARGET_Z} 米」定标
 * ⇒ 只有**形状**可信，绝对尺寸不可信。米制尺度要等 P1 的双目基线（Z = f·b/d）。
 *
 * ## 线程
 * `setDepth` 在推理线程、`onDraw` 在 UI 线程 ⇒ **双缓冲**：写的那份永远是"背面"，
 * 只在换指针那一瞬间持锁。否则 10 万点的光栅化会和推理抢锁，每帧白等 20 ms。
 */
final class CloudView extends View {

    /** 定标：让中位深度落在 2.5 m（只为观感，不是测量值）。 */
    /**
     * 🔴 **v0.11.4：2.5 → 0.35 米；**v0.11.8 焦距修正后重新标定为 0.66 米****。
     *
     * <p>它决定"地图米"的大小：单目深度没有米制尺度，`s = 1/(TARGET_Z·p50)` 是把**中位深度**
     * 钉成这个数。2.5 m 是给"扫房间"留的，但真机手持扫东西时手机离物体通常 30~60 cm ——
     * 实测（`.tmp/rec/board2`，用相机取帧时间对齐后比 |a_pose| 与 |a_imu|）：
     * **地图米比真米大 8.3 倍**（三段分别 10.6 / 5.7 / 6.7）。
     *
     * <p>后果是所有"米制"门限一起紧了 8 倍：体素 5 cm ⇒ 真 0.6 cm、截断 10 cm ⇒ 真 1.2 cm、
     * **ICP 关联门限 10 cm ⇒ 真 1.2 cm**（而帧间位移中位 7.6 mm、p90 23 mm ⇒ 关联大面积断掉）、
     * `maxT` 5 cm ⇒ 真 0.6 cm（几乎每帧都被判"物理不可能"）。地图也因此被撑成 2250 块、
     * 单帧 220 ms ⇒ 掉到 2.6 fps ⇒ 跟踪更差 —— 一个正反馈。
     *
     * <p>0.35 这个数是**用用户给的实物标定**出来的（不是拍脑袋）：蓝盒子真实高 20 cm，
     * 在 v0.11.3 的录制里量出来是 1.20 地图米 ⇒ k=6.0；旁边小白盒同样量法 k=7.2；
     * 用加速度计（|a_pose| 对 |a_imu|，相关系数 0.55）估的是 k=8.3。三者一致 ⇒ k≈7。
     * <p>⚠️ 代价：它绑定了"手机离物体 30 cm 左右"这个使用习惯。扫房间（2 m 开外）时
     * 地图会偏小、门限偏松 —— 真正的解法是用加速度计在线估尺度（见 tools/imu_check.py）。
     */
    static final float TARGET_Z = 0.66f;

    private static final int BG = 0xff0b1016;
    private static final float NEAR = 0.05f;
    /** 初始/复位视角：**故意的斜视**。正视时投影矩阵与相机一致，画面就是照片，拖动像在挪一张图。 */
    private static final float YAW0 = 0.42f, PITCH0 = -0.28f;

    /** 一帧点云（相机系）+ 它的包围盒。两份轮换。 */
    private static final class Buf {
        float[] x = new float[0], y = new float[0], z = new float[0];
        float[] nx = new float[0], ny = new float[0], nz = new float[0];
        int[] col = new int[0];
        int n;
        float cx, cy, cz, radius;
        float minX, minY, minZ, maxX, maxY, maxZ;
        float fRatio = 0.8f;
    }

    private final Buf a = new Buf(), b = new Buf();
    private volatile Buf front = a, back = b;

    // ── 视角 ──
    private float yaw = YAW0, pitch = PITCH0, zoom = 1f, panX, panY;
    private final GestureDetector tap;
    private float downX, downY, lastMidX, lastMidY, lastSpan;
    private boolean dragged;

    // ── 光栅化缓冲 ──
    private int rw, rh;
    private int[] pix = new int[0];
    private float[] zbuf = new float[0];
    private Bitmap bmp;
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint boxPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Rect dst = new Rect();
    /** 上一帧的 3D 光栅化耗时（给状态条看）。 */
    volatile long lastDrawMs;
    private float lastFRatio = 0.8f;

    CloudView(Context c) {
        super(c);
        setBackgroundColor(BG);
        text.setColor(0x88ffffff);
        text.setTextSize(28f);
        boxPaint.setColor(0x3a4fd8ff);      // 淡到"看得见但不抢戏"：它只是参考框，不是裁剪范围
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(1.8f);
        tap = new GestureDetector(c, new GestureDetector.SimpleOnGestureListener() {
            @Override public boolean onDoubleTap(MotionEvent e) {
                reset();
                return true;
            }
        });
    }

    void reset() {
        yaw = YAW0;
        pitch = PITCH0;
        zoom = 1f;
        panX = 0;
        panY = 0;
        // 复位 = 重新拟合一次视图：解锁，让下一次 fill 用完整包围盒重算。
        // 🔴 必须走 refit() 而不是只把 viewLocked 清掉：fill() 里"慢速跟随"分支的条件是
        //    `d.radius > 0`，旧半径还在 ⇒ 复位后视野仍然一点点挪，双击等于没反应。
        refit();
    }

    /**
     * 让接下来的两次 fill 用**完整包围盒精确拟合**，并把"允许拟合"的闸门重新打开。
     *
     * <p>只动拟合开关（`viewLocked` / `fitFrames` / `refitPending`），
     * **不动渲染数学**（投影、距离、光照一概不碰）。
     *
     * <p>为什么是"两次"：`fill()` 写的是双缓冲的**背面**（a/b 轮换），
     * 只清一次的话另一份缓冲还带着旧中心/旧半径，下一帧又按"慢速跟随"往旧视野爬。
     * 两份都精确拟合之后，地图换中心/换半径就不会在视野外 —— 这正是
     * 「清空地图后看不到东西」的成因（旧中心离新点云很远，跟随系数只有 0.08）。
     *
     * <p>调用时机：清空/重启地图（开录、开累积）、双击复位、回前台但一帧都没拟合过。
     */
    void refit() {
        viewLocked = false;
        fitFrames = 0;
        synchronized (this) {
            refitPending = 2;
        }
        postInvalidate();
    }

    /**
     * 视图变换是否已经冻结（见 {@link #fill} 里那段注释）。建立初期的前 6 帧允许拟合。
     * volatile：`fill()` 在推理线程写，`refit()` 在 UI 线程写，`onDraw` 不读它。
     */
    private volatile boolean viewLocked;
    private volatile int fitFrames;
    /** 还剩几次 fill 要强制精确拟合（见 {@link #refit()}）；受 {@code this} 锁保护。 */
    private int refitPending;

    void setCloud(com.dsh.scan.Cloud c) {
        fill(c.x, c.y, c.z, c.nx, c.ny, c.nz, c.col, c.n, 1, lastFRatio, true);
    }

    /** 直接上一份点云（单帧模式）。 */
    void setCloud(Frame f) {
        fill(f.px, f.py, f.pz, f.pnx, f.pny, f.pnz, f.pcol, f.count, 1, f.fRatio, false);
    }

    /**
     * @param step   抽稀步长（1 = 全用）
     * @param smooth 中心/半径要不要做慢速跟随（地图会长大，硬跟着换会跳）
     */
    private void fill(float[] sx, float[] sy, float[] sz, float[] snx, float[] sny, float[] snz,
                      int[] scol, int count, int step, float fRatio, boolean smooth) {
        lastFRatio = fRatio;
        Buf d = back;
        d.fRatio = fRatio;
        // 这一帧要不要"无视冻结、精确拟合"：refit() 排了 2 次（两份缓冲各一次）。
        // 只有**真的拟合了**才消费一次（下面 c > 0 里递减）：清图后头几帧常常是 0 个点，
        // 若在这里递减，两次空帧就把机会用光，等点云出来时又退回"从旧中心慢慢爬"。
        final boolean forceFit;
        synchronized (this) {
            forceFit = refitPending > 0;
        }
        int cap = (count + step - 1) / step;
        if (d.x.length < cap) {
            int c2 = Math.max(64, cap);
            d.x = new float[c2]; d.y = new float[c2]; d.z = new float[c2];
            d.nx = new float[c2]; d.ny = new float[c2]; d.nz = new float[c2];
            d.col = new int[c2];
        }
        float mnx = Float.MAX_VALUE, mny = Float.MAX_VALUE, mnz = Float.MAX_VALUE;
        float mxx = -Float.MAX_VALUE, mxy = -Float.MAX_VALUE, mxz = -Float.MAX_VALUE;
        int c = 0;
        for (int i = 0; i < count; i += step) {
            float x = sx[i], y = sy[i], z = sz[i];
            d.x[c] = x; d.y[c] = y; d.z[c] = z;
            if (snx != null) { d.nx[c] = snx[i]; d.ny[c] = sny[i]; d.nz[c] = snz[i]; }
            else { d.nx[c] = 0; d.ny[c] = 0; d.nz[c] = 1; }   // 地图不存法线，靠颜色+光照糊过去
            d.col[c] = scol[i];
            if (x < mnx) mnx = x;
            if (x > mxx) mxx = x;
            if (y < mny) mny = y;
            if (y > mxy) mxy = y;
            if (z < mnz) mnz = z;
            if (z > mxz) mxz = z;
            c++;
        }
        d.n = c;
        d.minX = mnx; d.minY = mny; d.minZ = mnz;
        d.maxX = mxx; d.maxY = mxy; d.maxZ = mxz;
        if (c > 0) {
            float ncx = (mnx + mxx) * 0.5f, ncy = (mny + mxy) * 0.5f, ncz = (mnz + mxz) * 0.5f;
            float nr = 0.5f * Math.max(mxx - mnx, Math.max(mxy - mny, mxz - mnz));
            if (!(nr > 0.05f)) nr = 0.05f;
            if (forceFit) {
                // 真的拟合了才消费 refit() 排的那一次（两份缓冲各一次，见 refit 注释）
                synchronized (this) {
                    if (refitPending > 0) refitPending--;
                }
            }
            /**
             * 🔴🔴 **视图变换必须冻结，不能跟着包围盒走**（这是"扫着扫着矩形被压扁"的直接原因）。
             *
             * <p>用户的原话把这件事说得很准：「一开始是个矩形，本来看得对；我一转镜头，
             * 边缘就被压缩、视图会位移，矩形看起来被压扁了、变短了」。
             *
             * <p>根因不在重建，在**相机**：渲染距离是 `dist = radius·1.8`，而
             * `radius = 0.5·max(三轴跨度)`。他一转镜头，地图朝那个方向长出去 ⇒ 跨度变大
             * ⇒ radius 变大 ⇒ **整团点云按比例缩小**（看上去就是"压扁/变短"）；
             * 中心又是包围盒中心 ⇒ 跟着平移（"视图位移"）。所以"只更新视野内的东西"
             * 这句话的真正后果是：**视野越长越大，画面越缩越小**。
             *
             * <p>正确做法：**相机只在建立初期拟合一次**，之后
             * <ul>
             *   <li>中心**永不自动移动**（要复位由用户双击，见 {@link #reset}）；</li>
             *   <li>半径**只增不减**，而且只在"点云真的超出画面"时按 10% 台阶跳一次，
             *       不在每帧连续逼近 —— 连续逼近就是持续的缩放动画，肉眼就是"在扭"。</li>
             * </ul>
             */
            if (smooth && viewLocked && !forceFit) {
                // 需要的半径：以**冻结的中心**为准，能装下当前包围盒即可
                float need = 0f;
                need = Math.max(need, Math.max(Math.abs(mxx - d.cx), Math.abs(mnx - d.cx)));
                need = Math.max(need, Math.max(Math.abs(mxy - d.cy), Math.abs(mny - d.cy)));
                need = Math.max(need, Math.max(Math.abs(mxz - d.cz), Math.abs(mnz - d.cz)));
                if (need > d.radius * 1.06f) {
                    // 只长大、不缩小；按 10% 台阶（一帧最多跳一次，不会形成连续缩放）
                    float r2 = d.radius * 1.10f;
                    d.radius = Math.max(r2, need * 1.02f);
                }
                // 中心与半径之外一律不动
            } else if (smooth && !forceFit && d.radius > 0 && d.cx == d.cx) {
                /**
                 * 🔴 跟随系数从 0.15/0.12 降到 0.08/0.06。
                 *
                 * <p>这两个数是"包围盒中心/半径每帧朝新值靠多少"。0.15 意味着点云每出一帧就
                 * 整体平移 15% 的包围盒变化量、半径跟着缩一点 —— 视觉上就是**整团点云在慢慢游动**
                 * （用户称之为"乱扭"）。它跟几何无关，是显示层的问题：同一份点云，只要点数或
                 * 外沿一变，画面就在动。降到 0.08 后同样的变化被摊到更多帧里，肉眼看就是"稳"。
                 *
                 * <p>不能更慢：太慢会在用户大幅移动后"视野追不上点云"（要手动双击复位）。
                 */
                d.cx = d.cx + (ncx - d.cx) * 0.08f;
                d.cy = d.cy + (ncy - d.cy) * 0.08f;
                d.cz = d.cz + (ncz - d.cz) * 0.08f;
                d.radius = d.radius + (nr - d.radius) * 0.06f;
            } else {
                d.cx = ncx; d.cy = ncy; d.cz = ncz; d.radius = nr;
            }
            if (!viewLocked) {
                fitFrames++;
                // 前 6 帧允许拟合（首帧地图还很小，一次性拟合会把半径定得太小）
                if (fitFrames >= 6) viewLocked = true;
            }
        }
        synchronized (this) {
            front = d;
            back = (d == a) ? b : a;
        }
        postInvalidate();
    }

    // ───────────────────────── 渲染 ─────────────────────────
    private void ensureBuf(int w, int h) {
        int nw = Math.max(64, w / 2), nh = Math.max(64, h / 2);
        if (nw > 620) { nh = nh * 620 / nw; nw = 620; }
        if (nw == rw && nh == rh && bmp != null) return;
        rw = nw; rh = nh;
        pix = new int[rw * rh];
        zbuf = new float[rw * rh];
        bmp = Bitmap.createBitmap(rw, rh, Bitmap.Config.ARGB_8888);
        dst.set(0, 0, w, h);
    }

    @Override protected void onDraw(Canvas cv) {
        int w = getWidth(), h = getHeight();
        if (w <= 0 || h <= 0) return;
        ensureBuf(w, h);
        long t0 = System.nanoTime();

        final Buf d = front;               // 只读快照：写线程永远不碰这一份
        final int n = d.n;

        Arrays.fill(pix, BG);
        if (n > 0) Arrays.fill(zbuf, Float.MAX_VALUE);

        final float cyw = (float) Math.cos(yaw), syw = (float) Math.sin(yaw);
        final float cpt = (float) Math.cos(pitch), spt = (float) Math.sin(pitch);
        final float fr = zoom * d.fRatio * rw;
        final float ox = rw * 0.5f + panX * rw;
        final float oy = rh * 0.5f + panY * rh;
        final float dist = d.radius * 1.8f;   // 最长边约占画面 93%
        final float lx = -0.45f, ly = 0.55f, lz = -0.70f;
        // 相邻采样点在屏幕上的间距 = stride × rw / n（与深度无关：3D 间距的 z 与投影除法的 z 约掉）。
        // 步长 1 时就是 rw / √n 像素，点要比它大一点才不漏。
        int splat = (int) Math.ceil((float) rw / Math.max(1, (int) Math.sqrt(n))) + 1;
        if (splat < 1) splat = 1;
        if (splat > 4) splat = 4;
        final int half = splat / 2;

        for (int i = 0; i < n; i++) {
            float x = d.x[i] - d.cx, y = d.y[i] - d.cy, z = d.z[i] - d.cz;
            float x1 = cyw * x + syw * z;
            float z1 = -syw * x + cyw * z;
            float y2 = cpt * y - spt * z1;
            float z2 = spt * y + cpt * z1 + dist;
            if (z2 < NEAR) continue;

            float sx = ox + fr * x1 / z2;
            float sy = oy - fr * y2 / z2;
            if (sx < -splat || sy < -splat || sx >= rw + splat || sy >= rh + splat) continue;

            float ax = cyw * d.nx[i] + syw * d.nz[i];
            float az = -syw * d.nx[i] + cyw * d.nz[i];
            float ay = cpt * d.ny[i] - spt * az;
            float az2 = spt * d.ny[i] + cpt * az;
            float shade = 0.45f + 0.55f * Math.abs(ax * lx + ay * ly + az2 * lz);
            float fog = Math.min(1.15f, Math.max(0.55f, 1.35f - 0.10f * z2));
            float g = shade * fog;

            int c0 = d.col[i];
            int r = (int) ((c0 >> 16 & 0xff) * g);
            int gg = (int) ((c0 >> 8 & 0xff) * g);
            int b = (int) ((c0 & 0xff) * g);
            int argb = 0xff000000 | (Math.min(255, r) << 16) | (Math.min(255, gg) << 8) | Math.min(255, b);

            int ix = (int) sx - half, iy = (int) sy - half;
            for (int yy = 0; yy < splat; yy++) {
                int pyy = iy + yy;
                if (pyy < 0 || pyy >= rh) continue;
                int row = pyy * rw;
                for (int xx = 0; xx < splat; xx++) {
                    int pxl = ix + xx;
                    if (pxl < 0 || pxl >= rw) continue;
                    int o = row + pxl;
                    if (z2 < zbuf[o]) { zbuf[o] = z2; pix[o] = argb; }
                }
            }
        }

        bmp.setPixels(pix, 0, rw, 0, 0, rw, rh);
        cv.drawBitmap(bmp, null, dst, paint);
        if (n > 0) drawBox(cv, d);

        text.setTextSize(h * (n == 0 ? 0.045f : 0.034f));
        if (n == 0) {
            cv.drawText("等第一帧深度…", w * 0.06f, h * 0.5f, text);
        } else {
            cv.drawText(n + " 点 · 拖动旋转 · 双指缩放 · 双击复位", w * 0.04f, h - h * 0.04f, text);
        }
        lastDrawMs = (System.nanoTime() - t0) / 1000000L;
    }

    /** 点云的 8 个包围盒角点连 12 条边。这是最省事的"这是三维"旁证。 */
    private void drawBox(Canvas cv, Buf d) {
        if (d.minX > d.maxX) return;
        final float cyw = (float) Math.cos(yaw), syw = (float) Math.sin(yaw);
        final float cpt = (float) Math.cos(pitch), spt = (float) Math.sin(pitch);
        final float fr = zoom * d.fRatio * rw;
        final float ox = rw * 0.5f + panX * rw;
        final float oy = rh * 0.5f + panY * rh;
        final float dist = d.radius * 1.8f;
        final float sc = getWidth() / (float) rw;
        float[] cxx = new float[8], cyy = new float[8];
        boolean[] ok = new boolean[8];
        for (int i = 0; i < 8; i++) {
            float x = (((i & 1) == 0) ? d.minX : d.maxX) - d.cx;
            float y = (((i & 2) == 0) ? d.minY : d.maxY) - d.cy;
            float z = (((i & 4) == 0) ? d.minZ : d.maxZ) - d.cz;
            float x1 = cyw * x + syw * z;
            float z1 = -syw * x + cyw * z;
            float y2 = cpt * y - spt * z1;
            float z2 = spt * y + cpt * z1 + dist;
            ok[i] = z2 > NEAR;
            cxx[i] = (ox + fr * x1 / z2) * sc;
            cyy[i] = (oy - fr * y2 / z2) * sc;
        }
        for (int i = 0; i < 8; i++) {
            for (int bit = 1; bit <= 4; bit <<= 1) {
                int j = i | bit;
                if (j >= 8 || !ok[i] || !ok[j]) continue;
                cv.drawLine(cxx[i], cyy[i], cxx[j], cyy[j], boxPaint);
            }
        }
    }

    // ───────────────────────── 手势 ─────────────────────────
    @Override public boolean onTouchEvent(MotionEvent e) {
        tap.onTouchEvent(e);
        switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                downX = e.getX(); downY = e.getY();
                dragged = false;
                break;
            case MotionEvent.ACTION_POINTER_DOWN:
                if (e.getPointerCount() == 2) {
                    lastSpan = span(e);
                    lastMidX = mid(e, true);
                    lastMidY = mid(e, false);
                }
                break;
            case MotionEvent.ACTION_MOVE:
                if (e.getPointerCount() >= 2) {
                    float s = span(e), mx = mid(e, true), my = mid(e, false);
                    if (lastSpan > 0) {
                        zoom = Math.max(0.3f, Math.min(6f, zoom * (s / lastSpan)));
                        panX += (mx - lastMidX) / getWidth();
                        panY += (my - lastMidY) / getHeight();
                    }
                    lastSpan = s; lastMidX = mx; lastMidY = my;
                    invalidate();
                } else {
                    float dx = e.getX() - downX, dy = e.getY() - downY;
                    if (Math.abs(dx) + Math.abs(dy) > 6) dragged = true;
                    if (dragged) {
                        // 拖拽方向：往右拖 = 场景跟着往右转（"抓住它"的直觉）
                        yaw -= dx * 0.0045f;
                        pitch -= dy * 0.0045f;
                        pitch = Math.max(-1.45f, Math.min(1.45f, pitch));
                        downX = e.getX(); downY = e.getY();
                        invalidate();
                    }
                }
                break;
            case MotionEvent.ACTION_POINTER_UP:
                lastSpan = 0;
                downX = e.getX(0); downY = e.getY(0);
                break;
            default:
                break;
        }
        return true;
    }

    private static float span(MotionEvent e) {
        float dx = e.getX(1) - e.getX(0), dy = e.getY(1) - e.getY(0);
        return (float) Math.sqrt(dx * dx + dy * dy);
    }

    private static float mid(MotionEvent e, boolean x) {
        return x ? (e.getX(0) + e.getX(1)) * 0.5f : (e.getY(0) + e.getY(1)) * 0.5f;
    }
}
