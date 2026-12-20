package com.dsh.scan;

import android.media.Image;

/**
 * YUV_420_888 → RGB，以及「旋转 + 中心正方裁切 + 缩放」一趟搞定的重采样。
 *
 * 为什么不在 Java 里拼 OpenCV：本工程刻意零 NDK、零第三方图像库（见 fetch-deps.sh 的说明），
 * 640×480 的转换在 778G 上实测 3~5 ms，够用；等 P1 要 SGBM 了再上 OpenCV SDK。
 *
 * 🔴 两个必须踩准的点：
 *  1. 平面的 **rowStride 通常 > width**（填充字节），不能按 width 硬算偏移；
 *     pixelStride 在 NV21 风格的机器上 U/V 交错，也不能默认 1。
 *  2. 相机 sensor 出来的图是**横躺的**（后摄 sensorOrientation=90），
 *     深度学习网络吃的是正立图 —— 所以旋转必须做，而且要在缩放这一趟里一起做，
 *     别先转出一张 480×640 再缩（多一次全图拷贝，白花 3 ms）。
 */
final class Yuv {

    private int yLen, uLen, vLen;
    private byte[] yb = new byte[0];
    private byte[] ub = new byte[0];
    private byte[] vb = new byte[0];
    private int yRow, yPix, uRow, uPix, vRow, vPix;

    /** 把 Image 三个平面整块倒进数组。整块 get() 比逐像素 get(index) 快约 3 倍。 */
    boolean load(Image img) {
        Image.Plane[] p = img.getPlanes();
        if (p.length < 3) return false;
        yRow = p[0].getRowStride(); yPix = p[0].getPixelStride();
        uRow = p[1].getRowStride(); uPix = p[1].getPixelStride();
        vRow = p[2].getRowStride(); vPix = p[2].getPixelStride();

        int ny = p[0].getBuffer().remaining();
        int nu = p[1].getBuffer().remaining();
        int nv = p[2].getBuffer().remaining();
        if (yb.length < ny) yb = new byte[ny];
        if (ub.length < nu) ub = new byte[nu];
        if (vb.length < nv) vb = new byte[nv];
        p[0].getBuffer().position(0);
        p[1].getBuffer().position(0);
        p[2].getBuffer().position(0);
        p[0].getBuffer().get(yb, 0, ny);
        p[1].getBuffer().get(ub, 0, nu);
        p[2].getBuffer().get(vb, 0, nv);
        yLen = ny; uLen = nu; vLen = nv;
        return true;
    }

    /**
     * 把这一帧的**原始平面**打成一个自描述字节块（只在录制时调）。
     *
     * <p>格式：[int 总长][int yRow][int yPix][int uRow][int uPix][int vRow][int vPix]
     * [int ny][int nu][int nv][Y][U][V]。存原始而不是存 RGB，是因为"以后想换裁剪/尺寸/滤波"
     * 全都要回到这一步；RGB 已经把信息重采样掉了。
     */
    byte[] packRaw(byte[] dst) {
        final int hdr = 10 * 4;
        final int total = hdr + yLen + uLen + vLen;
        if (dst == null || dst.length < total) dst = new byte[total];
        int o = 0;
        o = putInt(dst, o, total); o = putInt(dst, o, yRow); o = putInt(dst, o, yPix);
        o = putInt(dst, o, uRow); o = putInt(dst, o, uPix);
        o = putInt(dst, o, vRow); o = putInt(dst, o, vPix);
        o = putInt(dst, o, yLen); o = putInt(dst, o, uLen); o = putInt(dst, o, vLen);
        System.arraycopy(yb, 0, dst, o, yLen); o += yLen;
        System.arraycopy(ub, 0, dst, o, uLen); o += uLen;
        System.arraycopy(vb, 0, dst, o, vLen);
        return dst;
    }

    private static int putInt(byte[] b, int o, int v) {
        b[o] = (byte) v; b[o + 1] = (byte) (v >> 8); b[o + 2] = (byte) (v >> 16); b[o + 3] = (byte) (v >> 24);
        return o + 4;
    }

    /** JFIF（full-range）YUV→RGB。相机出来的 YUV 是全范围，别套 BT.601 的 -16/-128。 */
    void toRgb(int[] out, int w, int h) {
        for (int y = 0; y < h; y++) {
            int yo = y * yRow;
            int uo = (y >> 1) * uRow;
            int vo = (y >> 1) * vRow;
            int o = y * w;
            for (int x = 0; x < w; x++) {
                int Y = yb[yo + x * yPix] & 0xff;
                int U = (ub[uo + (x >> 1) * uPix] & 0xff) - 128;
                int V = (vb[vo + (x >> 1) * vPix] & 0xff) - 128;
                int r = Y + ((91881 * V) >> 16);
                int g = Y - ((22554 * U + 46802 * V) >> 16);
                int b = Y + ((116130 * U) >> 16);
                out[o + x] = 0xff000000 | (clamp(r) << 16) | (clamp(g) << 8) | clamp(b);
            }
        }
    }

    private static int clamp(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

    /**
     * 一次双线性重采样完成「旋转 rot 度 → 中心正方裁切 → 缩放到 n×n」。
     *
     * @param rot 顺时针旋转角度，只认 0/90/180/270（取整到这四个）
     * @param rgb 出参：n*n 的 0xAARRGGBB，用于上屏
     * @param chw 出参：3*n*n 的 NCHW float，RGB 顺序、值域 [0,1]（网络要的格式）
     */
    static void warp(int[] src, int iw, int ih, int rot, int n, int[] rgb, float[] chw) {
        boolean swap = (rot == 90 || rot == 270);
        int dw = swap ? ih : iw;
        int dh = swap ? iw : ih;
        int s = Math.min(dw, dh);
        float ox = (dw - s) * 0.5f;
        float oy = (dh - s) * 0.5f;
        float step = (float) s / n;
        int nn = n * n;
        int ci = 0;
        for (int v = 0; v < n; v++) {
            float dy = oy + (v + 0.5f) * step - 0.5f;
            for (int u = 0; u < n; u++) {
                float dx = ox + (u + 0.5f) * step - 0.5f;
                float sx, sy;
                switch (rot) {
                    case 90:  sx = dy;             sy = ih - 1 - dx; break;
                    case 180: sx = iw - 1 - dx;    sy = ih - 1 - dy; break;
                    case 270: sx = iw - 1 - dy;    sy = dx;          break;
                    default:  sx = dx;             sy = dy;          break;
                }
                int c = sample(src, iw, ih, sx, sy);
                rgb[ci] = c;
                chw[ci] = ((c >> 16) & 0xff) * (1f / 255f);
                chw[nn + ci] = ((c >> 8) & 0xff) * (1f / 255f);
                chw[2 * nn + ci] = (c & 0xff) * (1f / 255f);
                ci++;
            }
        }
    }

    /** 双线性采样，边界夹紧（夹紧而不是填 0：裁切边缘没有背景色，填 0 会在深度图上留一圈黑边）。 */
    private static int sample(int[] src, int iw, int ih, float sx, float sy) {
        int x0 = (int) Math.floor(sx);
        int y0 = (int) Math.floor(sy);
        float fx = sx - x0;
        float fy = sy - y0;
        int x1 = x0 + 1;
        int y1 = y0 + 1;
        if (x0 < 0) x0 = 0; else if (x0 > iw - 1) x0 = iw - 1;
        if (x1 < 0) x1 = 0; else if (x1 > iw - 1) x1 = iw - 1;
        if (y0 < 0) y0 = 0; else if (y0 > ih - 1) y0 = ih - 1;
        if (y1 < 0) y1 = 0; else if (y1 > ih - 1) y1 = ih - 1;
        int c00 = src[y0 * iw + x0], c10 = src[y0 * iw + x1];
        int c01 = src[y1 * iw + x0], c11 = src[y1 * iw + x1];
        int r = bilerp(c00 >> 16 & 0xff, c10 >> 16 & 0xff, c01 >> 16 & 0xff, c11 >> 16 & 0xff, fx, fy);
        int g = bilerp(c00 >> 8 & 0xff, c10 >> 8 & 0xff, c01 >> 8 & 0xff, c11 >> 8 & 0xff, fx, fy);
        int b = bilerp(c00 & 0xff, c10 & 0xff, c01 & 0xff, c11 & 0xff, fx, fy);
        return 0xff000000 | (r << 16) | (g << 8) | b;
    }

    private static int bilerp(int a, int b, int c, int d, float fx, float fy) {
        float top = a + (b - a) * fx;
        float bot = c + (d - c) * fx;
        int v = (int) (top + (bot - top) * fy + 0.5f);
        return v < 0 ? 0 : (v > 255 ? 255 : v);
    }
}
