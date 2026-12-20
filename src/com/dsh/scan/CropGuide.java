package com.dsh.scan;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

/**
 * **取景框遮罩**：把"不会被重建"的区域压暗，只留中间正方形。
 *
 * <h3>为什么需要</h3>
 * 相机给的是 640×480（4:3），而深度网络吃的是**中心正方形**——{@link Yuv#warp} 里
 * {@code s = min(dw,dh)}、左右各裁掉 80 px，焦距也按 {@code cropAspect}=1.333 补过。
 * 所以**预览看到的两侧根本没有进地图**（用户实测反馈："预览比例不对"）。
 * 重建没算错，但取景被误导：他按 4:3 的边框构图，两侧的东西其实都被扔了。
 *
 * <p>这里只在预览上画一个正方形遮罩，不改任何数据通路。
 */
final class CropGuide extends View {

    private final Paint dim = new Paint();
    private final Paint line = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF sq = new RectF();
    private float aspect = 4f / 3f;

    CropGuide(Context c) {
        super(c);
        dim.setColor(0xB0000000);                 // 70% 黑
        line.setColor(0x88FFFFFF);
        line.setStyle(Paint.Style.STROKE);
        line.setStrokeWidth(2f);
        setWillNotDraw(false);
    }

    /** 相机预览的宽高比（宽/高，未旋转后）。 */
    void setAspect(float a) {
        if (a > 0 && Math.abs(a - aspect) > 1e-4f) {
            aspect = a;
            invalidate();
        }
    }

    @Override protected void onDraw(Canvas cv) {
        final int w = getWidth(), h = getHeight();
        if (w <= 0 || h <= 0) return;
        // 与 AspectSurface 一致：按 aspect 在视图里"留黑边"适配，得到内容矩形
        float cw = w, ch = w / aspect;
        if (ch > h) { ch = h; cw = h * aspect; }
        final float cx = w * 0.5f, cy = h * 0.5f;
        final float half = Math.min(cw, ch) * 0.5f;
        sq.set(cx - half, cy - half, cx + half, cy + half);
        // 四块压暗：上下左右（含留黑边区域，一起压，视觉上只剩正方形）
        cv.drawRect(0, 0, w, sq.top, dim);
        cv.drawRect(0, sq.bottom, w, h, dim);
        cv.drawRect(0, sq.top, sq.left, sq.bottom, dim);
        cv.drawRect(sq.right, sq.top, w, sq.bottom, dim);
        cv.drawRect(sq, line);
    }
}
