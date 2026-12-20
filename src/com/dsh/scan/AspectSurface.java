package com.dsh.scan;

import android.content.Context;
import android.view.SurfaceView;

/**
 * 按给定宽高比调整自己尺寸的 SurfaceView。
 *
 * 🔴 为什么需要它：SurfaceView 会把自己的 buffer **硬拉伸**铺满控件，
 * 相机流是 480×640（竖），控件是"撑满剩余高度"的宽扁块 ⇒ 画面被横向拉宽、看着"压扁"。
 * 不是相机的问题，是控件尺寸和流尺寸不一致。
 */
final class AspectSurface extends SurfaceView {

    private float aspect = 0f;   // 宽 / 高；0 = 不约束

    AspectSurface(Context c) {
        super(c);
    }

    void setAspect(float a) {
        if (a > 0 && Math.abs(a - aspect) > 1e-4f) {
            aspect = a;
            requestLayout();
        }
    }

    @Override protected void onMeasure(int ws, int hs) {
        int w = MeasureSpec.getSize(ws);
        int h = MeasureSpec.getSize(hs);
        if (aspect <= 0) {
            setMeasuredDimension(w, h);
            return;
        }
        int pw = (int) (h * aspect + 0.5f);
        if (pw <= w) {
            setMeasuredDimension(pw, h);           // 高度够，宽度按比例收窄
        } else {
            setMeasuredDimension(w, (int) (w / aspect + 0.5f));  // 宽度不够，高度按比例收
        }
    }
}
