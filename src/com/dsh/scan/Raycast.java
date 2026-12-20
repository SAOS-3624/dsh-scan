package com.dsh.scan;

/**
 * Raycast 的输出：一张**预测深度图**（前向深度，米）与命中掩码。
 *
 * 这两个数组按 `w*h` 全尺寸分配，但只有 `u%stride==0 && v%stride==0` 的像素被真正
 * 采样过；其余像素 `hit=false, depth=0`。调用方必须**按 stride 遍历**，别把
 * stride=2 的图当全图用 —— 那样会有一半的 0 混进 ICP / 尺度拟合里。
 *
 * ## 为什么未命中是 0 而不是 NaN / Infinity
 * · NaN 会让后面的 `sum += z*z` 整片变 NaN，一次就废；
 * · Infinity 会主导任何 min/max/统计；
 * · 0 配 `hit[]` 是"显式无效"，判断成本最低（一次布尔读）。
 * 代价是**读 depth 必须先看 hit** —— 这是契约，写在这里免得下一个人踩。
 *
 * ## 为什么不每帧 new
 * 320² 一份就是 400 KB（float）+ 100 KB（无命中是 0，但对象头照算）。每帧 new
 * 一次 4 帧/秒就是 2 MB/s 的垃圾，GC 会在扫描时抖一下，画面卡一帧。
 * Tsdf 内部复用它，同一个对象会被下一次 raycast 覆写 ⇒ **要用就当场用/拷走**。
 */
final class Raycast {

    final float[] depth;
    final boolean[] hit;
    final int w, h, stride;

    Raycast(int w, int h, int stride) {
        this.w = w;
        this.h = h;
        this.stride = stride < 1 ? 1 : stride;
        this.depth = new float[w * h];
        this.hit = new boolean[w * h];
    }
}
