package com.dsh.scan;

import java.util.Arrays;

/**
 * 点云容器：`x/y/z` + `nx/ny/nz` + `col` + 计数 `n`，**世界坐标**。
 *
 * 存在的理由：`CloudView` 现在吃的是"每帧裸数组"，而提取出来的地图点云有
 * 7 个平行数组 + 一个计数，散着传就是七个参数，调用点会写错顺序（这类错编译器
 * 一点忙都帮不上，只能靠眼睛）。包一层，名字即文档。
 *
 * ## 容量策略
 * 数组**只增不减**（{@link #ensureCapacity}），由 Tsdf 反复复用同一个实例。
 * 每帧 new 15 万点的七个数组 = 4 MB/帧的垃圾，扫描时 GC 抖动会直接变成掉帧。
 * ⇒ `Tsdf.extract()` 返回的是**同一个对象**，下一帧会被覆写，要留存请自己拷。
 *
 * ## 颜色格式
 * `col[i]` 是 `0xAARRGGBB`（和 `CloudView` / `Bitmap.setPixels` 一致，
 * 高位 alpha 照抄 0xff）。0 当作"没有颜色"，提取时会退化成中性灰。
 */
final class Cloud {

    float[] x, y, z;
    float[] nx, ny, nz;
    int[] col;
    int n;

    Cloud() {
        this(0);
    }

    Cloud(int cap) {
        int c = Math.max(1, cap);
        x = new float[c]; y = new float[c]; z = new float[c];
        nx = new float[c]; ny = new float[c]; nz = new float[c];
        col = new int[c];
    }

    /** 保证至少能装 `cap` 个点（不够就翻倍扩容，四份数组一起）。 */
    void ensureCapacity(int cap) {
        if (cap <= x.length) return;
        int c = x.length;
        while (c < cap) c <<= 1;
        x = Arrays.copyOf(x, c); y = Arrays.copyOf(y, c); z = Arrays.copyOf(z, c);
        nx = Arrays.copyOf(nx, c); ny = Arrays.copyOf(ny, c); nz = Arrays.copyOf(nz, c);
        col = Arrays.copyOf(col, c);
    }

    /** 往回收：只清计数，数组留着 —— 这是"复用"的关键一步。 */
    void clear() {
        n = 0;
    }

    /** 追加一个点；容量自己长。 */
    void add(float px, float py, float pz, float ax, float ay, float az, int c) {
        ensureCapacity(n + 1);
        x[n] = px; y[n] = py; z[n] = pz;
        nx[n] = ax; ny[n] = ay; nz[n] = az;
        col[n] = c;
        n++;
    }
}
