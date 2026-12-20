package com.dsh.scan;

/**
 * 归一化逆深度 [0,1] → 屏幕像素（灰度，近=亮）。
 *
 * 归一化已经挪到 {@link DepthFilter} 里了（因为区间本身要做时域 EMA，否则整幅亮度会"呼吸"，
 * 那正是最像"闪烁"的那种抖）。这里只剩一次查表式的线性映射。
 */
final class Heat {

    private static int[] lut;

    static void render(float[] u, int n, int[] argb) {
        int[] l = lut;
        if (l == null) {
            l = new int[1024];
            for (int i = 0; i < 1024; i++) {
                int v = (i * 255) / 1023;
                l[i] = 0xff000000 | (v << 16) | (v << 8) | v;
            }
            lut = l;
        }
        for (int i = 0; i < n * n; i++) {
            int v = (int) (u[i] * 1023f);
            argb[i] = l[v < 0 ? 0 : (v > 1023 ? 1023 : v)];
        }
    }
}
