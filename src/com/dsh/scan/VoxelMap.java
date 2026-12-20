package com.dsh.scan;

/**
 * 体素去重的点云地图 —— 累积建图的"仓库"。
 *
 * ## 为什么必须去重
 * 一帧 10 万点，走 10 秒（约 75 帧）就是 750 万点，内存和渲染都直接崩。
 * 但相邻帧有 80% 以上是**同一块表面**被重复看到 —— 同一个 1.5 cm 的小格子只留一个点就够了。
 * 实测走一屋子，去重前后差一个数量级以上。
 *
 * ## 用什么去重
 * 1.5 cm 体素 + **开放寻址哈希**（不是 `HashMap<Long,Integer>`）：
 * 后者的每个 entry 还要带对象头，几十万点就是几十 MB 的垃圾；
 * 这里两条裸数组（long 键 + int 值），2^21 槽位一共 24 MB，可控也不会 GC 抖动。
 *
 * 🔴 键是把体素坐标 (ix,iy,iz) 各取 21 位打包进一个 long（±2^20 个体素 = ±15 km），
 *    不是把三个整数的 hashCode 异或 —— 异或会撞键，撞了就丢点，地图上出现"平白无故的洞"。
 */
final class VoxelMap {

    // 2 cm：1.5 cm 对"远处那几平米"太细了 —— 320² 的一帧在 5 m 处覆盖 36 m²，
    // 1.5 cm 体素就是 16 万格，一帧就把地图塞满（实测静止 100 帧到 80 万上限）。
    // 2 cm 配 4~7 mm 的深度噪声刚好：噪声淹没在体素里，细节又不至于丢。
    static final float VOXEL = 0.02f;
    static final int MAX_POINTS = 500_000;  // 上限：再大渲染就卡

    float[] x, y, z;
    int[] col;
    int n;

    private long[] keys;      // 0 表示空槽
    private int mask;
    private int used;

    // 世界包围盒（给取景用）
    float minX = Float.MAX_VALUE, minY = Float.MAX_VALUE, minZ = Float.MAX_VALUE;
    float maxX = -Float.MAX_VALUE, maxY = -Float.MAX_VALUE, maxZ = -Float.MAX_VALUE;

    VoxelMap() {
        x = new float[1 << 16]; y = new float[1 << 16]; z = new float[1 << 16];
        col = new int[1 << 16];
        keys = new long[1 << 18];
        mask = keys.length - 1;
    }

    void clear() {
        n = 0;
        used = 0;
        java.util.Arrays.fill(keys, 0L);
        minX = minY = minZ = Float.MAX_VALUE;
        maxX = maxY = maxZ = -Float.MAX_VALUE;
    }

    /** 插一个点；已经是同一个体素就丢掉。返回是否真的插入。 */
    boolean add(float px, float py, float pz, int c) {
        if (n >= MAX_POINTS) return false;
        int ix = (int) Math.floor(px / VOXEL);
        int iy = (int) Math.floor(py / VOXEL);
        int iz = (int) Math.floor(pz / VOXEL);
        long key = (((long) (ix + (1 << 20)) & 0x1FFFFF) << 42)
                | (((long) (iy + (1 << 20)) & 0x1FFFFF) << 21)
                | ((long) (iz + (1 << 20)) & 0x1FFFFF);
        if (key == 0) key = 1;                  // 0 是"空槽"哨兵，别撞上
        int slot = hash(key) & mask;
        while (true) {
            long k = keys[slot];
            if (k == 0) break;                  // 空槽：新体素
            if (k == key) return false;         // 同体素：跳过
            slot = (slot + 1) & mask;
        }
        // 先扩容（保持负载 < 0.6），再写入
        if ((used + 1) * 10L > keys.length * 6L) {
            grow();
            return add(px, py, pz, c);
        }
        keys[slot] = key;
        used++;

        if (n == x.length) {
            int cap = Math.min(MAX_POINTS, n * 2);
            x = java.util.Arrays.copyOf(x, cap); y = java.util.Arrays.copyOf(y, cap);
            z = java.util.Arrays.copyOf(z, cap); col = java.util.Arrays.copyOf(col, cap);
        }
        x[n] = px; y[n] = py; z[n] = pz; col[n] = c;
        if (px < minX) minX = px; if (px > maxX) maxX = px;
        if (py < minY) minY = py; if (py > maxY) maxY = py;
        if (pz < minZ) minZ = pz; if (pz > maxZ) maxZ = pz;
        n++;
        return true;
    }

    private void grow() {
        long[] ok = keys;
        int ncap = keys.length << 1;
        if (ncap > (1 << 23)) return;           // 16 MB 键，到这里就够用了
        keys = new long[ncap];
        mask = ncap - 1;
        for (int i = 0; i < ok.length; i++) {
            long k = ok[i];
            if (k == 0) continue;
            int slot = hash(k) & mask;
            while (keys[slot] != 0) slot = (slot + 1) & mask;
            keys[slot] = k;
        }
    }

    private static int hash(long k) {
        k ^= k >>> 33;
        k *= 0xff51afd7ed558ccdL;
        k ^= k >>> 33;
        k *= 0xc4ceb9fe1a85ec53L;
        k ^= k >>> 33;
        return (int) k;
    }
}
