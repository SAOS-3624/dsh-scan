package com.dsh.scan;

/**
 * 一帧深度反投影出来的东西，两套表示：
 *
 * 1. **顶点图 / 法线图**（n×n，和深度图逐像素对齐）—— ICP 配准要用。
 *    无效像素用 `vz = 0` 标记（不另开 mask 数组，省一遍内存）。
 * 2. **紧凑点表**（只存有效点）—— 上屏、往地图里插点用。
 *
 * 🔴 尺度 `k` 必须**跨帧固定**（Z = k / inv）。原来是每帧按自己的 p50 重算，
 *    那等于每帧都在换尺子：p50 抖一下，ICP 就把它当成"相机移动了"。累积建图必须锁死。
 */
final class Frame {

    final int n;
    final float[] vx, vy, vz;      // 顶点图（相机系）
    final float[] nx, ny, nz;      // 法线图（单位向量）

    // 紧凑点表（有效像素）
    float[] px, py, pz, pnx, pny, pnz;
    int[] pcol;
    int count;

    float f, cx, cy;
    float fRatio = 0.8f;

    Frame(int n) {
        this.n = n;
        int nn = n * n;
        vx = new float[nn]; vy = new float[nn]; vz = new float[nn];
        nx = new float[nn]; ny = new float[nn]; nz = new float[nn];
        px = new float[nn]; py = new float[nn]; pz = new float[nn];
        pnx = new float[nn]; pny = new float[nn]; pnz = new float[nn];
        pcol = new int[nn];
        cx = (n - 1) * 0.5f;
        cy = (n - 1) * 0.5f;
    }

    /** 反投影（逐像素，不采样）。法线用右边/下边邻居的叉积。 */
    void build(float[] inv, int[] rgb, float focalRatio, float k) {
        fRatio = (focalRatio > 0.2f ? focalRatio : 0.8f);
        f = fRatio * n;
        int c = 0;
        for (int v = 0; v < n; v++) {
            int row = v * n;
            for (int u = 0; u < n; u++) {
                int i = row + u;
                float d = inv[i];
                if (!(d > 0)) { vz[i] = 0; continue; }
                float z = k / d;
                if (z > 40f) { vz[i] = 0; continue; }
                float x = (u - cx) * z / f;
                float y = (cy - v) * z / f;

                float zu = (u + 1 < n && inv[i + 1] > 0) ? k / inv[i + 1] : z;
                float zv = (v + 1 < n && inv[i + n] > 0) ? k / inv[i + n] : z;
                float tx = (u + 1 < n ? (u + 1 - cx) : (u - cx)) * zu / f - x;
                float ty = (cy - v) * zu / f - y;
                float tz = zu - z;
                float ux = (u - cx) * zv / f - x;
                float uy = (cy - (v + 1 < n ? v + 1 : v)) * zv / f - y;
                float uz = zv - z;
                float ax = ty * uz - tz * uy;
                float ay = tz * ux - tx * uz;
                float az = tx * uy - ty * ux;
                float len = (float) Math.sqrt(ax * ax + ay * ay + az * az);
                if (len > 1e-6f) { ax /= len; ay /= len; az /= len; } else { ax = 0; ay = 0; az = 1; }

                vx[i] = x; vy[i] = y; vz[i] = z;
                nx[i] = ax; ny[i] = ay; nz[i] = az;

                px[c] = x; py[c] = y; pz[c] = z;
                pnx[c] = ax; pny[c] = ay; pnz[c] = az;
                pcol[c] = rgb[i] | 0xff000000;
                c++;
            }
        }
        count = c;
    }
}
