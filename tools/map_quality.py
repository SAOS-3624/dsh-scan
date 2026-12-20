#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""map_quality.py —— 给 map.bin 一个"到底有没有成面"的客观指标。

为什么要有：肉眼看三视图容易把"场景本来很大"误判成"散点团"，也可能反过来。
这里只报三个数：
  plane_mm  主平面厚度（点到拟合平面的 RMS，mm）—— 越小越像一块面
  in20%     落在主平面 ±20 mm 内的点占比
  span      主平面内两个主方向的标准差（m）—— 面有多大

用法：python tools/map_quality.py <map.bin> [<map.bin> ...]
"""
import struct
import sys

import numpy as np

BVOX = 512


def load_points(path):
    with open(path, "rb") as f:
        m0=f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nblocks = struct.unpack(">ffii", f.read(16))
        pts, ws = [], []
        for _ in range(nblocks):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8).astype(np.float32)
            f.read(BVOX)  # qage
            if v2: f.read(BVOX * 2)   # RGB565
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            # 只要贴近零交叉的体素（和 map_view 一致的口径）
            m = (np.abs(sdf) < 0.6 * trunc) & (w > 0)
            if not m.any():
                continue
            wx = (bx * 8 + ix[m] + 0.5) * voxel
            wy = (by * 8 + iy[m] + 0.5) * voxel
            wz = (bz * 8 + iz[m] + 0.5) * voxel
            pts.append(np.stack([wx, wy, wz], 1))
            ws.append(w[m])
    if not pts:
        return np.zeros((0, 3)), np.zeros((0,))
    return np.concatenate(pts), np.concatenate(ws)


def report(path):
    p, w = load_points(path)
    if len(p) < 500:
        print("%-48s 点太少(%d)" % (path, len(p)))
        return
    # 取权重最高的一半点：那才是"反复被看见"的表面
    k = np.argsort(w)[::-1][: max(200, len(w) // 2)]
    q = p[k]
    q = q - q.mean(0)
    # 主方向 + 最小方向 = 平面法向
    u, s, vt = np.linalg.svd(q, full_matrices=False)
    n = vt[2]
    d = q @ n
    rms = float(np.sqrt((d ** 2).mean()) * 1000)
    in20 = float((np.abs(d) < 0.02).mean() * 100)
    span = np.sqrt((q @ vt[0]) ** 2 + (q @ vt[1]) ** 2)
    sp = float(np.percentile(span, 95) * 2)
    print("%-48s 点%-6d 平面厚%6.1f mm  ±20mm内%5.1f%%  面宽%5.2f m" % (path, len(p), rms, in20, sp))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        report(a)
