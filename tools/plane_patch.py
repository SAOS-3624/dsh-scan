#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""plane_patch.py —— 用 RANSAC 找出「最大的一块真实平面」，只量它有多厚。

为什么不用 map_quality 的全局 SVD：现场是**杂物格子**（手办/收纳箱/瓶子，深度 0.3~1.0 m），
把全场的点塞进一次平面拟合，得出来的"厚度"其实是**场景纵深**，不是重影。
判据必须落在"同一块物理平面"上。

用法：python tools/plane_patch.py <map.bin> [...]
输出：最大平面 Inlier 数 / 内点率 / 内点 RMS（mm）/ ±20mm 内 / 法向
"""
import struct
import sys

import numpy as np

BVOX = 512


def load_points(path):
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W = [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8).astype(np.float32)
            f.read(BVOX)
            if v2:
                f.read(BVOX * 2)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            m = (np.abs(sdf) < 0.6 * trunc) & (w > 0)
            if not m.any():
                continue
            P.append(np.stack([(bx * 8 + ix[m] + .5) * voxel,
                               (by * 8 + iy[m] + .5) * voxel,
                               (bz * 8 + iz[m] + .5) * voxel], 1))
            W.append(w[m])
    if not P:
        return np.zeros((0, 3)), np.zeros((0,))
    return np.concatenate(P), np.concatenate(W)


def ransac_plane(P, thr=0.02, iters=600, seed=0):
    rng = np.random.RandomState(seed)
    best = (-1, None, None)
    m = len(P)
    for _ in range(iters):
        i = rng.randint(0, m, 3)
        a, b, c = P[i]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv = nv / ln
        d = np.abs((P - a) @ nv)
        cnt = int((d < thr).sum())
        if cnt > best[0]:
            best = (cnt, nv, a)
    return best


def report(path, thr=0.02):
    P, W = load_points(path)
    if len(P) < 500:
        print("%-40s 点太少(%d)" % (path.split("/")[-1], len(P)))
        return None
    # 只看"反复被看见"的点：单帧观测的体素最容易是鬼影
    if (W >= 3).sum() >= 500:
        P = P[W >= 3]
    cnt, nv, a = ransac_plane(P, thr)
    d = (P - a) @ nv
    inl = np.abs(d) < thr
    # 用内点重拟合一次（SVD）
    q = P[inl] - P[inl].mean(0)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    nv = vt[2]
    d = (P - P[inl].mean(0)) @ nv
    inl = np.abs(d) < thr
    di = d[inl]
    rms = float(np.sqrt((di ** 2).mean()) * 1000)
    p20 = float((np.abs(di) < 0.02).mean() * 100)
    # 平面内的跨度
    span = np.sqrt((q @ vt[0]) ** 2 + (q @ vt[1]) ** 2)
    print("%-40s 点%-6d 最大平面 内点%-6d(%4.0f%%) RMS%6.1f mm  ±20mm内%5.1f%%  面宽%5.2f m  法向(%.2f,%.2f,%.2f)"
          % (path.split("/")[-1].split("\\")[-1], len(P), int(inl.sum()),
             100.0 * int(inl.sum()) / len(P), rms, p20,
             float(np.percentile(span, 95) * 2), nv[0], nv[1], nv[2]))
    return rms


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
