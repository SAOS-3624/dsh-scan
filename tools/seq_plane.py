#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""seq_plane.py —— 顺序提平面，看**法向**对不对。这是检查"深度结构是否可信"最硬的一条。

为什么：一块真实平面在相机系里的法向是**物理量**，跟深度尺度的绝对大小无关。
书桌格子里必定有三类面：背板（法向≈−z）、搁板顶面（≈+y）、左右侧板（≈±x）。
如果提出来的平面法向全都歪个 30~40°，那不是"拟合的问题"，是**深度图整体被拗弯了**
（比如深度随图像位置线性变化，把正对面变成斜面）。

⚠️ 单次 RANSAC 会给出**退化拟合**：一个平面只穿过两墙交线、贴着三个面都能拿到几千内点
（实测：法向 (−0.23,+0.59,−0.78)、与视线 39°、内点 23629、RMS 11.5mm —— 全是假象）。
所以必须**顺序**提：拿一块、剔掉它的内点、再提下一块。

用法：
    python tools/seq_plane.py <录制目录> [--k 0] [--planes 5] [--thr 0.02] [--out x.png]
"""
import argparse
import os

import numpy as np

from plane_audit import load_meta, load_depth, backproject


def ransac_once(P, thr, iters, rng):
    m = len(P)
    if m < 60:
        return None
    best = (-1, None)
    for _ in range(iters):
        i = rng.randint(0, m, 3)
        a, b, c = P[i]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv /= ln
        d = P @ nv
        off = np.median(d)
        cnt = int((np.abs(d - off) < thr).sum())
        if cnt > best[0]:
            best = (cnt, nv)
    if best[1] is None:
        return None
    nv = best[1]
    for _ in range(4):
        d = P @ nv
        inl = np.abs(d - np.median(d)) < thr
        if inl.sum() < 20:
            return None
        q = P[inl] - P[inl].mean(0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        nv = vt[2]
    d = P @ nv
    off = float(np.median(d))
    inl = np.abs(d - off) < thr
    rms = float(np.sqrt((((d - off) ** 2)[inl]).mean()) * 1000)
    # 统一：法向指向相机（−z 半空间），便于人读
    if nv[2] > 0:
        nv = -nv
        off = -off
    return dict(n=nv, off=off, inl=inl, cnt=int(inl.sum()), rms=rms, rate=float(inl.sum()) / m)


def ang(nv, ref):
    nv = nv / np.linalg.norm(nv)
    r = np.array(ref, float) / np.linalg.norm(ref)
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(nv, r)))))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--planes", type=int, default=5)
    ap.add_argument("--thr", type=float, default=0.02)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    n, f, c, s0 = load_meta(a.rec)
    z = load_depth(a.rec, a.k, n, s0)
    P, m = backproject(z, f, c, step=1)
    v, u = np.mgrid[0:n, 0:n]
    mm = z > 0
    uu, vv = u[mm], v[mm]

    rng = np.random.RandomState(3)
    keep = np.ones(len(P), bool)
    print("第 %d 帧 · 有效点 %d · 门限 %d mm\n" % (a.k, len(P), a.thr * 1000))
    print("  #  内点   占比   RMSmm   法向                     ↔−z    ↔+y    ↔+x   面到相机")
    planes = []
    for j in range(a.planes):
        idx = np.where(keep)[0]
        pl = ransac_once(P[idx], a.thr, 400, rng)
        if pl is None:
            break
        pl["idx"] = idx[pl["inl"]]
        keep[pl["idx"]] = False
        planes.append(pl)
        print("  %d  %6d %5.0f%%  %6.1f   (%+5.2f,%+5.2f,%+5.2f) %6.1f %6.1f %6.1f   %.3f m"
              % (j + 1, pl["cnt"], 100 * pl["rate"], pl["rms"],
                 pl["n"][0], pl["n"][1], pl["n"][2],
                 ang(pl["n"], (0, 0, -1)), ang(pl["n"], (0, 1, 0)), ang(pl["n"], (1, 0, 0)),
                 -pl["off"]))

    if not planes:
        print("一块都没提出来")
        return
    best = [p for p in planes if ang(p["n"], (0, 0, -1)) < 12]
    print("\n  最接近\"背板\"(法向±12°内)的块：%s" %
          ("有，第 %d 块，与 −z 差 %.1f°" % (planes.index(best[0]) + 1, ang(best[0]["n"], (0, 0, -1)))
           if best else "**没有**"))

    if a.out:
        import cv2
        import review_html as rv
        rgb = rv.frame_rgb(a.rec, a.k)
        ov = rgb.copy()
        cols = [(255, 60, 60), (60, 200, 60), (60, 120, 255), (255, 200, 40), (200, 60, 255)]
        for j, pl in enumerate(planes):
            sel = pl["idx"]
            # idx 是 P 的下标，P 与 (uu,vv) 一一对应
            ov[vv[sel], uu[sel]] = cols[j % len(cols)]
        tiles = [rgb, ov]
        cv2.imwrite(a.out, cv2.cvtColor(np.hstack([tiles[0], np.full((n, 6, 3), 30, np.uint8), tiles[1]]),
                                        cv2.COLOR_RGB2BGR))
        print("  写 %s" % a.out)


if __name__ == "__main__":
    main()
