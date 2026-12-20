#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cloud_qa.py —— 点云的**朝向无关**质量判据（交接 §8 自检三关的落地版）。

为什么不用 `FuseSfm` / `Replay` 里那套 "朝−z 竖面 / 朝+x 竖面"：那些写死了世界朝向，
而 SfM 的世界系是**任意**的（R_0 = I 在相机 0 上）。写死朝向 ⇒ 拟合的是错的簇，
得到的 RMS 只能同配置之间比，不能跨工具比。

这里改成：RANSAC 找**最大的若干个平面**，逐个报
  * 点数、面积（凸包近似）、
  * **RMS（点到平面）** —— 表面越糊越大，
  * **厚度 p95−p5**（沿法向）—— 比 RMS 直观：它是"这一层有多厚"，
  * 法向方向（相对世界上轴）⇒ 能看出它是不是"竖直面（墙/背板）"或"水平面（桌面/搁板）"。

用法：
    python tools/cloud_qa.py <x.pts> [--planes 4] [--thr 0.02] [--minpts 400]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsf_view import load                                    # noqa: E402


def ransac_plane(P, thr, iters=400, seed=0):
    rng = np.random.default_rng(seed)
    n = len(P)
    best = (0, None, None)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        a, b, c = P[idx]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv /= ln
        d = -nv @ a
        res = np.abs(P @ nv + d)
        inl = res < thr
        cnt = int(inl.sum())
        if cnt > best[0]:
            best = (cnt, nv, d)
    if best[1] is None:
        return None, None
    return best[1], best[2]


def refine(P, nv, d, thr, iters=4, tight=True):
    """迭代：用内点做最小二乘重拟合（SVD），再收紧门限。"""
    for _ in range(iters):
        res = np.abs(P @ nv + d)
        inl = res < thr
        if inl.sum() < 20:
            break
        Q = P[inl]
        ctr = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - ctr, full_matrices=False)
        nv = Vt[-1]
        if nv @ ctr + d < 0:
            nv = -nv
        d = -nv @ ctr
        if tight:
            thr = max(thr * 0.85, 0.004)
    res = np.abs(P @ nv + d)
    inl = res < thr
    return nv, d, inl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pts")
    ap.add_argument("--planes", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.025)
    ap.add_argument("--minpts", type=int, default=400)
    ap.add_argument("--band", type=float, default=0.10, help="整片厚度的统计带宽（米）")
    ap.add_argument("--notight", action="store_true",
                    help="不动门限（公平对照用：迭代收紧到 4 mm 会让所有配置的 RMS 都撞在下限上）")
    a = ap.parse_args()
    P, N, C = load(a.pts)
    if len(P) == 0:
        print("%s：0 点（融合没产出）" % os.path.basename(a.pts))
        return 1
    print("%s：%d 点，包围盒 %s ~ %s（尺寸 %s）"
          % (os.path.basename(a.pts), len(P), np.round(P.min(0), 3), np.round(P.max(0), 3),
             np.round(np.ptp(P, 0), 3)))
    left = np.arange(len(P))
    Q = P.copy()
    print("  平面                  点数      RMS    厚度p95  法向         倾角(相对y)")
    for pi in range(a.planes):
        if len(left) < a.minpts:
            break
        nv, d = ransac_plane(Q, a.thr)
        if nv is None:
            break
        nv, d, inl = refine(Q, nv, d, a.thr, tight=not a.notight)
        if inl.sum() < a.minpts:
            break
        R = Q[inl]
        res = R @ nv + d
        # 🔴 报"整片"厚度：上面那一组是在收紧到 ~1 cm 的内点上量的，p95−p5 会被门限**截断**。
        #    这里改用：法向取自紧拟合，但在**同一块平面足迹**内、±band 范围内的**所有**点统计，
        #    这样"糊了多厚"才量得出来。
        ctr = R.mean(0)
        e1 = np.cross(nv, [0.0, 1.0, 0.0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(nv, [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nv, e1)
        dfull = Q @ nv + d
        u = (Q - ctr) @ e1
        w = (Q - ctr) @ e2
        hw = np.percentile(np.abs(u[inl]), 90)
        hh = np.percentile(np.abs(w[inl]), 90)
        foot = (np.abs(u) <= hw) & (np.abs(w) <= hh) & (np.abs(dfull) <= a.band)
        if foot.sum() >= 200:
            rf = dfull[foot]
            rms = float(np.sqrt(np.mean(rf ** 2)))
            th = float(np.percentile(rf, 95) - np.percentile(rf, 5))
        else:
            rms = float(np.sqrt(np.mean(res ** 2)))
            th = float(np.percentile(res, 97.5) - np.percentile(res, 2.5))
        ang = float(np.degrees(np.arccos(min(1.0, abs(nv[1])))))
        kind = "水平" if ang > 60 else "竖直"
        print("  #%d %-4s %8d  %6.1f mm  %6.1f mm  (%+.2f,%+.2f,%+.2f)  %4.1f°"
              % (pi + 1, kind, inl.sum(), rms * 1000, th * 1000, nv[0], nv[1], nv[2], ang))
        # 扣掉这块平面**足迹内**的所有点（不只是紧内点），否则下一块会又落到同一片糊层上
        u0 = (Q - ctr) @ e1
        w0 = (Q - ctr) @ e2
        taken = (np.abs(u0) <= hw * 1.05) & (np.abs(w0) <= hh * 1.05) & (np.abs(dfull) <= a.band)
        Q = Q[~taken]
        left = left[~taken]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
