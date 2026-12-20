#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""normal_audit.py —— 用**逐像素法向**审深度结构（局部量，不会被平面拟合钻空子）。

为什么放弃 RANSAC：实测提出来的是**横穿画面的条带**（一个倾斜平面从场景里切过去，
同时蹭到盒子、手办、墙），既不是真表面、也不代表任何物理面。局部法向没有这个自由度。

物理约束（书桌格子 + 手机基本竖直，见加速度计 ay≈9.79 / az≈−0.56 ⇒ 俯仰仅 3°）：

    背板     法向 ≈ (0, 0, −1)   即与视线夹角 ≈ 0°
    搁板顶面 法向 ≈ (0, +1, 0)   即与竖直方向夹角 ≈ 0°
    左右侧板 法向 ≈ (±1, 0, 0)   即与水平方向夹角 ≈ 0°

所以只要把"平面性好"的像素（深度梯度小）的法向收集起来做直方图，就能看出：
  · 有没有在三个轴向上成簇 ⇒ 深度结构可信；
  · 全都糊在中间 ⇒ **深度被拗弯了**（正对面变成斜面）。

用法：
    python tools/normal_audit.py <录制目录> [--k 0] [--out x.png]
"""
import argparse
import os

import numpy as np

from plane_audit import load_meta, load_depth

BINS = 36


def normals_from_depth(z, f):
    """n ∝ (−f·∂Z/∂u, −f·∂Z/∂v, 1)，和管线 slopeK 同一条推导。"""
    zz = z.copy()
    valid = zz > 0
    gy, gx = np.gradient(zz)
    n = np.stack([-f * gx, -f * gy, np.ones_like(zz)], -1)
    nn = np.linalg.norm(n, axis=-1)
    n = n / nn[..., None]
    # 深度不连续处（物体边界）的梯度没意义，剔掉
    gmag = np.hypot(gx, gy) * np.maximum(zz, 1e-3)      # 无量纲：每像素相对深度变化
    ok = valid & (gmag < 0.03)
    return n, ok, gmag


def ang_to(n, ref):
    r = np.array(ref, float)
    r = r / np.linalg.norm(r)
    c = np.clip(np.abs(n @ r), 0, 1)
    return np.degrees(np.arccos(c))


def hist_report(n, ok, ref, label):
    a = ang_to(n[ok], ref)
    h, edges = np.histogram(a, bins=BINS, range=(0, 90))
    peak = int(np.argmax(h))
    frac10 = float((a < 10).mean())
    print("  近 %-12s 峰在 %2.0f°（%3.0f~%3.0f°）  10°以内占 %4.1f%%  中位 %4.1f°"
          % (label, 0.5 * (edges[peak] + edges[peak + 1]), edges[peak], edges[peak + 1],
             frac10 * 100, np.median(a)))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    n_side, f, c, s0 = load_meta(a.rec)
    z = load_depth(a.rec, a.k, n_side, s0)
    n, ok, gmag = normals_from_depth(z, f)
    print("第 %d 帧 · 平面性好的像素 %d / %d（%.0f%%）· 门限 |∇Z|·Z < 0.03\n"
          % (a.k, ok.sum(), (z > 0).sum(), 100.0 * ok.sum() / max(1, (z > 0).sum())))

    print("── 法向该落在哪 ——")
    hist_report(n, ok, (0, 0, -1), "背板(0,0,-1)")
    hist_report(n, ok, (0, 1, 0), "竖直(0,+1,0)")
    hist_report(n, ok, (1, 0, 0), "水平(±1,0,0)")

    if a.out:
        import cv2
        import review_html as rv
        rgb = rv.frame_rgb(a.rec, a.k)
        # 法向着色（只用平面性好的像素）
        col = np.zeros_like(rgb)
        nn = (n + 1) * 0.5
        col = (nn * 255).astype(np.uint8)
        col[~ok] = (rgb[~ok] * 0.25).astype(np.uint8)
        # 深度热图
        zz = np.clip((z - np.percentile(z[z > 0], 2)) /
                     max(1e-6, np.percentile(z[z > 0], 98) - np.percentile(z[z > 0], 2)), 0, 1)
        hm = cv2.applyColorMap((zz * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
        hm[z <= 0] = 0
        o = np.hstack([rgb, np.full((n_side, 6, 3), 30, np.uint8), hm,
                       np.full((n_side, 6, 3), 30, np.uint8), col])
        cv2.imwrite(a.out, cv2.cvtColor(o, cv2.COLOR_RGB2BGR))
        print("\n写 %s（左=实拍 中=深度热图 右=法向着色 RGB→xyz）" % a.out)


if __name__ == "__main__":
    main()
