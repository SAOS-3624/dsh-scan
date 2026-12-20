#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""image_rot.py —— 直接从图像量逐帧旋转（不信任录制的 hint，也不信任 IMU 口径）。

为什么：录制的位姿链三份数据互相矛盾（陀螺积分 ~1.5°/帧、录制 hint ~2.35°/帧、
净旋转 hint 25.1° vs 陀螺 3.6°），而"关键帧尺度标定"的前提就是位姿对 ——
台架上位姿是真值，尺度估计一致度 99%、散度 46→8.1 mm；真机上只剩 9~13%，因为它被位姿误差淹了。

这里的做法：**旋转畸变与深度无关**（同一个方向的射线在旋转后仍是一条射线），所以可以直接拿
相邻帧做"旋转-only warp"，用 NCC 搜最优角度。三个角都搜（yaw / pitch / roll），
因为手机手持会有滚转。

⚠️ 两个已经踩过的坑：
  ① `np.mgrid` 第一个数组沿**行**变、第二个沿**列**变，必须写 `v, u = ...`，写反了整幅图转置
     （症状：δ=0 时 NCC 从 0.93 掉到 0.35）。
  ② 图像下采样必须用 `cv2.resize(INTER_AREA)`；用 `img[::S,::S]` 点抽样会把相邻两帧的
     高频打乱、NCC 直接崩（实测 0.93 → 0.35），于是搜出来的角度全是假的。

用法：
    python tools/image_rot.py <录制> [--pairs 0-1,20-21] [--size 160] [--out rot.csv]
"""
import argparse
import csv
import math

import numpy as np


def load(rec, n_expected=320):
    meta = dict(l.split("=", 1) for l in open(rec + "/meta.txt", encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", 287.5))
    c = float(meta.get("cx", (n - 1) / 2))
    gray = np.fromfile(rec + "/gray.u8", dtype=np.uint8).reshape(-1, n, n)
    return gray, n, f, c


def make_ray(m, f, c):
    # 🔴 `v, u`，不是 `u, v`
    v, u = np.mgrid[0:m, 0:m]
    ray = np.stack([(u - c) / f, -(v - c) / f, np.ones((m, m))], -1).reshape(-1, 3)
    x = (u - c) / f
    if np.abs((f * ray[:, 0] / ray[:, 2] + c) - u.ravel()).max() > 1e-6:
        raise SystemExit("射线↔像素不自洽（mgrid 行列写反了？）")
    return ray


def rot(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def ncc_warp(ga, gb, ray, f, c, m, yaw, pitch, roll):
    r0 = ray @ rot(yaw, pitch, roll).T
    z = r0[:, 2]
    uu = f * r0[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + c
    vv = c - f * r0[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z)
    ins = (z > 1e-6) & (uu >= 0) & (uu < m - 1) & (vv >= 0) & (vv < m - 1)
    x0 = np.clip(np.round(uu).astype(int), 0, m - 1)
    y0 = np.clip(np.round(vv).astype(int), 0, m - 1)
    A = ga.ravel()[y0 * m + x0][ins]
    B = gb.ravel()[ins]
    return float(np.corrcoef(A, B)[0, 1]), int(ins.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import cv2
    gray, n, f, c = load(a.rec)
    nf = gray.shape[0]
    m = a.size
    s = m / n
    ff, cc = f * s, c * s
    # 🔴 必须 INTER_AREA（抗混叠），点抽样会毁掉 NCC
    g = np.stack([cv2.resize(gray[k], (m, m), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for k in range(nf)])
    ray = make_ray(m, ff, cc)

    pairs = []
    if a.pairs:
        for t in a.pairs.split(","):
            i, j = t.split("-")
            pairs.append((int(i), int(j)))
    else:
        pairs = [(k, k + 1) for k in range(0, nf - 1, 10)]

    print(" 帧对      yaw°    pitch°   roll°    NCC     覆盖率")
    rows = []
    for (i, j) in pairs:
        if j >= nf:
            continue
        base, _ = ncc_warp(g[i], g[j], ray, ff, cc, m, 0, 0, 0)
        best = (base, 0.0, 0.0, 0.0)
        for yaw in np.arange(-3.0, 3.01, 0.5):
            for pit in np.arange(-2.0, 2.01, 0.5):
                for rol in np.arange(-1.5, 1.51, 0.5):
                    nc, _ = ncc_warp(g[i], g[j], ray, ff, cc, m,
                                     math.radians(yaw), math.radians(pit), math.radians(rol))
                    if nc > best[0]:
                        best = (nc, yaw, pit, rol)
        _, y0, p0, r0 = best
        for yaw in np.arange(y0 - 0.5, y0 + 0.51, 0.1):
            for pit in np.arange(p0 - 0.5, p0 + 0.51, 0.1):
                for rol in np.arange(r0 - 0.5, r0 + 0.51, 0.1):
                    nc, cov = ncc_warp(g[i], g[j], ray, ff, cc, m,
                                       math.radians(yaw), math.radians(pit), math.radians(rol))
                    if nc > best[0]:
                        best = (nc, yaw, pit, rol)
        nc, yaw, pit, rol = best
        ang = math.degrees(math.acos(max(-1, min(1, (math.cos(math.radians(yaw)) + math.cos(math.radians(pit)) + math.cos(math.radians(rol)) - 1) / 2))))
        off, _ = ncc_warp(g[i], g[j], ray, ff, cc, m, 0, 0, 0)
        print(" %2d→%2d  %+6.2f  %+7.2f  %+6.2f  %.4f  (不动 %.4f)「合 %.2f°」"
              % (i, j, yaw, pit, rol, nc, off, ang))
        rows.append((i, j, yaw, pit, rol, nc, off))

    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("i,j,yaw,pitch,roll,ncc,ncc_none\n")
            for r in rows:
                fh.write("%d,%d,%.4f,%.4f,%.4f,%.5f,%.5f\n" % r)
        print("→ %s" % a.out)


if __name__ == "__main__":
    main()
