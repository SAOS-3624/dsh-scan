#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""synth_view.py —— **合成视图检验**：拿帧 s 的深度 + 两个位姿，合成出帧 r 应该看到的样子。

为什么这才是对的检验（2026-12-14）：
`sfm_ba.py` 里"1126 点重投影 0.36 px"**证明不了结构**。这段录制是小基线（每帧 ~14 mm），
三角化在深度方向上是退化的：实测那批点的深度跨 **4.97 m**、中位 0.21 m，而相机只走 0.4 m，
照样能重投影到 0.36 px。所以必须换成"渲染出来像不像照片"。

做法（不知道真实形状也能判）：`Xw = Rw_s·(Z_s·m̃) + C_s`，再投到相机 r。
  * 底层平面/边缘**对得齐** ⇒ 位姿与深度在这一点上彼此一致；
  * 整片**放大/缩小** ⇒ 相对尺度错；
  * **横向错开** ⇒ 位姿平移错；
  * 边缘**锯齿/双边** ⇒ 深度在轮廓上错（silhouette）。

用法：
    python tools/synth_view.py <录制目录> --poses poses-sfm.csv --pairs 0:8,16:24,40:48
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np


def read_inv(rec, n=320):
    p = os.path.join(rec, "inv.f32")
    if os.path.isfile(p):
        a = np.fromfile(p, dtype="<f4")
    else:
        a = np.fromfile(os.path.join(rec, "inv.u16"), dtype="<u2").astype(np.float32) / 20000.0
    return a.reshape(-1, n, n)


def read_rgb(rec, n=320):
    v = np.fromfile(os.path.join(rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n).astype(np.uint32)
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    return np.stack([b, g, r], -1).astype(np.uint8)


def load_poses(p):
    P = {}
    for ln in open(p).read().splitlines()[1:]:
        c = ln.split(",")
        if len(c) < 13:
            continue
        P[int(c[0])] = (np.array([float(x) for x in c[1:10]]).reshape(3, 3),
                        np.array([float(x) for x in c[10:13]]))
    return P


def load_s(rec):
    out = []
    with open(os.path.join(rec, "frames.csv"), newline="") as f:
        for row in csv.DictReader(f):
            out.append(float(row["s"]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--poses", default=None)
    ap.add_argument("--pairs", default="0:8,16:24,40:48")
    ap.add_argument("--px", type=int, default=420)
    ap.add_argument("--out", default=None)
    ap.add_argument("--depth", default="", help="可选：裸 f32 深度（米），替代 1/(s·inv)")
    a = ap.parse_args()
    rec = a.rec
    n = 320
    f, cx, cy = 287.5, 159.5, 159.5
    poses = load_poses(a.poses or os.path.join(rec, "poses-sfm.csv"))
    inv = read_inv(rec, n)
    rgb = read_rgb(rec, n)
    sc = load_s(rec)
    dep = np.fromfile(a.depth, dtype="<f4").reshape(-1, n, n) if a.depth else None

    v, u = np.mgrid[0:n, 0:n]
    rows = []
    for pr in a.pairs.split(","):
        s, r = [int(x) for x in pr.split(":")]
        if s not in poses or r not in poses:
            continue
        Rs, Cs = poses[s]
        Rr, Cr = poses[r]
        Z = (dep[s].copy() if dep is not None else 1.0 / np.maximum(1e-9, sc[s] * inv[s]))
        Z[(Z < 0.12) | (Z > 2.2)] = 0
        ok = Z > 0
        Xc = np.stack([(u - cx) / f * Z, (v - cy) / f * Z, Z], -1)
        Xw = Xc @ Rs.T + Cs
        Yc = (Xw - Cr) @ Rr
        z = Yc[..., 2]
        good = ok & (z > 0.05)
        uu = np.round(f * Yc[..., 0] / np.maximum(z, 1e-9) + cx).astype(int)
        vv = np.round(f * Yc[..., 1] / np.maximum(z, 1e-9) + cy).astype(int)
        m = good & (uu >= 0) & (uu < n) & (vv >= 0) & (vv < n)
        out = np.full((n, n, 3), 22, np.uint8)
        zb = np.full((n, n), 1e9, np.float32)
        o = np.argsort(-z[m])
        yi, xi = vv[m][o], uu[m][o]
        zs = z[m][o]
        cs = rgb[s][v[m], u[m]][o] if dep is None else rgb[s][v[m], u[m]][o]
        for q in range(len(yi)):
            k2 = (yi[q], xi[q])
            if zs[q] < zb[k2]:
                zb[k2] = zs[q]
                out[k2] = cs[q]
        # 覆盖率
        hit = int((zb < 1e8).sum())
        tgt = rgb[r]
        # 有重叠像素上的平均亮度差（越像越小）
        mask = zb < 1e8
        diff = float(np.mean(np.abs(out[mask].astype(np.int16) - tgt[mask].astype(np.int16)))) if mask.any() else 0
        a1 = cv2.resize(rgb[s], (a.px, a.px)); 
        a2 = cv2.resize(out, (a.px, a.px)); a3 = cv2.resize(tgt, (a.px, a.px))
        for im, t in ((a1, "源帧 s=%d" % s), (a2, "合成到 r=%d 覆盖 %d%%" % (r, hit * 100 // (n * n))),
                      (a3, "真照片 r=%d" % r)):
            cv2.putText(im, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            cv2.putText(im, "  亮度差 %.1f" % diff, (6, a.px - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1)
        rows.append(np.hstack([a1, a2, a3]))
        print("  s=%2d→r=%2d：覆盖 %5.1f%%，重叠像素亮度差 %5.2f（0~255）"
              % (s, r, hit * 100.0 / (n * n), diff))
    if not rows:
        print("没有可做的对")
        return 1
    sheet = np.vstack(rows)
    out = a.out or os.path.join(rec, "synth-view.png")
    cv2.imwrite(out, sheet)
    print("已写 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
