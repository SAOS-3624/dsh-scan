#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""fsf_view.py —— 读 `FuseSfm` 的 `.pts`（FSF1），出图 + 给 review_html 的 npy。

用法：
    python tools/fsf_view.py <x.pts> [--out 前缀] [--px 720] [--views front,iso,top,side]
输出：`<前缀>.png`（多视角拼图）、`<前缀>.npy`（{'P':(N,3),'C':(N,3)}）

坐标约定：SfM 用的是 OpenCV 系（x 右、y 下、z 前）。**看图时把 y 翻过来**，
否则人眼一看就是上下颠倒（这条踩过的坑记在交接 §7.6）。
"""
import argparse
import os
import struct

import cv2
import numpy as np


def load(path):
    with open(path, "rb") as f:
        if f.read(4) != b"FSF1":
            raise SystemExit("不是 FSF1: %s" % path)
        n = struct.unpack(">i", f.read(4))[0]   # Java writeInt 是大端
        xyz = np.frombuffer(f.read(n * 12), dtype=">f4").reshape(n, 3).copy()   # 逐个点 x,y,z 交错
        nrm = np.frombuffer(f.read(n * 12), dtype=">f4").reshape(n, 3).copy()
        rgb = np.frombuffer(f.read(n * 3), dtype=np.uint8).reshape(n, 3).copy()
    return xyz, nrm, rgb


def render(P, C, yaw, pitch, px, name, splat=1, zoom=None):
    """极简 z-buffer splat：世界（y 已翻转）→ 相机 → 像素。"""
    Q = P.copy()
    Q[:, 1] = -Q[:, 1]                     # y 翻转（OpenCV y 下 → 看图 y 上）
    ctr = (Q.max(0) + Q.min(0)) * 0.5
    rad = np.linalg.norm(Q.max(0) - Q.min(0)) * 0.5
    if rad <= 0:
        rad = 0.5
    d = (zoom or 2.0) * rad
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    # 眼点
    eye = ctr + d * np.array([sy_ * cp, sp, cy_ * cp])
    fwd = ctr - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    v = Q - eye
    cam = np.stack([v @ right, v @ up, v @ fwd], 1)
    ok = cam[:, 2] > 1e-3
    cam = cam[ok]
    col = C[ok]
    f = px * 1.15
    u = (cam[:, 0] / cam[:, 2] * f + px / 2).astype(np.int32)
    w = (-cam[:, 1] / cam[:, 2] * f + px / 2).astype(np.int32)
    keep = (u >= 0) & (u < px) & (w >= 0) & (w < px)
    u, w, z, col = u[keep], w[keep], cam[keep, 2], col[keep]
    img = np.full((px, px, 3), 18, np.uint8)
    zb = np.full((px, px), 1e9, np.float32)
    order = np.argsort(-z)
    for i in order:
        for dx in range(-splat + 1, splat):
            for dy in range(-splat + 1, splat):
                uu = u[i] + dx
                ww = w[i] + dy
                if 0 <= uu < px and 0 <= ww < px and z[i] < zb[ww, uu]:
                    zb[ww, uu] = z[i]
                    img[ww, uu] = col[i]
    cv2.putText(img, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 255, 120), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--px", type=int, default=560)
    ap.add_argument("--splat", type=int, default=2)
    ap.add_argument("--zoom", type=float, default=2.0)
    a = ap.parse_args()
    P, N, C = load(a.pts)
    print("点 %d，包围盒 %s ~ %s（尺寸 %s）"
          % (len(P), np.round(P.min(0), 3), np.round(P.max(0), 3), np.round(np.ptp(P, 0), 3)))
    pref = a.out or os.path.splitext(a.pts)[0]
    views = [("front", 0.0, 0.05), ("iso", 0.7, 0.45), ("side", 1.5708, 0.05), ("top", 0.0, 1.3)]
    ims = [render(P, C, y, p, a.px, n, a.splat, a.zoom) for n, y, p in views]
    sheet = np.hstack([np.vstack([ims[0], ims[2]]), np.vstack([ims[1], ims[3]])])
    cv2.imwrite(pref + ".png", sheet)
    print("已写 %s.png" % pref)
    np.save(pref + ".npy", {"P": P, "C": C.astype(np.float32)}, allow_pickle=True)
    print("已写 %s.npy（给 review_html.py --pts 用）" % pref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
