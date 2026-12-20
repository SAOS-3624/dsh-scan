#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""reproj_check.py —— 把 SfM 的 3D 点按位姿**投影回原照片**，用眼睛判重建对不对。

为什么必须这一步：`cloud_qa` 的 RMS 只能说明"点云自己像不像一个平面"，
说不了"这个平面**在场景里的位置对不对**"（后面接错一个尺度，RMS 一个毫米都不变）。
把 3D 点叠回照片，错位/错尺度/错朝向会立刻看出来：边缘对不上，或者整片偏移。

坐标：
* 位姿 `poses-sfm.csv` 是 OpenCV 系（x 右 / y 下 / z 前），`Xc = Rᵀ(Xw − C)`，
  `u = f·x/z + cx`、`v = f·y/z + cy`（f=287.5、cx=cy=159.5，即 320² 那张图）。
* 原图 640×480：320² 是它**中心 480×480 裁剪再缩 1.5 倍** ⇒ `u640 = 1.5·u320 + 80`、`v640 = 1.5·v320`。
  （这个关系有用 --full 时 dt 对不上就会立刻发现。）

用法：
    python tools/reproj_check.py <录制目录> --poses poses-sfm.csv --pts sfm-points.npy \
        [--frames 0,16,40,73] [--full] [--out 前缀]
"""
import argparse
import os
import struct
import sys

import cv2
import numpy as np


def load_yuv(rec):
    b = open(os.path.join(rec, "raw.yuv"), "rb").read()
    off, out = 0, []
    while off + 40 <= len(b):
        ln, yRow, yPix, uRow, uPix, vRow, vPix, ny, nu, nv = struct.unpack("<10i", b[off:off + 40])
        if not (40 < ln <= len(b) - off):
            break
        pay = b[off + 40:off + ln]
        off += ln
        Y = np.frombuffer(pay[:ny], np.uint8)
        UV = np.frombuffer(pay[ny:ny + ny // 2], np.uint8)
        out.append(cv2.cvtColor(np.concatenate([Y, UV]).reshape(720, 640),
                                cv2.COLOR_YUV2BGR_NV12))
    return out


def load_poses(p):
    P = {}
    for ln in open(p).read().splitlines()[1:]:
        c = ln.split(",")
        if len(c) < 13:
            continue
        R = np.array([float(x) for x in c[1:10]]).reshape(3, 3)
        C = np.array([float(x) for x in c[10:13]])
        P[int(c[0])] = (R, C)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--poses", default=None)
    ap.add_argument("--pts", default=None)
    ap.add_argument("--frames", default="0,16,40,73")
    ap.add_argument("--out", default=None)
    ap.add_argument("--px", type=int, default=800)
    a = ap.parse_args()
    rec = a.rec
    poses = load_poses(a.poses or os.path.join(rec, "poses-sfm.csv"))
    X = np.load(a.pts or os.path.join(rec, "sfm-points.npy"))
    print("位姿 %d 帧 / 3D 点 %d" % (len(poses), len(X)))
    ks = [int(x) for x in a.frames.split(",") if x.strip()]

    full = load_yuv(rec)
    print("原图 %d 帧 %s" % (len(full), full[0].shape))
    f, cx, cy = 287.5, 159.5, 159.5
    tiles = []
    for k in ks:
        if k not in poses or k >= len(full):
            continue
        R, C = poses[k]
        Xc = (X - C) @ R                  # 世界→相机
        ok = Xc[:, 2] > 0.1
        Z = Xc[ok, 2]
        u = f * Xc[ok, 0] / Z + cx
        v = f * Xc[ok, 1] / Z + cy
        img = full[k].copy()
        H, W = img.shape[:2]
        # 320² → 640×480：中心 480 裁剪 ×1.5
        uu = u * 1.5 + 80
        vv = v * 1.5
        m = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        # 按深度上色：近红远蓝
        z = Z[m]
        col = np.zeros((m.sum(), 3), np.uint8)
        t = np.clip((z - 0.2) / 1.2, 0, 1)
        col[:, 2] = (255 * (1 - t)).astype(np.uint8)
        col[:, 0] = (255 * t).astype(np.uint8)
        col[:, 1] = 60
        for (x, y), c in zip(np.stack([uu[m], vv[m]], 1).astype(int), col):
            cv2.circle(img, (x, y), 3, c.tolist(), -1)
        cv2.putText(img, "k=%d  3D点 %d/%d 落在画面内 %d" % (k, len(X), len(Z), m.sum()),
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        tiles.append(cv2.resize(img, (a.px, int(a.px * H / W))))
    if not tiles:
        print("没有可渲染的帧")
        return 1
    sheet = np.hstack(tiles) if len(tiles) <= 2 else np.vstack(
        [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)] +
        ([np.zeros_like(tiles[0])] if len(tiles) % 2 else []))
    out = a.out or os.path.join(rec, "reproj-check.png")
    cv2.imwrite(out, sheet)
    print("已写 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
