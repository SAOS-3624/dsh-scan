#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""preview_png.py —— 把 DSHMAP2（带 RGB565）地图按某帧相机位姿**正投影**成彩图。

做什么：世界坐标系 = 第 0 帧的相机坐标系，所以把点按第 k 帧位姿的逆变换回相机系、
再用内参投影，就得到"从第 k 帧那个角度看到的彩色点云"——
和手机预览页是同一个看法（手机也是拿相机平面投影刷上去的）。

用法：
    python tools/preview_png.py <map.bin> --poses <pose.csv> [--k 0] [--out x.png] [--n 320]
                                  [--photo <rgb 帧 png>]   # 只用来并排对照
"""
import argparse
import struct

import numpy as np

BVOX = 512


def load(path, minw=1):
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W, C = [], [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8).astype(np.float32)
            f.read(BVOX)
            if v2:
                c565 = np.frombuffer(f.read(BVOX * 2), dtype=">u2").astype(np.int32)
                # 🔴 必须先在 int32 上乘：astype(uint8) 再 *255 会溢出（15*255 mod 256），颜色全黑
                r = ((c565 >> 11) & 0x1F) * 255 // 31
                g = ((c565 >> 5) & 0x3F) * 255 // 63
                b = (c565 & 0x1F) * 255 // 31
                cc = np.stack([r, g, b], 1).astype(np.uint8)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (np.abs(sdf) < 0.6 * trunc) & (w >= minw)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel,
                               (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1))
            W.append(w[keep])
            C.append(cc[keep] if v2 else np.full((int(keep.sum()), 3), 200, np.uint8))
        if not P:
            raise SystemExit("没有点")
        return (np.concatenate(P).astype(np.float64), np.concatenate(W),
                np.concatenate(C), voxel, trunc, v2)


def read_pose_csv(path, k):
    for line in open(path):
        v = line.split()
        if len(v) == 17 and int(v[0]) == k:
            return np.array([float(x) for x in v[1:]]).reshape(4, 4)
    raise SystemExit("位姿文件里没有 k=%d" % k)


def render(P, C, pose, n=320, f=287.5, c=159.5, zmax=3.0, splat=3):
    """把点云按位姿 pose 投影成一张图。

    🔴 两个坑（2026-12-13 夜）：
      ① `v = cy − f·Y/Z`（相机 y 向上、图像行号向下）—— 写成 `+f·Y/Z` 是整图上下翻，
         和 rejudge 自检不过的是同一个错。
      ② splat 要**一次性按深度降序**铺（远→近），不能"每个像素偏移各自排序"，
         否则后写的那个偏移会用远处的点盖掉近处的点，画面出现假的"星芒/穿帮"。
    """
    Ti = np.linalg.inv(pose)
    Q = (Ti @ np.append(P, np.ones((len(P), 1)), 1).T).T[:, :3]
    Z = Q[:, 2]
    m = (Z > 0.05) & (Z < zmax)
    Q, C, Z = Q[m], C[m], Z[m]
    u = np.round(f * Q[:, 0] / Z + c).astype(int)
    v = np.round(-f * Q[:, 1] / Z + c).astype(int)
    if splat < 1:
        splat = 1
    r = splat // 2
    imgs, zbs = [], []
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            uu, vv = u + dx, v + dy
            ok = (uu >= 0) & (uu < n) & (vv >= 0) & (vv < n)
            imgs.append(np.stack([uu[ok], vv[ok]], 1))
            zbs.append(Z[ok])
    pix = np.concatenate(imgs, 0)
    zz = np.concatenate(zbs, 0)
    order = np.argsort(-zz)                 # 远的先写 ⇒ 最后留下的是最近的
    img = np.zeros((n, n, 3), np.uint8)
    zb = np.full((n, n), 1e9)
    Cc = np.tile(C, (splat * splat, 1))[order]
    pix, zz = pix[order], zz[order]
    img[pix[:, 1], pix[:, 0]] = Cc
    zb[pix[:, 1], pix[:, 0]] = zz
    return img, float((zb < 1e8).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--f", type=float, default=287.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--zmax", type=float, default=3.0)
    ap.add_argument("--splat", type=int, default=3)
    a = ap.parse_args()
    P, W, C, voxel, trunc, v2 = load(a.bin)
    pose = read_pose_csv(a.poses, a.k)
    img, cov = render(P, C, pose, a.n, a.f, (a.n - 1) / 2, a.zmax, a.splat)
    out = a.out or ("preview-k%d.png" % a.k)
    try:
        import cv2
        cv2.imwrite(out, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    except Exception:
        from PIL import Image
        Image.fromarray(img).save(out)
    print("%s  点%d  覆盖 %.0f%%" % (out, len(P), cov * 100))
