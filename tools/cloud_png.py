#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cloud_png.py —— 把 DSHMAP2 地图从**外面**看（手机预览就是这么看的）。

为什么要单独一个：从第 k 帧的**原位**投影（preview_png.py）会撞上体素栅格的径向摩尔纹
（一堆不同深度的规则栅格叠在同一张图上），看着像"星芒",其实不是错位。手机预览是
相机站在点云外面 `dist≈1.8·radius` 处朝中心看 —— 这里就照它那么画。

用法：
    python tools/cloud_png.py <map.bin> --out x.png [--minw 2] [--views front,iso,top,side]
                              [--px 480] [--splat 2] [--color 1]
"""
import argparse
import struct

import numpy as np

BVOX = 512


def load(path, minw=2, sdf_gate=0.35):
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
            cc = None
            if v2:
                c565 = np.frombuffer(f.read(BVOX * 2), dtype=">u2").astype(np.int32)
                r = ((c565 >> 11) & 0x1F) * 255 // 31
                g = ((c565 >> 5) & 0x3F) * 255 // 63
                b = (c565 & 0x1F) * 255 // 31
                cc = np.stack([r, g, b], 1).astype(np.uint8)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (np.abs(sdf) < sdf_gate * trunc) & (w >= minw)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel,
                               (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1))
            W.append(w[keep])
            C.append(cc[keep] if cc is not None else np.full((int(keep.sum()), 3), 190, np.uint8))
        if not P:
            raise SystemExit("没有点")
        return (np.concatenate(P).astype(np.float64), np.concatenate(W),
                np.concatenate(C), voxel, trunc, v2)


def orbit_basis(az_deg, el_deg):
    """返回 (相机位置方向单位向量, right, up)，世界系里朝原点看。"""
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    up0 = np.array([0.0, 1.0, 0.0])
    right = np.cross(up0, d)
    n = np.linalg.norm(right)
    right = right / n if n > 1e-9 else np.array([1.0, 0, 0])
    up = np.cross(d, right)
    return d, right, up


def render(P, C, center, radius, az, el, px=480, splat=2, color=True, fov_deg=45):
    d, right, up = orbit_basis(az, el)
    eye = center + d * (radius * 1.8)
    # 相机系：+z 朝前（背离相机指向场景），x=right, y=-up（图像 y 向下）
    f = 0.5 * px / np.tan(np.radians(fov_deg) / 2)
    Q = P - eye
    zc = Q @ (-d)
    xc = Q @ right
    yc = Q @ (-up)
    m = zc > 1e-3
    u = f * xc[m] / zc[m] + px / 2
    # 🔴 yc 已经是"向下为正"（yc = Q·(−up)），所以这里**不能再加负号**。
    #    原来写成 `v = −f·yc/zc`，整个渲染上下颠倒（判据：上方红点应落在小行号，
    #    实测落在 293/400 而下方蓝点在 107/400）。所有历史视图图都是倒的。
    v = f * yc[m] / zc[m] + px / 2
    zz = zc[m]
    cc = C[m] if color else np.full((int(m.sum()), 3), 200, np.uint8)
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    img = np.full((px, px, 3), 18, np.uint8)
    zb = np.full((px, px), 1e9)
    order = np.argsort(-zz)               # 远的先写
    ui, vi, zz, cc = ui[order], vi[order], zz[order], cc[order]
    for dx in range(-(splat // 2), splat // 2 + 1):
        for dy in range(-(splat // 2), splat // 2 + 1):
            uu, vv = ui + dx, vi + dy
            ok = (uu >= 0) & (uu < px) & (vv >= 0) & (vv < px)
            u2, v2, z2, c2 = uu[ok], vv[ok], zz[ok], cc[ok]
            img[v2, u2] = c2
            zb[v2, u2] = z2
    return img, float((zb < 1e8).mean())


VIEWS = {"front": (0, 0), "iso": (35, 20), "left": (-55, 12), "top": (0, 85), "side": (90, 5)}


def save(img, path):
    try:
        import cv2
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    except Exception:
        from PIL import Image
        Image.fromarray(img).save(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("--out", default="cloud.png")
    ap.add_argument("--minw", type=int, default=2)
    ap.add_argument("--px", type=int, default=480)
    ap.add_argument("--splat", type=int, default=2)
    ap.add_argument("--views", default="front,iso,top,side")
    ap.add_argument("--color", type=int, default=1)
    a = ap.parse_args()
    P, W, C, voxel, trunc, v2 = load(a.bin, a.minw)
    lo, hi = P.min(0), P.max(0)
    center = (lo + hi) / 2
    radius = 0.5 * float(np.linalg.norm(hi - lo))
    tiles = []
    for name in a.views.split(","):
        az, el = VIEWS.get(name, (0, 0))
        img, cov = render(P, C, center, radius, az, el, a.px, a.splat, bool(a.color))
        tiles.append((name, img, cov))
        print("%-8s 覆盖 %.0f%%" % (name, cov * 100))
    cols = 2 if len(tiles) > 1 else 1
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * a.px, cols * a.px, 3), 18, np.uint8)
    for i, (_n, img, _c) in enumerate(tiles):
        r, c = i // cols, i % cols
        sheet[r * a.px:(r + 1) * a.px, c * a.px:(c + 1) * a.px] = img
    save(sheet, a.out)
    print("%s  点%d  尺寸 %.2f × %.2f × %.2f m" % (a.out, len(P), hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
