#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把手机存下的地图快照（DSHMAP1，App 的「标记」/「停录」产生）画成三视图 PNG。

为什么需要：用户看到的"板子歪了 / 东西被压缩和重复"是**画面**上的问题，
而 MapDiff 只给数字。这里把快照里"贴近零交叉"的体素直接画出来，
和用户拍的照片对照 —— 三视图分别是：
  正面（x-y）：对应用户正对着拍的那张照片；
  俯视（x-z）：看有没有"同一面被拼成两层"（重复）；
  侧视（z-y）：看有没有整体倾斜（歪）。

用法：
    python tools/map_view.py <map.bin> [--minw 3] [--out x.png]

依赖：numpy + matplotlib。
"""
import argparse
import struct
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BVOX = 512
SDF_SCALE = 32767.0


def load(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if not (magic.startswith(b"DSHMAP1") or magic.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1：%r" % magic)
        v2 = magic.startswith(b"DSHMAP2")
        voxel, trunc, frame, nblocks = struct.unpack(">ffii", f.read(16))
        pts = []
        wts = []
        for _ in range(nblocks):
            bx, by, bz, _mlast = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32)
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8)
            q = np.frombuffer(f.read(BVOX), dtype=np.uint8)
            if v2: f.read(BVOX * 2)
            # 块内下标 = x + z*8 + y*64
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            wx = (bx * 8 + ix + 0.5) * voxel
            wy = (by * 8 + iy + 0.5) * voxel
            wz = (bz * 8 + iz + 0.5) * voxel
            # 只取"贴近零交叉"的体素（= 看得见的那层面），权重按 --minw 过滤
            keep = (w >= 1) & (np.abs(sdf) <= 0.35 * SDF_SCALE)
            if keep.any():
                pts.append(np.stack([wx[keep], wy[keep], wz[keep]], axis=1))
                wts.append(w[keep])
    if not pts:
        raise SystemExit("这份快照里没有可用体素")
    return np.concatenate(pts), np.concatenate(wts), voxel, trunc, frame, nblocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--minw", type=int, default=3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    p, w, voxel, trunc, frame, nb = load(a.map)
    m = w >= a.minw
    if m.sum() < 500:
        print("minW=%d 的点太少（%d），退回 1" % (a.minw, m.sum()))
        m = w >= 1
    p = p[m]

    lo, hi = p.min(0), p.max(0)
    print("点 %d / 块 %d / frame %d" % (len(p), nb, frame))
    print("包围盒 x[%.2f,%.2f] y[%.2f,%.2f] z[%.2f,%.2f] 米"
          % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
    print("尺寸 %.2f × %.2f × %.2f 米" % tuple(hi - lo))

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    views = [((0, 1), "正面 x-y（对照照片）", "x", "y"),
             ((0, 2), "俯视 x-z（看重复/两层）", "x", "z"),
             ((2, 1), "侧视 z-y（看歪）", "z", "y")]
    for ax, ((iu, iv), title, lu, lv) in zip(axes, views):
        ax.scatter(p[:, iu], p[:, iv], s=0.6, c=p[:, 2] if iu != 2 else p[:, 0],
                   cmap="viridis", linewidths=0)
        ax.set_title(title)
        ax.set_xlabel(lu + " (m)")
        ax.set_ylabel(lv + " (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
    out = a.out or a.map.replace(".bin", ".png")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("已写", out)


if __name__ == "__main__":
    sys.exit(main())
