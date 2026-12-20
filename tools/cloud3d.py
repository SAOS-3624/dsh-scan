#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cloud3d.py —— 把地图快照画成**真正的三维散点**，并给出深度分布。

为什么：三视图看不出"这团东西到底是房间还是书架"，而相机在原点朝 +z 看，
所以点的 z 就是深度。先把深度分布打出来，"远尾"有多少一眼就知道。

用法：
  python tools/cloud3d.py <map.bin> [--out 3d.png] [--maxz 1.2]
"""
import argparse
import struct

import numpy as np

BVOX = 512


def load(path):
    with open(path, "rb") as f:
        m0=f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1")
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W = [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8)
            f.read(BVOX)  # qage
            if v2: f.read(BVOX * 2)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (w >= 1) & (np.abs(sdf) <= 0.35)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel,
                               (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1))
            W.append(w[keep])
    return np.concatenate(P), np.concatenate(W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--out", default="")
    ap.add_argument("--maxz", type=float, default=0.0, help="只画 z<=maxz 的点（0=不限）")
    a = ap.parse_args()

    p, w = load(a.map)
    z = p[:, 2]
    qs = np.percentile(z, [1, 10, 25, 50, 75, 90, 99])
    print("点 %d  深度百分位 p1/10/25/50/75/90/99 = %s m" %
          (len(p), " ".join("%.2f" % v for v in qs)))
    print("深度 >1.0m 的点 %.1f%%   >1.5m %.1f%%   >2m %.1f%%" %
          (100 * (z > 1).mean(), 100 * (z > 1.5).mean(), 100 * (z > 2).mean()))

    m = np.ones(len(p), bool) if a.maxz <= 0 else (z <= a.maxz)
    p = p[m]
    print("按 --maxz 过滤后 %d 点，包围盒 %s" %
          (len(p), " ".join("%.2f" % v for v in (p.max(0) - p.min(0)))))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(16, 7))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.scatter(p[:, 0], p[:, 2], p[:, 1], c=p[:, 2], cmap="viridis", s=1, linewidths=0)
    ax.set_xlabel("x (m)"); ax.set_ylabel("z 深度 (m)"); ax.set_zlabel("y 高度 (m)")
    ax.set_title("3D（点色 = 深度）")
    ax.view_init(elev=18, azim=-72)
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(p[:, 0], p[:, 1], c=p[:, 2], cmap="viridis", s=2, linewidths=0)
    ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)")
    ax2.set_title("正面 x-y（对照你拍的照片）")
    ax2.set_aspect("equal"); ax2.grid(alpha=.2)
    out = a.out or a.map.replace(".bin", "-3d.png")
    fig.tight_layout(); fig.savefig(out, dpi=110)
    print("已写 " + out)


if __name__ == "__main__":
    main()
