#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把录制里的 gray.u8（每帧 n×n 的相机灰度）拼成一张联系表 PNG。

为什么需要：录制的 gray 是"相机这一帧到底看见了什么"。诊断"数据被弄乱"时，
必须能排除"那几帧其实是黑屏 / 手挡住镜头 / 对着白墙"——那种帧的深度整片是平的，
ICP 残差极小、内点极高，会"成功"地把垃圾拼进地图（这个坑本项目踩过）。

用法：
    python tools/gray_sheet.py .tmp/rec/<名字> [--frames 0,5,9] [--cols 6] [--out x.png]
默认：均匀抽 24 帧。

依赖：numpy + matplotlib（都在 D:/asr-local/.venv 里）。
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", help="录制目录")
    ap.add_argument("--frames", default="", help="逗号分隔的帧号；默认均匀抽 24 帧")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    meta = {}
    with open(os.path.join(a.rec, "meta.txt"), encoding="utf-8") as f:
        for ln in f:
            if "=" in ln:
                k, v = ln.strip().split("=", 1)
                meta[k] = v
    n = int(meta.get("w", 0))
    if n <= 0:
        print("meta.txt 里没有 w", file=sys.stderr)
        return 1
    path = os.path.join(a.rec, "gray.u8")
    raw = np.fromfile(path, dtype=np.uint8)
    nf = raw.size // (n * n)
    if nf <= 0:
        print("gray.u8 为空或尺寸不对", file=sys.stderr)
        return 1
    g = raw[: nf * n * n].reshape(nf, n, n)

    if a.frames:
        idx = [int(x) for x in a.frames.split(",") if x.strip()]
        idx = [i for i in idx if 0 <= i < nf]
    else:
        idx = list(range(0, nf, max(1, nf // 24)))[:24]

    cols = max(1, a.cols)
    rows = (len(idx) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.75))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for j, k in enumerate(idx):
        ax = axes[j // cols, j % cols]
        ax.imshow(g[k], cmap="gray", vmin=0, vmax=255)
        ax.set_title("k=%d  mean=%.0f" % (k, float(g[k].mean())), fontsize=7)
    out = a.out or os.path.join(a.rec, "gray-sheet.png")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("已写 %s（%d 帧 / 共 %d 帧）" % (out, len(idx), nf))
    return 0


if __name__ == "__main__":
    sys.exit(main())
