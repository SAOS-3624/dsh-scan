#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make_review.py —— 把 Python 侧的点云（OpenCV 系）做成 review_html 能吃的两份东西。

为什么要它：`review_html.py --pts` 的前端与 `splat_png` 用的是**相机系 y 朝上**
（`v = c − f·Y/Z`），而 `pymap*.py` / `sfm_ba.py` 出来的都是 OpenCV（y 朝下）。
直接喂会上下颠倒、而且"实拍/重建同角度"那一栏会错位。

转换（不是随便翻一下，是同一个相似变换）：
  世界：`P' = S·P`，`S = diag(1,−1,1)`
  位姿：`R' = S·R·S`（= 第二行、第二列同时取负），`t' = S·C`
  于是 `Xw' = R'·Xc' + t'` 仍然成立（Xc' = S·Xc = (x, −y_cv, z) 就是 y 朝上那个系）。

用法：
    python tools/make_review.py <pymap.npy> --rec <录制目录> --poses poses-sfm.csv \
        [--maxpts 260000] [--voxel 0.01] [--out-html x.html] [--frames 0,16,46,73]
"""
import argparse
import csv
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cloud")
    ap.add_argument("--rec", required=True)
    ap.add_argument("--poses", default="poses-sfm.csv")
    ap.add_argument("--maxpts", type=int, default=260000)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--frames", default="0,16,46,73")
    ap.add_argument("--title", default="")
    ap.add_argument("--main-label", default="全段 74 帧")
    ap.add_argument("--out-html", default="")
    a = ap.parse_args()
    rec, pp = a.rec, os.path.join(a.rec, a.poses)

    d = np.load(a.cloud, allow_pickle=True).item()
    P = np.asarray(d["P"], np.float64)
    C = np.asarray(d["C"], np.uint8)
    print("点云 %d 点，包围盒 %s" % (len(P), np.round(np.ptp(P, 0), 2)))

    # 体素降采样（按最长边自适应，保证点数可控）
    vox = a.voxel
    while True:
        key = np.round(P / vox).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_index=True)
        if len(idx) <= a.maxpts or vox > 0.05:
            break
        vox *= 1.25
    P, C = P[idx], C[idx]
    print("降采样（体素 %.3f m）→ %d 点" % (vox, len(P)))

    # OpenCV(y 下) → 前端(y 上)
    P2 = P.copy()
    P2[:, 1] = -P2[:, 1]
    # read_rgb 给的是 BGR，前端要 RGB
    C2 = C[:, ::-1].copy()
    base = os.path.join(".tmp/ab", "review-pts")
    np.save(base + ".npy", {"P": P2, "C": C2}, allow_pickle=True)
    print("已写 %s.npy" % base)

    # poses.txt：k + 16 个空格分隔的 float（R' 行优先 + t'）
    out = base + "-poses.txt"
    n = 0
    with open(out, "w", encoding="utf-8") as f, open(pp) as g:
        for row in csv.reader(g):
            if not row or row[0] == "k":
                continue
            k = int(row[0])
            R = np.array([float(x) for x in row[1:10]]).reshape(3, 3)
            t = np.array([float(x) for x in row[10:13]])
            S = np.diag([1.0, -1.0, 1.0])
            R2 = S @ R @ S
            t2 = S @ t
            # 🔴 **必须写满 16 个数（4×4 行优先）**：`review_html.py` 只认
            #    `len(v) == 17`（k + 16）的行，写 12 个（3×3 平移）会被静默丢掉 ⇒
            #    "实拍/重建同角度"那一栏整个空掉，而日志还照打"投影完成"。
            M = np.eye(4)
            M[:3, :3] = R2
            M[:3, 3] = t2
            f.write("%d %s\n" % (k, " ".join("%.6f" % v for v in M.reshape(-1))))
            n += 1
    print("已写 %s（%d 帧，已做 y 翻转）" % (out, n))

    html = a.out_html or os.path.join(".tmp", "review.html")
    title = a.title or "重建审核"
    cmd = ('"%s" tools/review_html.py --pts "%s.npy" --voxel %.3f '
           '--rec "%s" --poses "%s" --frames %s --minw 2 '
           '--title "%s" --main-label "%s" --out "%s"'
           % (sys.executable, base, vox, rec, out, a.frames, title, a.main_label, html))
    print("→ " + cmd)
    return os.system(cmd)


if __name__ == "__main__":
    sys.exit(main())
