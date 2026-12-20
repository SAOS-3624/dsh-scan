#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""map_vs_photo.py —— 把融合地图**从某一帧的位姿**渲出来，和那一帧的真照片并排。

这是"重建到底对不对"的终审：`cloud_qa` 只量平面，`synth_view` 只验单帧深度；
能回答"地图是不是这个房间"的只有这一张对照图。
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fsf_view import load                                    # noqa: E402
from synth_view import load_poses, read_inv, read_rgb, load_s  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("pts")
    ap.add_argument("--poses", default=None)
    ap.add_argument("--frames", default="0,16,40,73")
    ap.add_argument("--px", type=int, default=420)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = a.rec
    n = 320
    f, cx, cy = 287.5, 159.5, 159.5
    P, N, C = load(a.pts)
    poses = load_poses(a.poses or os.path.join(rec, "poses-sfm.csv"))
    rgb = read_rgb(rec, n)
    print("地图 %d 点" % len(P))
    rows = []
    for k in [int(x) for x in a.frames.split(",")]:
        if k not in poses:
            continue
        R, Ck = poses[k]
        Xc = (P - Ck) @ R
        z = Xc[:, 2]
        ok = z > 0.05
        zz = z[ok]
        u = np.round(f * Xc[ok, 0] / zz + cx).astype(int)
        v = np.round(f * Xc[ok, 1] / zz + cy).astype(int)
        m = (u >= 0) & (u < n) & (v >= 0) & (v < n)
        img = np.full((n, n, 3), 20, np.uint8)
        zb = np.full((n, n), 1e9, np.float32)
        o = np.argsort(-zz[m])
        uu, vv, zi, ci = u[m][o], v[m][o], zz[m][o], C[ok][m][o]
        for q in range(len(uu)):
            if zi[q] < zb[vv[q], uu[q]]:
                zb[vv[q], uu[q]] = zi[q]
                img[vv[q], uu[q]] = ci[q]
        cov = (zb < 1e8).mean()
        photo = rgb[k]
        tmask = zb < 1e8
        diff = float(np.mean(np.abs(img[tmask].astype(np.int16) - photo[tmask].astype(np.int16))))
        a1 = cv2.resize(img, (a.px, a.px))
        a2 = cv2.resize(photo, (a.px, a.px))
        cv2.putText(a1, "地图@k=%d 覆盖%d%%" % (k, int(cov * 100)), (6, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.putText(a1, "亮度差 %.1f" % diff, (6, a.px - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1)
        cv2.putText(a2, "真照片 k=%d" % k, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        rows.append(np.hstack([a1, a2]))
        print("  k=%2d 覆盖 %5.1f%% 重叠亮度差 %5.2f" % (k, cov * 100, diff))
    sheet = np.vstack(rows)
    out = a.out or os.path.join(rec, "map-vs-photo.png")
    cv2.imwrite(out, sheet)
    print("已写 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
