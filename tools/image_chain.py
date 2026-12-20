#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""image_chain.py —— 用**图像**重建整条旋转链，写回 frames.csv 的 hint。

为什么：录制的位姿三份数据互相矛盾，实测（`image_rot.py`，160² INTER_AREA + NCC）：
    0→1   图像 0.32°   hint 声称 2.70°   ← 差 8 倍
    20→21 图像 1.58°   hint 1.98°
    40→41 图像 0.31°   hint 0.31°
    60→61 图像 2.48°   hint 3.94°
旋转错成这样就别指望尺度标定能工作（它的前提是位姿对）。

做法：对每一对相邻帧做"旋转-only warp"，搜 yaw/pitch/roll 使 NCC 最大（旋转畸变与深度无关），
再把相对旋转链起来得到绝对旋转，写进新录制目录的 frames.csv（`hint[16]` 的第 0/1/2 行）。
平移保持录制原样（管线里 hint 的平移本来就不被采用，只有旋转会被采纳）。

用法：
    python tools/image_chain.py <录制> --out <新目录> [--size 160] [--coarse 0.5] [--fine 0.15]
"""
import argparse
import csv
import math
import os
import shutil

import numpy as np

from image_rot import load, make_ray, rot, ncc_warp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--coarse", type=float, default=0.5)
    ap.add_argument("--fine", type=float, default=0.15)
    ap.add_argument("--keyevery", type=int, default=0,
                    help="关键帧间隔（>0 则每帧直接对**最近关键帧**配准，误差不跨整段累积）")
    a = ap.parse_args()

    import cv2
    gray, n, f, c = load(a.rec)
    nf = gray.shape[0]
    m = a.size
    s = m / n
    ff, cc = f * s, c * s
    g = np.stack([cv2.resize(gray[k], (m, m), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for k in range(nf)])
    ray = make_ray(m, ff, cc)

    def best_angle(i, j, rng=None):
        # 🔴 搜索范围要按"两帧隔多远"来定：相邻帧只差 0.3~2.7°，关键帧之间可能差 4~6°。
        #    固定 ±3° 会把关键帧配准卡在边界上（外推），角度就错了。
        R0 = rng if rng else 3.0
        P0 = max(1.0, R0 * 0.7)
        L0 = max(0.8, R0 * 0.5)
        best = (-9.0, 0.0, 0.0, 0.0)
        cg = a.coarse
        for yaw in np.arange(-R0, R0 + 1e-9, cg):
            for pit in np.arange(-P0, P0 + 1e-9, cg):
                for rol in np.arange(-L0, L0 + 1e-9, cg):
                    nc, _ = ncc_warp(g[i], g[j], ray, ff, cc, m,
                                     math.radians(yaw), math.radians(pit), math.radians(rol))
                    if nc > best[0]:
                        best = (nc, yaw, pit, rol)
        _, y0, p0, r0 = best
        fg = a.fine
        for yaw in np.arange(y0 - a.coarse, y0 + a.coarse + 1e-9, fg):
            for pit in np.arange(p0 - a.coarse, p0 + a.coarse + 1e-9, fg):
                for rol in np.arange(r0 - a.coarse, r0 + a.coarse + 1e-9, fg):
                    nc, _ = ncc_warp(g[i], g[j], ray, ff, cc, m,
                                     math.radians(yaw), math.radians(pit), math.radians(rol))
                    if nc > best[0]:
                        best = (nc, yaw, pit, rol)
        return best

    print("  k   yaw°   pitch°  roll°   NCC    累计转角°")
    if a.keyevery > 0:
        keys = list(range(0, nf, a.keyevery))
        Rs = [None] * nf
        Rs[0] = np.eye(3)
        for i in range(1, len(keys)):
            m0, m1 = keys[i - 1], keys[i]
            rng = max(2.5, 0.8 * (m1 - m0))
            nc, yaw, pit, rol = best_angle(m0, m1, rng)
            Rrel = rot(math.radians(yaw), math.radians(pit), math.radians(rol))
            Rs[m1] = Rs[m0] @ Rrel
            cum = math.degrees(math.acos(max(-1, min(1, (np.trace(Rs[m1]) - 1) / 2))))
            print(" K%-2d %+6.2f %+7.2f %+6.2f  %.4f  %6.2f  (对 K%d)" % (m1, yaw, pit, rol, nc, cum, m0))
        for k in range(nf):
            if Rs[k] is not None:
                continue
            # 🔴 **变量名不能叫 `m`**：`m` 是图像边长，被闭包里的 ncc_warp 用着，
            #    改名成 m 会把边长覆盖成关键帧序号（72），NCC 立刻变 0.07 的垃圾。
            kf = min((x for x in keys if x < nf), key=lambda x: abs(x - k))
            rng = max(1.5, 0.9 * abs(k - kf))
            nc, yaw, pit, rol = best_angle(kf, k, rng)
            Rrel = rot(math.radians(yaw), math.radians(pit), math.radians(rol))
            Rs[k] = Rs[kf] @ Rrel
            cum = math.degrees(math.acos(max(-1, min(1, (np.trace(Rs[k]) - 1) / 2))))
            print(" %2d  %+6.2f %+7.2f %+6.2f  %.4f  %6.2f  (对 K%d, 隔 %d)"
                  % (k, yaw, pit, rol, nc, cum, kf, abs(k - kf)))
    else:
        Rs = [np.eye(3)]
        for k in range(1, nf):
            nc, yaw, pit, rol = best_angle(k - 1, k)
            Rrel = rot(math.radians(yaw), math.radians(pit), math.radians(rol))
            Rs.append(Rs[-1] @ Rrel)
            cum = math.degrees(math.acos(max(-1, min(1, (np.trace(Rs[-1]) - 1) / 2))))
            print(" %2d  %+6.2f %+7.2f %+6.2f  %.4f  %6.2f" % (k, yaw, pit, rol, nc, cum))

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("meta.txt", "gray.u8", "imu.csv", "inv.f32", "rawinv.f32", "rgb.u16"):
        p = os.path.join(a.rec, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, fn))

    rows = list(csv.reader(open(os.path.join(a.rec, "frames.csv"), encoding="utf-8")))
    head = rows[0]
    ic = head.index("hint[16]")
    with open(os.path.join(out, "frames.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(head) + "\n")
        for idx, row in enumerate(rows[1:]):
            if idx < len(Rs):
                T = np.eye(4)
                # 平移保持原样（管线不用它），只换旋转三行
                try:
                    old = np.array([float(x) for x in row[ic].split()], float).reshape(4, 4)
                    T[:3, 3] = old[:3, 3]
                except Exception:
                    pass
                T[:3, :3] = Rs[idx]
                row[ic] = " ".join("%.6f" % x for x in T.reshape(-1))
            fh.write(",".join(row) + "\n")
    print("\n→ %s（%d 帧，hint 旋转已换成图像实测）" % (out, nf))


if __name__ == "__main__":
    main()
