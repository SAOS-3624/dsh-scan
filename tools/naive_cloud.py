#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""naive_cloud.py —— **绕开 TSDF**：每帧深度图直接反投影成点，按位姿堆起来，量厚度。

为什么要它：用户问"重建出来的不是点、是面，是不是这个面导致了各种 bug"。
这个怀疑必须用实验回答，不能嘴答：

    TSDF 的产物确实是**零交叉等值面**（体素格上的面壳），不是稀疏点。
    所以这里把 TSDF 整个拿掉 —— 不做体素、不做零交叉、不做加权平均，
    就是每帧每个像素反投影成一个点，用位姿摆到世界里。

    如果这样量出来的墙也一样厚 ⇒ 厚度不是"面"造成的，是点本身被放错了位置；
    如果反而很薄 ⇒ 那确实是 TSDF / 面提取在放大问题。

用法：
    python tools/naive_cloud.py <录制目录> --poses <pose.csv> [--step 2] [--minw 1]
        [--plane z,0.75]   # 可选：真平面，axis,value（只对模拟台架有意义）
        [--out cloud.bin]  # 可选：把点存成 npy 供渲染
"""
import argparse
import os

import numpy as np

from plane_audit import load_meta, load_depth, read_poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--step", type=int, default=2, help="像素抽样步长")
    ap.add_argument("--plane", default="", help="真平面 axis,value（可选）")
    ap.add_argument("--box", default="", help="只看这个 AABB 内的点：x0,x1,y0,y1（可选，量背板用）")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    n, f, c, s0 = load_meta(a.rec)
    poses = read_poses(a.poses)
    ks = sorted(poses)
    v, u = np.mgrid[0:n:a.step, 0:n:a.step]
    pts = []
    for k in ks:
        z = load_depth(a.rec, k, n, s0)[::a.step, ::a.step]
        m = z > 0
        if not m.any():
            continue
        zz = z[m]
        x = (u[m] - c) / f * zz
        y = -(v[m] - c) / f * zz
        Pc = np.stack([x, y, zz], 1)
        R = poses[k][:3, :3]
        t = poses[k][:3, 3]
        pts.append(Pc @ R.T + t)
    if not pts:
        print("没有点")
        return
    P = np.concatenate(pts)
    print("朴素拼接：%d 帧 → %d 点（像素抽样 1/%d）" % (len(ks), len(P), a.step))
    lo, hi = P.min(0), P.max(0)
    print("  尺寸 %.2f × %.2f × %.2f m" % tuple(hi - lo))

    if a.plane:
        ax, val = [float(x) for x in a.plane.split(",")]
        Q = P
        if a.box:
            x0, x1, y0, y1 = [float(x) for x in a.box.split(",")]
            oa = [i for i in range(3) if i != int(ax)]
            Q = Q[(Q[:, oa[0]] >= x0) & (Q[:, oa[0]] <= x1) &
                  (Q[:, oa[1]] >= y0) & (Q[:, oa[1]] <= y1)]
        if len(Q) < 100:
            print("  平面内点太少（%d）" % len(Q))
        else:
            d = (Q[:, int(ax)] - val) * 1000
            # 🔴 必须先按"离平面多远"开窗：只按 x/y 框选会把箱子侧面、搁板前沿
            #    （离背板 30 cm 以上）全算进来，RMS 立刻被灌成 160 mm+ 的假数。
            d = d[np.abs(d) < 120]
            print("  真平面(%d=%.3f)：点 %d  RMS %5.1f mm  中位偏 %+5.0f mm  ±20mm内 %3.0f%%  p2/p98 %+.0f/%+.0f"
                  % (int(ax), val, len(d), np.sqrt((d ** 2).mean()), np.median(d),
                     (np.abs(d) < 20).mean() * 100, np.percentile(d, 2), np.percentile(d, 98)))

    if a.out:
        np.save(a.out, P.astype(np.float32))
        print("  写 %s" % a.out)


if __name__ == "__main__":
    main()
