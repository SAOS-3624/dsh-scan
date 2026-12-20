#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pure_rot_cloud.py —— **全段纯旋转点云**：每帧反投影 → 按旋转摆进世界 → 体素合并。

为什么不用 `panorama_fuse` 的全段版本：它把每帧投到**第 0 帧的针孔网格**上，
相机转了 17° 之后边缘会被 tan 拉成畸变 + 竖向条纹（实测就是"一片幕布"）。
正解是根本不过针孔网格：**直接在 3D 里摆**。

纯旋转（平移≈0）下：
    P_world = R_k · P_cam(k)          # 距离不变，只是方向转了
所有帧天然落在同一个世界里，**段与段之间不需要再对齐** —— 因为 R_k 是全局链
（`image_chain.py` 由图像逐对估出来再链成绝对姿态）。

合并用体素：同一个体素里的点取位置/颜色平均（这就是去重 + √N 降噪）。

用法：
    python tools/pure_rot_cloud.py <深度录制> --rot <image_chain 录制> \
        --out cloud.npy [--scale 0.5] [--voxel 0.006] [--zmax 1.6] [--krange 0-73]
"""
import argparse
import csv
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec", help="含 inv.f32 的录制（Zoe 或原始）")
    ap.add_argument("--rot", required=True, help="含正确旋转的录制（image_chain 产物）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="全局尺度（Zoe 偏 2×，常用 0.5）")
    ap.add_argument("--voxel", type=float, default=0.006)
    ap.add_argument("--zmax", type=float, default=2.6)
    ap.add_argument("--krange", default="")
    ap.add_argument("--minobs", type=int, default=0, help="每个体素至少被多少帧看到（可信层）")
    ap.add_argument("--anchor-m", type=float, default=0.0,
                    help="真实长度锚（米）：指定 --anchor-axis 上实测的物理长度，用它定全局尺度")
    ap.add_argument("--anchor-axis", type=int, default=0, help="锚用哪一轴（0=x,1=y,2=z）")
    ap.add_argument("--minw", type=float, default=0.0,
                    help="体素内总权重下限（低于它直接丢，用来剔边缘毛刺）")
    ap.add_argument("--edge", type=float, default=0.35, help="图像边缘的权重（中心为 1）")
    a = ap.parse_args()

    meta = dict(l.split("=", 1) for l in open(os.path.join(a.rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", 287.5))
    cx = float(meta.get("cx", (n - 1) / 2))
    cy = float(meta.get("cy", (n - 1) / 2))
    inv = np.fromfile(os.path.join(a.rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    rgb = np.fromfile(os.path.join(a.rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n).astype(np.int32)
    # 尺度和 Refilter 同口径
    tz = float(meta.get("targetZ", 0) or 0)
    p50 = float(np.median(inv[inv > 0]))
    s0 = (1.0 / (tz * p50)) if (tz > 0 and p50 > 0) else float(meta.get("s0", 1.0))

    rows = list(csv.reader(open(os.path.join(a.rot, "frames.csv"), encoding="utf-8")))
    head = rows[0]
    ic = head.index("hint[16]")
    Rs = []
    for row in rows[1:]:
        try:
            Rs.append(np.array([float(x) for x in row[ic].split()], float).reshape(4, 4)[:3, :3])
        except Exception:
            Rs.append(np.eye(3))

    nf = min(inv.shape[0], len(Rs))
    if a.krange:
        lo, hi = [int(x) for x in a.krange.split("-")]
        ks = list(range(lo, min(hi + 1, nf)))
    else:
        ks = list(range(nf))

    v, u = np.mgrid[0:n, 0:n]
    ray = np.stack([(u - cx) / f, -(v - cy) / f, np.ones((n, n))], -1).reshape(-1, 3)
    Ps, Cs, Ws = [], [], []
    for k in ks:
        Z = np.where(inv[k].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[k].ravel(), 1e-9)), 0.0) * a.scale
        m = (Z > 0.05) & (Z < a.zmax)
        if m.sum() < 100:
            continue
        Pc = ray[m] * Z[m][:, None]
        Pw = Pc @ Rs[k].T                     # 纯旋转：世界 = R·相机
        c = rgb[k].ravel()[m]
        Cs.append(np.stack([((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63,
                            (c & 31) * 255 // 31], 1))
        Ps.append(Pw)
        # 🔴 权重三因子：① 距离（远的不准，1/Z²）② 图像边缘（外插/畸变，径向衰减到 --edge）
        #    ③ 帧数（由体素合并时的累加自然体现）。加权后低权毛边可被 --minw 剔掉。
        rr = np.sqrt(((u.ravel()[m] - cx) / (n / 2)) ** 2 + ((v.ravel()[m] - cy) / (n / 2)) ** 2)
        radial = 1.0 - (1.0 - a.edge) * np.clip(rr, 0, 1) ** 2
        Ws.append((1.0 / np.maximum(Z[m], 0.15) ** 2) * radial)
    if not Ps:
        raise SystemExit("没有点")
    P = np.concatenate(Ps)
    C = np.concatenate(Cs)
    print("拼接：%d 帧 → %d 点" % (len(ks), len(P)))

    # 体素合并：**加权**平均（权重见上），并用 --minw 剔掉观测太少的毛边
    W = np.concatenate(Ws)
    key = np.floor((P - P.min(0)) / a.voxel).astype(np.int64)
    kk = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    order = np.argsort(kk)
    kk, P, C, W = kk[order], P[order], C[order], W[order]
    b = np.r_[0, np.flatnonzero(np.diff(kk)) + 1, len(kk)]
    sw = np.add.reduceat(W, b[:-1])
    Pv = np.add.reduceat(P * W[:, None], b[:-1], 0) / sw[:, None]
    Cv = np.add.reduceat(C * W[:, None], b[:-1], 0) / sw[:, None]
    cnt = np.diff(b)                      # 每个体素收到多少个点（≈ 被多少帧看到）
    print("每体素观测数：中位 %d  p25 %d  p75 %d  （低于 --minobs 的会被丢）"
          % (int(np.median(cnt)), int(np.percentile(cnt, 25)), int(np.percentile(cnt, 75))))
    if a.minobs > 0:
        keep = cnt >= a.minobs
        print("观测数下限 %d：丢 %d / %d 个体素（%.0f%%）"
              % (a.minobs, (~keep).sum(), len(keep), 100 * (~keep).mean()))
        Pv, Cv = Pv[keep], Cv[keep]
    if a.minw > 0:
        keep = sw >= a.minw
        print("权重下限 %.3g：丢 %d / %d 个体素（%.0f%%）" % (a.minw, (~keep).sum(), len(keep),
                                                       100 * (~keep).mean()))
        Pv, Cv = Pv[keep], Cv[keep]
    print("体素合并（%.0f mm，加权）→ %d 点" % (a.voxel * 1000, len(Pv)))
    lo, hi = Pv.min(0), Pv.max(0)
    ext = hi - lo
    print("尺寸 %.3f × %.3f × %.3f m" % tuple(ext))
    if a.anchor_m > 0 and ext[a.anchor_axis] > 1e-6:
        # 🔴 **真实尺寸锚**：深度模型只给相对/近似尺度（Zoe 实测偏 ~2×），所以最后一步必须由
        #    一个**已知的物理长度**定死。用法：量场景里某段实际多长（例如格子宽 0.40 m），
        #    再指定它落在哪一轴。于是全局尺度 = 已知长度 / 当前该轴跨度。
        f_anchor = a.anchor_m / float(ext[a.anchor_axis])
        Pv = Pv * f_anchor
        print("尺度锚：轴 %d 现在 %.3f m，给定 %.3f m ⇒ 整体乘 %.4f；新尺寸 %.3f × %.3f × %.3f m"
              % (a.anchor_axis, ext[a.anchor_axis], a.anchor_m, f_anchor, *(ext * f_anchor)))
    np.save(a.out, {"P": Pv, "C": np.clip(Cv, 0, 255).astype(np.uint8)}, allow_pickle=True)
    print("→ %s" % a.out)


if __name__ == "__main__":
    main()
