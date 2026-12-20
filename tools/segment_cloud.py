#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""segment_cloud.py —— **分段建云 + 段间 ICP 对齐**（覆盖整段录制，不是只一角）。

为什么不能直接全段拼：`image_chain` 是**逐对**估旋转再链起来，74 帧、每对 ~0.2~0.3° 的误差
会累积成几度；直接全段拼，远端帧被摆歪，整片糊成弯木（实测 2.10 × 1.55 × 2.58 m 的一片）。

分段的好处：段内只有 12 帧，累积误差 ≤1~2°，段内云是干净的；段与段之间**有重叠帧**，
用重叠内容做 ICP（点到点 + cKDTree + SVD）把后一段刚体对齐到前一段。

用法：
    python tools/segment_cloud.py <深度录制> --rot <image_chain 录制> \
        --out cloud.npy [--scale 0.5] [--len 12] [--stride 9] [--voxel 0.006] [--zmax 1.6]
"""
import argparse
import csv
import os

import numpy as np
from scipy.spatial import cKDTree


def load(rec, rot, scale, zmax):
    meta = dict(l.split("=", 1) for l in open(os.path.join(rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", 287.5))
    cx = float(meta.get("cx", (n - 1) / 2))
    cy = float(meta.get("cy", (n - 1) / 2))
    inv = np.fromfile(os.path.join(rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    rgb = np.fromfile(os.path.join(rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n).astype(np.int32)
    tz = float(meta.get("targetZ", 0) or 0)
    p50 = float(np.median(inv[inv > 0]))
    s0 = (1.0 / (tz * p50)) if (tz > 0 and p50 > 0) else float(meta.get("s0", 1.0))
    rows = list(csv.reader(open(os.path.join(rot, "frames.csv"), encoding="utf-8")))
    ic = rows[0].index("hint[16]")
    Rs = []
    for row in rows[1:]:
        try:
            Rs.append(np.array([float(x) for x in row[ic].split()], float).reshape(4, 4)[:3, :3])
        except Exception:
            Rs.append(np.eye(3))
    return n, f, cx, cy, s0, inv, rgb, Rs, scale, zmax


def frame_cloud(n, f, cx, cy, s0, inv, rgb, R, k, scale, zmax):
    v, u = np.mgrid[0:n, 0:n]
    Z = np.where(inv[k].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[k].ravel(), 1e-9)), 0.0) * scale
    m = (Z > 0.05) & (Z < zmax)
    if m.sum() < 100:
        return None, None
    Pc = np.stack([(u.ravel()[m] - cx) / f, -(v.ravel()[m] - cy) / f, np.ones(int(m.sum()))], 1) * Z[m][:, None]
    Pw = Pc @ R.T
    c = rgb[k].ravel()[m]
    C = np.stack([((c >> 11) & 31) * 255 // 31, ((c >> 5) & 63) * 255 // 63, (c & 31) * 255 // 31], 1)
    return Pw, C


def voxel_merge(P, C, vox):
    key = np.floor((P - P.min(0)) / vox).astype(np.int64)
    kk = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    o = np.argsort(kk)
    kk, P, C = kk[o], P[o], C[o]
    b = np.r_[0, np.flatnonzero(np.diff(kk)) + 1, len(kk)]
    n = np.diff(b)[:, None]
    return np.add.reduceat(P, b[:-1], 0) / n, np.add.reduceat(C, b[:-1], 0) / n


def icp(src, dst, iters=40, maxdist=0.05, use_color=None):
    """点到点 ICP：把 src 刚体对齐到 dst。返回 (R, t, 残差 mm, 内点比)。"""
    tree = cKDTree(dst)
    R = np.eye(3)
    t = np.zeros(3)
    S = src.copy()
    last = None
    for it in range(iters):
        d, idx = tree.query(S, workers=-1)
        m = d < maxdist
        if m.sum() < 200:
            break
        A, B = S[m], dst[idx[m]]
        ca, cb = A.mean(0), B.mean(0)
        U, sg, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        Ri = Vt.T @ U.T
        if np.linalg.det(Ri) < 0:
            Vt[-1] *= -1
            Ri = Vt.T @ U.T
        ti = cb - Ri @ ca
        R = Ri @ R
        t = Ri @ t + ti
        S = src @ R.T + t
        res = float(np.sqrt((d[m] ** 2).mean()) * 1000)
        if last is not None and abs(last - res) < 0.3:
            break
        last = res
    d, _ = tree.query(S, workers=-1)
    return R, t, last if last else 1e9, float((d < maxdist).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--rot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--lenF", type=int, default=12, dest="lenF")
    ap.add_argument("--stride", type=int, default=9)
    ap.add_argument("--voxel", type=float, default=0.006)
    ap.add_argument("--zmax", type=float, default=1.6)
    a = ap.parse_args()

    n, f, cx, cy, s0, inv, rgb, Rs, scale, zmax = load(a.rec, a.rot, a.scale, a.zmax)
    nf = min(inv.shape[0], len(Rs))
    segs = [(s, min(s + a.lenF - 1, nf - 1)) for s in range(0, nf, a.stride)]
    print("分 %d 段：%s" % (len(segs), " ".join("%d-%d" % s for s in segs)))

    acc_P = np.zeros((0, 3))
    acc_C = np.zeros((0, 3))
    G = np.eye(4)          # 把当前段的世界对齐到全局世界
    for i, (k0, k1) in enumerate(segs):
        # 段内：以 k0 为基准（旋转相对 k0，误差不跨段累积）
        R0 = Rs[k0]
        Ps, Cs = [], []
        for k in range(k0, k1 + 1):
            P, C = frame_cloud(n, f, cx, cy, s0, inv, rgb, R0.T @ Rs[k], k, scale, zmax)
            if P is not None:
                Ps.append(P)
                Cs.append(C)
        if not Ps:
            continue
        P = np.concatenate(Ps)
        C = np.concatenate(Cs)
        P, C = voxel_merge(P, C, a.voxel * 2)
        if len(acc_P) >= 3000:
            # 段间对齐：用本段与前面积累云的重叠做 ICP；初值 = 上一段的位姿（链式旋转差）
            Rg, tg, res, inl = icp(P[::3], acc_P[::3], maxdist=0.08)
            Gg = np.eye(4)
            Gg[:3, :3] = Rg
            Gg[:3, 3] = tg
            print("  段 %d（帧 %d-%d）：点 %6d  对齐残差 %5.1f mm  内点 %3.0f%%"
                  % (i, k0, k1, len(P), res, inl * 100))
            P = P @ Rg.T + tg
        else:
            print("  段 %d（帧 %d-%d）：点 %6d  （首段，直接作为基准）" % (i, k0, k1, len(P)))
        acc_P = np.concatenate([acc_P, P])
        acc_C = np.concatenate([acc_C, C])

    P, C = voxel_merge(acc_P, acc_C, a.voxel)
    lo, hi = P.min(0), P.max(0)
    print("合并后 %d 点，尺寸 %.2f × %.2f × %.2f m" % (len(P), *(hi - lo)))
    np.save(a.out, {"P": P, "C": np.clip(C, 0, 255).astype(np.uint8)}, allow_pickle=True)
    print("→ %s" % a.out)


if __name__ == "__main__":
    main()
