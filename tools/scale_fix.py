#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""scale_fix.py —— 逐帧**绝对尺度**标定（把每帧的深度标到参考帧的尺度上）。

病（2026-12-14 实测）：ZoeDepth 的**逐帧深度中位数在 1.24~2.15 m 之间摆，最大/最小 1.74 倍**。
同一场景只转了个角度，中位深度不该变 74%。每帧把场景放到不同深度，叠加起来就是"好几层"。

为什么这次能做成：**旋转已经准了**（关键帧配准，累计 3.35°、NCC 0.98），
所以"同一射线对应同一物点"这个前提成立。纯旋转下旋转不改变距离：
    点 P 在帧 k 里沿射线 r_k、距离 Z；在参考帧里沿 R·r_k，**距离仍是 Z**。
于是重叠区里 `Z_k / Z_ref` 就是一帧一个的**纯尺度比**，取中位即可。
而且累计只有 3.35°，**所有帧跟帧 0 都高度重叠** ⇒ 直接对帧 0 拟合，一次到位、不链式、不累积。

用法：
    python tools/scale_fix.py <深度录制> --rot <旋转录制> --out <新录制> [--ref 0]
"""
import argparse
import csv
import os
import shutil

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--rot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", type=int, default=0)
    ap.add_argument("--maxratio", type=float, default=4.0)
    a = ap.parse_args()

    meta = dict(l.split("=", 1) for l in open(os.path.join(a.rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", 287.5))
    cx = float(meta.get("cx", (n - 1) / 2))
    cy = float(meta.get("cy", (n - 1) / 2))
    inv = np.fromfile(os.path.join(a.rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    tz = float(meta.get("targetZ", 0) or 0)
    p50 = float(np.median(inv[inv > 0]))
    s0 = (1.0 / (tz * p50)) if (tz > 0 and p50 > 0) else float(meta.get("s0", 1.0))

    rows = list(csv.reader(open(os.path.join(a.rot, "frames.csv"), encoding="utf-8")))
    ic = rows[0].index("hint[16]")
    Rs = []
    for row in rows[1:]:
        try:
            Rs.append(np.array([float(x) for x in row[ic].split()], float).reshape(4, 4)[:3, :3])
        except Exception:
            Rs.append(np.eye(3))
    nf = min(inv.shape[0], len(Rs))

    v, u = np.mgrid[0:n, 0:n]
    ray = np.stack([(u - cx) / f, -(v - cy) / f, np.ones((n, n))], -1).reshape(-1, 3)

    def depth(k):
        return np.where(inv[k].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[k].ravel(), 1e-9)), 0.0)

    Zr = depth(a.ref)
    S = np.ones(nf)
    print("  k   重叠%   尺度比 r   反推 S_k   标定后中位深度 m")
    for k in range(nf):
        if k == a.ref:
            continue
        # 帧 k 的射线 → 参考帧系
        r0 = ray @ (Rs[a.ref].T @ Rs[k]).T
        z = r0[:, 2]
        uu = f * r0[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cx
        vv = cy - f * r0[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z)
        ins = (z > 1e-6) & (uu >= 0) & (uu < n - 0.5) & (vv >= 0) & (vv < n - 0.5)
        xi = np.clip(np.round(uu).astype(int), 0, n - 1)
        yi = np.clip(np.round(vv).astype(int), 0, n - 1)
        Zk = depth(k)
        Zref = Zr[yi * n + xi]
        m = ins & (Zk > 0.05) & (Zref > 0.05)
        if m.sum() < 5000:
            print("  %-3d （重叠不足 %d）" % (k, int(m.sum())))
            continue
        r = Zk[m] / Zref[m]
        r = r[(r > 1 / a.maxratio) & (r < a.maxratio)]
        if len(r) < 5000:
            continue
        med = float(np.median(r))
        for _ in range(3):
            d = r / med - 1.0
            s = 1.4826 * np.median(np.abs(d)) + 1e-9
            keep = np.abs(d) < 2.5 * s
            if keep.sum() < 1000:
                break
            med = float(np.median(r[keep]))
        S[k] = 1.0 / med          # Z_k *= S_k 才与参考帧一致
        print("  %-3d %5.0f   %7.3f   %7.3f    %.2f"
              % (k, 100 * m.mean(), med, S[k], float(np.median(Zk) * S[k])))

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("meta.txt", "frames.csv", "gray.u8", "imu.csv", "rgb.u16"):
        p = os.path.join(a.rec, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, fn))

    cal = np.empty_like(inv)
    for k in range(nf):
        # inv = 1/Z，所以 Z 乘 S ⇔ inv 除 S
        cal[k] = np.where(inv[k] > 1e-6, inv[k] / S[k], 0.0)
    cal.tofile(os.path.join(out, "inv.f32"))
    cal.tofile(os.path.join(out, "rawinv.f32"))
    print("\n→ %s  S 范围 %.3f~%.3f" % (out, S.min(), S.max()))


if __name__ == "__main__":
    main()
