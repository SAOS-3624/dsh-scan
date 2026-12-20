#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""keyframe_scale.py —— **关键帧长基线**的逐帧深度尺度估计（尺度与平移可辨识）。

病是什么：深度模型输出的是相对/视差型逆深度，**逐帧的尺度在 ±20~30% 地摆**
（`calib_inv.py` 在 v14 上量到 a = 0.894~1.311）。尺度一摆，同一块面在每帧落到不同深度，
融合就成薄片。

为什么不能用相邻帧（`calib_inv.py` 证明过）：相邻帧平移只有 ~3 mm，在逆深度空间里
"沿光轴前进 3 mm" 与 "尺度变 0.4%" 是**同一个仿射变换** —— 不可分，链会一路漂。

**这里为什么可分**：拿一个**≥10 帧之前**的关键帧当参照（位移 5~10 cm）。
把帧 k 的点按相对位姿搬到关键帧系：
        z_pred = Z_k·(R·ray)_z + t_z
如果帧 k 的深度整体乘了 s：z_pred' = s·(z_pred − t_z) + t_z。
于是每个像素给出一个 s 的估计：s = (depth_m − t_z) / (z_pred − t_z)，
**t_z ≠ 0 时只有正确的那个 s 能让全场一致**（平移是加性的、且随视线方向变号；
尺度是乘性的）。取中位数 + 稳健重拟合即可。

用法：
    python tools/keyframe_scale.py <录制> --out <新目录> [--keygap 10] [--maxgap 24]
        [--minpix 3000] [--s0 <逆深度→米 的系数>]
输出：新录制目录（只换 `inv.f32`/`rawinv.f32`），另写 `scale-report.csv`（每帧估计的 s 与链式累计）。
"""
import argparse
import csv
import os
import shutil

import numpy as np


def load_rec(rec):
    meta = dict(l.split("=", 1) for l in open(os.path.join(rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", 287.5))
    cx = float(meta.get("cx", (n - 1) / 2))
    cy = float(meta.get("cy", (n - 1) / 2))
    s0 = float(meta.get("s0", 0))
    inv = np.fromfile(os.path.join(rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    return meta, n, f, cx, cy, s0, inv


def read_poses(rec, col=3):
    rows = list(csv.reader(open(os.path.join(rec, "frames.csv"), encoding="utf-8")))
    out = []
    for row in rows[1:]:
        try:
            v = row[col].split()
            out.append(np.array([float(x) for x in v], float).reshape(4, 4) if len(v) == 16 else None)
        except Exception:
            out.append(None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", default="", help="位姿 csv（默认读 frames.csv 的第 3 列 hint）")
    ap.add_argument("--keygap", type=int, default=10, help="关键帧往后退几帧（默认 10）")
    ap.add_argument("--maxgap", type=int, default=24, help="关键帧最多退到几帧（默认 24）")
    ap.add_argument("--minpix", type=int, default=3000)
    ap.add_argument("--s0", type=float, default=0.0, help="逆深度→米 的系数；不给就用 meta.s0")
    ap.add_argument("--anchor0", action="store_true", help="每帧直接对第 0 帧估计（不链式）")
    a = ap.parse_args()

    meta, n, f, cx, cy, s0, inv = load_rec(a.rec)
    if a.s0 > 0:
        s0 = a.s0
    if s0 <= 0:
        raise SystemExit("缺 s0（meta 里没有，也没给 --s0）")
    poses = read_poses(a.rec) if not a.poses else None
    if poses is None:
        poses = []
        for line in open(a.poses, encoding="utf-8"):
            v = line.split()
            poses.append(np.array([float(x) for x in v], float).reshape(4, 4) if len(v) == 17 else None)
    nf = inv.shape[0]
    poses = (poses + [None] * nf)[:nf]

    v, u = np.mgrid[0:n, 0:n]
    ray = np.stack([(u - cx) / f, -(v - cy) / f, np.ones((n, n))], -1).reshape(-1, 3)
    flat_u, flat_v = u.ravel(), v.ravel()

    s_est = np.ones(nf)
    print("  k   关键帧   平移 |t| mm   t_z mm   有效像素   s(尺度)   一致度")
    for k in range(1, nf):
        # 选关键帧：`--anchor0` 时一律对第 0 帧估计（**不链式**，避免累计漂移），
        # 否则从 keygap 起往后找第一个平移够大的帧。
        best = None
        if a.anchor0 and k > 0 and poses[0] is not None and poses[k] is not None:
            Trel = np.linalg.inv(poses[0]) @ poses[k]
            tz = float(Trel[2, 3])
            if abs(tz) >= 0.004:
                best = (0, Trel, tz, float(np.linalg.norm(Trel[:3, 3])))
        for gap in (() if best is not None else range(a.keygap, a.maxgap + 1)):
            m = k - gap
            if m < 0:
                break
            if poses[k] is None or poses[m] is None:
                continue
            Trel = np.linalg.inv(poses[m]) @ poses[k]
            tz = float(Trel[2, 3])
            tnorm = float(np.linalg.norm(Trel[:3, 3]))
            if abs(tz) < 0.004:      # t_z 太小 ⇒ 分母病态，换更远的关键帧
                continue
            best = (m, Trel, tz, tnorm)
            break
        if best is None:
            print("  %-3d （找不到可用关键帧，s=1）" % k)
            continue
        m, Trel, tz, tnorm = best

        Zk = np.where(inv[k].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[k].ravel(), 1e-9)), 0.0)
        mk = Zk > 0.05
        Pc = ray * Zk[:, None]
        Pm = Pc @ Trel[:3, :3].T + Trel[:3, 3]
        z = Pm[:, 2]
        ok = mk & (z > 0.05)
        with np.errstate(divide="ignore", invalid="ignore"):
            um = f * Pm[:, 0] / z + cx
            vm = cy - f * Pm[:, 1] / z
        inb = ok & (um >= 0) & (um < n) & (vm >= 0) & (vm < n)
        xi = np.clip(np.round(um).astype(int), 0, n - 1)
        yi = np.clip(np.round(vm).astype(int), 0, n - 1)
        Zm = np.where(inv[m].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[m].ravel(), 1e-9)), 0.0)
        dep_m = Zm[yi * n + xi]
        good = inb & (dep_m > 0.05)
        if good.sum() < a.minpix:
            print("  %-3d %-6d %8.0f  %+7.0f    %6d   （重叠不足，s=1）" % (k, m, tnorm * 1000, tz * 1000, good.sum()))
            continue

        zp = z[good]
        dm = dep_m[good]
        den = zp - tz
        sel = np.abs(den) > 3.0 * abs(tz)          # 只留"平移效应明显"的像素，否则病态
        if sel.sum() < a.minpix:
            print("  %-3d %-6d %8.0f  %+7.0f    %6d   （可辨识像素不足，s=1）" % (k, m, tnorm * 1000, tz * 1000, int(sel.sum())))
            continue
        zp, dm, den = zp[sel], dm[sel], den[sel]
        s = (dm - tz) / den
        s = s[np.isfinite(s) & (s > 0.3) & (s < 3.0)]
        if len(s) < a.minpix:
            print("  %-3d %-6d %8.0f  %+7.0f    %6d   （比值离谱，s=1）" % (k, m, tnorm * 1000, tz * 1000, len(s)))
            continue
        # 稳健：中位 → 2.5σ 内最小二乘（这里只有尺度，一步 RMS 最小即可）
        med = float(np.median(s))
        for _ in range(3):
            r = s - med
            sig = 1.4826 * np.median(np.abs(r)) + 1e-6
            kp = np.abs(r) < 2.5 * sig
            if kp.sum() < 200:
                break
            med = float(np.median(s[kp]))
        agree = float(np.mean(np.abs(s / med - 1.0) < 0.05))
        s_est[k] = med
        print("  %-3d %-6d %8.0f  %+7.0f    %6d   %6.3f    %4.0f%%"
              % (k, m, tnorm * 1000, tz * 1000, len(s), med, agree * 100))

    # 链式：把每帧标到第 0 帧（s 是 Z 的乘子 ⇒ inv 除以 s）
    cum = s_est.copy() if a.anchor0 else np.cumprod(s_est)
    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("meta.txt", "frames.csv", "gray.u8", "imu.csv", "rgb.u16", "truth.csv", "truth_scale.csv"):
        p = os.path.join(a.rec, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, fn))

    cal = np.empty_like(inv)
    for k in range(nf):
        cal[k] = np.where(inv[k] > 1e-6, inv[k] / cum[k], 0.0)
    cal.tofile(os.path.join(out, "inv.f32"))
    cal.tofile(os.path.join(out, "rawinv.f32"))

    with open(os.path.join(out, "scale-report.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("k,s,cum\n")
        for k in range(nf):
            fh.write("%d,%.6f,%.6f\n" % (k, s_est[k], cum[k]))
    print("\n→ %s（%d 帧）  s 范围 %.3f~%.3f  累计 %.3f~%.3f"
          % (out, nf, s_est.min(), s_est.max(), cum.min(), cum.max()))


if __name__ == "__main__":
    main()
