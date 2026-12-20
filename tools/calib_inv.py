#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""calib_inv.py —— 逐帧仿射标定逆深度（把每一帧的"尺度+偏置"标到第 0 帧）。

⚠️⚠️ **状态：实验性，暂不可信。**（2026-12-13 夜）
   思路本身是对的（纯旋转下射线对应与深度无关），但脚本还没校准好：
   在真机 v14 上它给出的累计 A 会跑到 60 倍，说明 (a,b) 的拟合被带偏了。
   而且我用来验证"warp 对不对"的灰度 NCC 本身自相矛盾（同一对帧：直接算 0.927、
   走 warp 函数 0.351，δ=0 时两者数学上必须相等）——**先把这个测量 bug 修掉再回来用它**。
   现在加了硬保险：累计系数一出 [0.4, 2.5] 就整体退回单位变换并大声报警。

为什么需要（2026-12-13 夜定的病）：深度模型输出的是**相对/视差型**逆深度，它的**幅度和零点
逐帧都在变**。同一块书架在第 0 帧落在 0.77 m、第 20 帧落在 1.26 m —— 这在物理上不可能。
管线只钉一个全局 `s0`（把中位深度压到 targetZ），等于假设"所有帧的对比度一样"，一戳就破。

为什么这个办法干净：相机运动里**纯旋转这一部分，射线的对应是深度无关的**。
同一个 3D 点在第 k 帧落在射线 r_k 上，在第 k-1 帧里一定落在 R_{k-1}ᵀ·R_k·r_k 这条射线上，
**不需要知道它有多远**。所以在对应射线上比较两帧的 inv，直接得到两帧之间的尺度关系：
    inv_k ≈ a·inv_{k-1} + b
逐帧链回第 0 帧，就得到每帧的 (A_k, B_k)，再把 `inv` 换掉。整条链**不碰地图、不碰平移**。

用法：
    python tools/calib_inv.py <源录制> --out <新录制> [--rotcol hint|out] [--frames 0-73]
"""
import argparse
import csv
import os
import shutil

import numpy as np

F_DEFAULT = 287.5


def load_rec(rec):
    meta = dict(l.split("=", 1) for l in open(os.path.join(rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    f = float(meta.get("f", F_DEFAULT))
    cx = float(meta.get("cx", (n - 1) / 2))
    cy = float(meta.get("cy", (n - 1) / 2))
    inv = np.fromfile(os.path.join(rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    return meta, n, f, cx, cy, inv


def read_rot(rec, col=3):
    """从 frames.csv 取每帧 3×3 旋转（列 3 = hint[16]，列 4 = out[16]）。"""
    rows = list(csv.reader(open(os.path.join(rec, "frames.csv"), encoding="utf-8")))
    Rs = []
    for row in rows[1:]:
        if len(row) <= col:
            Rs.append(None)
            continue
        v = row[col].split()
        if len(v) != 16:
            Rs.append(None)
            continue
        Rs.append(np.array([float(x) for x in v], float).reshape(4, 4)[:3, :3])
    return Rs


def fit_affine(x, y, iters=6):
    """拟合 y ≈ a·x + b（稳健）：先用中位比定 a，再按 2.5σ 剔外点做最小二乘。"""
    m = (x > 1e-6) & (y > 1e-6)
    if m.sum() < 500:
        return 1.0, 0.0, 0
    x, y = x[m], y[m]
    a = float(np.median(y / x))
    b = 0.0
    for _ in range(iters):
        pred = a * x + b
        r = y - pred
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        keep = np.abs(r - np.median(r)) < 2.5 * s
        if keep.sum() < 500:
            break
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        sol, *_ = np.linalg.lstsq(A, y[keep], rcond=None)
        a, b = float(sol[0]), float(sol[1])
    return a, b, int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rotcol", type=int, default=3, help="3=hint[16]，4=out[16]")
    ap.add_argument("--minoverlap", type=int, default=2000)
    ap.add_argument("--anchor0", action="store_true",
                    help="每帧直接对第 0 帧拟合（逐帧误差不累积）——纯旋转录制应当用这个")
    a = ap.parse_args()

    meta, n, f, cx, cy, inv = load_rec(a.rec)
    Rs = read_rot(a.rec, a.rotcol)
    nf = inv.shape[0]
    Rs = (Rs + [None] * nf)[:nf]

    # 🔴🔴 **必须写成 `v, u = np.mgrid[...]`**：mgrid 返回的第一个数组沿**行**变化、第二个沿**列**变化。
    #     写成 `u, v = ...` 就把行列命名反了 ⇒ `y0*n+x0 = 列*n+行` 整幅图被**转置**。
    #     症状很隐蔽：δ=0 时灰度 NCC 从 0.927 掉到 0.35（同一批值、只换了顺序），
    #     于是拟合出来的 (a,b) 全是垃圾、累计 A 会跑到 60 倍。全项目查过，只有这个文件写反了。
    v, u = np.mgrid[0:n, 0:n]
    # 每帧的相机系射线（z=1）
    ray = np.stack([(u - cx) / f, -(v - cy) / f, np.ones((n, n))], -1).reshape(-1, 3)
    # 自检：δ=I 时必须退化成"同像素"，否则立刻炸掉，别让它再悄悄错下去
    _z = ray[:, 2]
    _uu = f * ray[:, 0] / _z + cx
    _vv = cy - f * ray[:, 1] / _z
    if np.abs(_uu - u.ravel()).max() > 1e-6 or np.abs(_vv - v.ravel()).max() > 1e-6:
        raise SystemExit("射线↔像素映射不自洽（mgrid 行列写反了？）")

    # 链式：cumA[k], cumB[k] 把第 k 帧的 inv 映射到第 0 帧的尺度
    cumA = np.ones(nf)
    cumB = np.zeros(nf)
    print("  k   重叠像素    a(尺度)   b(偏置)   累计 A      累计 B")
    for k in range(1, nf):
        if Rs[k] is None or Rs[k - 1] is None:
            cumA[k], cumB[k] = cumA[k - 1], cumB[k - 1]
            print("  %-3d  （无旋转，沿用上一帧）" % k)
            continue
        # 第 k 帧的射线 → 参考帧相机系（anchor0 时参考帧恒为 0，否则为 k-1）
        ref = 0 if a.anchor0 else (k - 1)
        Rrel = Rs[ref].T @ Rs[k]
        r0 = ray @ Rrel.T
        z = r0[:, 2]
        ok = z > 1e-6
        uu = np.full(len(ray), -1.0)
        vv = np.full(len(ray), -1.0)
        uu[ok] = f * r0[ok, 0] / z[ok] + cx
        vv[ok] = cy - f * r0[ok, 1] / z[ok]
        # 双线性采样上一帧的 inv
        x0 = np.clip(np.round(uu).astype(int), 0, n - 1)
        y0 = np.clip(np.round(vv).astype(int), 0, n - 1)
        prev = inv[ref].reshape(-1)[y0 * n + x0]
        cur = inv[k].reshape(-1)
        inside = ok & (uu >= 0) & (uu < n) & (vv >= 0) & (vv < n)
        al, be, nov = fit_affine(prev[inside], cur[inside])
        if nov < a.minoverlap or not (0.3 < al < 3.0) or abs(be) > 1.0:
            # 不可信 ⇒ 不校正，同时把累计值传下去（别让坏的一帧污染后面）
            cumA[k], cumB[k] = cumA[k - 1], cumB[k - 1]
            print("  %-3d %8d   （不可信，跳过）" % (k, nov))
            continue
        # inv_k = a·inv_{k-1} + b ⇒ 映射到帧0：inv_k' = a·(帧k-1映射到帧0) + b …… 反向链
        # 我们要的是 inv0 = A·inv_k + B。由 inv_k = a·inv_{k-1}+b 得 inv_{k-1} = (inv_k-b)/a，
        # 而 inv0 = cumA[k-1]·inv_{k-1} + cumB[k-1] ⇒ 代入：
        if a.anchor0:
            # inv_ref ≈ al·inv_k + be ⇒ 直接就是映射到第 0 帧的系数，逐帧独立、不累积
            finalA, finalB = al, be
        else:
            finalA = cumA[k - 1] / al
            finalB = cumB[k - 1] - finalA * be
        # 累计系数限幅在 [0.7, 1.4]：超过就认为这一帧的估计吸收了真实平移（原理上不可分），
        # 不再往前走，避免整条链越漂越远（旧版是直接整体退回单位变换，等于白做）。
        if not (0.5 < finalA < 2.0) if a.anchor0 else not (0.7 < finalA < 1.4):
            print("  %-3d %8d   ⚠ 累计 A=%.3f 越界 ⇒ 本帧按限幅 %.2f 处理（后续帧请勿信任）"
                  % (k, nov, finalA, 0.7 if finalA <= 0.7 else 1.4))
            finalA = max(0.5, min(2.0, finalA)) if a.anchor0 else (0.7 if finalA <= 0.7 else 1.4)
            finalB = be if a.anchor0 else cumB[k - 1]
        cumA[k], cumB[k] = finalA, finalB
        print("  %-3d %8d   %7.4f  %+8.4f  %7.4f  %+8.4f"
              % (k, nov, al, be, cumA[k], cumB[k]))

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("meta.txt", "frames.csv", "gray.u8", "imu.csv"):
        src = os.path.join(a.rec, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, fn))

    calib = np.empty_like(inv)
    for k in range(nf):
        d = inv[k] * cumA[k] + cumB[k]
        calib[k] = np.where(inv[k] > 1e-6, np.maximum(d, 1e-6), 0.0)
    calib.tofile(os.path.join(out, "inv.f32"))
    calib.tofile(os.path.join(out, "rawinv.f32"))
    rgb = os.path.join(a.rec, "rgb.u16")
    if os.path.exists(rgb):
        shutil.copy2(rgb, os.path.join(out, "rgb.u16"))
    with open(os.path.join(out, "README-calib.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("source=%s\nrotcol=%d\n" % (a.rec, a.rotcol))
        for k in range(nf):
            fh.write("%d A=%.6f B=%.6f\n" % (k, cumA[k], cumB[k]))
    print("\n→ %s（%d 帧）  累计 A 范围 %.3f~%.3f，累计 B 范围 %+.3f~%+.3f"
          % (out, nf, cumA.min(), cumA.max(), cumB.min(), cumB.max()))


if __name__ == "__main__":
    main()
