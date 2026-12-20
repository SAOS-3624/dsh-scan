#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可行性实验：**图像位移场 + 深度图 → 相机运动（6 自由度）**，并用多种帧间隔做一致性检验。

要回答的问题（用户的提议）：
  1. 「视差」能不能不靠 ICP、而是靠**相邻多帧的图像 + 深度图**算出来？
  2. 用**不同相邻间隔**（k→k+1、k→k+2、k→k+4）一起算，结果一致吗？
     （一致 = 模型对；不一致 = 位移场被别的东西污染了）
  3. 算出来的平移和"用户真实动作"（左扫再回来）对得上吗？

方法（Longuet-Higgins 小运动光流，相机系 x 右 / y 下 / z 前）：
    du = (u·v/f)·ωx − (f + u²/f)·ωy + v·ωz + (f·Tx − u·Tz)/Z
    dv = (f + v²/f)·ωx − (u·v/f)·ωy − u·ωz + (f·Ty − v·Tz)/Z
  给定位移场 (du,dv) 和深度 Z，**对 (ω,T) 是线性的** ⇒ 最小二乘直接解 6 个未知数。
  深度不同的像素把「旋转」和「平移」分开（旋转项与 Z 无关，平移项 ∝ 1/Z）——
  这正是深度图作为"辅助"的价值。

用法：
    python tools/flow_feasibility.py .tmp/rec/<名字> [--intervals 1,2,4] [--patch 48]
"""
import argparse
import csv
import io
import sys

import numpy as np


def read_rec(rec):
    rows = list(csv.reader(io.open(rec + "/frames.csv", encoding="utf-8")))
    idx = {h: i for i, h in enumerate(rows[0])}
    d = rows[1:]
    n = int(open(rec + "/meta.txt", encoding="utf-8").read().split("w=")[1].split("\n")[0])
    f = float(d[0][idx["f"]])
    cx = float(d[0][idx["f"]]) * 0 + (n - 1) * 0.5      # 主点：手机用 (n-1)/2
    cy = cx
    s = float(d[0][idx["s"]])
    inv = np.fromfile(rec + "/inv.f32", dtype="<f4")
    nf = inv.size // (n * n)
    inv = inv[: nf * n * n].reshape(nf, n, n)
    gray = np.fromfile(rec + "/gray.u8", dtype=np.uint8).reshape(-1, n, n)
    tcam = np.array([float(r[idx["tCamMs"]]) for r in d]) / 1000.0
    return d, idx, n, f, cx, cy, s, inv, gray, tcam


def patch_shift(a, b, p):
    """相位相关求一块 p×p 的位移（内容位移，像素）。"""
    A = a - a.mean()
    B = b - b.mean()
    FA = np.fft.fft2(A)
    FB = np.fft.fft2(B)
    R = FA * np.conj(FB)
    R /= np.abs(R) + 1e-9
    c = np.fft.ifft2(R).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    if dx > p // 2:
        dx -= p
    if dy > p // 2:
        dy -= p
    # 相关峰相对背景的突出程度（相位相关归一化后峰值通常 0.05~0.3）
    peak = float(c[dy % p, dx % p] / (np.abs(c).mean() + 1e-9))
    return -dx, -dy, peak


def solve_pair(g0, g1, z0, f, cx, cy, p, fix_w=False):
    """解一对帧的 (ω, T)。返回 ω(3), T(3), 残差, 用的块数。"""
    n = g0.shape[0]
    A = []
    b = []
    for v0 in range(0, n - p + 1, p // 2):
        for u0 in range(0, n - p + 1, p // 2):
            du, dv, pk = patch_shift(g0[v0:v0 + p, u0:u0 + p].astype(np.float64),
                                     g1[v0:v0 + p, u0:u0 + p].astype(np.float64), p)
            if pk < 8.0 or (du == 0 and dv == 0):
                continue
            uc = u0 + p / 2 - cx
            vc = v0 + p / 2 - cy
            Z = float(np.median(z0[v0:v0 + p, u0:u0 + p]))
            if not (Z > 0.05):
                continue
            if fix_w:      # 只解平移（旋转项置零）
                A.append([0.0, 0.0, 0.0, f / Z, 0.0, -uc / Z])
                b.append(du)
                A.append([0.0, 0.0, 0.0, 0.0, f / Z, -vc / Z])
                b.append(dv)
            else:
                A.append([uc * vc / f, -(f + uc * uc / f), vc, f / Z, 0.0, -uc / Z])
                b.append(du)
                A.append([(f + vc * vc / f), -uc * vc / f, -uc, 0.0, f / Z, -vc / Z])
                b.append(dv)
    if len(A) < 30:
        return None
    A = np.array(A)
    b = np.array(b)
    # 稳健：迭代剔外点
    keep = np.ones(len(b), dtype=bool)
    for _ in range(4):
        x, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        r = A @ x - b
        lim = 2.0 * np.median(np.abs(r[keep])) + 1e-6
        nk = np.abs(r) <= lim
        if nk.sum() < 30 or nk.sum() == keep.sum():
            break
        keep = nk
    x, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
    res = float(np.sqrt(np.mean((A[keep] @ x - b[keep]) ** 2)))
    return x[:3], x[3:], res, int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--intervals", default="1,2,4")
    ap.add_argument("--patch", type=int, default=48)
    ap.add_argument("--frames", default="", help="只算这些帧（逗号分隔）；默认均匀抽 12 个")
    ap.add_argument("--fixw", action="store_true", help="只解平移（旋转固定为 0）")
    a = ap.parse_args()
    d, idx, n, f, cx, cy, s, inv, gray, tcam = read_rec(a.rec)
    iv = [int(x) for x in a.intervals.split(",")]
    nf = min(len(d), inv.shape[0], gray.shape[0])
    zall = 1.0 / (s * np.maximum(inv, 1e-5))
    print("录制 %s：%d 帧 / %d² / f=%.1f / 深度中位 %.2f m" % (a.rec.split("/")[-1], nf, n, f, float(np.median(zall[0]))))

    ks = [int(x) for x in a.frames.split(",")] if a.frames else list(range(4, nf - 5, max(1, (nf - 10) // 12)))
    print("帧间隔 → 解出来的 (ωx,ωy,ωz)°/帧 与 (Tx,Ty,Tz) cm/帧；残差 px")
    for k in ks:
        line = "k=%3d " % k
        for m in iv:
            if k + m >= nf:
                continue
            r = solve_pair(gray[k].astype(np.float64), gray[k + m].astype(np.float64),
                           zall[k], f, cx, cy, a.patch, a.fixw)
            if r is None:
                line += " | m=%d 样本不足" % m
                continue
            w, T, res, used = r
            line += " | m=%d ω=(%+.2f,%+.2f,%+.2f)° T=(%+.1f,%+.1f,%+.1f)cm 残差%.2f n=%d" % (
                m, np.degrees(w[0]) / m, np.degrees(w[1]) / m, np.degrees(w[2]) / m,
                T[0] / m * 100, T[1] / m * 100, T[2] / m * 100, res, used)
        print(line)

    print()
    print("判读：① 同一帧不同 m 的 T/m 应该接近（运动匀速时）；② Tx 应先负后正（用户左扫再回来）；")
    print("      ③ 残差应在 1 px 以内；④ 如果不同 m 的 T/m 差很多，说明位移场被非刚性/遮挡污染。")


if __name__ == "__main__":
    sys.exit(main())
