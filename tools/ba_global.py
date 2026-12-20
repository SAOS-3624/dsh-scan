#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ba_global.py —— 全局 BA：**只用重投影**约束轨迹与结构，深度只留一个全局尺度。

为什么必须是它（2026-12-14）：`sfm_ba.py` 的平移是用单目深度线性解出来的
（`[m̃2]×t = −Z1·[m̃2]×R m̃1`），而那份深度**同一帧内部就偏 25%**。
结果：轨迹方向对、但每个 44 mm 的位移都带 25% 的错，累积成"蓝箱被拉成 1.42 m（真值 0.20）"。

BA 把深度**从位姿里彻底拿掉**：残差只有重投影（像素），于是
  * 轨迹形状由像素定死（只差一个全局尺度）；
  * 全局尺度最后再用单目深度（或用户给的实物尺寸）定一次。

规范固定：位姿 0 钉成 (I, 0)（去掉 6 自由度）+ 一条"远帧平移模长不变"的约束（去掉尺度）。
"""
import argparse
import os
import pickle
import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--maxobs", type=int, default=60000)
    ap.add_argument("--loss", default="huber")
    ap.add_argument("--fscale", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = a.rec
    d = pickle.load(open(os.path.join(rec, "sfm-tracks-obs.pkl"), "rb"))
    obs, R, C, X = d["obs"], d["R"], d["C"], d["X"]
    n, f, cx, cy = d["n"], d["f"], d["cx"], d["cy"]
    nf = len(R)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)

    # ── 观测整理：只留"已三角化 + 至少 2 观测"的 track ──
    pi, ki, uv = [], [], []
    for ti, o in enumerate(obs):
        if X[ti] is None or len(o) < 2:
            continue
        for (k, u) in o:
            pi.append(ti)
            ki.append(k)
            uv.append(u)
    pi = np.array(pi); ki = np.array(ki); uv = np.array(uv, float)
    keep = np.ones(len(pi), bool)
    if len(pi) > a.maxobs:                       # 均匀抽，避免只留某一帧
        idx = np.linspace(0, len(pi) - 1, a.maxobs).astype(int)
        keep = np.zeros(len(pi), bool)
        keep[idx] = True
    pi, ki, uv = pi[keep], ki[keep], uv[keep]
    pts_used = np.unique(pi)
    remap = -np.ones(len(X), np.int64)
    remap[pts_used] = np.arange(len(pts_used))
    pidx = remap[pi]
    X0 = np.array([X[t] for t in pts_used])
    print("BA：%d 帧 / %d 点 / %d 观测" % (nf, len(pts_used), len(pi)))

    rvec0 = np.array([Rotation.from_matrix(R[k]).as_rotvec() for k in range(nf)])
    t0 = np.array(C, float)
    # 尺度规范化：远帧平移模长 = 1（只影响求解条件，最后再乘回去）
    far = int(np.argmax(np.linalg.norm(t0, axis=1)))
    tscale = np.linalg.norm(t0[far])
    if tscale < 1e-6:
        tscale = 1.0
    t0s = t0 / tscale
    X0s = X0 / tscale

    NP = len(pts_used)
    # 变量：rvec[1..]（帧 0 钉住）、t[1..]、X
    nvar = (nf - 1) * 3 + (nf - 1) * 3 + NP * 3

    def unpack(v):
        r = np.zeros((nf, 3))
        r[1:] = v[:(nf - 1) * 3].reshape(nf - 1, 3)
        t = np.zeros((nf, 3))
        t[1:] = v[(nf - 1) * 3:(nf - 1) * 6].reshape(nf - 1, 3)
        Xv = v[(nf - 1) * 6:].reshape(NP, 3)
        return r, t, Xv

    def resid(v):
        r, t, Xv = unpack(v)
        Rm = Rotation.from_rotvec(r).as_matrix()          # Xc = Rm[k]ᵀ(Xw − t[k])
        Xc = np.einsum("nij,nj->ni", np.transpose(Rm[ki], (0, 2, 1)), Xv[pidx] - t[ki])
        z = Xc[:, 2]
        zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
        pr = np.stack([f * Xc[:, 0] / zs + cx, f * Xc[:, 1] / zs + cy], 1)
        res = (pr - uv).ravel()
        # 跑到相机后面要重罚，否则优化器会翻过去
        bad = z <= 1e-3
        if bad.any():
            res = res.copy()
            res.reshape(-1, 2)[bad] += 1e4
        # 尺度规范：远帧平移模长 = 1
        g = np.linalg.norm(t[far]) - 1.0
        return np.concatenate([res, [g * 100.0]])

    v0 = np.concatenate([rvec0[1:].ravel(), t0s[1:].ravel(), X0s.ravel()])
    print("初始重投影 RMS %.2f px，尺度 %.3f" % (
        np.sqrt(np.mean(resid(v0)[:-1] ** 2)), tscale))

    # 🔴 **稀疏雅可比必须给**：变量 ~2 万、残差数万，全数值差分一次要几十分钟（实测 900 s 都出不来）。
    #    每个观测残差只依赖"那一个位姿 6 个 + 那一个点 3 个"，稀疏结构一给，一次 Jacobian ≈ 十几次求值。
    nobs = len(pi)
    rows, cols = [], []
    for q in range(nobs):
        k = ki[q]
        for rr in range(2):
            r0 = q * 2 + rr
            if k > 0:
                base = (k - 1) * 3
                rows += [r0] * 3
                cols += [base, base + 1, base + 2]                       # rvec
                b2 = (nf - 1) * 3 + (k - 1) * 3
                rows += [r0] * 3
                cols += [b2, b2 + 1, b2 + 2]                             # t
            b3 = (nf - 1) * 6 + pidx[q] * 3
            rows += [r0] * 3
            cols += [b3, b3 + 1, b3 + 2]                                 # X
    S = sp.csr_matrix((np.ones(len(rows)), (rows, cols)),
                      shape=(nobs * 2 + 1, nvar))
    print("稀疏雅可比：%d 行 / %d 列 / %d 非零" % (S.shape[0], S.shape[1], S.nnz))
    sol = least_squares(resid, v0, method="trf", jac_sparsity=S, loss=a.loss, f_scale=a.fscale,
                        verbose=2, max_nfev=40, xtol=1e-8, ftol=1e-8)
    r, t, Xv = unpack(sol.x)
    res = resid(sol.x)[:-1]
    print("BA 后重投影 RMS %.2f px（中位 %.2f）"
          % (np.sqrt(np.mean(res ** 2)), np.median(np.abs(res))))

    Rw = np.transpose(Rotation.from_rotvec(r).as_matrix(), (0, 2, 1))
    Cm = t * tscale
    Xm = Xv * tscale
    step = np.linalg.norm(np.diff(Cm, axis=0), axis=1)
    print("轨迹：每帧位移中位 %.1f mm，路径 %.2f m，首末 %.3f m，包围盒 %s"
          % (np.median(step) * 1000, step.sum(), np.linalg.norm(Cm[-1] - Cm[0]),
             np.round(np.ptp(Cm, 0), 2)))
    print("3D 点深度（相对帧 0）：中位 %.2f m" % np.median(Xm[:, 2] - Cm[0, 2]))

    out = a.out or os.path.join(rec, "poses-ba.csv")
    with open(out, "w", encoding="utf-8", newline="") as fo:
        fo.write("k,R00,R01,R02,R10,R11,R12,R20,R21,R22,tx,ty,tz\n")
        for k in range(nf):
            fo.write("%d,%s,%s\n" % (k, ",".join("%.9f" % v for v in Rw[k].reshape(-1)),
                                     ",".join("%.9f" % v for v in Cm[k])))
    print("已写 %s" % out)
    np.save(os.path.join(rec, "ba-points.npy"), Xm)
    print("已写 ba-points.npy（%d 点）" % len(Xm))
    return 0


if __name__ == "__main__":
    sys.exit(main())
