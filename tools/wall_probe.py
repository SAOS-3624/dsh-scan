#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""wall_probe.py —— 用**第 0 帧那面墙**当尺子，逐帧验位姿，并把"尺度错"和"位姿错"分开。

为什么不用 rejudge 的现成结论：rejudge 把**整张地图**投回原图，而地图本身就是被污染的那团，
拿污染的东西当参考，永远说不清。这里只用第 0 帧里**一块拟合出来的平面**（背后那面墙）
当探针 —— 它是一块已知的、干净的、刚性的面。

对第 k 帧：
   把墙上的点按管线位姿搬到第 k 帧相机系 → 投影 → 记下"墙在这个像素应该有多远" z_wall
   再读第 k 帧自己测出来的深度 z_k
   α_k = median(z_wall / z_k)      ← 整帧的**尺度/偏置**误差（一个数）
   err_k = |z_wall/α_k − z_k|      ← 扣掉尺度之后剩下的，才是**位姿**误差

判读：
  · α_k 摆得厉害 ⇒ 逐帧深度尺度不一致（网络/标定），跟位姿无关；
  · 扣掉 α 之后误差还大 ⇒ 位姿（旋转/平移）错了。
两个都大就两样都有。

用法：
    python tools/wall_probe.py <录制目录> --poses <.tmp/pose-*.csv> [--step 2] [--k0 0]
"""
import argparse
import os

import numpy as np

from plane_audit import load_meta, load_depth, backproject, read_poses, angle_to


def fit_wall(P):
    """在第 0 帧点云里找"背面墙"：法向最接近 −z、且内点够多的那块平面。

    为什么不能直接取"最大平面"：这个场景里最大的平面多半是**搁板顶面**（法向朝上 +y），
    拿它当墙会把"同一平面"的比较全搞错（审计里看到的 68° 就是这么来的）。
    """
    rng = np.random.RandomState(7)
    m = len(P)
    cand = []
    for _ in range(900):
        i = rng.randint(0, m, 3)
        a, b, c = P[i]
        nv = np.cross(b - a, c - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv /= ln
        if nv[2] > 0:
            nv = -nv                      # 统一成"朝相机"为 −z
        if nv[2] > -0.75:                 # 只要大致正对相机的面
            continue
        d = P @ nv
        off = np.median(d)
        cnt = int((np.abs(d - off) < 0.02).sum())
        if cnt > 200:
            cand.append((cnt, nv, off))
    if not cand:
        return None
    cand.sort(key=lambda t: -t[0])
    cnt, nv, off = cand[0]
    # 内点重拟合
    for _ in range(4):
        d = P @ nv
        inl = np.abs(d - np.median(d)) < 0.02
        q = P[inl] - P[inl].mean(0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        nv = vt[2]
        if nv[2] > 0:
            nv = -nv
    d = P @ nv
    off = float(np.median(d))
    inl = np.abs(d - off) < 0.02
    return dict(n=nv, off=off, inl=inl, cnt=int(inl.sum()),
                rms=float(np.sqrt((((d - off) ** 2)[inl]).mean()) * 1000))


def project_depth(P, pose, n, f, c):
    Ti = np.linalg.inv(pose)
    Q = (Ti @ np.append(P, np.ones((len(P), 1)), 1).T).T[:, :3]
    Z = Q[:, 2]
    m = Z > 0.1
    u = np.floor(f * Q[m, 0] / Z[m] + c).astype(int)
    v = np.floor(-f * Q[m, 1] / Z[m] + c).astype(int)
    ok = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    img = np.full((n, n), np.nan)
    zz = Z[m][ok]
    uu, vv = u[ok], v[ok]
    o = np.argsort(-zz)
    img[vv[o], uu[o]] = zz[o]
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--probe", type=int, default=2500, help="探针点数上限")
    a = ap.parse_args()

    n, f, c, s0 = load_meta(a.rec)
    nf = len(np.fromfile(os.path.join(a.rec, "inv.f32"), dtype="<f4")) // (n * n)
    poses = read_poses(a.poses)

    z0 = load_depth(a.rec, a.k0, n, s0)
    P0, m0 = backproject(z0, f, c, step=1)
    wall = fit_wall(P0)
    if wall is None:
        print("第 %d 帧里没找到" % a.k0)
        return
    print("探针墙（第 %d 帧）：法向 (%+.3f,%+.3f,%+.3f) 距相机 %.3f m · 内点 %d · RMS %.1f mm · 与视线 %.1f°"
          % (a.k0, wall["n"][0], wall["n"][1], wall["n"][2], -wall["off"], wall["cnt"],
             wall["rms"], angle_to(wall["n"])))
    idx = np.where(wall["inl"])[0]
    if len(idx) > a.probe:
        idx = np.random.RandomState(1).choice(idx, a.probe, replace=False)
    Wp = P0[idx]
    print("探针点 %d 个\n" % len(Wp))

    print("  k   覆盖%  α(=墙深度/该帧深度)  扣尺度后中位mm  p90mm   直接中位mm")
    rows = []
    for k in range(a.k0, nf, a.step):
        if k not in poses:
            continue
        img = project_depth(Wp, poses[k], n, f, c)
        zk = load_depth(a.rec, k, n, s0)
        both = np.isfinite(img) & (zk > 0)
        if both.sum() < 150:
            print("  %-3d %4.0f%%  （重叠太少，跳过）" % (k, 100.0 * both.sum() / max(1, (zk > 0).sum())))
            continue
        r = img[both] / zk[both]
        al = float(np.median(r))
        e = np.abs(r / al - 1.0) * zk[both] * 1000.0
        raw = np.abs(img[both] - zk[both]) * 1000.0
        rows.append((k, al, np.median(e), np.percentile(e, 90)))
        print("  %-3d %4.0f%%   %8.3f          %6.0f       %5.0f      %6.0f"
              % (k, 100.0 * both.sum() / max(1, (zk > 0).sum()), al,
                 np.median(e), np.percentile(e, 90), np.median(raw)))

    if rows:
        al = np.array([r[1] for r in rows])
        e = np.array([r[2] for r in rows])
        print("\nα：中位 %.3f  范围 [%.3f, %.3f]   （1.0 = 这一帧的尺度是对的）" % (np.median(al), al.min(), al.max()))
        print("扣掉尺度后的位姿误差：中位 %.0f mm / p90 %.0f mm" % (np.median(e), np.percentile(e, 90)))
        print("\n判读：α 摆 ⇒ 深度尺度不一致；扣尺度后还大 ⇒ 位姿错。")


if __name__ == "__main__":
    main()
