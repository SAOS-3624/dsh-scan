#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""plane_audit.py —— 只用数据审"3D 到底错在哪"，不看任何渲染视角。

为什么要有它：把点云按位姿投影回原图**永远看着对** —— 因为每个点的方向 (x/z, y/z)
和投影用的是**同一个 z**，误差被自己抵消了。所以"相机视角看着对"是零信息量的证据。
要看 3D 对不对，必须找一个**穿过 z 的外部约束**。

这里用两个：

  A. **单帧自身**：深度反投影成点云，RANSAC 拟合最大平面（现场背后就是一面墙 + 一块
     搁板，平面很多）。看三件事：
       · 内点率 / RMS —— 这一帧的深度到底有没有"平坦结构"；
       · 平面法向与相机视线 (0,0,1) 的夹角 —— 相机是正对着墙的，法向应该≈0°，
         如果单帧就斜出 20°，那是**深度本身有系统性形变**，跟位姿一点关系没有；
       · 平面到相机距离 —— 和实物对照（格子背面大约 0.4~0.7 m）。

  B. **多帧之间**：同一面墙，用各帧**自己的**深度拟合、再用管线位姿搬到世界系，
     这些平面必须重合。量它的两点：
       · 法向夹角散布 —— 就是**旋转误差**（与 ICP 自己报的残差无关！）；
       · 平面到原点距离的散布 —— 就是**平移/尺度误差**。
     这一条能直接回答"3D 错是深度错还是位姿错"。

用法：
    python tools/plane_audit.py <录制目录> --poses <.tmp/pose-*.csv> [--frames 0,10,20] [--step 6]
"""
import argparse
import os

import numpy as np

F_DEFAULT = 287.5


def load_meta(rec):
    m = dict(l.split("=", 1) for l in open(os.path.join(rec, "meta.txt"), encoding="utf-8") if "=" in l)
    return int(m["w"]), float(m["f"]), float(m.get("cx", (int(m["w"]) - 1) / 2)), float(m["s0"])


def load_depth(rec, k, n, s0, zlim=(0.12, 3.0)):
    inv = np.fromfile(os.path.join(rec, "inv.f32"), dtype="<f4").reshape(-1, n, n)[k]
    z = np.where(inv > 1e-6, 1.0 / (s0 * np.maximum(inv, 1e-9)), 0.0)
    z = np.where((z > zlim[0]) & (z < zlim[1]), z, 0.0)
    return z


def backproject(z, f, c, step=2):
    n = z.shape[0]
    v, u = np.mgrid[0:n:step, 0:n:step]
    zz = z[::step, ::step].astype(np.float64)
    m = zz > 0
    x = (u[m] - c) / f * zz[m]
    y = -(v[m] - c) / f * zz[m]
    return np.stack([x, y, zz[m]], 1), int(m.sum())


def ransac_plane(P, thr=0.015, iters=500, seed=0):
    rng = np.random.RandomState(seed)
    best = (-1, None)
    m = len(P)
    if m < 50:
        return 0, None
    for _ in range(iters):
        i = rng.randint(0, m, 3)
        a, b, cc = P[i]
        nv = np.cross(b - a, cc - a)
        ln = np.linalg.norm(nv)
        if ln < 1e-9:
            continue
        nv = nv / ln
        cnt = int((np.abs((P - a) @ nv) < thr).sum())
        if cnt > best[0]:
            best = (cnt, nv)
    if best[1] is None:
        return 0, None
    # 用内点重拟合
    nv = best[1]
    for _ in range(3):
        d = (P @ nv)
        inl = np.abs(d - np.median(d)) < thr
        if inl.sum() < 10:
            break
        q = P[inl] - P[inl].mean(0)
        _, _, vt = np.linalg.svd(q, full_matrices=False)
        nv = vt[2]
        # 统一朝向：法向指回相机
        if nv[2] > 0:
            nv = -nv
    d = P @ nv
    inl = np.abs(d - np.median(d)) < thr
    off = float(np.median(d))
    rms = float(np.sqrt((((d - off) ** 2)[inl]).mean()) * 1000)
    return int(inl.sum()), dict(n=nv, off=-off, rms=rms, rate=float(inl.sum()) / m)


def angle_to(nv, ref=(0, 0, 1)):
    nv = nv / np.linalg.norm(nv)
    ref = np.array(ref, float)
    c = abs(float(np.dot(nv, ref)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def read_poses(path):
    poses = {}
    for line in open(path, encoding="utf-8"):
        v = line.split()
        if len(v) == 17:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--poses", default="")
    ap.add_argument("--frames", default="")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.015)
    a = ap.parse_args()

    n, f, c, s0 = load_meta(a.rec)
    nf = len(np.fromfile(os.path.join(a.rec, "inv.f32"), dtype="<f4")) // (n * n)
    ks = [int(x) for x in a.frames.split(",") if x.strip()] if a.frames else list(range(0, nf, a.step))
    poses = read_poses(a.poses) if a.poses else {}
    print("录制 %d 帧 · n=%d f=%.1f c=%.1f s0=%.4f · 平面门限 %d mm\n" % (nf, n, f, c, s0, a.thr * 1000))

    print("── A. 单帧自己：深度有没有平坦结构、平面斜不斜 ──")
    print("  k   有效%  深度p2/p50/p98         最大平面 内点%  RMSmm  法向              法向↔视线°")
    rows = []
    for k in ks:
        z = load_depth(a.rec, k, n, s0)
        P, m = backproject(z, f, c)
        cnt, pl = ransac_plane(P, a.thr)
        zok = z[z > 0]
        if pl is None:
            print("  %-3d %4.0f%%  ———" % (k, 100.0 * m / (n * n / 4)))
            continue
        ang = angle_to(pl["n"])
        rows.append((k, pl, ang))
        print("  %-3d %4.0f%%  %.2f/%.2f/%.2f m      %5d %4.0f%% %6.1f  (%+5.2f,%+5.2f,%+5.2f) %8.1f"
              % (k, 100.0 * len(zok) / (n * n),
                 np.percentile(zok, 2), np.median(zok), np.percentile(zok, 98),
                 cnt, 100 * pl["rate"], pl["rms"], pl["n"][0], pl["n"][1], pl["n"][2], ang))

    angs = [r[2] for r in rows]
    print("\n  单帧平面与视线夹角：中位 %.1f° / 最差 %.1f°（相机正对格子，理想≈0°）" % (np.median(angs), max(angs)))
    print("  单帧平面 RMS：中位 %.1f mm（同一帧内部的一致性）" % np.median([r[1]["rms"] for r in rows]))

    if not poses:
        print("\n（没给 --poses，跳过 B 段：多帧平面重合检查）")
        return

    print("\n── B. 同一面墙在不同帧里，用**管线位姿**搬到世界系后是否重合 ──")
    print("  k   平面距离(世界系)  法向(世界系)                 与首帧法向夹角°  与首帧平面距离差mm")
    W = []
    for k, pl, ang in rows:
        if k not in poses:
            continue
        R = poses[k][:3, :3]
        t = poses[k][:3, 3]
        nw = R @ pl["n"]                      # 平面在世界系里的法向
        # 平面上一点：off*n（相机系），搬到世界系
        p_c = pl["off"] * pl["n"]
        p_w = R @ p_c + t
        dw = float(np.dot(nw, p_w))           # 世界系里 n·X = d
        W.append((k, nw, dw))
        print("  %-3d %10.3f m        (%+5.2f,%+5.2f,%+5.2f)          —                —" % (k, dw, nw[0], nw[1], nw[2]))

    if len(W) >= 2:
        n0, d0 = W[0][1], W[0][2]
        angs2, dds = [], []
        for k, nw, dw in W[1:]:
            angs2.append(angle_to(nw, n0))
            dds.append(abs(dw - d0) * 1000)
        print("\n  与首帧相比：法向夹角 中位 %.1f° / 最大 %.1f°" % (np.median(angs2), max(angs2)))
        print("              平面距离差 中位 %.0f mm / 最大 %.0f mm" % (np.median(dds), max(dds)))
        print("\n  判读：法向夹角大 ⇒ 旋转有漂；距离差大 ⇒ 平移/尺度有漂。")
        print("        同一面物理墙，两个数都该≈0。")


if __name__ == "__main__":
    main()
