#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""rejudge.py —— 把点云投影回原图，给重建打分（尺度无关版）。

为什么要有：包围盒/厚度都能被"点撒得开"骗过去，而**投影回原图**骗不了人。
但原来这版判据本身是坏的，两个错都在 2026-12-13 夜查出来了：

  ① **v 轴符号反了**。管线里 `vv=(cy−v)/f`（相机 y 向上、图像行号向下）⇒ 反投影必须写
     `v = cy − f·Y/Z`。旧代码写 `v = f·Y/Z + c`，等于把整张图上下翻过来 ——
     所以"单帧地图回投自己"也能被打出 275 mm 误差、覆盖 3%。

  ② **实测深度和管线深度不是一个尺度**。旧代码用 `1/(meta.s0·inv)` 当"实测"，
     而管线里的 `s` 来自 `MonoScale`（受 targetZ / 滤波影响）。两者差一个常数甚至更多，
     于是"整帧深度尺度错了"会冒充成"位姿错了"。

现在改成**尺度无关**的比法：每帧先算 r = z_map / z_frame 的**中位** α，
再看 |r/α − 1|·z，于是整帧的尺度/偏置误差被 α 吸收，剩下的才是形状与位姿的不一致。

自检（必须先过，否则后面全是盲调）：
    python tools/rejudge.py <录制> <只有头两帧的地图> --poses <pose.csv> --self
    目标：中位 ≤ 20 mm、覆盖尽可能高。实测 v14 的 map-k0001-off.bin ⇒ 14 mm。

用法：
    python tools/rejudge.py <录制目录> <map.bin> --poses <.tmp/pose-*.csv> [--k 0] [--step 4]
"""
import argparse
import csv
import os
import struct

import numpy as np

BVOX = 512


def load_bin(path, minw=2, sdf_gate=0.35):
    with open(path, "rb") as fh:
        m0 = fh.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2")
        v2 = m0.startswith(b"DSHMAP2")
        v, t, fr, nb = struct.unpack(">ffii", fh.read(16))
        P = []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", fh.read(16))
            sdf = np.frombuffer(fh.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * t
            w = np.frombuffer(fh.read(BVOX), dtype=np.uint8)
            fh.read(BVOX)
            if v2:
                fh.read(BVOX * 2)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            k = (w >= minw) & (np.abs(sdf) <= sdf_gate * t)
            if k.any():
                P.append(np.stack([(bx * 8 + ix[k] + .5) * v, (by * 8 + iy[k] + .5) * v,
                                   (bz * 8 + iz[k] + .5) * v], 1))
    return np.concatenate(P) if P else np.zeros((0, 3))


def read_pose_file(path):
    poses = {}
    for line in open(path):
        v = line.split()
        if len(v) == 17:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    return poses


def read_poses(rec):
    poses = {}
    for i, row in enumerate(csv.reader(open(rec + "/frames.csv"))):
        if i == 0:
            continue
        v = row[4].split()
        if len(v) == 16:
            poses[int(row[0])] = np.array([float(x) for x in v]).reshape(4, 4)
    return poses


def project(P, pose, n=320, f=287.5, c=159.5, zmin=0.1):
    """把点云投影到某帧；返回 (每像素最近点的深度, 命中掩码)。"""
    Ti = np.linalg.inv(pose)
    Q = (Ti @ np.append(P, np.ones((len(P), 1)), 1).T).T[:, :3]
    Z = Q[:, 2]
    m = Z > zmin
    u = np.floor(f * Q[m, 0] / Z[m] + c).astype(int)
    # 🔴 v = cy − f·Y/Z（见文件头 ①）
    v = np.floor(-f * Q[m, 1] / Z[m] + c).astype(int)
    ok = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    img = np.full((n, n), np.inf)
    zz = Z[m][ok]
    uu, vv = u[ok], v[ok]
    order = np.argsort(-zz)          # 远的先写，近的覆盖 ⇒ 得到 z-buffer
    img[vv[order], uu[order]] = zz[order]
    return img, np.isfinite(img)


def score(rec, binpath, k=0, posefile="", minw=2):
    P = load_bin(binpath, minw)
    if len(P) < 100:
        return None
    poses = read_pose_file(posefile) if posefile else read_poses(rec)
    if k not in poses:
        return None
    meta = dict(l.split("=", 1) for l in open(rec + "/meta.txt") if "=" in l)
    n = int(meta["w"])
    f = float(meta["f"])
    c = float(meta.get("cx", (n - 1) / 2))
    s0 = float(meta["s0"])
    inv = np.fromfile(rec + "/inv.f32", dtype="<f4").reshape(-1, n, n)[k]
    z = np.where(inv > 1e-6, 1.0 / (s0 * np.maximum(inv, 1e-9)), 0.0)
    z = np.where((z > 0.2) & (z < 6.0), z, 0.0)
    img, hit = project(P, poses[k], n, f, c)
    both = hit & (z > 0)
    if both.sum() < 200:
        return None
    r = img[both] / z[both]
    al = float(np.median(r))
    err = np.abs(r / al - 1.0) * z[both] * 1000.0
    return dict(n=len(P), hit=int(both.sum()),
                cov=float(both.sum() / max(1, (z > 0).sum())), alpha=al,
                med=float(np.median(err)), p90=float(np.percentile(err, 90)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("bin")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--step", type=int, default=1, help=">1 时逐帧扫一遍，给分布")
    ap.add_argument("--poses", default="", help="Refilter --posedump 产出的位姿（离线轨迹一定要给）")
    ap.add_argument("--self", action="store_true", help="自检模式：判据必须≈0，否则别调参")
    ap.add_argument("--minw", type=int, default=2)
    a = ap.parse_args()

    if a.step > 1:
        poses = read_pose_file(a.poses) if a.poses else read_poses(a.rec)
        rs = []
        for k in sorted(poses):
            if k % a.step:
                continue
            r = score(a.rec, a.bin, k, a.poses, a.minw)
            if r:
                rs.append((k, r))
        if not rs:
            print("没有可评的帧")
            raise SystemExit(1)
        med = np.array([r["med"] for _, r in rs])
        cov = np.array([r["cov"] for _, r in rs])
        al = np.array([r["alpha"] for _, r in rs])
        print("逐帧投影差（%d 帧）：中位 %.0f mm / p90 %.0f mm / 最好 %.0f / 最差 %.0f"
              % (len(rs), np.median(med), np.percentile(med, 90), med.min(), med.max()))
        print("     覆盖：中位 %.0f%%   尺度比 α：中位 %.3f 范围 [%.3f, %.3f]"
              % (np.median(cov) * 100, np.median(al), al.min(), al.max()))
        print("  判定：中位 ≤20 mm ⇒ 地图和现实对得上；>60 mm ⇒ 位姿/尺度在摆。")
        raise SystemExit(0)

    r = score(a.rec, a.bin, a.k, a.poses, a.minw)
    if r is None:
        print("点太少或命中太少，无法评分")
        raise SystemExit(1)
    print("点 %d  重合像素 %d（覆盖 %.0f%%）  α=%.3f  深度差 中位 %.0f mm / p90 %.0f mm"
          % (r["n"], r["hit"], 100 * r["cov"], r["alpha"], r["med"], r["p90"]))
    if a.self:
        ok = r["med"] <= 20
        print("自检：%s（门槛 20 mm；不过就是判据坏了，先修工具再调参）" % ("通过" if ok else "不通过"))
        raise SystemExit(0 if ok else 2)
