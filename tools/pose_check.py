#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pose_check.py —— 逐帧把地图投回原图，量「这一帧的位姿对不对」。

为什么不能直接用 rejudge：它拿 `1/(s0·inv)` 当实测深度，而管线里的 `s` 是 `MonoScale`
给的（受 targetZ/滤波影响），两者不是一个数 ⇒ 判据自带几十厘米的假误差。
这里改成**尺度无关**的比法：每帧算 r = z_map/z_frame 的**中位**当 α，再看 |r/α−1|，
于是"整帧深度尺度错了"不会冒充"位姿错了"，剩下的才是形状/位姿的不一致。

自检：把**只有第 0 帧**的地图拿来回投第 0 帧，中位应≈0、覆盖应≈100%；
     否则说明判据本身坏了，先修工具再调参。

用法：
    python tools/pose_check.py <录制目录> <map.bin> --poses <pose.csv> [--step 1] [--top 10]
"""
import argparse
import csv
import os
import struct
import sys

import numpy as np

BVOX = 512


def load_points(path, minw=2, sdf_gate=0.35):
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P = []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8)
            f.read(BVOX)
            if v2:
                f.read(BVOX * 2)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            k = (w >= minw) & (np.abs(sdf) <= sdf_gate * trunc)
            if k.any():
                P.append(np.stack([(bx * 8 + ix[k] + .5) * voxel, (by * 8 + iy[k] + .5) * voxel,
                                   (bz * 8 + iz[k] + .5) * voxel], 1))
    return np.concatenate(P) if P else np.zeros((0, 3))


def read_poses(path):
    poses = {}
    for line in open(path):
        v = line.split()
        if len(v) == 17:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    return poses


def project_depth(P, pose, n, f, c):
    Ti = np.linalg.inv(pose)
    Q = (Ti @ np.append(P, np.ones((len(P), 1)), 1).T).T[:, :3]
    Z = Q[:, 2]
    m = Z > 0.1
    u = np.floor(f * Q[m, 0] / Z[m] + c).astype(int)
    # 🔴 图像行号向下为正、相机 y 向上 ⇒ v = cy − f·Y/Z（管线里就是 (cy−v)/f，见 Tsdf.integrate）。
    #    写成 +f·Y/Z 会把整张图上下翻过来 —— rejudge.py 自检 275 mm / 3% 覆盖就是这一条。
    v = np.floor(-f * Q[m, 1] / Z[m] + c).astype(int)
    ok = (u >= 0) & (u < n) & (v >= 0) & (v < n)
    img = np.full((n, n), np.inf)
    zz = Z[m][ok]
    uu, vv = u[ok], v[ok]
    order = np.argsort(-zz)
    img[vv[order], uu[order]] = zz[order]          # 远的先写，近的覆盖
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("bin")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--minw", type=int, default=2)
    a = ap.parse_args()

    meta = dict(l.split("=", 1) for l in open(os.path.join(a.rec, "meta.txt")) if "=" in l)
    n = int(meta["w"])
    f = float(meta["f"])
    c = float(meta.get("cx", (n - 1) / 2))
    s0 = float(meta["s0"])
    P = load_points(a.bin, a.minw)
    poses = read_poses(a.poses)
    inv = np.fromfile(os.path.join(a.rec, "inv.f32"), dtype="<f4").reshape(-1, n, n)
    print("地图 %d 点 · 内参 f=%.1f c=%.1f · s0=%.4f" % (len(P), f, c, s0))

    rows = []
    for k in sorted(poses):
        if k % a.step:
            continue
        z = np.where(inv[k] > 1e-6, 1.0 / (s0 * np.maximum(inv[k], 1e-9)), 0.0)
        z = np.where((z > 0.2) & (z < 6), z, 0.0)
        img = project_depth(P, poses[k], n, f, c)
        both = np.isfinite(img) & (z > 0)
        cov = both.sum() / max(1, (z > 0).sum())
        if both.sum() < 300:
            rows.append((k, np.nan, np.nan, cov, np.nan, np.nan))
            continue
        r = img[both] / z[both]
        al = float(np.median(r))
        err = np.abs(r / al - 1.0) * z[both] * 1000.0
        rows.append((k, al, float(np.median(err)), cov, float(np.percentile(err, 90)),
                     float(np.std(r / al))))
    print("  k    α(尺度比)  中位差mm   p90mm   覆盖   比例标准差")
    for k, al, med, cov, p90, sd in rows:
        print("%4d   %8.3f %9.0f %7.0f  %5.0f%%   %.4f"
              % (k, al, med, p90, cov * 100, sd))
    good = [r for r in rows if not np.isnan(r[2])]
    if good:
        meds = np.array([r[2] for r in good])
        print("\n中位差：中位 %.0f mm / p90 %.0f mm / 最好 %.0f / 最差 %.0f（%d 帧）"
              % (np.median(meds), np.percentile(meds, 90), meds.min(), meds.max(), len(good)))
        worst = sorted(good, key=lambda r: -r[2])[:a.top]
        print("最差的 %d 帧：" % len(worst))
        for r in worst:
            print("   k=%-3d 中位 %.0f mm  p90 %.0f  覆盖 %.0f%%  α=%.3f"
                  % (r[0], r[2], r[4], r[3] * 100, r[1]))


if __name__ == "__main__":
    main()
