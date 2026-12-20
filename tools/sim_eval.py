#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sim_eval.py —— 模拟台架的评分：**用真值量**，不看任何渲染。

真值来自 `sim_rec.py` 写的 `truth.csv`。量三件事：

  ATE        管线给出的位姿 vs 真实位姿（平移 mm / 转角 °）—— 直接说明"位姿准不准"
  背板厚度    地图里属于背板那块点到**真平面**的 RMS（mm）—— 直接说明"面糊不糊"
  尺寸误差    地图包围盒 vs 场景真包围盒

用法：
    python tools/sim_eval.py <sim 目录> <map.bin> --poses <pose.csv>
"""
import argparse
import os
import struct

import numpy as np

BVOX = 512
BACK_Z = 0.75          # 与 sim_rec.SCENE 保持一致


def load_points(path, minw=2, sdf_gate=0.35):
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W, C = [], [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8).astype(np.float32)
            f.read(BVOX)
            cc = np.zeros((BVOX, 3), np.uint8)
            if v2:
                c565 = np.frombuffer(f.read(BVOX * 2), dtype=">u2").astype(np.int32)
                cc = np.stack([((c565 >> 11) & 0x1F) * 255 // 31,
                               ((c565 >> 5) & 0x3F) * 255 // 63,
                               (c565 & 0x1F) * 255 // 31], 1).astype(np.uint8)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (np.abs(sdf) < sdf_gate * trunc) & (w >= minw)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel, (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1))
            W.append(w[keep])
            C.append(cc[keep])
        if not P:
            return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
        return np.concatenate(P), np.concatenate(W), np.concatenate(C)


def read_poses(path):
    poses = {}
    for line in open(path, encoding="utf-8"):
        v = line.split()
        if len(v) == 17:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    return poses


def read_truth(path):
    poses = {}
    for line in open(path, encoding="utf-8"):
        v = line.split()
        if len(v) == 17:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    return poses


def ang(A, B):
    c = np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim")
    ap.add_argument("bin")
    ap.add_argument("--poses", required=True)
    ap.add_argument("--minw", type=int, default=2)
    a = ap.parse_args()

    est = read_poses(a.poses)
    tru = read_truth(os.path.join(a.sim, "truth.csv"))
    ks = sorted(set(est) & set(tru))
    if not ks:
        print("位姿对不上（truth.csv 与 pose dump 没有共同帧）")
        return
    # 🔴 **管线把第 0 帧当世界原点**（录制里那帧的位姿会被丢掉，实测 dump 出来就是单位矩阵），
    #    所以两边都要先归一化到第 0 帧相机系，否则会凭空多出一个"常量偏移"
    #    （模拟相机一开始在 (0,0.30,0) 略俯视 ⇒ 直接比会看到 303 mm / 8.66° 的假误差）。
    k0 = ks[0]
    e0i = np.linalg.inv(est[k0])
    t0i = np.linalg.inv(tru[k0])
    dt = np.array([np.linalg.norm((e0i @ est[k])[:3, 3] - (t0i @ tru[k])[:3, 3]) * 1000 for k in ks])
    dr = np.array([ang(e0i @ est[k], t0i @ tru[k]) for k in ks])
    print("── 位姿（vs 真值，%d 帧，已归一化到第 %d 帧相机系）──" % (len(ks), k0))
    print("  平移误差 中位 %5.0f mm   p90 %5.0f mm   最大 %5.0f mm" %
          (np.median(dt), np.percentile(dt, 90), dt.max()))
    print("  转角误差 中位 %5.2f °    p90 %5.2f °    最大 %5.2f °" %
          (np.median(dr), np.percentile(dr, 90), dr.max()))

    P, W, C = load_points(a.bin, a.minw)
    if len(P) == 0:
        print("地图没有点")
        return
    # 🔴🔴 **地图活在第 0 帧的相机系里，不是房间系**：`Stitch` 会丢掉首帧的 hint
    #     （`Stitch.java:363` 的 prior=identity，`:412` 的条件还带 `hasMap &&`），
    #     所以地图里那块背板是**斜的**（相机系 z = 0.7378 + 0.1375·y，倾斜 7.8°）。
    #     以前这里直接拿 map 的 z 减世界 0.75、窗口也按世界 y 筛 ⇒ 把真背板整片排掉、
    #     把上层搁板底面筛进来，凭空造出 −68 mm 的尾巴（误报 22.1 mm；改正后 6.0 mm）。
    k0 = ks[0]
    R0 = tru[k0][:3, :3]
    t0 = tru[k0][:3, 3]
    P = P @ R0.T + t0
    lo, hi = P.min(0), P.max(0)
    print("\n── 地图 ──")
    print("  点 %d  尺寸 %.2f × %.2f × %.2f m" % (len(P), hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))

    # 背板：真平面 z=BACK_Z、法向 (0,0,-1)。
    # 🔴 取样窗必须**排掉收纳箱**（它的背面在 z=0.64，离背板 11 cm）和上层搁板的底面，
    #    否则量到的是"箱背 + 背板"混杂，RMS 会被灌大一倍（踩过：-113 mm 的长尾巴就是箱背）。
    m = (np.abs(P[:, 2] - BACK_Z) < 0.08) & (np.abs(P[:, 0]) < 0.50) & \
        (P[:, 1] > 0.04) & (P[:, 1] < 0.58) & \
        ~((P[:, 0] > -0.14) & (P[:, 0] < 0.16) & (P[:, 1] < 0.32))
    if m.sum() >= 100:
        d = (P[m, 2] - BACK_Z) * 1000
        print("  背板：点 %d  RMS %5.1f mm  中位偏 %+5.0f mm  p2/p98 %+.0f/%+.0f mm"
              % (int(m.sum()), np.sqrt((d ** 2).mean()), np.median(d),
                 np.percentile(d, 2), np.percentile(d, 98)))
        thin = np.abs(d)
        print("        ±20 mm 内占 %.0f%%   ±30 mm 内占 %.0f%%"
              % ((thin < 20).mean() * 100, (thin < 30).mean() * 100))
        # 🔴 **"去掉整体偏移后的厚度"才是公平的判据**：地图的绝对尺度是由第 0 帧 p50 + targetZ
        #    钉出来的（本质是个约定），所以整体偏移可以靠 targetZ 平移；真正让形状糊掉的是**散度**。
        d0 = d - np.median(d)
        print("        【散度】去中位后 RMS %5.1f mm   p2/p98 %+.0f/%+.0f mm（跨度 %.0f）"
              % (np.sqrt((d0 ** 2).mean()), np.percentile(d0, 2), np.percentile(d0, 98),
                 np.percentile(d0, 98) - np.percentile(d0, 2)))
    else:
        print("  背板：点太少（%d），无法评" % int(m.sum()))

    # 底板：真平面 y=0（同样排掉箱子占的那块）
    m2 = (np.abs(P[:, 0]) < 0.50) & (P[:, 2] > 0.16) & (np.abs(P[:, 1]) < 0.06) & \
        ~((P[:, 0] > -0.14) & (P[:, 0] < 0.16) & (P[:, 2] < 0.66))
    if m2.sum() >= 100:
        d2 = P[m2, 1] * 1000
        print("  底板：点 %d  RMS %5.1f mm  ±20 mm 内 %3.0f%%"
              % (int(m2.sum()), np.sqrt((d2 ** 2).mean()), (np.abs(d2) < 20).mean() * 100))


if __name__ == "__main__":
    main()
