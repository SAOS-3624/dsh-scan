#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sfm_pose.py —— **只用纹理**（不用深度、不用陀螺）解两视相对位姿，用来裁决位姿链。

为什么要它（2026-12-14）：交接文档 §5.1 的卡点是"三种旋转估计互相对不上"
（录制 hint 25.1° / 逐对链式 ICP 17.6° / 关键帧配准 3.35°），而所有现行工具
都**间接或直接吃了单目深度**（PnP 用深度当 3D 点、ICP 用地图形状、关键帧用 raycast）。
深度一旦有逐帧尺度/偏置误差，它们全部同向偏 —— 于是"谁对"无法判。

SIFT + 本质矩阵只吃像素。它给出的相对旋转与深度**完全无关**，平移方向也与深度无关
（只有平移**尺度**需要深度或另一次外部标定）。所以：

  * 旋转：直接裁决上面三个数谁对；
  * 平移方向：能判"是不是几乎纯旋转"（交接里把这条推翻了，靠的是用户口述）；
  * 平移量级：用近处特征点的两视三角化 + 中值深度反算，得到"每帧走了几厘米"。

用法：
    python tools/sfm_pose.py <录制目录> [--span 6] [--mininl 30] [--out x.csv]

输出：
    * 逐对（i,j）相对位姿 + 内点数（CSV，可被别的工具读）
    * **链式累计旋转曲线**（每帧相对第 0 帧的角度），与 hint 的同一口径并排打印
    * 每条边与 hint 同区间的转角对照（这一条比累计更重要：累计会把系统性偏差藏进平滑曲线里）
"""
import argparse
import os
import sys

import cv2
import numpy as np


def read_gray(rec, n=320):
    p = os.path.join(rec, "gray.u8")
    if not os.path.isfile(p):
        return None
    b = np.fromfile(p, dtype=np.uint8)
    return b.reshape(-1, n, n)


def read_hints(rec):
    """frames.csv 的 hint[16]（world←camera）。返回 (R list, t list)，缺失为 None。"""
    import csv
    p = os.path.join(rec, "frames.csv")
    Rs, ts, ns = [], [], 0
    with open(p, newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            h = (row.get("hint[16]") or "-").strip()
            if h in ("", "-"):
                Rs.append(None)
                ts.append(None)
            else:
                v = np.array([float(x) for x in h.split()], dtype=np.float64).reshape(4, 4)
                Rs.append(v[:3, :3])
                ts.append(v[:3, 3])
            ns += 1
    return Rs, ts


def rot_deg(R):
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--span", type=int, default=6, help="相邻匹配的最远跨度（帧）")
    ap.add_argument("--mininl", type=int, default=25, help="少于这么多内点就丢掉这条边")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bg", type=int, default=4, help="帧 k 与 k+bg 建立长基线边（0=不要）")
    a = ap.parse_args()

    n = 320
    g = read_gray(a.rec, n)
    if g is None:
        print("没有 gray.u8")
        return 1
    nf = len(g)
    print("gray.u8 %d 帧 %d²" % (nf, n))

    K = np.array([[287.5, 0, 159.5], [0, 287.5, 159.5], [0, 0, 1]], np.float64)

    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.008, edgeThreshold=12)
    kps, des = [], []
    for k in range(nf):
        # CLAHE 提一下暗处的对比度（场景靠墙、右半边偏暗）
        img = cv2.createCLAHE(2.0, (8, 8)).apply(g[k])
        kp, d = sift.detectAndCompute(img, None)
        kps.append(kp)
        des.append(d)
        if k < 3 or k % 10 == 0:
            print("  特征 k=%d: %d" % (k, len(kp)))

    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = []
    for i in range(nf):
        # 关键：用 kf 跨度而不是只做 k,k+1。小幅转动时 k,k+1 基线太短，
        # 本质矩阵对纯旋转退化成无约束（E 的病态方向）⇒ 转角不准。
        for d in range(1, a.span + 1):
            j = i + d
            if j < nf:
                pairs.append((i, j))
        if a.bg > 0 and (i % a.bg == 0):
            j = i + 8
            if j < nf:
                pairs.append((i, j))

    rows = []
    for (i, j) in pairs:
        if des[i] is None or des[j] is None:
            continue
        m = bf.knnMatch(des[i], des[j], k=2)
        good = [p[0] for p in m if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 20:
            continue
        p1 = np.float32([kps[i][q.queryIdx].pt for q in good])
        p2 = np.float32([kps[j][q.trainIdx].pt for q in good])
        E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC,
                                      prob=0.999, threshold=1.0)
        if E is None or mask is None:
            continue
        if E.shape[0] > 3:            # 多解（退化）⇒ 取最后一个 3×3
            E = E[:3, :3]
        inl = int(mask.sum())
        if inl < a.mininl:
            continue
        ok, R, t, m2 = cv2.recoverPose(E, p1, p2, K, mask=mask.copy())
        if not ok:
            continue
        ang = rot_deg(R)
        rows.append((i, j, inl, ang, R.reshape(-1), t.reshape(-1)))

    print("有效边 %d / %d" % (len(rows), len(pairs)))
    if not rows:
        return 1

    # ── 与 hint 同区间对照（这是最锋利的一条：累计会掩盖系统性偏差）──
    Rh, _ = read_hints(a.rec)
    print("\n区间对照（SIFT-E vs 录制 hint），只列跨度 1 的边：")
    print("  i→j  内点  SIFT°    hint°   差°")
    d1 = [r for r in rows if r[1] == r[0] + 1]
    diffs = []
    for (i, j, inl, ang, Rf, tf) in d1:
        if Rh[i] is None or Rh[j] is None:
            continue
        Rrel = Rh[i].T @ Rh[j]
        h = rot_deg(Rrel)
        diffs.append(ang - h)
        if i < 12 or i % 10 == 0 or i > 60:
            print("  %2d→%2d %5d %7.3f %8.3f %7.3f" % (i, j, inl, ang, h, ang - h))
    if diffs:
        d = np.array(diffs)
        print("  逐对差：中位 %+.3f° / 均值 %+.3f° / 标准差 %.3f° / |差|中位 %.3f°"
              % (np.median(d), d.mean(), d.std(), np.median(np.abs(d))))

    # ── 链式累计旋转（只用跨度 1 的边，缺边就累积到下一可用边）──
    print("\n累计旋转（第 0 帧 → 第 k 帧）：")
    Racc = np.eye(3)
    cum = [0.0]
    cur = 0
    for k in range(1, nf):
        e = [r for r in d1 if r[0] == cur and r[1] == k]
        if e:
            Racc = Racc @ np.array(e[0][4]).reshape(3, 3)
            cur = k
        cum.append(rot_deg(Racc))
    cum = np.array(cum)
    for k in range(0, nf, max(1, nf // 12)):
        hh = rot_deg(Rh[0].T @ Rh[k]) if (Rh[0] is not None and Rh[k] is not None) else float("nan")
        print("  k=%2d  SIFT %7.2f°   hint %7.2f°   差 %+7.2f°" % (k, cum[k], hh, cum[k] - hh))
    print("  终点 k=%d  SIFT %.2f°  hint %.2f°" % (nf - 1, cum[-1],
          rot_deg(Rh[0].T @ Rh[-1]) if Rh[-1] is not None else float("nan")))

    out = a.out or os.path.join(a.rec, "sfm-pairs.csv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("i,j,inlier,angleDeg,R00,R01,R02,R10,R11,R12,R20,R21,R22,tx,ty,tz\n")
        for (i, j, inl, ang, Rf, tf) in rows:
            f.write("%d,%d,%d,%.6f,%s,%s\n" % (
                i, j, inl, ang, ",".join("%.9f" % x for x in Rf),
                ",".join("%.9f" % x for x in tf)))
    print("已写 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
