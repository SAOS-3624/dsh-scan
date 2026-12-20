#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""pnp_odom.py —— 用**图像特征点 + 已知深度**做 6DoF 里程计（替换不可信的 hint）。

为什么：整条链的卡点是"录制没有可信的 6DoF"。ARCore 在无 GMS 的华为机上装不了，
但这件事不需要 ARCore —— 有深度图和彩色图就够了：

    帧 k-1 的深度把特征点反投影成 3D（相机 k-1 系）
    帧 k 的光流/描述子给出同一批点的 2D
    solvePnPRansac 解出 R,t（**自带与深度一致的尺度**，RANSAC 抗外点）

PnP 解出的 t 与所用深度是同一个尺度，所以"深度有偏"不影响融合一致性 —— 这正是关键。
而且它**不需要 hint**：录制的 hint 旋转被夸大最多 8 倍（`image_rot.py` 实测 0→1 声称 2.70°、
实际 0.32°），平移更是不可验证（最大 1.022 m）。

用法：
    python tools/pnp_odom.py <录制> --out <新目录> [--s0 x] [--mininl 40] [--feat 800]
输出：新录制目录 + `odom.csv`（每帧 16 个数 + 内点数 + 重投影误差），并把 hint[16] 换成 PnP 位姿。
"""
import argparse
import csv
import math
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
    gray = np.fromfile(os.path.join(rec, "gray.u8"), dtype=np.uint8).reshape(-1, n, n)
    inv = np.fromfile(os.path.join(rec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    return meta, n, f, cx, cy, s0, gray, inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s0", type=float, default=0.0)
    ap.add_argument("--feat", type=int, default=800)
    ap.add_argument("--mininl", type=int, default=40)
    ap.add_argument("--ratio", type=float, default=0.75)
    a = ap.parse_args()

    import cv2
    meta, n, f, cx, cy, s0, gray, inv = load_rec(a.rec)
    if a.s0 > 0:
        s0 = a.s0
    if s0 <= 0:
        raise SystemExit("缺 s0")
    nf = gray.shape[0]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)

    orb = cv2.ORB_create(nfeatures=a.feat, fastThreshold=12)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def depth_of(k):
        d = np.zeros(n * n, np.float32)
        m = inv[k].ravel() > 1e-6
        d[m] = 1.0 / (s0 * inv[k].ravel()[m])
        return d.reshape(n, n)

    print("  k   匹配  内点  RMS(px)  平移 mm   转角°   累计平移 mm")
    T = np.eye(4)               # world←cam，帧 0 为原点
    Ts = [T.copy()]
    for k in range(1, nf):
        kp1, des1 = orb.detectAndCompute(gray[k - 1], None)
        kp2, des2 = orb.detectAndCompute(gray[k], None)
        if des1 is None or des2 is None or len(kp1) < 30 or len(kp2) < 30:
            Ts.append(Ts[-1].copy())
            print("  %-3d （特征太少）" % k)
            continue
        mm = bf.knnMatch(des1, des2, k=2)
        pairs = [m[0] for m in mm if len(m) == 2 and m[0].distance < a.ratio * m[1].distance]
        if len(pairs) < a.mininl:
            Ts.append(Ts[-1].copy())
            print("  %-3d %5d （匹配不足）" % (k, len(pairs)))
            continue
        dprev = depth_of(k - 1)
        obj, img = [], []
        for mt in pairs:
            u1, v1 = kp1[mt.queryIdx].pt
            Z = dprev[int(round(v1)) % n, int(round(u1)) % n]
            if Z < 0.08 or Z > 3.0:
                continue
            obj.append([(u1 - cx) / f * Z, (v1 - cy) / f * Z, Z])
            img.append(kp2[mt.trainIdx].pt)
        if len(obj) < a.mininl:
            Ts.append(Ts[-1].copy())
            print("  %-3d %5d （有效 3D 不足）" % (k, len(obj)))
            continue
        obj = np.array(obj, np.float64)
        img = np.array(img, np.float64)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, K, None, iterationsCount=300, reprojectionError=3.0,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < a.mininl:
            Ts.append(Ts[-1].copy())
            print("  %-3d %5d PnP 失败" % (k, len(obj)))
            continue
        # 重投影误差
        proj, _ = cv2.projectPoints(obj[inl.ravel()], rvec, tvec, K, None)
        rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img[inl.ravel()]) ** 2, 1))))
        R, _ = cv2.Rodrigues(rvec)
        tvec = tvec.ravel()
        # 🔴 OpenCV 的相机约定是 **x 右 / y 下 / z 前**，本管线是 **y 上**。
        #    3D 点必须按 OpenCV 的约定构造（上式 y 用 +(v-cy)，不是负号），解完再换回来：
        #    R_管线 = B·R_cv·B，t_管线 = B·t_cv，B = diag(1,−1,1)。
        #    不换就会得到 170°+/ 1.7 m 每帧的垃圾（解成了镜像问题）。
        B = np.diag([1.0, -1.0, 1.0])
        R = B @ R @ B
        tvec = B @ tvec
        # X_k = R·X_{k-1} + t  ⇒  R_k = R_{k-1}·Rᵀ, t_k = t_{k-1} − R_k·t
        Rk = Ts[-1][:3, :3] @ R.T
        tk = Ts[-1][:3, 3] - Rk @ tvec
        T = np.eye(4)
        T[:3, :3] = Rk
        T[:3, 3] = tk
        Ts.append(T.copy())
        dt = float(np.linalg.norm(tvec)) * 1000
        dr = math.degrees(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))))
        print("  %-3d %5d %4d  %5.2f   %6.1f  %6.2f   %8.0f"
              % (k, len(obj), len(inl), rms, dt, dr, np.linalg.norm(tk) * 1000))

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("meta.txt", "gray.u8", "imu.csv", "inv.f32", "rawinv.f32", "rgb.u16",
               "truth.csv", "truth_scale.csv"):
        p = os.path.join(a.rec, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, fn))

    rows = list(csv.reader(open(os.path.join(a.rec, "frames.csv"), encoding="utf-8")))
    head = rows[0]
    ic = head.index("hint[16]")
    oc = head.index("out[16]") if "out[16]" in head else -1
    with open(os.path.join(out, "frames.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(head) + "\n")
        for idx, row in enumerate(rows[1:]):
            if idx < len(Ts):
                s = " ".join("%.6f" % x for x in Ts[idx].reshape(-1))
                row[ic] = s
                if oc >= 0:
                    row[oc] = s
            fh.write(",".join(row) + "\n")

    with open(os.path.join(out, "odom.csv"), "w", encoding="utf-8", newline="\n") as fh:
        for idx, TT in enumerate(Ts):
            fh.write("%d " % idx + " ".join("%.6f" % x for x in TT.reshape(-1)) + "\n")
    print("\n→ %s（%d 帧，hint 已换成 PnP 位姿）  累计平移 %.2f m"
          % (out, nf, np.linalg.norm(Ts[-1][:3, 3])))


if __name__ == "__main__":
    main()
