#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sfm_ba.py —— 只用 RGB 求这条录制的真实相机轨迹（SIFT + 本质矩阵 + 旋转平均 + 线性平移）。

为什么要它（2026-12-14）：整条管线卡在"位姿链"，而所有现行位姿来源都直接或间接吃了
单目深度（ICP 吃地图形状、PnP 吃有偏深度的 3D 点、关键帧吃 raycast、`hint` 吃手机自己
累积的 ICP 旋转）。深度一旦有逐帧尺度/偏置误差，它们**同向偏**，于是"谁对"根本判不了。

纹理不吃深度。`tools/sfm_pose.py` 已用 SIFT+本质矩阵证明：逐对转角与陀螺原始积分差 11%，
而录制 `hint` 是陀螺的 **1.59 倍**（末段真实 0.4°/帧、hint 报 3.1°/帧）。本工具把它做成
完整轨迹，而且**不用增量 PnP**（那条路在"近纯旋转"的初始化对上一路放大，
实测轨迹跑到 27 km），改用标准三步：

  1. **逐边**：所有 (i,j)（跨度 ≤ span）用本质矩阵解 R_ij / t_ij（方向）；
  2. **旋转平均**：min Σ_ij ||log(R_jᵀ·R_i·R_ij)||²，数值雅可比（74×3 维，很快）；
  3. **平移线性解**：已知 R_i 与方向 t_ij ⇒ `[R_i·t_ij]_× (C_j − C_i) = 0`，
     齐次最小二乘 + 固定 C_0 = 0，一次 SVD 出全部相机中心（差一个全局尺度）。
  4. 三角化 + **按重投影逐轮淘汰坏观测**（这条同时是自检：轨迹对，重投影就该 ~1 px）。
  5. 全局尺度用单目深度的中位比值定（SfM 只有这一个自由度）。

约定：位姿是 world←camera，`Xw = Rw·Xc + tw`，于是 **tw 就是相机中心 C**（米）。

用法：
    python tools/sfm_ba.py <录制目录> [--span 8] [--no-scale] [--out x.csv]
输出：
    <录制>/poses-sfm.csv   —— k, Rw(9), tw(3)，可直接喂 `FuseOnly --poses`
    <录制>/sfm-points.npy  —— 三角化点云（米，世界系）
    <录制>/sfm-tracks.pkl  —— {"X":[N,3], "rgb":[N,3]}
"""
import argparse
import csv
import math
import os
import pickle
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


# ────────────────────────────── IO ──────────────────────────────
def read_gray(rec, n=320):
    return np.fromfile(os.path.join(rec, "gray.u8"), dtype=np.uint8).reshape(-1, n, n)


def read_inv(rec, n=320):
    p = os.path.join(rec, "inv.f32")
    if os.path.isfile(p):
        a = np.fromfile(p, dtype="<f4")
    else:
        a = np.fromfile(os.path.join(rec, "inv.u16"), dtype="<u2").astype(np.float32) / 20000.0
    return a.reshape(-1, n, n)


def read_rgb(rec, n=320):
    p = os.path.join(rec, "rgb.u16")
    if not os.path.isfile(p):
        return None
    v = np.fromfile(p, dtype="<u2").reshape(-1, n, n).astype(np.uint32)
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    return np.stack([b, g, r], -1).astype(np.uint8)      # BGR


def meta(rec, key, default=None):
    try:
        for ln in open(os.path.join(rec, "meta.txt"), encoding="utf-8", errors="ignore"):
            eq = ln.find("=")
            if eq > 0 and ln[:eq].strip() == key:
                return ln[eq + 1:].strip()
    except OSError:
        pass
    return default


# ────────────────────────────── 特征/匹配 ──────────────────────────────
def features(rec, gray, cache):
    if os.path.isfile(cache):
        z = np.load(cache, allow_pickle=True)
        print("  特征：缓存 %s（%d 帧）" % (os.path.basename(cache), len(z["pp"])))
        return list(z["pp"]), list(z["des"])
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.006, edgeThreshold=12)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kps, des = [], []
    for k in range(len(gray)):
        kp, d = sift.detectAndCompute(clahe.apply(gray[k]), None)
        kps.append(np.float32([p.pt for p in kp]) if kp else np.zeros((0, 2), np.float32))
        des.append(d if d is not None else np.zeros((0, 128), np.float32))
    np.savez_compressed(cache, pp=np.array(kps, dtype=object), des=np.array(des, dtype=object))
    print("  特征：%d 帧，中位 %d 点，已缓存" % (len(kps), int(np.median([len(p) for p in kps]))))
    return kps, des


def match_pairs(kps, des, span, ratio=0.78):
    bf = cv2.BFMatcher(cv2.NORM_L2)
    out = {}
    nf = len(kps)
    for i in range(nf):
        for j in range(i + 1, min(nf, i + span + 1)):
            if len(des[i]) < 10 or len(des[j]) < 10:
                continue
            ab = {}
            for p in bf.knnMatch(des[i], des[j], k=2):
                if len(p) == 2 and p[0].distance < ratio * p[1].distance:
                    ab[p[0].queryIdx] = p[0].trainIdx
            if len(ab) < 12:
                continue
            ba = {}
            for p in bf.knnMatch(des[j], des[i], k=2):
                if len(p) == 2 and p[0].distance < ratio * p[1].distance:
                    ba[p[0].queryIdx] = p[0].trainIdx
            good = sorted((x, y) for x, y in ab.items() if ba.get(y) == x)
            if len(good) >= 12:
                out[(i, j)] = (np.array([g[0] for g in good], np.int32),
                               np.array([g[1] for g in good], np.int32))
    print("  匹配：%d 对有效边（跨度 ≤%d）" % (len(out), span))
    return out


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_tracks(pairs):
    uf = UF()
    for (i, j), (a, b) in pairs.items():
        for x, y in zip(a, b):
            uf.union((i, int(x)), (j, int(y)))
    groups = {}
    for key in list(uf.p.keys()):
        groups.setdefault(uf.find(key), []).append(key)
    tracks = []
    for g in groups.values():
        fs = [p[0] for p in g]
        if len(set(fs)) != len(fs) or len(g) < 2:
            continue
        tracks.append(sorted(g))
    print("  tracks：%d 条（≥3 观测 %d 条）"
          % (len(tracks), sum(1 for t in tracks if len(t) >= 3)))
    return tracks


# ────────────────────────────── 几何 ──────────────────────────────
def rot_ang(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


def proj_matrix(Rw, C, K):
    """world←camera (Rw, C) ⇒ 投影矩阵 P = K·[Rwᵀ | −Rwᵀ·C]。"""
    Rc = Rw.T
    return K @ np.hstack([Rc, (-Rc @ C).reshape(3, 1)])


def reproj(P, X, uv):
    x = (P @ np.hstack([X, np.ones((len(X), 1))]).T).T
    z = x[:, 2]
    out = np.full(len(X), 1e6)
    ok = z > 1e-9
    out[ok] = np.linalg.norm(x[ok, :2] / z[ok, None] - uv[ok], axis=1)
    return out


def edge_relpose(kps, pairs, K, mininl=25):
    """每条边用本质矩阵解 (R_ij, t_ij)：X_j = R_ij·X_i + t_ij。"""
    edges = {}
    for (i, j), (ai, aj) in pairs.items():
        p1, p2 = kps[i][ai], kps[j][aj]
        E, mask = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.9995, 0.8)
        if E is None or mask is None:
            continue
        if E.shape[0] > 3:
            E = E[:3, :3]
        inl = int(mask.sum())
        if inl < mininl:
            continue
        ok, R, t, _ = cv2.recoverPose(E, p1, p2, K, mask=mask.copy())
        if not ok:
            continue
        edges[(i, j)] = (R, np.asarray(t).ravel(), inl)
    print("  逐边相对位姿：%d / %d 条可用" % (len(edges), len(pairs)))
    return edges


def rotation_average(nf, edges, R_init):
    keys = list(edges.keys())
    Rij = np.stack([edges[k][0] for k in keys])
    ii = np.array([k[0] for k in keys])
    jj = np.array([k[1] for k in keys])
    w = np.array([min(edges[k][2], 400) / 400.0 for k in keys])

    def resid(wv):
        R = Rotation.from_rotvec(wv.reshape(nf, 3)).as_matrix()
        r = np.einsum("nab,nbc,ncd->nad", R[jj].transpose(0, 2, 1), R[ii], Rij)
        lv = Rotation.from_matrix(r).as_rotvec()
        return (lv * w[:, None]).ravel()

    x0 = Rotation.from_matrix(np.stack(R_init)).as_rotvec().ravel()
    sol = least_squares(resid, x0, method="lm", xtol=1e-11, ftol=1e-11, max_nfev=300)
    R = Rotation.from_rotvec(sol.x.reshape(nf, 3)).as_matrix()
    # 规范固定：R_0 = I（不然整体还有个共同的偏移）
    R0 = R[0].copy()
    R = np.stack([R0.T @ R[k] for k in range(nf)])
    return list(R), float(np.sqrt(np.mean(sol.fun ** 2)) * 180 / math.pi)


def depth_translations(kps, pairs, edges, R, inv, s0, n, f, cx, cy, rounds=4):
    """已知旋转 R 与单目深度 ⇒ **每条边的公制平移**（线性、逐点加权、IRLS）。

    原理：对应点满足 `Z2·m̃2 = Z1·R·m̃1 + t`（`m̃` 是归一化像点齐次坐标）。
    两边左乘 `[m̃2]×` 把 Z2 消掉：

        [m̃2]× · t = −Z1 · [m̃2]× · R · m̃1

    对 t 是**线性**的（每点 3 个方程，秩 2）。Z1 取单目深度（`1/(s0·inv)`）⇒
    t 直接是**米**，不用再定全局尺度。这比本质矩阵的 t 稳得多：E 的 t 只在"真有平移"
    时才有意义，短基线上是任意的（实测一半边方向对不上，路径解成 25 m）。

    IRLS 的作用：单目深度在边缘/无纹理处会错得离谱，那几点的方程会主导最小二乘。
    """
    out = {}
    keys = list(edges.keys())
    for (i, j), (_, _, inl) in edges.items():
        if (i, j) not in pairs:
            continue
        ai, aj = pairs[(i, j)]
        # 🔴 **相对旋转的方向**（2026-12-14 修）：`X_j = Rij·X_i + t`
        #   X_i = Rw_iᵀ(Xw − C_i)、X_j = Rw_jᵀ(Xw − C_j)
        #   ⇒ X_j = **Rw_jᵀ·Rw_i**·X_i + Rw_jᵀ(C_i − C_j)
        #   ⇒ Rij = R[w_j]ᵀ·R[w_i]，**不是** R[i]ᵀ·R[j]（那是它的转置/逆）。
        #   写反的后果：每条边的平移都多转一个 2·ΔR（跨度 8 帧就 16°），
        #   逐条边误差不大、但位姿图会解出一条自洽的**错轨迹** ——
        #   表现就是"点云重投影只有 0.36 px、却怎么融都是一团雾"。
        Rij = R[j].T @ R[i]
        x1 = kps[i][ai]
        x2 = kps[j][aj]
        xi = np.stack([(x1[:, 0] - cx) / f, (x1[:, 1] - cy) / f, np.ones(len(x1))], 1)
        xj = np.stack([(x2[:, 0] - cx) / f, (x2[:, 1] - cy) / f, np.ones(len(x2))], 1)
        # 深度（用这一帧的 inv，双线性不要，直接取整）
        u = np.clip(np.round(x1[:, 0]).astype(int), 0, n - 1)
        v = np.clip(np.round(x1[:, 1]).astype(int), 0, n - 1)
        Z = 1.0 / np.maximum(1e-6, s0 * inv[i, v, u])
        good = (Z > 0.1) & (Z < 3.0) & np.isfinite(Z)
        if good.sum() < 8:
            continue
        xi, xj, Z = xi[good], xj[good], Z[good]
        Rm = xi @ Rij.T                            # R·m̃1
        # [m̃2]× 的三行
        A = np.zeros((len(xj), 3, 3))
        A[:, 0, 1] = -xj[:, 2]
        A[:, 0, 2] = xj[:, 1]
        A[:, 1, 0] = xj[:, 2]
        A[:, 1, 2] = -xj[:, 0]
        A[:, 2, 0] = -xj[:, 1]
        A[:, 2, 1] = xj[:, 0]
        b = -Z[:, None] * np.einsum("nij,nj->ni", A, Rm)
        w = np.ones(len(Z))
        t = None
        for _ in range(rounds):
            Aw = (A * w[:, None, None]).reshape(-1, 3)
            bw = (b * w[:, None]).reshape(-1)
            t, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
            res = np.linalg.norm(np.einsum("nij,j->ni", A, t) - b, axis=1)
            s = max(np.median(res), 1e-4)
            w = 1.0 / (1.0 + (res / (2.0 * s)) ** 2)
        res = np.linalg.norm(np.einsum("nij,j->ni", A, t) - b, axis=1)
        out[(i, j)] = (t, float(np.median(res)), int(good.sum()))
    med = np.median([v[1] for v in out.values()]) if out else float("nan")
    print("  深度平移：%d 条边，残差中位 %.4f（越小越可信）" % (len(out), med))
    return out


def pose_graph(nf, R, trans, rounds=5):
    """线性位姿图：C_j − C_i = −Rw_j·t_ij（**米**），IRLS 剔离群边，C_0 = 0。

    `C_j − C_i = −Rw_i·R_ijᵀ·t_ij`，而 `Rw_j = Rw_i·R_ijᵀ` ⇒ 直接写 `−Rw_j·t_ij`。
    """
    keys = list(trans.keys())
    ii = np.array([k[0] for k in keys])
    jj = np.array([k[1] for k in keys])
    D = np.stack([-(R[k[1]] @ trans[k][0]) for k in keys])
    # 每条边的先验权重：内点越多越可信
    base = np.array([min(trans[k][2], 300) / 300.0 for k in keys])

    rows, bs = [], []
    for e in range(len(keys)):
        for c in range(3):
            a = np.zeros(3 * nf)
            a[3 * jj[e] + c] += 1.0
            a[3 * ii[e] + c] -= 1.0
            rows.append(a)
            bs.append(D[e, c])
    nedge = len(rows)
    for k in range(1, nf - 1):                       # 二阶平滑（手持运动连续）
        for c in range(3):
            a = np.zeros(3 * nf)
            a[3 * (k - 1) + c] += 0.6
            a[3 * k + c] += -1.2
            a[3 * (k + 1) + c] += 0.6
            rows.append(a)
            bs.append(0.0)
    A_full = np.array(rows)
    b_full = np.array(bs)
    A_full = np.delete(A_full, [0, 1, 2], axis=1)     # C_0 = 0

    w = np.ones(len(keys))
    C = None
    for rd in range(rounds):
        rw = np.repeat(w * base, 3)
        rw = np.concatenate([rw, np.ones(len(b_full) - nedge)])
        A = A_full * rw[:, None]
        b = b_full * rw
        c, *_ = np.linalg.lstsq(A, b, rcond=None)
        C = np.zeros((nf, 3))
        C[1:] = c.reshape(nf - 1, 3)
        res = np.linalg.norm((C[jj] - C[ii]) - D, axis=1)
        s = max(np.median(res), 1e-4)
        w = 1.0 / (1.0 + (res / (2.5 * s)) ** 2)
        print("    位姿图第 %d 轮：边残差中位 %.1f mm / p90 %.1f mm"
              % (rd + 1, np.median(res) * 1000, np.percentile(res, 90) * 1000))
    return C


def linear_centers(nf, edges, R, smooth=0.35, rounds=4, verbose=True):
    """已知 R_i 与方向 t_ij ⇒ [R_i·t_ij]_× (C_j − C_i) = 0，齐次最小二乘（C_0 = 0）。

    🔴 两个必须的补丁（2026-12-14 实测：不加它们路径跑成 50 m）：
    <ol>
      <li>**IRLS**：本质矩阵的 t 方向只在"真有平移"时才有意义。基线很小的边
          （相邻帧几乎只转动）给出的方向是**任意**的，一条就能把整条轨迹拽歪。
          每轮按角残差 `||[R_i t_ij]_× (C_j−C_i)|| / |C_j−C_i|` 加权，残差大的边降权到 0。</li>
      <li>**平滑正则**：手持扫动是连续的，`|C_{k-1} − 2C_k + C_{k+1}|` 不该大。
          这条把"欠约束方向"的自由度钉住（纯方向约束本来就少一个尺度 + 每个方向的自由度）。</li>
    </ol>
    """
    keys = list(edges.keys())
    ii = np.array([k[0] for k in keys])
    jj = np.array([k[1] for k in keys])
    # 🔴 约定推导（原来写错过一次，方向残差中位 167° 就是这个错）：
    #   X_j = R_ij·X_i + t_ij（t_ij 在**相机 i 系**）
    #   相机 j 的中心在相机 i 系里是 **−R_ijᵀ·t_ij**（令 X_j = 0 解 X_i）
    #   ⇒ C_j − C_i = −Rw_i·R_ijᵀ·t_ij
    dvec = np.stack([-(R[k[0]] @ (edges[k][0].T @ edges[k][1])) for k in keys])
    dvec /= np.maximum(np.linalg.norm(dvec, axis=1, keepdims=True), 1e-12)
    base = np.array([min(edges[k][2], 400) / 400.0 for k in keys])

    def build(w):
        rows, ws = [], []
        for e in range(len(keys)):
            d = dvec[e]
            A = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
            for r in range(3):
                a = np.zeros(3 * nf)
                a[3 * ii[e]:3 * ii[e] + 3] -= A[r]
                a[3 * jj[e]:3 * jj[e] + 3] += A[r]
                rows.append(a)
                ws.append(w[e] * base[e])
        for k in range(1, nf - 1):                                  # 二阶平滑
            for c in range(3):
                a = np.zeros(3 * nf)
                a[3 * (k - 1) + c] += smooth
                a[3 * k + c] += -2 * smooth
                a[3 * (k + 1) + c] += smooth
                rows.append(a)
                ws.append(1.0)
        A = np.array(rows)
        ws = np.array(ws)
        A = np.delete(A, [0, 1, 2], axis=1)                          # 固定 C_0 = 0
        nrm = np.linalg.norm(A, axis=1)
        ok = nrm > 1e-12
        return (A[ok] / nrm[ok, None]) * ws[ok, None]

    w = np.ones(len(keys))
    C = None
    best = (1e9, None)
    for rd in range(rounds):
        A = build(w)
        _, s, Vt = np.linalg.svd(A, full_matrices=False)
        c = np.zeros(3 * nf)
        c[3:] = Vt[-1]
        cand = c.reshape(nf, 3)
        # 🔴 齐次解的正负号没有信息（C 和 −C 都满足）。**按残差择优**，
        #    不能用"某分量 >0"来定 —— 扫动时那个分量会过零，符号一翻，权重就跟着翻，
        #    IRLS 会来回振荡（实测：第 1 轮 13.4°、第 2 轮 113°、第 3 轮又回 13.4°）。
        step = cand[jj] - cand[ii]
        ln = np.linalg.norm(step, axis=1)
        cos = np.clip(np.sum(step * dvec, axis=1) / np.maximum(ln, 1e-12), -1, 1)
        ang = np.degrees(np.arccos(cos))
        ang[ln < 1e-9] = 90.0
        med = float(np.median(ang))
        if med > 90.0:
            cand = -cand
            ang = 180.0 - ang
            med = float(np.median(ang))
        C = cand
        if verbose:
            print("    平移第 %d 轮：方向残差中位 %.2f° / p75 %.2f°，有效边 %d/%d"
                  % (rd + 1, med, np.percentile(ang, 75), int(np.sum(w > 0.05)), len(keys)))
        if med < best[0]:
            best = (med, C.copy())
        # Cauchy 降权（比硬 0/1 稳）
        m = max(med, 1.0)
        w = 1.0 / (1.0 + (ang / (1.6 * m)) ** 2)
    if best[1] is not None:
        C = best[1]
        step = C[jj] - C[ii]
        ln = np.linalg.norm(step, axis=1)
        cos = np.clip(np.sum(step * dvec, axis=1) / np.maximum(ln, 1e-12), -1, 1)
        ang = np.degrees(np.arccos(cos))
    d = np.linalg.norm(np.diff(C, axis=0), axis=1)
    med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
    C = C / max(med, 1e-9)
    return C, float(np.median(ang))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--span", type=int, default=8)
    ap.add_argument("--zoe", default="", help="用 ZoeDepth 度量深度的 npy 来定尺度"
                    "（如 .tmp/deep/rec-zoe/depth-metric.npy）。不给就用录制 meta 的 s0")
    ap.add_argument("--rescale", action="store_true",
                    help="平移已经由单目深度定成米；加这个才再用中位比值重标一次（复核用）")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = a.rec

    n = int(meta(rec, "n", 320))
    f = float(meta(rec, "f", 287.5))
    cx = float(meta(rec, "cx", (n - 1) * 0.5))
    cy = float(meta(rec, "cy", (n - 1) * 0.5))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)
    gray = read_gray(rec, n)
    nf = len(gray)
    print("录制 %s：%d 帧 %d² f=%.1f cx=cy=%.1f" % (os.path.basename(rec), nf, n, f, cx))

    kps, des = features(rec, gray, os.path.join(rec, "sfm-feat.npz"))
    pairs = match_pairs(kps, des, a.span)
    if not pairs:
        print("没有匹配")
        return 1
    edges = edge_relpose(kps, pairs, K)
    tracks = build_tracks(pairs)

    # ── 1. 旋转：链式初值 → 旋转平均 ──
    R0 = [None] * nf
    R0[0] = np.eye(3)
    for k in range(nf - 1):
        e = edges.get((k, k + 1))
        R0[k + 1] = R0[k].copy() if e is None else R0[k] @ e[0].T
    R, rms = rotation_average(nf, edges, R0)
    print("  旋转平均：残差 RMS %.3f°" % rms)

    # ── 2. 平移：已知旋转 + 单目深度 ⇒ 公制平移，再解位姿图 ──
    inv = read_inv(rec, n)
    s0 = float(meta(rec, "s0", 1.0 / (0.66 * 0.075)))
    trans = depth_translations(kps, pairs, edges, R, inv, s0, n, f, cx, cy)
    if len(trans) >= 8:
        C = pose_graph(nf, R, trans)
        # 自检：逐帧位移的中位（用户说整段平移约 0.5 m）
        step = np.linalg.norm(np.diff(C, axis=0), axis=1)
        print("  位姿图：每帧位移中位 %.1f mm / p90 %.1f mm"
              % (np.median(step) * 1000, np.percentile(step, 90) * 1000))
    else:
        print("  ⚠ 深度平移边太少，退回齐次线性解")
        C, _ = linear_centers(nf, edges, R)

    # ── 3. 三角化 + 逐轮淘汰坏观测 ──
    obs = [[(k, kps[k][idx]) for (k, idx) in t] for t in tracks]
    X = [None] * len(obs)
    for it in range(5):
        thr = 1.5 if it == 0 else (1.0 if it == 1 else 0.7)
        npts = nobs = 0
        errs = []
        for ti, o in enumerate(obs):
            if len(o) < 2:
                continue
            best, bd = (o[0][0], o[1][0]), -1.0
            for x in range(len(o)):
                for y in range(x + 1, len(o)):
                    d = np.linalg.norm(o[x][1] - o[y][1])
                    if d > bd:
                        bd, best = d, (o[x][0], o[y][0])
            if bd < 2.0:
                continue
            k1, k2 = best
            uvd = dict(o)
            P1, P2 = proj_matrix(R[k1], C[k1], K), proj_matrix(R[k2], C[k2], K)
            h = cv2.triangulatePoints(P1, P2,
                                      np.ascontiguousarray(np.array([uvd[k1]]).T, np.float64),
                                      np.ascontiguousarray(np.array([uvd[k2]]).T, np.float64))
            Xw = (h[:3] / h[3]).ravel()
            e = np.array([reproj(proj_matrix(R[k], C[k], K), Xw[None, :], u[None, :])[0]
                          for (k, u) in o])
            bad = np.where(e > thr)[0]
            if len(bad):
                drop = int(bad[np.argmax(e[bad])])
                obs[ti] = [v for q, v in enumerate(o) if q != drop]
                X[ti] = None
                continue
            if any((R[k].T @ (Xw - C[k]))[2] <= 0.05 for (k, _) in o):
                X[ti] = None
                continue
            X[ti] = Xw
            npts += 1
            nobs += len(o)
            errs.append(np.median(e))
        errs = np.array(errs) if errs else np.array([np.nan])
        print("  三角化第 %d 轮（门限 %.2f px）：%d 点 / %d 观测，重投影中位 %.2f px"
              % (it + 1, thr, npts, nobs, np.nanmedian(errs)))
    good = [i for i in range(len(X)) if X[i] is not None]
    print("  最终 %d 点" % len(good))
    if len(good) < 50:
        print("点数太少，SfM 失败")
        return 1

    # ── 4. 轨迹自检 ──
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    print("\n轨迹（尺度未定）：每帧位移中位 %.3f / 最大 %.3f"
          % (np.median(step), step.max()))
    print("  逐帧转角合计 %.1f°，首末净转角 %.2f°"
          % (sum(rot_ang(R[k].T @ R[k + 1]) for k in range(nf - 1)), rot_ang(R[0].T @ R[-1])))

    # ── 5. 尺度 ──
    # 平移的**方向**与**相对大小**由 SfM 定死，只有"一个全局尺度"要靠深度。
    # 用哪份深度定这个尺度很关键：录制里的 s0 来自 targetZ=0.66，而 ZoeDepth 的
    # 度量深度中位是 1.46 m ⇒ 两者差 **2.2 倍**。谁对？看画面：显示器大约占 40% 宽、
    # 视场在 1.4 m 处约 1.55 m 宽 ⇒ 与 Zoe 一致。所以 --zoe 默认更可信。
    scale = 1.0
    if a.zoe:
        zd = np.load(a.zoe)
        ratios = []
        for ti in good:
            for (k, u) in obs[ti]:
                x, y = int(round(u[0])), int(round(u[1]))
                if not (0 <= x < n and 0 <= y < n) or k >= len(zd):
                    continue
                zm = float(zd[k, y, x])
                if not (0.2 < zm < 6):
                    continue
                z = (R[k].T @ (X[ti] - C[k]))[2]
                if 1e-3 < z < 5:
                    ratios.append(zm / z)
        if ratios:
            ratios = np.array(ratios)
            scale = float(np.median(ratios))
            print("  尺度(Zoe)：中位 %.4f（p10 %.3f / p90 %.3f）⇒ SfM 单位 × %.3f = 米"
                  % (scale, np.percentile(ratios, 10), np.percentile(ratios, 90), scale))
    if a.rescale:
        inv = read_inv(rec, n)
        s0 = float(meta(rec, "s0", 1.0 / (0.66 * 0.075)))
        ratios = []
        for ti in good:
            for (k, u) in obs[ti]:
                x, y = int(round(u[0])), int(round(u[1]))
                if not (0 <= x < n and 0 <= y < n):
                    continue
                tm = 1.0 / max(1e-6, s0 * inv[k, y, x])
                if not (1e-3 < tm < 5):
                    continue
                z = (R[k].T @ (X[ti] - C[k]))[2]
                if 1e-3 < z < 5:
                    ratios.append(tm / z)
        if ratios:
            ratios = np.array(ratios)
            scale = float(np.median(ratios))
            print("  尺度：单目/SfM 比值中位 %.4f（p10 %.3f / p90 %.3f）"
                  % (scale, np.percentile(ratios, 10), np.percentile(ratios, 90)))

    Xm = np.array([X[i] * scale for i in good])
    Cm = C * scale
    print("  轨迹：路径 %.3f m，首末直线 %.3f m，包围盒 %.2f×%.2f×%.2f m"
          % (np.sum(np.linalg.norm(np.diff(Cm, axis=0), axis=1)),
             np.linalg.norm(Cm[-1] - Cm[0]), *np.ptp(Cm, axis=0)))

    pc = os.path.join(rec, "sfm-pairs.csv")
    if os.path.isfile(pc):
        d = []
        for ln in open(pc).read().splitlines()[1:]:
            c = ln.split(",")
            if int(c[1]) != int(c[0]) + 1:
                continue
            d.append(abs(rot_ang(R[int(c[0])].T @ R[int(c[1])]) - float(c[3])))
        if d:
            print("  与逐对本质矩阵的逐帧转角差：中位 %.3f° p90 %.3f°"
                  % (np.median(d), np.percentile(d, 90)))

    out = a.out or os.path.join(rec, "poses-sfm.csv")
    with open(out, "w", encoding="utf-8", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["k", "R00", "R01", "R02", "R10", "R11", "R12", "R20", "R21", "R22",
                    "tx", "ty", "tz"])
        for k in range(nf):
            w.writerow([k] + ["%.9f" % v for v in R[k].reshape(-1)]
                       + ["%.9f" % v for v in Cm[k]])
    print("已写 %s" % out)

    with open(os.path.join(rec, "sfm-tracks-obs.pkl"), "wb") as fo:
        pickle.dump({"obs": obs, "R": R, "C": C, "X": X,
                     "n": n, "f": f, "cx": cx, "cy": cy, "good": good}, fo)
    np.save(os.path.join(rec, "sfm-points.npy"), Xm)
    col = read_rgb(rec, n)
    cols = []
    for ti in good:
        c = [128, 128, 128]
        if col is not None:
            k, u = obs[ti][0]
            x, y = int(round(u[0])), int(round(u[1]))
            if 0 <= x < n and 0 <= y < n and k < len(col):
                c = col[k, y, x].tolist()
        cols.append(c)
    with open(os.path.join(rec, "sfm-tracks.pkl"), "wb") as fo:
        pickle.dump({"X": Xm, "rgb": np.array(cols, np.uint8)}, fo)
    print("已写 sfm-points.npy（%d 点）+ sfm-tracks.pkl（带颜色）" % len(Xm))
    return 0


if __name__ == "__main__":
    sys.exit(main())
