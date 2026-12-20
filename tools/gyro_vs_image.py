#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
**把"陀螺到底喂给 ICP 多少转动"量出来**，并和图像自己解出来的帧间转角做相关。

为什么要这个脚本：`docs/方案-IMU与图像耦合-20261213.md` 任务 B 的病是
"静止判据把慢速扫动当零偏吃掉了"，但以前唯一的读数是真机状态条上的角速度，
没有任何**离线**手段去量"判据吃掉了多少"。于是只能猜 —— 这次把它变成一条命令。

## 两条数据来源（都是"喂给 ICP 的增量"，定义完全一样）

1. `frames.csv`（**手机**实际跑的）：录制里 `out[16]` 是解出来的位姿、`hint[16]` 是给 ICP 的先验，
   而 App 的 hint 就是 `R_out[k-1] · (陀螺增量)` ⇒ 反解

       P = R_out[k-1]ᵀ · R_hint[k]

   得到的就是手机喂给 ICP 的旋转增量（**与 ICP 解得好不好无关**，因为 out 只出现在"右边"
   被同一个 R_out 消掉了 —— 这是这个反解能用的关键）。
2. `Refilter --gyroaudit <file>` 写的 CSV（**离线**、走 App 同一份 `GyroStill` 判据）。
   它的定义也是 `log(R_priorᵀ·R_hint)`，和上面逐字节同义，所以可以直接比。

## 图像那一侧：帧间转角（与深度、与尺度无关的部分）

投影就用本工程自己的约定（`Cam/Frame/Icp`）：`u = f·x/z + cx`、`v = cy − f·y/z`。
相机动了 (ω, T)（ω 是机体系转角、T 是机体系平移）时，静态点在新相机系里是

    p' = p − T − ω × p          （一阶）

对每块（48×48、步长 24）相位相关求 (du,dv)，用块的中位深度 Z 做数值雅可比，
最小二乘解 6 个未知数 + 2.5·MAD 迭代剔外点，取 ω。

**为什么要深度**：yaw 在图像上是"整幅平移"、横向平移也是"整幅平移"，只有深度差异能把两者分开
（`tools/flow_feasibility.py` 同一套思路，它验证过 k=0→1 残差 0.22 px）。

⚠️ **符号约定（踩过一次）**：`tools/flow_feasibility.py` 的 du 公式
`(u·v/f)ωx − (f+u²/f)ωy + v·ωz + (f·Tx − u·Tz)/Z` 里，ωy 系数与 Tx 系数的符号**不自洽**
（一个是"物体在动"、一个是"相机在动"）。所以它的 ωy 与本脚本（严格由 p'=p−T−ω×p 推导）
**差一个负号**，用它的数去和陀螺相关会得到 −0.89 这种"陀螺反了"的假象。
实测：`flow_feasibility` 的 ωy 与本脚本的 ωy 相关 **+0.972**，ωx 是 **−0.924**（x 轴确实反）。

用法：
    python tools/gyro_vs_image.py .tmp/rec/v9
    python tools/gyro_vs_image.py .tmp/rec/v9 --audit .tmp/replay/audit-b1.csv,.tmp/replay/audit-b3.csv
"""
import argparse
import csv
import io
import sys

import numpy as np

PATCH = 48
STRIDE = 24
PEAK_MIN = 8.0          # 相位相关峰的突出度下限（与 flow_feasibility 一致）


# ═════════════════════════ 读录制 ═════════════════════════

def read_frames(rec):
    rows = list(csv.reader(io.open(rec + "/frames.csv", encoding="utf-8")))
    idx = {h.strip(): i for i, h in enumerate(rows[0])}
    d = rows[1:]

    def vec(s):
        s = s.strip()
        if s in ("-", ""):
            return None
        return np.array([float(x) for x in s.split()])

    outs = [vec(r[idx["out[16]"]]) for r in d]
    hints = [vec(r[idx["hint[16]"]]) for r in d]
    f = float(d[0][idx["f"]])
    s = float(d[0][idx["s"]])
    tcam = np.array([float(r[idx["tCamMs"]]) * 1e-3 for r in d])
    used = np.array([int(r[idx["usedGyro"]]) for r in d]) if "usedGyro" in idx else None
    return d, idx, outs, hints, f, s, tcam, used


def rot_of(p):
    return p[:12].reshape(3, 4)[:, :3]


def orthonormal_bad(p, tol=1e-3):
    """录制里的位姿是否**不是**一个旋转矩阵。实测 v9 有 14 帧（全部是 tag=跳·* 、usedGyro=0
    的弃帧）的 out 旋转块行范数 1.077、trace 3.23 —— 那是"半更新"的中间位姿，不是旋转。
    对这种帧做 R_outᵀ·R_hint 会得到非旋转矩阵，acos 会钳成 0（看起来"陀螺没给东西"），
    atan2 会给出假的 0.02~0.06 rad。**只能剔掉**，不能当数据用。"""
    if p is None:
        return True
    R = p[:12].reshape(3, 4)[:, :3]
    return float(np.abs(R @ R.T - np.eye(3)).max()) > tol


def rotvec(R):
    """3×3 → 旋转向量（弧度），atan2 版，小角度不发散（与 GyroPrior.rotVec 同式）。"""
    sx = R[2, 1] - R[1, 2]
    sy = R[0, 2] - R[2, 0]
    sz = R[1, 0] - R[0, 1]
    s = 0.5 * np.sqrt(sx * sx + sy * sy + sz * sz)
    c = 0.5 * (np.trace(R) - 1.0)
    th = np.arctan2(s, c)
    if s < 1e-12:
        return np.zeros(3)
    return np.array([sx, sy, sz]) * (th / (2.0 * s))


def feed_from_frames(outs, hints):
    """App 路径：P = R_out[k-1]ᵀ·R_hint[k] ⇒ 每帧喂给 ICP 的旋转增量（相机系，弧度）。"""
    out = []
    for k in range(1, len(hints)):
        if hints[k] is None or outs[k - 1] is None:
            out.append(np.zeros(3))
        else:
            out.append(rotvec(rot_of(outs[k - 1]).T @ rot_of(hints[k])))
    return np.array(out)


# ═════════════════════════ 图像：帧间 6DoF ═════════════════════════

def phase_shift(a, b):
    A = a - a.mean()
    B = b - b.mean()
    R = np.fft.fft2(A) * np.conj(np.fft.fft2(B))
    mag = np.abs(R) + 1e-9
    c = np.fft.ifft2(R / mag).real
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    p = c.shape[0]
    if dx > p // 2:
        dx -= p
    if dy > p // 2:
        dy -= p
    peak = float(c[dy % p, dx % p] / (np.abs(c).mean() + 1e-9))
    return -dx, -dy, peak


def solve_pair(g0, g1, Z0, f, cx, cy):
    """解一对帧的 (ω, T)。返回 ω(3, 相机系, 弧度)、残差中位(px)、内点比。"""
    n = g0.shape[0]
    A, b = [], []
    for v0 in range(0, n - PATCH + 1, STRIDE):
        for u0 in range(0, n - PATCH + 1, STRIDE):
            du, dv, pk = phase_shift(g0[v0:v0 + PATCH, u0:u0 + PATCH],
                                     g1[v0:v0 + PATCH, u0:u0 + PATCH])
            if pk < PEAK_MIN or (du == 0 and dv == 0):
                continue
            Z = float(np.median(Z0[v0:v0 + PATCH, u0:u0 + PATCH]))
            if not (Z > 0.05):
                continue
            uc = u0 + PATCH * 0.5 - cx
            vc = v0 + PATCH * 0.5 - cy
            # 相机系 y 向上 ⇒ p_y = −vc·Z/f（图像 v 向下）
            p = np.array([uc * Z / f, -vc * Z / f, Z])
            base = np.array([f * p[0] / p[2] + cx, cy - f * p[1] / p[2]])
            J = np.zeros((2, 6))
            for i in range(3):                                  # ω：p' = p − ω×p
                w = np.zeros(3)
                w[i] = 1e-4
                q = p - np.cross(w, p)
                J[:, i] = (np.array([f * q[0] / q[2] + cx, cy - f * q[1] / q[2]]) - base) / 1e-4
            for i in range(3):                                  # T：p' = p − T
                T = np.zeros(3)
                T[i] = 1e-3
                q = p - T
                J[:, 3 + i] = (np.array([f * q[0] / q[2] + cx, cy - f * q[1] / q[2]]) - base) / 1e-3
            A.append(J)
            b.extend([du, dv])
    if not A:
        return np.zeros(3), float("nan"), 0.0
    A = np.array(A)
    b = np.array(b)
    m = A.shape[0]
    Af = A.reshape(2 * m, 6)
    wgt = np.ones(m)
    x = np.zeros(6)
    rn = np.zeros(m)
    for _ in range(4):
        x = np.linalg.lstsq(Af * wgt[:, None].repeat(2, 0), b * wgt.repeat(2), rcond=None)[0]
        rn = np.hypot(*((Af @ x - b).reshape(m, 2).T))
        med = np.median(rn)
        mad = np.median(np.abs(rn - med)) + 1e-9
        wgt = (rn < med + 2.5 * mad).astype(float)
    return x[:3], float(np.median(rn)), float(wgt.mean())


def image_rotations(rec, f, s, nframes, cx, cy):
    n = int(open(rec + "/meta.txt", encoding="utf-8").read().split("w=")[1].split("\n")[0])
    gray = np.fromfile(rec + "/gray.u8", dtype=np.uint8)
    nf = min(nframes, gray.size // (n * n))
    gray = gray[: nf * n * n].reshape(nf, n, n).astype(np.float64)
    inv = np.fromfile(rec + "/inv.f32", dtype="<f4")
    nfi = inv.size // (n * n)
    inv = inv[: nfi * n * n].reshape(nfi, n, n)
    W, res, inl = [], [], []
    for k in range(min(nf, nfi) - 1):
        z0 = np.where(inv[k] > 1e-5, 1.0 / (s * np.maximum(inv[k], 1e-6)), 0.0)
        w, r, i = solve_pair(gray[k], gray[k + 1], z0, f, cx, cy)
        W.append(w)
        res.append(r)
        inl.append(i)
    return np.array(W), np.array(res), np.array(inl)


# ═════════════════════════ 报告 ═════════════════════════

def report(name, g, W, note=""):
    n = min(len(g), len(W))
    g, W = g[:n], W[:n]
    ok = np.abs(g).sum(1) > 1e-6                    # 全零 = 这一帧没陀螺（不该参与相关）
    nn = np.linalg.norm(g[ok], axis=1)
    allmed = float(np.median(np.linalg.norm(g, axis=1)))
    yaw = (np.corrcoef(g[ok, 1], W[ok, 1])[0, 1] if ok.sum() > 3 and np.std(W[ok, 1]) > 1e-9 else 0.0)
    pit = (np.corrcoef(g[ok, 0], W[ok, 0])[0, 1] if ok.sum() > 3 and np.std(W[ok, 0]) > 1e-9 else 0.0)
    slope = (np.polyfit(g[ok, 1], W[ok, 1], 1)[0] if ok.sum() > 3 and np.std(g[ok, 1]) > 1e-9 else 0.0)
    print("  %-26s n=%3d/%3d  |Δ|中位 %.5f（非零帧 %.5f；零帧 %d）  r_yaw %+.3f  r_pitch %+.3f  斜率(图/陀) %.2f  %s"
          % (name, int(ok.sum()), n, allmed, float(np.median(nn)), n - int(ok.sum()),
             yaw, pit, slope, note))
    return float(np.median(nn)), yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--audit", default="", help="Refilter --gyroaudit 写出的 CSV，逗号分隔可给多个")
    a = ap.parse_args()

    d, idx, outs, hints, f, s, tcam, used = read_frames(a.rec)
    n = int(open(a.rec + "/meta.txt", encoding="utf-8").read().split("w=")[1].split("\n")[0])
    cx = cy = (n - 1) * 0.5

    print("录制 %s：%d 帧，f=%.1f，s=%.4f" % (a.rec, len(d), f, s))
    P = feed_from_frames(outs, hints)
    print("图像侧：解帧间 6DoF（patch %d，步长 %d）…" % (PATCH, STRIDE), end=" ")
    sys.stdout.flush()
    W, res, inl = image_rotations(a.rec, f, s, len(d), cx, cy)
    print("|ω| 中位 %.5f rad/帧（%.2f°/帧），残差中位 %.2f px，内点 %.2f"
          % (np.median(np.linalg.norm(W, axis=1)),
             np.degrees(np.median(np.linalg.norm(W, axis=1))),
             np.median(res), np.median(inl)))

    print("\n── 喂给 ICP 的陀螺增量 vs 图像解出的帧间转角 ──")
    bad = 0
    for k in range(1, len(hints)):
        if orthonormal_bad(outs[k - 1]) or orthonormal_bad(hints[k]):
            P[k - 1] = 0.0            # 置零 ⇒ 下面 ok 掩码会自动把它剔出统计
            bad += 1
    report("App(frames.csv 反解)", P, W)
    if bad:
        print("   （剔掉 %d 帧：录制里这些帧的 out 不是旋转矩阵，见 orthonormal_bad 的注释）" % bad)
    if used is not None:
        print("   （其中 usedGyro=1 的 %d 帧；App 的 hint 只在 usedGyro=1 时真的进了先验）"
              % int(used[1:].sum()))
    for path in [x for x in a.audit.split(",") if x.strip()]:
        g = []
        with io.open(path.strip(), encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            for row in r:
                if int(row["k"]) < 1:      # k=0 没有"上一帧"，审计里写的是 0
                    continue
                # 审计的 k 行 = 区间 (tcam[k-1], tcam[k]] ⇒ 对应图像的一对 (k-1 → k)，即 W[k-1]
                g.append([float(row["wx"]), float(row["wy"]), float(row["wz"])])
        report("离线 " + path.strip().split("/")[-1], np.array(g), W)

    print("\n判读：")
    print("  · |Δ|中位 ≈ 0.012 rad/帧（= 0.052 rad/s × 0.23 s）是「没被吃掉」的量级；")
    print("    实测 ∫ωdt 的中位是 0.0091，因为窗内 |ω| 在起伏（∫|ω|dt=0.0107，比值 0.85）。")
    print("  · r_yaw 应为**正**且 |r|>0.8（陀螺 yaw = −gy 与图像 yaw 同向）。")
    print("  · 负相关 = 轴向/符号错（v0.11.8 的双重映射就是 −0.89）；接近 0 = 判据把运动吃掉了。")


if __name__ == "__main__":
    main()
