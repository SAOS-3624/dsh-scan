#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""sim_rec.py —— **模拟手机**：造一段真值已知的"录制目录"，格式与真机逐字节同构。

为什么要它：真机数据是一锤子买卖（用户已经录了很多次，而且明确不让再录）。要快速迭代，
必须有一个"我知道正确答案"的数据源，而且**必须走同一条管线** —— 否则又会演成
"台架上好、真机上坏"（这件事在这个项目里已经发生过三次）。

所以这里不做任何"台架专用捷径"：直接写
    meta.txt / frames.csv / inv.f32 / rawinv.f32 / gray.u8 / rgb.u16 / imu.csv / truth.csv
然后 `Refilter <目录>` 原样吃，`tools/*.py` 也原样读。唯一的区别是**多了一个 truth.csv**。

场景照用户拍的那张照片搭（和 `tools/replay/PhoneSim.java` 同一套尺寸）：
背板 + 左右侧板 + 两块搁板 + 桌面 + 一个收纳箱 + 一个人偶（柱体+球头）。

三种模式（`--defect`）：
    none    理想深度：无尺度摆动、无偏置场、无洞、无噪声      → 管线本身的上限
    noise   只加洞和噪声                                    → 噪声能吃掉多少
    phone   照真机实测注入：逐帧尺度摆动 + 逐帧上下偏置场      → 复现"3D 是错的"

用法：
    python tools/sim_rec.py --frames 60 [--defect phone|noise|none] [--seed 1] \
        [--out .tmp/sim/s1] [--yaw 25] [--trans 0.03]
输出：<out>/ 录制目录 + <out>/truth.csv + <out>/scene.txt
"""
import argparse
import math
import os

import numpy as np

# ── 场景（房间系：y 向上、z 朝墙，单位米）──────────────────────────
# 格子的底板上表面在 y=0；相机摆在格子前沿外 (0, 0.30, 0)、略俯视 —— 和"拿手机对着
# 书桌格子拍"一致。第一版把相机放在原点、搁板在 y=−0.12，结果相机贴着板子，
# 画面被 28 cm 处的箱子糊满，中位深度 0.26 m，整段台架数据没法用。
# 一个 quad = 轴对齐平面：(axis, 值, 另两轴顺序, (lo1,hi1), (lo2,hi2), 颜色)
SCENE = [
    # 格子后壁
    (2, 0.75, (0, 1), (-0.55, 0.55), (-0.05, 0.62), (196, 168, 130)),
    # 左右侧板
    (0, -0.55, (2, 1), (0.15, 0.75), (0.00, 0.62), (176, 150, 116)),
    (0, 0.55, (2, 1), (0.15, 0.75), (0.00, 0.62), (176, 150, 116)),
    # 格子底板（上表面 y=0）
    (1, 0.00, (0, 2), (-0.55, 0.55), (0.15, 0.75), (226, 200, 158)),
    # 上层搁板（底面朝下）
    (1, 0.62, (0, 2), (-0.55, 0.55), (0.15, 0.75), (206, 180, 140)),
    # 桌面（更下面一层）
    (1, -0.30, (0, 2), (-0.90, 0.90), (0.05, 1.30), (210, 186, 146)),
    # 收纳箱（六面，坐在底板上）
    (0, -0.12, (2, 1), (0.45, 0.64), (0.00, 0.30), (86, 148, 200)),
    (0, 0.14, (2, 1), (0.45, 0.64), (0.00, 0.30), (86, 148, 200)),
    (1, 0.00, (0, 2), (-0.12, 0.14), (0.45, 0.64), (70, 128, 180)),
    (1, 0.30, (0, 2), (-0.12, 0.14), (0.45, 0.64), (140, 190, 226)),
    (2, 0.45, (0, 1), (-0.12, 0.14), (0.00, 0.30), (60, 110, 165)),
    (2, 0.64, (0, 1), (-0.12, 0.14), (0.00, 0.30), (100, 160, 205)),
    # 人偶柱身
    (0, 0.26, (2, 1), (0.50, 0.56), (0.00, 0.22), (214, 96, 96)),
    (0, 0.33, (2, 1), (0.50, 0.56), (0.00, 0.22), (214, 96, 96)),
    (2, 0.50, (0, 1), (0.26, 0.33), (0.00, 0.22), (190, 78, 78)),
    (2, 0.56, (0, 1), (0.26, 0.33), (0.00, 0.22), (235, 120, 120)),
]
SPHERE = ((0.295, 0.27, 0.53), 0.05, (232, 214, 190))   # 头
CAM0_POS = np.array([0.0, 0.30, 0.0])
CAM0_PITCH = math.radians(-9.0)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def cast(dirs_w, o):
    """dirs_w: (M,3) 世界方向；返回 t(=相机系 z 深度) 与 primitive 编号（-1 = 没打中）。

    🔴 边界必须**按元组里给的轴序**读：`axis=0` 的平面写的是 (z,y)，
       `axis=1` 写的是 (x,z)。早先按 `(axis+1)%3` 推，等于把两条边界的轴对调了，
       结果场景几何整体错位（中位深度掉到 0.26 m）。
    """
    M = len(dirs_w)
    best = np.full(M, np.inf)
    pid = np.full(M, -1, np.int32)
    for j, (axis, val, pair, (a1, b1), (a2, b2), _c) in enumerate(SCENE):
        ax, ay = pair
        d = dirs_w[:, axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (val - o[axis]) / d
        ok = np.isfinite(t) & (t > 1e-4)
        if not ok.any():
            continue
        p1 = o[ax] + t * dirs_w[:, ax]
        p2 = o[ay] + t * dirs_w[:, ay]
        ok &= (p1 >= a1) & (p1 <= b1) & (p2 >= a2) & (p2 <= b2)
        upd = ok & (t < best)
        best[upd] = t[upd]
        pid[upd] = j
    # 球：|o + t·d − c|² = r² ⇒ a t² + b t + c0 = 0（a 不是 1！d 的模 = √(x²+y²+1)）
    (c0, r, _col) = SPHERE
    q = np.array(o, float) - np.array(c0, float)
    a2_ = (dirs_w * dirs_w).sum(1)
    b = 2.0 * (dirs_w @ q)
    cq = float(q @ q) - r * r
    disc = b * b - 4 * a2_ * cq
    ok = disc > 0
    if ok.any():
        idx = np.where(ok)[0]
        sq = np.sqrt(disc[idx])
        t1 = (-b[idx] - sq) / (2 * a2_[idx])
        t2 = (-b[idx] + sq) / (2 * a2_[idx])
        tt = np.where(t1 > 1e-4, t1, t2)
        good = tt > 1e-4
        idx, tt = idx[good], tt[good]
        upd = idx[tt < best[idx]]
        best[upd] = tt[np.isin(idx, upd)] if len(upd) else best[upd]
        pid[upd] = len(SCENE)
    return best, pid


def shade(pts, pid, rng):
    M = len(pts)
    rgb = np.zeros((M, 3), np.float32)
    for j, (_a, _v, _o, _b1, _b2, col) in enumerate(SCENE):
        m = pid == j
        if m.any():
            rgb[m] = col
    m = pid == len(SCENE)
    if m.any():
        rgb[m] = SPHERE[2]
    # 3 cm 棋盘：让"结构对不对"用眼睛就能判，而不是靠数字
    safe = np.where(np.isfinite(pts), pts, 0.0)
    q = np.floor(safe / 0.03).sum(1).astype(np.int32) & 1
    f = np.where(q == 0, 0.72, 1.0)[:, None]
    rgb = np.clip(rgb * f, 0, 255)
    # 一点点反照率噪声，别让画面是纯色块
    rgb = np.clip(rgb + rng.normal(0, 4.0, rgb.shape), 0, 255)
    rgb[pid < 0] = 18
    return rgb.astype(np.uint8)


def to565(rgb):
    r = (rgb[:, 0].astype(np.uint16) >> 3) << 11
    g = (rgb[:, 1].astype(np.uint16) >> 2) << 5
    b = rgb[:, 2].astype(np.uint16) >> 3
    return (r | g | b).astype("<u2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--f", type=float, default=287.5)
    ap.add_argument("--yaw", type=float, default=25.0, help="左右扫的幅度（度）")
    ap.add_argument("--pitch", type=float, default=3.0)
    ap.add_argument("--trans", type=float, default=0.03, help="平移抖动幅度（米）")
    ap.add_argument("--defect", default="phone", choices=["none", "noise", "phone"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--out", default=".tmp/sim/s1")
    a = ap.parse_args()

    rng = np.random.RandomState(a.seed)
    n = a.n
    c = (n - 1) / 2.0
    out = a.out
    os.makedirs(out, exist_ok=True)

    # 像素网格（相机系方向，z=1 ⇒ 参数 t 就是相机系深度 z）
    v, u = np.mgrid[0:n, 0:n]
    dir_c = np.stack([(u - c) / a.f, -(v - c) / a.f, np.ones((n, n))], -1).reshape(-1, 3)

    # 轨迹：sweep + 小抖动
    ks = np.arange(a.frames)
    ph = 2 * math.pi * ks / max(1, a.frames - 1)
    yaw = np.radians(a.yaw) * np.sin(ph)
    pit = np.radians(a.pitch) * np.sin(ph * 1.7 + 0.4)
    tx = a.trans * np.sin(ph * 2.1 + 0.2)
    ty = a.trans * 0.4 * np.sin(ph * 2.7 + 1.1)
    tz = a.trans * 0.7 * np.sin(ph * 1.3 + 2.0)

    inv_all = np.zeros((a.frames, n * n), np.float32)
    raw_all = np.zeros((a.frames, n * n), np.float32)
    gray = np.zeros((a.frames, n * n), np.uint8)
    rgb565 = np.zeros((a.frames, n * n), np.uint16)
    truth, hints = [], []

    # 缺陷参数（照真机实测：α 0.80~1.88 摆、同像素两帧差中位 54.6 mm 的上下梯度）
    alpha = np.ones(a.frames)
    bias = np.zeros(a.frames)
    if a.defect == "phone":
        w = rng.normal(0, 0.07, a.frames)
        alpha = np.exp(np.cumsum(w) * 0.5)
        alpha = np.clip(alpha / np.median(alpha), 0.80, 1.30)
        bias = rng.normal(0, 0.028, a.frames)

    p50s = []
    for k in range(a.frames):
        # 基准位姿（相机在格子前沿外、略俯视）× 每帧的手持偏移
        Rb = rot_x(CAM0_PITCH)
        Rd = rot_y(yaw[k]) @ rot_x(pit[k])
        R = Rb @ Rd
        o = CAM0_POS + np.array([tx[k], ty[k], tz[k]])
        dw = dir_c @ R.T
        t, pid = cast(dw, o)
        pts = o + dw * t[:, None]
        Z = t.copy()
        bad = ~np.isfinite(Z)
        Z[bad] = 0.0
        # 远场瞎猜（真机 1.2 m 之外没信息）
        far = Z > 1.2
        if a.defect == "phone":
            Z[far] = np.minimum(1.8, Z[far] * rng.uniform(1.0, 1.4, far.sum()))
            # 逐帧整体尺度
            Z = Z * alpha[k]
            # 逐帧平滑偏置场：沿图像上下线性（形状恰好和一次转动一样）
            Z = Z * (1.0 + bias[k] * (v.reshape(-1) - c) / c)
        if a.defect in ("phone", "noise"):
            h = rng.rand(n * n) < 0.06
            Z[h] = 0.0
            Z[Z > 0] *= (1.0 + rng.normal(0, 0.004, (Z > 0).sum()))
        rgb = shade(pts, pid, rng)
        rgb[Z <= 0] = 18
        inv = np.where(Z > 0, 1.0 / np.maximum(Z, 1e-3), 0.0).astype(np.float32)
        inv_all[k] = inv
        raw_all[k] = inv
        gray[k] = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).astype(np.uint8)
        rgb565[k] = to565(rgb)
        if k == 0:
            p50s.append(np.median(inv[inv > 0]))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = o
        truth.append(T)
        hints.append(T.copy())

    # 逆深度的存储约定：真机 f32 原样存（不乘 invScale），s0 = 1/(targetZ·p50)
    p50 = float(p50s[0])
    targetZ = 1.0 / p50                       # ⇒ 重建出来的深度 = 真值（尺度不引入误差）

    np.asarray(inv_all).tofile(os.path.join(out, "inv.f32"))
    np.asarray(raw_all).tofile(os.path.join(out, "rawinv.f32"))
    gray.tofile(os.path.join(out, "gray.u8"))
    rgb565.tofile(os.path.join(out, "rgb.u16"))

    # frames.csv：表头照真机抄（Refilter 用列名找 tCamMs / fLo / fHi）
    head = ("k,tNs,f,hint[16],out[16],tag,inlier,corrMm,corrDeg,s,kf,stride,msPush,weak,cond,"
            "fused,wFrame,sameView,carve,hold,forced,reloc,usedGyro,sJump,skipWhy,cov,resid,"
            "gated,kfSpread,blocks,voxNew,voxRef,voxHeld,voxConf,voxCarve,voxCarveEst,estN,"
            "estMoveSumMm,estMoveMaxMm,tCamMs,fLo,fHi,fP2,fP50,fP98,fLuma,fMove,fAlpha,"
            "fRough,fOutLo,fOutHi").split(",")
    with open(os.path.join(out, "frames.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(head) + "\n")
        for k in range(a.frames):
            row = {h: "" for h in head}
            row["k"] = str(k)
            row["tNs"] = str(int(k * 1e9 / a.fps))
            row["f"] = "%.4f" % a.f
            row["hint[16]"] = " ".join("%.6f" % x for x in hints[k].reshape(-1))
            row["out[16]"] = " ".join("%.6f" % x for x in truth[k].reshape(-1))
            row["tag"] = "新"
            row["s"] = "%.4f" % (1.0 / (targetZ * p50))
            row["tCamMs"] = "%.1f" % (1000.0 * k / a.fps)
            # 冻结区间：真机是 inv 的 p2/p98 放宽 3 倍，这里照抄（Refilter 会除掉 3）
            fl = float(np.percentile(raw_all[k][raw_all[k] > 0], 2)) * 3
            fh_ = float(np.percentile(raw_all[k][raw_all[k] > 0], 98)) * 3
            row["fLo"] = "%.5f" % fl
            row["fHi"] = "%.5f" % fh_
            fh.write(",".join(row[h] for h in head) + "\n")

    with open(os.path.join(out, "meta.txt"), "w", encoding="utf-8", newline="\n") as fh:
        for kv in (("w", n), ("h", n), ("f", "%.4f" % a.f), ("cx", "%.1f" % c), ("cy", "%.1f" % c),
                   ("invScale", 20000), ("device", "SIM"), ("app", "dsh-scan-sim"),
                   ("recFormat", 3), ("versionCode", 71), ("rawFrames", a.frames),
                   ("s0", "%.6f" % (1.0 / (targetZ * p50))), ("targetZ", "%.4f" % targetZ),
                   ("defect", a.defect), ("seed", a.seed),
                   ("files", "inv.f32,rawinv.f32,gray.u8,rgb.u16,imu.csv,frames.csv,meta.txt")):
            fh.write("%s=%s\n" % kv)

    # imu.csv：陀螺用真实角速度（相机系），加速度 = 重力（y 向上）
    with open(os.path.join(out, "imu.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("tNs,gx,gy,gz,lx,ly,lz,ax,ay,az,mx,my,mz\n")
        dt = 1.0 / 200.0
        steps = int(a.frames / a.fps / dt)
        for i in range(steps):
            t = i / steps * (a.frames - 1)
            k0 = int(t)
            ph_ = 2 * math.pi * k0 / max(1, a.frames - 1)
            wy = np.radians(a.yaw) * np.cos(ph_) * 2 * math.pi / (a.frames - 1) * a.fps
            wx = np.radians(a.pitch) * 1.7 * np.cos(ph_ * 1.7 + 0.4) * 2 * math.pi / (a.frames - 1) * a.fps
            fh.write("%d,%.6f,%.6f,%.6f,NaN,NaN,NaN,%.4f,%.4f,%.4f,NaN,NaN,NaN\n"
                     % (int(i * dt * 1e9), wx + rng.normal(0, 0.002), wy + rng.normal(0, 0.002),
                        rng.normal(0, 0.002), 0.0, 9.81, 0.0))

    with open(os.path.join(out, "truth.csv"), "w", encoding="utf-8", newline="\n") as fh:
        for k in range(a.frames):
            fh.write("%d " % k + " ".join("%.8f" % x for x in truth[k].reshape(-1)) + "\n")

    # 注入的逐帧尺度真值（`Z *= alpha`）。估计器应当把它还原出来 —— 这是台架独有的判据。
    with open(os.path.join(out, "truth_scale.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("k,alpha,bias\n")
        for k in range(a.frames):
            fh.write("%d,%.6f,%.6f\n" % (k, alpha[k], bias[k]))

    with open(os.path.join(out, "scene.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("frames=%d n=%d f=%.2f defect=%s seed=%d targetZ=%.4f\n"
                 % (a.frames, n, a.f, a.defect, a.seed, targetZ))
        fh.write("场景：背板 z=0.55 / 侧板 x=±0.55 / 搁板 y=0.28,0.02 / 桌面 y=−0.42 / 收纳箱 / 人偶\n")
        fh.write("轨迹：yaw ±%.1f° 扫一遍 · pitch ±%.1f° · 平移 ±%.0f mm\n" % (a.yaw, a.pitch, a.trans * 1000))
        if a.defect == "phone":
            fh.write("注入缺陷：α %.3f~%.3f（逐帧尺度）· 偏置场 ±%.0f mm/半幅 · 6%% 洞 · 4‰ 噪声 · 远场瞎猜\n"
                     % (alpha.min(), alpha.max(), abs(bias).max() * 1000))

    print("%s  frames=%d  defect=%s  targetZ=%.4f（重建深度与真值同尺度）"
          % (out, a.frames, a.defect, targetZ))
    print("  写 inv/rawinv/gray/rgb/imu/frames/meta/truth/scene")


if __name__ == "__main__":
    main()
