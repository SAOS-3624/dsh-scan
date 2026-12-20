#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""offline_map.py —— 手机端 ICP + 体素累积的**离线台架**。

为什么要有它：真机上改一次要 编译→装包→点亮屏幕→看一眼，一轮 2 分钟，而且**没有真值**。
这里用同一套数学（投影找对应 + point-to-plane + 6×6 正规方程 + 1.5 cm 体素去重），
换成 numpy 跑在 PC 上：几秒钟一轮、有真值、能出曲线。

三个测试：
  icp    给一帧**真实**深度，人为搬一个已知位移/旋转，看 ICP 能不能还原（验符号和轴向）
  orbit  合成一个"绕柱子走一圈"的场景（有真值位姿），看累积建图能对齐到什么程度、漂多少
  real   拿真机 dump 的若干帧，看静止时地图会不会一直涨（噪声/漂移诊断）

用法：
  python tools/offline_map.py --test icp --dump .tmp/p4/1210-231041
  python tools/offline_map.py --test orbit --frames 120 --deg 3 --noise 0
  python tools/offline_map.py --test real --dump-dir .tmp/p4
"""
import argparse
import glob
import os
import sys

import numpy as np

# ────────────────────────── 相机 / 几何 ──────────────────────────


def unproject(inv, k, f, cx, cy):
    """逆深度 → 顶点图 + 法线图（和 Frame.java 完全一致：右边/下边邻居叉积）。"""
    h, w = inv.shape
    z = np.where(inv > 0, k / np.maximum(inv, 1e-9), 0.0)
    bad = (inv <= 0) | (z > 40)
    z[bad] = 0
    u = np.arange(w)[None, :]
    v = np.arange(h)[:, None]
    x = (u - cx) * z / f
    y = (cy - v) * z / f

    zr = np.where(np.roll(z, -1, axis=1) > 0, np.roll(z, -1, axis=1), z)
    zb = np.where(np.roll(z, -1, axis=0) > 0, np.roll(z, -1, axis=0), z)
    tx = (u + 1 - cx) * zr / f - x
    ty = (cy - v) * zr / f - y
    tz = zr - z
    ux = (u - cx) * zb / f - x
    uy = (cy - (v + 1)) * zb / f - y
    uz = zb - z
    nx = ty * uz - tz * uy
    ny = tz * ux - tx * uz
    nz = tx * uy - ty * ux
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    ln[ln < 1e-6] = 1
    return dict(x=x, y=y, z=z, nx=nx / ln, ny=ny / ln, nz=nz / ln,
                f=f, cx=cx, cy=cy, valid=z > 0, inv=inv)


def apply_T(T, x, y, z):
    return (T[0, 0] * x + T[0, 1] * y + T[0, 2] * z + T[0, 3],
            T[1, 0] * x + T[1, 1] * y + T[1, 2] * z + T[1, 3],
            T[2, 0] * x + T[2, 1] * y + T[2, 2] * z + T[2, 3])


def exp_twist(xi):
    w = xi[:3]
    t = xi[3:]
    th = np.linalg.norm(w)
    if th < 1e-9:
        R = np.eye(3)
    else:
        kx = w / th
        K = np.array([[0, -kx[2], kx[1]], [kx[2], 0, -kx[0]], [-kx[1], kx[0], 0]])
        R = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ────────────────────────── ICP（和 Icp.java 同构）──────────────────────────


def icp_align(prev, cur, T=None, iters=8, stride=4, max_res=0.12, verbose=False,
              max_t=0.12, max_deg=12.0, min_ratio=0.5, min_eig=1e-5):
    """`max_t/max_deg`：单帧移动的上限闸门。7~8 帧/秒，正常走一步远小于这个数；
    超过它基本是 ICP 跑飞了（柱面这类旋转对称面会滑），宁可丢这一帧也不能把它插进地图。"""
    T = np.eye(4) if T is None else T.copy()
    h, w = cur["z"].shape
    sl = (slice(1, h - 1, stride), slice(1, w - 1, stride))

    for it in range(iters):
        v = cur["valid"][sl]
        x, y, z = cur["x"][sl][v], cur["y"][sl][v], cur["z"][sl][v]
        qx, qy, qz = apply_T(T, x, y, z)
        ok = qz > 0.15
        if ok.sum() < 100:
            return None, 9.0, 0.0
        pu = cur["f"] * qx / qz + cur["cx"]
        pv = cur["cy"] - cur["f"] * qy / qz
        iu = np.round(pu).astype(np.int64)
        iv = np.round(pv).astype(np.int64)
        inb = (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h) & ok
        iu, iv = iu[inb], iv[inb]
        qx, qy, qz = qx[inb], qy[inb], qz[inb]
        pv_ok = prev["valid"][iv, iu]
        iu, iv, qx, qy, qz = iu[pv_ok], iv[pv_ok], qx[pv_ok], qy[pv_ok], qz[pv_ok]

        dx = qx - prev["x"][iv, iu]
        dy = qy - prev["y"][iv, iu]
        dz = qz - prev["z"][iv, iu]
        nx, ny, nz = prev["nx"][iv, iu], prev["ny"][iv, iu], prev["nz"][iv, iu]
        r = dx * nx + dy * ny + dz * nz
        good = np.abs(r) < max_res
        if good.sum() < 200:
            return None, 9.0, 0.0
        qx, qy, qz, nx, ny, nz, r = qx[good], qy[good], qz[good], nx[good], ny[good], nz[good], r[good]

        J = np.stack([qy * nz - qz * ny,
                      qz * nx - qx * nz,
                      qx * ny - qy * nx,
                      nx, ny, nz], axis=1)
        A = J.T @ J
        b = -(J.T @ r)
        A = A + np.eye(6) * (np.trace(A) * 1e-6)
        # 退化检测：A 的条件数。旋转对称面（光滑圆柱）会让某个方向几乎没有约束
        try:
            ev = np.linalg.eigvalsh(A)
            if ev[0] < ev[-1] * min_eig:
                if verbose:
                    print(f"    退化：λmin/λmax = {ev[0]/ev[-1]:.2e}")
                return None, 9.0, 0.0
        except np.linalg.LinAlgError:
            pass
        try:
            xi = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None, 9.0, 0.0
        T = exp_twist(xi) @ T
        if verbose:
            print(f"    iter{it}: used={good.sum()} |xi|={np.linalg.norm(xi):.5f}")

    res, ratio = metrics(prev, cur, T, stride, max_res)
    # 单帧位移闸门
    dt = float(np.linalg.norm(T[:3, 3]))
    dr = np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))
    if dt > max_t or dr > max_deg or ratio < min_ratio:
        if verbose:
            print(f"    闸门拒绝：t={dt*100:.1f} cm / {dr:.1f}° 内点 {ratio*100:.0f}%")
        return None, res, ratio
    return T, res, ratio


def metrics(prev, cur, T, stride=4, max_res=0.12):
    h, w = cur["z"].shape
    sl = (slice(1, h - 1, stride), slice(1, w - 1, stride))
    v = cur["valid"][sl]
    x, y, z = cur["x"][sl][v], cur["y"][sl][v], cur["z"][sl][v]
    qx, qy, qz = apply_T(T, x, y, z)
    ok = qz > 0.15
    iu = np.round(cur["f"] * qx / np.maximum(qz, 1e-6) + cur["cx"]).astype(np.int64)
    iv = np.round(cur["cy"] - cur["f"] * qy / np.maximum(qz, 1e-6)).astype(np.int64)
    inb = ok & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
    iu, iv, qx, qy, qz = iu[inb], iv[inb], qx[inb], qy[inb], qz[inb]
    hit = prev["valid"][iv, iu]
    iu, iv, qx, qy, qz = iu[hit], iv[hit], qx[hit], qy[hit], qz[hit]
    r = ((qx - prev["x"][iv, iu]) * prev["nx"][iv, iu]
         + (qy - prev["y"][iv, iu]) * prev["ny"][iv, iu]
         + (qz - prev["z"][iv, iu]) * prev["nz"][iv, iu])
    keep = np.abs(r) < max_res
    if keep.sum() == 0:
        return 9.0, 0.0
    return float(np.sqrt(np.mean(r[keep] ** 2))), float(keep.sum() / max(1, inb.sum()))


# ────────────────────────── 体素地图（和 VoxelMap.java 同构）──────────────────────────


class VoxelMap:
    def __init__(self, voxel=0.015):
        self.voxel = voxel
        self.pts = []
        self.keys = set()

    def add_many(self, x, y, z, col=None):
        q = np.floor(np.stack([x, y, z], 1) / self.voxel).astype(np.int64)
        new = []
        for i in range(len(q)):
            k = (int(q[i, 0]), int(q[i, 1]), int(q[i, 2]))
            if k in self.keys:
                continue
            self.keys.add(k)
            new.append(i)
        if new:
            self.pts.append(np.stack([x[new], y[new], z[new]], 1))
        return len(new)

    def array(self):
        if not self.pts:
            return np.zeros((0, 3))
        return np.concatenate(self.pts, 0)


def thickness(pts):
    """地图的"厚度"：用最近邻 0.5 cm 里的点做平面拟合后的残差中位（越薄越准）。"""
    if len(pts) < 100:
        return 0.0
    idx = np.random.choice(len(pts), min(4000, len(pts)), replace=False)
    sub = pts[idx]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
    np.fill_diagonal(d, 1e9)
    nb = d.min(1)
    return float(np.median(nb))


# ────────────────────────── 合成场景：一根柱子 + 地面 ──────────────────────────


def render_scene(C, Rcw, f, w, h, k=1.0, lobes=5, mod=0.08, box=None):
    """解析光线投射：圆柱（半径 r、高 H，轴在原点）+ 地面 y=-H/2。

    `lobes/mod`：柱面的**角向起伏**（半径随角度按 sin(lobes·θ) 变）。
              🔴 完美圆柱是 ICP 的**退化情形** —— 它旋转对称，沿柱面滑动时残差几乎不变，
                 纯几何 ICP 会顺着柱面"滑走"。真实柱子有棱有角/有纹理才不退化。
                 lobes=0 就是完美圆柱，用来复现这个退化。

    2026-12-11 修（真值位姿下相邻帧对应点 12 cm → 0.0 mm）：
    🔴 **`dw = dirs @ Rcw.T` 是错的**。`Rcw` 的行是相机三轴在世界里的分量
       （即 世界→相机），所以列向量 `p_cam = Rcw·p_world ⇒ p_world = Rcwᵀ·p_cam`；
       对**行向量**就是 `p_world = p_cam @ Rcw`。写成 `@ Rcw.T` 算出来的是
       `Rcw·d_cam`（世界→相机又转了一次），等价于用 `Rcwᵀ` 当相机朝向。
       这个错在 yaw=0 且只差一点 pitch 时**几乎看不出来**（0° 静态自检残差 0），
       但绕柱时等效朝向误差是 2θ —— 3° 一帧就 6°，对应点中位 12 cm。
       这正是"地图叠着、边缘对不上"在台架上唯一的几何根因。
    🔴 柱面起伏不能用 `t *= rr/r0` 近似：θ 沿光线在变，`rr` 必须取**命中点**的角度，
       否则同一个物理表面在不同视角下被投成不同形状（视角相关表面）。
       这里用不动点迭代 `t ← t·rr(θ(t))/|p_xz(t)|`，4 次就收敛到 <0.1 mm。
    """
    r0, H = 0.18, 1.4
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    u = np.arange(w)[None, :]
    v = np.arange(h)[:, None]
    dirs = np.stack([(u - cx) / f * np.ones_like(v),
                     (cy - v) / f * np.ones_like(u),
                     np.ones((h, w))], -1)
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    dw = dirs @ Rcw                 # ← 行向量 p_world = p_cam @ Rcw（不是 @ Rcw.T）
    Ow = C

    t_best = np.full((h, w), np.inf)
    ox, oz = Ow[0], Ow[2]
    if not lobes:
        # 完美圆柱：直接用 xz 平面二次方程，近根就是唯一答案。
        a = dw[..., 0] ** 2 + dw[..., 2] ** 2
        b = 2 * (ox * dw[..., 0] + oz * dw[..., 2])
        c = ox * ox + oz * oz - r0 * r0
        disc = b * b - 4 * a * c
        ok = (disc > 0) & (a > 1e-9)
        t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * np.maximum(a, 1e-9)), np.inf)
        yh = Ow[1] + dw[..., 1] * t
        t = np.where(ok & (t > 0) & (np.abs(yh) < H / 2), t, np.inf)
        t_best = np.minimum(t_best, t)
    else:
        # 带角向起伏 r(θ)=r0(1+mod·sin(lobes·θ))：二次方程不再适用。
        # 从"到轴最近点"起步，用牛顿法解 f(t)=rad(t)−r(θ(t))=0。
        #
        # 🔴 不能写 `t ← t·(rr/r0)`：根附近 rad 随 t 近似线性变化（drad/dt≈±1），
        #    乘性迭代会把误差**放大**而不是收敛（实测 t 从 0.86 一路跑到 3.07，
        #    再跑到 0.0025 —— 表面被投成了完全不同的形状）。
        ux, uz = dw[..., 0], dw[..., 2]
        aa = ux * ux + uz * uz
        safe_a = np.maximum(aa, 1e-12)
        tc = -(ox * ux + oz * uz) / safe_a                 # 最近点参数
        px = ox + tc * ux
        pz = oz + tc * uz
        radmin = np.hypot(px, pz)
        rmax = r0 * (1.0 + mod)
        # 射线到轴的最近距离 < 起伏后的最大半径 ⇒ 有交；起点取 rmax 球的近根
        has = (aa > 1e-9) & (radmin <= rmax)
        t = np.where(has, tc - np.sqrt(np.maximum(rmax * rmax - radmin * radmin, 0.0)) / np.sqrt(safe_a), np.inf)
        with np.errstate(invalid="ignore"):
            for _ in range(8):
                p = Ow + t[..., None] * dw
                rx, rz = p[..., 0], p[..., 2]
                rad = np.hypot(rx, rz)
                ang = np.arctan2(rx, rz)
                rr = r0 * (1.0 + mod * np.sin(lobes * ang))
                w1 = np.where(rad > 1e-9, rad, 1.0)
                drad = (ux * rx + uz * rz) / w1               # rad 对 t 的导数
                dtheta = (rz * ux - rx * uz) / (w1 * w1)       # θ 对 t 的导数
                drr = r0 * mod * lobes * np.cos(lobes * ang) * dtheta
                f = rad - rr
                df = drad - drr
                step = np.where(np.abs(df) > 1e-6, f / np.where(np.abs(df) > 1e-6, df, 1.0), 0.0)
                step = np.clip(step, -0.2 * r0, 0.2 * r0)      # 防掠射时一步跳飞
                t = np.where(has & np.isfinite(t), t - step, t)
        yh = Ow[1] + dw[..., 1] * t
        t = np.where(has & (t > 0) & (np.abs(yh) < H / 2), t, np.inf)
        t_best = np.minimum(t_best, t)

    y0 = -H / 2
    tg = np.where(np.abs(dw[..., 1]) > 1e-6, (y0 - Ow[1]) / dw[..., 1], np.inf)
    t_best = np.minimum(t_best, np.where((tg > 0) & np.isfinite(tg), tg, np.inf))

    boxes = box if isinstance(box, list) else ([box] if box is not None else [])
    for lo, hi in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - Ow) / dw
            t2 = (hi - Ow) / dw
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
        # 标准 slab：区间相交且 tmax>0；起点在盒内时取出口（tmin<0 → tmax）
        hit = (tmax >= np.maximum(tmin, 0)) & (tmax > 0) & np.isfinite(tmin)
        tb = np.where(hit, np.where(tmin > 0, tmin, tmax), np.inf)
        t_best = np.minimum(t_best, tb)

    z = t_best * dirs[..., 2]
    z[~np.isfinite(t_best)] = 0
    inv = np.where(z > 0, k / np.maximum(z, 1e-6), 0)
    return inv.astype(np.float32)


def look_at(C, target, up=np.array([0, 1.0, 0])):
    """世界→相机（本工程的约定：x 右、y 上、z 前）。返回 Rcw（行 = 相机轴在世界里的分量）。"""
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    # 🔴 必须右手系：right = up × fwd。写成 cross(fwd, up) 会得到 det=-1 的镜像系，
    #    合成出来的位姿序列和真值不可比（相位会反着转，中途误差 1.4 m、绕完一圈又回到 0）。
    right = np.cross(up, fwd)
    right /= np.linalg.norm(right)
    upv = np.cross(fwd, right)
    Rcw = np.stack([right, upv, fwd], 0)     # 行向量：世界→相机的旋转
    return Rcw


# ────────────────────────── 三个测试 ──────────────────────────


def read_dump_inv(prefix):
    import cv2
    inv = np.fromfile(prefix + "_inv.f32", dtype="<f4")
    n = int(round(np.sqrt(len(inv))))
    return inv.reshape(n, n)


def test_icp(args):
    inv = read_dump_inv(args.dump)
    n = inv.shape[0]
    f = 0.85 * n
    cx = cy = (n - 1) * 0.5
    k = 2.5 * np.median(inv[inv > 0])
    prev = unproject(inv, k, f, cx, cy)

    def shifted(t, ang):
        """合成：相机转 ang(绕 y)、平移 t ⇒ v' = Rᵀ(v - t)"""
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        v = np.stack([prev["x"], prev["y"], prev["z"]], -1) - t
        v = v @ R               # Rᵀ @ v
        nrm = np.stack([prev["nx"], prev["ny"], prev["nz"]], -1) @ R
        cur = dict(x=v[..., 0], y=v[..., 1], z=v[..., 2],
                   nx=nrm[..., 0], ny=nrm[..., 1], nz=nrm[..., 2],
                   f=f, cx=cx, cy=cy, valid=prev["valid"] & (v[..., 2] > 0),
                   inv=inv)
        return cur

    print("== ICP 合成位姿自测（真实一帧深度）==")
    for name, t, ang in [("纯平移 3cm/-1.2cm/4.5cm", np.array([0.03, -0.012, 0.045]), 0.0),
                         ("纯旋转 8°(绕 y)", np.zeros(3), np.radians(8)),
                         ("平移+旋转", np.array([0.03, -0.012, 0.045]), np.radians(8))]:
        cur = shifted(t, ang)
        T, res, ratio = icp_align(prev, cur, np.eye(4), iters=10)
        if T is None:
            print(f"  {name:26s} FAIL")
            continue
        got_t = T[:3, 3]
        Rg = T[:3, :3]
        got_deg = np.degrees(np.arccos(np.clip((np.trace(Rg) - 1) / 2, -1, 1)))
        exp_deg = np.degrees(ang)
        print(f"  {name:26s} 期望 t={t*100}°cm / {exp_deg:.1f}°  "
              f"还原 t={np.round(got_t*100,2)} cm / {got_deg:.2f}°  "
              f"残差 {res*1000:.1f} mm 内点 {ratio*100:.0f}%")
    return 0


def test_orbit(args):
    print(f"== 绕柱子一圈：{args.frames} 帧，每帧 {args.deg}°，深度噪声 {args.noise*100:.1f} cm，柱面起伏 {args.lobes} 瓣 ==")
    n = 320
    f = 0.85 * n
    cx = cy = (n - 1) * 0.5

    R_orbit, ycam = 1.0, 0.15
    poses = []
    for i in range(args.frames + 1):
        th = np.radians(args.deg * i)
        C = np.array([R_orbit * np.sin(th), ycam, -R_orbit * np.cos(th)])
        Rcw = look_at(C, np.array([0.0, 0.0, 0.0]))
        poses.append((C, Rcw))

    def frame(i):
        C, Rcw = poses[i]
        if args.no_box:
            box = None
        elif args.two_boxes:
            box = [(np.array([0.34, -0.7, -0.22]), np.array([0.60, 0.12, 0.22])),
                   (np.array([-0.60, -0.7, -0.20]), np.array([-0.34, 0.35, 0.24]))]
        else:
            box = (np.array([0.34, -0.7, -0.22]), np.array([0.60, 0.12, 0.22]))
        inv = render_scene(C, Rcw, f, n, n, k=1.0, lobes=args.lobes, box=box)
        if args.noise > 0:
            rng = np.random.default_rng(7 + i)
            z = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-9), 0)
            z = z + rng.normal(0, args.noise, z.shape) * (z > 0)
            z = np.maximum(z, 0.2)
            inv = np.where(inv > 0, 1.0 / z, 0)
        return unproject(inv.astype(np.float32), 1.0, f, cx, cy)

    prev = frame(0)
    T_wc = np.eye(4)                      # 世界←相机
    world_T = [np.eye(4)]                 # 真值：世界←相机
    C0, R0 = poses[0]
    gt0 = np.eye(4); gt0[:3, :3] = R0.T; gt0[:3, 3] = C0
    world_T = [gt0]
    vmap = VoxelMap(args.voxel)
    vmap.add_many(prev["x"][prev["valid"]], prev["y"][prev["valid"]], prev["z"][prev["valid"]])
    est = np.eye(4); est[:3, :3] = R0.T; est[:3, 3] = C0

    errs = []
    for i in range(1, args.frames + 1):
        cur = frame(i)
        T, res, ratio = icp_align(prev, cur, np.eye(4), iters=8, stride=args.stride)
        if T is None or ratio < 0.3:
            print(f"  frame {i:3d} 对齐失败（内点 {ratio*100:.0f}%）")
            prev = cur
            continue
        est = est @ T                     # 世界←相机（累乘）
        C, Rcw = poses[i]
        g = np.eye(4); g[:3, :3] = Rcw.T; g[:3, 3] = C
        dt = np.linalg.norm(est[:3, 3] - g[:3, 3])
        dr = np.degrees(np.arccos(np.clip((np.trace(est[:3, :3].T @ g[:3, :3]) - 1) / 2, -1, 1)))
        errs.append((i, dt, dr, res, ratio))

        # 插入到世界系
        v = cur["valid"]
        x, y, z = cur["x"][v], cur["y"][v], cur["z"][v]
        wx, wy, wz = apply_T(est, x, y, z)
        vmap.add_many(wx, wy, wz)
        prev = cur

    errs = np.array([(e[1], e[2]) for e in errs])
    print(f"  位姿误差  中位 {np.median(errs[:,0])*100:.2f} cm / {np.median(errs[:,1]):.2f}°   "
          f"最大 {errs[:,0].max()*100:.2f} cm / {errs[:,1].max():.2f}°")
    last = errs[-1]
    print(f"  闭环误差（走完一圈回到起点）{last[0]*100:.1f} cm / {last[1]:.1f}°")
    pts = vmap.array()
    print(f"  地图点数 {len(pts)}   相邻点距中位 {thickness(pts)*1000:.1f} mm（越小越像一层皮）")
    if len(errs) > 4:
        h = len(errs) // 2
        print(f"  漂移速率  前半 {np.median(errs[:h,0])*100:.2f} cm → 后半 {np.median(errs[h:,0])*100:.2f} cm")
    save_cloud(pts, f"out_map_orbit_{args.frames}_{args.deg}deg_{int(args.noise*1000)}mm.png")
    return 0


def test_real(args):
    """真机 dump 的连续帧（静止场景）：地图会不会一直涨 = 有没有漂。"""
    pref = sorted(glob.glob(os.path.join(args.dump_dir, "*_inv.f32")))
    if len(pref) < 2:
        print("至少需要 2 帧 dump"); return 1
    print(f"== 真机静止场景：{len(pref)} 帧 ==")
    n = None
    vmap = VoxelMap(args.voxel)
    prev = None
    est = np.eye(4)
    for i, p in enumerate(pref[:args.max_frames]):
        inv = read_dump_inv(p[:-len("_inv.f32")])
        n = inv.shape[0]
        f = 0.85 * n
        cx = cy = (n - 1) * 0.5
        k = 2.5 * np.median(inv[inv > 0])
        cur = unproject(inv, k, f, cx, cy)
        if prev is None:
            prev = cur
            vmap.add_many(cur["x"][cur["valid"]], cur["y"][cur["valid"]], cur["z"][cur["valid"]])
            continue
        T, res, ratio = icp_align(prev, cur, np.eye(4))
        if T is None:
            print(f"  frame {i}: 失败"); prev = cur; continue
        est = est @ T
        dt = np.linalg.norm(est[:3, 3])
        v = cur["valid"]
        wx, wy, wz = apply_T(est, cur["x"][v], cur["y"][v], cur["z"][v])
        vmap.add_many(wx, wy, wz)
        print(f"  frame {i}: 残差 {res*1000:5.1f} mm 内点 {ratio*100:3.0f}%  累计漂移 {dt*100:5.2f} cm  地图 {len(vmap.array()):6d} 点")
        prev = cur
    return 0


def save_cloud(pts, path):
    """俯视 + 侧视两张散点图，用来肉眼看地图是不是"一层皮"。"""
    import cv2
    if len(pts) == 0:
        return
    imgs = []
    for ax, ay, w_ in ((0, 2, "top"), (0, 1, "side")):
        a, b = pts[:, ax], pts[:, ay]
        W = H = 600
        sx = (a - a.min()) / max(1e-6, a.max() - a.min()) * (W - 40)
        sy = (b - b.min()) / max(1e-6, b.max() - b.min()) * (H - 40)
        im = np.full((H, W), 18, np.uint8)
        ix = np.clip((sx + 20).astype(int), 0, W - 1)
        iy = np.clip((H - 20 - sy).astype(int), 0, H - 1)
        im[iy, ix] = 255
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        cv2.putText(im, f"{w_} ({len(pts)} pts)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 1)
        imgs.append(im)
    cv2.imwrite(path, np.hstack(imgs))
    print("  地图俯视/侧视 →", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["icp", "orbit", "real"])
    ap.add_argument("--dump", default=None)
    ap.add_argument("--dump-dir", default=".tmp/p4")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--deg", type=float, default=3.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--voxel", type=float, default=0.015)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--lobes", type=int, default=5, help="柱面起伏瓣数，0=完美圆柱（ICP 退化）")
    ap.add_argument("--no-box", action="store_true", help="拿掉场景里的箱子（只剩柱+地，最退化的情形）")
    ap.add_argument("--two-boxes", action="store_true", help="两侧各放一个箱子（特征一直在视野里）")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    if a.test == "icp":
        return test_icp(a)
    if a.test == "orbit":
        return test_orbit(a)
    return test_real(a)


if __name__ == "__main__":
    sys.exit(main())
