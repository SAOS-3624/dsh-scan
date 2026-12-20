#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""offline_tsdf.py —— 手机端「真·拼接」的 numpy 离线台架（TSDF + 帧到图跟踪 + 尺度锚定）。

## 这个文件要回答的问题

真机上看到的是"深度图一张张贴上去，边缘对不上"。根因不是 ICP 不会转，而是链路里少了三件事：

  1. **融合**：点云去重 → 同一个面被噪声堆成几层皮。
     正确做法是 TSDF：每帧沿光线把带内体素做**加权平均**，一个面只留一层壳。
  2. **位姿**：帧到帧 → 单步误差**乘起来**。正确做法是**帧到图**：
     每帧用地图 raycast 出预测深度，再 ICP 咬住地图（`T_new = T0 ∘ δT`）。
  3. **尺度**：单目逆深度每帧自己猜尺度。正确做法是用地图预测深度**锚定** s。

## 相机约定（和 `offline_map.py` / Java 侧一致，别改）

  · 相机系：x 右、y 上、z 前（前向深度 Z 就是 z 分量）。
  · `Rcw` 的行 = 相机三轴在世界里的分量（世界→相机）。
  · `Twc`（世界←相机）4×4：左上 3×3 = `Rcw.T`，平移 = 相机中心 C。
  · 因此 `p_world = p_cam @ Twc[:3,:3] + Twc[:3,3]`（**行向量**写法）。

  🔴 `offline_map.render_scene` 曾经把这一步写成 `dirs @ Rcw.T`，等价于 `Rcw @ d`
     （世界→相机又转一次）。0° 静态自检完全看不出来，绕柱 3° 一帧就有 12 cm 的
     对应点误差 —— 这就是"边缘对不上"在台架上的几何根因。已修（见该函数注释）。

## 三个测试

  render  真值位姿下相邻帧对应点 3D 距离（自检渲染器；中位应 ≈ 0 mm）
  orbit   合成绕柱 360°，报闭环误差 / 地图壳厚 / 每帧耗时
  real    真机 dump（`_inv.f32` + `_in.png`）静止帧，报漂移 / 壳厚 / 点数

用法：
  python tools/offline_tsdf.py --test render
  python tools/offline_tsdf.py --test orbit --frames 120 --deg 3
  python tools/offline_tsdf.py --test orbit --frames 120 --deg 3 --no-box
  python tools/offline_tsdf.py --test real --dump-dir .tmp/p4
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_map as om  # 复用 unproject / look_at / exp_twist / render_scene


# ────────────────────────── 小工具 ──────────────────────────

def apply_T(T, P):
    """行向量点云 P(N,3) 经 4×4 位姿。"""
    return P @ T[:3, :3].T + T[:3, 3]


def compose(T0, dT):
    """`T_new = T0 ∘ dT`。

    🔴 平移必须跟着转：`t_new = R0·td + t0`。只乘 R 不换 t 是经典写法错误，
       表现是"转对了但不往前走"。矩阵乘法天然满足，不要自己拆开写。
    """
    T = T0 @ dT
    # 正交化，抑制 120 帧连乘的数值漂移（和 PC 范本 orthonormalize 同义）
    U, _, Vt = np.linalg.svd(T[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    T[:3, :3] = R
    return T


def pose_T(C, Rcw):
    T = np.eye(4)
    T[:3, :3] = Rcw.T
    T[:3, 3] = C
    return T


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) * 0.5, -1, 1))))


def trans_cm(T):
    return float(np.linalg.norm(T[:3, 3]) * 100)


# ────────────────────────── 相机 / 点云 ──────────────────────────

def cam_dict(f, cx, cy):
    return dict(f=float(f), cx=float(cx), cy=float(cy))


def pixel_dirs(w, h, cam, stride=1):
    """像素 → 相机系射线（**未归一化**，z=1）。

    未归一化的好处：`d = xc·right + yc·up + fwd` 满足 `d·fwd = 1`，
    于是参数 t **就是前向深度**，TSDF 融合/raycast 都不用再除 cos。
    """
    us = np.arange(0, w, stride)
    vs = np.arange(0, h, stride)
    U, V = np.meshgrid(us, vs)
    U = U.ravel().astype(np.float64)
    V = V.ravel().astype(np.float64)
    xc = (U - cam["cx"]) / cam["f"]
    yc = (cam["cy"] - V) / cam["f"]
    return U.astype(np.int32), V.astype(np.int32), xc, yc


def cloud_from_depth(depth, cam, stride=1):
    """前向深度 → 相机系点云（不做邻域检查）。"""
    h, w = depth.shape
    U, V, xc, yc = pixel_dirs(w, h, cam, stride)
    Z = depth[V, U]
    ok = np.isfinite(Z) & (Z > 0)
    return np.stack([xc[ok] * Z[ok], yc[ok] * Z[ok], Z[ok]], 1), V[ok], U[ok]


def depth_normals(depth, cam):
    """由深度图算相机系法线（右/下邻点叉积，和 `offline_map.unproject` 同构）。

    只用于**当前帧**的粗法线（本管线 ICP 只用目标点云的法线，即 TSDF 梯度）。
    这里保留给诊断用。
    """
    fr = om.unproject(np.where(depth > 0, 1.0 / np.maximum(depth, 1e-9), 0).astype(np.float32),
                      1.0, cam["f"], cam["cx"], cam["cy"])
    return np.stack([fr["nx"], fr["ny"], fr["nz"]], -1)


# ────────────────────────── TSDF ──────────────────────────

class Tsdf:
    """块哈希 TSDF：体素 5 cm、块 8³（=512 体素/块）。

    存储布局：`self.S` / `self.W` / `self.C` 是**一块大 flat 数组**，按 slot*512+local。
    🔴 扩容会换掉数组引用 —— 所以任何地方都通过 `self.S` 现取，不缓存局部别名
       （PC 范本踩过：扩容后旧引用继续写 = 静默丢一帧数据）。
    """

    B = 8
    V = B ** 3
    SPAN = 8192          # 块坐标 ±4096（5cm 体素下 ±1638 m）
    OFF = 4096

    def __init__(self, voxel=0.05, trunc=0.10, max_blocks=20000, zmin=0.15, zmax=8.0):
        self.voxel = float(voxel)
        self.trunc = float(trunc)
        self.max_blocks = int(max_blocks)
        self.zmin, self.zmax = float(zmin), float(zmax)
        self.cap = 256
        self.S = np.zeros(self.cap * self.V, np.float32)
        self.W = np.zeros(self.cap * self.V, np.float32)
        self.C = np.zeros((self.cap * self.V, 3), np.float32)
        self.blocks = {}            # key(int) -> slot
        self.meta = {}              # slot -> (bx,by,bz)
        self.free = []
        self.used = 0
        self._keys = np.zeros(0, np.int64)
        self._slots = np.zeros(0, np.int32)
        self.stats = dict(frames=0, updates=0, rays=0)

    # ---- 块池 ----
    def _grow(self, need):
        if need <= self.cap:
            return
        cap = min(max(self.cap * 2, need), self.max_blocks)
        S = np.zeros(cap * self.V, np.float32)
        W = np.zeros(cap * self.V, np.float32)
        C = np.zeros((cap * self.V, 3), np.float32)
        S[:self.used * self.V] = self.S[:self.used * self.V]
        W[:self.used * self.V] = self.W[:self.used * self.V]
        C[:self.used * self.V] = self.C[:self.used * self.V]
        self.S, self.W, self.C, self.cap = S, W, C, cap

    def _alloc(self, key):
        """分配一个块，返回 slot。key 的解码只在这里做一次。到上限返回 -1。"""
        if self.free:
            slot = self.free.pop()
        else:
            self._grow(self.used + 1)
            if self.used >= self.cap:       # 到上限：拒绝（宁可漏一块，不能越界写）
                return -1
            slot = self.used
            self.used += 1
        b = slot * self.V
        self.S[b:b + self.V] = 0
        self.W[b:b + self.V] = 0
        self.C[b:b + self.V] = 0
        self.blocks[key] = slot
        # 解码 (bx,by,bz)：key = ((bx+OFF)*SPAN + (by+OFF))*SPAN + (bz+OFF)
        k = key
        bz = k % self.SPAN - self.OFF
        k //= self.SPAN
        by = k % self.SPAN - self.OFF
        k //= self.SPAN
        bx = k - self.OFF
        self.meta[slot] = (bx, by, bz)
        return slot

    def _key3(self, bx, by, bz):
        x = bx.astype(np.int64) + self.OFF
        y = by.astype(np.int64) + self.OFF
        z = bz.astype(np.int64) + self.OFF
        bad = (x < 0) | (y < 0) | (z < 0) | (x >= self.SPAN) | (y >= self.SPAN) | (z >= self.SPAN)
        return ((x * self.SPAN + y) * self.SPAN + z), bad

    def _slots_for_keys(self, keys):
        """key 数组 → slot 数组（不存在就分配）。Python 循环只跑唯一块数（每帧几十到几百）。"""
        uniq, inv = np.unique(keys, return_inverse=True)
        slots = np.empty(len(uniq), np.int32)
        for i, k in enumerate(uniq):
            k = int(k)
            s = self.blocks.get(k)
            if s is None:
                s = self._alloc(k)
            slots[i] = s
        return slots[inv]

    def bake(self):
        """把块表排成 searchsorted 可查的有序数组。integrate 之后调用一次。"""
        if not self.blocks:
            self._keys = np.zeros(0, np.int64)
            self._slots = np.zeros(0, np.int32)
            return
        ks = np.fromiter(self.blocks.keys(), np.int64, len(self.blocks))
        order = np.argsort(ks)
        self._keys = ks[order]
        self._slots = np.fromiter((self.blocks[int(k)] for k in self._keys), np.int32, len(ks))

    def _lookup(self, keys):
        if len(self._keys) == 0:
            return np.full(len(keys), -1, np.int32)
        pos = np.searchsorted(self._keys, keys)
        pos = np.clip(pos, 0, len(self._keys) - 1)
        ok = self._keys[pos] == keys
        return np.where(ok, self._slots[pos], -1).astype(np.int32)

    # ---- 融合 ----
    def integrate(self, depth, cam, Twc, stride=1, wInc=1.0, color=None, weight=None):
        """沿光线把 `|垂直距离| < trunc` 的体素做加权平均。

        `depth` 单位米、前向深度；Z<=0 / NaN 无效。`Twc` 世界←相机。
        """
        t0 = time.perf_counter()
        h, w = depth.shape
        R = Twc[:3, :3]
        C = Twc[:3, 3]
        fwd = R[:, 2]
        vs, mu = self.voxel, self.trunc
        inv_vs = 1.0 / vs

        U, V, xc, yc = pixel_dirs(w, h, cam, stride)
        Z = depth[V, U].astype(np.float64)
        ok = np.isfinite(Z) & (Z > self.zmin) & (Z < self.zmax)
        # 逐像素置信度：weight=0 的像素**整根光线都不融合**（不是降权，是不参与）
        if weight is not None:
            ok &= (weight[V, U] > 0)
        if ok.sum() < 32:
            return dict(rays=0, updates=0, ms=0.0)

        # 世界系射线：`p_world = p_cam @ Rcw`（行向量）。
        # 🔴 这里 R = Twc[:3,:3] = **Rcwᵀ**，所以要做的是 `@ R.T` —— 写成 `@ R`
        #    实际算的是 `Rcw·p_cam`（世界→相机又转一次），等价于把相机姿态用了转置。
        #    yaw=pitch=0 时 Rcw=I，完全看不出来（单元测试"正对平面"因此全过）；
        #    一有 8.5° 俯仰，`d·fwd` 就从 1 掉到 0.956，射线全歪 ⇒ 地图和 raycast 双错。
        #    这正是 `offline_map.render_scene` 那个 12 cm bug 的**同一个错误**，
        #    只是那次错在渲染器、这次错在 TSDF。§4 坑 #2 换了个地方又踩了一遍。
        # 因为 d·fwd=1 ⇒ 参数 t 就是前向深度 Z。
        d = np.stack([xc, yc, np.ones_like(xc)], 1) @ R.T

        # ── 掠射面的截断（为什么必须有）──
        # 投影式 TSDF 的带子是"深度差 ±μ"。正对的墙没问题；脚底下的地面 θ=8° 时，
        # 0.1 m 的垂直空间对应 0.1/sinθ≈0.7 m 的深度差 ⇒ 只更新到很薄一片，
        # 地面会成片漏零交叉。用深度梯度估表面倾角，把 ±μ 折成"垂直距离"：
        #   n ∝ (−f·∂Z/∂u, −f·∂Z/∂v, 1)，slopeK=|n·r|/|n|，μK=μ/max(slopeK,0.5)
        dd = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)
        dur = np.full_like(dd, np.nan)
        dud = np.full_like(dd, np.nan)
        dur[:, 1:-1] = (dd[:, 2:] - dd[:, :-2]) * 0.5
        dud[1:-1, :] = (dd[2:, :] - dd[:-2, :]) * 0.5
        du = dur[V, U]
        dv = dud[V, U]
        px2 = (U - cam["cx"]) / cam["f"]
        py2 = (cam["cy"] - V) / cam["f"]
        nx = -du * cam["f"]
        ny = -dv * cam["f"]
        nn = np.sqrt(nx * nx + ny * ny + 1.0)
        nd = np.abs(nx * px2 + ny * py2 + 1.0) / nn
        slope = np.clip(np.where(np.isfinite(nd), nd, 1.0), 0.5, 1.0)
        muK = mu / slope

        step = 0.5 * vs
        nmax = int(np.ceil(2.0 * mu / 0.5 / step)) + 2      # slope>=0.5 ⇒ muK<=2mu

        # 逐 k 采样，样本按 (光线, 体素) 去重 —— 同一体素一帧只更新一次。
        # 不去重会让近处体素被同一条光线加两次权，是系统性偏差（PC 范本实测）。
        #
        # 🔴 去重键必须是**体素**坐标，不能用块 key（原来的写法）。
        #    块是 8³=0.4 m，而截断带只有 ±0.1 m —— 带内 8 个采样点里 7 个都落在
        #    同一个块内，于是每根光线**只更新了带子里最前面的那 1 个体素**，
        #    带子根本没填满。后果是 SDF 零交叉整体前移 ≈ μ（实测 raycast 深度
        #    系统性偏 -23 mm、|err|>5cm 占 66%），跟踪直接崩。这一条是最隐蔽的坑：
        #    它不报错、原来的 12 cm 重投影 bug 还"掩盖"了它。
        all_flat, all_s, all_w, all_c = [], [], [], []
        prev_vkey = np.full(len(Z), np.iinfo(np.int64).min, np.int64)
        prev_valid = np.zeros(len(Z), bool)

        for k in range(nmax):
            t = (Z - muK) + k * step
            m = ok & (t > 0) & (t <= Z + muK)
            if not m.any():
                continue
            # 无效光线（Z=NaN）不能进几何运算：把 t 归零，避免 NaN 参与 floor/cast
            tt = np.where(m, t, 0.0)
            P = C + d * tt[:, None]
            vx = np.floor(P[:, 0] * inv_vs).astype(np.int64)
            vy = np.floor(P[:, 1] * inv_vs).astype(np.int64)
            vz = np.floor(P[:, 2] * inv_vs).astype(np.int64)
            bkx, bky, bkz = vx >> 3, vy >> 3, vz >> 3
            keys, bad = self._key3(bkx, bky, bkz)
            m &= ~bad

            # 体素中心的**前向深度**（不是光线上采样点的 t，差半个体素）
            depthV = (((vx + 0.5) * vs - C[0]) * fwd[0]
                      + ((vy + 0.5) * vs - C[1]) * fwd[1]
                      + ((vz + 0.5) * vs - C[2]) * fwd[2])
            s = (Z - depthV) / muK                       # 归一化到 ±1
            m &= np.abs(s) <= 1.0

            # 去重：一条光线沿前进方向行进，体素号单调 ⇒ 只需和上一个有效体素比。
            # 键要 20 位/轴地打包（体素坐标范围 ±2^19），不能再退化成块 key。
            vkey = ((vx + (1 << 19)) << 40) | ((vy + (1 << 19)) << 20) | (vz + (1 << 19))
            m &= ~(prev_valid & (vkey == prev_vkey))
            if not m.any():
                continue
            prev_vkey = np.where(m, vkey, prev_vkey)
            prev_valid |= m

            keys_m = keys[m]
            slots = self._slots_for_keys(keys_m)
            usable = slots >= 0
            if not usable.any():
                continue
            keys_m = keys_m[usable]
            slots = slots[usable]
            # 体素在块内的局部序号：x 高位、y 中位、z 低位 —— 这样 reshape(8,8,8)
            # 得到的轴序就是 (x,y,z)，extract/sdf_world 可以按世界坐标直接用。
            local = ((vx[m] & 7) << 6) | ((vy[m] & 7) << 3) | (vz[m] & 7)
            local = local[usable]
            flat = slots.astype(np.int64) * self.V + local
            all_flat.append(flat)
            all_s.append(s[m][usable])
            wray = (wInc * weight[V, U][m]) if weight is not None else np.full(m.sum(), wInc, np.float32)
            all_w.append(wray[usable].astype(np.float32))
            if color is not None:
                all_c.append(color[V, U][m][usable])

        if not all_flat:
            self.stats["frames"] += 1
            return dict(rays=int(ok.sum()), updates=0, ms=(time.perf_counter() - t0) * 1e3)

        flat = np.concatenate(all_flat)
        sv = np.concatenate(all_s).astype(np.float32)
        wv = np.concatenate(all_w)
        uniq, inv = np.unique(flat, return_inverse=True)
        sumS = np.bincount(inv, weights=sv * wv, minlength=len(uniq)).astype(np.float32)
        sumW = np.bincount(inv, weights=wv, minlength=len(uniq)).astype(np.float32)

        oldS = self.S[uniq]
        oldW = self.W[uniq]
        self.S[uniq] = (oldS * oldW + sumS) / (oldW + sumW)
        self.W[uniq] = np.minimum(oldW + sumW, 255.0)
        if color is not None:
            cv = np.concatenate(all_c).astype(np.float32)
            for ch in range(3):
                sumC = np.bincount(inv, weights=cv[:, ch] * wv, minlength=len(uniq)).astype(np.float32)
                self.C[uniq, ch] = (self.C[uniq, ch] * oldW + sumC) / (oldW + sumW)

        self.bake()
        self.stats["frames"] += 1
        self.stats["updates"] += len(uniq)
        self.stats["rays"] += int(ok.sum())
        return dict(rays=int(ok.sum()), updates=int(len(uniq)), ms=(time.perf_counter() - t0) * 1e3)

    # ---- 查询 ----
    def sdf_world(self, P, with_weight=False):
        """世界点三线性插值 SDF（米）。无数据 → NaN；权重和也一并返回可选。"""
        gx = P[:, 0] / self.voxel - 0.5
        gy = P[:, 1] / self.voxel - 0.5
        gz = P[:, 2] / self.voxel - 0.5
        i0 = np.floor(gx).astype(np.int64)
        j0 = np.floor(gy).astype(np.int64)
        k0 = np.floor(gz).astype(np.int64)
        fx = gx - i0
        fy = gy - j0
        fz = gz - k0
        acc = np.zeros(len(P), np.float64)
        wsum = np.zeros(len(P), np.float64)
        for c in range(8):
            ax, ay, az = c & 1, (c >> 1) & 1, (c >> 2) & 1
            ix, iy, iz = i0 + ax, j0 + ay, k0 + az
            keys, bad = self._key3(ix >> 3, iy >> 3, iz >> 3)
            slots = self._lookup(keys)
            good = (slots >= 0) & ~bad
            # 局部序号必须和 integrate 的打包顺序一致：x<<6 | y<<3 | z
            loc = (((ix & 7) << 6) | ((iy & 7) << 3) | (iz & 7))
            idx = np.where(good, slots.astype(np.int64) * self.V + loc, 0)
            wgt = ((fx if ax else 1 - fx) * (fy if ay else 1 - fy) * (fz if az else 1 - fz)).astype(np.float64)
            has = good & (self.W[idx] > 0)
            acc += np.where(has, self.S[idx].astype(np.float64) * wgt, 0.0)
            wsum += np.where(has, wgt, 0.0)
        out = np.where(wsum > 0.05, acc / np.maximum(wsum, 1e-9), np.nan)
        if with_weight:
            return out, wsum
        return out

    def gradient(self, P, with_weight=False):
        """三线性场的**解析**梯度（单位化，朝外）。

        🔴 不要用 ±1 体素的中心差分。体素 5 cm、柱子半径 18 cm 时，±5 cm 的两点
           法向已经差了 asin(5/18) ≈ 16° —— 实测中位偏差 4.8°、p90 35°、柱面 p90 15°。
           ICP 的 point-to-plane 完全靠法向定方向，这个偏差会直接变成位姿误差
           （单步 δT 偏 0.9 cm / 0.5°，绕 120 帧就废）。
           三线性插值本身是解析可导的：对上式 acc/wsum 用商法则，一次遍历就出来，
           比中心差分还快（省了 6 次 sdf_world），且误差只剩场本身的离散化。
        """
        vs = self.voxel
        gx = P[:, 0] / vs - 0.5
        gy = P[:, 1] / vs - 0.5
        gz = P[:, 2] / vs - 0.5
        i0 = np.floor(gx).astype(np.int64)
        j0 = np.floor(gy).astype(np.int64)
        k0 = np.floor(gz).astype(np.int64)
        fx = gx - i0
        fy = gy - j0
        fz = gz - k0
        acc = np.zeros(len(P))
        wsum = np.zeros(len(P))
        dacc = np.zeros((len(P), 3))
        dwsum = np.zeros((len(P), 3))
        for c in range(8):
            ax, ay, az = c & 1, (c >> 1) & 1, (c >> 2) & 1
            ix, iy, iz = i0 + ax, j0 + ay, k0 + az
            keys, bad = self._key3(ix >> 3, iy >> 3, iz >> 3)
            slots = self._lookup(keys)
            good = (slots >= 0) & ~bad
            loc = (((ix & 7) << 6) | ((iy & 7) << 3) | (iz & 7))
            idx = np.where(good, slots.astype(np.int64) * self.V + loc, 0)
            wx = fx if ax else 1 - fx
            wy = fy if ay else 1 - fy
            wz = fz if az else 1 - fz
            wgt = wx * wy * wz
            has = good & (self.W[idx] > 0)
            sv = np.where(has, self.S[idx].astype(np.float64), 0.0)
            wv = np.where(has, wgt, 0.0)
            acc += sv * wv
            wsum += wv
            sx = 1.0 if ax else -1.0
            sy = 1.0 if ay else -1.0
            sz = 1.0 if az else -1.0
            dwx = (sx / vs) * wy * wz
            dwy = wx * (sy / vs) * wz
            dwz = wx * wy * (sz / vs)
            dacc[:, 0] += sv * dwx
            dacc[:, 1] += sv * dwy
            dacc[:, 2] += sv * dwz
            dwsum[:, 0] += np.where(has, dwx, 0.0)
            dwsum[:, 1] += np.where(has, dwy, 0.0)
            dwsum[:, 2] += np.where(has, dwz, 0.0)
        ws = np.maximum(wsum, 1e-9)
        D = (dacc - (acc / ws)[:, None] * dwsum) / ws[:, None]
        D[~np.isfinite(D).all(1)] = 0.0
        n = np.linalg.norm(D, axis=1, keepdims=True)
        bad = ~(n[:, 0] > 1e-9)
        D[bad] = [0.0, 1.0, 0.0]
        D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
        if with_weight:
            return D, wsum
        return D

    def raycast(self, Twc, w, h, cam, stride=2):
        """沿每根光线找 SDF 零交叉 → 预测前向深度（NaN=没打到）。

        输出 `depth` 是**前向深度**，和 integrate 吃一个口径；不用 0/Inf 表示失败
        （0 会被当"贴脸"，Inf 会毒统计）。
        """
        t_start = time.perf_counter()
        R = Twc[:3, :3]
        C = Twc[:3, 3]
        U, V, xc, yc = pixel_dirs(w, h, cam, stride)
        # 同上：R = Rcwᵀ，行向量要乘 R.T
        d = np.stack([xc, yc, np.ones_like(xc)], 1) @ R.T
        dn = np.linalg.norm(d, axis=1)
        cosT = 1.0 / np.maximum(dn, 1e-9)           # d·fwd=1 ⇒ cos = 1/|d|

        depth = np.full(len(U), np.nan)
        hit = np.zeros(len(U), bool)
        t = np.maximum(0.05, self.zmin * 0.5) * np.ones(len(U))
        step = 0.5 * self.voxel
        t_step = step * cosT                        # 沿射线 0.5 体素，换成 t 的步长
        tmax = np.full(len(U), self.zmax)
        prev_s = np.full(len(U), np.nan)
        prev_t = np.full(len(U), np.nan)
        nmax = int(np.ceil((self.zmax - 0.05) / (step * 0.55))) + 2

        for _ in range(nmax):
            m = (~hit) & (t <= tmax)
            if not m.any():
                break
            P = C + d[m] * t[m, None]
            s = self.sdf_world(P)
            valid = np.isfinite(s)
            idx = np.where(m)[0]
            prev_ok = np.isfinite(prev_s[idx])
            cross = valid & prev_ok & (prev_s[idx] > 0) & (s <= 0)
            if cross.any():
                gi = idx[cross]
                s0 = prev_s[gi]
                s1 = s[cross]
                t0v = prev_t[gi]
                t1v = t[m][cross]
                th = t0v + s0 / np.maximum(s0 - s1, 1e-12) * (t1v - t0v)
                depth[gi] = th
                hit[gi] = True
            # 更新"上一个采样"。
            # 🔴 这一步**没数据时必须把 prev_s 作废**：否则 prev_s 会保留跨越一大段
            #    空洞之前那个值，后面第一次拿到有效值时就在"空洞两端"之间插值，
            #    得到完全错误的 t。轮廓上的掠射射线正是这样（实测 8% 的像素在柱/箱
            #    轮廓列上给出 0.97 m 而真值是 2.5 m）。改成"只允许相邻两步插值"。
            vi = idx[valid]
            prev_s[vi] = s[valid]
            prev_t[vi] = t[m][valid]
            prev_s[idx[~valid]] = np.nan
            t[m] += t_step[m]

        hit &= np.isfinite(depth) & (depth >= self.zmin * 0.5) & (depth <= self.zmax)
        depth[~hit] = np.nan
        # 同时给一张**满分辨率**的预测深度图（未采样像素为 NaN）。
        # solveScale 要逐像素和 inv 对齐，用 1D 采样数组会和 (h,w) 广播不上。
        depth_img = np.full((h, w), np.nan, np.float32)
        hit_img = np.zeros((h, w), bool)
        depth_img[V, U] = depth
        hit_img[V, U] = hit
        ms = (time.perf_counter() - t_start) * 1e3
        return dict(depth=depth, hit=hit, U=U, V=V, w=w, h=h, depth_img=depth_img,
                    hit_img=hit_img, stride=stride, ms=ms, rays=len(U), hits=int(hit.sum()))

    def extract(self, max_points=200000, min_weight=0.0):
        """零交叉提取（世界系点 + 颜色）。

        向量化：把所有存活块堆成 (nb,8,8,8) 一次性找符号变化。
        （原来逐块 Python 循环 + fancy-index 拼接，慢，而且有下面那个除法 bug。）

        🔴 `frac = va/(va-vb)` 的分母**必须按绝对值保护**，不能 `np.maximum(va-vb,1e-9)`：
           SDF 的约定是"外正内负"，沿 +x 方向穿面时 va<0<vb，`va-vb` 是负数，
           被 maximum 钳到 1e-9 后 frac 会爆成 -3e5 ⇒ 点云里出现 y=-2.7e7 的垃圾点，
           "壳厚"统计直接失去意义（才是之前那个 11 cm 的来源）。
           这里改用 `np.where(|d|<eps, eps, d)` 保住符号，再把 frac 夹回 [0,1]。
        """
        if not self.meta:
            return np.zeros((0, 3)), np.zeros((0, 3), np.float32)
        vs = self.voxel
        slots = np.fromiter(self.meta.keys(), np.int64, len(self.meta))
        blk = np.array([self.meta[int(s)] for s in slots], np.int64).reshape(-1, 3)

        S = self.S.reshape(self.cap, 8, 8, 8)[slots]        # (nb,8,8,8)
        W = self.W.reshape(self.cap, 8, 8, 8)[slots]
        C = self.C.reshape(self.cap, 8, 8, 8, 3)[slots]
        S = np.where(W > min_weight, S, np.nan).astype(np.float64)

        pts, cols = [], []
        ar = np.arange(7)
        for ax in range(3):
            take = lambda arr, r: np.take(arr, r, axis=ax + 1)
            a = take(S, ar)                      # 索引 i
            b = take(S, ar + 1)                  # 索引 i+1
            good = np.isfinite(a) & np.isfinite(b) & ((a > 0) != (b > 0))
            if not good.any():
                continue
            idx = np.argwhere(good)              # (n,4) = (块序号, x, y, z)
            va = a[good]
            vb = b[good]
            d = va - vb
            d = np.where(np.abs(d) < 1e-12, np.sign(d) * 1e-12 + 1e-12, d)
            frac = np.clip(va / d, 0.0, 1.0)
            loc = idx[:, 1:].astype(np.float64)
            loc[:, ax] += frac
            pts.append((blk[idx[:, 0]] * 8 + loc + 0.5) * vs)
            cols.append((take(C, ar)[good] + take(C, ar + 1)[good]) * 0.5)
        if not pts:
            return np.zeros((0, 3)), np.zeros((0, 3), np.float32)
        P = np.concatenate(pts, 0)
        Cc = np.concatenate(cols, 0).astype(np.float32)
        if len(P) > max_points:
            sel = np.random.default_rng(0).choice(len(P), max_points, replace=False)
            P, Cc = P[sel], Cc[sel]
        return P, np.clip(Cc, 0, 1)

    def block_count(self):
        return len(self.blocks)


# ────────────────────────── 尺度锚定（移植 mono-pipeline.mjs::solveScale）──────────────────────────

def gate_edge(depth, mu, k=3.0):
    """轮廓闸：和左右/上下邻居深度差 > k·μ 的像素**两边都丢掉**。

    为什么：轮廓处单目深度一定不准（前景/背景在同一像素里打架），而 TSDF 恰好在这里
    最容易长出"幽灵面"——一张贴在物体边缘、悬空的假表面。范本 `tsdf.js::edgeMask` 同理。
    """
    bad = np.zeros(depth.shape, bool)
    d = np.where(depth > 0, depth, np.nan)
    thr = k * mu
    jx = np.abs(np.diff(d, axis=1)) > thr
    jy = np.abs(np.diff(d, axis=0)) > thr
    bad[:, :-1] |= np.nan_to_num(jx, nan=False)
    bad[:, 1:] |= np.nan_to_num(jx, nan=False)
    bad[:-1, :] |= np.nan_to_num(jy, nan=False)
    bad[1:, :] |= np.nan_to_num(jy, nan=False)
    return ~bad


def gate_consist(depth, d_pred, mu, k=3.0):
    """一致性闸（"和已有地图比一比再更新"）：地图在某像素有预测，就和这一帧的深度对一下。

    差得超过 k·μ 的两可能：
      · 那是**新露出来的表面**（遮挡变化）—— TSDF 截断带本来就不会更新它，丢掉不亏；
      · 那是**这一帧算错了**（重复纹理、边缘、反光）—— 丢掉正好。
    范本 `tsdf.js::consistency` 就是用这一句把"重复纹理锁到相邻周期"那种自信的错值挡在外面。
    🔴 它**替代不了前端**：地图本身错了，它只会自我确认。
    """
    hit = d_pred > 0
    return ~(hit & (np.abs(depth - d_pred) > k * mu))


def solve_scale(inv, d_pred, zmin=0.4, zmax=8.0, min_n=200, tol=0.25):
    """`s = Σ(w·inv·(1/z)) / Σ(w·inv²)`，w = 1/z²。

    为什么在**逆深度**空间拟合：单目误差在 disparity 空间近似均匀，折到深度空间后
    远处误差被放大 Z²。按 1/Z² 加权，否则 6 m 外几个像素会主导整个拟合。
    只取两边都有效、z∈[zmin,zmax] 的像素。

    ## 🔴 为什么必须做一次**稳健重拟合**（比闭式解多这一步）

    `w = 1/Z²` 意味着**最近的那批像素权重最大**，而最近的一批恰恰是最不可信的：
    物体轮廓上的掠射射线在壳边界上会给出一个"假零交叉"（实测柱/箱轮廓列上
    预测 0.97 m、真值 2.5 m，占 5~8% 像素，权重却是远处像素的 6 倍）。
    不做剔除时拟合出的 s 每帧偏高 ~1.2%，而 s 又被拿去算 Z=1/(s·inv) 并融合进地图
    ⇒ **正反馈**：地图每帧缩一点 → 预测深度更近 → s 更大。120 帧后 s 跑到 2.9（真值 1.0），
    位姿误差 161°。这不是算法不收敛，是一个有偏估计被闭环放大了。

    所以先取 `r_i = inv_i·z_i`（理论上都等于 1/s）的**中位数**做粗估（中位数对 8% 野值免疫），
    再把偏离中位 > tol 的像素当野值丢掉，最后在**内点**上跑原始闭式解。
    返回里带 `s_raw`（未剔除）和 `outlier` 比例，便于观察 —— 真机上这个比例应该很小。
    """
    m = (inv > 1e-6) & np.isfinite(inv) & np.isfinite(d_pred) & (d_pred >= zmin) & (d_pred <= zmax)
    if m.sum() < min_n:
        return None
    a = inv[m].astype(np.float64)
    z = d_pred[m].astype(np.float64)
    w = 1.0 / (z * z)

    def fit(sel):
        num = np.sum(w[sel] * a[sel] * (1.0 / z[sel]))
        den = np.sum(w[sel] * a[sel] * a[sel])
        if den <= 0:
            return None
        s_ = num / den
        r = s_ * a[sel] - 1.0 / z[sel]
        return float(s_), float(np.sqrt(np.mean(r * r)))

    raw = fit(np.ones(len(a), bool))
    if raw is None:
        return None
    s_raw = raw[0]
    # 粗估：中位数（抗野值）
    prod = a * z                                   # = inv·z = 1/s
    med = float(np.median(prod))
    if not np.isfinite(med) or med <= 0:
        return dict(s=s_raw, s_raw=s_raw, n=int(m.sum()), inlier=int(m.sum()),
                    outlier=0.0, rms=raw[1])
    keep = np.abs(prod / med - 1.0) <= tol
    if keep.sum() < min_n:
        return dict(s=s_raw, s_raw=s_raw, n=int(m.sum()), inlier=int(keep.sum()),
                    outlier=float(1 - keep.mean()), rms=raw[1])
    refit = fit(keep)
    if refit is None:
        return dict(s=s_raw, s_raw=s_raw, n=int(m.sum()), inlier=int(keep.sum()),
                    outlier=float(1 - keep.mean()), rms=raw[1])
    return dict(s=refit[0], s_raw=s_raw, n=int(m.sum()), inlier=int(keep.sum()),
                outlier=float(1 - keep.mean()), rms=refit[1])


def inv_to_depth(inv, s, zmin=0.3, zmax=16.0):
    """Z = 1/(s·inv)；越界/非正置 NaN（不要留 0 或 Inf）。"""
    Z = np.full(inv.shape, np.nan, np.float32)
    m = inv > 1e-6
    z = 1.0 / np.maximum(s * inv[m], 1e-12)
    ok = (z >= zmin) & (z <= zmax)
    idx = np.zeros_like(inv, bool)
    idx[m] = ok
    Z[idx] = z[ok]
    return Z


# ────────────────────────── ICP（point-to-plane，KDTree 找对应）──────────────────────────

def icp_point_to_plane(A, An, B, max_dist=0.3, iters=10, huber=0.04, min_pairs=200):
    """把源点云 B 对齐到目标 A（两者同一坐标系），A 的法线 `An`。

    与 `offline_map.icp_align` 的区别：对应关系用最近邻（KDTree），不是投影。
    因为帧到图的 A 是 raycast 出来的稀疏点云（stride 采样），投影找对应会把
    stride 不匹配的点全丢掉（PC 范本第一版就是 0 个点）。
    """
    from scipy.spatial import cKDTree
    if len(A) < min_pairs or len(B) < min_pairs:
        return None
    tree = cKDTree(A)
    T = np.eye(4)
    last = None
    for _ in range(iters):
        Bt = apply_T(T, B)
        dist, idx = tree.query(Bt, k=1)
        keep = dist < max_dist
        if keep.sum() < min_pairs:
            return None
        q = Bt[keep]
        a = A[idx[keep]]
        n = An[idx[keep]]
        r = np.einsum("ij,ij->i", q - a, n)
        # Huber：大残差降权，别让轮廓/动态点把整帧拖走
        w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
        J = np.stack([q[:, 1] * n[:, 2] - q[:, 2] * n[:, 1],
                      q[:, 2] * n[:, 0] - q[:, 0] * n[:, 2],
                      q[:, 0] * n[:, 1] - q[:, 1] * n[:, 0],
                      n[:, 0], n[:, 1], n[:, 2]], 1)
        A6 = J.T @ (J * w[:, None])
        b6 = -(J.T @ (r * w))
        A6 += np.eye(6) * (np.trace(A6) * 1e-8 + 1e-9)
        try:
            ev = np.linalg.eigvalsh(A6)
            if ev[0] < ev[-1] * 1e-7:          # 退化（旋转对称面）→ 报告而不是硬解
                return dict(P=T, degenerate=True, pairs=int(keep.sum()),
                            rms=float(np.sqrt(np.mean(r * r))))
            xi = np.linalg.solve(A6, b6)
        except np.linalg.LinAlgError:
            return None
        T = om.exp_twist(xi) @ T
        if last is not None and np.linalg.norm(xi) < 1e-6:
            break
        last = xi
    Bt = apply_T(T, B)
    dist, idx = tree.query(Bt, k=1)
    keep = dist < max_dist
    r = np.einsum("ij,ij->i", Bt[keep] - A[idx[keep]], An[idx[keep]])
    return dict(P=T, degenerate=False, pairs=int(keep.sum()),
                rms=float(np.sqrt(np.mean(r * r))) if keep.any() else 9.0)


def cloud_from_raycast(tsdf, rc, cam, Twc):
    """raycast 结果 → 相机系点云 + 法线。

    🔴 相机系点就是 `(xc·Z, yc·Z, Z)`，**不要再乘 right/up/fwd**。
       世界坐标只在查 TSDF 梯度时用；法向用梯度（解析、比有限差分稳），
       再 `Rᵀ` 旋回相机系，并**统一朝相机**（否则一半点把 ICP 往反方向推）。
    """
    m = rc["hit"] & np.isfinite(rc["depth"])
    Z = rc["depth"][m]
    U = rc["U"][m]
    V = rc["V"][m]
    xc = (U - cam["cx"]) / cam["f"]
    yc = (cam["cy"] - V) / cam["f"]
    p = np.stack([xc * Z, yc * Z, Z], 1)
    C = Twc[:3, 3]
    R = Twc[:3, :3]
    # 相机系 → 世界系：行向量要乘 Rcw = R.T（和 apply_T 一致）
    Pw = p @ R.T + C
    g = tsdf.gradient(Pw)
    # 法向回相机系：n_cam = Rcw·g（列向量）⇒ 行向量 g @ Rcwᵀ = g @ R
    n = g @ R
    flip = np.einsum("ij,ij->i", n, p) > 0
    n[flip] = -n[flip]
    return p, n


def _bilinear_grid(img, gu, gv):
    """在规则网格上双线性取值（img: (nh,nw) 或 (nh,nw,k)）。返回 值 + 4 邻域全有效的掩码。"""
    nh, nw = img.shape[:2]
    u0 = np.floor(gu).astype(np.int64)
    v0 = np.floor(gv).astype(np.int64)
    fu = gu - u0
    fv = gv - v0
    ok = (u0 >= 0) & (u0 < nw - 1) & (v0 >= 0) & (v0 < nh - 1)
    u0 = np.clip(u0, 0, nw - 2)
    v0 = np.clip(v0, 0, nh - 2)
    if img.ndim == 3:
        fu = fu[:, None]
        fv = fv[:, None]
    a, b = img[v0, u0], img[v0, u0 + 1]
    c, e = img[v0 + 1, u0], img[v0 + 1, u0 + 1]
    val = (1 - fu) * (1 - fv) * a + fu * (1 - fv) * b + (1 - fu) * fv * c + fu * fv * e
    good = (np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(e))
    if img.ndim == 3:
        good = good.all(1)
    return val, ok & good


def icp_projective(tsdf, rc, cam, Twc, B, iters=12, max_res=0.10, huber=0.03,
                   min_pairs=200, edge_cut=0.02):
    """把相机系点云 `B` 对到 **raycast 出的深度图**上，返回 δT（先验相机系）。

    ## 🔴 为什么不用 KDTree 最近邻（`icp_point_to_plane`）

    目标点云 A 是 raycast 的**稀疏采样**（stride 4）。最近邻匹配在**采样密度不一致**
    时会沿表面切向偏；投影找对应没有这个问题 —— 每个 B 点直接落在它自己的像素上。

    实测证据（绕柱 3°/帧，真值先验，单步 δT 与真值比）：
      · KDTree 最近邻：沿轨道切向**系统性偏 +0.95 cm**（一步走 5.24 cm 的 18%），
        而且 integrate/raycast/ICP 全用 stride=1 也一点不改善（说明不是分辨率，是匹配方式）；
      · 投影对应：0.0 ~ 0.1 cm。
    这 18% 每帧累乘 120 帧，正好就是"绕一圈多走 1.1 m、闭环差 1.2 m"的全部来源。

    `rc` 必须是**同一先验位姿**下 raycast 的结果；`B` 在当前帧相机系。
    法向取 TSDF 梯度、旋回相机系、统一朝相机（和 `cloud_from_raycast` 同一约定）。
    """
    s = rc["stride"]
    nh, nw = rc["h"] // s + 1, rc["w"] // s + 1
    DA = np.full((nh, nw), np.nan)
    NA = np.full((nh, nw, 3), np.nan)

    m = rc["hit"] & np.isfinite(rc["depth"])
    Z = rc["depth"][m]
    U, V = rc["U"][m], rc["V"][m]
    xc = (U - cam["cx"]) / cam["f"]
    yc = (cam["cy"] - V) / cam["f"]
    p = np.stack([xc * Z, yc * Z, Z], 1)
    R, C = Twc[:3, :3], Twc[:3, 3]
    g = tsdf.gradient(p @ R.T + C)
    n = g @ R
    n[np.einsum("ij,ij->i", n, p) > 0] *= -1.0
    DA[V // s, U // s] = Z
    NA[V // s, U // s] = n

    # 跨遮挡边界的命中要剔掉：那里 TSDF 只被一侧的光线写过，三线性插值会沿边
    # 造出"假斜坡"，实测在柱/箱交界那一段 Δz 到 -20 mm（其余区域中位 +0.9 mm），
    # 而 ICP 对这条边界最敏感 —— 单步转角误差 0.62° → 0.45°（edge_cut=0.02）。
    if edge_cut > 0:
        with np.errstate(invalid="ignore"):
            jump = np.zeros_like(DA)
            for dv, du in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                Dn = np.roll(np.roll(DA, dv, 0), du, 1)
                j = np.abs(Dn - DA) / np.maximum(DA, 1e-6)
                jump = np.fmax(jump, np.where(np.isfinite(j), j, 0.0))
        bad = jump > edge_cut
        DA[bad] = np.nan
        NA[bad] = np.nan

    invA = np.where(DA > 0, 1.0 / np.maximum(DA, 1e-9), np.nan)

    T = np.eye(4)
    last = None
    for _ in range(iters):
        q = apply_T(T, B)
        ok = q[:, 2] > 0.15
        u = cam["f"] * q[:, 0] / np.maximum(q[:, 2], 1e-9) + cam["cx"]
        v = cam["cy"] - cam["f"] * q[:, 1] / np.maximum(q[:, 2], 1e-9)
        gu = (u - rc["U"][0]) / s
        gv = (v - rc["V"][0]) / s
        ival, good = _bilinear_grid(invA, gu, gv)
        nval, goodn = _bilinear_grid(NA, gu, gv)
        good &= goodn & ok & np.isfinite(ival) & (ival > 1e-9)
        if good.sum() < min_pairs:
            return None
        ZA = 1.0 / ival[good]
        # 目标点用"B 投影到的像素"造，保证与 q 同一条视线（对应是唯一的）
        uq, vq = u[good], v[good]
        Pa = np.stack([(uq - cam["cx"]) / cam["f"] * ZA,
                       (cam["cy"] - vq) / cam["f"] * ZA, ZA], 1)
        na = nval[good]
        na /= np.maximum(np.linalg.norm(na, axis=1, keepdims=True), 1e-9)
        qq = q[good]
        r = np.einsum("ij,ij->i", qq - Pa, na)
        res_ok = np.abs(r) < max_res
        if res_ok.sum() < min_pairs:
            return None
        qq, Pa, na, r = qq[res_ok], Pa[res_ok], na[res_ok], r[res_ok]
        w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
        J = np.stack([qq[:, 1] * na[:, 2] - qq[:, 2] * na[:, 1],
                      qq[:, 2] * na[:, 0] - qq[:, 0] * na[:, 2],
                      qq[:, 0] * na[:, 1] - qq[:, 1] * na[:, 0],
                      na[:, 0], na[:, 1], na[:, 2]], 1)
        A6 = J.T @ (J * w[:, None])
        b6 = -(J.T @ (r * w))
        A6 += np.eye(6) * (np.trace(A6) * 1e-8 + 1e-9)
        try:
            ev = np.linalg.eigvalsh(A6)
            if ev[0] < ev[-1] * 1e-7:
                return dict(P=T, degenerate=True, pairs=int(res_ok.sum()),
                            rms=float(np.sqrt(np.mean(r * r))))
            xi = np.linalg.solve(A6, b6)
        except np.linalg.LinAlgError:
            return None
        T = om.exp_twist(xi) @ T
        if last is not None and np.linalg.norm(xi) < 1e-6:
            break
        last = xi

    q = apply_T(T, B)
    u = cam["f"] * q[:, 0] / np.maximum(q[:, 2], 1e-9) + cam["cx"]
    v = cam["cy"] - cam["f"] * q[:, 1] / np.maximum(q[:, 2], 1e-9)
    gu = (u - rc["U"][0]) / s
    gv = (v - rc["V"][0]) / s
    ival, good = _bilinear_grid(invA, gu, gv)
    nval, goodn = _bilinear_grid(NA, gu, gv)
    good &= goodn & np.isfinite(ival) & (ival > 1e-9)
    if good.sum() == 0:
        return dict(P=T, degenerate=False, pairs=0, rms=9.0)
    ZA = 1.0 / ival[good]
    Pa = np.stack([(u[good] - cam["cx"]) / cam["f"] * ZA,
                   (cam["cy"] - v[good]) / cam["f"] * ZA, ZA], 1)
    na = nval[good] / np.maximum(np.linalg.norm(nval[good], axis=1, keepdims=True), 1e-9)
    r = np.einsum("ij,ij->i", q[good] - Pa, na)
    keep = np.abs(r) < max_res
    return dict(P=T, degenerate=False, pairs=int(keep.sum()),
                rms=float(np.sqrt(np.mean(r[keep] ** 2))) if keep.any() else 9.0)
    """raycast 结果 → 相机系点云 + 法线。

    🔴 相机系点就是 `(xc·Z, yc·Z, Z)`，**不要再乘 right/up/fwd**。
       世界坐标只在查 TSDF 梯度时用；法向用梯度（解析、比有限差分稳），
       再 `Rᵀ` 旋回相机系，并**统一朝相机**（否则一半点把 ICP 往反方向推）。
    """
    m = rc["hit"] & np.isfinite(rc["depth"])
    Z = rc["depth"][m]
    U = rc["U"][m]
    V = rc["V"][m]
    xc = (U - cam["cx"]) / cam["f"]
    yc = (cam["cy"] - V) / cam["f"]
    p = np.stack([xc * Z, yc * Z, Z], 1)
    C = Twc[:3, 3]
    R = Twc[:3, :3]
    # 相机系 → 世界系：行向量要乘 Rcw = R.T（和 apply_T 一致）
    Pw = p @ R.T + C
    g = tsdf.gradient(Pw)
    # 法向回相机系：n_cam = Rcw·g（列向量）⇒ 行向量 g @ Rcwᵀ = g @ R
    n = g @ R
    flip = np.einsum("ij,ij->i", n, p) > 0
    n[flip] = -n[flip]
    return p, n


# ────────────────────────── 壳厚 / 落图 ──────────────────────────

def shell_thickness(P, k=12, max_n=4000):
    """地图壳厚：每个点用最近 k 个邻居拟合局部平面，取残差绝对值的中位。

    这是"同一面墙被融成几层"的直接度量；点云去重法会给出 2~5 cm，TSDF 应 <1.5 cm。
    """
    from scipy.spatial import cKDTree
    if len(P) < k + 10:
        return 0.0
    if len(P) > max_n:
        sel = np.random.default_rng(0).choice(len(P), max_n, replace=False)
        P = P[sel]
    tree = cKDTree(P)
    d, idx = tree.query(P, k=k)
    nb = P[idx]                                  # (N,k,3)
    c = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c)
    w, v = np.linalg.eigh(cov)
    n = v[:, :, 0]                               # 最小特征向量 = 法线
    res = np.abs(np.einsum("nki,ni->nk", c, n))
    return float(np.median(res))


def save_cloud(pts, path, col=None):
    import cv2
    if len(pts) == 0:
        return
    imgs = []
    for ax, ay, tag in ((0, 2, "top"), (0, 1, "side")):
        a, b = pts[:, ax], pts[:, ay]
        Wd = Hd = 600
        sx = (a - a.min()) / max(1e-6, a.max() - a.min()) * (Wd - 40)
        sy = (b - b.min()) / max(1e-6, b.max() - b.min()) * (Hd - 40)
        im = np.full((Hd, Wd, 3), 18, np.uint8)
        ix = np.clip((sx + 20).astype(int), 0, Wd - 1)
        iy = np.clip((Hd - 20 - sy).astype(int), 0, Hd - 1)
        if col is not None:
            im[iy, ix] = (np.clip(col, 0, 1) * 255).astype(np.uint8)
        else:
            im[iy, ix] = 255
        cv2.putText(im, f"{tag} ({len(pts)} pts)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 200, 255), 1)
        imgs.append(im)
    cv2.imwrite(path, np.hstack(imgs))
    print("  地图俯视/侧视 →", path)


# ────────────────────────── 合成场景的位姿 ──────────────────────────

def orbit_pose(deg, radius=1.0, ycam=0.15):
    th = np.radians(deg)
    C = np.array([radius * np.sin(th), ycam, -radius * np.cos(th)])
    Rcw = om.look_at(C, np.array([0.0, 0.0, 0.0]))
    return C, Rcw


def scene_box(args):
    if args.no_box:
        return None
    if args.two_boxes:
        return [(np.array([0.34, -0.7, -0.22]), np.array([0.60, 0.12, 0.22])),
                (np.array([-0.60, -0.7, -0.20]), np.array([-0.34, 0.35, 0.24]))]
    return (np.array([0.34, -0.7, -0.22]), np.array([0.60, 0.12, 0.22]))


# ────────────────────────── 测试 1：渲染器自检 ──────────────────────────

def test_render(args):
    """真值位姿下相邻帧对应点的 3D 距离。

    采样用**逆深度双线性**：透视相机的 1/Z 在像平面上才是线性的。最近邻采样在
    掠射地面上一像素就能差 2~3 cm，那是采样误差不是渲染误差（文档里两个数都列）。
    """
    n = args.res
    f = 0.85 * n
    cx = cy = (n - 1) * 0.5
    cam = cam_dict(f, cx, cy)
    box = scene_box(args)
    u = np.arange(n)[None, :]
    v = np.arange(n)[:, None]

    def bilin(img, uq, vq):
        u0 = np.floor(uq).astype(int)
        v0 = np.floor(vq).astype(int)
        fu, fv = uq - u0, vq - v0
        u0 = np.clip(u0, 0, n - 2)
        v0 = np.clip(v0, 0, n - 2)
        a, b = img[v0, u0], img[v0, u0 + 1]
        c, e = img[v0 + 1, u0], img[v0 + 1, u0 + 1]
        w = (1 - fu) * (1 - fv) * a + fu * (1 - fv) * b + (1 - fu) * fv * c + fu * fv * e
        return w, (a > 0) & (b > 0) & (c > 0) & (e > 0)

    print(f"== 渲染器自检：{n}²，柱面起伏 {args.lobes} 瓣，{'无箱' if args.no_box else '有箱'} ==")
    for deg in (0.5, 3.0, 10.0):
        C0, R0 = orbit_pose(0)
        C1, R1 = orbit_pose(deg)
        i0 = om.render_scene(C0, R0, f, n, n, k=1.0, lobes=args.lobes, box=box)
        i1 = om.render_scene(C1, R1, f, n, n, k=1.0, lobes=args.lobes, box=box)
        z0 = np.where(i0 > 0, 1.0 / np.maximum(i0, 1e-9), 0.0)
        ok = z0 > 0
        P = np.stack([np.broadcast_to((u - cx) * z0 / f, (n, n))[ok],
                      np.broadcast_to((cy - v) * z0 / f, (n, n))[ok], z0[ok]], 1)
        W = P @ R0 + C0
        Q = (W - C1) @ R1.T
        o = Q[:, 2] > 0.1
        uq = f * Q[:, 0] / np.maximum(Q[:, 2], 1e-9) + cx
        vq = cy - f * Q[:, 1] / np.maximum(Q[:, 2], 1e-9)
        o &= (uq >= 0) & (uq < n - 1) & (vq >= 0) & (vq < n - 1)
        W, uq, vq = W[o], uq[o], vq[o]
        ii, val = bilin(i1, np.clip(uq, 0, n - 1.0001), np.clip(vq, 0, n - 1.0001))
        z1 = np.where(ii > 1e-9, 1.0 / np.maximum(ii, 1e-9), 0.0)
        kp = val & (z1 > 0)
        W, uq, vq, z1 = W[kp], uq[kp], vq[kp], z1[kp]
        W1 = np.stack([(uq - cx) * z1 / f, (cy - vq) * z1 / f, z1], 1) @ R1 + C1
        d = np.linalg.norm(W1 - W, axis=1)
        print(f"  Δ{deg:4.1f}°  对应点 {len(d):6d}  中位 {np.median(d)*1000:7.3f} mm   "
              f"p90 {np.percentile(d, 90)*1000:8.1f} mm   p99 {np.percentile(d, 99)*1000:8.1f} mm")

    # 法线互验：地面理论法线 = Rcw @ (0,1,0)（相机系）
    C, R = orbit_pose(0)
    inv = om.render_scene(C, R, f, n, n, k=1.0, lobes=args.lobes, box=box)
    fr = om.unproject(inv, 1.0, f, cx, cy)
    nf = np.stack([fr["nx"], fr["ny"], fr["nz"]], -1)
    z = fr["z"]
    P = np.stack([np.broadcast_to((u - cx) * z / f, (n, n)),
                  np.broadcast_to((cy - v) * z / f, (n, n)), z], -1)
    W = (P @ R + C).reshape(-1, 3)
    g = np.abs(W[:, 1] + 0.7) < 2e-3
    theo_cam = R @ np.array([0.0, 1.0, 0.0])       # 地面在**相机系**的理论法线
    cos = np.abs(nf.reshape(-1, 3)[g] @ theo_cam)
    print(f"  地面法线互验：{g.sum()} 点  |cos| 中位 {np.median(cos):.6f}  p5 {np.percentile(cos,5):.6f}"
          f"   （1.0 = 完全一致）")
    return 0


# ────────────────────────── 测试 2：绕柱一圈 ──────────────────────────

def run_sequence(tsdf, frames, cam, truth_T, args, log_prefix=""):
    """通用帧到图主循环：raycast(先验) → solveScale → 深度 → ICP → integrate。

    `frames[i]` 是 (inv, color or None)。`truth_T[i]` 只用于算误差，不参与计算。
    """
    n = args.res
    prev_T = truth_T[0].copy()            # 第 0 帧的位姿是世界的 gauge（唯一入图先验）
    s = 1.0 / args.scale_bias             # 冷启动尺度：合成场景的 inv 本来带米制（k=1）
    tsdf.integrate(inv_to_depth(frames[0][0], s), cam, prev_T, stride=args.stride,
                   color=frames[0][1])
    logs = []
    t_all = dict(int_ms=[], ray_ms=[], icp_ms=[])

    for i in range(1, len(frames)):
        inv, color = frames[i]
        # ② 用**旧地图** + 先验位姿问"从这里应该看到什么"
        rc = tsdf.raycast(prev_T, n, n, cam, stride=args.ray_stride)
        t_all["ray_ms"].append(rc["ms"])
        if rc["hits"] < 0.01 * rc["rays"]:
            # 地图没覆盖：不跟踪，只融合（先验就是上一帧位姿）
            T_new = prev_T
            sInfo = None
            tr = None
            depth = inv_to_depth(inv, s)
        else:
            # ③ 尺度锚定（先解尺度，再跟踪 —— 顺序不能反）
            #
            # 🔴 尺度必须**低增益**地往估计值上跟，不能每帧直接取 `s = s_est`。
            #    为什么：s 是从地图 raycast 深度解出来的，而地图又是用 s 建出来的 ——
            #    这是一个**增益 ≈ 1 的正反馈环**。位姿稍微有点误差 ⇒ 尺度被带偏
            #    ⇒ 地图整体缩放 ⇒ 预测深度更偏 ⇒ 尺度更歪。
            #    实测 120 帧：直接赋值时 s 从 1.0 滑到 0.52（或冲到 2.9），位姿误差 177°；
            #    换成 gain=0.35 的低通 + ±5%/帧限幅 + rms 门限之后回到 1.00。
            #    真机上单目尺度的真值本来就不该逐帧抖，所以低通是物理上对的，不是"调参"。
            sInfo = solve_scale(inv, rc["depth_img"])
            if sInfo is not None:
                rms_ok = sInfo["rms"] <= args.scale_rms_max
                if rms_ok:
                    tgt = sInfo["s"]
                    if args.scale_gain >= 1.0:
                        s_new = tgt
                    else:
                        s_new = s * (1.0 + args.scale_gain * (tgt / s - 1.0))
                    lo, hi = s * (1 - args.max_scale_jump), s * (1 + args.max_scale_jump)
                    s = float(np.clip(s_new, lo, hi))
                sInfo["used"] = s
                sInfo["accepted"] = bool(rms_ok)
            depth = inv_to_depth(inv, s)
            # ④ 帧到图 ICP（投影找对应：B 直接落在自己的像素上，没有采样密度偏差）
            B, _, _ = cloud_from_depth(depth, cam, stride=args.icp_stride)
            t_icp = time.perf_counter()
            if args.icp_mode == "projective":
                r = icp_projective(tsdf, rc, cam, prev_T, B, iters=args.icp_iters,
                                   max_res=args.icp_res, huber=args.icp_huber,
                                   edge_cut=args.edge_cut)
            else:
                A, An = cloud_from_raycast(tsdf, rc, cam, prev_T)
                r = icp_point_to_plane(A, An, B, max_dist=args.max_dist, iters=args.icp_iters)
            t_all["icp_ms"].append((time.perf_counter() - t_icp) * 1e3)
            if r is None:
                T_new, tr = prev_T, None
            else:
                tr = r
                dT = r["P"] if not r["degenerate"] else np.eye(4)
                T_new = compose(prev_T, dT)
                # 单帧位移闸门：跑飞时宁可丢这一帧，也不能把它插进地图
                if trans_cm(dT) > args.max_step_cm or rot_deg(dT[:3, :3]) > args.max_step_deg:
                    T_new, tr = prev_T, None
        # ⑤ 更新前的三道闸（这就是"和原始数据比对完再更新"）
        w = None
        if args.gate != "none":
            w = np.ones_like(depth, dtype=np.float32)
            if "edge" in args.gate:
                w *= gate_edge(depth, tsdf.trunc, k=args.gate_k).astype(np.float32)
            if "consist" in args.gate:
                w *= gate_consist(depth, rc["depth_img"], tsdf.trunc, k=args.gate_k).astype(np.float32)
            t_all.setdefault("drop", []).append(float((w == 0).mean()))
        ig = tsdf.integrate(depth, cam, T_new, stride=args.stride, color=color, weight=w)
        t_all["int_ms"].append(ig["ms"])

        g = truth_T[i]
        dt = np.linalg.norm(T_new[:3, 3] - g[:3, 3])
        dr = rot_deg(T_new[:3, :3].T @ g[:3, :3])
        logs.append(dict(i=i, dt=dt, dr=dr, s=s,
                         sraw=None if sInfo is None else sInfo["s"],
                         rms=None if tr is None else tr["rms"],
                         pairs=None if tr is None else tr["pairs"],
                         deg=None if tr is None else rot_deg(tr["P"][:3, :3]),
                         dcm=None if tr is None else trans_cm(tr["P"]),
                         hits=rc["hits"], blocks=tsdf.block_count()))
        prev_T = T_new

    return prev_T, s, logs, t_all


def test_orbit(args):
    n = args.res
    f = 0.85 * n
    cx = cy = (n - 1) * 0.5
    cam = cam_dict(f, cx, cy)
    box = scene_box(args)
    nf = args.frames + 1
    print(f"== 绕柱 {args.frames} 帧 × {args.deg}°（{args.frames*args.deg:.0f}°），"
          f"体素 {args.voxel*100:.1f} cm，{'无箱' if args.no_box else '有箱'}，"
          f"lobes={args.lobes} ==")

    frames, truth = [], []
    for i in range(nf):
        C, Rcw = orbit_pose(args.deg * i)
        inv = om.render_scene(C, Rcw, f, n, n, k=1.0, lobes=args.lobes, box=box)
        inv = (inv * args.scale_bias).astype(np.float32)
        if args.noise > 0:
            rng = np.random.default_rng(7 + i)
            z = np.where(inv > 0, 1.0 / np.maximum(inv, 1e-9), 0)
            z = z + rng.normal(0, args.noise, z.shape) * (z > 0)
            z = np.maximum(z, 0.2)
            inv = np.where(inv > 0, 1.0 / z, 0).astype(np.float32)
        # 🔴 故意造"自信的错值"：让 30% 的帧里有一块区域深度系统性偏 0.6 倍。
        #    这正是真实场景最毒的情况（重复纹理锁到相邻周期、镜面/反光、半透明）：
        #    它**不会**被 ICP 的残差门限发现，因为那一整块是自洽的。
        if args.corrupt_frac > 0 and args.corrupt_from <= i <= args.corrupt_to:
            hh, ww = inv.shape
            y0 = hh // 4
            h1 = y0 + int(hh * 0.3)
            x0 = ww // 4
            x1 = x0 + int(ww * args.corrupt_frac)
            sub = inv[y0:h1, x0:x1]
            sub = np.where(sub > 0, sub * 0.6, sub)     # Z 变大 1.67 倍
            inv[y0:h1, x0:x1] = sub
        frames.append((inv, None))
        truth.append(pose_T(C, Rcw))

    tsdf = Tsdf(voxel=args.voxel, trunc=args.trunc, zmax=6.0)
    t_start = time.perf_counter()
    T_end, s_end, logs, t_all = run_sequence(tsdf, frames, cam, truth, args)
    wall = time.perf_counter() - t_start

    gt = truth[-1]
    dt = np.linalg.norm(T_end[:3, 3] - gt[:3, 3]) * 100
    dr = rot_deg(T_end[:3, :3].T @ gt[:3, :3])
    dts = np.array([lg["dt"] for lg in logs]) * 100
    drs = np.array([lg["dr"] for lg in logs])
    P, Cc = tsdf.extract()
    thick = shell_thickness(P) * 100
    total_deg = max(1e-9, args.frames * args.deg)

    print(f"\n  闭环（走完 {total_deg:.0f}° 回起点）: {dt:.1f} cm / {dr:.2f}°"
          f"   （折合 {dt/total_deg:.4f} cm/°）")
    print(f"  位姿误差中位 {np.median(dts):.2f} cm / {np.median(drs):.2f}°   "
          f"最大 {dts.max():.2f} cm / {drs.max():.2f}°")
    print(f"  地图壳厚（点到局部平面残差中位）: {thick:.2f} cm")
    print(f"  地图: {tsdf.block_count()} 块 / {len(P)} 表面点 / {tsdf.stats['updates']} 体素更新")
    print(f"  尺度: 终值 s={s_end:.4f}（真值应为 {(1/args.scale_bias):.4f}）  "
          f"偏差 {abs(s_end*args.scale_bias-1)*100:.2f}%")
    integ = np.mean(t_all["int_ms"]) if t_all["int_ms"] else 0
    ray = np.mean(t_all["ray_ms"]) if t_all["ray_ms"] else 0
    print(f"  每帧耗时: integrate {integ:.0f} ms   raycast {ray:.0f} ms   "
          f"总墙钟 {wall/args.frames*1000:.0f} ms/帧")
    ok = sum(1 for lg in logs if lg["pairs"] is not None)
    print(f"  跟踪成功 {ok}/{len(logs)} 帧；中位内点 {np.median([lg['pairs'] or 0 for lg in logs]):.0f}")
    if args.dump:
        os.makedirs(args.out_dir, exist_ok=True)
        fn = os.path.join(args.out_dir, f"tsdf_orbit_{args.frames}_{args.deg}deg"
                                        f"{'_nobox' if args.no_box else ''}.png")
        save_cloud(P, fn, Cc if Cc.size else None)
    return 0


# ────────────────────────── 测试 3：真机 dump ──────────────────────────

def read_dump(prefix):
    import cv2
    inv = np.fromfile(prefix + "_inv.f32", dtype="<f4")
    nn = int(round(np.sqrt(len(inv))))
    inv = inv.reshape(nn, nn)
    col = None
    p = prefix + "_in.png"
    if os.path.exists(p):
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is not None:
            if im.shape[0] != nn or im.shape[1] != nn:
                im = cv2.resize(im, (nn, nn), interpolation=cv2.INTER_AREA)
            if im.ndim == 3 and im.shape[2] >= 3:
                col = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return inv, col


def test_real(args):
    pref = sorted(glob.glob(os.path.join(args.dump_dir, "*_inv.f32")))
    if len(pref) < 2:
        print("至少需要 2 帧 dump")
        return 1
    pref = pref[:args.max_frames]
    print(f"== 真机静止场景：{len(pref)} 帧（{os.path.basename(args.dump_dir)}）==")

    frames, size = [], None
    for p in pref:
        inv, col = read_dump(p[:-len("_inv.f32")])
        size = inv.shape[0]
        frames.append((inv.astype(np.float32), col))
    n = size
    f = 0.85 * n
    cx = cy = (n - 1) * 0.5
    cam = cam_dict(f, cx, cy)

    # 真机 inv 是相对量：按"中位深度 2.5 m"定标（README 的约定）。这里只作为冷启动，
    # 之后每帧用地图 raycast 锚定（solveScale）—— 这正是要验证的那条链。
    k0 = 2.5 * np.median(frames[0][0][frames[0][0] > 0])
    s0 = 1.0 / k0
    s_init = s0
    args.noise = 0.0
    args.lobes = 0

    tsdf = Tsdf(voxel=args.voxel, trunc=args.trunc, zmax=6.0)
    # 真机没有真值：第 0 帧位姿就是世界原点（gauge）
    tsdf.integrate(inv_to_depth(frames[0][0], s0), cam, np.eye(4), stride=args.stride,
                   color=frames[0][1])
    prev_T = np.eye(4)
    print(f"  冷启动 s={s0:.4f}（k={k0:.4f} m·inv），体素 {args.voxel*100:.1f} cm")
    print("  帧  命中/射线  scale     s相对   残差mm 内点  δt(cm) δr(°)  累计(cm) 点数")
    for i in range(1, len(frames)):
        inv, col = frames[i]
        rc = tsdf.raycast(prev_T, n, n, cam, stride=args.ray_stride)
        sInfo = solve_scale(inv, rc["depth_img"])
        if sInfo is not None and sInfo["rms"] <= args.scale_rms_max:
            s_new = s0 * (1.0 + args.scale_gain * (sInfo["s"] / s0 - 1.0))
            lo, hi = s0 * (1 - args.max_scale_jump), s0 * (1 + args.max_scale_jump)
            s0 = float(np.clip(s_new, lo, hi))
        s = s0
        depth = inv_to_depth(inv, s)
        B, _, _ = cloud_from_depth(depth, cam, stride=args.icp_stride)
        if args.icp_mode == "projective":
            r = icp_projective(tsdf, rc, cam, prev_T, B, iters=args.icp_iters,
                               max_res=args.icp_res, huber=args.icp_huber,
                               edge_cut=args.edge_cut)
        else:
            A, An = cloud_from_raycast(tsdf, rc, cam, prev_T)
            r = icp_point_to_plane(A, An, B, max_dist=args.max_dist, iters=args.icp_iters)
        if r is None or r["degenerate"]:
            T_new = prev_T
            print(f"  {i:3d}  {rc['hits']:6d}/{rc['rays']:6d}  {s:8.4f}  失败"
                  f"（{'退化' if r and r['degenerate'] else '点数不足/残差太大'}）")
            tsdf.integrate(depth, cam, T_new, stride=args.stride, color=col)
            prev_T = T_new
            continue
        T_new = compose(prev_T, r["P"])
        dt = trans_cm(r["P"])
        dr = rot_deg(r["P"][:3, :3])
        # 🔴 闸门：单帧要求挪超过 12 cm / 12° 基本就是 ICP 跑飞或者帧不连续，
        #    宁可丢这一帧也不能把它插进地图（插进去就是永久污染）。
        gated = dt > args.max_step_cm or dr > args.max_step_deg
        if gated:
            T_new = prev_T
        tsdf.integrate(depth, cam, T_new, stride=args.stride, color=col)
        acc = trans_cm(T_new)
        P, _ = tsdf.extract()
        print(f"  {i:3d}  {rc['hits']:6d}/{rc['rays']:6d}  {s:8.4f}  {s/s_init:7.4f}  "
              f"{r['rms']*1000:6.1f} {r['pairs']:5d} {dt:6.2f} {dr:5.2f}  {acc:6.2f}  {len(P):6d}"
              f"{'  ← 闸门拒绝' if gated else ''}")
        prev_T = T_new

    P, Cc = tsdf.extract()
    print(f"\n  累计漂移 {trans_cm(prev_T):.2f} cm / {rot_deg(prev_T[:3,:3]):.3f}°"
          f"（静止场景，越小越好）")
    print(f"  地图壳厚 {shell_thickness(P)*100:.2f} cm   点数 {len(P)}   块 {tsdf.block_count()}")
    os.makedirs(args.out_dir, exist_ok=True)
    save_cloud(P, os.path.join(args.out_dir, "tsdf_real.png"), Cc if Cc.size else None)
    return 0


# ────────────────────────── 入口 ──────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["render", "orbit", "real"])
    ap.add_argument("--res", type=int, default=320, help="合成场景分辨率（真机按 dump 的 n）")
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--deg", type=float, default=3.0)
    ap.add_argument("--noise", type=float, default=0.0, help="深度噪声 σ（米）")
    ap.add_argument("--corrupt-frac", type=float, default=0.0,
                    help="在指定帧范围里，这个比例的宽度上把深度乘 0.6（模拟重复纹理/反光锁错）")
    ap.add_argument("--corrupt-from", type=int, default=0)
    ap.add_argument("--corrupt-to", type=int, default=10 ** 9)
    ap.add_argument("--gate", default="none", choices=["none", "edge", "consist", "edge+consist"],
                    help="更新前的闸：edge=轮廓边丢、consist=和地图预测比、edge+consist=两道都上")
    ap.add_argument("--gate-k", type=float, default=3.0, help="闸门阈值 = k·μ（μ=截断距离）")
    ap.add_argument("--lobes", type=int, default=5, help="柱面起伏瓣数，0=完美圆柱（ICP 退化）")
    ap.add_argument("--no-box", action="store_true", help="去掉箱子：只剩柱+地，最退化")
    ap.add_argument("--two-boxes", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--trunc", type=float, default=0.10)
    ap.add_argument("--stride", type=int, default=2, help="integrate 像素步长")
    ap.add_argument("--ray-stride", type=int, default=4, help="raycast 像素步长")
    ap.add_argument("--icp-stride", type=int, default=4, help="ICP 源点云像素步长")
    ap.add_argument("--icp-iters", type=int, default=10)
    ap.add_argument("--max-dist", type=float, default=0.10, help="KDTree 对应的最大距离（米）")
    ap.add_argument("--icp-mode", default="projective", choices=["projective", "kdtree"],
                    help="projective=投影找对应（推荐，无采样密度偏差）；kdtree=最近邻")
    ap.add_argument("--icp-res", type=float, default=0.08, help="投影 ICP 的残差门限（米）")
    ap.add_argument("--icp-huber", type=float, default=0.03, help="投影 ICP 的 Huber 阈值（米）")
    ap.add_argument("--edge-cut", type=float, default=0.0,
                    help="深度跳变超过这个相对量就当遮挡边界剔掉（0=不剔，默认关；"
                         "单步精度有改善但闭环更差，见台架结论文档）")
    ap.add_argument("--max-step-cm", type=float, default=12.0, help="单帧平移闸门")
    ap.add_argument("--max-step-deg", type=float, default=12.0, help="单帧旋转闸门")
    ap.add_argument("--scale-bias", type=float, default=1.0,
                    help="把 inv 乘上这个系数，模拟单目尺度错（solveScale 应把它拉回来）")
    ap.add_argument("--max-scale-jump", type=float, default=0.05,
                    help="s 单帧变化限幅（默认 ±5%%，方案 §7 的要求）")
    ap.add_argument("--scale-gain", type=float, default=0.35,
                    help="s 的跟随增益（<1 = 低通；1 = 每帧直接取估计值，会正反馈发散）")
    ap.add_argument("--scale-rms-max", type=float, default=0.05,
                    help="尺度拟合 rms 超过这个（米）就丢弃这次拟合")
    ap.add_argument("--no-scale", action="store_true",
                    help="消融：把尺度钉死不动（隔离出纯帧到图跟踪的漂移）")
    ap.add_argument("--dump", action="store_true", help="落地图 png")
    ap.add_argument("--out-dir", default="out/tsdf")
    ap.add_argument("--dump-dir", default=".tmp/p4")
    ap.add_argument("--max-frames", type=int, default=8)
    a = ap.parse_args()
    if a.no_scale:
        a.scale_gain = 0.0
    if a.test == "render":
        return test_render(a)
    if a.test == "orbit":
        return test_orbit(a)
    return test_real(a)


if __name__ == "__main__":
    sys.exit(main())
