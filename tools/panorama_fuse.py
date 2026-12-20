#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""panorama_fuse.py —— **绕开 TSDF/ICP** 的纯旋转全景融合（判定"多视到底能不能行"）。

原理（纯旋转下成立，不需要平移）：
    相机只有旋转 R 时，某物点在相机 k 里沿射线 r_k、距离 Z；在相机 0 里它就在射线 R·r_k 上，
    **距离仍然是 Z**。所以把每帧的 (射线 → 深度/颜色) 按 R 投到第 0 帧的像素网格上，
    同一像素的多个观测**必须给出同一个深度**。取中值即融合，全程不碰位姿求解、不碰体素。

这一步的意义：管线里 `跳·咬不住` 有几十帧，说不清是"数据不成立"还是"ICP 不会做"。
这里把 ICP 完全拿掉 —— 如果融合出来是一张干净的深度图，那问题在 ICP；
如果还是一团，那就是深度本身跨帧不一致。

用法：
    python tools/panorama_fuse.py <录制> --rot <image_chain 出来的录制> \
        --out <前缀> [--calib <calib_inv 出来的录制>] [--minobs 2]
输出：<前缀>-front.png（第 0 帧视角）、<前缀>-iso.png（3D 斜视）、<前缀>.npy（融合后的深度）
"""
import argparse
import os

import numpy as np


def load_meta(rec):
    meta = dict(l.split("=", 1) for l in open(os.path.join(rec, "meta.txt"), encoding="utf-8") if "=" in l)
    return meta, int(meta["w"]), float(meta.get("f", 287.5)), \
        float(meta.get("cx", (int(meta["w"]) - 1) / 2)), float(meta.get("cy", (int(meta["w"]) - 1) / 2)), \
        float(meta.get("s0", 0))


def read_rots(rec, col=3):
    import csv
    rows = list(csv.reader(open(os.path.join(rec, "frames.csv"), encoding="utf-8")))
    out = []
    for row in rows[1:]:
        try:
            v = row[col].split()
            out.append(np.array([float(x) for x in v], float).reshape(4, 4)[:3, :3] if len(v) == 16 else np.eye(3))
        except Exception:
            out.append(np.eye(3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--rot", required=True, help="带正确旋转的录制（image_chain 产物）")
    ap.add_argument("--calib", default="", help="带标定后 inv 的录制（calib_inv 产物）；不给就用原 inv")
    ap.add_argument("--out", default=".tmp/ab/panorama")
    ap.add_argument("--minobs", type=int, default=2)
    ap.add_argument("--views", default="")
    a = ap.parse_args()
    import cv2
    import review_html as rv
    import cloud_png as cp

    meta, n, f, cx, cy, s0 = load_meta(a.rec)
    invrec = a.calib or a.rec
    inv = np.fromfile(os.path.join(invrec, "inv.f32"), dtype="<f4").reshape(-1, n, n).astype(np.float32)
    # 🔴 **尺度和 Refilter 用同一套**：s0 = 1/(targetZ·p50(inv))，不是直接读 meta 的 s0。
    #    ZoeDepth 的 inv 已经是 1/米，meta 里却还留着 zipdepth 的 s0=20.27 ⇒ 直接乘会把
    #    深度算成 0.09 m（实测踩到）。有 targetZ 就按它反算，否则才退回 meta.s0。
    tz = float(meta.get("targetZ", 0) or 0)
    if tz > 0:
        p50 = float(np.median(inv[inv > 0]))
        if p50 > 0:
            s0 = 1.0 / (tz * p50)
            print("  尺度：targetZ=%.3f · p50(inv)=%.5f ⇒ s0=%.4f（覆盖 meta 的 %.4f）"
                  % (tz, p50, s0, float(meta.get("s0", 0) or 0)))
    rgb = np.fromfile(os.path.join(a.rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n)
    Rs = read_rots(a.rot)
    nf = min(inv.shape[0], len(Rs))

    v, u = np.mgrid[0:n, 0:n]
    ray = np.stack([(u - cx) / f, -(v - cy) / f, np.ones((n, n))], -1).reshape(-1, 3)

    # 累加器：每个 frame-0 像素收集所有观测的深度与颜色
    Zs = [[] for _ in range(n * n)]
    Cs = [[] for _ in range(n * n)]
    for k in range(nf):
        Z = np.where(inv[k].ravel() > 1e-6, 1.0 / (s0 * np.maximum(inv[k].ravel(), 1e-9)), 0.0)
        ok = Z > 0.05
        if ok.sum() < 100:
            continue
        r0 = ray @ Rs[k].T                     # 该射线在第 0 帧相机系里的方向
        z = r0[:, 2]
        uu = f * r0[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + cx
        vv = cy - f * r0[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z)
        sel = ok & (z > 1e-6) & (uu >= 0) & (uu < n) & (vv >= 0) & (vv < n)
        if not sel.any():
            continue
        xi = np.clip(np.round(uu[sel]).astype(int), 0, n - 1)
        yi = np.clip(np.round(vv[sel]).astype(int), 0, n - 1)
        idx = yi * n + xi
        c565 = rgb[k].ravel()[sel].astype(np.int32)
        r = ((c565 >> 11) & 0x1F) * 255 // 31
        g = ((c565 >> 5) & 0x3F) * 255 // 63
        b = (c565 & 0x1F) * 255 // 31
        for i, zz, rr, gg, bb in zip(idx, Z[sel], r, g, b):
            Zs[i].append(zz)
            Cs[i].append((rr, gg, bb))

    Zf = np.zeros(n * n, np.float32)
    Cf = np.zeros((n * n, 3), np.uint8)
    nobs = np.zeros(n * n, np.int16)
    for i in range(n * n):
        if len(Zs[i]) >= a.minobs:
            Zf[i] = float(np.median(Zs[i]))
            c = np.array(Cs[i], np.float32).mean(0)
            Cf[i] = np.clip(c, 0, 255).astype(np.uint8)
            nobs[i] = len(Zs[i])
    cov = float((Zf > 0).mean())
    print("融合：%d 帧 → 覆盖 %.0f%%  观测数中位 %d  深度 中位 %.2f m  p2/p98 %.2f/%.2f"
          % (nf, 100 * cov, int(np.median(nobs[nobs > 0])) if (nobs > 0).any() else 0,
             float(np.median(Zf[Zf > 0])), float(np.percentile(Zf[Zf > 0], 2)),
             float(np.percentile(Zf[Zf > 0], 98))))

    np.save(a.out + ".npy", Zf.reshape(n, n))
    # 第 0 帧视角：把融合深度当图看（左：参考照片 右：融合深度着色）
    zz = Zf[Zf > 0]
    hm = cv2.applyColorMap(np.clip((Zf - zz.min()) / max(1e-6, zz.max() - zz.min()) * 255, 0, 255)
                           .astype(np.uint8).reshape(n, n), cv2.COLORMAP_TURBO)
    hm[Zf.reshape(n, n) <= 0] = 0
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    ref = rv.frame_rgb(a.rec, 0)
    front = np.hstack([ref, np.full((n, 6, 3), 40, np.uint8), hm])
    # 用融合深度 + 融合颜色做一张点云（第 0 帧视角 → 3D）
    m = Zf > 0
    X = (u.ravel()[m] - cx) / f * Zf[m]
    Y = -(v.ravel()[m] - cy) / f * Zf[m]
    P = np.stack([X, Y, Zf[m]], 1)
    lo, hi = P.min(0), P.max(0)
    cen = (lo + hi) / 2
    rad = 0.5 * float(np.linalg.norm(hi - lo))
    H0 = 500
    sc = H0 / front.shape[0]
    front_r = cv2.resize(front, (int(front.shape[1] * sc), H0), interpolation=cv2.INTER_AREA)
    tiles = [cv2.cvtColor(front_r, cv2.COLOR_RGB2BGR)]
    for ang, elev in ((25, 18), (0, 0)):
        img, _ = cp.render(P, Cf[m].astype(np.float32), cen, rad, ang, elev, 500, 2, True)
        tiles.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    out = np.hstack([tiles[0], np.full((500, 8, 3), 40, np.uint8), tiles[1],
                     np.full((500, 8, 3), 40, np.uint8), tiles[2]])
    cv2.imwrite(a.out + "-3up.png", out)
    print("→ %s-3up.png（左：参考照片+融合深度 中/右：点云斜视/正视）  %s.npy" % (a.out, a.out))


if __name__ == "__main__":
    main()
