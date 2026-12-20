#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""deep_metric.py —— 用**度量深度**模型（输出就是米）替换录制里的深度。

为什么：几何能做的已经全做完了（PnP 位姿 1px/90% 内点、管线完美深度 6.2 mm），
剩下唯一的自由量是"深度的逐帧绝对尺度"。相对/视差模型（zipdepth、DA2、MiDaS）天然给不出米，
逐帧尺度自由 ⇒ 无论怎么标定都不可辨识。**度量模型直接消掉这个自由度。**

候选（都是 metric、不需外部尺度）：
    zoe    Intel/zoedepth-nyu-kitti   （NYU 室内，输出米）
    pro    apple/DepthPro-hf          （输出米）

产出与真机同格式的录制目录：`inv.f32 = 1/Z_米`，并把 `meta.txt` 的 `targetZ` 改成
该帧中位深度的真值（让 Refilter 反算出的 s0 ≈ 1，于是重建出来的就是米）。

用法：
    python tools/deep_metric.py <源录制> --out <新目录> [--model zoe|pro] [--frames 0-73]
"""
import argparse
import csv
import os
import shutil
import time

import numpy as np


def frames_from(obj, nf):
    out = list(range(nf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="zoe", choices=["zoe", "pro"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--size", type=int, default=0, help="强制输入边长（0 = 用模型的默认）")
    ap.add_argument("--repo", default="", help="本地模型目录或 HF repo id（优先于 --model）")
    a = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    meta = dict(l.split("=", 1) for l in open(os.path.join(a.rec, "meta.txt"), encoding="utf-8") if "=" in l)
    n = int(meta["w"])
    rgb = np.fromfile(os.path.join(a.rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n)
    nf = rgb.shape[0]
    end = nf if a.end < 0 else min(nf, a.end)
    ks = list(range(a.start, end))

    repo = a.repo or ("Intel/zoedepth-nyu-kitti" if a.model == "zoe" else "apple/DepthPro-hf")
    cls = AutoModelForDepthEstimation
    print("加载 %s …" % repo)
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(repo)
    model = cls.from_pretrained(repo, torch_dtype=torch.float32).eval().cuda()
    print("  完成 %.1fs · 参数 %.1fM" % (time.time() - t0, sum(p.numel() for p in model.parameters()) / 1e6))

    def to_rgb(k):
        v = rgb[k].astype(np.int32)
        r = ((v >> 11) & 0x1F) * 255 // 31
        g = ((v >> 5) & 0x3F) * 255 // 63
        b = (v & 0x1F) * 255 // 31
        return np.stack([r, g, b], -1).astype(np.uint8)

    inv = np.zeros((nf, n, n), np.float32)
    met = np.zeros((nf, n, n), np.float32)
    tm = []
    for i, k in enumerate(ks):
        img = Image.fromarray(to_rgb(k))
        inp = proc(images=img, return_tensors="pt")
        if a.size > 0:
            import torch.nn.functional as F
            x = inp["pixel_values"]
            inp["pixel_values"] = F.interpolate(x, size=(a.size, a.size), mode="bicubic",
                                                align_corners=False)
        inp = {k2: (v.cuda() if hasattr(v, "cuda") else v) for k2, v in inp.items()}
        with torch.no_grad():
            tt = time.time()
            out = model(**inp)
            Z = out.predicted_depth
            Z = torch.nn.functional.interpolate(Z[:, None], size=(n, n), mode="bicubic",
                                                align_corners=False)[0, 0].float().cpu().numpy()
        tm.append(time.time() - tt)
        Z = np.where(np.isfinite(Z) & (Z > 0.02), Z, 0.0).astype(np.float32)
        met[k] = Z
        inv[k] = np.where(Z > 0, 1.0 / np.maximum(Z, 1e-3), 0.0)
        if i % 10 == 0 or i == len(ks) - 1:
            zz = Z[Z > 0]
            print("  k=%-3d  深度 中位 %.2f m  p2/p98 %.2f/%.2f m  (%.0f ms)"
                  % (k, np.median(zz), np.percentile(zz, 2), np.percentile(zz, 98), 1000 * tm[-1]))

    out = a.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    for fn in ("frames.csv", "gray.u8", "imu.csv", "rgb.u16"):
        p = os.path.join(a.rec, fn)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(out, fn))
    np.save(os.path.join(out, "depth-metric.npy"), met)
    inv.tofile(os.path.join(out, "inv.f32"))
    inv.tofile(os.path.join(out, "rawinv.f32"))
    # targetZ 设成第 0 帧中位深度（米）⇒ Refilter 反算 s0≈1，重建出来的就是米
    k0 = ks[0]
    tz = float(np.median(met[k0][met[k0] > 0]))
    with open(os.path.join(out, "meta.txt"), "w", encoding="utf-8", newline="\n") as fh:
        for kk, vv in meta.items():
            if kk == "targetZ":
                fh.write("targetZ=%.4f\n" % tz)
            else:
                fh.write("%s=%s\n" % (kk, vv))
    with open(os.path.join(out, "README-metric.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("model=%s\nframes=%d..%d\ntargetZ(median depth of k%d)=%.4f m\n"
                 "单帧 %.0f ms\n" % (repo, ks[0], ks[-1], k0, tz, 1000 * np.mean(tm)))
    print("\n→ %s  targetZ=%.3f m（真实米）· 单帧平均 %.0f ms" % (out, tz, 1000 * np.mean(tm)))


if __name__ == "__main__":
    main()
