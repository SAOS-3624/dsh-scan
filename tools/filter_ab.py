#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""filter_ab.py —— 在 PC 上复现手机那套「去闪」，肉眼检查它到底平滑了什么、保住了什么。

为什么要在 PC 上再写一遍：手机上只能看到最终结果，改参数要重编重装。这里用同一份
输入帧、同一套公式（引导滤波 r/eps 完全一致），几秒就能扫一遍参数。

用法：
  python tools/filter_ab.py --dump .tmp/pull3/1210-224846 --r 4 --eps 1e-3
"""
import argparse
import glob
import os
import sys

import numpy as np


def gray_norm(inv, lo_q=0.02, hi_q=0.98):
    lo, hi = np.quantile(inv, lo_q), np.quantile(inv, hi_q)
    if hi <= lo:
        hi = lo + 1e-6
    u = np.clip((inv - lo) / (hi - lo), 0, 1)
    return u, float(lo), float(hi)


def guided(u, guide, r, eps):
    """和 DepthFilter.guide() 完全一致：q = a·I + b，a/b 由 box filter 求局部线性系数。"""
    import cv2
    k = (2 * r + 1, 2 * r + 1)
    meanI = cv2.boxFilter(guide, -1, k, borderType=cv2.BORDER_REPLICATE)
    meanP = cv2.boxFilter(u, -1, k, borderType=cv2.BORDER_REPLICATE)
    corrI = cv2.boxFilter(guide * guide, -1, k, borderType=cv2.BORDER_REPLICATE)
    corrP = cv2.boxFilter(guide * u, -1, k, borderType=cv2.BORDER_REPLICATE)
    a = (corrP - meanI * meanP) / (corrI - meanI * meanI + eps)
    b = meanP - a * meanI
    q = cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REPLICATE) * guide + \
        cv2.boxFilter(b, -1, k, borderType=cv2.BORDER_REPLICATE)
    return np.clip(q, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", default="D:/Datasets/zipdepth/zipdepth_fp32.onnx")
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort

    d = a.dump
    pref = sorted(glob.glob(os.path.join(d, "*_inv.f32")))[-1][: -len("_inv.f32")] \
        if os.path.isdir(d) else d
    bgr = cv2.imread(pref + "_in.png")
    n = bgr.shape[0]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inv = sess.run(None, {sess.get_inputs()[0].name: np.transpose(rgb, (2, 0, 1))[None]})[0][0, 0]

    u, lo, hi = gray_norm(inv)
    guide = (rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114).astype(np.float32)
    q = guided(u, guide, a.r, a.eps)

    # 同一套归一化的灰度图：原始 | 滤波后 | 二者之差放大 3 倍
    g0 = (u * 255).astype(np.uint8)
    g1 = (q * 255).astype(np.uint8)
    gd = np.clip(np.abs(g0.astype(np.int16) - g1.astype(np.int16)) * 3, 0, 255).astype(np.uint8)

    panel = np.hstack([bgr,
                       cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR),
                       cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR),
                       cv2.cvtColor(gd, cv2.COLOR_GRAY2BGR)])
    for i, t in enumerate(["input", "raw inv", f"guided r={a.r} eps={a.eps:g}", "|diff|x3"]):
        cv2.putText(panel, t, (i * n + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    out = a.out or os.path.join(os.path.dirname(pref), "filter_ab.png")
    cv2.imwrite(out, panel)

    # 客观量：滤波前后相邻像素差的均值（越小越"平"），以及梯度分布的 P95（看边界还在不在）
    def grad(x):
        gx = np.abs(np.diff(x, axis=1))
        gy = np.abs(np.diff(x, axis=0))
        return float(np.mean(gx)) + float(np.mean(gy)), float(np.percentile(gx, 99))

    m0, p0 = grad(g0.astype(np.float32))
    m1, p1 = grad(g1.astype(np.float32))
    print(f"尺寸 {n}×{n}  归一化区间 {lo:.4f}~{hi:.4f}")
    print(f"相邻像素平均差  {m0:.2f} → {m1:.2f}（降 {100 * (1 - m1 / m0):.0f}%）")
    print(f"梯度 P99        {p0:.1f} → {p1:.1f}（边界保留 {100 * p1 / p0:.0f}%）")
    print("对比图 " + out)


if __name__ == "__main__":
    sys.exit(main())
