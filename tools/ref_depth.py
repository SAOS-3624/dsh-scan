#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ref_depth.py —— 拿手机 dump 的**网络输入**在 PC 上重算一遍，和手机的逆深度对拍。

P0 的验收是「深度图和 PC 上同一份 onnx 的输出视觉一致」。这句话要变成数字，
只有一条路：手机把**喂给网络的那 320×320 原图**存下来，PC 用同一份 onnx 重算，
再逐像素比。存成品图是看不出「模型算错」还是「前处理不一致」的。

判据（本工程自定，比"看着一样"硬）：
  · 相对误差中位 < 1e-3（同一套 fp32 权重，只差 SIMD 归约顺序）
  · 相关系数 > 0.999
  · 渲染图上肉眼无差别

用法：
  python tools/ref_depth.py --dump .tmp/pull/1210-224236
  python tools/ref_depth.py --dump <dir> --model D:/Datasets/zipdepth/zipdepth_fp32.onnx
"""
import argparse
import glob
import os
import sys

import numpy as np


def gray(inv, lo_q=0.02, hi_q=0.98):
    """和手机 Heat.render 完全一致的归一化：2%/98% 分位拉伸，近=亮。"""
    lo, hi = np.quantile(inv, lo_q), np.quantile(inv, hi_q)
    if hi <= lo:
        hi = lo + 1e-6
    g = np.clip((inv - lo) / (hi - lo), 0, 1)
    return (g * 255).astype(np.uint8), float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="dump 目录或 <时间戳> 前缀")
    ap.add_argument("--model", default="D:/Datasets/zipdepth/zipdepth_fp32.onnx")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort

    d = a.dump
    if os.path.isdir(d):
        pref = sorted(glob.glob(os.path.join(d, "*_inv.f32")))[-1][: -len("_inv.f32")]
    else:
        pref = d
    f_in, f_inv = pref + "_in.png", pref + "_inv.f32"
    for f in (f_in, f_inv):
        if not os.path.isfile(f):
            sys.exit("缺文件：" + f)

    bgr = cv2.imread(f_in, cv2.IMREAD_COLOR)
    n = bgr.shape[0]
    assert bgr.shape[1] == n, f"输入不是正方形：{bgr.shape}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.transpose(rgb, (2, 0, 1))[None]

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    pred = sess.run(None, {name: x})[0][0, 0]

    phone = np.fromfile(f_inv, dtype="<f4").reshape(n, n)

    diff = np.abs(pred - phone)
    denom = np.maximum(np.abs(pred), 1e-6)
    rel = diff / denom
    corr = float(np.corrcoef(pred.ravel(), phone.ravel())[0, 1])

    print(f"尺寸        {n}×{n}")
    print(f"逆深度      预测 {pred.min():.4f}~{pred.max():.4f} 中位 {np.median(pred):.4f}")
    print(f"           手机 {phone.min():.4f}~{phone.max():.4f} 中位 {np.median(phone):.4f}")
    print(f"最大绝对差   {diff.max():.3e}")
    print(f"平均绝对差   {diff.mean():.3e}")
    print(f"相对误差中位 {np.median(rel):.3e}   P99 {np.percentile(rel, 99):.3e}")
    print(f"相关系数     {corr:.7f}")

    ok = np.median(rel) < 1e-3 and corr > 0.999
    print("结论        " + ("✓ 一致（同一份模型）" if ok else "✗ 不一致 —— 前处理或模型不是同一份"))

    gp, lo1, hi1 = gray(pred)
    gq, lo2, hi2 = gray(phone)
    gap = cv2.cvtColor(np.abs(gp.astype(np.int16) - gq.astype(np.int16)).astype(np.uint8),
                       cv2.COLOR_GRAY2BGR)
    panel = np.hstack([bgr, cv2.cvtColor(gq, cv2.COLOR_GRAY2BGR), cv2.cvtColor(gp, cv2.COLOR_GRAY2BGR), gap])
    # 列标题：输入 | 手机 | PC | 差值×1
    for i, t in enumerate(["input", "phone", "pc", "|diff|"]):
        cv2.putText(panel, t, (i * n + 6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    out = a.out or os.path.join(os.path.dirname(pref), "compare.png")
    cv2.imwrite(out, panel)
    print("对比图      " + out)
    print(f"归一化      手机 p2={lo2:.4f} p98={hi2:.4f} / PC p2={lo1:.4f} p98={hi1:.4f}")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
