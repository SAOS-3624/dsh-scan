#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""deep_pc.py —— 用「PC 上的大模型」替换录制里的单目逆深度，产出与真机同格式的目录。

背景：真机 130mm 的误差主要来自 zipDepth 没有立体结构（手办和它背后的墙被压成同一个深度）。
这里把 inv.f32 换成 Depth-Anything-V2 / MiDaS 的推理结果，其它文件原样照抄，好让 Refilter
照旧跑（不动 src/、不写 map）。

约定（与 tools/sim_rec.py 一致）：
  Z = 1/(s0·inv)，s0 由 Refilter 按 targetZ 反算
  ⇒ inv 只要"与真逆深度成正比"即可，不需要乘 invScale=20000
  这里把所有帧统一乘一个常数，使第 0 帧的 p50(inv) 等于源目录的 p50，
  于是 meta.txt 里原有的 s0 仍然对得上（数值尺度与真机一致，只是结构更准）。

用法：
  python tools/deep_pc.py <源录制目录> --out <.tmp/xxx> [--model da2s|midas] [--frames 0-73]
  python tools/deep_pc.py .tmp/rec/v14/rec-1797163845431 --out .tmp/deep/rec-da2s
  python tools/deep_pc.py .tmp/rec/v14/rec-1797163845431 --out .tmp/deep/rec-midas --model midas --frames 0-73

模型：
  da2s : depth-anything/Depth-Anything-V2-Small-hf（transformers，本地目录 .tmp/deep/ckpt/da2s）
  midas: torch.hub intel-isl/MiDaS MiDaS_small（权重约 80MB，从 github release 拉）
两者输出都是「视差型相对深度」：数值越大越近 ⇒ 直接当 inv 用（不取倒数）。

时序：推理前不翻转、不裁剪朝向；输出按模型给的尺寸算完后**统一 bicubic 缩回 320×320**，
      指标在同一批像素上算。
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DA2S_DIR = os.path.join(ROOT, ".tmp", "deep", "ckpt", "da2s")
COPY_FILES = ("meta.txt", "frames.csv", "gray.u8", "imu.csv")


def parse_frames(s, n):
    out = []
    for part in s.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [k for k in out if 0 <= k < n]


def load_rgb565(path, n, w, h):
    a = np.fromfile(path, dtype="<u2")
    assert a.size == n * w * h, f"rgb.u16 尺寸不对：{a.size} != {n}*{w}*{h}"
    a = a.reshape(n, h, w)
    r = ((a >> 11) & 31).astype(np.uint16) * 255 // 31
    g = ((a >> 5) & 63).astype(np.uint16) * 255 // 63
    b = (a & 31).astype(np.uint16) * 255 // 31
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


class DA2S:
    """Depth-Anything-V2-Small：processor 把图缩到 518×518 长边、保持比例，输出 predicted_depth。"""
    name = "depth-anything/Depth-Anything-V2-Small-hf"
    in_size = "518×518（processor 固定，keep_aspect_ratio）"
    near_is_large = True          # 输出是视差型相对深度：大 = 近

    def __init__(self, dev):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        d = DA2S_DIR if os.path.isdir(DA2S_DIR) else self.name
        self.proc = AutoImageProcessor.from_pretrained(d)
        self.model = AutoModelForDepthEstimation.from_pretrained(d).eval().to(dev)
        self.dev = dev

    def __call__(self, rgb):
        from PIL import Image
        torch = self.torch
        with torch.no_grad():
            inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.dev)
            out = self.model(**inp).predicted_depth          # [1,h',w']，比 518 小一圈
            return out[0].float().cpu().numpy()


class MiDaS:
    """torch.hub MiDaS_small：small_transform 缩到 256×256，输出视差型逆深度。"""
    name = "torch.hub intel-isl/MiDaS + MiDaS_small"
    in_size = "256×256（small_transform）"
    near_is_large = True

    def __init__(self, dev):
        import torch
        self.torch = torch
        self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True).eval().to(dev)
        self.tf = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True).small_transform
        self.dev = dev

    def __call__(self, rgb):
        import cv2
        torch = self.torch
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)       # MiDaS 示例走 cv2 的 BGR
        with torch.no_grad():
            inp = self.tf(img).to(self.dev)
            return self.model(inp)[0].float().cpu().numpy()


def resize_to(pred, h, w):
    import cv2
    return cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def to_inv(pred, near_is_large):
    """转成"数值与 1/Z 成正比"的数组：恒 >0，且方向正确。"""
    p = pred.astype(np.float64)
    if not near_is_large:
        p = 1.0 / np.maximum(p - p.min() + 1e-6, 1e-6)
    p = p - p.min()
    # 相对深度常有 <0 的尾巴（背景），抬到正数地板，避免 Z<=0 被管线当无效像素丢掉
    return np.maximum(p, 1e-3 * np.median(p) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="源录制目录（含 rgb.u16 / inv.f32 / meta.txt）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="da2s", choices=("da2s", "midas"))
    ap.add_argument("--frames", default=None, help="0-73 或 0,20,40；默认全部")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()

    meta = {}
    for line in open(os.path.join(a.src, "meta.txt"), encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            meta[k] = v
    w, h = int(meta.get("w", 320)), int(meta.get("h", 320))
    inv_src = np.fromfile(os.path.join(a.src, "inv.f32"), dtype="<f4")
    n = inv_src.size // (w * h)
    inv_src = inv_src.reshape(n, h, w)
    rgb = load_rgb565(os.path.join(a.src, "rgb.u16"), n, w, h)
    frames = parse_frames(a.frames, n) if a.frames else list(range(n))

    dev = "cpu" if a.cpu else ("cuda" if __import__("torch").cuda.is_available() else "cpu")
    M = DA2S(dev) if a.model == "da2s" else MiDaS(dev)

    import torch
    preds, ts = [], []
    for i, k in enumerate(frames):
        t = time.time()
        preds.append(resize_to(M(rgb[k]), h, w))
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append((time.time() - t) * 1000.0)
        print(f"  [{i+1}/{len(frames)}] k={k} {ts[-1]:.1f}ms", end="\r" if i + 1 < len(frames) else "\n")
    # 第一帧含 cudnn 选算法/显存分配，不计入均值
    per_frame_ms = float(np.median(ts[1:])) if len(ts) > 1 else ts[0]

    invs = np.stack([to_inv(p, M.near_is_large) for p in preds])
    # 统一尺度：把第一帧的 p50 对齐源目录同一帧，meta 里的 s0 才对得上
    ref_src = float(np.median(inv_src[frames[0]][inv_src[frames[0]] > 0]))
    ref_new = float(np.median(invs[0]))
    invs = (invs * (ref_src / ref_new)).astype(np.float32)

    os.makedirs(a.out, exist_ok=True)
    for f in COPY_FILES:
        s = os.path.join(a.src, f)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(a.out, f))
    invs.astype("<f4").tofile(os.path.join(a.out, "inv.f32"))
    invs.astype("<f4").tofile(os.path.join(a.out, "rawinv.f32"))

    # 便于人工核查：这套 inv 到底是多少帧
    with open(os.path.join(a.out, "README-deep.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"model={M.name}\ninput={M.in_size}\nframes={len(frames)} ({a.frames or 'all'})\n"
                 f"perFrameMs={per_frame_ms:.1f}\nscale={ref_src/ref_new:.6g}\n"
                 f"note=inv/rawinv 为该模型输出重标定后的逆深度（大=近），其它文件从 {a.src} 原样复制\n")

    f = invs
    print(f"模型        {M.name}")
    print(f"输入尺寸    {M.in_size}")
    print(f"单帧耗时    {per_frame_ms:.1f} ms（{dev}）")
    print(f"尺度        p50(inv)={np.median(f):.5f}（对齐源帧 {frames[0]} 的 {ref_src:.5f}）")
    print(f"输出        {len(frames)} 帧 → {a.out}/inv.f32（大=近，与源同量级）")


if __name__ == "__main__":
    sys.exit(main())
