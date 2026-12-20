#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""slice_rec.py —— 从一段录制里切出"只保留前 N 帧"的副本，给 Refilter 跑。

为什么要：用户问"全量重建为什么糊成一团"。光讲没用 —— 直接给他一份"前 4 帧 / 8 /
16 / 32 / 74 帧"并排，他自己拖一下就知道是**帧越加越糊**，也就能确认"重建本身是能
出形状的，坏在位姿"。

只拷 Refilter 真正会读的那几个（inv / rawinv / gray / rgb / frames.csv / imu.csv / meta.txt），
按帧截断，raw.yuv 这种大文件不拷。

用法：
    python tools/slice_rec.py <源录制> --n 4 8 16 32 --out-root .tmp/slice
"""
import argparse
import os
import shutil

import numpy as np

FRAME_FILES = {"inv.f32": 410, "rawinv.f32": 410, "gray.u8": 100, "rgb.u16": 200}  # KB/帧@320


def slice_one(src, n, dst):
    os.makedirs(dst, exist_ok=True)
    # frames.csv：表头 + 前 n 行
    lines = open(os.path.join(src, "frames.csv"), encoding="utf-8").read().splitlines()
    with open(os.path.join(dst, "frames.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines[: n + 1]) + "\n")
    # 逐帧二进制：按 float32/uint8/uint16 精确截断（大小 = 帧数 × 每帧字节）
    meta = dict(l.split("=", 1) for l in open(os.path.join(src, "meta.txt"), encoding="utf-8") if "=" in l)
    w = int(meta["w"])
    per = {"inv.f32": w * w * 4, "rawinv.f32": w * w * 4, "gray.u8": w * w, "rgb.u16": w * w * 2}
    for name, b in per.items():
        sp = os.path.join(src, name)
        if not os.path.exists(sp):
            continue
        with open(sp, "rb") as fi, open(os.path.join(dst, name), "wb") as fo:
            fo.write(fi.read(b * n))
    for name in ("imu.csv", "meta.txt"):
        shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    tot = sum(per.values()) * n / 1e6 + 0.3
    print("%-28s 前 %2d 帧（约 %.0f MB）" % (dst, n, tot))
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--n", default="4,8,16,32")
    ap.add_argument("--out-root", default=".tmp/slice")
    a = ap.parse_args()
    for n in [int(x) for x in a.n.split(",") if x.strip()]:
        slice_one(a.src, n, os.path.join(a.out_root, "n%02d" % n))
