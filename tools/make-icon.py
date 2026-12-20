#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""make-icon.py —— 画「扫描」的启动图标（不装 Pillow，纯 zlib 手写 PNG）。

图案 = 深度图的直觉：近处亮、远处暗的同心等深线 + 中心十字准星。
只有第一次构建会用到；产物 res/mipmap-xxhdpi/ic_launcher.png 已随仓库提供。
"""
import os
import struct
import zlib

SIZE = 144
BG = (12, 16, 24)          # 近黑
FAR = (24, 92, 130)        # 远 = 暗青
NEAR = (150, 245, 255)     # 近 = 亮青


def px(x, y):
    cx = cy = (SIZE - 1) / 2.0
    dx, dy = x - cx, y - cy
    r = (dx * dx + dy * dy) ** 0.5 / (SIZE * 0.5)
    # 等深线：半径的三角波，越靠外越暗（远处看不清 = 扫描质量差）
    band = abs(((r * 5.0) % 1.0) - 0.5) * 2.0
    if r > 1.05:
        return BG
    k = max(0.0, 1.0 - r) ** 1.2
    line = (1.0 - band) ** 6
    a = 0.35 + 0.65 * k
    c = [int(BG[i] + (FAR[i] - BG[i]) * a + (NEAR[i] - FAR[i]) * line * k) for i in range(3)]
    # 十字准星
    if (abs(dx) < 1.5 and abs(dy) < SIZE * 0.28) or (abs(dy) < 1.5 and abs(dx) < SIZE * 0.28):
        c = list(NEAR)
    return tuple(max(0, min(255, v)) for v in c)


def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw = bytearray()
    for y in range(SIZE):
        raw.append(0)                       # 每行 filter = None
        for x in range(SIZE):
            raw += bytes(px(x, y))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
           + chunk(b"IEND", b""))
    out = os.path.join(here, "res", "mipmap-xxhdpi", "ic_launcher.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(png)
    print("图标 →", out, len(png), "字节")


if __name__ == "__main__":
    main()
