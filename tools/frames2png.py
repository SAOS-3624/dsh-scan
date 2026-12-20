#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""frames2png.py —— 把录制里的 rgb.u16（RGB565 320×320）导成 PNG，肉眼确认场景。"""
import os
import sys

import numpy as np

rec = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(rec, "shots")
ks = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0]
os.makedirs(out, exist_ok=True)
n = 320
raw = np.fromfile(os.path.join(rec, "rgb.u16"), dtype="<u2").reshape(-1, n, n)
print("rgb.u16 帧数 %d" % len(raw))
for k in ks:
    v = raw[k].astype(np.uint32)
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    img = np.stack([r, g, b], -1).astype(np.uint8)
    p = os.path.join(out, "k%04d.png" % k)
    try:
        import cv2
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    except Exception:
        from PIL import Image
        Image.fromarray(img).save(p)
    print(p)
