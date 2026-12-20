#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
录制里的 IMU 到底能不能用：陀螺 vs 几何解出来的转动、加速度计能不能给米制尺度。

为什么需要（回答"要不要把 IMU 喂进深度网络"）：
  · 交接文档说"陀螺方向不可信（夹角中位 96.9°、R² 0.04）"，那是**旧录制**（u16 量化、
    半途开录）上的结论；现在有了 f32 + 从空地图开始的录制，必须重测。
  · 单目深度**没有米制尺度**（`s` 只把中位深度钉成 2.5 m）。而体素 5 cm / 截断 10 cm /
    ICP 门限 10 cm / maxT 5 cm **全是地图米** ⇒ 尺度错 5 倍，这些门限就全错 5 倍。
    唯一能给出**米制**的只有加速度计。所以必须量"它能不能用"。

用法：
    python tools/imu_check.py .tmp/rec/<名字>

输出：
  ① 陀螺：逐帧积分 vs 位姿解出来的转动；48 种轴向映射里最好的那个的 R² / 夹角中位
  ② 加速度计：去掉重力后逐帧速度增量 vs 位姿位移；能不能稳定地给出一个尺度比
依赖：numpy。
"""
import csv
import io
import sys

import numpy as np

PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def rotvec_from_R(R):
    tr = np.trace(R)
    c = np.clip((tr - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-8:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return w * th


def main():
    rec = sys.argv[1]
    rows = list(csv.reader(io.open(rec + "/frames.csv", encoding="utf-8")))
    idx = {h: i for i, h in enumerate(rows[0])}
    data = rows[1:]
    ft = np.array([int(r[idx["tNs"]]) for r in data]) * 1e-9

    def vec(s):
        s = s.strip()
        if s in ("-", ""):
            return None
        return np.array([float(x) for x in s.split()])

    outs = [vec(r[idx["out[16]"]]) for r in data]
    P = np.array([[p[3], p[7], p[11]] for p in outs])
    Rm = [p[:12].reshape(3, 4)[:, :3] for p in outs]

    # ── IMU ──
    gt, gv, at, av = [], [], [], []
    for r in csv.reader(io.open(rec + "/imu.csv", encoding="utf-8")):
        if len(r) < 7 or r[0] == "tNs":
            continue
        t = int(r[0]) * 1e-9
        if r[1] != "NaN" and r[1] != "":
            gt.append(t); gv.append([float(r[1]), float(r[2]), float(r[3])])
        if r[4] != "NaN" and r[4] != "":
            at.append(t); av.append([float(r[4]), float(r[5]), float(r[6])])
    gt, gv = np.array(gt), np.array(gv)
    at, av = np.array(at), np.array(av)
    print("帧 %d（%.1f s，%.1f fps） 陀螺样本 %d（%.0f Hz） 加速度计样本 %d"
          % (len(ft), ft[-1] - ft[0], (len(ft) - 1) / (ft[-1] - ft[0]),
             len(gt), len(gt) / (gt[-1] - gt[0]), len(at)))
    print("时间轴对齐：帧 t0=%.3f 陀螺 t0=%.3f 差 %.3f s"
          % (ft[0], gt[0], ft[0] - gt[0]))

    # ── ① 陀螺 vs 几何转动 ──
    geo, gyr = [], []
    for k in range(len(ft) - 1):
        ta, tb = ft[k], ft[k + 1]
        m = (gt >= ta) & (gt < tb)
        if m.sum() == 0:
            continue
        # 梯形积分：每个样本的权重 = 它到下一个样本的间隔（末样本用 tb 收尾）
        ts = np.concatenate([gt[m], [tb]])
        dt = np.diff(ts)
        w = gv[m]
        wsum = (w * dt[:, None]).sum(0)
        gyr.append(wsum)
        geo.append(rotvec_from_R(Rm[k].T @ Rm[k + 1]))
    geo, gyr = np.array(geo), np.array(gyr)
    print("\n① 陀螺（逐帧积分，弧度）vs 位姿解出来的转动")
    print("   |几何| 中位 %.2f°  |陀螺| 中位 %.2f°"
          % (np.degrees(np.median(np.linalg.norm(geo, axis=1))),
             np.degrees(np.median(np.linalg.norm(gyr, axis=1)))))
    # 不映射（当前做法）时的夹角
    def stat(g):
        a = np.linalg.norm(g, axis=1); b = np.linalg.norm(geo, axis=1)
        ok = (a > 1e-6) & (b > 1e-6)
        cos = (g[ok] * geo[ok]).sum(1) / (a[ok] * b[ok])
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        return np.median(ang), cos.mean()

    m0, c0 = stat(gyr)
    print("   不映射：夹角中位 %.1f°，cos 均值 %.3f" % (m0, c0))
    best = None
    for pi, pm in enumerate(PERMS):
        for sg in range(8):
            s = np.array([1 if ((sg >> j) & 1) == 0 else -1 for j in range(3)])
            g = gyr[:, pm] * s
            m, c = stat(g)
            if best is None or m < best[0]:
                best = (m, c, pi, sg, pm, s)
    print("   48 种轴向映射里最好：perm=%s sign=%s → 夹角中位 %.1f°，cos 均值 %.3f"
          % (best[4], list(best[5]), best[0], best[1]))
    # 最小二乘线性映射（不限于轴置换）
    M, *_ = np.linalg.lstsq(gyr, geo, rcond=None)
    pred = gyr @ M
    r2 = 1 - ((geo - pred) ** 2).sum() / ((geo - geo.mean(0)) ** 2).sum()
    print("   自由 3×3 最小二乘映射 R² = %.3f（1 = 完美；<0.3 = 陀螺方向确实不可用）" % r2)

    # ── ② 加速度计 → 米制尺度 ──
    #
    # 🔴 录的是 TYPE_LINEAR_ACCELERATION（**重力已经去掉**），所以不能减均值当重力。
    # 用"速度增量"比：位姿给的速度变化 |Δv_pose|（地图单位/秒）与加速度计积分 |Δv_imu|（米/秒）
    # 应当只差一个尺度 k（地图米 / 真米）—— **模长与坐标系无关**，所以不需要陀螺轴映射，
    # 也就绕开了"陀螺方向不可用"这个坑。
    print("\n② 加速度计能不能给米制尺度（TYPE_LINEAR_ACCELERATION，已去重力）")
    print("   |a| 中位 %.2f m/s²，p90 %.2f" % (np.median(np.linalg.norm(av, axis=1)),
                                              np.percentile(np.linalg.norm(av, axis=1), 90)))
    dv_imu = []
    for k in range(len(ft) - 1):
        ta, tb = ft[k], ft[k + 1]
        m = (at >= ta) & (at < tb)
        if m.sum() == 0:
            dv_imu.append(np.zeros(3)); continue
        ts = np.concatenate([at[m], [tb]])
        dt = np.diff(ts)
        dv_imu.append((av[m] * dt[:, None]).sum(0))
    dv_imu = np.array(dv_imu)
    v_pose = np.diff(P, axis=0) / np.diff(ft)[:, None]
    dv_pose = np.diff(v_pose, axis=0)
    n = min(len(dv_imu) - 1, len(dv_pose))
    mi = np.linalg.norm(dv_imu[1:1 + n], axis=1)
    mp = np.linalg.norm(dv_pose[:n], axis=1)
    ok = (mi > 0.02) & (mp > 1e-3)
    if ok.sum() > 10:
        k_est = mp[ok] / mi[ok]
        print("   样本 %d  尺度 k=地图米/真米：中位 %.3f，p25 %.3f，p75 %.3f"
              % (ok.sum(), np.median(k_est), np.percentile(k_est, 25), np.percentile(k_est, 75)))
        # 相关性：k 稳不稳
        import numpy as _np
        r = _np.corrcoef(mi[ok], mp[ok])[0, 1]
        print("   |Δv_pose| 与 |Δv_imu| 的相关系数 %.3f（>0.5 才说明加速度计真的跟得住）" % r)
        print("   ⇒ 若 k 稳定，说明「地图米」比真米大 %.1f 倍；体素 5 cm/截断 10 cm/maxT 5 cm 实际是 %.1f/%.1f/%.1f cm"
              % (np.median(k_est), 5 / np.median(k_est), 10 / np.median(k_est), 5 / np.median(k_est)))
    else:
        print("   样本太少（%d），加速度计这一段基本没动" % ok.sum())

    print("\n结论提示：")
    print("  · 陀螺 R² 高 ⇒ 先验方向可用，只是当前轴映射错了（那就把映射改对，比改深度网络便宜得多）；")
    print("  · 陀螺 R² 低 ⇒ 把陀螺喂进深度网络只会把错的旋转灌进深度图；")
    print("  · 尺度比离散度大 ⇒ 加速度计不能直接当米制尺，得靠整段位姿与双积分联合标定。")


if __name__ == "__main__":
    main()
