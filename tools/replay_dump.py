#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
真机 dump 回放台架 —— 把手机上抓下来的 `<时间戳>_inv.f32` 按同一套渲染/TSDF 重算，
给出三个能对上"真机症状"的数字。

为什么要它：`offline_tsdf.py --test orbit/render` 是**合成场景**，几何干净、位姿真值已知，
所以永远是"台架上好好的、真机上歪的"。真机的歪/糊来自 dump 里的真实噪声与真实位姿，
只有把 dump 原样回放才能复现。

输入（同一 `<时间戳>` 前缀的 4 个文件，和 `Dump.java` 落盘的一模一样）：
    <stamp>_inv.f32    float32 逆深度（近=大，行优先，小端）
    <stamp>_meta.txt   key=value：n / s(可选) / pose(可选) / pre_ms / run_ms ...
    <stamp>_in.png     网络输入 RGB（320×320）
    <stamp>_inv.png    逆深度可视化（只用来校验 .f32 的行列/字节序，不参与计算）

复用（**import，不复制**）：
    offline_tsdf.read_dump/inv_to_depth/solve_scale/Tsdf/shell_thickness/cloud_from_depth/
    depth_normals/icp_point_to_plane/apply_T/compose/rot_deg/trans_cm/save_cloud

三项指标 ↔ 真机症状：
    ① 同体素深度差 p50/p90  ←→「表面在抖 / 帧间闪」：视角没动，深度却每帧飘几厘米
    ② 壳厚（TSDF 点云局部残差中位）←→「糊 / 双层壳 / 毛刺」：同一面被融成一层还是几层
    ③ 帧间位姿漂移（δt cm / δr °）←→「地图越走越歪 / 走一圈回不到原点」

用法：
    D:/asr-local/.venv/Scripts/python.exe tools/replay_dump.py --dump-dir .tmp/p4
    ... --dump-dir .tmp/p4 --glob '1210-2248*' --limit 8 --voxel 0.05
"""

import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_tsdf as ot          # 复用渲染 / TSDF / ICP，不复制粘贴
import offline_map as om           # noqa: F401  （ot 里已用，这里显式持有便于换实现）


# ─────────────────────────── 1. 读 dump（先自检） ───────────────────────────

def parse_meta(path):
    """`key=value` 一行一个。缺文件/缺字段都当没有，不许抛。"""
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k.strip().lower()] = v.strip()
    return meta


def _square_n(nbytes):
    """字节数 → 边长（不是整平方就返回 None，宁可报错也别 reshape 出错位数据）。"""
    if nbytes % 4:
        return None
    n = int(round(np.sqrt(nbytes // 4)))
    return n if n * n * 4 == nbytes else None


def _corr(a, b, mask):
    """皮尔逊相关，只在 mask 内算。用来判定"读进来的方向和可视化图对不对得上"。"""
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    if x.size < 100:
        return 0.0
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else 0.0


def load_inv(prefix, log):
    """读 `_inv.f32`，把字节序 / 行列方向 / 量级三件事都自检一遍。

    🔴 三道坑都不许假设：
      1. 字节序：小端读成大端会得到 ~50% 的 NaN/负数 —— 用"有限值比例 + 正值比例"判。
      2. 行列方向：拿 `_inv.png`（同一份数据的可视化）做皮尔逊相关，原样 / 转置 /
         上下翻 / 左右翻 谁更像就是谁。相关差 < 0.05 时不轻易改判（图太小/全平）。
      3. 量级：逆深度应当是"正、0.1~20 量级"。真机 dump 里其实是 **归一化值**（0~1），
         这时必须靠 s 或中位深度锚定，不能直接把 inv 当 Z 用。
    返回 (inv[n,n], 报告 dict)。
    """
    path = prefix + "_inv.f32"
    raw = np.fromfile(path, dtype=np.uint8)
    n = _square_n(raw.size)
    if n is None:
        raise SystemExit(f"{os.path.basename(path)}: 字节数 {raw.size} 不是 4·n²，读法有误，先别算")
    buf = raw.tobytes()

    cand = {}
    for order, tag in (("<f4", "小端"), (">f4", "大端")):
        a = np.frombuffer(buf, dtype=order).reshape(n, n).astype(np.float32)
        fin = float(np.isfinite(a).mean())
        pos = float((a[np.isfinite(a)] > 0).mean()) if fin > 0 else 0.0
        cand[tag] = (a, fin, pos)
    order_tag = max(cand, key=lambda k: cand[k][1] + cand[k][2])
    inv, fin, posv = cand[order_tag]

    # ── 行列方向：和 _inv.png 对相关 ──
    variants = [("原样", inv), ("转置", inv.T), ("上下翻", np.flipud(inv)), ("左右翻", np.fliplr(inv))]
    corrs = {}
    png = prefix + "_inv.png"
    if os.path.exists(png):
        import cv2
        im = cv2.imread(png, cv2.IMREAD_UNCHANGED)
        if im is not None:
            if im.ndim == 3:
                im = cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)
            if im.shape[:2] != (n, n):
                im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
            g = im.astype(np.float32) / 255.0
            mask = np.isfinite(inv) & (inv > 0)
            for name, var in variants:
                corrs[name] = _corr(var, g, mask)
            best = max(corrs, key=lambda k: abs(corrs[k]))
            if best != "原样" and abs(corrs[best]) - abs(corrs["原样"]) > 0.05:
                inv = dict(variants)[best].copy()
                log(f"  ⚠ 行列方向和 _inv.png 对不上，改用「{best}」（相关 {corrs[best]:.3f} vs 原样 {corrs['原样']:.3f}）")
            else:
                log(f"  行列方向：原样（与 _inv.png 相关 {corrs.get('原样', 0):.3f}，"
                    f"转置 {corrs.get('转置', 0):.3f}）")

    vals = inv[np.isfinite(inv)]
    med = float(np.median(vals)) if vals.size else 0.0
    if 0.1 <= med <= 20.0:
        kind = "raw"          # 直接就是 1/Z 量级
    elif 1e-3 <= med < 0.1:
        kind = "norm"         # 归一化逆深度（App 里 DepthFilter 归一化过）⇒ 必须定标
    else:
        kind = "suspicious"
    log(f"  字节序：{order_tag}（有限值 {fin*100:.1f}%，正值 {posv*100:.1f}%），"
        f"n={n}，范围 {np.nanmin(vals):.4f}~{np.nanmax(vals):.4f}，中位 {med:.4f} ⇒ {kind}")
    return inv, dict(n=n, order=order_tag, kind=kind, median=med, corr=corrs)


def load_rgb(prefix, n):
    p = prefix + "_in.png"
    if not os.path.exists(p):
        return None
    import cv2
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.shape[0] != n or im.shape[1] != n:
        im = cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA)
    if im.ndim == 2:
        im = np.stack([im] * 3, -1)
    return cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ─────────────────────────── 2. 尺度 s ───────────────────────────

def frame_quality(fr):
    """和 App 里 `inputOk` 完全同一条判据：亮度 > 22 且 (p98-p2)/p50 > 0.18。

    为什么台架也要这条：真机 dump 里混着一张糊成黑块的废帧（实测 1210-224807 就是），
    拿它去配准会得到"漂了 1.5 m"的假结论。先把废帧挑出来，别让它污染指标。
    """
    inv = fr["inv"]
    pos = inv[inv > 0]
    if pos.size < 100:
        return 0.0, 0.0, False
    p2, p50, p98 = np.percentile(pos, [2, 50, 98])
    spread = float((p98 - p2) / p50) if p50 > 0 else 0.0
    luma = 0.0
    if fr["rgb"] is not None:
        r, g, b = fr["rgb"][:, :, 0], fr["rgb"][:, :, 1], fr["rgb"][:, :, 2]
        luma = float(np.mean(0.299 * r + 0.587 * g + 0.114 * b) * 255.0)
    return luma, spread, bool(luma > 22.0 and spread > 0.18)


def frame_scale(inv, meta, anchor_z, log, tag, s_global=None):
    """这一帧的 s（Z = 1/(s·inv)）。

    优先级：meta 里的 s > `s_global`（同组共用，忠实于 App 的冷启动定标）> 单帧中位深度锚定。
    meta 的 s 也要验一下量级：算出来的中位深度不在 0.2~12 m 就当它不可信，退回锚定。

    🔴 为什么默认同组共用一个 s：单目的尺度是**整段**共有的，App 里也是
       `stitcher.start(1/(2.5·p50))` 定一次之后慢慢跟。逐帧各锚各的等于把
       "帧间尺度差"抹平 —— 那恰恰是真机上"越走越歪/越走越大"的来源之一，抹掉就看不见了。
    """
    s = None
    for k in ("s", "scale", "s_scale"):
        if k in meta:
            try:
                s = float(meta[k])
            except ValueError:
                s = None
            if s is not None and s > 0:
                log(f"  s 来自 meta：{s:.4f}")
                break
            s = None
    med = float(np.median(inv[inv > 0])) if np.any(inv > 0) else 0.0
    if s is not None and med > 0:
        zmed = 1.0 / max(s * med, 1e-12)
        if not (0.2 <= zmed <= 12.0):
            log(f"  ⚠ meta 的 s={s:.4f} 推出中位深度 {zmed:.2f} m，不可信 ⇒ 改用锚定")
            s = None
    if s is None and s_global is not None:
        s = s_global
        log(f"  s 用整组共用值 {s:.4f}")
    if s is None:
        if med <= 0:
            raise SystemExit(f"{tag}: inv 全非正，读错了")
        s = 1.0 / (anchor_z * med)
        log(f"  s 用锚定：中位逆深度 {med:.4f} ⇒ s={s:.4f}（中位深度按 {anchor_z:.1f} m 定标）")
    return s


def meta_pose(meta, tag, log):
    """meta 里如果带位姿（16 个数，行优先的世界←相机），取出来用。没有就 None。"""
    for k in ("pose", "t", "twc", "t_wc", "twc_row"):
        if k not in meta:
            continue
        txt = meta[k].replace(",", " ").replace(";", " ")
        try:
            vals = [float(x) for x in txt.split()]
        except ValueError:
            continue
        if len(vals) == 16:
            T = np.array(vals, dtype=np.float64).reshape(4, 4)
            log(f"  {tag}: meta 带位姿，采用")
            return T
    return None


# ─────────────────────────── 3. 指标计算 ───────────────────────────

def _voxel_key(P, vox):
    """点云 → 体素线性键（±10^5 个体素内不会碰撞；出界就裁，宁可少配几对）。"""
    k = np.floor(P / vox).astype(np.int64)
    np.clip(k, -99999, 99999, out=k)
    return (k[:, 0] * 100000 + k[:, 1]) * 100000 + k[:, 2]


def voxel_depth_diff(Pa, Pb, vox):
    """**指标①**：两帧点云落进同一个体素时，前向深度 Z 的差（米）。

    为什么按体素而不是按像素：像素是"同一条射线"，相机一动就不成立了；
    体素是"同一小块空间"，位姿对齐之后才是同一块表面。两者差值 p50 就是
    TSDF 融合时同一体素里深度观测的散布 —— 它直接决定壳有多厚。
    返回 dict(n=共同体素数, p50/p90=绝对值分位, bias=带符号中位)。
    """
    ka, kb = _voxel_key(Pa, vox), _voxel_key(Pb, vox)
    ua, ia = np.unique(ka, return_inverse=True)
    ub, ib = np.unique(kb, return_inverse=True)
    za = np.bincount(ia, weights=Pa[:, 2], minlength=len(ua)) / np.maximum(
        np.bincount(ia, minlength=len(ua)), 1)
    zb = np.bincount(ib, weights=Pb[:, 2], minlength=len(ub)) / np.maximum(
        np.bincount(ib, minlength=len(ub)), 1)
    common, iaa, ibb = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    if common.size < 50:
        return None
    d = zb[ibb] - za[iaa]
    ad = np.abs(d)
    return dict(n=int(common.size), p50=float(np.median(ad)), p90=float(np.percentile(ad, 90)),
                bias=float(np.median(d)), cover=float(common.size / max(1, len(ua))))


def pair_align(ZA, ZB, cam, args):
    """把 B 帧点云对齐到 A 帧（纯几何，不用 meta）。

    返回 (ICP 结果 dict, (A 点云, B 点云))。结果里的 `P` 就是 T_BA（B→A）。
    A 的法线只用来做 point-to-plane 的残差方向。
    """
    Pa, Va, Ua = ot.cloud_from_depth(ZA, cam, args.stride)
    Na = ot.depth_normals(ZA, cam)[Va, Ua]
    Pb, _, _ = ot.cloud_from_depth(ZB, cam, args.stride)
    if len(Pa) < 300 or len(Pb) < 300:
        return None, None
    r = ot.icp_point_to_plane(Pa, Na, Pb, max_dist=args.max_dist,
                              iters=args.icp_iters, huber=args.icp_huber, min_pairs=300)
    if r is None:
        return None, None
    return r, (Pa, Pb)


# ─────────────────────────── 4. 主流程 ───────────────────────────

def main():
    ap = argparse.ArgumentParser(description="真机 dump 回放台架（三项指标）")
    ap.add_argument("--dump-dir", required=True, help="dump 目录（手机里 pull 出来的）")
    ap.add_argument("--glob", default="*", help="时间戳过滤，如 '1210-2248*'")
    ap.add_argument("--limit", type=int, default=8, help="最多回放几组（默认最早的 8 组）")
    ap.add_argument("--voxel", type=float, default=0.05, help="体素边长（米），和 App 一致")
    ap.add_argument("--trunc", type=float, default=0.10, help="TSDF 截断（米）")
    ap.add_argument("--stride", type=int, default=2, help="点云/融合的像素步长")
    ap.add_argument("--anchor-z", type=float, default=2.5,
                    help="没有 meta s 时的中位深度锚定（米）")
    ap.add_argument("--scale-mode", default="global", choices=["global", "per-frame"],
                    help="global=整组共用一个 s（默认，像 App 冷启动）；per-frame=每帧各自锚定")
    ap.add_argument("--focal-ratio", type=float, default=0.85,
                    help="f = ratio·n（和 offline_tsdf --test real 一致）")
    ap.add_argument("--max-dist", type=float, default=0.30, help="ICP 最近邻门限（米）")
    ap.add_argument("--icp-iters", type=int, default=12)
    ap.add_argument("--icp-huber", type=float, default=0.04)
    ap.add_argument("--rms-max", type=float, default=0.08,
                    help="ICP 残差超过这个（米）就只当参考值。80 mm 已经很烂，"
                         "但真机 dump 常常配不准，门限太严会一个数都给不出")
    ap.add_argument("--no-tsdf", action="store_true", help="跳过指标②（省时间）")
    ap.add_argument("--png", default="", help="可选：把累积点云存成 png（save_cloud）")
    args = ap.parse_args()

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    files = sorted(glob.glob(os.path.join(args.dump_dir, args.glob.strip() + "_inv.f32")))
    if not files:
        raise SystemExit(f"{args.dump_dir} 里没有匹配 {args.glob!r} 的 *_inv.f32")
    files = files[:args.limit]
    stamps = [os.path.basename(f)[:-len("_inv.f32")] for f in files]

    log(f"== 真机 dump 回放：{args.dump_dir} · {len(stamps)} 组 ==")
    log(f"   {', '.join(stamps)}")

    # ── 读 + 自检 ──
    log("\n[1] 数据自检")
    frames = []
    n = None
    for st in stamps:
        pref = os.path.join(args.dump_dir, st)
        log(f"  {st}:")
        inv, rep = load_inv(pref, log)
        if n is None:
            n = rep["n"]
        elif rep["n"] != n:
            log(f"  ⚠ 尺寸 {rep['n']} 和首帧 {n} 不一致，跳过这组")
            continue
        meta = parse_meta(pref + "_meta.txt")
        frames.append(dict(stamp=st, inv=inv, meta=meta, rep=rep, rgb=load_rgb(pref, n)))
    if len(frames) < 1:
        raise SystemExit("没有可用帧")

    cam = ot.cam_dict(args.focal_ratio * n, (n - 1) * 0.5, (n - 1) * 0.5)
    log(f"  相机：f={args.focal_ratio:.2f}·n={cam['f']:.1f}px，主点 {(n-1)/2:.1f}，体素 {args.voxel*100:.1f} cm")

    # ── 质量闸：先挑掉废帧，免得拿它去锚尺度/配准 ──
    log("\n[1b] 输入质量（判据 = App 的 inputOk：luma>22 且 (p98-p2)/p50>0.18）")
    log("     注：dump 里的 inv 已经归一化过，spread 天然 >0.18，实际判别靠 luma + 能不能配准")
    usable = []
    for fr in frames:
        luma, spread, ok = frame_quality(fr)
        log(f"  {fr['stamp']}: luma {luma:.0f}，spread {spread:.2f} ⇒ "
            f"{'可用' if ok else '判废（太暗/太平，不参与指标）'}")
        if ok:
            usable.append(fr)
    if not usable:
        raise SystemExit("所有帧都被质量闸判废，先重拍一组")
    frames = usable

    # ── 每帧定标 ──
    log("\n[2] 每帧尺度 s（Z = 1/(s·inv)）")
    s_global = None
    if args.scale_mode == "global":
        med0 = float(np.median(frames[0]["inv"][frames[0]["inv"] > 0]))
        s_global = 1.0 / (args.anchor_z * med0)
        log(f"  整组共用 s={s_global:.4f}（首帧中位逆深度 {med0:.4f}，中位深度按 {args.anchor_z:.1f} m 定标）")
    for fr in frames:
        fr["s"] = frame_scale(fr["inv"], fr["meta"], args.anchor_z, log, fr["stamp"],
                              s_global if args.scale_mode == "global" else None)
        fr["Z"] = ot.inv_to_depth(fr["inv"], fr["s"])
        z = fr["Z"][np.isfinite(fr["Z"])]
        fr["T_meta"] = meta_pose(fr["meta"], fr["stamp"], log)
        log(f"  {fr['stamp']}: 有效深度 {z.size} px（{z.size/(n*n)*100:.0f}%），"
            f"Z 中位 {np.median(z):.2f} m，p2~p98 {np.percentile(z,2):.2f}~{np.percentile(z,98):.2f} m")

    # ── 相邻帧：指标① + 指标③ ──
    log("\n[3] 相邻帧：同体素深度差（指标①）+ 位姿（指标③）")
    pairs = []
    for i in range(1, len(frames)):
        A, B = frames[i - 1], frames[i]
        log(f"  {A['stamp']} -> {B['stamp']}")
        # 位姿：meta 优先
        T_meta_rel = None
        if A["T_meta"] is not None and B["T_meta"] is not None:
            T_meta_rel = np.linalg.inv(A["T_meta"]) @ B["T_meta"]
            log(f"    meta 位姿 δt={ot.trans_cm(T_meta_rel):.2f} cm δr={ot.rot_deg(T_meta_rel[:3,:3]):.2f}°")
        r, clouds = pair_align(A["Z"], B["Z"], cam, args)
        if r is None:
            log("    ICP 失败（点数不足/找不到对应）⇒ 这一对只报诊断，不进指标")
            pairs.append(dict(i=i, T=None, vd=None, ok=False, rms_mm=float("nan"), dt=0.0,
                              dr=0.0, T_meta=T_meta_rel, diag="ICP 失败（点数不足/退化）"))
            continue
        T = r["P"]
        rms_mm = r["rms"] * 1000
        log(f"    ICP：{r['pairs']} 对，rms {rms_mm:.1f} mm，"
            f"δt {ot.trans_cm(T):.2f} cm，δr {ot.rot_deg(T[:3, :3]):.2f}°"
            f"{'  ⚠ 退化' if r.get('degenerate') else ''}")
        Pa, Pb = clouds
        Pbw = ot.apply_T(T, Pb)
        vd = voxel_depth_diff(Pa, Pbw, args.voxel)
        ok = (not r.get("degenerate")) and rms_mm <= args.rms_max * 1000 and vd is not None
        diag = ""
        if vd is None:
            log("    体素配对不足 50 个 ⇒ 指标① 跳过")
            diag = "体素配对不足 50 个"
        else:
            log(f"    同体素 {vd['n']} 个（覆盖 A 的 {vd['cover']*100:.0f}%）："
                f"|ΔZ| p50 {vd['p50']*1000:.1f} mm / p90 {vd['p90']*1000:.1f} mm，"
                f"带符号中位 {vd['bias']*1000:+.1f} mm")
            if not ok:
                diag = (f"rms {rms_mm:.0f} mm > 门限 {args.rms_max*1000:.0f} mm"
                        f"{'（退化）' if r.get('degenerate') else ''} ⇒ 只算参考值")
        pairs.append(dict(i=i, T=T, vd=vd, ok=ok, rms_mm=rms_mm,
                          dt=ot.trans_cm(T), dr=ot.rot_deg(T[:3, :3]),
                          T_meta=T_meta_rel, diag=diag))

    # ── 汇总 ──
    log("\n[4] 指标汇总")
    # 分两档：rms 过门限的是"可信值"；其余照样给数，但标明里面混着配准误差。
    # （真机 dump 常常不是连拍，硬要求"可信"就一个数都给不出来，反而没法用。）
    good = [p for p in pairs if p["ok"] and p["vd"]]
    ref = [p for p in pairs if (not p["ok"]) and p["vd"]]
    if good:
        p50 = float(np.median([p["vd"]["p50"] for p in good])) * 1000
        p90 = float(np.median([p["vd"]["p90"] for p in good])) * 1000
        log(f"  ① 同视角一致性（可信 {len(good)} 对）：同体素深度差 p50 {p50:.1f} mm / p90 {p90:.1f} mm"
            f"（< 10 mm 算稳；20~40 mm 就是肉眼可见的抖）")
    else:
        log("  ① 同视角一致性（可信对）：0 对 —— 配准残差都超过门限")
    if ref:
        p50 = float(np.median([p["vd"]["p50"] for p in ref])) * 1000
        p90 = float(np.median([p["vd"]["p90"] for p in ref])) * 1000
        rms = float(np.median([p["rms_mm"] for p in ref]))
        log(f"  ① 参考值（{len(ref)} 对，对齐残差 {rms:.0f} mm ⇒ 含配准误差，只能当上界）："
            f"p50 {p50:.1f} mm / p90 {p90:.1f} mm")
    if not good and not ref:
        log("  ① 同视角一致性：一个数都测不出（配准失败/退化/点数不足）"
            " —— 这些 dump 很可能不是同一场景连拍，换一段静止连拍再跑")
    for p in pairs:
        if p["diag"]:
            log(f"     对 {p['i']}：{p['diag']}")

    if pairs:
        got = [p for p in pairs if p["T"] is not None]
        no = len(pairs) - len(got)
        dt = float(np.sum([p["dt"] for p in got]))
        dr = float(np.sum([p["dr"] for p in got]))
        log(f"  ③ 帧间位姿：{len(pairs)} 对里 {len(got)} 对配准成功，累计平移 {dt:.2f} cm / "
            f"旋转 {dr:.2f}°（断链处不累加）。**静止连拍**时这些数就是漂移，应≈0；"
            f"扫场景时它主要反映真实运动")
        if no:
            log(f"     {no} 对配不上（残差过大/退化）—— 这种「跳」在 App 里就是"
                f"「这次没跟住、地图错位」的直接来源")
        if any(p["T_meta"] is not None for p in pairs):
            dev = []
            for p in pairs:
                if p["T_meta"] is None:
                    continue
                e = np.linalg.inv(p["T_meta"]) @ p["T"]
                dev.append((ot.trans_cm(e), ot.rot_deg(e[:3, :3])))
            if dev:
                log(f"     ICP vs meta 位姿：平移差 {np.median([d[0] for d in dev]):.2f} cm / "
                    f"旋转差 {np.median([d[1] for d in dev]):.2f}°（中位）")
    else:
        log("  ③ 帧间位姿：没有可用的相邻对")

    # ── 指标②：壳厚 ──
    if not args.no_tsdf:
        log("\n[5] 指标②：壳厚（同一表面被多帧覆盖时有多厚）")
        # 位姿链。配准失败就**断链**，以断点之后那帧为新原点 —— 只保证"段内"位姿一致。
        # 硬把断掉的链接起来等于把两个不同坐标系叠一起，量出来的厚度全是假的。
        Ts = [np.eye(4)]
        segs = [[0]]
        for i in range(1, len(frames)):
            if pairs[i - 1]["T"] is None:
                Ts.append(np.eye(4))
                segs.append([i])
                log(f"  链在 {frames[i-1]['stamp']} -> {frames[i]['stamp']} 处断了 ⇒ 后者当新原点")
            else:
                Ts.append(ot.compose(Ts[i - 1], pairs[i - 1]["T"]))
                segs[-1].append(i)

        # A) 多帧原始点云并集 —— "不融合、直接叠"的厚度，最直白的"糊"。
        #    TSDF 会把同一体素的观测平均掉，反而看不出帧间分歧；并集看得出来。
        best = max(segs, key=len)
        for seg in segs:
            if len(seg) < 2:
                continue
            pts = []
            for i in seg:
                P, _, _ = ot.cloud_from_depth(frames[i]["Z"], cam, args.stride)
                pts.append(ot.apply_T(Ts[i], P))
            U = np.concatenate(pts, 0)
            tags = "+".join(frames[i]["stamp"][-6:] for i in seg)
            log(f"  A 点云并集 [{tags}]（{len(seg)} 帧，{len(U)} 点）："
                f"局部残差中位 {ot.shell_thickness(U)*100:.2f} cm ← 这就是「糊/毛边」的厚度")
        if all(len(s) < 2 for s in segs):
            log("  A 点云并集：没有任何连续 2 帧能配准，测不了"
                "（这几张大概率不是同视角连拍）")

        # B) 单帧基线：一帧自己的局部残差，不含任何位姿误差 ⇒ 纯噪声下限
        P1, _, _ = ot.cloud_from_depth(frames[0]["Z"], cam, args.stride)
        log(f"  B 单帧基线（{frames[0]['stamp']}）：{len(P1)} 点，"
            f"局部残差中位 {ot.shell_thickness(P1)*100:.2f} cm（纯噪声下限）")

        # C) TSDF 融合后提点：App 里真正长出来的地图（只融最长的一段，别把两套坐标混一起）
        tsdf = ot.Tsdf(voxel=args.voxel, trunc=args.trunc, zmax=6.0)
        for i in best:
            st = tsdf.integrate(frames[i]["Z"], cam, Ts[i], stride=args.stride,
                                color=frames[i]["rgb"])
            log(f"  融合 {frames[i]['stamp']}：光线 {st['rays']}，命中体素 {st['updates']}")
        P, Cc = tsdf.extract()
        tags = "+".join(frames[i]["stamp"][-6:] for i in best)
        if len(P) > 0:
            log(f"  C TSDF 融合 [{tags}]（{len(best)} 帧，块 {tsdf.block_count()}）：{len(P)} 点，"
                f"壳厚 {ot.shell_thickness(P)*100:.2f} cm（< 1.5 cm 算紧）")
            if args.png:
                os.makedirs(os.path.dirname(args.png) or ".", exist_ok=True)
                ot.save_cloud(P, args.png, Cc if np.size(Cc) else None)
        else:
            log("  C TSDF 融合：没提出点云（融合体素太少）")

    if args.png and os.path.exists(args.png):
        log(f"\n点云图 → {args.png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
