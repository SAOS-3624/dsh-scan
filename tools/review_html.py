#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""review_html.py —— 给**人**看的重建审核页（不是给算法看的）。

为什么另起一个而不是改 cloud_html.py：cloud_html 是"通用点云查看器"（俯仰轨道 + 固定
点大小），它有两个让人看不懂的地方：

  ① **视角对不上视频**。cloud_html 默认 yaw=-0.6 / pitch=0.35，相机绕到场景外面斜着看，
     用户第一眼没法把这一坨和手机里那段视频联系起来。
     ⇒ 这里默认「**相机视角**」：世界坐标系本来就是第 0 帧的相机系，直接
        u = f·x/z + cx、v = cy − f·y/z 就是"站在拍第 0 帧那个位置看到的画面"。
  ② **点画成固定 1~2 px，表面被栅格化成径向摩尔纹**，看着像星芒、像噪声。
     ⇒ 这里按**每个体素在屏幕上的真实尺寸**铺（一个 2 cm 体素在 0.66 m 处 ≈ 8 px），
        表面就是实心的，形状立刻能认出来；再配软 z-buffer，遮挡关系是对的。

另外两件事：
  · **手势全接管**：`touch-action:none` + `overscroll-behavior:none` + wheel/gesture
    一律 preventDefault，且单指转、双指缩放/平移自己算 —— 不触发浏览器的翻页/缩放/回退。
  · 右上角放「你拍的 / 重建同角度」一对小图，**不用拖拽也能判断像不像**。

用法：
    python tools/review_html.py <map.bin> --rec <录制目录> --poses <pose.csv> \
        [--compare 对照.bin] [--label 对照名] [--frames 0,40,60] [--minw 2] [--out x.html]
"""
import argparse
import base64
import io
import json
import struct

import numpy as np

import preview_png as pv

BVOX = 512


# ───────────────────────────── 数据 ─────────────────────────────
def load(path, minw=2, sdf_gate=0.35):
    """读 DSHMAP2 → (点, 权重, RGB)。🔴 颜色必须在 int32 上算，uint8*255 会溢出。"""
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W, C = [], [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0 * trunc
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8).astype(np.float32)
            f.read(BVOX)
            cc = None
            if v2:
                c565 = np.frombuffer(f.read(BVOX * 2), dtype=">u2").astype(np.int32)
                r = ((c565 >> 11) & 0x1F) * 255 // 31
                g = ((c565 >> 5) & 0x3F) * 255 // 63
                b = (c565 & 0x1F) * 255 // 31
                cc = np.stack([r, g, b], 1).astype(np.uint8)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (np.abs(sdf) < sdf_gate * trunc) & (w >= minw)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel, (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1))
            W.append(w[keep])
            C.append(cc[keep] if cc is not None else np.full((int(keep.sum()), 3), 190, np.uint8))
        if not P:
            raise SystemExit("没有点")
        return (np.concatenate(P).astype(np.float64), np.concatenate(W),
                np.concatenate(C), voxel, trunc)


def read_frames_csv(rec):
    import csv
    return list(csv.reader(open(rec + "/frames.csv")))[1:]


def frame_rgb(rec, k, n=320):
    raw = np.fromfile(rec + "/rgb.u16", dtype="<u2")
    raw = raw.reshape(-1, n, n)[k].astype(np.int32)
    r = ((raw >> 11) & 0x1F) * 255 // 31
    g = ((raw >> 5) & 0x3F) * 255 // 63
    b = (raw & 0x1F) * 255 // 31
    return np.stack([r, g, b], -1).astype(np.uint8)


def splat_png(P, C, pose, voxel, n=320, f=287.5, zmax=3.0):
    """从位姿 pose 看过去，按"一个体素在屏幕上的真实大小"铺点（软 z-buffer）。"""
    c = (n - 1) / 2
    Ti = np.linalg.inv(pose)
    Q = (Ti @ np.append(P, np.ones((len(P), 1)), 1).T).T[:, :3]
    Z = Q[:, 2]
    m = (Z > 0.05) & (Z < zmax)
    Q, Cc, Z = Q[m], C[m], Z[m]
    u = np.round(f * Q[:, 0] / Z + c).astype(int)
    v = np.round(-f * Q[:, 1] / Z + c).astype(int)        # 🔴 cy − f·Y/Z
    half = np.clip(np.round(0.5 * f * voxel / Z).astype(int), 0, 20)
    img = np.zeros((n, n, 3), np.uint8)
    zb = np.full((n, n), 1e9)
    for i in np.argsort(-Z):
        a, b = half[i], half[i] + 1
        u0, u1 = max(0, u[i] - a), min(n, u[i] + b)
        v0, v1 = max(0, v[i] - a), min(n, v[i] + b)
        if u0 >= u1 or v0 >= v1:
            continue
        sl = zb[v0:v1, u0:u1]
        msk = Z[i] < sl
        img[v0:v1, u0:u1][msk] = Cc[i]
        sl[msk] = Z[i]
    cov = float((zb < 1e8).mean())
    return img, cov


def png_b64(arr):
    try:
        import cv2
        ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        data = buf.tobytes()
    except Exception:
        from PIL import Image
        bio = io.BytesIO()
        Image.fromarray(arr).save(bio, format="PNG")
        data = bio.getvalue()
    return "data:image/png;base64," + base64.b64encode(data).decode()


# ───────────────────────────── 页面 ─────────────────────────────
HTML = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark;
          --bg:#0e1218; --pan:#151b24; --line:#2a3441; --fg:#e6edf3; --dim:#8b98a8; --acc:#4da3ff; }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--fg); overflow:hidden;
              overscroll-behavior:none;   /* 别让浏览器接管滚动/下拉刷新 */
              font:13px/1.55 -apple-system,"Segoe UI",system-ui,"Microsoft YaHei",sans-serif;
              -webkit-user-select:none; user-select:none; -webkit-tap-highlight-color:transparent; }
  #cv { position:fixed; inset:0; width:100%; height:100%; display:block;
        touch-action:none;             /* 关键：所有触摸都归我们 */
        cursor:grab; image-rendering:pixelated; }
  #cv.drag { cursor:grabbing; }
  .pan { position:fixed; background:var(--pan); border:1px solid var(--line);
         border-radius:10px; padding:10px 12px; }
  #hud { left:12px; top:12px; max-width:330px; }
  #hud h1 { font-size:14px; margin:0 0 6px; font-weight:650; }
  #hud .kv { display:flex; justify-content:space-between; gap:10px; color:var(--dim); }
  #hud .kv b { color:var(--fg); font-weight:600; }
  #hud .how { margin-top:8px; padding-top:8px; border-top:1px solid var(--line);
              color:var(--dim); font-size:12px; }
  #hud .how i { color:var(--acc); font-style:normal; }
  #side { right:12px; top:12px; width:236px; }
  #side .t { color:var(--dim); font-size:12px; margin:2px 0 4px; }
  #side img { width:100%; display:block; border-radius:6px; border:1px solid var(--line);
              -webkit-user-drag:none; user-select:none; }
  #bar { left:50%; transform:translateX(-50%); bottom:12px; display:flex; gap:6px;
         align-items:center; flex-wrap:wrap; justify-content:center;
         width:max-content; max-width:calc(100vw - 24px); }
  button { background:#1d2531; color:var(--fg); border:1px solid var(--line); border-radius:8px;
           padding:6px 11px; font:inherit; cursor:pointer; white-space:nowrap;
           touch-action:manipulation; }
  button:hover { border-color:#3b4a5c; }
  button.on { background:#24344b; border-color:var(--acc); color:#cfe4ff; }
  select { background:#1d2531; color:var(--fg); border:1px solid var(--line);
           border-radius:8px; padding:5px 6px; font:inherit; }
  .sep { width:1px; height:22px; background:var(--line); margin:0 4px; }
  #tip { position:fixed; left:50%; transform:translateX(-50%); top:12px; color:var(--dim);
         font-size:12px; pointer-events:none; }
  @media (max-width:820px){
    #side { width:150px; padding:8px; }
    #hud { max-width:210px; padding:8px; }
    #hud .how { display:none; }
  }
</style></head>
<body>
<canvas id="cv"></canvas>

<div class="pan" id="hud">
  <h1>__TITLE__</h1>
  <div class="kv"><span>点数</span><b id="np">—</b></div>
  <div class="kv"><span>尺寸</span><b id="bb">—</b></div>
  <div class="kv"><span>当前视角</span><b id="vm">相机视角</b></div>
  <div class="how" id="howto">
    和手机预览是一个看法：绕着这团点转。<i>蓝色细框</i>是它的包围盒，用来判断大小。
  </div>
</div>

<div class="pan" id="side">
  <select id="fr"></select>
  <div class="t">你拍的</div>
  <img id="im0" alt="视频帧">
  <div class="t" style="margin-top:8px">重建（同一角度）</div>
  <img id="im1" alt="重建投影">
</div>

<div class="pan" id="bar">
  <button id="bcam" class="on">相机视角</button>
  <button id="borb">绕外面看</button>
  <div class="sep"></div>
  <button id="breset">复位</button>
  <select id="view">
    <option value="0,0.14">斜看</option>
    <option value="0,0">正面</option>
    <option value="0,1.3">俯视</option>
    <option value="-1.45,0.12">左侧</option>
    <option value="1.45,0.12">右侧</option>
  </select>
  <select id="grp"></select>
  <button id="bw">全部体素</button>
  <select id="cmap">
    <option value="rgb">真彩色</option>
    <option value="depth">按深度</option>
  </select>
</div>

<script>
const DATA = __DATA__;
const SHOTS = __SHOTS__;

// ── 画布 ────────────────────────────────────────────────────────────
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d', {alpha:false});
let W = 1, H = 1, buf = null, zbf = null, imgd = null, u32 = null;

function resize(){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  W = Math.max(1, Math.round(innerWidth * dpr));
  H = Math.max(1, Math.round(innerHeight * dpr));
  cv.width = W; cv.height = H;
  imgd = ctx.createImageData(W, H);
  u32 = new Uint32Array(imgd.data.buffer);
  zbf = new Float32Array(W * H);
  dirty = true;
  if (typeof computeCamFit === 'function') computeCamFit();
}
addEventListener('resize', resize);

// ── 组数据（平铺成 Float32Array，逐帧循环够快）──────────────────────
const GROUPS = DATA.groups.map(g => {
  const a = new Float32Array(g.pts.length * 7);
  for (let i = 0; i < g.pts.length; i++){
    const p = g.pts[i];
    a[i*7]=p[0]; a[i*7+1]=p[1]; a[i*7+2]=p[2];
    a[i*7+3]=p[3]; a[i*7+4]=p[4]; a[i*7+5]=p[5]; a[i*7+6]=p[6];
  }
  return {name: g.name, a, n: g.pts.length, voxel: g.voxel, show: !!g.show};
});

// 包围盒（只算显示中的组）
let lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9], CEN=[0,0,0], RAD=1;
function refit(){
  lo=[1e9,1e9,1e9]; hi=[-1e9,-1e9,-1e9];
  let any=false;
  for (const g of GROUPS){
    if (!g.show) continue; any=true;
    for (let i=0;i<g.n;i++){
      const a=g.a, o=i*7;
      for (let k=0;k<3;k++){ const v=a[o+k]; if(v<lo[k])lo[k]=v; if(v>hi[k])hi[k]=v; }
    }
  }
  if (!any){ lo=[0,0,0]; hi=[0,0,0]; }
  CEN=[(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,(lo[2]+hi[2])/2];
  RAD=Math.max(0.05, 0.5*Math.hypot(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]));
  document.getElementById('bb').textContent =
    (hi[0]-lo[0]).toFixed(2)+' × '+(hi[1]-lo[1]).toFixed(2)+' × '+(hi[2]-lo[2]).toFixed(2)+' m';
  let np=0; for(const g of GROUPS) if(g.show) np+=g.n;
  document.getElementById('np').textContent = np.toLocaleString();
  if (typeof computeCamFit === 'function') computeCamFit();
  dirty = true;
}

// ── 视图状态 ───────────────────────────────────────────────────────
// 默认「绕外面看」= 手机预览 CloudView 的同一个看法（绕着整团转、包围盒画出来）。
// 「相机视角」是另一回事：站在拍第 0 帧那个位置、按同一个焦距看 ⇒ 和照片能逐像素对上。
let mode = 'orbit';
let yaw = 0.0, pitch = 0.14, zoom = 1.0, panX = 0, panY = 0;
let cmode = 'rgb', wmin = 0, dirty = true;
const F0 = 287.5;                 // 录制的焦距（320 网格）

/**
 * 相机视角下"把整团点装进画面"的备用缩放（只在用户按「装整团」时用）。
 *
 * 🔴 直接拿 320 网格铺满屏幕是错的：重建出来的范围（2.2 m）远大于相机视场（0.7 m），
 *    一开始只看得见正中一块，还以为是坏的。这里按**角度**取 98 分位来定 F。
 */
let camFit = 1;
function computeCamFit(){
  let mx = 0;
  const rs = [];
  for (const g of GROUPS){
    if (!g.show) continue;
    for (let i=0;i<g.n;i++){
      const o=i*7, z=g.a[o+2];
      if (z <= 0.05 || z > 6) continue;
      const rx = Math.abs(g.a[o])/z, ry = Math.abs(g.a[o+1])/z;
      rs.push(rx > ry ? rx : ry);
    }
  }
  if (!rs.length){ camFit = Math.min(W,H)*0.9; return; }
  rs.sort((p,q)=>p-q);
  mx = rs[Math.min(rs.length-1, Math.floor(rs.length*0.98))];
  camFit = 0.46*Math.min(W,H)/Math.max(mx, 0.12);
}

function resetView(m){
  yaw = 0.0; pitch = 0.14; panX = panY = 0;
  // 两个视角的 zoom 语义不同：绕外面 1.0=装框；相机视角 1.0=与照片 1:1 像素
  zoom = (m || mode) === 'cam' ? 1.35 : 1.0;
  dirty = true;
}

// 颜色查表（按点算太慢，直接量化到 32 级）
const DITHER = new Uint8Array(4096).map(()=>0);
function packColor(r,g,b){ return (255<<24) | (b<<16) | (g<<8) | r; }

// ── 画一帧 ─────────────────────────────────────────────────────────
function draw(){
  const bg = 0xff18120e;                    // Uint32 视图是小端：A<<24|B<<16|G<<8|R = #0e1218
  u32.fill(bg >>> 0);
  zbf.fill(1e9);

  const cx = W/2 + panX, cy = H/2 + panY;
  let cosY=Math.cos(yaw), sinY=Math.sin(yaw), cosP=Math.cos(pitch), sinP=Math.sin(pitch);
  // orbit 的缩放：让包围球直径约占画面 60%
  const kOrb = Math.min(W,H) / (RAD*1.7) * zoom;
  const fOrb = 1.9;
  // 画布像素 / CSS 像素：相机视角的缩放要用 CSS 像素算，否则换 DPR 画面大小就变
  const dp = W / Math.max(1, innerWidth);
  // cam 的缩放：zoom=1 时与照片 1:1（一个相图像素 = 一个 CSS 像素）
  const fCam = F0 * zoom * dp;

  let cmin=1e9, cmax=-1e9;
  if (cmode === 'depth'){
    for (const g of GROUPS){ if(!g.show) continue;
      for (let i=0;i<g.n;i++){ const z=g.a[i*7+2]; if(z<cmin)cmin=z; if(z>cmax)cmax=z; } }
    if (!(cmax>cmin)) { cmin=0; cmax=1; }
  }

  let drawn = 0;
  for (const g of GROUPS){
    if (!g.show) continue;
    const a = g.a, n = g.n, vox = g.voxel;
    for (let i=0;i<n;i++){
      const o=i*7, x=a[o], y=a[o+1], z=a[o+2];
      if (wmin > 0 && a[o+6] < wmin) continue;   // 「可信层」：只留被 ≥N 帧看到过的体素
      let sx, sy, d;
      if (mode === 'cam'){
        if (z <= 0.02 || z > 6) continue;
        d = z;
        sx = cx + fCam * x / z;
        sy = cy - fCam * y / z;             // 🔴 图像行号向下，相机 y 向上
      } else {
        const x0 = x-CEN[0], y0 = y-CEN[1], z0 = z-CEN[2];
        const x1 =  x0*cosY + z0*sinY;
        const z1 = -x0*sinY + z0*cosY;
        const y2 =  y0*cosP - z1*sinP;   // 世界 y 向上（下面用 cy - 才不颠倒）
        const z2 =  y0*sinP + z1*cosP;
        d = z2 + RAD*1.8;
        if (d < 0.05) continue;
        const inv = fOrb * kOrb / d;
        sx = cx + x1*inv;
        sy = cy - y2*inv;   // 🔴 和相机视角同一个符号；写成 + 会让「绕外面看」上下颠倒
      }
      // 一个体素在屏幕上有几个像素 —— 按它铺，表面才是实心的（不是星芒）
      let s = Math.round(vox * (mode==='cam' ? fCam/d : fOrb*kOrb/d));
      if (s < 1) s = 1; else if (s > 32) s = 32;
      const h = s >> 1;
      let x0i = Math.round(sx) - h, y0i = Math.round(sy) - h;
      let x1i = x0i + s, y1i = y0i + s;
      if (x1i <= 0 || y1i <= 0 || x0i >= W || y0i >= H) continue;
      if (x0i < 0) x0i = 0; if (y0i < 0) y0i = 0;
      if (x1i > W) x1i = W; if (y1i > H) y1i = H;

      let col;
      if (cmode === 'rgb'){
        col = packColor(a[o+3]|0, a[o+4]|0, a[o+5]|0) >>> 0;
      } else {
        const t = (d - cmin) / (cmax - cmin || 1);
        const tt = t<0?0:(t>1?1:t);
        const r = Math.round(255*Math.min(1,Math.max(0,1.61*tt-0.16)));
        const gg= Math.round(255*Math.min(1,Math.max(0,1.42*tt-0.28)));
        const bb= Math.round(255*Math.min(1,Math.max(0,1.72-3.1*tt+1.5*tt*tt)));
        col = packColor(r,gg,bb) >>> 0;
      }
      for (let yy=y0i; yy<y1i; yy++){
        let idx = yy*W + x0i;
        for (let xx=x0i; xx<x1i; xx++, idx++){
          if (d < zbf[idx]){ zbf[idx] = d; u32[idx] = col; }
        }
      }
      drawn++;
    }
  }
  ctx.putImageData(imgd, 0, 0);
  if (mode === 'orbit') drawBox(cx, cy, cosY, sinY, cosP, sinP, kOrb, fOrb);
  if (drawn === 0){
    ctx.fillStyle = '#8b98a8';
    ctx.font = (14*Math.min(2,devicePixelRatio||1))+'px sans-serif';
    ctx.fillText('这个视角下没有点（试试点「复位」或切「相机视角」）', 20, H-24);
  }
}

/** 包围盒线框：和手机预览一样画个参考框，人才知道"这团东西有多大、朝哪"。 */
function drawBox(cx, cy, cosY, sinY, cosP, sinP, kOrb, fOrb){
  const pr = (x,y,z) => {
    const x0=x-CEN[0], y0=y-CEN[1], z0=z-CEN[2];
    const x1 = x0*cosY + z0*sinY, z1 = -x0*sinY + z0*cosY;
    const y2 = y0*cosP - z1*sinP,  z2 =  y0*sinP + z1*cosP;
    const d = Math.max(0.05, z2 + RAD*1.8), inv = fOrb*kOrb/d;
    return [cx + x1*inv, cy + y2*inv];
  };
  const X=[lo[0],hi[0]], Y=[lo[1],hi[1]], Z=[lo[2],hi[2]];
  const c = [];
  for (let i=0;i<8;i++) c.push(pr(X[i&1], Y[(i>>1)&1], Z[(i>>2)&1]));
  const E = [[0,1],[2,3],[4,5],[6,7],[0,2],[1,3],[4,6],[5,7],[0,4],[1,5],[2,6],[3,7]];
  ctx.strokeStyle = 'rgba(77,163,255,0.28)';
  ctx.lineWidth = 1.2*Math.min(2,devicePixelRatio||1);
  ctx.beginPath();
  for (const [a,b] of E){ ctx.moveTo(c[a][0],c[a][1]); ctx.lineTo(c[b][0],c[b][1]); }
  ctx.stroke();
}

function tick(){ if (dirty){ dirty=false; draw(); } requestAnimationFrame(tick); }

// ── 手势：全部自己吃，别让浏览器抢 ─────────────────────────────────
const ptrs = new Map();
let lastPinch = 0, lastMid = [0,0];

cv.addEventListener('contextmenu', e => e.preventDefault());
cv.addEventListener('gesturestart', e => e.preventDefault());
cv.addEventListener('gesturechange', e => e.preventDefault());
cv.addEventListener('gestureend', e => e.preventDefault());
cv.addEventListener('wheel', e => {
  e.preventDefault();
  if (e.ctrlKey){ zoom *= Math.exp(-e.deltaY * 0.010); }   // 触摸板捏合
  else          { zoom *= Math.exp(-e.deltaY * 0.0016); }
  zoom = Math.max(0.15, Math.min(24, zoom));
  dirty = true;
}, {passive:false});
document.addEventListener('touchmove', e => {
  // 只在画布上吃触摸：否则 <select> 在手机上点不开
  if (e.target === cv) e.preventDefault();
}, {passive:false});

function dscale(){ return W / Math.max(1, innerWidth); }   // CSS px → 画布 px
function pos(e){ return [e.clientX, e.clientY]; }
cv.addEventListener('pointerdown', e => {
  cv.setPointerCapture(e.pointerId);
  ptrs.set(e.pointerId, pos(e));
  cv.classList.add('drag');
  if (ptrs.size === 2){
    const p = [...ptrs.values()];
    lastPinch = Math.hypot(p[0][0]-p[1][0], p[0][1]-p[1][1]) || 1;
    lastMid = [(p[0][0]+p[1][0])/2, (p[0][1]+p[1][1])/2];
  }
});
cv.addEventListener('pointerup', e => { ptrs.delete(e.pointerId); if(!ptrs.size) cv.classList.remove('drag'); });
cv.addEventListener('pointercancel', e => { ptrs.delete(e.pointerId); if(!ptrs.size) cv.classList.remove('drag'); });
cv.addEventListener('pointermove', e => {
  if (!ptrs.has(e.pointerId)) return;
  const p = pos(e), prev = ptrs.get(e.pointerId);
  ptrs.set(e.pointerId, p);
  if (ptrs.size === 1){
    const sc = dscale();
    const dx = (p[0]-prev[0])*sc, dy = (p[1]-prev[1])*sc;
    if (mode === 'cam'){ panX += dx; panY += dy; }
    else { yaw -= (p[0]-prev[0])*0.008; pitch = Math.max(-1.45, Math.min(1.45, pitch - (p[1]-prev[1])*0.008)); }
    dirty = true;
  } else if (ptrs.size === 2){
    const q = [...ptrs.values()];
    const dist = Math.hypot(q[0][0]-q[1][0], q[0][1]-q[1][1]) || 1;
    const mid = [(q[0][0]+q[1][0])/2, (q[0][1]+q[1][1])/2];
    zoom = Math.max(0.15, Math.min(24, zoom * (dist/lastPinch)));
    panX += (mid[0]-lastMid[0])*dscale(); panY += (mid[1]-lastMid[1])*dscale();
    lastPinch = dist; lastMid = mid;
    dirty = true;
  }
});
cv.addEventListener('dblclick', e => { e.preventDefault(); resetView(); });

// ── 控件 ───────────────────────────────────────────────────────────
const bcam = document.getElementById('bcam'), borb = document.getElementById('borb');
function setMode(m){
  mode = m;
  bcam.classList.toggle('on', m==='cam');
  borb.classList.toggle('on', m==='orbit');
  document.getElementById('vm').textContent = (m==='cam' ? '相机视角（第 0 帧原位）' : '绕外面看（同手机预览）');
  document.getElementById('howto').innerHTML = (m==='cam')
    ? '这个视角＝站在拍第 0 帧的地方看。<i>缩放 1.0 就是和照片 1:1 像素</i>；重建范围比照片宽得多，所以会出框。'
    : '和手机预览是一个看法：绕着这团点转。<i>蓝色细框</i>是它的包围盒，用来判断大小。';
  resetView(m);
}
bcam.onclick = () => setMode('cam');
borb.onclick = () => setMode('orbit');
document.getElementById('breset').onclick = () => resetView();
document.getElementById('view').onchange = e => {
  const [a, b] = e.target.value.split(',').map(Number);
  yaw = a; pitch = b; panX = panY = 0;
  if (mode !== 'orbit') setMode('orbit');
  dirty = true;
};
document.getElementById('cmap').onchange = e => { cmode = e.target.value; dirty = true; };

const bw = document.getElementById('bw');
bw.onclick = () => {
  wmin = wmin ? 0 : 3;
  bw.textContent = wmin ? '可信层（≥3 帧）' : '全部体素';
  bw.classList.toggle('on', !!wmin);
  computeCamFit(); dirty = true;
};

const gsel = document.getElementById('grp');
GROUPS.forEach((g,i) => {
  const o = document.createElement('option');
  o.value = i; o.textContent = g.name; gsel.appendChild(o);
});
let curGroup = SHOTS.default | 0;
gsel.value = String(curGroup);
gsel.onchange = e => {
  curGroup = +e.target.value;
  GROUPS.forEach((g,i) => g.show = (curGroup === i));
  refit();
  showShot(curFr, curGroup);
};

const fsel = document.getElementById('fr');
SHOTS.photos.forEach((s,i) => {
  const o = document.createElement('option');
  o.value = i; o.textContent = '第 ' + s.k + ' 帧'; fsel.appendChild(o);
});
let curFr = 0;
function showShot(i, gi){
  if (!SHOTS.photos || !SHOTS.photos.length){ return; }   // 没有对照帧（纯点云模式）就跳过
  curFr = i;
  document.getElementById('im0').src = SHOTS.photos[i].src;
  const row = SHOTS.proj[gi] || SHOTS.proj[0] || [];
  document.getElementById('im1').src = row[i] || '';
}
fsel.onchange = e => showShot(+e.target.value, curGroup);

// ── 启动 ───────────────────────────────────────────────────────────
// `?m=cam` 直接以相机视角打开（方便发链接时指定看哪一种）
const _q = new URLSearchParams(location.search);
if (!SHOTS.photos || !SHOTS.photos.length){
  document.getElementById('side').style.display = 'none';   // 纯点云模式不显示对照面板
}
resize(); refit(); showShot(0, SHOTS.default|0); setMode(_q.get('m') === 'cam' ? 'cam' : 'orbit'); tick();
</script>
</body></html>
"""


def build_group(P, W, C, voxel, name, show):
    pts = []
    for i in range(len(P)):
        pts.append([round(float(P[i, 0]), 3), round(float(P[i, 1]), 3), round(float(P[i, 2]), 3),
                    int(C[i, 0]), int(C[i, 1]), int(C[i, 2]), float(W[i])])
    return {"name": name, "voxel": float(voxel), "show": show, "pts": pts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map", nargs="?", default="")
    ap.add_argument("--rec", default="")
    ap.add_argument("--poses", default="")
    ap.add_argument("--compare", default="", help="对照地图（如只有头两帧的快照）")
    ap.add_argument("--label", default="对照")
    ap.add_argument("--add", action="append", default=[],
                    help="再加一组：标签:文件.bin[:minw]（可重复）")
    ap.add_argument("--frames", default="0,40,60")
    ap.add_argument("--minw", type=int, default=2)
    ap.add_argument("--default-index", type=int, default=0, help="默认显示第几组（0 = 主图）")
    ap.add_argument("--main-label", default="全量重建", help="主图那一组的名字（下拉里显示）")
    ap.add_argument("--pts", default="", help="直接给点云 npy（dict: {'P':(N,3),'C':(N,3)}），跳过 .bin 解析")
    ap.add_argument("--voxel", type=float, default=0.008, help="--pts 模式下的点大小参考")
    ap.add_argument("--title", default="重建审核")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    if a.pts:
        d = np.load(a.pts, allow_pickle=True).item()
        P = np.asarray(d["P"], float)
        C = np.asarray(d["C"], np.uint8)
        W = np.ones(len(P), np.float32)
        voxel = a.voxel
        clouds = [(P, C, voxel)]
        groups = [build_group(P, W, C, voxel, a.main_label, True)]
        a.compare = ""
        a.add = []
    else:
        P, W, C, voxel, trunc = load(a.map, a.minw)
        clouds = [(P, C, voxel)]
        groups = [build_group(P, W, C, voxel, a.main_label, False)]
    if a.compare:
        Q, QW, QC, qvox, _t = load(a.compare, 1)
        clouds.append((Q, QC, qvox))
        groups.append(build_group(Q, QW, QC, qvox, a.label, False))
    for spec in a.add:
        parts = spec.split(":")
        lab, path = parts[0], parts[1]
        mw = int(parts[2]) if len(parts) > 2 else 2
        Q, QW, QC, qvox, _t = load(path, mw)
        clouds.append((Q, QC, qvox))
        groups.append(build_group(Q, QW, QC, qvox, lab, False))
    for i, g in enumerate(groups):
        g["show"] = (i == a.default_index)

    # 右上角那组"实拍 / 重建同角度"：**每一组都预渲染一份**，切组时跟着换，不然自相矛盾
    ks = [] if not (a.rec and a.poses) else [int(x) for x in a.frames.split(",") if x.strip()]
    poses = {}
    for line in (open(a.poses) if a.poses else []):
        v = line.split()
        if len(v) == 17 and int(v[0]) in ks:
            poses[int(v[0])] = np.array([float(x) for x in v[1:]]).reshape(4, 4)
    ks = [k for k in ks if k in poses]
    photos = [{"k": k, "src": png_b64(frame_rgb(a.rec, k))} for k in ks]
    proj = []
    for gi, (Q, QC, qvox) in enumerate(clouds):
        row = []
        for k in ks:
            img, cov = splat_png(Q, QC, poses[k], qvox)
            row.append(png_b64(img))
        proj.append(row)
        print("  组 %d/%d 的对照投影完成" % (gi + 1, len(clouds)))

    data = {"groups": groups}
    html = (HTML.replace("__TITLE__", a.title)
                .replace("__DATA__", json.dumps(data, separators=(",", ":")))
                .replace("__SHOTS__", json.dumps({"photos": photos, "proj": proj,
                                                  "default": a.default_index},
                                                 separators=(",", ":"))))
    out = a.out or a.map.replace(".bin", "-review.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("点 %d → %s（%.1f MB）" % (len(P), out, len(html) / 1e6))


if __name__ == "__main__":
    main()
