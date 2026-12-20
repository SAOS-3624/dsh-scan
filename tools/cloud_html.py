#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""cloud_html.py —— 把 DSHMAP1 地图快照变成**可交互的 HTML**（你自己转着看）。

用法：
    python tools/cloud_html.py <map.bin> [--photo 参考图.jpg] [--title 标题] [--out x.html]

生成的 HTML：
  · 左键拖动 = 转；滚轮 = 缩放；右键拖动 = 平移；双击 = 复位
  · 右侧可切换配色（深度 / 高度 / 灰）、点大小、z 截断
  · 右上角贴参考照片，方便对照"重建出来像不像"
单文件、无外网依赖（数据直接内嵌）。
"""
import argparse
import base64
import json
import struct

import numpy as np

BVOX = 512


def load_points(path, minw=2, sdf_gate=0.35):
    """返回 (点, 权重, RGB[0~255]|None, voxel, trunc, frame)。DSHMAP2 带颜色。"""
    with open(path, "rb") as f:
        m0 = f.read(8)
        if not (m0.startswith(b"DSHMAP1") or m0.startswith(b"DSHMAP2")):
            raise SystemExit("不是 DSHMAP1/2: %s" % path)
        v2 = m0.startswith(b"DSHMAP2")
        voxel, trunc, frame, nb = struct.unpack(">ffii", f.read(16))
        P, W, C = [], [], []
        for _ in range(nb):
            bx, by, bz, _m = struct.unpack(">iiii", f.read(16))
            sdf = np.frombuffer(f.read(BVOX * 2), dtype=">i2").astype(np.float32) / 32767.0
            w = np.frombuffer(f.read(BVOX), dtype=np.uint8)
            f.read(BVOX)  # qage
            cc = None
            if v2:
                c565 = np.frombuffer(f.read(BVOX * 2), dtype=">u2").astype(np.int32)
                # 🔴 先在 int32 上算：`astype(uint8) * 255` 会溢出（15*255 mod 256）⇒ 颜色全黑
                r = ((c565 >> 11) & 0x1f) * 255 // 31
                g = ((c565 >> 5) & 0x3f) * 255 // 63
                b = (c565 & 0x1f) * 255 // 31
                cc = np.stack([r, g, b], 1)
            ix = np.arange(BVOX) & 7
            iz = (np.arange(BVOX) >> 3) & 7
            iy = (np.arange(BVOX) >> 6) & 7
            keep = (w >= minw) & (np.abs(sdf) <= sdf_gate)
            if not keep.any():
                continue
            P.append(np.stack([(bx * 8 + ix[keep] + .5) * voxel,
                               (by * 8 + iy[keep] + .5) * voxel,
                               (bz * 8 + iz[keep] + .5) * voxel], 1).astype(np.float32))
            W.append(w[keep].astype(np.float32))
            C.append(cc[keep] if cc is not None else np.full((int(keep.sum()), 3), 128, np.uint8))
    if not P:
        raise SystemExit("快照里没有可用体素")
    return (np.concatenate(P), np.concatenate(W), np.concatenate(C),
            voxel, trunc, frame, v2)


HTML = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark; }
  html,body { margin:0; height:100%; background:#0d1117; color:#e6edf3;
              font:13px/1.5 -apple-system,"Segoe UI",system-ui,sans-serif; overflow:hidden; }
  #cv { display:block; width:100vw; height:100vh; cursor:grab; }
  #cv.drag { cursor:grabbing; }
  .panel { position:fixed; background:#161b22cc; border:1px solid #30363d;
           border-radius:8px; padding:10px 12px; backdrop-filter:blur(6px); }
  #hud { left:12px; top:12px; min-width:210px; }
  #hud b { color:#58a6ff; font-weight:600; }
  #hud .row { display:flex; justify-content:space-between; gap:12px; }
  #hud .k { color:#8b949e; }
  #side { right:12px; top:12px; width:300px; max-height:calc(100vh - 24px); overflow:auto; }
  #side img { width:100%; border-radius:6px; display:block; margin-bottom:8px; }
  label { display:flex; align-items:center; gap:6px; margin:6px 0; color:#c9d1d9; }
  input[type=range] { width:100%; }
  select, button { background:#21262d; color:#e6edf3; border:1px solid #30363d;
                   border-radius:6px; padding:3px 6px; font:inherit; }
  .hint { color:#8b949e; font-size:12px; margin-top:6px; }
</style></head>
<body>
<canvas id="cv"></canvas>

<div class="panel" id="hud">
  <div style="font-weight:600;margin-bottom:6px">__TITLE__</div>
  <div class="row"><span class="k">点</span><b id="np"></b></div>
  <div class="row"><span class="k">包围盒</span><b id="bb"></b></div>
  <div class="row"><span class="k">深度范围</span><b id="zr"></b></div>
  <div class="row"><span class="k">__EXTRA_K__</span><b>__EXTRA_V__</b></div>
  <div class="hint">左键转 · 滚轮缩放 · 右键平移 · 双击复位</div>
</div>

<div class="panel" id="side">
  <!-- 🔴 2026-12-13：这里原来**没有** __PHOTO__ 占位符，--photo 替换的是空气（参数是死的） -->
  <div id="photo">__PHOTO__</div>
  <div id='grp'></div>
  <label>配色
    <select id="cmap">
      <option value="depth">深度</option>
      <option value="height">高度</option>
      <option value="rgb">真彩色</option>
      <option value="grey">灰</option>
    </select>
  </label>
  <label>点大小 <input type="range" id="ps" min="1" max="6" step="0.5" value="2"></label>
  <label>远场截断 <input type="range" id="zc" min="0.4" max="3" step="0.05" value="3"></label>
  <label><input type="checkbox" id="grid" checked> 地面网格</label>
</div>

<script>
const PTS = __PTS__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let W=0,H=0,DPR=1;
let yaw=-0.6, pitch=0.35, zoom=1, panX=0, panY=0;
let cosY=Math.cos(yaw), sinY=Math.sin(yaw), cosP=Math.cos(pitch), sinP=Math.sin(pitch);

function resize(){
  DPR = window.devicePixelRatio||1;
  W = cv.width = Math.floor(innerWidth*DPR);
  H = cv.height = Math.floor(innerHeight*DPR);
  cv.style.width = innerWidth+'px'; cv.style.height=innerHeight+'px';
  ctx.setTransform(1,0,0,1,0,0);
}
addEventListener('resize', resize); resize();

const N = PTS.x.length;
let zmin=1e9, zmax=-1e9, ymin=1e9, ymax=-1e9;
for(let i=0;i<N;i++){                       // 别用 Math.min(...arr)：几万个参数会爆栈
  const z=PTS.z[i], y=PTS.y[i];
  if(z<zmin)zmin=z; if(z>zmax)zmax=z;
  if(y<ymin)ymin=y; if(y>ymax)ymax=y;
}

// 预排序用的索引 + 每帧复用的缓冲
const order = new Uint32Array(N);
const sx = new Float32Array(N), sy = new Float32Array(N), sz = new Float32Array(N);
let ox=0, oy=0, oz=0, scale=1;
function fit(){
  let lo=[1e9,1e9,1e9], hi=[-1e9,-1e9,-1e9];
  for(let i=0;i<N;i++){
    lo[0]=Math.min(lo[0],PTS.x[i]); hi[0]=Math.max(hi[0],PTS.x[i]);
    lo[1]=Math.min(lo[1],PTS.y[i]); hi[1]=Math.max(hi[1],PTS.y[i]);
    lo[2]=Math.min(lo[2],PTS.z[i]); hi[2]=Math.max(hi[2],PTS.z[i]);
  }
  ox=(lo[0]+hi[0])/2; oy=(lo[1]+hi[1])/2; oz=(lo[2]+hi[2])/2;
  const m = Math.max(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]);
  scale = Math.min(W,H) / (m*2.2);
  document.getElementById('bb').textContent =
    (hi[0]-lo[0]).toFixed(2)+' × '+(hi[1]-lo[1]).toFixed(2)+' × '+(hi[2]-lo[2]).toFixed(2)+' m';
  document.getElementById('zr').textContent = lo[2].toFixed(2)+' – '+hi[2].toFixed(2)+' m';
}

function colormap(t){
  // turbo 近似
  t = Math.max(0, Math.min(1, t));
  const r = Math.round(255*Math.min(1, Math.max(0, 1.61*t-0.16)));
  const g = Math.round(255*Math.min(1, Math.max(0, 1.42*t-0.28)));
  const b = Math.round(255*Math.min(1, Math.max(0, 1.72-3.1*t+1.5*t*t)));
  return 'rgb('+r+','+g+','+b+')';
}

let ps = 2, zcut = 3, mode = (PTS.c ? 'rgb' : 'depth'), showGrid = false;
function draw(){
  ctx.fillStyle = '#0d1117'; ctx.fillRect(0,0,W,H);
  cosY=Math.cos(yaw); sinY=Math.sin(yaw); cosP=Math.cos(pitch); sinP=Math.sin(pitch);
  const f = 1.9, k = scale*zoom, cx = W/2 + panX*DPR, cy = H/2 + panY*DPR;
  let n=0;
  for(let i=0;i<N;i++){
    if(PTS.z[i] > zcut) continue;
    if(!SHOW[GRP[i]]) continue;
    let x = PTS.x[i]-ox, y = PTS.y[i]-oy, z = PTS.z[i]-oz;
    // yaw 绕 y
    let x1 =  x*cosY + z*sinY;
    let z1 = -x*sinY + z*cosY;
    // pitch 绕 x
    let y2 =  y*cosP - z1*sinP;
    let z2 =  y*sinP + z1*cosP;
    const d = z2 + 1e-4;
    const inv = f*k/Math.max(d, 0.05);
    sx[n] = cx + x1*inv;
    sy[n] = cy + y2*inv;
    sz[n] = d;
    order[n] = n;
    n++;
  }
  const idx = Array.prototype.slice.call(order.subarray(0,n));
  idx.sort((a,b)=> sz[b]-sz[a]);            // 远的先画
  for(let j=0;j<idx.length;j++){
    const i = idx[j];
    // 颜色按原始索引取
    ctx.fillStyle = COL[i];
    ctx.fillRect(sx[i], sy[i], ps*DPR, ps*DPR);
  }
  if(showGrid) drawGrid(cx,cy,k,f);
  requestAnimationFrame(draw);
}

function drawGrid(cx,cy,k,f){
  ctx.strokeStyle='#21262d'; ctx.lineWidth=1*DPR;
  const y0 = (0-oy);
  for(let g=-1;g<=1;g+=0.25){
    ctx.beginPath();
    for(let a=-1.5;a<=1.5;a+=0.25){
      // 画 y=0 平面上的网格（世界系）
      let x=a, z=g;
      let x1= x*cosY+z*sinY, z1=-x*sinY+z*cosY;
      let y2= y0*cosP - z1*sinP, z2= y0*sinP + z1*cosP;
      const inv = f*k/Math.max(z2,0.05);
      const px = cx + x1*inv, py = cy + y2*inv;
      if(a===-1.5) ctx.moveTo(px,py); else ctx.lineTo(px,py);
    }
    ctx.stroke();
  }
}

const COL = new Array(N);
// 分组可见性（多份点云对照用）
const GRP = PTS.g || new Array(N).fill(0);
const GNAME = PTS.gname || ['点云'];
const SHOW = GNAME.map(()=>true);
(function(){
  const box = document.getElementById('grp');
  GNAME.forEach((nm,i)=>{
    const l = document.createElement('label');
    const cb = document.createElement('input'); cb.type='checkbox'; cb.checked=true;
    cb.onchange = ()=>{ SHOW[i]=cb.checked; };
    l.appendChild(cb); l.appendChild(document.createTextNode(' '+nm));
    box.appendChild(l);
  });
})();
const GCOL = ['#58a6ff','#f0883e','#3fb950','#db61a2','#e3b341'];
function recolor(){
  const multi = GNAME.length > 1;
  for(let i=0;i<N;i++){
    if(mode === 'rgb' && PTS.c){ const c=PTS.c[i]; COL[i]='rgb('+c[0]+','+c[1]+','+c[2]+')'; continue; }
    if(multi){ COL[i] = GCOL[GRP[i] % GCOL.length]; continue; }
    let t;
    if(mode==='depth') t = (zmax-PTS.z[i])/(zmax-zmin+1e-6);
    else if(mode==='height') t = (PTS.y[i]-ymin)/(ymax-ymin+1e-6);
    else { const v = 0.35+0.65*Math.min(1, Math.max(0, PTS.w[i]/6)); t = v; }
    COL[i] = (mode==='grey') ? 'rgb('+Math.round(t*255)+','+Math.round(t*255)+','+Math.round(t*255)+')' : colormap(t);
  }
}

document.getElementById('ps').oninput = e => { ps = +e.target.value; };
document.getElementById('zc').oninput = e => { zcut = +e.target.value; };
document.getElementById('grid').onchange = e => { showGrid = e.target.checked; };
document.getElementById('cmap').onchange = e => { mode = e.target.value; recolor(); };

let drag=null;
cv.addEventListener('contextmenu', e=>e.preventDefault());
cv.addEventListener('pointerdown', e=>{ drag={x:e.clientX,y:e.clientY,b:e.button}; cv.classList.add('drag'); cv.setPointerCapture(e.pointerId); });
cv.addEventListener('pointerup', e=>{ drag=null; cv.classList.remove('drag'); });
cv.addEventListener('pointermove', e=>{
  if(!drag) return;
  const dx=(e.clientX-drag.x), dy=(e.clientY-drag.y);
  drag.x=e.clientX; drag.y=e.clientY;
  if(drag.b===2){ panX+=dx; panY+=dy; }
  else { yaw -= dx*0.008; pitch = Math.max(-1.5, Math.min(1.5, pitch - dy*0.008)); }
});
cv.addEventListener('wheel', e=>{ e.preventDefault(); zoom *= Math.exp(-e.deltaY*0.0012); }, {passive:false});
cv.addEventListener('dblclick', ()=>{ yaw=-0.6; pitch=0.35; zoom=1; panX=panY=0; });

document.getElementById('np').textContent = N.toLocaleString();
fit(); recolor(); draw();
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--photo", default="")
    ap.add_argument("--title", default="dsh-scan 点云重建")
    ap.add_argument("--maxpts", type=int, default=90000)
    ap.add_argument("--out", default="")
    ap.add_argument("--note", default="—", help="左上角那行的标题")
    ap.add_argument("--noteval", default="—")
    ap.add_argument("--add", action="append", default=[],
                    help="追加一份点云做对照，格式 标签:文件.bin（可重复）")
    a = ap.parse_args()

    P, W, C, voxel, trunc, frame, v2 = load_points(a.map)
    xs, ys, zs, ws, gs, names, cs = [], [], [], [], [], [a.title.split("（")[0]], []

    def add(P, W, C, gi):
        if len(P) > a.maxpts:
            idx = np.random.RandomState(gi).choice(len(P), a.maxpts, replace=False)
            P, W, C = P[idx], W[idx], C[idx]
        xs.extend(np.round(P[:, 0], 4).tolist())
        ys.extend(np.round(P[:, 1], 4).tolist())
        zs.extend(np.round(P[:, 2], 4).tolist())
        ws.extend(np.round(W, 2).tolist())
        cs.extend(C.astype(int).tolist())
        gs.extend([gi] * len(P))

    add(P, W, C, 0)
    for spec in a.add:
        lab, path = spec.split(":", 1)
        Q, QW, QC, *_ = load_points(path)
        names.append(lab)
        add(Q, QW, QC, len(names) - 1)
    pts = {"x": xs, "y": ys, "z": zs, "w": ws, "g": gs, "gname": names}
    if v2:
        pts["c"] = cs          # 只有真彩色（DSHMAP2）才给，否则颜色模式里退回深度色
    P = np.zeros((len(xs), 3))
    photo = ""
    if a.photo:
        with open(a.photo, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = "png" if a.photo.lower().endswith(".png") else "jpeg"
        photo = '<img src="data:image/%s;base64,%s" alt="参考">' % (ext, b64)

    html = (HTML.replace("__TITLE__", a.title)
                .replace("__PTS__", json.dumps(pts, separators=(",", ":")))
                .replace("__PHOTO__", photo)
                .replace("__EXTRA_K__", a.note)
                .replace("__EXTRA_V__", a.noteval))
    out = a.out or a.map.replace(".bin", ".html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("点 %d（%d 组：%s，体素 %.3f）→ %s"
          % (len(xs), len(names), " / ".join(names), voxel, out))


if __name__ == "__main__":
    main()
