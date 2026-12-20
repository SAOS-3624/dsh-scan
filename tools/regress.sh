#!/usr/bin/env bash
# tools/regress.sh —— dsh-scan 全量回归，一条命令。
#
#   bash tools/regress.sh                    # 跑全部，打印表格
#   bash tools/regress.sh --baseline save     # 跑全部，并把数值存成基线（tools/regress.baseline）
#   bash tools/regress.sh --baseline cmp      # 跑全部，并附「与基线差值」列
#   bash tools/regress.sh --only pivot        # 只跑名字里带 pivot 的场景（调试用，不算正式结论）
#
# 设计原则（都是为了「不许假绿」）：
#   1. 每个数字都来自 SelfTest 的 `KV key=value` 行，**不解析中文人话** ——
#      中文提示语改一个字就崩的回归脚本，比没有回归脚本更危险（它会在没人发现的时候瞎绿）。
#   2. 缺项一律标 skip 并写清原因：台架文件不存在、replay.sh 编不过、录制目录没有 —— 都算 skip。
#   3. **编译失败直接退出**。那是「别人的文件在报错」，不是场景失败；混进表格会让人以为
#      「是精度变差了」，然后去改根本没问题的地方。
#   4. 只读别人的产物（.tmp/bench/Bench.java、tools/replay/*），自己的 out 放 .tmp/D/。
#
# 列含义：场景 | 关键指标 | 值 | 门槛 | 结论 | Δ基线
#   门槛带来源：五道门/书架的阈值抄自 docs/并行分工-20261212.md 的「共同验收」表；
#   新加的 pivot 场景**没有既定门槛**，如实标「参考」，不编一个好看的数字上去。
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

OUT="$ROOT/.tmp/D/out"
LOGD="$ROOT/.tmp/D/log"
ROWS="$LOGD/rows.tsv"
BASE="$ROOT/tools/regress.baseline"
SDK="${ANDROID_SDK:-D:/Android/android-sdk}"
JAR="$SDK/platforms/android-33/android.jar"

MODE=run          # run | save | cmp
ONLY=""

# --only 是**粗筛**（按组：gates / pivot / bench / replay），只用于调试单组，不作为正式结论。
want() { [ -z "$ONLY" ] && return 0; case "$1" in *"$ONLY"*) return 0;; *) return 1;; esac; }

while [ $# -gt 0 ]; do
  case "$1" in
    --baseline)
      MODE="${2:-save}"; shift 2 ;;
    --baseline=*)
      MODE="${1#*=}"; shift ;;
    --only)
      ONLY="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '2,26p' "$0"; exit 0 ;;
    *)
      echo "未知参数: $1（看 --help）"; exit 2 ;;
  esac
done

mkdir -p "$OUT" "$LOGD"
: > "$ROWS"

# ───────────────────────────── 编译 ─────────────────────────────
# 只编「能脱离安卓跑」的那批（和 docs 里给的清单一致，另加 Tracker 依赖的 GyroPrior）。
echo "── 编译（.tmp/D/out）──"
if ! javac -encoding UTF-8 -source 8 -target 8 -nowarn -classpath "$JAR" -d "$OUT" \
      "$ROOT"/src/com/dsh/scan/SelfTest.java \
      "$ROOT"/src/com/dsh/scan/Stitch.java \
      "$ROOT"/src/com/dsh/scan/Tsdf.java \
      "$ROOT"/src/com/dsh/scan/Tracker.java \
      "$ROOT"/src/com/dsh/scan/Icp.java \
      "$ROOT"/src/com/dsh/scan/Frame.java \
      "$ROOT"/src/com/dsh/scan/Raycast.java \
      "$ROOT"/src/com/dsh/scan/Cloud.java \
      "$ROOT"/src/com/dsh/scan/MonoScale.java \
      "$ROOT"/src/com/dsh/scan/ScaleAlign.java \
      "$ROOT"/src/com/dsh/scan/FuseGate.java \
      "$ROOT"/src/com/dsh/scan/FrameSelector.java \
      "$ROOT"/src/com/dsh/scan/PoseGuard.java \
      "$ROOT"/src/com/dsh/scan/GyroTrust.java \
      "$ROOT"/src/com/dsh/scan/GyroPrior.java \
      "$ROOT"/src/com/dsh/scan/GyroStill.java \
      "$ROOT"/src/com/dsh/scan/FlowPrior.java \
      "$ROOT"/src/com/dsh/scan/MotionField.java 2>"$LOGD/javac.err"; then
  echo "编译失败。先看是谁的文件在报错（不要改别人的文件）："
  sed -n '1,40p' "$LOGD/javac.err"
  exit 1
fi
echo "  ok"

# ───────────────────────────── 取数 ─────────────────────────────
# 跑一档 SelfTest，把 KV 行落到 $LOGD/<key>.kv；stdout 全部留在 <key>.log 里可回溯。
run_kv() {
  local key="$1"; shift
  java -Dfile.encoding=UTF-8 -cp "$OUT" com.dsh.scan.SelfTest --kv "$@" \
      > "$LOGD/$key.log" 2>&1
  local rc=$?
  grep '^KV ' "$LOGD/$key.log" 2>/dev/null | sed 's/^KV //' > "$LOGD/$key.kv"
  return $rc
}

# 取一个 KV 值（不存在返回空）
gv() {
  awk -F= -v k="$2" '$1==k{v=$2} END{print v}' "$LOGD/$1.kv" 2>/dev/null
}

# 数值格式化：fmt <小数位> <值>；空值/负哨兵（−1、空）→ "—"
fmt() {
  local d="$1" v="${2:-}"
  if [ -z "$v" ] || [ "$v" = "-1" ]; then echo "—"; return; fi
  printf "%.${d}f" "$v"
}

# 科学计数（λmin/λmax 这种 1e-3 量级的数，用定点会印成 0.00577077）
fmte() {
  local v="${1:-}"
  if [ -z "$v" ] || [ "$v" = "-1" ]; then echo "—"; return; fi
  printf "%.2e" "$v"
}

# ───────────────────────── 结论判定 / 差值 ─────────────────────────
# verdict <值串> <门槛串> <方向串(逗号分隔, "<"/">")> <字段名串(/)>
#   值串/门槛串用 "/" 分隔，字段数必须一致；"-" 表示该字段不判。
#   打印结论：ok / 或 "地面 6.8>6.6"（第一条越线就够，别刷一屏）
#   ⚠ 值为空/"—" 而门槛有数 ⇒ 判「缺值」失败，**不能**跳过当通过：
#     SelfTest 正常退出但没打这条 KV（改名/打错）时，跳过就会把一行"—/—"标成 ✓（假绿）。
verdict() {
  awk -v vals="$1" -v gate="$2" -v dir="$3" -v names="$4" 'BEGIN{
    n=split(vals,a,"/"); split(gate,b,"/"); split(dir,d,","); split(names,nm,"/");
    for(i=1;i<=n;i++){
      if(b[i]=="-") continue;
      if(a[i]=="" || a[i]=="—"){
        printf "%s %s缺值", "FAIL", (i<=length(nm)?nm[i]:"#"); exit
      }
      v=a[i]+0; t=b[i]+0;
      ok=(d[i]==">")?(v>=t):(v<=t);
      if(!ok){ printf "%s %s%s%.1f", "FAIL", (i<=length(nm)?nm[i]:"#"), (d[i]==">"?"<":">"), t; exit }
    }
    printf "ok"
  }'
}

# delta <值串> <基线值串>  → "+0.0/-0.1/..."，长度按值串字段数
delta() {
  local cur="$1" base="$2"
  if [ -z "$base" ]; then echo "—"; return; fi
  awk -v a="$cur" -v b="$base" 'BEGIN{
    n=split(a,x,"/"); m=split(b,y,"/"); out="";
    for(i=1;i<=n;i++){
      s="—";
      if(i<=m && x[i]!="" && x[i]!="—" && y[i]!="" && y[i]!="—"){
        d=(x[i]+0)-(y[i]+0);
        s=sprintf("%+.1f", d);
      }
      out=out (i>1?"/":"") s;
    }
    print out
  }'
}

# 基线里该 key 的值串
base_of() {
  [ -f "$BASE" ] || { echo ""; return; }
  awk -F'\t' -v k="$1" '$1==k{v=$2} END{print v}' "$BASE"
}

# R <key> <场景> <关键指标> <值串> <门槛串> <方向串> <字段名串>
R() {
  local key="$1" scene="$2" metric="$3" vals="$4" gate="$5" dir="$6" names="$7"
  local v delta_s="—" gate_s="$5"
  if [ "$gate" = "-" ]; then
    v="参考"; gate_s="—"
  else
    v="$(verdict "$vals" "$gate" "$dir" "$names")"
    [ "$v" = "ok" ] && v="✓" || v="✗ $v"
  fi
  if [ "$MODE" = "cmp" ]; then delta_s="$(delta "$vals" "$(base_of "$key")")"; fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$key" "$scene" "$metric" "$vals" "$gate_s" "$v" "$delta_s" >> "$ROWS"
}

# SKIP <key> <场景> <原因>
SKIP() {
  printf '%s\t%s\t%s\t—\t—\t%s\t—\n' "$1" "$2" "$3" "skip" >> "$ROWS"
}

# ───────────────────────────── 五道门 ─────────────────────────────
echo "── 五道门 + 新场景 ──"

if ! want gates; then
  for k in g24 g60 still rescan rceil; do SKIP "$k" "五道门 $k" "--only 过滤掉了"; done
else
if run_kv g24 --frames 24; then
  R g24 "24 帧" "ATE50/90 cm · 地面mm · 存活%" \
    "$(fmt 1 "$(gv g24 ate50)")/$(fmt 1 "$(gv g24 ate90)")/$(fmt 1 "$(gv g24 floorRms)")/$(fmt 0 "$(gv g24 alive)")" \
    "2.0/3.0/6.2/98" "<,<,<,>" "ATE50/ATE90/地面/存活"
else SKIP g24 "24 帧" "SelfTest 异常退出"; fi
echo "  24 帧 done"

if run_kv g60 --frames 60; then
  R g60 "60 帧" "ATE50/90 cm · 地面mm · 存活%" \
    "$(fmt 1 "$(gv g60 ate50)")/$(fmt 1 "$(gv g60 ate90)")/$(fmt 1 "$(gv g60 floorRms)")/$(fmt 0 "$(gv g60 alive)")" \
    "2.9/9.5/6.6/96" "<,<,<,>" "ATE50/ATE90/地面/存活"
else SKIP g60 "60 帧" "SelfTest 异常退出"; fi
echo "  60 帧 done"

if run_kv still --still --frames 60; then
  R still "静止 60 帧" "末帧地面mm · 存活%" \
    "$(fmt 1 "$(gv still floorRms)")/$(fmt 0 "$(gv still alive)")" \
    "3.9/92" "<,>" "末帧/存活"
else SKIP still "静止 60 帧" "SelfTest 异常退出"; fi
echo "  静止 done"

if run_kv rescan --rescan --frames 60; then
  R rescan "来回扫 60 帧" "ATE50 cm · 接缝mm" \
    "$(fmt 1 "$(gv rescan ate50)")/$(fmt 1 "$(gv rescan seamStep)")" \
    "12.6/2.7" "<,<" "ATE50/接缝"
else SKIP rescan "来回扫 60 帧" "SelfTest 异常退出"; fi
echo "  来回扫 done"

if run_kv rceil --rescan --ceiling --frames 60; then
  R rceil "来回扫·天花板" "后墙mm(ε=1.5%)" \
    "$(fmt 1 "$(gv rceil c15BackRms)")" "6.0" "<" "后墙"
else SKIP rceil "来回扫·天花板" "SelfTest 异常退出"; fi
echo "  天花板 done"
fi

# ──────────────────── 新场景：绕身体转（无既定门槛） ────────────────────
if ! want pivot; then
  for k in pv03 pv06 pvc03 pvc06; do SKIP "$k" "pivot $k" "--only 过滤掉了"; done
else
for R0 in 0.3 0.6; do
  k="pv$(echo "$R0" | tr -d '.')"
  if run_kv "$k" --pivot "$R0" --frames 60; then
    R "$k" "绕轴 $R0 m" "ATE50/90 cm·地面mm·存活%" \
      "$(fmt 1 "$(gv "$k" ate50)")/$(fmt 1 "$(gv "$k" ate90)")/$(fmt 1 "$(gv "$k" floorRms)")/$(fmt 0 "$(gv "$k" alive)")" \
      "-" "" ""
    # 耦合自证单独一行（这是本场景存在的理由，必须能一眼看到）
    R "${k}c" "  └ 耦合真值" "每帧|Δt|cm / |Δθ|° / 系数m" \
      "$(fmt 2 "$(gv "$k" pvtTcm)")/$(fmt 2 "$(gv "$k" pvtDeg)")/$(fmt 3 "$(gv "$k" pvtCoef)")" \
      "-" "" ""
    R "${k}i" "  └ 可辨识性" "λmin/λmax·cond·weakDof%" \
      "$(fmte "$(gv "$k" pvtLam)")/$(fmt 0 "$(gv "$k" pvtCond)")/$(fmt 0 "$(gv "$k" pvtWeakPct)")" \
      "-" "" ""
  else
    SKIP "$k" "绕轴 $R0 m" "SelfTest 异常退出"
  fi
  echo "  绕轴 $R0 m done"
done

# pivot 的天花板（同几何、真值位姿融合）：把「管线差多少」和「深度噪声本身多少」分开
for R0 in 0.3 0.6; do
  k="pvc$(echo "$R0" | tr -d '.')"
  if run_kv "$k" --pivot "$R0" --ceiling --frames 60; then
    R "$k" "绕轴 $R0 m·天花板" "后墙mm·地面mm(ε=1.5%)" \
      "$(fmt 1 "$(gv "$k" c15BackRms)")/$(fmt 1 "$(gv "$k" c15FloorRms)")" \
      "-" "" ""
  else SKIP "$k" "绕轴 $R0 m·天花板" "SelfTest 异常退出"; fi
done
echo "  pivot 天花板 done"
fi

# ───────────────────────────── 台架 t1/t4/t6 ─────────────────────────────
if ! want bench; then
  for t in t1 t4 t6; do SKIP "bench_$t" "台架 $t" "--only 过滤掉了"; done
elif [ -f "$ROOT/.tmp/bench/Bench.java" ]; then
  echo "── 台架 Bench t1/t4/t6 ──"
  BO="$ROOT/.tmp/D/bench"
  mkdir -p "$BO"
  if javac -encoding UTF-8 -source 8 -target 8 -nowarn -classpath "$JAR" \
        -sourcepath "$ROOT/src" -d "$BO" "$ROOT/.tmp/bench/Bench.java" 2>"$LOGD/bench-javac.err"; then
    for t in t1 t4 t6; do
      if java -Dfile.encoding=UTF-8 -cp "$BO" com.dsh.scan.Bench "$t" > "$LOGD/bench-$t.log" 2>&1; then
        case "$t" in
          t1)
            v="$(awk '/minW=1/{a="";b="";for(i=1;i<=NF;i++){if($i=="p50")a=$(i+1);if($i=="p90")b=$(i+1)};print a"/"b;exit}' "$LOGD/bench-t1.log")"
            R bench_t1 "台架 t1 壳厚" "到真值 p50/p90 mm" "${v:-—}" "-" "" "" ;;
          t4)
            okn="$(grep -c '✓ 修回' "$LOGD/bench-t4.log")"
            tot="$(grep -cE '✓ 修回|△ 转对|~ 勉强|✗ 失败' "$LOGD/bench-t4.log")"
            R bench_t4 "台架 t4 自校正" "注入后修回/总档" "${okn:-0}/${tot:-0}" "-" "" "" ;;
          t6)
            okn="$(grep -c '✓ 救回来' "$LOGD/bench-t6.log")"
            tot="$(grep -cE '✓ 救回来|△ 仍偏/失败' "$LOGD/bench-t6.log")"
            ms="$(awk '/单起点耗时/{print $2; exit}' "$LOGD/bench-t6.log")"
            R bench_t6 "台架 t6 重定位" "救回/总档 · ms/帧" "${okn:-0}/${tot:-0}/$(fmt 0 "${ms:-}")" "-" "" "" ;;
        esac
      else
        SKIP "bench_$t" "台架 $t" "运行时异常"
      fi
    done
    echo "  bench done"
  else
    for t in t1 t4 t6; do SKIP "bench_$t" "台架 $t" "Bench.java 编不过"; done
    echo "  bench skip（编不过，见 .tmp/D/log/bench-javac.err）"
  fi
else
  for t in t1 t4 t6; do SKIP "bench_$t" "台架 $t" ".tmp/bench/Bench.java 不存在"; done
  echo "  bench skip（.tmp/bench/Bench.java 不存在）"
fi

# ───────────────────────── 真实录制重放（只读，不改它） ─────────────────────────
REC="$ROOT/.tmp/rec/shelf2"
if ! want replay; then
  SKIP replay "书架 #2（真实）" "--only 过滤掉了"
elif [ -d "$REC" ] && [ -f "$ROOT/tools/replay/replay.sh" ]; then
  echo "── 真实录制重放 shelf2 ──"
  # replay.sh 自身已经改成"编不过就 exit 1、先删旧 class"。这里再判一次退出码：
  # 非 0 ⇒ 整项 skip（日志里有原因），绝不拿半截日志里残留的数字去填表格。
  if ! bash "$ROOT/tools/replay/replay.sh" "$REC" > "$LOGD/replay.log" 2>&1; then
    SKIP replay "书架 #2（真实）" "replay.sh 退出码非 0（见 .tmp/D/log/replay.log）"
    echo "  replay skip（脚本失败）"
    REC_RC=1
  else
    REC_RC=0
  fi
  # 第二道保险：即便脚本返回 0，也查「class 是否比源码旧」（防止有人绕过脚本手工编译）。
  # 不用 grep 中文报错（javac 的中文是 GBK，UTF-8 的 grep 匹配不到 —— 踩过）。
  if [ "$REC_RC" = "0" ]; then
    stale=""
    TCLS="$ROOT/.tmp/replay/out/com/dsh/scan/Tracker.class"
    if [ ! -f "$TCLS" ]; then
      stale="1"
    else
      for f in "$ROOT"/src/com/dsh/scan/Stitch.java "$ROOT"/src/com/dsh/scan/Tsdf.java \
               "$ROOT"/src/com/dsh/scan/Tracker.java "$ROOT"/src/com/dsh/scan/Icp.java \
               "$ROOT"/src/com/dsh/scan/GyroPrior.java "$ROOT"/src/com/dsh/scan/GyroStill.java; do
        if [ "$f" -nt "$TCLS" ]; then stale="1"; fi
      done
    fi
    back="$(awk '/朝−z 竖面|朝-z 竖面/{for(i=1;i<=NF;i++)if($i=="RMS"){print $(i+1);exit}}' "$LOGD/replay.log")"
    pts="$(awk '/点云/{print $2; exit}' "$LOGD/replay.log")"
    if [ -z "$back" ]; then
      SKIP replay "书架 #2（真实）" "replay 无输出（见 .tmp/D/log/replay.log）"
    elif [ -n "$stale" ]; then
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' replay "书架 #2（真实）" "背板mm · 点" \
        "~${back}(陈旧)/${pts:-—}" "15.0" "skip" "—" >> "$ROWS"
    else
      R replay "书架 #2（真实）" "背板mm · 点" "$(fmt 1 "$back")/${pts:-—}" "15.0" "<" "背板"
    fi
    echo "  replay done"
  fi
else
  SKIP replay "书架 #2（真实）" "录制目录或 replay.sh 不存在"
  echo "  replay skip"
fi

# ───────────────────────────── 渲染表格 ─────────────────────────────
if [ "$MODE" = "save" ]; then
  : > "$BASE"
  awk -F'\t' '{print $1"\t"$4}' "$ROWS" > "$BASE"
fi

awk -F'\t' -v mode="$MODE" '
function w(s,   i,c,n){ n=0; for(i=1;i<=length(s);i++){ c=substr(s,i,1); n += (c ~ /[ -~]/)?1:2 } return n }
function pad(s, width,   p){ p=width-w(s); if(p<0)p=0; return s sprintf("%"p"s","") }
function rpad(s, width,  p){ p=width-w(s); if(p<0)p=0; return sprintf("%"p"s","") s }
BEGIN{
  # 显示列 ← TSV 字段：1←$2 场景, 2←$3 指标, 3←$4 值, 4←$5 门槛, 5←$6 结论, 6←$7 Δ
  names[1]="场景"; names[2]="关键指标"; names[3]="值"; names[4]="门槛"; names[5]="结论"; names[6]="Δ基线";
  nc = (mode=="cmp") ? 6 : 5
  n=0
}
{
  n++
  cell[n,1]=$2; cell[n,2]=$3; cell[n,3]=$4; cell[n,4]=$5; cell[n,5]=$6; cell[n,6]=$7
}
END{
  for(j=1;j<=nc;j++){ W[j]=w(names[j]); for(i=1;i<=n;i++) if(w(cell[i,j])>W[j]) W[j]=w(cell[i,j]) }
  sep="  "
  line=""
  for(j=1;j<=nc;j++) line = line pad(names[j], W[j]) (j<nc?sep:"")
  print line
  line=""
  for(j=1;j<=nc;j++){ s=""; for(t=1;t<=W[j];t++) s=s"-"; line = line s (j<nc?sep:"") }
  print line
  for(i=1;i<=n;i++){
    line = pad(cell[i,1],W[1]) sep pad(cell[i,2],W[2]) sep rpad(cell[i,3],W[3]) sep rpad(cell[i,4],W[4]) sep pad(cell[i,5],W[5])
    if(nc>=6) line = line sep rpad(cell[i,6],W[6])
    print line
  }
}
' "$ROWS"

echo
if [ "$MODE" = "cmp" ]; then
  echo "基线：$BASE（Δ = 本次 − 基线；缺项显示「—」）"
elif [ "$MODE" = "save" ]; then
  echo "已保存基线：$BASE（下次用 --baseline cmp 比对）"
else
  echo "提示：--baseline save 存基线 / --baseline cmp 比基线；日志在 .tmp/D/log/"
fi
echo "注意：pivot 两个场景**没有既定门槛**（标「参考」），它们是给 A 路（联合估计）用的新病根场景；"
echo "      skip 只表示「这项没跑」，绝不当成「通过」。"
