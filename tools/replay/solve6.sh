#!/usr/bin/env bash
# 真实数据的 6-DOF 分解（旋转 + 平移联合估计）+ 两个归因实验。
#
# 用法：
#   bash tools/replay/solve6.sh .tmp/rec/shelf2
#   bash tools/replay/solve6.sh .tmp/rec/shelf        # 对照（半途开录，不能当基准）
#   bash tools/replay/solve6.sh .tmp/rec/shelf2 --no-pivot --fast
#
# 只依赖 JDK，不需要 android.jar：Solve6 不碰任何安卓类。
#
# ⚠ 和 replay.sh 同一条纪律：编译输出先落日志再判退出码。
#    老写法 `javac ... | grep -v 警告 || true` 会把编译错误吞掉，然后拿旧 class 出数。
set -e
DIR="${1:?用法: solve6.sh <录制目录> [其他选项]}"
shift || true
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$HERE/.tmp/B/out"
LOGD="$HERE/.tmp/B"

mkdir -p "$OUT" "$LOGD"
rm -rf "$OUT"     # 不留旧 class：编不过就必须失败，不许"默默用上次的"
if ! javac -encoding UTF-8 -source 8 -target 8 -nowarn -d "$OUT" \
      "$HERE"/tools/replay/Rec.java \
      "$HERE"/tools/replay/Calib.java \
      "$HERE"/tools/replay/Solve6.java >"$LOGD/javac.log" 2>&1; then
  echo "✗ javac 失败（不会回退到旧 class）。日志：$LOGD/javac.log" >&2
  sed -n '1,40p' "$LOGD/javac.log" >&2
  exit 1
fi

java -Dfile.encoding=UTF-8 -cp "$OUT" com.dsh.scan.Calib --solve6 "$DIR" "$@"
