#!/usr/bin/env bash
# run.sh <name> [额外 -D 属性] -- <Refilter 参数...>
# 跑一次 Refilter，把地图存成 .tmp/ab/<name>.bin 并评分。
set -u
cd D:/deepseek/3-Life/phone/dsh-scan || exit 1
NAME="$1"; shift
PROPS=""
if [ "${1:-}" = "--props" ]; then shift; PROPS="$1"; shift; fi
[ "${1:-}" = "--" ] && shift
D=.tmp/rec/v14/rec-1797163845431
mkdir -p .tmp/ab
JAVA_TOOL_OPTIONS="-Dfile.encoding=UTF-8 $PROPS" \
  java -cp .tmp/replay/out com.dsh.scan.Refilter "$D" "$@" 2>&1 | tee ".tmp/ab/$NAME.log" | grep -E "融合 |轨迹|朝向最大|深度尺度|ICP 修正|地图 |开关" 
cp "$D/map-refilter.bin" ".tmp/ab/$NAME.bin" 2>/dev/null
D:/asr-local/.venv/Scripts/python.exe tools/map_quality.py ".tmp/ab/$NAME.bin" | sed "s|.tmp/ab/$NAME.bin|$NAME|"
