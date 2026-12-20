#!/usr/bin/env bash
# 在电脑上重放一段真机录制（由 App 的「录制」按钮产生）。
#
# 用法：
#   bash tools/replay/replay.sh dump/rec-1797071167746
#   bash tools/replay/replay.sh <目录> --no-hint     # 不用录制里的陀螺先验（看"纯 ICP"能走多远）
#
# 输出：保真校验、逐帧耗时、融合/跳过统计、各平面 RMS、以及 replay-top.ppm / replay-side.ppm
#      （ppm 用 python cv2 或 ffmpeg 转 png 即可看）。
#
# ⚠ 编译失败**必须**让调用方看见（曾经踩过）：
#    老写法是 `javac ... 2>&1 | grep -v 警告 || true`。管道的退出码是 grep 的，
#    javac 失败（比如清单里漏了 Tracker 依赖的 GyroPrior）时 grep 照样返回 0，
#    于是脚本继续用 .tmp/replay/out 里的**旧 class** 跑出一屏"正常"的数字 ——
#    看起来像"改了代码没反应"。现在改成：先删旧 class、编译输出落日志、失败即 exit 1。
set -e
DIR="${1:?用法: replay.sh <录制目录> [--no-hint]}"
shift || true
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$HERE/.tmp/replay/out"
LOGD="$HERE/.tmp/replay"
SDK="${ANDROID_SDK:-D:/Android/android-sdk}"
JAR="$SDK/platforms/android-33/android.jar"

[ -f "$JAR" ] || { echo "✗ 找不到 android.jar：$JAR（设 ANDROID_SDK=<sdk 根目录>）" >&2; exit 1; }
mkdir -p "$OUT" "$LOGD"
# 清掉上一次的 class：任何"编译没成功但把旧 class 当新代码用"的路径都从这里被堵死
rm -rf "$OUT"

# 只编"能脱离安卓跑"的那几个（DepthNet/Imu/MainActivity 要 onnxruntime 和安卓框架，重放用不到）。
# 🔴 清单必须包含 Tracker 的所有依赖，少一个就编不过（GyroTrust / GyroPrior 两个都要）。
SOURCES=(
  "$HERE"/src/com/dsh/scan/Stitch.java
  "$HERE"/src/com/dsh/scan/Tsdf.java
  "$HERE"/src/com/dsh/scan/Tracker.java
  "$HERE"/src/com/dsh/scan/Icp.java
  "$HERE"/src/com/dsh/scan/Frame.java
  "$HERE"/src/com/dsh/scan/Raycast.java
  "$HERE"/src/com/dsh/scan/Cloud.java
  "$HERE"/src/com/dsh/scan/MonoScale.java
  "$HERE"/src/com/dsh/scan/ScaleAlign.java
  "$HERE"/src/com/dsh/scan/FuseGate.java
  "$HERE"/src/com/dsh/scan/FrameSelector.java
  "$HERE"/src/com/dsh/scan/PoseGuard.java
  "$HERE"/src/com/dsh/scan/GyroTrust.java
  "$HERE"/src/com/dsh/scan/GyroPrior.java
  "$HERE"/src/com/dsh/scan/SelfTest.java
  "$HERE"/src/com/dsh/scan/GyroStill.java
  "$HERE"/tools/replay/Replay.java
  "$HERE"/tools/replay/FuseOnly.java
  "$HERE"/tools/replay/FuseSfm.java
  "$HERE"/tools/replay/MapDiff.java
  "$HERE"/tools/replay/Rec.java
  "$HERE"/tools/replay/Refilter.java
  "$HERE"/src/com/dsh/scan/DepthFilter.java
  "$HERE"/src/com/dsh/scan/FlowPrior.java
  # --- 2026-12-13 新增（任务 C/E 的产物，Refilter 与探针都依赖） ---
  "$HERE"/src/com/dsh/scan/MotionField.java
  "$HERE"/src/com/dsh/scan/Keyframes.java
  "$HERE"/src/com/dsh/scan/PoseGraph.java
  # 保真校验与三个受控实验台（都有 main，编译进同目录便于随代码演进一起被检查）
  "$HERE"/tools/replay/Fidelity.java
  "$HERE"/tools/replay/IcpProbe.java
  "$HERE"/tools/replay/MotionFieldProbe.java
  "$HERE"/tools/replay/PoseGraphProbe.java
  "$HERE"/tools/replay/PhoneSim.java
)
for f in "${SOURCES[@]}"; do
  [ -f "$f" ] || { echo "✗ 编译清单里的文件不存在：$f" >&2; exit 1; }
done

if ! javac -encoding UTF-8 -source 8 -target 8 -nowarn -classpath "$JAR" -d "$OUT" \
      "${SOURCES[@]}" >"$LOGD/javac.log" 2>&1; then
  echo "✗ javac 失败（不会回退到旧 class）。日志：$LOGD/javac.log" >&2
  sed -n '1,40p' "$LOGD/javac.log" >&2
  exit 1
fi

java -Dfile.encoding=UTF-8 -cp "$OUT" com.dsh.scan.Replay "$DIR" "$@"
