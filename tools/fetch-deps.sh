#!/bin/bash
# fetch-deps.sh —— 把「扫描」要用的三方件一次性拉齐（幂等，可反复跑）。
#
# 三样东西：
#   1. libs/onnxruntime.jar          ORT Java API（只有 108 KB，是纯 Java 门面）
#   2. prebuilt/arm64-v8a/*.so       ORT 原生推理引擎（arm64 一份，别的 ABI 丢掉）
#   3. assets/zipdepth_fp32.onnx     ZipDepth 单目深度网络
#
# 🔴 为什么用 ONNX Runtime 而不是方案里写的 ncnn：
#    ncnn 没有 Java API，只能自己写 JNI —— 而这台机器**没装 NDK**（SDK 下没有 ndk/ 目录）。
#    ORT 的 AAR 自带 Java 门面 + 预编译 .so，手工 javac/d8 就能用，**零 NDK、零转换**，
#    而且跑的就是 PC 上那份 onnx 本体 ⇒ 手机和 PC 的数值能逐位对齐（P0 验收要这个）。
#    等 P1 的 cost volume 真的卡性能了，再回来上 NDK + ncnn，不影响上层代码。
#
# 用法：
#   bash tools/fetch-deps.sh                 # 自动找模型（D:/Datasets/zipdepth 或 $MODEL_SRC）
#   MODEL_SRC=/path/to/zipdepth_fp32.onnx bash tools/fetch-deps.sh
set -eu
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"

ORT_VER="${ORT_VER:-1.20.0}"
# 阿里云镜像优先（Maven Central 直连偶发几十 KB/s）
MIRROR="${ORT_MIRROR:-https://maven.aliyun.com/repository/public}"
FALLBACK="https://repo1.maven.org/maven2"
AAR="ort-$ORT_VER.aar"

say() { echo "[deps] $*"; }

mkdir -p libs prebuilt/arm64-v8a assets .deps

# ── 1. ORT AAR ───────────────────────────────────────────────────────────────
if [ -f libs/onnxruntime.jar ] && [ -f prebuilt/arm64-v8a/libonnxruntime.so ]; then
  say "ORT 已就绪，跳过下载"
else
  if [ ! -f ".deps/$AAR" ]; then
    say "下载 onnxruntime-android $ORT_VER"
    ( cd .deps
      curl -fL --retry 3 -o "$AAR" \
        "$MIRROR/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VER/onnxruntime-android-$ORT_VER.aar" \
      || curl -fL --retry 3 -o "$AAR" \
        "$FALLBACK/com/microsoft/onnxruntime/onnxruntime-android/$ORT_VER/onnxruntime-android-$ORT_VER.aar" )
  fi
  say "解出 classes.jar 与 arm64 .so"
  rm -rf .deps/x && mkdir -p .deps/x
  unzip -o -q ".deps/$AAR" classes.jar 'jni/arm64-v8a/*' -d .deps/x
  cp .deps/x/classes.jar libs/onnxruntime.jar
  # 只留 arm64-v8a：APK 里放四份 .so 要多 20 MB，而这台手机是 arm64-v8a
  cp .deps/x/jni/arm64-v8a/*.so prebuilt/arm64-v8a/
  rm -rf .deps/x
fi
ls -lh libs/onnxruntime.jar prebuilt/arm64-v8a/*.so

# ── 2. 模型 ──────────────────────────────────────────────────────────────────
if [ -f assets/zipdepth_fp32.onnx ]; then
  say "模型已就绪，跳过"
else
  MODEL="${MODEL_SRC:-}"
  if [ -z "$MODEL" ]; then
    for c in "D:/Datasets/zipdepth/zipdepth_fp32.onnx" \
             "$HERE/../../dsh-play-now/models/zipdepth_fp32.onnx"; do
      [ -f "$c" ] && MODEL="$c" && break
    done
  fi
  [ -n "$MODEL" ] && [ -f "$MODEL" ] || {
    echo "找不到 zipdepth_fp32.onnx：设 MODEL_SRC=<路径>"; exit 1; }
  say "拷模型 $MODEL"
  cp "$MODEL" assets/zipdepth_fp32.onnx
fi

ls -lh assets/zipdepth_fp32.onnx
say "完成"
