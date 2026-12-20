#!/bin/bash
# build.sh —— 编译「扫描」（DSH Scan）。**零 Gradle、零 NDK**，只用 SDK 里的
#             android.jar / d8.jar / aapt2 / apksigner，加一份 ORT 的 jar + .so。
#
# 为什么不与 dsh-eye 共用 build.sh：那个 App 是「零三方库」的招牌，一旦掺进
# ORT 的 .so，它的体积/审计叙事就变了。两边各留一份，各改各的，互不影响。
#
# 沿用 dsh-eye 踩出来的三条：
#   · JDK 17 不认 d8.bat 里的 -Djava.ext.dirs → 直接 java -cp d8.jar
#   · javac 默认 GBK，中文注释会炸 → 必须 -encoding UTF-8
#   · 别把源文件塞进命令行（Windows 参数上限），用 @argfile，且路径要转成 d:/x
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

SDK="${ANDROID_SDK:-${ANDROID_HOME:-}}"
[ -n "$SDK" ] || { echo "找不到 Android SDK：设 ANDROID_SDK 或 ANDROID_HOME"; exit 1; }

AJ=""
for d in "$SDK"/platforms/android-*; do [ -f "$d/android.jar" ] && AJ="$d/android.jar"; done
[ -f "$AJ" ] || { echo "缺 android.jar（SDK=$SDK）"; exit 1; }

BT=""
for d in "$SDK"/build-tools/*; do [ -f "$d/lib/d8.jar" ] && BT="$d"; done
[ -n "$BT" ] || { echo "缺 build-tools（d8.jar）"; exit 1; }
AAPT2="$BT/aapt2.exe"; [ -f "$AAPT2" ] || AAPT2="$BT/aapt2"

# python 只干两件事：缺图标时画一个、往 apk 里塞 dex/assets/so
PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3

OUT="$HERE/build"
APK="$HERE/dsh-scan.apk"

echo "[0/7] 依赖"
[ -f libs/onnxruntime.jar ] && [ -d prebuilt/arm64-v8a ] && [ -f assets/zipdepth_fp32.onnx ] || {
  echo "  缺依赖，先跑：bash tools/fetch-deps.sh"; exit 1; }

if ls res/mipmap-xxhdpi/ic_launcher.* >/dev/null 2>&1; then :; else "$PY" tools/make-icon.py; fi

# 产物目录清空（残留 .class 会被打进包；不用 rm -rf，这台机器的 safe-bin 会 SIGTERM）
if [ -d "$OUT" ]; then
  find "$OUT" -type f -delete
  find "$OUT" -depth -type d -exec rmdir {} \; 2>/dev/null || true
fi
mkdir -p "$OUT/classes" "$OUT/dex" "$OUT/res"

toWin() { sed 's|^/\([a-zA-Z]\)/|\1:/|'; }
AJW="$(echo "$AJ" | toWin)"
JARW="$(echo "$(cd libs && pwd)/onnxruntime.jar" | toWin)"

echo "[1/7] javac（-encoding UTF-8）"
find src -name '*.java' | toWin > "$OUT/src.list"
javac -encoding UTF-8 -source 8 -target 8 -nowarn \
  -classpath "$AJW;$JARW" \
  -d "$OUT/classes" "@$OUT/src.list"

echo "[2/7] d8（含 ORT 的 Java 门面）"
find "$OUT/classes" -name '*.class' | toWin > "$OUT/classes.list"
echo "$JARW" >> "$OUT/classes.list"
java -cp "$BT/lib/d8.jar" com.android.tools.r8.D8 \
  --lib "$AJW" --min-api 26 \
  --output "$OUT/dex" "@$OUT/classes.list"

echo "[3/7] aapt2 compile"
"$AAPT2" compile --dir res -o "$OUT/res.zip"

echo "[4/7] aapt2 link"
"$AAPT2" link -o "$OUT/unsigned.apk" -I "$AJW" \
  --manifest AndroidManifest.xml \
  --min-sdk-version 26 --target-sdk-version 29 \
  "$OUT/res.zip"

echo "[5/7] 塞 classes.dex + assets + lib/arm64-v8a"
cp "$OUT/dex/classes.dex" "$OUT/classes.dex"
"$PY" - "$OUT/unsigned.apk" "$OUT/classes.dex" "$HERE/assets" "$HERE/prebuilt" <<'PY'
import os, shutil, sys, zipfile
apk, dex, assets, prebuilt = sys.argv[1:5]
tmp = apk + ".tmp"
shutil.move(apk, tmp)
n = 0
with zipfile.ZipFile(tmp, "a", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    z.write(dex, "classes.dex")
    for root, _, files in os.walk(assets):
        for name in sorted(files):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, assets).replace("\\", "/")
            z.write(full, "assets/" + rel)
            n += 1
    for root, _, files in os.walk(prebuilt):
        for name in sorted(files):
            if not name.endswith(".so"):
                continue
            full = os.path.join(root, name)
            abi = os.path.basename(root)
            # 原生库放 lib/<abi>/：Android 装包时按 extractNativeLibs=true 解到 nativeLibraryDir，
            # System.loadLibrary 才找得到（改名或换目录都会变成 UnsatisfiedLinkError）
            z.write(full, "lib/" + abi + "/" + name)
            n += 1
shutil.move(tmp, apk)
print("  已打入 %d 个附加文件" % n)
PY

echo "[6/7] 对齐（zipalign -p：让 .so 能 mmap，虽然这里 extractNativeLibs=true 用不上，但一次到位）"
ZA="$BT/zipalign.exe"; [ -f "$ZA" ] || ZA="$BT/zipalign"
if [ -x "$ZA" ]; then
  "$ZA" -f -p 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"
else
  cp "$OUT/unsigned.apk" "$OUT/aligned.apk"
fi

echo "[7/7] 签名"
if [ ! -f dsh-scan.keystore ]; then
  keytool -genkeypair -keystore dsh-scan.keystore -alias dsh -keyalg RSA \
    -keysize 2048 -validity 10000 -storepass android -keypass android \
    -dname "CN=DSH Scan, O=DSH, C=CN" 2>/dev/null
fi
java -jar "$BT/lib/apksigner.jar" sign --ks dsh-scan.keystore --ks-pass pass:android \
  --key-pass pass:android --out "$APK" "$OUT/aligned.apk"

ls -lh "$APK"
echo "OK → $APK"
