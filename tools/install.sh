#!/bin/bash
# install.sh —— 装「扫描」。逻辑照搬 dsh-eye/tools/install.sh（那套弹窗处理是踩出来的），
# 只是包名换成 com.dsh.scan、版本号从本工程 manifest 读。
#
# 用法：bash tools/install.sh [apk路径]
# 退出码：0 = 装上了；1 = 没装上（已把弹窗关掉并打印原因）
set -u
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL='*'

HERE="$(cd "$(dirname "$0")/.." && pwd)"
ADB="${ADB:-adb}"
if ! command -v "$ADB" >/dev/null 2>&1; then
  for c in "${ANDROID_HOME:-}/platform-tools/adb" "${ANDROID_SDK:-}/platform-tools/adb"; do
    [ -x "$c" ] && ADB="$c" && break
  done
fi
command -v "$ADB" >/dev/null 2>&1 || { echo "找不到 adb"; exit 1; }

PKG=com.dsh.scan
APK="${1:-$HERE/dsh-scan.apk}"
MANIFEST="$HERE/AndroidManifest.xml"
WANT_CODE=$(grep -o 'android:versionCode="[0-9]*"' "$MANIFEST" | head -1 | grep -o '[0-9]*')

AS() { timeout 15 "$ADB" shell "$@" 2>/dev/null; }
say() { echo "[install] $*"; }

WORK="$HERE/.tmp/install-work"
mkdir -p "$WORK"

AS "input keyevent KEYCODE_WAKEUP" >/dev/null 2>&1
AS "svc power stayon true" >/dev/null 2>&1
trap 'AS "svc power stayon false" >/dev/null 2>&1' EXIT

cur_code() { AS "dumpsys package $PKG | grep -m1 versionCode" | grep -o '[0-9]*' | head -1; }

# 抓一次 UI，返回「继续安装」按钮中心坐标（没有就空）。硬超 30 秒，卡住就算了。
button_center() {
  timeout 30 "$ADB" shell "uiautomator dump /sdcard/_inst.xml" >/dev/null 2>&1
  timeout 10 "$ADB" exec-out cat /sdcard/_inst.xml > "$WORK/ui.xml" 2>/dev/null
  [ -s "$WORK/ui.xml" ] || return 0
  python - "$WORK/ui.xml" <<'PY'
import re, sys
try:
    x = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
except Exception:
    sys.exit(0)
for m in re.finditer(r'text="继续安装"[^>]*?bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', x):
    x1, y1, x2, y2 = map(int, m.groups())
    print((x1 + x2) // 2, (y1 + y2) // 2)
    break
PY
}

# 点「继续安装」。第 1 次允许盲点（风险提示），第 2 次盲点纯净模式的坐标，
# 其余轮次**必须 dump 到按钮才点**（弹窗消失后盲点会落到「取消」上）。
tap_continue() {
  local c
  c=$(button_center)
  if [ -z "$c" ]; then
    case "${1:-0}" in
      1) c="777 2157" ;;
      2) c="542 1996" ;;
      *) return 1 ;;
    esac
  fi
  set -- $c
  say "点「继续安装」($1,$2)"
  AS "input tap $1 $2"
  return 0
}

cleanup_dialog() {
  if [ -n "$(button_center)" ]; then
    say "收尾：关掉残留弹窗"
    AS "input keyevent 4"; sleep 1; AS "input keyevent 4"
  fi
}

[ -f "$APK" ] || { echo "[install] ✗ 找不到 APK：$APK" >&2; exit 1; }
timeout 10 "$ADB" get-state >/dev/null 2>&1 || { echo "[install] ✗ 设备没连上" >&2; exit 1; }
say "目标 $PKG versionCode $WANT_CODE，包 $APK"

if [ "${FORCE:-0}" != "1" ] && [ "$(cur_code)" = "$WANT_CODE" ]; then
  say "设备上已经是这个版本，跳过（想覆盖装：FORCE=1 bash tools/install.sh）"; cleanup_dialog; exit 0
fi

# 市场开着时它的「纯净模式」弹窗是伪造的（按钮 enabled=false）⇒ 先干掉
AS "am force-stop com.huawei.appmarket" >/dev/null
AS "pm disable-user com.huawei.appmarket" >/dev/null

APK_WIN="$(cygpath -w "$APK" 2>/dev/null || echo "$APK")"
say "推送…"
timeout 60 "$ADB" push "$APK_WIN" /data/local/tmp/_dshscan.apk >/dev/null 2>&1 \
  || { echo "[install] ✗ 推送失败" >&2; exit 1; }
AS "am force-stop $PKG" >/dev/null

say "安装…"
( timeout 180 "$ADB" install -r -d "$APK_WIN" >"$WORK/pm.log" 2>&1 & )
sleep 4
tap_continue 1
sleep 4
tap_continue 2

ok=0
for i in $(seq 1 14); do
  if [ "$(cur_code)" = "$WANT_CODE" ]; then ok=1; break; fi
  sleep 2
  if [ "$i" = "6" ] || [ "$i" = "9" ] || [ "$i" = "12" ]; then tap_continue "$i" >/dev/null 2>&1; fi
done

if [ "$ok" = "1" ]; then
  AS "input tap 300 2161" >/dev/null 2>&1
  sleep 1
  AS "input keyevent 4" >/dev/null 2>&1
  cleanup_dialog
  say "✓ 装上了：versionCode=$WANT_CODE"
  exit 0
fi

echo "--- adb install 输出 ---" >&2
tail -8 "$WORK/pm.log" >&2 2>/dev/null
say "✗ 没装上（设备上还是 $(cur_code)）"
cleanup_dialog
exit 1
