#!/usr/bin/env bash
# CLI contract for --bg-full-frame. No model weights: --bg-removal threshold on the
# 1024x736 fixture from trellis-test-bg-full-frame. Default --bg-only must stay a
# 472x472 square crop (see the fixture comment in src/test_bg_full_frame.cpp).
set -euo pipefail

CLI="${1:?usage: bg_full_frame_cli.sh <trellis-cli> [trellis-test-bg-full-frame]}"
if [ -n "${2:-}" ]; then
  TEST="$2"
else
  TEST="$(cd "$(dirname "$CLI")" && pwd)/trellis-test-bg-full-frame"
fi
if [ ! -x "$CLI" ] || [ ! -x "$TEST" ]; then
  echo "need executable trellis-cli and trellis-test-bg-full-frame" >&2
  exit 1
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

png_wh() {
  python3 - "$1" <<'PY'
import struct, sys
data = open(sys.argv[1], "rb").read(24)
if data[:8] != b"\x89PNG\r\n\x1a\n":
    raise SystemExit(f"not a png: {sys.argv[1]}")
w, h = struct.unpack(">II", data[16:24])
print(f"{w} {h}")
PY
}

fail() { echo "FAIL: $*" >&2; exit 1; }

"$TEST" write "$WORK/in.png"

"$CLI" --help >"$WORK/help.txt" 2>&1 || fail "trellis-cli --help failed"
grep -q -- '--bg-full-frame' "$WORK/help.txt" || fail "help does not document --bg-full-frame"
grep -q 'exact width and height' "$WORK/help.txt" || fail "help does not describe the full-frame size"

if "$CLI" --bg-full-frame --not-a-flag >"$WORK/bad.txt" 2>&1; then
  fail "--not-a-flag was accepted"
fi
grep -q 'unknown option: --not-a-flag' "$WORK/bad.txt" || fail "unknown-option diagnostic changed"
if grep -q 'unknown option: --bg-full-frame' "$WORK/bad.txt"; then
  fail "--bg-full-frame was rejected as an unknown option"
fi

if ! "$CLI" "$WORK/in.png" "$WORK/id-auto.glb" --bg-only --bg-full-frame \
      --bg-removal threshold --models "$WORK/no-models" >"$WORK/full.log" 2>&1; then
  cat "$WORK/full.log" >&2
  fail "full-frame --bg-only run failed"
fi
test -f "$WORK/id-auto_cutout.png" || fail "missing id-auto_cutout.png"
test ! -e "$WORK/id-auto.glb" || fail "bg-only wrote a GLB"
if find "$WORK" -name '*mask*' | grep -q .; then
  fail "a mask file was written; full-frame emits only the RGBA cutout"
fi
read -r FW FH < <(png_wh "$WORK/id-auto_cutout.png")
test "$FW" = 1024 && test "$FH" = 736 || fail "full-frame PNG is ${FW}x${FH}, expected 1024x736"
grep -q 'bg-removal cutout -> ' "$WORK/full.log" || fail "cutout path was not logged"
grep -q '\[bg-only\] done' "$WORK/full.log" || fail "bg-only did not finish"
"$TEST" check "$WORK/in.png" "$WORK/id-auto_cutout.png"

if ! "$CLI" "$WORK/in.png" "$WORK/cropped.glb" --bg-only \
      --bg-removal threshold --models "$WORK/no-models" >"$WORK/crop.log" 2>&1; then
  cat "$WORK/crop.log" >&2
  fail "default --bg-only run failed"
fi
test -f "$WORK/cropped_cutout.png" || fail "missing cropped_cutout.png"
read -r CW CH < <(png_wh "$WORK/cropped_cutout.png")
test "$CW" = 472 && test "$CH" = 472 || fail "default --bg-only PNG is ${CW}x${CH}, expected 472x472"

echo "BG_FULL_FRAME_CLI_OK"
