#!/bin/sh
# Sinh lại scripts/duck-sim-soccer từ scripts/duck-sim của microduck (chạy trong container ducksim).
# Hai chỗ khác: (1) body là soccer_server.py (sân bóng + trọng tài) thay cho mjlab_microduck.sim.body_server;
# (2) mediad chạy với --rotate ${DUCK_SIM_CAMERA_ROTATE:-0}: ảnh camera của twin này (microduck main + microduck_rl
# develop) đã đứng thẳng, nên không được xoay thêm một phần tư vòng như với bo Zero 3W (mặc định khi twin không khai bo).
set -eu
src=/opt/ducksim/microduck/scripts/duck-sim
dst=/opt/ducksim/microduck/scripts/duck-sim-soccer
tmp="$dst.new"
cp "$src" "$tmp"
sed -i 's|"$PY_BIN" -m mjlab_microduck.sim.body_server|"$PY_BIN" /opt/ducksim/soccer/soccer_server.py --label body_server|' "$tmp"
grep -q 'soccer_server.py --label body_server' "$tmp" || { echo "the body_server launch line is not where it was" >&2; exit 1; }
python3 "$(dirname "$0")/patch_rotate.py" "$tmp"
chmod +x "$tmp"
mv "$tmp" "$dst"
echo "wrote $dst"
