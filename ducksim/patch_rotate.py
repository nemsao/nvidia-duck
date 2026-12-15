"""Thêm --rotate cho mediad vào một bản duck-sim-soccer (đường dẫn ở argv[1]); không làm gì nếu đã có."""
import sys

BS = chr(92)
path = sys.argv[1]
lines = open(path, encoding="utf-8").read().split("\n")
if any("--rotate " in line and "DUCK_SIM_CAMERA_ROTATE" in line for line in lines):
    print("already patched", path)
    raise SystemExit(0)
hits = [k for k, line in enumerate(lines) if '--sim-camera "127.0.0.1:$((FRAME_PORT + i))"' in line]
assert len(hits) == 1, hits
k = hits[0]
indent = lines[k][: len(lines[k]) - len(lines[k].lstrip())]
lines.insert(k + 1, indent + '--rotate "${DUCK_SIM_CAMERA_ROTATE:-0}" ' + BS)
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print("patched", path, "after line", k + 1)
