"""Phân tích các lượt run_episodes.py trong duck-sim: ghép log của intent client (ước lượng) với vị trí thật của trọng tài.

  python3 analyze_twin.py /tmp/ep10

In cho từng lượt và cả bộ: sai số vị trí bóng ước lượng so với thật theo khoảng cách (như bảng của check_real.py), tỷ lệ thời
gian vịt ở gần bóng, bóng tiến về khung tấn công được bao xa, thời gian bóng nằm sát thành. Chỉ cần numpy.
"""

import glob
import json
import math
import os
import sys

import numpy as np

FIELD_X, FIELD_Y = 1.5, 1.0
BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0))


def load(path):
    try:
        return [json.loads(line) for line in open(path)]
    except OSError:
        return []


def body(p, duck):
    """Điểm thế giới (x, y) vào khung thân của vịt [x, y, z, yaw]."""
    c, s = math.cos(duck[3]), math.sin(duck[3])
    dx, dy = p[0] - duck[0], p[1] - duck[1]
    return c * dx + s * dy, -s * dx + c * dy


folder = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ep10"
errors, dists, near_all, sides_all = [], [], [], []
for log in sorted(glob.glob(os.path.join(folder, "ep[0-9][0-9][0-9].jsonl"))):
    rows = [r for r in load(log) if "ball_seen" in r]
    trace = load(log.replace(".jsonl", ".trace.jsonl"))
    if not rows or not trace:
        continue
    tt = np.array([r["t"] for r in trace])
    err, near, side = [], [], []
    for r in rows:
        k = int(np.abs(tt - r["t"]).argmin())
        if abs(tt[k] - r["t"]) > 0.15:
            continue
        duck, ball = trace[k]["duck"], trace[k]["ball"]
        true_b = body(ball, duck)
        d = math.hypot(*true_b)
        near.append(d < 0.3)
        side.append(abs(ball[1]) > FIELD_Y - 0.05 or (abs(ball[0]) > FIELD_X - 0.05 and abs(ball[1]) > 0.3))
        if r["ball_seen"]:
            e = math.hypot(r["ball_b"][0] - true_b[0], r["ball_b"][1] - true_b[1])
            err.append(e)
            errors.append(e)
            dists.append(d)
    x0, x1 = trace[0]["ball"][0], trace[-1]["ball"][0]
    near_all += near
    sides_all += side
    e = np.array(err) if err else np.zeros(1)
    print(f"[TWIN] {os.path.basename(log)}: {len(rows)} lần nghĩ, gần bóng (< 0,3 m) {np.mean(near):.0%} thời gian, bóng sát thành "
          f"{np.mean(side):.0%}, bóng x {x0:+.2f} → {x1:+.2f}; sai số bóng ước lượng trung vị {np.median(e) * 100:.1f} cm", flush=True)

errors, dists = np.array(errors), np.array(dists)
print(f"[TWIN] cả bộ: gần bóng {np.mean(near_all):.0%} thời gian, bóng sát thành {np.mean(sides_all):.0%}", flush=True)
for lo, hi in BINS:
    m = (dists >= lo) & (dists < hi)
    if m.any():
        print(f"[TWIN] bóng cách {lo:.1f}-{hi:.1f} m ({int(m.sum())} mẫu): sai trung vị {np.median(errors[m]) * 100:.1f} cm, "
              f"90% dưới {np.quantile(errors[m], 0.9) * 100:.1f} cm", flush=True)
