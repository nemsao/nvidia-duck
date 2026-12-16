"""Thử luật sút bản 3e của intent client trên duck-sim (robotd + mediad + MuJoCo thật của Pollen), không cần não đã train.

Vịt đứng cách vạch khung tấn công 1 m, nhìn về khung. Não giả, vận tốc luôn 0: 3 s đầu nhìn khung (để biết khung ở đâu), bóng
cách thân 0,4 m; 3–6 s nhìn bóng trong lúc bóng được kéo dần về điểm sút (như lúc vịt tới gần bóng, đầu bám theo); từ 6 s xin
sút. Runtime của client phải: đứng nhìn bóng 0,5 s, thấy bóng và bóng đứng yên, đầu về giữa 0,6 s, robot.do kick_left /
kick_right. In mỗi trường hợp: tỷ lệ thấy bóng và sai số ước lượng ở điểm sút, các chế độ đã qua, bóng đi bao xa, vào khung không.

  docker exec ducksim python3 /opt/ducksim/soccer/kick_protocol.py
"""

import json
import math
import socket
import sys
import threading
import time

import numpy as np

sys.path.insert(0, "/opt/ducksim")
from intent import brain as B  # noqa: E402
from intent import client  # noqa: E402

FIELD_X = 1.5
REF = ("127.0.0.1", 7990)
ROBOT_SOCK = "/root/.cache/duck-sim/duck.sock"
MEDIA_SOCK = "/root/.cache/duck-sim/duck-a-frame.sock"
NAMES = {B.WALK: "đi", B.DOWN: "ngã", B.KICK: "sút", B.PREP: "nhìn bóng", B.READY: "đầu về giữa"}

ref = socket.create_connection(REF)
rin = ref.makefile("r")


def ask(**m):
    ref.sendall((json.dumps(m) + "\n").encode())
    return json.loads(rin.readline())


def rpc(method, params):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(5)
    s.connect(ROBOT_SOCK)
    f = s.makefile("rw")
    f.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
    f.flush()
    r = json.loads(f.readline())
    s.close()
    return r


class Scripted:
    """Não giả 5 hành động: (vx, vy, wz, nhìn khung > 0, xin sút > 0)."""

    layers = [(np.zeros((5, 25), np.float32), np.zeros(5, np.float32))]

    def __call__(self, obs):
        t = time.monotonic() - T0[0]
        return np.array((0.0, 0.0, 0.0, 1.0 if t < 3.0 else -1.0, 1.0 if t >= 6.0 else -1.0), np.float32)


T0 = [0.0]


def bring_ball(x, y, yaw, bx, by):
    """3–5 s: kéo bóng từ 0,4 m về (bx, by) theo từng bước 0,25 s, rồi để yên."""
    c, s = math.cos(yaw), math.sin(yaw)
    while time.monotonic() - T0[0] < 3.0:
        time.sleep(0.02)
    for k in range(1, 9):
        f = k / 8
        rx = 0.40 + (bx - 0.40) * f
        ask(op="reset", duck=[x, y, yaw], ball=[x + c * rx - s * by, y + s * rx + c * by])
        time.sleep(0.25)


modes = []


class Watched(B.Brain):
    def tick(self, tilt_deg, dt=0.02):
        it = super().tick(tilt_deg, dt)
        if not modes or modes[-1][0] != it.mode:
            modes.append((it.mode, time.monotonic()))
        return it


client.Policy = lambda path: Scripted()
client.Brain = Watched

cases = [  # (vịt x, vịt y, bóng x so với thân, bóng y so với thân)
    (FIELD_X - 1.0, 0.0, 0.10, -0.042),
    (FIELD_X - 1.0, 0.0, 0.11, -0.042),
    (FIELD_X - 1.0, 0.0, 0.09, -0.042),
    (FIELD_X - 1.0, -0.15, 0.10, 0.042),
    (FIELD_X - 1.0, -0.15, 0.11, 0.042),
]
for dx, dy, bx, by in cases:
    for _ in range(3):  # vịt đứng vững rồi mới đặt bóng theo tư thế thật
        ask(op="reset", duck=[dx, dy, 0.0], ball=[-1.0, 0.8], stand=True)
        rpc("robot.enable", {"on": True})
        time.sleep(2.5)
        st = ask(op="status")
        if st["tilt"] < 25.0 and st["duck"][2] > 0.09:
            break
    x, y, yaw = st["duck"][0], st["duck"][1], st["duck"][3]
    c, s = math.cos(yaw), math.sin(yaw)
    ball0 = [x + c * bx - s * by, y + s * bx + c * by]
    ask(op="reset", duck=[x, y, yaw], ball=[x + c * 0.40 - s * by, y + s * 0.40 + c * by])
    before = ask(op="status")["counts"]
    modes.clear()
    T0[0] = t0 = time.monotonic()
    mover = threading.Thread(target=bring_ball, args=(x, y, yaw, bx, by))
    mover.start()
    client.main(["--npz", "scripted", "--field-x", str(FIELD_X), "--robot-sock", ROBOT_SOCK, "--media-sock", MEDIA_SOCK,
                 "--hfov", "72.8", "--seconds", "12", "--log", "/tmp/kick_protocol.jsonl"])
    mover.join()
    rows = [json.loads(line) for line in open("/tmp/kick_protocol.jsonl")]
    near = [r for r in rows if 5.0 <= r["t"] - rows[0]["t"] < 6.0]  # bóng đã ở điểm sút, đầu nhìn bóng, chưa xin sút
    seen = [r for r in near if r["ball_seen"]]
    err = [math.hypot(r["ball_b"][0] - bx, r["ball_b"][1] - by) for r in seen]
    goal = any(all(r["posts_seen"][:2]) for r in rows if r["t"] - rows[0]["t"] < 3.0)
    st = ask(op="status")
    b = st["ball"]
    moved = math.hypot(b[0] - ball0[0], b[1] - ball0[1])
    scored = st["counts"].get("scored", 0) - before.get("scored", 0)
    path = " → ".join(f"{NAMES.get(m, m)} {t - t0:.1f}s" for m, t in modes)
    side = "phải" if by < 0 else "trái"
    look = f"thấy khung {'có' if goal else 'KHÔNG'}; ở điểm sút thấy bóng {len(seen)}/{len(near)} bước" + (
        f", sai trung vị {sorted(err)[len(err) // 2] * 100:.1f} cm" if err else "")
    print(f"[KICK] bóng {bx:.2f} m, chân {side}: {look}; {path}; bóng đi {moved:.2f} m, "
          f"{'VÀO KHUNG' if scored else 'không vào'} (bóng ở x {b[0]:.2f}, y {b[1]:+.2f})", flush=True)
