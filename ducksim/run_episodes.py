"""Chạy intent client trên sân bóng của duck-sim theo lượt, như bộ đánh giá Isaac Lab (kế hoạch GĐ4, tiêu chí 4).

  python3 run_episodes.py --episodes 50 --npz policy.npz [--seconds 120] [--out results.json]

Mỗi lượt: trọng tài (soccer_server.py, cổng 7990) đặt vịt và bóng ngẫu nhiên khắp sân như bài Real (cách thành 0,2 m, hướng
vịt bất kỳ; bóng cách vịt ít nhất 0,3 m), đợi vịt đứng vững, chạy intent client (tiến trình con) tới khi ghi bàn, phản lưới
hoặc hết giờ. Một kết nối robot.state riêng đếm cú sút (nhãn policy kick_*) và lần ngã (safety.fallen). In và ghi tỷ lệ ghi bàn
± sai số chuẩn, thời gian ghi bàn trung vị, phản lưới, ngã và sút mỗi lượt, tỷ lệ thời gian thấy bóng (từ log của client).
Chỉ cần thư viện chuẩn; client chạy bằng --python (có numpy).
"""

import argparse
import json
import math
import os
import random
import signal
import socket
import statistics
import subprocess
import threading
import time

FIELD_X, FIELD_Y, MARGIN = 1.5, 1.0, 0.2  # soccer_env_cfg.py, drill_env_cfg.py (reset cách thành 0,2 m)
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--seconds", type=float, default=120.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--npz", required=True)
parser.add_argument("--python", default="/opt/ducksim/microduck_rl/.venv/bin/python")
parser.add_argument("--client_dir", default="/opt/ducksim", help="thư mục chứa gói intent/")
parser.add_argument("--client_args", default="", help="thêm cho intent.client, vd. '--hfov 62'")
parser.add_argument("--robot_sock", default="/root/.cache/duck-sim/duck.sock")
parser.add_argument("--media_sock", default="/root/.cache/duck-sim/duck-a-frame.sock")
parser.add_argument("--referee", default="127.0.0.1:7990")
parser.add_argument("--settle_s", type=float, default=2.0)
parser.add_argument("--logs", default="/tmp/episodes")
parser.add_argument("--out", default="/tmp/episodes/results.json")
args = parser.parse_args()


class Referee:
    """Trọng tài trong soccer_server.py: một dòng JSON hỏi, một dòng JSON đáp."""

    def __init__(self, addr):
        host, port = addr.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=5)
        self.inp = self.sock.makefile("r")

    def ask(self, **msg):
        self.sock.sendall((json.dumps(msg) + "\n").encode())
        return json.loads(self.inp.readline())


class Watch(threading.Thread):
    """Nghe robot.state (10 Hz) để đếm cú sút và lần ngã trong lượt, độc lập với client."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.sock.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": "robot.subscribe", "params": {"hz": 10}}) + "\n").encode())
        self.kicks = self.falls = 0
        self._kicking = self._fallen = False

    def run(self):
        for line in self.sock.makefile("r"):
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("method") != "robot.state":
                continue
            st = msg["params"]
            kicking = str(st.get("policy", "")).startswith("kick")
            fallen = bool(st.get("safety", {}).get("fallen"))
            self.kicks += kicking and not self._kicking
            self.falls += fallen and not self._fallen
            self._kicking, self._fallen = kicking, fallen

    def reset(self):
        self.kicks = self.falls = 0


def place(rng):
    """Vịt và bóng ngẫu nhiên khắp sân như reset của bài Real; bóng cách vịt ít nhất 0,3 m."""
    mx, my = FIELD_X - MARGIN, FIELD_Y - MARGIN
    duck = [rng.uniform(-mx, mx), rng.uniform(-my, my), rng.uniform(-math.pi, math.pi)]
    while True:
        ball = [rng.uniform(-mx, mx), rng.uniform(-my, my)]
        if math.dist(ball, duck[:2]) >= 0.3:
            return duck, ball


def rpc(method, params):
    """Một lời gọi JSON-RPC tới robotd trên kết nối riêng; trả câu trả lời."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    s.connect(args.robot_sock)
    try:
        f = s.makefile("rw")
        f.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}) + "\n")
        f.flush()
        return json.loads(f.readline())
    finally:
        s.close()


def start_upright(duck, ball):
    """Vịt ở tư thế gốc, đứng thẳng (như reset của Isaac Lab) cùng bóng; robotd đã "đỗ" sau ba lần đứng dậy hỏng thì tắt
    rồi bật lại. Trả True khi vịt đứng vững (nghiêng < 25°, thân cao > 9 cm) sau settle_s."""
    for _ in range(3):
        ref.ask(op="reset", duck=duck, ball=ball, stand=True)
        rpc("robot.enable", {"on": True})
        time.sleep(args.settle_s)
        st = ref.ask(op="status")
        if st["tilt"] < 25.0 and st["duck"][2] > 0.09:
            return True
        rpc("robot.enable", {"on": False})
        time.sleep(1.0)
    return False


def seen_stats(log_path):
    """Tỷ lệ bước 10 Hz thấy bóng và thời điểm thấy lần đầu (s), từ log JSON-lines của client."""
    seen, first, t0 = [], None, None
    try:
        with open(log_path) as f:
            for line in f:
                row = json.loads(line)
                if "ball_seen" not in row:
                    continue  # dòng sự kiện cuối log
                t = row.get("t", row.get("time", 0.0))
                t0 = t if t0 is None else t0
                s = bool(row.get("ball_seen"))
                seen.append(s)
                if s and first is None:
                    first = t - t0
    except (OSError, ValueError):
        pass
    return (sum(seen) / len(seen) if seen else 0.0), first


os.makedirs(args.logs, exist_ok=True)
rng = random.Random(args.seed)
ref = Referee(args.referee)
watch = Watch(args.robot_sock)
watch.start()
rows = []
for k in range(args.episodes):
    duck, ball = place(rng)
    if not start_upright(duck, ball):
        rows.append({"episode": k, "outcome": "not_upright", "duck": duck, "ball": ball})
        print(f"[TWIN] lượt {k + 1}/{args.episodes}: vịt không đứng dậy được, bỏ lượt", flush=True)
        continue
    watch.reset()
    log = os.path.join(args.logs, f"ep{k:03d}.jsonl")
    cmd = [args.python, "-m", "intent.client", "--npz", args.npz, "--field-x", str(FIELD_X), "--robot-sock", args.robot_sock,
           "--media-sock", args.media_sock,
           "--seconds", str(args.seconds + 5), "--log", log] + args.client_args.split()
    client = subprocess.Popen(cmd, cwd=args.client_dir, stdout=subprocess.DEVNULL, stderr=open(log + ".err", "w"))
    t0, outcome = time.monotonic(), "time_out"
    start = ref.ask(op="status")["counts"]  # bộ đếm cộng dồn của trọng tài (danh sách sự kiện chỉ giữ vài cái cuối)
    outs = 0
    trace = open(log.replace(".jsonl", ".trace.jsonl"), "w")  # vị trí thật (trọng tài) 5 lần mỗi giây, để so với log client
    polls = 0
    while time.monotonic() - t0 < args.seconds:
        time.sleep(0.1)
        if client.poll() is not None:
            outcome = "client_exit"
            break
        status = ref.ask(op="status")
        counts = status["counts"]
        polls += 1
        if polls % 2 == 0:
            trace.write(json.dumps({"t": time.time(), "duck": status["duck"], "ball": status["ball"][:2], "tilt": status["tilt"]}) + "\n")
        outs = counts.get("out", 0) - start.get("out", 0)
        if counts.get("scored", 0) > start.get("scored", 0) or counts.get("own_goal", 0) > start.get("own_goal", 0):
            outcome = "scored" if counts.get("scored", 0) > start.get("scored", 0) else "own_goal"
            break
    elapsed = time.monotonic() - t0
    trace.close()
    if client.poll() is None:
        client.send_signal(signal.SIGINT)  # client tự gửi lệnh đứng yên, đầu về giữa rồi thoát
        try:
            client.wait(timeout=3)
        except subprocess.TimeoutExpired:
            client.kill()
    seen_frac, first_seen = seen_stats(log)
    rows.append({"episode": k, "outcome": outcome, "time_s": round(elapsed, 2), "kicks": watch.kicks, "falls": watch.falls, "outs": outs,
                 "seen_frac": round(seen_frac, 3), "first_seen_s": first_seen, "duck": duck, "ball": ball})
    print(f"[TWIN] lượt {k + 1}/{args.episodes}: {outcome} sau {elapsed:.1f} s, sút {watch.kicks}, ngã {watch.falls}, "
          f"thấy bóng {seen_frac:.0%}", flush=True)

played = [r for r in rows if r["outcome"] != "not_upright"]  # lượt vịt không đứng dậy được thì không tính
n = max(len(played), 1)
goals = [r for r in played if r["outcome"] == "scored"]
p = len(goals) / n
summary = {
    "episodes": len(played),
    "not_upright": len(rows) - len(played),
    "goal_rate": p,
    "goal_se": math.sqrt(p * (1 - p) / n),
    "own_goal_rate": sum(r["outcome"] == "own_goal" for r in played) / n,
    "client_exit": sum(r["outcome"] == "client_exit" for r in played),
    "time_to_goal_median_s": statistics.median(r["time_s"] for r in goals) if goals else None,
    "falls_per_episode": sum(r["falls"] for r in played) / n,
    "kicks_per_episode": sum(r["kicks"] for r in played) / n,
    "outs_per_episode": sum(r["outs"] for r in played) / n,
    "seen_frac": sum(r["seen_frac"] for r in played) / n,
    "found_within_30s": sum(r["first_seen_s"] is not None and r["first_seen_s"] <= 30 for r in played) / n,
    "rows": rows,
}
with open(args.out, "w") as f:
    json.dump(summary, f, indent=1)
print(f"[TWIN] {n} lượt × {args.seconds:g} s: ghi bàn {p:.1%} ± {summary['goal_se']:.1%}, phản lưới "
      f"{summary['own_goal_rate']:.1%}, thời gian ghi bàn trung vị {summary['time_to_goal_median_s']} s, ngã "
      f"{summary['falls_per_episode']:.2f}/lượt, sút {summary['kicks_per_episode']:.2f}/lượt, thấy bóng {summary['seen_frac']:.0%} "
      f"thời gian, tìm thấy trong 30 s {summary['found_within_30s']:.0%}; client tự thoát {summary['client_exit']} lượt", flush=True)
