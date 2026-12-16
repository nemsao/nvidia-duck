"""Quay video một lượt của intent client trong duck-sim (báo cáo kiểm định GĐ4), chạy trong container ducksim:

  /opt/ducksim/microduck_rl/.venv/bin/python record_episode.py --duck -0.6 0.3 0.4 --ball 0.2 -0.2 --out /tmp/video/ep1

Trọng tài đặt vịt (tư thế đứng) và bóng, intent client chơi tới khi có bàn hoặc hết --seconds; trong lúc đó lấy toàn bộ qpos
của thế giới 20 lần mỗi giây qua cổng trọng tài. Sau đó render lại trong một mô hình MuJoCo riêng (không đụng tới duck-sim
đang chạy): nhìn cả sân từ trên cao, góc trên bên trái là ảnh camera ở đầu vịt, kèm thời gian và kết quả; ghép thành MP4
H.264 bằng GStreamer (x264enc).
"""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from soccer_server import soccer_build_world  # noqa: E402

SCENE = "/opt/ducksim/microduck_rl/src/mjlab_microduck/robot/microduck/scene_backlash.xml"
W, H, PIP_W, PIP_H, FPS = 960, 540, 320, 180, 20
parser = argparse.ArgumentParser()
parser.add_argument("--duck", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW"))
parser.add_argument("--ball", type=float, nargs=2, required=True, metavar=("X", "Y"))
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--npz", default="/opt/ducksim/policy_v2.npz")
parser.add_argument("--out", default="/tmp/video/ep")
args = parser.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

ref = socket.create_connection(("127.0.0.1", 7990))
rin = ref.makefile("r")


def ask(**msg):
    ref.sendall((json.dumps(msg) + "\n").encode())
    return json.loads(rin.readline())


# 1. Chơi một lượt, ghi qpos 20 lần mỗi giây.
ask(op="reset", duck=args.duck, ball=args.ball, stand=True)
time.sleep(2.5)
start = ask(op="status")["counts"]
client = subprocess.Popen(
    ["/opt/ducksim/microduck_rl/.venv/bin/python", "-m", "intent.client", "--npz", args.npz, "--field-x", "1.5",
     "--robot-sock", "/root/.cache/duck-sim/duck.sock", "--media-sock", "/root/.cache/duck-sim/duck-a-frame.sock",
     "--hfov", "72.8", "--seconds", str(args.seconds + 5), "--log", args.out + ".jsonl"],
    cwd="/opt/ducksim", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
times, qpos, outcome = [], [], "hết giờ"
t0 = time.monotonic()
while time.monotonic() - t0 < args.seconds:
    s = ask(op="qpos")
    times.append(time.monotonic() - t0)
    qpos.append(s["qpos"])
    counts = ask(op="status")["counts"]
    if counts.get("scored", 0) > start.get("scored", 0) or counts.get("own_goal", 0) > start.get("own_goal", 0):
        outcome = "ghi bàn" if counts.get("scored", 0) > start.get("scored", 0) else "phản lưới"
        break
    time.sleep(max(0.0, (len(times) / FPS) - (time.monotonic() - t0)))
client.send_signal(signal.SIGINT)
client.wait(timeout=5)
np.savez(args.out + "_traj.npz", t=np.array(times), qpos=np.array(qpos))
print(f"[VIDEO] {outcome} sau {times[-1]:.1f} s, {len(times)} khung", flush=True)

# 2. Render lại trong mô hình riêng, dựng y như soccer_server.
model = soccer_build_world(SCENE, 1)
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
data = mujoco.MjData(model)
head = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
turned = np.zeros(4)
mujoco.mju_mulQuat(turned, model.cam_quat[head], np.array([0.0, 1.0, 0.0, 0.0]))  # camera.py: quay 180° quanh trục x
model.cam_quat[head] = turned
view = mujoco.Renderer(model, height=H, width=W)
eye = mujoco.Renderer(model, height=PIP_H, width=PIP_W)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (0.0, 0.0, 0.0)
cam.distance, cam.elevation, cam.azimuth = 3.3, -55.0, 90.0  # nhìn từ phía -y: khung vàng (+x) ở bên phải
frames = args.out + "_frames"
shutil.rmtree(frames, ignore_errors=True)
os.makedirs(frames)
for k, (t, q) in enumerate(zip(times, qpos)):
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    view.update_scene(data, camera=cam)
    img = Image.fromarray(view.render())
    eye.update_scene(data, camera=head)
    img.paste(Image.fromarray(eye.render()), (8, 8))
    draw = ImageDraw.Draw(img)
    draw.rectangle((8, 8, 8 + PIP_W, 8 + PIP_H), outline=(255, 255, 255), width=2)
    # Chữ ASCII: phông mặc định của PIL không chắc có dấu tiếng Việt.
    end = {"ghi bàn": "GOAL", "phản lưới": "OWN GOAL", "hết giờ": "TIME OUT"}[outcome] if k == len(times) - 1 else ""
    draw.text((16, 16 + PIP_H), f"head camera   t = {t:5.1f} s   {end}", fill=(255, 255, 255))
    img.save(f"{frames}/f{k:05d}.png")
last = len(times) - 1
for extra in range(1, 2 * FPS):  # giữ khung cuối 2 s
    shutil.copy(f"{frames}/f{last:05d}.png", f"{frames}/f{last + extra:05d}.png")
Image.open(f"{frames}/f{last // 2:05d}.png").save(args.out + "_still.png")

# 3. Ghép MP4 H.264.
subprocess.run(
    ["gst-launch-1.0", "-q", "multifilesrc", f"location={frames}/f%05d.png", "index=0", f"caps=image/png,framerate={FPS}/1",
     "!", "pngdec", "!", "videoconvert", "!", "video/x-raw,format=I420", "!", "x264enc", "speed-preset=medium", "bitrate=2500",
     "!", "h264parse", "!", "mp4mux", "!", "filesink", f"location={args.out}.mp4"],
    check=True,
)
print(f"[VIDEO] {args.out}.mp4 ({os.path.getsize(args.out + '.mp4') / 1e6:.1f} MB)", flush=True)
