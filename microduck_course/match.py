"""Trận 1 đấu 1 giữa hai não bài Real (match_env_cfg.py), xem trực tiếp trên trình duyệt (Viser, cổng 8080 trong container):

  python match.py --brain_a .../v3h/exported/policy.npz --brain_b .../v2/exported/policy.npz --viz viser

Vịt A (nửa sân -x, đá vào khung vàng) và vịt B (nửa sân +x, đá vào khung xanh), mỗi con một não policy.npz của
export_policy.py (A: 5 hành động, B: 4). Chạy theo thời gian thật (--speed); in tỉ số mỗi khi có bàn và mỗi 30 s.
"""

import argparse
import sys
import time

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Soccer-Match-MicroDuck", help="bản RTX: IsaacContrib-Soccer-MatchRtx-MicroDuck")
parser.add_argument("--brain_a", required=True, help="policy.npz của vịt A (5 hành động, bài RealV3h)")
parser.add_argument("--brain_b", required=True, help="policy.npz của vịt B (4 hành động, bài RealV2)")
parser.add_argument("--speed", type=float, default=1.0, help="tốc độ so với thời gian thật; 0 = nhanh nhất có thể")
parser.add_argument("--seconds", type=float, default=0.0, help="dừng sau ngần này giây mô phỏng; 0 = chạy mãi")
parser.add_argument("--stuck_s", type=float, default=15.0, help="bóng nằm yên (lệch < 2 cm) quá ngần này giây thì giao bóng lại")
parser.add_argument("--snapshot", default=None, help="lưu ảnh (PNG) camera truyền hình của bản RTX ở --snapshot_at giây rồi dừng")
parser.add_argument("--snapshot_at", type=float, default=5.0)
parser.add_argument("--eye", type=float, nargs=6, default=None, metavar=("EX", "EY", "EZ", "LX", "LY", "LZ"),
                    help="vị trí camera khung nhìn và điểm nhìn")
parser.add_argument("--trace", type=float, default=0.0, help="in vị trí hai vịt, bóng và khung tấn công ước lượng mỗi ngần này giây")
add_launcher_args(parser)
parser.set_defaults(device=None)
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

import gymnasium as gym  # noqa: E402

TASK = args.task
env_cfg, _ = resolve_task_config(TASK, "")  # giải các preset của tầng đi bộ (cả của vịt B)
env_cfg.play_mode()  # cỏ, vạch vôi, khung vàng / xanh
env_cfg.scene.num_envs = 1
if args.eye:
    env_cfg.viewer.eye, env_cfg.viewer.lookat = tuple(args.eye[:3]), tuple(args.eye[3:])
args.device = env_cfg.sim.device


class NpzBrain:
    """Não xuất ra policy.npz: chuẩn hoá quan sát rồi các lớp Linear + ELU (như intent/brain.Policy, bằng torch)."""

    def __init__(self, path: str, device):
        d = np.load(path)
        t = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        self.mean, self.std, self.eps = t(d["obs_mean"]), t(d["obs_std"]), float(np.asarray(d["eps"]).reshape(-1)[0])
        self.layers = []
        while f"W{len(self.layers)}" in d.files:
            i = len(self.layers)
            self.layers.append((t(d[f"W{i}"]), t(d[f"b{i}"])))

    def __call__(self, obs):
        x = (obs - self.mean) / (self.std + self.eps)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def trace(env, t_sim):
    """Vị trí thật của hai vịt và bóng; với mỗi vịt: thấy bóng không, khung tấn công nó ước lượng so với khung thật (khung
    thân, m)."""
    from isaaclab_tasks.contrib.microduck_course.real_env_cfg import _pose
    from isaaclab_tasks.contrib.microduck_course.soccer_env_cfg import FIELD_X

    ball = env.scene["ball"].data.root_pos_w.torch[0, :2] - env.scene.env_origins[0, :2]
    line = f"[TRACE] {t_sim:6.1f} s  bóng ({ball[0]:+.2f}, {ball[1]:+.2f})"
    for name, robot, action, goal_x in (("A", "robot", "joint_pos", FIELD_X), ("B", "robot_b", "joint_pos_b", -FIELD_X)):
        pos, yaw = _pose(env, robot)
        term = env.action_manager.get_term(action)
        p = term.perception
        c, s = torch.cos(yaw[0]), torch.sin(yaw[0])
        d = torch.tensor((goal_x, 0.0), device=env.device) - pos[0]
        true_goal = (float(c * d[0] + s * d[1]), float(-s * d[0] + c * d[1]))
        est = p.goal_obs[0, :2]
        line += (f" | {name} ({pos[0, 0]:+.2f}, {pos[0, 1]:+.2f}) mode {int(term.mode[0])} thấy bóng {int(p.ball_obs[0, 4])}"
                 f" khung ước lượng ({est[0]:+.2f}, {est[1]:+.2f}) thật ({true_goal[0]:+.2f}, {true_goal[1]:+.2f})")
    print(line, flush=True)


with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg).unwrapped
    brain_a, brain_b = NpzBrain(args.brain_a, env.device), NpzBrain(args.brain_b, env.device)
    print(f"[MATCH] vịt A (khung vàng): {args.brain_a}", flush=True)
    print(f"[MATCH] vịt B (khung xanh): {args.brain_b}", flush=True)
    obs, _ = env.reset()
    score, t_sim, last_print = [0, 0], 0.0, 0.0
    start = time.monotonic()
    ball_ref, ball_since = env.scene["ball"].data.root_pos_w.torch[0, :2].clone(), 0.0
    while args.seconds <= 0 or t_sim < args.seconds:
        with torch.inference_mode():
            act = torch.cat((brain_a(obs["policy"]), brain_b(obs["policy_b"])), -1)
            obs, _, terminated, _, _ = env.step(act)
        t_sim += env.step_dt
        if bool(terminated[0]):
            if bool(env.termination_manager.get_term("scored")[0]):
                score[0] += 1
                print(f"[MATCH] {t_sim:7.1f} s  BÀN THẮNG của A (khung vàng) → A {score[0]} – {score[1]} B", flush=True)
            elif bool(env.termination_manager.get_term("own_goal")[0]):
                score[1] += 1
                print(f"[MATCH] {t_sim:7.1f} s  BÀN THẮNG của B (khung xanh) → A {score[0]} – {score[1]} B", flush=True)
        ball_now = env.scene["ball"].data.root_pos_w.torch[0, :2]
        if bool(terminated[0]) or float(torch.linalg.norm(ball_now - ball_ref)) > 0.02:
            ball_ref, ball_since = ball_now.clone(), t_sim
        elif t_sim - ball_since > args.stuck_s:  # luật trọng tài của trận xem: bóng chết thì giao bóng lại
            print(f"[MATCH] {t_sim:7.1f} s  bóng nằm yên {args.stuck_s:.0f} s → giao bóng lại", flush=True)
            with torch.inference_mode():  # trạng thái của mắt và runtime là tensor tạo trong inference_mode
                obs, _ = env.reset()
            ball_ref, ball_since = env.scene["ball"].data.root_pos_w.torch[0, :2].clone(), t_sim
        if args.snapshot and t_sim >= args.snapshot_at:
            from PIL import Image

            frame = (env.scene["tv_cam"].data.output["rgb"].torch[0, ..., :3].cpu().numpy() if "tv_cam" in env.scene.sensors
                     else env.render())
            Image.fromarray(frame).save(args.snapshot)
            print(f"[MATCH] ảnh {frame.shape[1]}x{frame.shape[0]} → {args.snapshot}", flush=True)
            break
        if args.trace > 0 and (t_sim + 1e-6) % args.trace < env.step_dt:
            trace(env, t_sim)
        if t_sim - last_print >= 30.0:
            last_print = t_sim
            rate = t_sim / max(time.monotonic() - start, 1e-6)
            print(f"[MATCH] {t_sim:7.1f} s  tỉ số A {score[0]} – {score[1]} B (mô phỏng chạy {rate:.2f}× thời gian thật)", flush=True)
        if args.speed > 0:
            time.sleep(max(0.0, start + t_sim / args.speed - time.monotonic()))
    print(f"[MATCH] hết {t_sim:.0f} s: A {score[0]} – {score[1]} B", flush=True)
    env.close()
