"""Vịt ngã vì đâu trong bài sát robot thật: so số lần ngã khi đầu đứng yên, khi đầu nhìn theo bóng, và khi giới hạn góc cúi.

  python check_falls.py --num_envs 256 --seconds 60

Cùng một chuỗi lệnh đi ngẫu nhiên (tiến -0,12..0,4 m/s, quay ±1 rad/s, đổi mỗi 3 s) cho mọi trường hợp.
"""

import argparse
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

TASK = "IsaacContrib-Soccer-Real-MicroDuck"
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seconds", type=float, default=60.0)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.episode_length_s = 1e4
env_cfg.terminations.scored = None
env_cfg.terminations.own_goal = None
args.device = env_cfg.sim.device

CASES = (("đầu đứng yên", False, 1.1), ("đầu nhìn theo bóng, cúi tối đa 1,1 rad", True, 1.1), ("đầu nhìn theo bóng, cúi tối đa 0,6 rad", True, 0.6))

with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    n, dev, dt = u.num_envs, u.device, u.step_dt
    term = u.action_manager.get_term("joint_pos")
    from isaaclab_tasks.contrib.microduck_course import soccer_rl
    from isaaclab_tasks.contrib.microduck_course.soccer_env_cfg import FIELD_X, FIELD_Y

    torch.inference_mode().__enter__()
    for name, gaze, max_pitch in CASES:
        term.gaze_enabled = gaze
        term.cfg.max_head_pitch = max_pitch
        env.reset()
        term.fell.zero_()
        g = torch.Generator(device=dev).manual_seed(0)
        action = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        action[:, 3] = -1.0
        falls, down_steps, was_down = torch.zeros(n, device=dev), 0.0, torch.zeros(n, dtype=torch.bool, device=dev)
        edge_falls = torch.zeros(n, device=dev)
        pitch_sum = 0.0
        steps = int(args.seconds / dt)
        for k in range(steps):
            if k % int(3.0 / dt) == 0:
                action[:, 0] = torch.rand(n, generator=g, device=dev) * 1.3 - 0.3
                action[:, 2] = torch.rand(n, generator=g, device=dev) * 2 - 1
            env.step(action)
            down = term.mode == term.DOWN
            new_fall = down & ~was_down
            pos, _ = soccer_rl._robot(u)
            edge = (pos[:, 0].abs() > FIELD_X - 0.15) | (pos[:, 1].abs() > FIELD_Y - 0.15)
            edge_falls += (new_fall & edge).float()
            falls += new_fall.float()
            was_down = down
            down_steps += float(down.float().mean())
            pitch_sum += float(term.head_cmd[:, 1].abs().mean())
        print(f"[REAL] {name}: ngã {float(falls.sum()) / (n * args.seconds / 60):.2f} lần mỗi vịt mỗi phút, "
              f"{float((falls > 0).float().mean()):.0%} vịt từng ngã, nằm ngã {down_steps / steps:.1%} thời gian, "
              f"lệnh cúi đầu trung bình {pitch_sum / steps:.2f} rad; {float(edge_falls.sum()) / max(float(falls.sum()), 1):.0%} số lần "
              f"ngã xảy ra trong 15 cm sát biên hoặc khung thành", flush=True)
    env.close()
