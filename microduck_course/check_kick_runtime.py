"""Cú sút qua đúng đường của runtime (PollenRuntimeAction: bộ lọc góc khớp của robotd, lực cản bóng): vịt đứng yên, đầu thẳng,
bóng đặt trước chân sút (x, ±0,042 m), ép runtime vào SÚT; đo bóng đi bao xa sau 2 s và hướng. Một nửa sân chân trái, một nửa
chân phải.

  python check_kick_runtime.py --task IsaacContrib-Soccer-RealV3g-MicroDuck --robotd 1 --decel 0.5 1.5 --x 0.09
"""

import argparse
import math
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Soccer-RealV3g-MicroDuck")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--robotd", type=int, default=1, help="1 = góc đặt khớp như robotd (hệ số + lọc thông thấp)")
parser.add_argument("--decel", type=float, nargs=2, default=(0.0, 0.0), help="lực cản lăn giảm tốc đều (m/s²)")
parser.add_argument("--damping", type=float, nargs=2, default=(0.0, 0.0), help="lực cản kiểu e^(-k t) (1/s)")
parser.add_argument("--x", type=float, default=0.09)
parser.add_argument("--look", type=float, default=None, metavar="PITCH",
                    help="trước khi sút: cúi đầu PITCH rad 1 s (như lúc nhìn bóng), rồi đầu về giữa --ready giây")
parser.add_argument("--ready", type=float, default=0.6)
parser.add_argument("--walk", type=float, default=0.0, help="đi thẳng ngần này m/s trong 2 s ngay trước khi đặt bóng (như vừa rê bóng tới)")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

env_cfg, _ = resolve_task_config(args.task, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.episode_length_s = 1e4
a = env_cfg.actions.joint_pos
a.robotd_targets = bool(args.robotd)
a.ball_decel, a.ball_damping = tuple(args.decel), tuple(args.damping)
if getattr(env_cfg.events, "set_piece", None) is not None:
    env_cfg.events.set_piece = None
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    from isaaclab_tasks.contrib.microduck_course import soccer_rl

    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    term = u.action_manager.get_term("joint_pos")
    term.gaze_enabled = False  # đầu thẳng (lệnh đầu 0), như lúc "đầu về giữa" trước khi sút
    env.reset()
    action = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
    action[:, 4] = -1.0  # não không xin sút: runtime tự không sút
    for _ in range(int(2.0 / u.step_dt)):
        with torch.inference_mode():
            env.step(action)
    if args.walk > 0:
        action[:, 0] = args.walk / term.cfg.command_scale[0]
        for _ in range(int(2.0 / u.step_dt)):
            with torch.inference_mode():
                env.step(action)
        action[:, 0] = 0.0
    left = torch.arange(n, device=dev) % 2 == 0
    side = torch.where(left, 0.042, -0.042)
    pos, yaw = soccer_rl._robot(u)
    c, s = torch.cos(yaw), torch.sin(yaw)
    xy = pos + torch.stack((c * args.x - s * side, s * args.x + c * side), -1) + u.scene.env_origins[:, :2]
    ball = u.scene["ball"]
    pose = ball.data.default_root_pose.torch.clone()
    pose[:, :2] = xy
    pose[:, 2] = u.scene.env_origins[:, 2] + ball.data.default_root_pose.torch[:, 2]
    ids = torch.arange(n, device=dev)
    ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids)
    start = ball.data.root_pos_w.torch[:, :2].clone()
    with torch.inference_mode():  # trạng thái của runtime là tensor tạo trong inference_mode
        term.mode[:] = term.KICK
        term.mode_time[:] = 0.0
        term.kick_foot[:] = torch.where(left, 0, 1)
    after = 2.0
    if args.look is not None:
        # Thay _update_skills bằng lịch cố định: nhìn bóng (PREP, đầu cúi args.look) 1 s, đầu về giữa (READY) args.ready s, sút
        # 0,5 s, rồi đi (lệnh 0).
        t0 = [None]

        def scripted(dt):
            term.clock += dt
            t0[0] = float(term.clock[0]) if t0[0] is None else t0[0]
            t = float(term.clock[0]) - t0[0]
            mode = term.PREP if t < 1.0 else term.READY if t < 1.0 + args.ready else term.KICK if t < 1.5 + args.ready else term.WALK
            term.mode[:] = mode
            term.head_cmd[:] = 0.0
            if mode == term.PREP:
                term.head_cmd[:, 1] = args.look
            term._command[:] = 0.0

        term._update_skills = scripted
        after = 3.0 + args.ready
    peak = torch.zeros(n, device=dev)
    base_at_kick = None
    for _ in range(int(after / u.step_dt)):
        with torch.inference_mode():
            env.step(action)
        peak = torch.maximum(peak, torch.linalg.norm(ball.data.root_lin_vel_w.torch[:, :2], dim=-1))
        if base_at_kick is None and bool((term.mode == term.KICK).all()):
            base_at_kick = torch.linalg.norm(u.scene["robot"].data.root_lin_vel_w.torch[:, :2], dim=-1)
    d = ball.data.root_pos_w.torch[:, :2] - start
    dist = torch.linalg.norm(d, dim=-1)
    ang = torch.rad2deg(torch.atan2(-s * d[:, 0] + c * d[:, 1], c * d[:, 0] + s * d[:, 1]))
    look = f", cúi đầu {args.look} rad rồi về giữa {args.ready} s" if args.look is not None else ", đầu luôn thẳng"
    look += f", vừa đi {args.walk} m/s" if args.walk > 0 else ""
    if base_at_kick is not None:
        look += f"; thân trôi lúc bắt đầu sút trung vị {float(base_at_kick.median()):.3f} m/s"
    print(f"[KICK] runtime: robotd {args.robotd}, giảm tốc {tuple(args.decel)} m/s², e^(-kt) {tuple(args.damping)}, bóng x {args.x:.2f} m"
          + look, flush=True)
    for name, m in (("trái", left), ("phải", ~left)):
        print(f"[KICK]   chân {name}: bóng đi trung vị {float(dist[m].median()):.2f} m (>= 0,3 m: {float((dist[m] >= 0.3).float().mean()):.0%}), "
              f"tốc độ đỉnh {float(peak[m].median()):.2f} m/s, hướng {float(ang[m].median()):+.0f}°", flush=True)
    env.close()
