"""Kiểm tra camera của bài rê bóng (drill_env_cfg.py): vịt đứng yên quay người tại chỗ, so vị trí bóng camera đo
được với vị trí thật. In tỷ lệ bước thấy bóng và sai số khi thấy (theo khoảng cách)."""

import argparse
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

TASK = "IsaacContrib-Soccer-Drill-MicroDuck"
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=150)
parser.add_argument("--dump", default="", help="thư mục lưu vài ảnh camera (tensor .pt) của 4 sân đầu")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

dump_dir = args.dump
if dump_dir:
    os.makedirs(dump_dir, exist_ok=True)
env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
args.device = env_cfg.sim.device
with launch_simulation(env_cfg, args):
    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    from isaaclab_tasks.contrib.microduck_course import soccer_rl

    obs, _ = env.reset()
    names = u.observation_manager.active_terms["policy"]
    dims = u.observation_manager.group_obs_term_dim["policy"]
    start = sum(d[0] for d in dims[: names.index("ball")])
    action = torch.zeros(u.num_envs, u.action_manager.total_action_dim, device=u.device)
    action[:, 2] = 0.5  # quay tại chỗ để quét quanh sân
    seen_n, errs, dists = 0, [], []
    for i in range(args.steps):
        with torch.inference_mode():
            obs, *_ = env.step(action)
        o = obs["policy"][:, start : start + 6]
        if i % 30 == 0:
            cam = u.scene["duck_cam"]
            pos_, yaw_ = soccer_rl._robot(u)
            rgb_all = cam.data.output["rgb"].torch[..., :3].float()
            magenta = ((rgb_all[..., 0] > 110) & (rgb_all[..., 2] > 90) & (rgb_all[..., 1] < 0.55 * torch.minimum(rgb_all[..., 0], rgb_all[..., 2]))).sum((1, 2))
            mode = u.action_manager.get_term("joint_pos").mode
            print(
                f"[CAM] bước {i}: yaw vịt 0 = {yaw_[0]:.2f}, camera 0 ở {cam.data.pos_w.torch[0].tolist()},"
                f" điểm ảnh màu bóng theo sân {magenta.tolist()}, chế độ kỹ năng {mode[:8].tolist()}",
                flush=True,
            )
        if dump_dir and i % 30 == 0:
            rgb = u.scene["duck_cam"].data.output["rgb"].torch[:4, ..., :3].cpu()
            torch.save(rgb, os.path.join(dump_dir, f"drill_cam_{i:03d}.pt"))
            print(f"[CAM] ảnh bước {i}: shape {tuple(rgb.shape)}, trung bình RGB {rgb.float().mean((0, 1, 2)).tolist()}", flush=True)
        pos, yaw = soccer_rl._robot(u)
        ball, _ = soccer_rl._ball(u)
        true_rel = soccer_rl._to_body(ball - pos, yaw)
        seen = o[:, 4] > 0.5
        seen_n += int(seen.sum())
        if seen.any():
            errs.append(torch.linalg.norm(o[seen, :2] - true_rel[seen], dim=-1))
            dists.append(torch.linalg.norm(true_rel[seen], dim=-1))
    total = args.steps * u.num_envs
    print(f"[CAM] thấy bóng {seen_n}/{total} bước ({seen_n / total:.1%})", flush=True)
    if errs:
        e, d = torch.cat(errs), torch.cat(dists)
        for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 9.0)):
            m = (d >= lo) & (d < hi)
            if m.any():
                print(
                    f"[CAM] bóng cách {lo:.1f}-{hi:.1f} m: {int(m.sum())} lần, sai số trung vị {e[m].median():.3f} m,"
                    f" 90% dưới {e[m].quantile(0.9):.3f} m",
                    flush=True,
                )
    env.close()
