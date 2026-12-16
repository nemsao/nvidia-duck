"""Camera ở đầu có thấy bóng ở điểm sút không (kế hoạch GĐ4, bản 3e): vịt đứng yên, đầu nhìn theo bóng thật (gaze như runtime),
bóng đặt cách thân x = 0,05–0,25 m, lệch 0,042 m sang bên. In tỷ lệ thấy theo x của mô hình cảm biến (bài Real) hoặc của ảnh render
và bản chép ball.rs (bài RealCam, REAL_CAM_HFOV=62 hoặc 85), kèm góc chúc đầu và sai số vị trí khi thấy.

  python check_kick_view.py --task IsaacContrib-Soccer-RealCam-MicroDuck --num_envs 66
"""

import argparse
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Soccer-Real-MicroDuck")
parser.add_argument("--num_envs", type=int, default=66)
parser.add_argument("--seconds", type=float, default=3.0)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

env_cfg, _ = resolve_task_config(args.task, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.episode_length_s = 1e4
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    from isaaclab_tasks.contrib.microduck_course import soccer_rl
    from isaaclab_tasks.contrib.microduck_course.perception import BALL_R, GRID_H, GRID_W

    env = gym.make(args.task, cfg=env_cfg)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    obs, _ = env.reset()
    p = u.perception
    p.oracle_gaze = True  # đầu nhìn bóng thật, như runtime nhìn bóng theo ước lượng
    xs = torch.arange(0.05, 0.2501, 0.02, device=dev)
    x = xs[torch.arange(n, device=dev) % len(xs)]
    ball = u.scene["ball"]
    ids = torch.arange(n, device=dev)
    action = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
    action[:, 3] = -1.0  # nhìn bóng
    seen, err, pitch, geo, mseen, shot = [], [], [], [], [], []
    for k in range(int(args.seconds / u.step_dt)):
        # Giữ bóng đứng yên cách thân x, lệch 0,042 m về bên trái, mỗi bước (vịt đứng yên nhưng thân vẫn lắc nhẹ).
        pos, yaw = soccer_rl._robot(u)
        c, s = torch.cos(yaw), torch.sin(yaw)
        xy = pos + torch.stack((c * x - s * 0.042, s * x + c * 0.042), -1) + u.scene.env_origins[:, :2]
        pose = torch.zeros(n, 7, device=dev)
        pose[:, :2], pose[:, 2], pose[:, 3] = xy, u.scene.env_origins[:, 2] + 0.036, 1.0
        ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev), env_ids=ids)
        with torch.inference_mode():
            obs, *_ = env.step(action)
        if k * u.step_dt < 1.0:
            continue  # đầu cần thời gian cúi xuống
        last = p.last
        seen.append(last["seen"].clone())
        cp, cq = p.rig.pose()
        bu, bv, bd = p.rig.project(ball.data.root_pos_w.torch, cp, cq)
        fx = p.rig.intrinsics()[0]
        geo.append(torch.stack((bu, bv, fx * BALL_R / bd.clamp_min(1e-3), torch.rad2deg(p.rig.hfov)), -1))
        if "model_seen" in last:
            mseen.append(last["model_seen"].clone())
            shot.append(last["shot_uv"].clone())
        err.append(torch.linalg.norm(last["ball_xy"] - last["ball_true"], dim=-1))
        pitch.append(u.action_manager.get_term("joint_pos").head_cmd[:, 1].clone())
    seen, err, pitch, geo = torch.stack(seen), torch.stack(err), torch.stack(pitch), torch.stack(geo)
    mseen = torch.stack(mseen) if mseen else None
    shot = torch.stack(shot) if shot else None
    print(f"[KICK] {args.task}: vịt đứng, đầu nhìn bóng thật; bóng lệch 0,042 m sang bên", flush=True)
    for v in xs.tolist():
        m = (x - v).abs() < 1e-4
        sm = seen[:, m]
        e = err[:, m][sm]
        g = geo[:, m].reshape(-1, 4)
        extra = f"; mô hình thấy {float(mseen[:, m].float().mean()):.0%}" if mseen is not None else ""
        if shot is not None:
            sh = shot[:, m].reshape(-1, 3)
            extra += f"; tư thế camera render: tâm bóng u {float(sh[:, 0].median()):.0f} v {float(sh[:, 1].median()):.0f}"
        for h in sorted({round(float(x), 1) for x in g[:, 3]}):
            gm = (g[:, 3] - h).abs() < 0.05
            extra += (f"; hfov {h:.0f}: tâm bóng u {float(g[gm, 0].median()):.0f} v {float(g[gm, 1].median()):.0f} "
                      f"(ảnh {GRID_W}×{GRID_H}), bán kính {float(g[gm, 2].median()):.0f}")
        print(f"[KICK]   x {v:.2f} m: thấy {float(sm.float().mean()):.0%}, lệnh chúc đầu {float(pitch[:, m].mean()):.2f} rad"
              + (f", sai trung vị {float(e.median()) * 100:.1f} cm" if e.numel() else "") + extra, flush=True)
    env.close()
