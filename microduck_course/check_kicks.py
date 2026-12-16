"""Chẩn đoán cú sút của não bản 3 (bài RealV3d): mỗi lần bắt đầu sút, bóng thật ở đâu so với thân, não tưởng nó ở đâu, và
0,6 s sau bóng có lăn đi không, có hướng vào khung không.

  python check_kicks.py --checkpoint .../model_1800.pt --num_envs 256 --seconds 60

In: số cú sút; tỷ lệ bóng thật nằm trong điểm sút (sai số gấp đôi); sai số vị trí ước lượng; tỷ lệ bóng lăn >= 0,4 m/s và
đi vào khung; thống kê theo bóng thật trong / ngoài tầm chân (x <= 0,115 m).
"""

import argparse
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="IsaacContrib-Soccer-RealV3d-MicroDuck")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--prep_look", type=int, default=None, help="ghi đè prep_look của bài (0 / 1)")
parser.add_argument("--damping", type=float, nargs=2, default=None, help="ghi đè ball_damping (1/s)")
parser.add_argument("--confirm", type=float, default=None, help="ghi đè kick_confirm_s (0 = không xác nhận)")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.episode_length_s = 120.0
if args.prep_look is not None:
    env_cfg.actions.joint_pos.prep_look = bool(args.prep_look)
if args.damping is not None:
    env_cfg.actions.joint_pos.ball_damping = tuple(args.damping)
if args.confirm is not None:
    env_cfg.actions.joint_pos.kick_confirm_s = args.confirm
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.contrib.microduck_course import soccer_rl
    from isaaclab_tasks.contrib.microduck_course.soccer_env_cfg import FIELD_X, GOAL_HALF_W

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(args.checkpoint, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    p = u.perception
    c = u.action_manager.get_term("joint_pos").cfg
    pending = torch.full((n,), -1, dtype=torch.long, device=dev)  # bước bắt đầu cú sút đang chờ đo, -1 = không có
    rows = []  # (bóng thật x, y theo phía chân, ước lượng sai bao nhiêu, bóng đi bao xa sau 1,5 s, vào khung)
    extra = []  # (chọn đúng chân, tốc độ thân lúc bắt đầu sút, tốc độ bóng lúc bắt đầu sút)
    goals_by_kick = [0]  # cú sút mà bóng vào khung trước lúc đo (lượt kết thúc)
    start_true = torch.zeros(n, 2, device=dev)
    start_extra = torch.zeros(n, 3, device=dev)
    start_ball = torch.zeros(n, 2, device=dev)
    start_err = torch.zeros(n, device=dev)
    term = u.action_manager.get_term("joint_pos")
    term.track_prep = True
    want = starts = confirmed = aborted = 0  # bước não xin sút; lần bắt đầu đứng nhìn; qua xác nhận; thôi sút
    abort_true = []  # bóng thật lúc thôi sút: x, |y| trong khung thân, tốc độ
    prev_mode = term.mode.clone()
    obs, _ = env.reset()
    steps = int(args.seconds / u.step_dt)
    for k in range(steps):
        with torch.inference_mode():
            act = policy(obs)
            obs, _, dones, _ = env.step(act)
        if act.shape[-1] > 4:
            want += int((act[:, 4] > 0).sum())
        mode = term.mode
        starts += int(((mode == term.PREP) & (prev_mode != term.PREP)).sum())
        confirmed += int(((mode == term.READY) & (prev_mode == term.PREP)).sum())
        ab = (mode == term.WALK) & (prev_mode == term.PREP)
        aborted += int(ab.sum())
        if ab.any():
            pos_r, yaw_r = soccer_rl._robot(u)
            b_r, v_r = soccer_rl._ball(u)
            tb = soccer_rl._to_body(b_r - pos_r, yaw_r)
            for i in torch.nonzero(ab).flatten().tolist():
                abort_true.append((float(tb[i, 0]), float(tb[i, 1].abs()), float(torch.linalg.norm(v_r[i]))))
        prev_mode = mode.clone()
        pos, yaw = soccer_rl._robot(u)
        ball, vel = soccer_rl._ball(u)
        true_b = soccer_rl._to_body(ball - pos, yaw)
        kicked = u.drill_kicks > 0  # perceive ghi số cú sút bắt đầu trong bước này
        fresh = kicked & (pending < 0)
        start_true = torch.where(fresh.unsqueeze(-1), true_b, start_true)
        start_err = torch.where(fresh, torch.linalg.norm(p.est.to_body(p.est.ball) - true_b, dim=-1), start_err)
        start_ball = torch.where(fresh.unsqueeze(-1), ball, start_ball)
        right_foot = term.kick_foot == 1
        good_foot = (right_foot == (true_b[:, 1] < 0)).float()
        base_speed = torch.linalg.norm(u.scene["robot"].data.root_lin_vel_w.torch[:, :2], dim=-1)
        start_extra = torch.where(fresh.unsqueeze(-1), torch.stack((good_foot, base_speed, torch.linalg.norm(vel, dim=-1)), -1),
                                  start_extra)
        pending = torch.where(fresh, torch.full_like(pending, k), pending)
        due = (pending >= 0) & (k - pending >= 15)  # 1,5 s sau khi bắt đầu sút (bóng đã dừng hoặc gần dừng)
        for i in torch.nonzero(due).flatten().tolist():
            d = ball[i] - start_ball[i]
            ahead = float(d[0]) > 0.05
            y_line = float(start_ball[i, 1] + d[1] / max(float(d[0]), 0.05) * (FIELD_X + 0.03 - start_ball[i, 0]))
            rows.append((float(start_true[i, 0]), float(start_true[i, 1].abs()), float(start_err[i]), float(torch.linalg.norm(d)),
                         ahead and abs(y_line) < GOAL_HALF_W))
            extra.append(tuple(float(v) for v in start_extra[i]))
        # Sút xong mà lượt kết thúc vì ghi bàn trước lúc đo: tính là cú sút thành công (bóng đã vào khung).
        scored = dones.bool() & u.termination_manager.get_term("scored").bool() & (pending >= 0) & ~due
        for i in torch.nonzero(scored).flatten().tolist():
            rows.append((float(start_true[i, 0]), float(start_true[i, 1].abs()), float(start_err[i]), 9.9, True))
            extra.append(tuple(float(v) for v in start_extra[i]))
            goals_by_kick[0] += 1
        pending = torch.where(due | dones.bool(), torch.full_like(pending, -1), pending)
    print(f"[KICK] não xin sút {want / (steps * n):.1%} số bước; bắt đầu đứng nhìn bóng {starts} lần, qua xác nhận {confirmed}, "
          f"thôi sút {aborted} (bước 10 Hz, có thể sót)", flush=True)
    st = term.prep_stats.tolist()
    if st[7] > 0:
        names = ("bóng ra khỏi vùng", "không vừa thấy", "chưa thấy lần nào", "chưa đủ thời gian yên", "bóng còn lăn",
                 "chưa đúng điểm sút", "quá thời gian")
        print("[KICK] lý do thôi sút (một lần có thể nhiều lý do): " + ", ".join(f"{n} {int(v)}" for n, v in zip(names, st[:7]))
              + f" / {int(st[7])}", flush=True)
    if abort_true:
        a = torch.tensor(abort_true)
        print(f"[KICK] bóng thật lúc thôi sút: x trung vị {float(a[:, 0].median()):.3f} m, |y| {float(a[:, 1].median()):.3f} m, "
              f"tốc độ trung vị {float(a[:, 2].median()):.2f} m/s; đứng yên (< 0,03 m/s) {float((a[:, 2] < 0.03).float().mean()):.0%}",
              flush=True)
    if not rows:
        print("[KICK] không có cú sút nào", flush=True)
    else:
        t = torch.tensor([r[:4] for r in rows])
        on = torch.tensor([r[4] for r in rows])
        in_reach = t[:, 0] <= 0.115
        spot = ((t[:, 0] - c.kick_spot[0]).abs() <= 2 * c.kick_tol[0]) & ((t[:, 1] - c.kick_spot[1]).abs() <= 2 * c.kick_tol[1])
        moving = t[:, 3] >= 0.3
        print(f"[KICK] {len(rows)} cú sút trong {n} sân × {args.seconds:g} s ({len(rows) / n / args.seconds * 120:.2f} mỗi lượt 120 s)", flush=True)
        print(f"[KICK] bóng thật trong điểm sút (sai số gấp đôi) {float(spot.float().mean()):.0%}; trong tầm chân (x <= 0,115 m) "
              f"{float(in_reach.float().mean()):.0%}; x thật trung vị {float(t[:, 0].median()):.3f} m, |y| {float(t[:, 1].median()):.3f} m; "
              f"ước lượng sai trung vị {float(t[:, 2].median()) * 100:.1f} cm", flush=True)
        e = torch.tensor(extra)
        good = e[:, 0] > 0.5
        print(f"[KICK] chọn đúng chân {float(good.float().mean()):.0%} (bóng đi >= 0,3 m: đúng chân "
              f"{float(moving[good].float().mean()) if good.any() else float('nan'):.0%}, sai chân "
              f"{float(moving[~good].float().mean()) if (~good).any() else float('nan'):.0%}); lúc bắt đầu sút thân còn trôi "
              f"{float(e[:, 1].median()):.3f} m/s, bóng {float(e[:, 2].median()):.3f} m/s", flush=True)
        for lo, hi in ((0.0, 0.03), (0.03, 0.05), (0.05, 0.2)):
            m = (t[:, 1] >= lo) & (t[:, 1] < hi) & in_reach & good
            if m.any():
                print(f"[KICK]   trong tầm, đúng chân, |y| {lo:.2f}–{hi:.2f} m: {int(m.sum())} cú, bóng đi >= 0,3 m "
                      f"{float(moving[m].float().mean()):.0%}", flush=True)
        print(f"[KICK] trong đó {goals_by_kick[0]} cú vào khung trước 1,5 s (tính là bóng đi được)", flush=True)
        print(f"[KICK] bóng đi >= 0,3 m sau 1,5 s: {float(moving.float().mean()):.0%}, trung vị {float(t[:, 3].median()):.2f} m (trong tầm chân "
              f"{float(moving[in_reach].float().mean()) if in_reach.any() else float('nan'):.0%}); hướng vào khung {float(on.float().mean()):.0%}", flush=True)
    env.close()
