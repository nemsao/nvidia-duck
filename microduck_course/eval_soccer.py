"""Bộ đánh giá chuẩn cho các bài đá bóng 1 vịt (kế hoạch GĐ0): mỗi sân chơi đúng một lượt, đo kết quả từng lượt.

  python eval_soccer.py --name dribble5999_120s --task IsaacContrib-Soccer-Dribble-MicroDuck \
      --checkpoint /workspace/isaaclab/logs/rsl_rl/microduck_soccer_drill/<run>/model_5999.pt --episode_s 120
  python eval_soccer.py --name chase_120s --policy chase --episode_s 120

Môi trường dựng như lúc train (không bật trang xem), chỉ đổi số sân, seed và thời gian lượt. Não RL nạp bằng bộ nạp của
rsl_rl như lệnh play; --policy chase là não viết tay đơn giản (đuổi bóng, đẩy về khung) để có mốc so. Kết quả in dòng
[EVAL] và ghi logs/eval/<name>.json: % ghi bàn (kèm sai số chuẩn) và % ghi bàn cộng dồn theo 10 / 25 / 60 / 120 s,
thời gian ghi bàn, % phản lưới, số lần ngã, số cú sút, % thời gian thấy bóng, % lượt tìm thấy bóng trong 30 s, số lần
bóng ra ngoài vạch.
"""

import argparse
import json
import math
import os
import sys
import time

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--name", required=True, help="tên lần chạy, cũng là tên file JSON")
parser.add_argument("--task", default="IsaacContrib-Soccer-Drill-MicroDuck")
parser.add_argument("--policy", choices=["rsl_rl", "chase", "pollen", "pollen_aim"], default="rsl_rl")
parser.add_argument("--checkpoint", default="", help="model_*.pt của rsl_rl (khi --policy rsl_rl)")
parser.add_argument("--pollen_limits", nargs=3, type=float, default=[0.2, 0.1, 0.8], metavar=("VX", "VY", "WZ"),
                    help="vx_max, vy_max, vyaw_max của [soccer] trong robotd.toml (khi --policy pollen / pollen_aim)")
parser.add_argument("--pollen_search", type=float, default=0.5, help="search_vyaw (rad/s) khi chưa thấy bóng")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--episode_s", type=float, default=120.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--stress", action="store_true", help="điều kiện khắc nghiệt (bài sát robot thật): trễ, nhiễu, trôi gấp đôi, "
                    "góc nhìn 62°, ma sát chân 0,4-1,6")
parser.add_argument("--robotd_targets", type=float, default=None, metavar="SCALE",
                    help="góc đặt khớp như robotd trên robot thật: tác động nhân SCALE (0,9 khi đi), lọc đầu 0,5 / chân 0,7")
parser.add_argument("--cam_pitch_offset", type=float, default=None, metavar="DEG",
                    help="lệch chúc cố định của camera (độ; -2 = đầu chúc thêm 2° mà robotd không thấy, như duck-sim; 0 = bỏ "
                    "độ chúc ngẫu nhiên của bài RealV2/V3)")
parser.add_argument("--runtime_from", default=None, help="bài lấy luật runtime và tham số mắt (vd. IsaacContrib-Soccer-RealV3e-MicroDuck)")
parser.add_argument("--kick_action", action="store_true", help="não có hành động thứ 5 xin sút (não bản 3) trên bài khác RealV3")
parser.add_argument("--kick_spot", type=float, nargs=4, default=None, metavar=("X", "Y", "TX", "TY"),
                    help="điểm sút và sai số (m), vd. 0.09 0.042 0.025 0.015 như bài RealV3c")
parser.add_argument("--kick_memory", type=float, default=None, help="giây: sút được nếu thấy bóng trong ngần này (RealV3d: 1,5)")
parser.add_argument("--ball_resistance", type=float, nargs=4, default=None, metavar=("K_LO", "K_HI", "A_LO", "A_HI"),
                    help="lực cản bóng mỗi lượt: theo tỉ lệ k (1/s) và giảm tốc đều a (m/s²), vd. 0 1.2 0 0.8 như RealV3h")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args
if args.policy == "rsl_rl" and not args.checkpoint:
    parser.error("--policy rsl_rl cần --checkpoint")

OUT_DIR = "/workspace/isaaclab/logs/eval"
MARKS_S = (10.0, 25.0, 60.0, 120.0)  # % ghi bàn cộng dồn tới các mốc này (25 s = thời gian lượt lúc train)
FOUND_S = 30.0
OUTCOMES = ("time_out", "scored", "own_goal")  # mã 0, 1, 2; kết thúc khác (vd. ngã ở bài score) là 3

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
if getattr(env_cfg.events, "set_piece", None) is not None:  # đánh giá trên các lượt chuẩn, không có đá phạt của bài RealV3f
    env_cfg.events.set_piece = None
if args.runtime_from:  # luật runtime (sút, đầu, lực cản bóng, góc khớp) và tham số mắt của bài khác, vd. render não bản 3e
    src, _ = resolve_task_config(args.runtime_from, "rsl_rl_cfg_entry_point")
    env_cfg.actions.joint_pos = src.actions.joint_pos
    env_cfg.observations.policy.ball.params = dict(src.observations.policy.ball.params)
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.episode_length_s = args.episode_s
if args.stress:
    env_cfg.actions.joint_pos.max_delay_steps = 4  # trễ lệnh 20-80 ms thay cho 20-40 ms
    for key in ("static_friction_range", "dynamic_friction_range"):
        env_cfg.events.foot_friction.params[key] = (0.4, 1.6)
if args.robotd_targets is not None:
    env_cfg.actions.joint_pos.robotd_targets = True
    env_cfg.actions.joint_pos.walk_action_scale = args.robotd_targets
if args.kick_action:
    env_cfg.actions.joint_pos.kick_action = True
if args.kick_spot:
    env_cfg.actions.joint_pos.kick_spot = tuple(args.kick_spot[:2])
    env_cfg.actions.joint_pos.kick_tol = tuple(args.kick_spot[2:])
if args.kick_memory is not None:
    env_cfg.actions.joint_pos.kick_memory_s = args.kick_memory
if args.ball_resistance is not None:  # so não cũ trên vật lý bóng của bài mới
    env_cfg.actions.joint_pos.ball_damping = tuple(args.ball_resistance[:2])
    env_cfg.actions.joint_pos.ball_decel = tuple(args.ball_resistance[2:])
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.contrib.microduck_course import soccer_rl
    from isaaclab_tasks.contrib.microduck_course.soccer_env_cfg import FIELD_X, FIELD_Y, GOAL_HALF_W

    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    dev, n, dt = u.device, u.num_envs, u.step_dt
    skills = u.action_manager.get_term("joint_pos")
    names = u.observation_manager.active_terms["policy"]
    dims = u.observation_manager.group_obs_term_dim["policy"]

    def term_slice(name):
        if name not in names:
            return None
        i = names.index(name)
        start = sum(d[0] for d in dims[:i])
        return slice(start, start + dims[i][0])

    ball_sl, goal_sl = term_slice("ball"), term_slice("goal")
    if args.stress:
        p = u.perception
        p.hfov_choices = (62.0,)
        p.model.pixel_noise, p.model.jitter, p.model.miss = 2 * p.model.pixel_noise, 2 * p.model.jitter, 0.1
        p.rig.bias_deg = 2 * p.rig.bias_deg
        p.est.scale_err, p.est.yaw_bias_deg_s = 2 * p.est.scale_err, 2 * p.est.yaw_bias_deg_s
        p.est.noise_v, p.est.noise_w = 2 * p.est.noise_v, 2 * p.est.noise_w
    if args.cam_pitch_offset is not None:
        u.perception.rig.pitch_offset_range = (args.cam_pitch_offset, args.cam_pitch_offset)
    camera = ball_sl is not None and ball_sl.stop - ball_sl.start == 6  # ball_camera: vị trí, vận tốc, đang thấy, mất dấu

    def chase(obs):
        """Chưa thấy bóng thì quay tìm; thấy thì tới điểm sau bóng trên đường khung → bóng, rồi đi thẳng qua bóng về
        khung. Lệnh tối đa 0,2 m/s và 0,8 rad/s như chế độ đá bóng của Pollen; không bấm sút."""
        o = obs["policy"]
        sx, _, sw = skills.cfg.command_scale
        rel = o[:, ball_sl][:, :2]
        known = rel.norm(dim=-1) > 1e-3  # chưa thấy bóng lần nào: vị trí nhớ trùng vị trí vịt
        to_goal = o[:, goal_sl][:, :2] - rel
        to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        behind = rel - 0.15 * to_goal
        on_line = behind.norm(dim=-1) < 0.08
        target = torch.where(on_line.unsqueeze(-1), rel + 0.3 * to_goal, behind)
        bearing = torch.atan2(target[:, 1], target[:, 0])
        fwd = torch.where(bearing.abs() < 0.4, (target.norm(dim=-1) / 0.3).clamp(max=1.0), torch.zeros_like(bearing))
        a = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
        a[:, 0] = torch.where(known, 0.2 * fwd / sx, torch.zeros_like(fwd))
        a[:, 2] = torch.where(known, (1.5 * bearing).clamp(-0.8, 0.8) / sw, torch.full_like(fwd, 0.5 / sw))
        if a.shape[1] > 3:
            a[:, 3] = -1.0
        return a

    if args.policy == "rsl_rl":
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args.checkpoint, map_location=dev)
        policy = runner.get_inference_policy(device=dev)
    elif args.policy in ("pollen", "pollen_aim"):
        from isaaclab_tasks.contrib.microduck_course.pollen_soccer import PollenSoccer

        if args.policy == "pollen":
            skills.cfg.kick_heading_deg = 180.0  # Pollen không ngắm khung: sút theo hướng đang quay mặt
        policy = PollenSoccer(
            n, dev, ball_sl, goal_sl, term_slice("skill"), skills.cfg.command_scale, args.pollen_limits,
            aim=args.policy == "pollen_aim", action_dim=u.action_manager.total_action_dim, search_vyaw=args.pollen_search,
        )
    else:
        policy = chase

    running = torch.ones(n, dtype=torch.bool, device=dev)
    steps = torch.zeros(n, device=dev)
    outcome = torch.full((n,), -1, dtype=torch.long, device=dev)
    falls, kicks, outs, seen_steps = (torch.zeros(n, device=dev) for _ in range(4))
    first_seen = torch.full((n,), float("nan"), device=dev)
    was_down = torch.zeros(n, dtype=torch.bool, device=dev)
    was_out = torch.zeros(n, dtype=torch.bool, device=dev)
    ends = u.termination_manager.active_terms
    started = time.time()
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(u.max_episode_length + 5):
            obs, _, dones, _ = env.step(policy(obs))
            if hasattr(policy, "reset"):
                policy.reset(dones)
            ended = running & dones.bool()
            alive = running & ~ended  # sân vừa hết lượt đã tự đặt lại: trạng thái sau bước này thuộc lượt mới
            steps += running.float()
            down = skills.mode == skills.DOWN
            falls += (down & ~was_down & running).float()
            was_down = down
            if hasattr(u, "drill_kicks"):
                kicks += u.drill_kicks * running.float()
            if camera:
                seen = obs["policy"][:, ball_sl][:, 4] > 0.5
                seen_steps += (seen & alive).float()
                first_seen = torch.where(seen & alive & torch.isnan(first_seen), steps * dt, first_seen)
            ball, _ = soccer_rl._ball(u)
            out = (ball[:, 1].abs() > FIELD_Y) | ((ball[:, 0].abs() > FIELD_X) & (ball[:, 1].abs() > GOAL_HALF_W))
            outs += (out & ~was_out & alive).float()
            was_out = out
            if ended.any():
                for code, name in enumerate(OUTCOMES):
                    if name in ends:
                        hit = ended & (outcome < 0) & u.termination_manager.get_term(name)
                        outcome = torch.where(hit, torch.full_like(outcome, code), outcome)
                outcome = torch.where(ended & (outcome < 0), torch.full_like(outcome, 3), outcome)
                running &= ~ended
            if not running.any():
                break

    done = outcome >= 0
    seconds = steps * dt
    goals = outcome == 1
    p = float(goals[done].float().mean()) if done.any() else 0.0
    goal_s = seconds[goals]

    def share(mask):
        return float(mask[done].float().mean()) if done.any() else 0.0

    res = {
        "name": args.name,
        "task": args.task,
        "policy": args.policy,
        "checkpoint": args.checkpoint,
        "commit": os.environ.get("EVAL_COMMIT", "unknown"),
        "num_envs": n,
        "episodes": int(done.sum()),
        "episode_s": args.episode_s,
        "seed": args.seed,
        "stress": args.stress,
        "robotd_targets": args.robotd_targets,
        "cam_pitch_offset": args.cam_pitch_offset,
        "kick_action": args.kick_action,
        "runtime_from": args.runtime_from,
        "ball_resistance": args.ball_resistance,
        "goal_rate": p,
        "goal_rate_se": math.sqrt(p * (1 - p) / max(int(done.sum()), 1)),
        "goal_rate_by_s": {f"{t:g}": share(goals & (seconds <= t + 1e-6)) for t in MARKS_S if t <= args.episode_s},
        "own_goal_rate": share(outcome == 2),
        "time_out_rate": share(outcome == 0),
        "other_end_rate": share(outcome == 3),
        "time_to_goal_median_s": float(goal_s.median()) if goals.any() else None,
        "time_to_goal_p90_s": float(goal_s.quantile(0.9)) if goals.any() else None,
        "falls_per_episode": float(falls[done].mean()),
        "kicks_per_episode": float(kicks[done].mean()),
        "ball_seen_frac": float(seen_steps[done].sum() / steps[done].sum()) if camera else None,
        "found_within_30s": share(first_seen <= FOUND_S) if camera else None,
        "ball_out_per_episode": float(outs[done].mean()),
        "wall_time_s": time.time() - started,
        "per_episode": {
            "outcome": outcome.tolist(),
            "seconds": [round(s, 1) for s in seconds.tolist()],
            "falls": falls.int().tolist(),
            "kicks": kicks.int().tolist(),
        },
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{args.name}.json")
    with open(path, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    by_s = ", ".join(f"{t} s: {v:.1%}" for t, v in res["goal_rate_by_s"].items())
    median = res["time_to_goal_median_s"]
    print(f"[EVAL] {args.name}: {args.task}, {args.policy} {args.checkpoint}, {res['episodes']} lượt × {args.episode_s:g} s, seed {args.seed}", flush=True)
    print(f"[EVAL] ghi bàn {p:.1%} ± {res['goal_rate_se']:.1%} (cộng dồn {by_s}); thời gian ghi bàn trung vị "
          f"{median if median is None else round(median, 1)} s", flush=True)
    print(f"[EVAL] phản lưới {res['own_goal_rate']:.1%}, hết giờ {res['time_out_rate']:.1%}, kết thúc khác "
          f"{res['other_end_rate']:.1%}; ngã {res['falls_per_episode']:.2f}/lượt; sút {res['kicks_per_episode']:.2f}/lượt; "
          f"bóng ra ngoài vạch {res['ball_out_per_episode']:.2f}/lượt", flush=True)
    if camera:
        print(f"[EVAL] thấy bóng {res['ball_seen_frac']:.1%} thời gian; tìm thấy bóng trong {FOUND_S:g} s: "
              f"{res['found_within_30s']:.1%}", flush=True)
    print(f"[EVAL] ghi {path} ({res['wall_time_s'] / 60:.1f} phút)", flush=True)
    env.close()
