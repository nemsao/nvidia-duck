"""Kiểm não của intent client (intent/brain.py, chỉ numpy) chạy khớp não trong mô phỏng (kế hoạch GĐ4, tiêu chí 3).

  python check_intent.py --checkpoint .../model_2999.pt --npz .../exported/policy.npz --num_envs 32 --seconds 60

Mô phỏng chạy bài Real với não PyTorch như bộ đánh giá. Mỗi sân có một Brain nhận đúng những gì robot thật có: tư thế odometry và
vận tốc đo được, bóng và chân cột thấy trong khung thân (10 Hz), góc nghiêng thân (50 Hz). So từng bước: quan sát 24 chiều,
hành động, chế độ (đi / chờ sút / sút / ngã) và lệnh đầu ở mỗi nhịp 50 Hz, lúc sút và chân sút. In lần lệch đầu tiên của mỗi sân.
"""

import argparse
import sys
import time

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="IsaacContrib-Soccer-Real-MicroDuck", help="não bản 3e: RealV3e")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--npz", required=True, help="policy.npz do export_policy.py ghi")
parser.add_argument("--num_envs", type=int, default=32)
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=7)
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args
TASK = args.task

env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.episode_length_s = 120.0
args.device = env_cfg.sim.device
TOL = 1e-3  # sai khác cho phép giữa numpy (CPU) và torch (GPU), float32

with launch_simulation(env_cfg, args):
    import numpy as np

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    from isaaclab_tasks.contrib.microduck_course.intent.brain import Brain, Policy, RuntimeCfg
    from isaaclab_tasks.contrib.microduck_course.soccer_env_cfg import FIELD_X

    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(args.checkpoint, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    term = u.action_manager.get_term("joint_pos")
    p = u.perception

    # Nghe từng nhịp 50 Hz của tầng hành động: góc nghiêng thân trước nhịp, chế độ và lệnh đầu sau nhịp.
    ticks = []
    update = term._update_skills

    def spy(dt):
        g = term._robot.data.projected_gravity_b.torch[:, 2]
        tilt = torch.rad2deg(torch.acos((-g).clamp(-1.0, 1.0)))
        update(dt)
        ticks.append((tilt.cpu().numpy(), term.mode.cpu().numpy(), term.head_cmd.cpu().numpy(), term.kick_foot.cpu().numpy()))

    term._update_skills = spy
    net = Policy(args.npz)
    brains = [Brain(net, RuntimeCfg.for_policy(net, FIELD_X)) for _ in range(n)]
    for b in brains:
        b.reset()
    first = [None] * n  # lần lệch đầu tiên của mỗi sân
    stats = {"obs": [], "act": [], "head": [], "mode_ok": 0, "mode_all": 0, "kicks_sim": 0, "kicks_brain": 0, "kicks_both": 0}
    brain_s = 0.0

    def note(i, k, what):
        if first[i] is None:
            first[i] = f"bước {k}: {what}"

    obs, _ = env.reset()
    prev_mode = term.mode.cpu().numpy()
    steps = int(args.seconds / u.step_dt)
    for k in range(steps):
        last = {key: v.cpu().numpy() for key, v in p.last.items() if key in ("ball_b", "seen", "posts_b", "posts_seen", "odom")}
        vel = p.odom_obs.cpu().numpy()
        t0 = time.perf_counter()
        act_b = np.stack([brains[i].think(last["odom"][i], vel[i], last["ball_b"][i], bool(last["seen"][i]),
                                          last["posts_b"][i], last["posts_seen"][i], u.step_dt) for i in range(n)])
        brain_s += time.perf_counter() - t0
        obs_b = np.stack([b.obs for b in brains])
        with torch.inference_mode():
            act = policy(obs)
        d_obs = np.abs(obs_b - obs["policy"].cpu().numpy()).max(1)
        d_act = np.abs(act_b - act.cpu().numpy()).max(1)
        stats["obs"].append(d_obs)
        stats["act"].append(d_act)
        for i in np.nonzero(d_obs > TOL)[0]:
            j = int(np.abs(obs_b[i] - obs["policy"][i].cpu().numpy()).argmax())
            note(i, k, f"quan sát ô {j}: brain {obs_b[i, j]:.4f}, mô phỏng {float(obs['policy'][i, j]):.4f}")
        ticks.clear()
        with torch.inference_mode():
            obs, _, dones, _ = env.step(act)
        t0 = time.perf_counter()
        for tilt, mode, head, foot in ticks:
            for i in range(n):
                it = brains[i].tick(float(tilt[i]), 0.02)
                stats["mode_all"] += 1
                stats["mode_ok"] += int(it.mode == mode[i])
                if it.mode != mode[i]:
                    note(i, k, f"chế độ brain {it.mode}, mô phỏng {mode[i]}")
                stats["head"].append(float(np.abs(brains[i].head_cmd - head[i]).max()))
                if stats["head"][-1] > TOL:
                    note(i, k, f"lệnh đầu brain {np.round(brains[i].head_cmd, 3)}, mô phỏng {np.round(head[i], 3)}")
                sim_kick = mode[i] == 2 and prev_mode[i] != 2  # mô phỏng vừa vào KICK ở nhịp này
                stats["kicks_sim"] += int(sim_kick)
                if it.kick is not None:
                    stats["kicks_brain"] += 1
                    stats["kicks_both"] += int(sim_kick and it.kick == ("kick_left" if foot[i] == 0 else "kick_right"))
            prev_mode = mode
        brain_s += time.perf_counter() - t0
        for i in torch.nonzero(dones).flatten().tolist():
            brains[i].reset()
            prev_mode[i] = 0

    d_obs, d_act, d_head = np.concatenate(stats["obs"]), np.concatenate(stats["act"]), np.array(stats["head"])
    print(f"[INTENT] {n} sân × {args.seconds:g} s, so brain (numpy) với mô phỏng (torch) ở {len(d_obs)} bước 10 Hz và "
          f"{stats['mode_all']} nhịp 50 Hz", flush=True)
    print(f"[INTENT] quan sát: lệch lớn nhất {d_obs.max():.2e}, {np.mean(d_obs <= TOL):.2%} bước dưới {TOL:g}; hành động: lệch lớn "
          f"nhất {d_act.max():.2e}, {np.mean(d_act <= TOL):.2%} bước dưới {TOL:g}", flush=True)
    print(f"[INTENT] chế độ khớp {stats['mode_ok'] / max(1, stats['mode_all']):.2%} nhịp; lệnh đầu lệch lớn nhất {d_head.max():.2e}; "
          f"cú sút: mô phỏng {stats['kicks_sim']}, brain {stats['kicks_brain']}, khớp (cùng nhịp, cùng chân) {stats['kicks_both']}",
          flush=True)
    print(f"[INTENT] thời gian brain (think + 5 tick) trung bình {brain_s / (steps * n) * 1000:.3f} ms mỗi 0,1 s mỗi robot", flush=True)
    bad = [i for i in range(n) if first[i] is not None]
    print(f"[INTENT] sân lệch: {len(bad)}/{n}", flush=True)
    for i in bad[:8]:
        print(f"[INTENT]   sân {i}: {first[i]}", flush=True)
    env.close()
