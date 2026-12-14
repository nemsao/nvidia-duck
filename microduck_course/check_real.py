"""Kiểm định mắt của bài sát robot thật (kế hoạch GĐ1, tiêu chí 7 và 8) trên ảnh render của camera ở đầu.

  REAL_CAM_HFOV=62 python check_real.py --num_envs 64 --seconds 40

Vịt đi lung tung (lệnh ngẫu nhiên đổi mỗi 3 s), đầu nhìn theo bóng thật để bóng vào khung hình ở mọi khoảng cách. Mỗi bước so
vị trí bóng (a) nhận bằng bản chép ball.rs trên ảnh render, (b) theo mô hình cảm biến dùng lúc train, với vị trí thật. In tỷ lệ
thấy và sai số theo khoảng cách cho cả hai, và tỷ lệ sai số mô hình / ảnh render (tiêu chí: không lệch quá 1,5 lần).
"""

import argparse
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

TASK = "IsaacContrib-Soccer-RealCam-MicroDuck"
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--seconds", type=float, default=40.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--dump", default="", help="thư mục lưu ảnh lưới của 4 sân đầu (PNG) mỗi 2 s, đánh dấu chỗ bóng thật")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.episode_length_s = 1e4
args.device = env_cfg.sim.device
BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0))

with launch_simulation(env_cfg, args):
    from isaaclab_tasks.contrib.microduck_course import soccer_rl

    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    n, dev, dt = u.num_envs, u.device, u.step_dt
    obs, _ = env.reset()
    p = u.perception
    p.oracle_gaze = True
    g = torch.Generator(device=dev).manual_seed(args.seed)
    action = torch.zeros(n, u.action_manager.total_action_dim, device=dev)
    action[:, 3] = -1.0  # đầu nhìn bóng
    rows = {k: [] for k in ("dist", "cam_seen", "cam_err", "model_seen", "model_err")}
    misses = []
    steps = int(args.seconds / dt)
    for k in range(steps):
        if k % int(3.0 / dt) == 0:
            action[:, 0] = torch.rand(n, generator=g, device=dev) * 1.3 - 0.3
            action[:, 2] = torch.rand(n, generator=g, device=dev) * 2 - 1
        with torch.inference_mode():
            obs, *_ = env.step(action)
        if k < 10:
            continue  # ảnh đầu tiên chưa theo kịp tư thế camera
        last = p.last
        term = u.action_manager.get_term("joint_pos")
        rows.setdefault("down", []).append(term.mode == term.DOWN)
        su_all, sv_all, sd_all = last["shot_uv"].unbind(-1)
        rows.setdefault("in_view", []).append((sd_all > 0.05) & (su_all >= 0) & (su_all < 320) & (sv_all >= 0) & (sv_all < 180))
        miss = (~rows["down"][-1]) & rows["in_view"][-1] & last["model_seen"] & ~last["seen"]
        if args.dump and miss.any() and len(misses) < 12:
            from PIL import Image

            from isaaclab_tasks.contrib.microduck_course.perception import detect_ball

            os.makedirs(args.dump, exist_ok=True)
            _, _, _, _, st = detect_ball(last["img"], stats=True)
            for e in torch.nonzero(miss).flatten().tolist()[:2]:
                su, sv, sd = (float(x) for x in last["shot_uv"][e])
                fx = 160 / torch.tan(p.rig.hfov[e] / 2)
                img = last["img"][e].clone().to(torch.uint8)
                Image.fromarray(img.cpu().numpy()).save(os.path.join(args.dump, f"miss_{len(misses):02d}_s{k:04d}_e{e}.png"))
                misses.append((k, e))
                print(f"[REAL] bỏ sót {len(misses)}: bước {k} sân {e}, bóng chiếu vào ô ({su:.0f}, {sv:.0f}), sâu {sd:.2f} m, bán kính "
                      f"dự kiến {float(fx * 0.035 / sd):.1f} ô; ảnh: {int(st['cells'][e])} ô tím, khung {int(st['w'][e])}x{int(st['h'][e])}, "
                      f"độ đầy {float(st['fill'][e]):.2f}, tỷ lệ cạnh {float(st['aspect'][e]):.2f}, chạm mép {bool(st['edge'][e])}", flush=True)
        if args.dump and k % int(2.0 / dt) == 0 and False:
            from PIL import Image

            from isaaclab_tasks.contrib.microduck_course.perception import rgb_to_yuv

            os.makedirs(args.dump, exist_ok=True)
            for e in range(min(4, n)):
                img = last["img"][e].clone().to(torch.uint8)
                su, sv, sd = (float(x) for x in last["shot_uv"][e])
                if sd > 0 and 0 <= su < img.shape[1] and 0 <= sv < img.shape[0]:
                    iu, iv = int(su), int(sv)
                    img[max(0, iv - 3) : iv + 4, iu] = torch.tensor((0, 255, 255), dtype=torch.uint8, device=img.device)
                    img[iv, max(0, iu - 3) : iu + 4] = torch.tensor((0, 255, 255), dtype=torch.uint8, device=img.device)
                Image.fromarray(img.cpu().numpy()).save(os.path.join(args.dump, f"s{k:04d}_e{e}.png"))
                y, uu, vv = rgb_to_yuv(last["img"][e].float())
                peak = (uu + vv).argmax()
                print(f"[REAL] ảnh bước {k} sân {e}: chế độ {int(term.mode[e])} (1 = ngã), lệnh đầu "
                      f"{[round(x, 2) for x in term.head_cmd[e].tolist()]}; bóng thật chiếu vào ô ({su:.0f}, {sv:.0f}), sâu {sd:.2f} m; render thấy "
                      f"{bool(last['seen'][e])}, mô hình thấy {bool(last['model_seen'][e])}; ô tím nhất YUV "
                      f"({float(y.flatten()[peak]):.0f}, {float(uu.flatten()[peak]):.0f}, {float(vv.flatten()[peak]):.0f})", flush=True)
        pos, _ = soccer_rl._robot(u)
        true = last["ball_true"]
        rows["dist"].append(torch.linalg.norm(true - pos, dim=-1))
        rows["cam_seen"].append(last["seen"])
        rows["cam_err"].append(torch.linalg.norm(last["ball_xy"] - true, dim=-1))
        rows["model_seen"].append(last["model_seen"])
        rows["model_err"].append(torch.linalg.norm(last["model_xy"] - true, dim=-1))
    r = {k: torch.cat(v) for k, v in rows.items()}
    print(f"[REAL] camera ở đầu, góc nhìn {os.environ.get('REAL_CAM_HFOV', '62')}°, {n} vịt × {args.seconds:g} s, đầu nhìn theo bóng thật", flush=True)
    print(f"[REAL] thời gian nằm ngã {float(r['down'].float().mean()):.1%}; số vịt từng ngã {int(term.fell.sum())}/{n}; "
          f"lúc đứng, bóng nằm trong khung hình {float(r['in_view'][~r['down']].float().mean()):.1%} thời gian", flush=True)
    keep = ~r.pop("down") & r.pop("in_view")  # chỉ so lúc vịt đứng và bóng nằm trong khung hình: đo bộ nhận, không đo đầu
    r = {k: v[keep] for k, v in r.items()}
    for lo, hi in BINS:
        m = (r["dist"] >= lo) & (r["dist"] < hi)
        if not m.any():
            continue
        line = f"[REAL] bóng cách {lo:.1f}-{hi:.1f} m ({int(m.sum())} mẫu):"
        meds = []
        for name, label in (("cam", "ảnh render"), ("model", "mô hình")):
            seen = r[f"{name}_seen"] & m
            rate = float(seen.sum()) / float(m.sum())
            if seen.any():
                e = r[f"{name}_err"][seen]
                med, p90 = float(e.median()), float(e.quantile(0.9))
                meds.append(med)
                line += f" {label} thấy {rate:.0%}, sai trung vị {med * 100:.1f} cm, 90% dưới {p90 * 100:.1f} cm;"
            else:
                line += f" {label} thấy 0%;"
        if len(meds) == 2 and meds[0] > 0:
            line += f" mô hình / ảnh = {meds[1] / meds[0]:.2f}"
        print(line, flush=True)
    env.close()
