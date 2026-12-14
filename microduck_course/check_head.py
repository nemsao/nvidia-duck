"""Gắn camera ở đầu MicroDuck trong Isaac Lab đúng chỗ camera thật (điểm head_camera trong MJCF của Pollen).

Mô hình Isaac Lab xuất từ bản thiết kế cũ hơn: khâu đầu sau khớp head_roll tên jaw_soft, khung toạ độ khác bottom_head_shell
của MJCF hiện tại. Cách làm:
  1. Vịt đứng (velstand v10, lệnh 0). Từ góc khớp đầu đo được, tính tư thế camera trong khung trunk_base theo chuỗi khớp MJCF
     (camera ở head_camera, nhìn theo hướng mặt), rồi đổi sang khung jaw_soft của Isaac Lab: ra phép gắn X.
  2. Ra lệnh cúi đầu và quay đầu, đo lại: so camera theo Isaac Lab (jaw_soft · X) với camera theo MJCF ở góc khớp mới.
Trùng nhau thì X dùng được cho camera của bài đá bóng. In X, độ cao camera và góc nhìn xuống.
"""

import argparse
import math
import os
import sys

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

TASK = "IsaacContrib-Velocity-Flat-MicroDuck"
CMD = slice(48, 61)
HEAD_CMD = 51  # lệnh đầu (neck_pitch, head_pitch, head_yaw, head_roll) ở ô 51..54
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--seconds", type=float, default=2.0)
parser.add_argument("--head", type=float, nargs=4, default=(0.0, 0.5, 0.4, 0.0), help="lệnh đầu thử ở bước 2")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args

from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_CFG  # noqa: E402

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.scene.robot = MICRODUCK_ALLCOLLISIONS_CFG.replace(prim_path=env_cfg.scene.robot.prim_path)
env_cfg.sim.physics.solver_cfg.nconmax = 96
env_cfg.sim.physics.solver_cfg.njmax = 768
env_cfg.terminations.fell_over = None
env_cfg.events.push_robot = None
env_cfg.episode_length_s = 1e4
args.device = env_cfg.sim.device

# Chuỗi khớp trunk_base → bottom_head_shell trong robot_allcollisions.xml (vị trí, quat wxyz; khớp quay quanh z của thân con).
CHAIN = (
    ((0.0271439, 0.0145, 0.0325), (0.0, 0.0, -0.707107, 0.707107), "neck_pitch"),
    ((-7.482e-06, -0.0500229, 0.0), (0.0, 0.0, 1.0, 0.0), "head_pitch"),
    ((0.0, -0.0167931, -0.0146), (0.5, 0.5, -0.5, 0.5), "head_yaw"),
    ((0.0, 0.016, 0.0165), (0.707107, -0.707107, 0.0, 0.0), "head_roll"),
)
HEAD_CAMERA = (0.0, -0.0156, -0.0584)  # điểm head_camera trong khung bottom_head_shell
# Camera kiểu "world" của Isaac Lab (x nhìn tới, y sang trái, z lên) trong khung bottom_head_shell: mặt vịt nhìn theo -z,
# đỉnh đầu theo -y (MJCF đặt camera quat 0 0 -1 0 là nhìn ngược vào đầu, nên không dùng).
CAM_AXES = ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0))  # hàng = trục x, y, z của khung thân; cột = trục camera


def mat_wxyz(q):
    w, x, y, z = (v / math.sqrt(sum(c * c for c in q)) for v in q)
    return torch.tensor(
        [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]],
        dtype=torch.float64,
    )


def mjcf_camera(angles):
    """Tư thế camera trong khung trunk_base theo MJCF (vị trí, ma trận quay cột = trục camera)."""
    r, p = torch.eye(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    for pos, quat, joint in CHAIN:
        p = p + r @ torch.tensor(pos, dtype=torch.float64)
        c, s = math.cos(angles[joint]), math.sin(angles[joint])
        r = r @ mat_wxyz(quat) @ torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    return p + r @ torch.tensor(HEAD_CAMERA, dtype=torch.float64), r @ torch.tensor(CAM_AXES, dtype=torch.float64)


def look(r):
    """Hướng nhìn (độ) của camera: phương vị trong khung thân và góc chúc xuống."""
    f = r[:, 0]
    return math.degrees(math.atan2(float(f[1]), float(f[0]))), math.degrees(math.asin(float(-f[2])))


with launch_simulation(env_cfg, args):
    from isaaclab.utils.math import matrix_from_quat, quat_from_matrix

    env = gym.make(TASK, cfg=env_cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    velstand = torch.jit.load(os.path.join(os.path.dirname(__file__), "policies", "pollen_v10", "velstand.pt")).to(u.device).eval()
    names, jn = robot.body_names, robot.joint_names
    trunk, jaw = names.index("trunk_base"), names.index("jaw_soft")
    obs, _ = env.reset()

    def settle(head):
        global obs
        for _ in range(int(args.seconds / u.step_dt)):
            o = obs["policy"].clone()
            o[:, CMD] = 0.0
            o[:, HEAD_CMD : HEAD_CMD + 4] = torch.tensor(head, device=u.device)
            with torch.no_grad():
                obs, *_ = env.step(velstand(o))
        pos = robot.data.body_pos_w.torch[0].double().cpu()
        rot = matrix_from_quat(robot.data.body_quat_w.torch[0]).double().cpu()
        rel_p = rot[trunk].T @ (pos[jaw] - pos[trunk])
        rel_r = rot[trunk].T @ rot[jaw]
        q = robot.data.joint_pos.torch[0].cpu()
        angles = {j: float(q[jn.index(j)]) for j in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")}
        return rel_p, rel_r, angles, float(pos[trunk, 2] - u.scene.env_origins[0, 2].cpu()), rot[trunk]

    if os.environ.get("HEAD_MESHES"):
        # Hình nào bao quanh hoặc chắn trước camera: hộp bao của từng mesh trong khung jaw_soft (USD lúc tạo).
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

        stage = sim_utils.get_current_stage()
        robot_root = "/World/envs/env_0/Robot"
        jaw_prim = None
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_root), Usd.TraverseInstanceProxies()):
            if prim.GetName() == "jaw_soft" and prim.IsA(UsdGeom.Xformable):
                jaw_prim = prim
                break
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"])
        cam_local = torch.tensor((0.016, -0.00006, -0.06141))
        print(f"[HEAD] khâu jaw_soft ở {jaw_prim.GetPath() if jaw_prim else None}; camera trong khung jaw_soft {cam_local.tolist()}", flush=True)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_root), Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Sphere):
                box = cache.ComputeRelativeBound(prim, jaw_prim).ComputeAlignedRange()
                lo, hi = torch.tensor(list(box.GetMin())), torch.tensor(list(box.GetMax()))
                gap = torch.maximum(lo - cam_local, cam_local - hi).clamp_min(0).norm()
                if gap < 0.08:
                    inside = bool(((cam_local >= lo) & (cam_local <= hi)).all())
                    print(f"[HEAD] mesh {str(prim.GetPath()).replace(robot_root, '')}: hộp {[round(v, 3) for v in lo.tolist()]} → "
                          f"{[round(v, 3) for v in hi.tolist()]}, camera {'NẰM TRONG' if inside else f'cách {float(gap) * 100:.1f} cm'}", flush=True)
        env.close()
        sys.exit(0)
    p0, r0, a0, h0, rt0 = settle((0.0, 0.0, 0.0, 0.0))
    cam_p, cam_r = mjcf_camera(a0)
    x_p = r0.T @ (cam_p - p0)  # camera trong khung jaw_soft
    x_r = r0.T @ cam_r
    x_q = quat_from_matrix(x_r.float().unsqueeze(0))[0]
    yaw0, down0 = look(rt0 @ cam_r)
    print(f"[HEAD] đứng, lệnh đầu 0: góc khớp { {k: round(v, 3) for k, v in a0.items()} }; thân cao {h0:.3f} m; camera cao "
          f"{h0 + float((rt0 @ cam_p)[2]):.3f} m; nhìn phương vị {yaw0:+.1f}°, chúc xuống {down0:+.1f}°", flush=True)
    print(f"[HEAD] X (camera trong khung jaw_soft): vị trí {[round(v, 5) for v in x_p.tolist()]}, quat xyzw "
          f"{[round(v, 5) for v in x_q.tolist()]}", flush=True)

    p1, r1, a1, h1, rt1 = settle(tuple(args.head))
    isaac_p, isaac_r = p1 + r1 @ x_p, r1 @ x_r
    ref_p, ref_r = mjcf_camera(a1)
    err_mm = float((isaac_p - ref_p).norm()) * 1000
    err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(isaac_r @ ref_r.T)) - 1) / 2))))
    yaw1, down1 = look(rt1 @ isaac_r)
    moved = {k: round(a1[k] - a0[k], 3) for k in a0}
    print(f"[HEAD] lệnh đầu {tuple(args.head)} (neck, head_pitch, head_yaw, roll): khớp đầu đổi {moved}; camera nhìn "
          f"phương vị {yaw1:+.1f}°, chúc xuống {down1:+.1f}°", flush=True)
    print(f"[HEAD] camera theo Isaac Lab (jaw_soft · X) so với MJCF ở góc khớp mới: lệch {err_mm:.1f} mm, quay lệch {err_deg:.2f}°", flush=True)
    env.close()
