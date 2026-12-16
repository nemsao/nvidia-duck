"""Xuất não chiến thuật ra ONNX và TorchScript cho robot thật (kế hoạch GĐ4), kiểm tra khớp và đo thời gian chạy trên CPU.

  python export_policy.py --checkpoint /workspace/isaaclab/logs/rsl_rl/microduck_soccer_real/<run>/model_2999.pt

Chạy bài Real (64 sân) để lấy quan sát thật, xuất policy.onnx, policy.pt và policy.npz (trọng số cho intent client, chỉ cần
numpy) vào thư mục exported/ cạnh checkpoint, rồi so đầu ra ONNX (bộ chạy tham chiếu của onnx, container không có onnxruntime),
TorchScript và numpy với não PyTorch trên các quan sát đó. Đo thời gian một bước (lô 1, một luồng CPU) và đếm phép nhân-cộng
để ước lượng trên RK3566 (Cortex-A55).
"""

import argparse
import json
import os
import sys
import time

import gymnasium as gym
import torch

from isaaclab.app import add_launcher_args, launch_simulation

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="IsaacContrib-Soccer-Real-MicroDuck", help="bài lấy quan sát (não bản 3: RealV3, 25 chiều)")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=200, help="số bước lấy quan sát (64 sân × 200 = 12.800 mẫu)")
add_launcher_args(parser)
parser.set_defaults(device=None, visualizer=["none"])
args, hydra_args = setup_preset_cli(parser, None)
sys.argv = [sys.argv[0]] + hydra_args
TASK = args.task

env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    dev = env.unwrapped.device
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(args.checkpoint, map_location=dev)
    policy = runner.get_inference_policy(device=dev)
    out = os.path.join(os.path.dirname(args.checkpoint), "exported")
    runner.export_policy_to_onnx(path=out, filename="policy.onnx")
    runner.export_policy_to_jit(path=out, filename="policy.pt")

    obs_list, act_list = [], []
    obs, _ = env.reset()
    with torch.inference_mode():
        for _ in range(args.steps):
            act = policy(obs)
            obs_list.append(obs["policy"].clone())
            act_list.append(act.clone())
            obs, *_ = env.step(act)
    x = torch.cat(obs_list).cpu()
    y_ref = torch.cat(act_list).cpu()

    jit = torch.jit.load(os.path.join(out, "policy.pt")).eval()
    with torch.no_grad():
        y_jit = jit(x)
    model = onnx.load(os.path.join(out, "policy.onnx"))
    names = [i.name for i in model.graph.input]
    ref = ReferenceEvaluator(model)
    try:
        y_onnx = torch.from_numpy(ref.run(None, {names[0]: x.numpy()})[0])
    except Exception:  # đầu vào cố định lô 1: chạy từng mẫu
        y_onnx = torch.from_numpy(np.concatenate([ref.run(None, {names[0]: x[i : i + 1].numpy()})[0] for i in range(len(x))]))
    d_jit = float((y_jit - y_ref).abs().max())
    d_onnx = float((y_onnx - y_ref).abs().max())

    # Trọng số cho intent client trên robot (intent/brain.py Policy, chỉ cần numpy): chuẩn hoá quan sát rồi các lớp Linear + ELU.
    actor = runner.alg.get_policy()  # mô-đun thường (bản TorchScript không còn là torch.nn.Linear)
    norm = actor.obs_normalizer
    linears = [m for m in actor.mlp.modules() if isinstance(m, torch.nn.Linear)]
    npz = {"obs_mean": norm._mean.squeeze(0), "obs_std": norm._std.squeeze(0), "eps": torch.tensor(norm.eps)}
    for i, m in enumerate(linears):
        npz[f"W{i}"], npz[f"b{i}"] = m.weight, m.bias
    npz = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in npz.items()}
    np.savez(os.path.join(out, "policy.npz"), **npz)

    def numpy_policy(o):
        h = (o - npz["obs_mean"]) / (npz["obs_std"] + npz["eps"])
        for i in range(len(linears)):
            h = h @ npz[f"W{i}"].T + npz[f"b{i}"]
            if i < len(linears) - 1:
                h = np.where(h > 0, h, np.expm1(h))
        return h

    d_npz = float(np.abs(numpy_policy(x.numpy()) - y_ref.numpy()).max())

    torch.set_num_threads(1)
    one = x[:1]
    with torch.no_grad():
        for _ in range(200):
            jit(one)
        t0 = time.perf_counter()
        for _ in range(2000):
            jit(one)
        ms = (time.perf_counter() - t0) / 2000 * 1000
    one_np = x[:1].numpy()
    for _ in range(200):
        numpy_policy(one_np)
    t0 = time.perf_counter()
    for _ in range(2000):
        numpy_policy(one_np)
    ms_np = (time.perf_counter() - t0) / 2000 * 1000
    macs = sum(int(np.prod(t.dims)) for t in model.graph.initializer if len(t.dims) == 2)

    res = {
        "checkpoint": args.checkpoint,
        "onnx": os.path.join(out, "policy.onnx"),
        "onnx_inputs": names,
        "onnx_input_shape": [d.dim_value or d.dim_param for d in model.graph.input[0].type.tensor_type.shape.dim],
        "samples": len(x),
        "max_abs_diff_jit": d_jit,
        "max_abs_diff_onnx": d_onnx,
        "max_abs_diff_numpy": d_npz,
        "cpu_ms_per_step_1thread": ms,
        "numpy_ms_per_step": ms_np,
        "macs": macs,
    }
    with open(os.path.join(out, "export_check.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"[EXPORT] {res['onnx']} (đầu vào {names}, hình {res['onnx_input_shape']})", flush=True)
    print(f"[EXPORT] {len(x)} quan sát thật: sai lệch lớn nhất TorchScript {d_jit:.2e}, ONNX {d_onnx:.2e}, numpy (policy.npz) "
          f"{d_npz:.2e} so với PyTorch", flush=True)
    print(f"[EXPORT] một bước trên một nhân CPU máy train: TorchScript {ms:.3f} ms, numpy {ms_np:.3f} ms; {macs} phép nhân-cộng", flush=True)
    env.close()
