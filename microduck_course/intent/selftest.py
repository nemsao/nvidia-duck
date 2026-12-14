"""Tự kiểm não của robot thật (chỉ numpy):  python -m microduck_course.intent.selftest

Dựng một policy.npz ngẫu nhiên (24 → 32 → 4) trong thư mục tạm rồi kiểm từng phần của brain.py so với công thức của
mô phỏng: chạy thuận của chính sách, bố cục 24 chiều của quan sát, luật sút (PREP → sút → WALK → nghỉ 3 s), đầu quay
theo bóng không quá head_rate, và ngã / đứng dậy.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

from .brain import DOWN, KICK, PREP, WALK, Brain, Policy, RuntimeCfg

try:  # Windows: console mặc định cp1252 không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

FIELD_X = 1.5
POSTS = np.array([[FIELD_X, -0.3], [FIELD_X, 0.3], [-FIELD_X, -0.3], [-FIELD_X, 0.3]], dtype=np.float64)
SEEN = np.array([True, True, True, True])


def make_policy(dirname: str) -> tuple[str, dict]:
    """24 → 32 → 4, ELU sau lớp ẩn; hàng cuối của lớp ra bị khoá để hành động thứ 4 luôn <= 0 (đầu nhìn theo bóng)."""
    rng = np.random.default_rng(7)
    keys = {
        "obs_mean": rng.normal(size=24).astype(np.float32),
        "obs_std": (rng.uniform(0.5, 2.0, size=24)).astype(np.float32),
        "eps": np.float32(1e-6),
        "W0": rng.normal(scale=0.3, size=(32, 24)).astype(np.float32),
        "b0": rng.normal(scale=0.1, size=(32,)).astype(np.float32),
        "W1": rng.normal(scale=0.3, size=(4, 32)).astype(np.float32),
        "b1": rng.normal(scale=0.1, size=(4,)).astype(np.float32),
    }
    keys["W1"][3] = 0.0
    keys["b1"][3] = -1.0
    path = os.path.join(dirname, "policy.npz")
    np.savez(path, **keys)
    return path, keys


def hand_forward(keys: dict, obs) -> np.ndarray:
    """Tính tay từng lớp, không dùng Policy."""
    x = (np.asarray(obs, dtype=np.float64) - keys["obs_mean"]) / (keys["obs_std"] + float(keys["eps"]))
    x = x @ keys["W0"].T + keys["b0"]
    x = np.where(x > 0, x, np.expm1(x))
    return x @ keys["W1"].T + keys["b1"]


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[INTENT] {'ok  ' if ok else 'FAIL'} {name}{(' — ' + detail) if detail else ''}", flush=True)
    return bool(ok)


def main() -> int:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        path, keys = make_policy(tmp)
        policy = Policy(path)
        cfg = RuntimeCfg(field_x=FIELD_X)

        # 1. Chạy thuận của chính sách so với tính tay.
        rng = np.random.default_rng(3)
        obs = rng.normal(size=24).astype(np.float32)
        got, want = policy(obs), hand_forward(keys, obs)
        results.append(
            check("chạy thuận chính sách 24→32→4 khớp tính tay", np.allclose(got, want, atol=1e-5) and got.dtype == np.float32,
                  f"sai lệch lớn nhất {float(np.abs(got - want).max()):.2e}")
        )

        # 2. Bố cục 24 chiều của quan sát.
        b = Brain(policy, cfg)
        act = b.think((0.0, 0.0, 0.0), (0.1, -0.2, 0.3), (0.15, 0.05), True, POSTS, SEEN)
        o = b.obs
        layout_ok = (
            o.shape == (24,)
            and np.allclose(o[0:2], (0.15, 0.05))  # bóng trong khung thân
            and np.allclose(o[2:4], (0.0, 0.0))  # vận tốc bóng: mới thấy một khung nên chưa có
            and o[4] == 1.0  # thấy bóng ở bước này
            and abs(o[5] - 0.0) < 1e-6  # tuổi bóng / 3 s
            and np.allclose(o[6:8], (FIELD_X, 0.0))  # tâm khung thành tấn công
            and np.allclose(o[8:10], (1.0, 0.0))  # hướng trục +x của sân
            and o[10] == 1.0  # thấy cột ở bước này
            and abs(o[11] - 0.0) < 1e-6  # tuổi khung / 20 s
            and np.allclose(o[12:15], (0.1, -0.2, 0.3))  # odom: vận tốc đo được
            and np.allclose(o[15:17], (0.0, 0.0))  # đầu / (1.1, 1.4)
            and np.allclose(o[17:20], (0.0, 0.0, 0.0))  # kỹ năng: chưa bận, chưa nghỉ, chưa ngã
            and np.allclose(o[20:24], (0.0, 0.0, 0.0, 0.0))  # hành động trước (bước đầu = 0)
            and np.allclose(b.last_action, act)  # hành động vừa tính, thô
        )
        results.append(check("quan sát có 24 giá trị đúng bố cục (bóng 6, khung 6, odom 3, đầu 2, kỹ năng 3, hành động 4)", layout_ok,
                            f"shape {o.shape}"))

        # 3. Luật sút: bóng trong điểm sút, khung thẳng phía trước → PREP, 0,6 s sau sút đúng chân, 0,5 s sau về WALK,
        #    và không sút lại trước khi hết 3,0 s nghỉ.
        for side, name in ((-1.0, "kick_right"), (1.0, "kick_left")):
            b = Brain(policy, cfg)
            b.think((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.15, side * 0.05), True, POSTS, SEEN)
            prep_at = kick_at = walk_at = None
            kicks = []
            for _ in range(400):  # 8 s ở 50 Hz
                it = b.tick(0.0)
                if it.mode == PREP and prep_at is None:
                    prep_at = b.clock
                if it.kick is not None:
                    kicks.append((b.clock, it.kick))
                    if kick_at is None:
                        kick_at = b.clock
                if kick_at is not None and walk_at is None and it.mode == WALK:
                    walk_at = b.clock
            first = kicks[0] if kicks else (float("nan"), None)
            ok = (
                prep_at is not None
                and kick_at is not None
                and first[1] == name
                and abs((kick_at - prep_at) - cfg.prep_s) <= 0.05
                and walk_at is not None
                and abs((walk_at - kick_at) - cfg.kick_s) <= 0.05
                and all(t - kick_at >= cfg.kick_s + cfg.kick_cooldown_s - 1e-6 for t, _ in kicks[1:])
            )
            results.append(
                check(f"luật sút (bóng {'phải' if side < 0 else 'trái'}): PREP → {name} sau 0,6 s → WALK sau 0,5 s → nghỉ 3,0 s",
                      ok, f"PREP {prep_at:.2f}s, sút {kick_at:.2f}s ({first[1]}), WALK {walk_at:.2f}s, {len(kicks)} cú sút")
            )

        # 4. Đầu quay về bóng ở 45° bên trái, không quá head_rate mỗi giây.
        b = Brain(policy, cfg)
        d = 0.5
        ball_b = (d * math.cos(math.radians(45.0)), d * math.sin(math.radians(45.0)))
        b.think((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), ball_b, True, POSTS, SEEN)
        prev, worst = b.head_cmd[2], 0.0
        for _ in range(60):  # 1,2 s
            b.tick(0.0)
            worst = max(worst, abs(b.head_cmd[2] - prev) / 0.02)
            prev = b.head_cmd[2]
        ok = worst <= cfg.head_rate + 1e-6 and abs(b.head_cmd[2] - math.radians(45.0)) < 1e-3
        results.append(
            check("đầu quay về bóng ở 45° trái, không quá head_rate", ok,
                  f"tốc độ lớn nhất {worst:.3f} rad/s, yaw cuối {math.degrees(b.head_cmd[2]):.2f}°")
        )

        # 5. Ngã (80°) → DOWN, lệnh vận tốc = 0; thẳng lại đủ 0,3 s → WALK.
        b = Brain(policy, cfg)
        b.think((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.5, 0.0), True, POSTS, SEEN)
        it = b.tick(80.0)
        down_ok = it.mode == DOWN and it.twist == (0.0, 0.0, 0.0) and it.head == (0.0, 0.0, 0.0, 0.0) and it.kick is None
        up_at = None
        for _ in range(100):
            it = b.tick(10.0)
            if it.mode == WALK:
                up_at = b.clock
                break
        results.append(
            check("ngã 80° → DOWN, lệnh = 0; đứng lại 0,3 s → WALK", down_ok and up_at is not None and abs(up_at - 0.3) <= 0.05,
                  f"chế độ {DOWN}, lệnh {it.twist}, đứng lại sau {up_at:.2f}s" if up_at else "không đứng lại")
        )

    bad = sum(1 for r in results if not r)
    print(f"[INTENT] {len(results) - bad}/{len(results)} kiểm đạt", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
