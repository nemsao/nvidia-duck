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
import time

import numpy as np

from .brain import DOWN, KICK, PREP, WALK, Brain, Policy, RuntimeCfg
from .geometry import (
    Intrinsics,
    detect_posts_uyvy,
    floor_z,
    project,
    quat_axis_angle,
    quat_rotate,
    to_body,
    turn_from_rotate,
)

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


def _quat_from_axes(x_axis, y_axis, z_axis):
    """Quaternion (w đứng đầu) của phép quay có các cột là ảnh của trục x, y, z."""
    m = np.stack((x_axis, y_axis, z_axis), axis=1)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        return np.array((0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s))
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        return np.array(((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s))
    if m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        return np.array(((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s))
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
    return np.array(((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s))


def check_geometry() -> list[bool]:
    """project, Intrinsics.ray, fit_from_ball, detect_posts_uyvy."""
    results = []

    # 6. project: camera cao 0,24 m so với sàn, chúc xuống 30° → chạm sàn ở 0,24 / tan(30°) phía trước.
    #    Tư thế camera cv2 (x phải, y xuống, z dọc trục quang học) trong khung thân (x tới, y trái, z lên):
    #    trục z của camera = (cos30°, 0, -sin30°), x = (0, -1, 0), y = z × x.
    down30 = math.radians(30.0)
    fwd = np.array((math.cos(down30), 0.0, -math.sin(down30)))
    right = np.array((0.0, -1.0, 0.0))
    down = np.cross(fwd, right)
    cam_quat = _quat_from_axes(right, down, fwd)
    cam_pos = np.array((0.0, 0.0, 0.24))  # ống kính ở độ cao 0,24 m so với sàn
    odom = np.array((0.0, 0.0, 0.0))
    want = 0.24 / math.tan(down30)
    at = project((0.0, 0.0), cam_pos, cam_quat, (1.0, 0.0, 0.0, 0.0), odom, 0.0)
    ok = at is not None and abs(at[0] - want) < 1e-9 and abs(at[1]) < 1e-9
    results.append(
        check("project: camera 0,24 m trên sàn, chúc xuống 30° chạm sàn ở 0,24 / tan(30°)", ok,
              f"được ({at[0]:.6f}, {at[1]:.2e}), cần {want:.6f}" if at is not None else "không cắt được")
    )
    # Từ chối: tia nhìn lên, mặt phẳng phía trên ống kính, quá xa.
    refused = (
        project((0.0, 0.0), cam_pos, cam_quat, (1.0, 0.0, 0.0, 0.0), odom, 0.5) is None
        and project((0.0, 0.0), cam_pos, cam_quat, (1.0, 0.0, 0.0, 0.0), odom, 0.0, max_range=0.1) is None
    )
    results.append(check("project: từ chối khi mặt phẳng trên ống kính hoặc quá max_range", refused))

    # floor_z và to_body.
    fz_ok = floor_z(0.12) == 0.0 and abs(floor_z(0.0) + 0.12) < 1e-12
    tb = to_body((1.0, 0.0), (0.0, 0.0), math.radians(90.0))
    results.append(check("floor_z và to_body đúng công thức của robotd", fz_ok and np.allclose(tb, (0.0, -1.0)),
                         f"floor_z(0.12) = {floor_z(0.12)}, floor_z(0) = {floor_z(0.0)}, to_body = {tb}"))

    # 7. Intrinsics.ray đảo ngược phép chiếu pinhole thuận có méo (k1 = -0,2) trong 1e-6.
    k = Intrinsics(1000.0, 1000.0, 960.0, 540.0, (-0.2, 0.0, 0.0, 0.0, 0.0))

    def distort(x, y, k1=-0.2):
        r2 = x * x + y * y
        return x * (1.0 + r2 * k1), y * (1.0 + r2 * k1)

    worst = 0.0
    for x in np.linspace(-0.4, 0.4, 9):
        for y in np.linspace(-0.4, 0.4, 9):
            xd, yd = distort(x, y)
            got = k.ray(k.fx * xd + k.cx, k.fy * yd + k.cy)
            worst = max(worst, float(np.abs(got - np.array((x, y))).max()))
    results.append(check("Intrinsics.ray đảo phép chiếu pinhole có méo k1 = -0,2 trong 1e-6", worst < 1e-6,
                         f"sai lệch lớn nhất {worst:.2e}"))

    # Lượt quay: 0/90/180/270 → none/right/half/left (uyvy/src/lib.rs L46-56).
    turns_ok = [turn_from_rotate(d) for d in (0, 90, 180, 270)] == ["none", "right", "half", "left"]
    kt = Intrinsics(1000.0, 1000.0, 960.0, 540.0, (), "right")
    ray_ok = np.allclose(kt.ray(1460.0, 540.0), (0.0, 0.5), atol=1e-12)
    results.append(check("rotate 0/90/180/270 → none/right/half/left, ray của lượt 'right' đúng", turns_ok and ray_ok,
                         f"ray(1460, 540) với turn=right = {kt.ray(1460.0, 540.0)}"))

    # 8. fit_from_ball khôi phục fx, cx, fy, cy từ mẫu tổng hợp.
    want_k = Intrinsics(1065.0, 1066.0, 640.0, 360.0)
    rng = np.random.default_rng(1)
    samples = [((u, v), tuple(want_k.ray(u, v))) for u, v in rng.uniform((0.0, 0.0), (1280.0, 720.0), size=(40, 2))]
    got_k = Intrinsics.fit_from_ball(samples)
    err = max(abs(got_k.fx - want_k.fx), abs(got_k.cx - want_k.cx), abs(got_k.fy - want_k.fy), abs(got_k.cy - want_k.cy))
    results.append(check("fit_from_ball khôi phục fx, cx, fy, cy từ mẫu tổng hợp", err < 1e-6,
                         f"sai lệch lớn nhất {err:.2e}, được {got_k}"))

    # 9. detect_posts_uyvy: hai cột vàng trong khung UYVY 1920 x 1080, và bỏ cột chạm đáy.
    width, height, step = 1920, 1080, 6
    buf = np.zeros(width * height * 2, dtype=np.uint8)
    buf[0::4], buf[1::4], buf[2::4], buf[3::4] = 128, 90, 128, 90  # nền xám

    def rect(x0, x1, y0, y1, yuv):
        yv, uv, vv = yuv
        for py in range(y0, y1):
            base = py * width * 2
            for px in range(x0, x1):
                i = base + (px // 2) * 4
                buf[i], buf[i + 1], buf[i + 2], buf[i + 3] = uv, yv, vv, yv

    yellow = (200, 60, 200)  # Y 200, U 60, V 200 → vàng
    rect(600, 660, 300, 600, yellow)  # cột 1: cột ảnh 100..109, hàng 50..99
    rect(1200, 1260, 300, 600, yellow)  # cột 2: cột ảnh 200..209, hàng 50..99
    feet, seen = detect_posts_uyvy(buf, width, height, "yellow", step)
    want_feet = np.array([[630.0, 600.0], [1230.0, 600.0]])
    ok = np.allclose(feet, want_feet) and bool(seen[0]) and bool(seen[1])
    results.append(check("detect_posts_uyvy: hai cột vàng ở đúng điểm ảnh (u = tâm ô, v = mép dưới ô thấp nhất)", ok,
                         f"feet = {feet.tolist()}, seen = {seen.tolist()}"))

    rect(1500, 1560, 600, 1080, yellow)  # cột 3 chạm đáy ảnh (lớn hơn hai cột kia) → bị bỏ
    feet2, seen2 = detect_posts_uyvy(buf, width, height, "yellow", step)
    dropped = int(np.argmax(feet2[:, 1]))  # chân thấp nhất = cột chạm đáy
    kept = feet2[seen2]
    ok = (
        int(seen2.sum()) == 1
        and not bool(seen2[dropped])
        and abs(feet2[dropped, 1] - float(height)) < 1e-9
        and kept.shape == (1, 2)
        and (np.allclose(kept[0], want_feet[0]) or np.allclose(kept[0], want_feet[1]))
    )
    results.append(check("detect_posts_uyvy: bỏ cột chạm đáy ảnh", ok, f"feet = {feet2.tolist()}, seen = {seen2.tolist()}"))

    blue = (100, 200, 60)  # Y 100, U 200, V 60 → xanh
    rect(900, 960, 200, 400, blue)
    feet_b, seen_b = detect_posts_uyvy(buf, width, height, "blue", step)
    ok = np.allclose(feet_b[0], (930.0, 402.0)) and bool(seen_b[0]) and not bool(seen_b[1])
    results.append(check("detect_posts_uyvy: cột xanh dò đúng", ok, f"feet = {feet_b.tolist()}, seen = {seen_b.tolist()}"))

    # 10. Khung đã giao xoay một phần tư vòng (bo Zero 3W: rotate 90 → turn "right"): cột đứng dọc trong ảnh thẳng
    # đứng, nằm ngang trong khung đã giao; chân cột phải về đúng điểm ảnh của khung đã giao (ngược Geometry::upright_px).
    up = np.full((640, 360, 3), (90, 128, 128), dtype=np.uint8)  # ảnh thẳng đứng (Y, U, V), rộng 360, cao 640
    up[200:400, 90:110] = (200, 60, 200)
    up[200:400, 240:260] = (200, 60, 200)
    dl = np.rot90(up, 1)  # khung đã giao 640 × 360; np.rot90(dl, -1) là ảnh thẳng đứng
    hh, ww = dl.shape[:2]
    pairs = dl.reshape(hh, ww // 2, 2, 3)
    buf_r = np.stack((pairs[:, :, 0, 1], pairs[:, :, 0, 0], pairs[:, :, 0, 2], pairs[:, :, 1, 0]), -1).reshape(-1).copy()
    feet_r, seen_r = detect_posts_uyvy(buf_r, ww, hh, "yellow", 2, turn="right")
    want = sorted([(400.0, 360.0 - 100.0), (400.0, 360.0 - 250.0)], key=lambda p: p[1])
    got = sorted(map(tuple, feet_r.tolist()), key=lambda p: p[1])
    ok = bool(seen_r.all()) and all(abs(g[0] - w[0]) <= 2 and abs(g[1] - w[1]) <= 2 for g, w in zip(got, want))
    results.append(check("detect_posts_uyvy: khung xoay một phần tư vòng (turn right), chân cột về điểm ảnh khung đã giao",
                         ok, f"feet = {feet_r.tolist()}, seen = {seen_r.tolist()}, muốn {want}"))
    return results


def check_link() -> list[bool]:
    """Một vòng JSON-RPC qua RobotLink với máy chủ giả trên Unix socket tạm."""
    import json
    import socket
    import threading

    if not hasattr(socket, "AF_UNIX"):
        print("[INTENT] bỏ qua kiểm tra JSON-RPC: máy này không có AF_UNIX (ví dụ Windows)", flush=True)
        return []
    from .link import RobotLink

    results = []
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "fake.sock")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(1)
        seen = {}

        def serve():
            conn, _ = server.accept()
            buf = b""
            states_sent = 0
            while True:
                while b"\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        return
                    buf += chunk
                line, buf = buf.split(b"\n", 1)
                msg = json.loads(line)
                seen.setdefault("methods", []).append(msg.get("method"))
                if msg.get("method") == "hello":
                    seen["hello"] = msg
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                              "result": {"api_version": 77, "daemon_version": None, "revision": None}}) + "\n").encode())
                elif msg.get("method") == "robot.subscribe":
                    seen["subscribe"] = msg
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                              "result": {"accepted": True, "skills": ["kick_left", "kick_right"]}}) + "\n").encode())
                    for i in range(3):
                        conn.sendall((json.dumps({"jsonrpc": "2.0", "method": "robot.state",
                                                  "params": {"t": float(i), "odom": {"position": [i * 0.1, 0.0, 0.12], "yaw": 0.0}}}) + "\n").encode())
                        states_sent += 1
                elif msg.get("method") == "robot.do":
                    seen["do"] = msg
                    conn.sendall((json.dumps({"jsonrpc": "2.0", "id": msg["id"],
                                              "result": {"accepted": False, "reason": "a stick is pushed"}}) + "\n").encode())
                    time.sleep(0.2)
                    conn.close()
                    return
                else:
                    seen.setdefault("notifications", []).append(msg)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        link = RobotLink(path)
        link.subscribe(hz=50)
        got = link.wait_state(timeout=2.0, seen=0)
        link.move(0.1, 0.0, 0.2)
        link.head(0.0, 0.1, 0.2, 0.0, alpha=1.0)
        link.do("kick_left")
        result = link.last_do_result(timeout=2.0)
        thread.join(timeout=3.0)
        server.close()
        link.close()

        methods = seen.get("methods", [])
        ok = (
            got is not None
            and seen.get("hello", {}).get("params", {}).get("client") == "intent"
            and seen.get("hello", {}).get("params", {}).get("api_version") == 77
            and seen.get("subscribe", {}).get("params", {}).get("hz") == 50
            and "robot.move" in methods
            and "robot.head" in methods
            and seen.get("do", {}).get("params", {}).get("skill") == "kick_left"
            and result is not None
            and result[0] == "kick_left"
            and result[1] is False
            and result[2] == "a stick is pushed"
            and any("kick_left" in e for e in link.errors)
        )
        results.append(check("vòng JSON-RPC qua RobotLink với máy chủ giả trên Unix socket tạm", ok,
                             f"hello client = {seen.get('hello', {}).get('params', {}).get('client')}, "
                             f"do = {result}, lỗi = {link.errors[:1]}"))
    return results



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

        results.extend(check_geometry())
        results.extend(check_link())

    bad = sum(1 for r in results if not r)
    print(f"[INTENT] {len(results) - bad}/{len(results)} kiểm đạt", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
