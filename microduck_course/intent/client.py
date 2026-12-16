"""Chạy não trên robot thật:  python -m microduck_course.intent.client --npz policy.npz --field-x 1.5

Nhịp 50 Hz theo robot.state (robot.subscribe hz=50): mỗi trạng thái thì tick() rồi gửi robot.move và
robot.head; cứ mỗi 5 trạng thái (10 Hz) thì dựng đầu vào và gọi think(). Bóng đến từ media.ballSeen
của mediad, cột khung thành đến từ media.frame (luồng nền dò màu vàng / xanh trên bộ đệm UYVY).

Mọi thứ ở đây chỉ cần Python 3.10+ và numpy; không import Isaac Lab hay torch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time

import numpy as np

from .brain import Brain, Policy, RuntimeCfg
from .geometry import Intrinsics, detect_posts_uyvy, floor_z, project, to_body, turn_from_rotate
from .link import MEDIA_SOCK, ROBOT_SOCK, MediaLink, RobotLink

DT_TICK = 0.02  # 50 Hz
THINK_EVERY = 5  # 10 Hz
TRUNK_HEIGHT = 0.12
BALL_R = 0.035
FIT_SAMPLES = 20
KEEPALIVE_S = 0.1  # nhắc lại lệnh ít nhất 10 lần mỗi giây
HEAD_STEP = 0.005  # rad: lệnh đầu đổi ít hơn thế thì chưa gửi (đầu quay tối đa 0,04 rad mỗi nhịp)


def _pose_of(state: dict):
    """Tách (cam_pos, cam_quat, imu_quat, odom_pos, odom_xy, yaw) từ một robot.state."""
    frames = state.get("frames") or {}
    cam = frames.get("camera") or {}
    imu = state.get("imu") or {}
    odom = state.get("odom") or {}
    cam_pos = np.asarray(cam.get("pos", (0.0, 0.0, 0.0)), dtype=np.float64)
    cam_quat = np.asarray(cam.get("quat", (1.0, 0.0, 0.0, 0.0)), dtype=np.float64)
    imu_quat = np.asarray(imu.get("quat", (1.0, 0.0, 0.0, 0.0)), dtype=np.float64)
    pos = np.asarray(odom.get("position", (0.0, 0.0, TRUNK_HEIGHT)), dtype=np.float64)
    yaw = float(odom.get("yaw", 0.0))
    return cam_pos, cam_quat, imu_quat, pos, pos[:2].copy(), yaw


def _tilt_deg(state: dict) -> float:
    """Độ nghiêng = degrees(acos(-gravity_z)) từ safety.gravity (đứng thẳng là [0, 0, -1])."""
    g = (state.get("safety") or {}).get("gravity") or (0.0, 0.0, -1.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2])))))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Shared:
    """Chỗ dùng chung giữa luồng dò cột và vòng lặp chính."""

    def __init__(self, intrinsics: Intrinsics, hfov: float | None = None):
        self.lock = threading.Lock()
        self.intrinsics = intrinsics
        self.hfov = hfov  # nội tại danh nghĩa (không có của mediad): dựng lại theo cỡ khung thật khi khung đầu tới
        self.frame_size = (1920, 1080)  # khung đã giao (width, height)
        self.post_seq = 0
        self.posts = None  # (yellow_world (2,2), yellow_seen (2,), blue_world (2,2), blue_seen (2,))
        self.post_ms = 0.0
        self.frame_ms = 0.0
        self.post_proj_ms = 0.0
        self.stop = False
        self.log = []  # [(t, nhãn, nội tại)]


class PostWorker(threading.Thread):
    """Lấy khung ở --post-hz, dò cột vàng (khung tấn công) và xanh (khung nhà), chiếu xuống sàn."""

    def __init__(self, media: MediaLink, robot: RobotLink, shared: Shared, hz: float, step: int = 0):
        super().__init__(name="post-worker", daemon=True)
        self.media, self.robot, self.shared, self.hz, self.step = media, robot, shared, max(hz, 0.5), step

    def run(self):
        period = 1.0 / self.hz
        while not self.shared.stop:
            began = time.perf_counter()
            try:
                header, buf = self.media.frame()
            except (OSError, ValueError) as e:  # noqa: PERF203
                self.shared.log.append((time.time(), "frame", f"lỗi: {e}"))
                time.sleep(period)
                continue
            frame_ms = (time.perf_counter() - began) * 1e3
            state, _ = self.robot.state_now()  # trạng thái mới nhất lúc khung tới
            if state is None:
                time.sleep(period)
                continue
            w, h = int(header["width"]), int(header["height"])
            turn = turn_from_rotate(header.get("rotate", 0))
            with self.shared.lock:
                if self.shared.hfov is not None and self.shared.frame_size != (w, h):
                    self.shared.intrinsics = Intrinsics.from_hfov(w, h, self.shared.hfov, turn=turn)  # duck-sim: 640 × 360
                self.shared.frame_size = (w, h)
                if self.shared.intrinsics.turn != turn:
                    k = self.shared.intrinsics
                    self.shared.intrinsics = Intrinsics(k.fx, k.fy, k.cx, k.cy, k.dist, turn)
                intr = self.shared.intrinsics
            t0 = time.perf_counter()
            step = self.step or max(1, max(w, h) // 320)  # lưới 320 ô theo cạnh dài như mô phỏng: 1920 → 6, 640 → 2
            feet_y, seen_y = detect_posts_uyvy(buf, w, h, "yellow", step, turn=turn)
            feet_b, seen_b = detect_posts_uyvy(buf, w, h, "blue", step, turn=turn)
            post_ms = (time.perf_counter() - t0) * 1e3
            cam_pos, cam_quat, imu_quat, odom_pos, _, _ = _pose_of(state)
            plane = floor_z(odom_pos[2], TRUNK_HEIGHT)
            t1 = time.perf_counter()
            world = []
            for feet, seen in ((feet_y, seen_y), (feet_b, seen_b)):
                pts = np.zeros((2, 2), dtype=np.float64)
                ok = np.zeros(2, dtype=bool)
                for i in range(2):
                    if not seen[i]:
                        continue
                    at = project(intr.ray(feet[i, 0], feet[i, 1]), cam_pos, cam_quat, imu_quat, odom_pos, plane)
                    if at is not None:
                        pts[i] = at
                        ok[i] = True
                world.append((pts, ok))
            proj_ms = (time.perf_counter() - t1) * 1e3
            with self.shared.lock:
                self.shared.post_seq += 1
                self.shared.posts = (world[0][0], world[0][1], world[1][0], world[1][1])
                self.shared.post_ms = post_ms
                self.shared.post_proj_ms = proj_ms
                self.shared.frame_ms = frame_ms
            time.sleep(max(0.0, period - (time.perf_counter() - began)))


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="python -m microduck_course.intent.client")
    p.add_argument("--npz", required=True)
    p.add_argument("--field-x", type=float, required=True)
    p.add_argument("--robot-sock", default=ROBOT_SOCK)
    p.add_argument("--media-sock", default=MEDIA_SOCK)
    p.add_argument("--hfov", type=float, default=62.0)
    p.add_argument("--post-hz", type=float, default=10.0)
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument("--log", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    net = Policy(args.npz)
    brain = Brain(net, RuntimeCfg.for_policy(net, args.field_x))  # 5 hành động: luật sút bản 3e

    robot = RobotLink(args.robot_sock).subscribe(hz=50)
    try:
        media = MediaLink(args.media_sock)
        media.subscribe_ball()
    except OSError as e:  # mediad chưa chạy (duck-sim không camera) hoặc đang khởi động lại: chạy không có mắt
        print(f"[intent] không nối được mediad ({e}): không thấy bóng, không thấy cột", flush=True)
        media = None

    # Nội tại: của mediad nếu công bố, nếu không thì danh nghĩa theo góc nhìn ngang.
    published = media.intrinsics() if media is not None else None
    if published:
        intr = Intrinsics(published["fx"], published["fy"], published["cx"], published["cy"], published.get("distortion", ()))
        why = "mediad (media.video)"
    else:
        intr = Intrinsics.from_hfov(1920, 1080, args.hfov)
        why = f"danh nghĩa từ --hfov {args.hfov}°"
    print(f"[intent] nội tại: {why} — {intr}", flush=True)

    shared = Shared(intr, None if published else args.hfov)
    shared.log.append((time.time(), "intrinsics", {"nguồn": why, "fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy}))
    if media is not None:
        PostWorker(media, robot, shared, args.post_hz).start()

    log_file = open(args.log, "w", encoding="utf-8") if args.log else None
    begun = time.monotonic()
    snapshots = []  # (t, state) gần đây, để gắn bóng với trạng thái lúc nó tới
    last_ball_seq = 0
    ball_samples = []  # (px thẳng đứng, tia) cho fit_from_ball
    pending_ball = None  # (params, state lúc tới)
    last_post_seq = 0
    prev_odom = None
    prev_t = None
    count = 0
    sent_twist = sent_head = None  # lệnh vừa gửi, thời điểm gửi: chỉ gửi lại khi đổi hoặc sau KEEPALIVE_S
    sent_twist_t = sent_head_t = 0.0
    last_seq = -1
    fitted = bool(published)  # nội tại của mediad (có méo ống kính) tốt hơn bản tự khớp không méo
    stop = False

    try:
        while not stop:
            got = robot.wait_state(timeout=0.5, seen=last_seq)
            if got is None:
                if args.seconds and time.monotonic() - began >= args.seconds:
                    break
                continue
            state, seq = got
            # robot.state lỡ mất khi client chậm: não vẫn đi đủ nhịp 50 Hz (tới nhịp think kế tiếp), cú sút không bị mất.
            for _ in range(0 if last_seq < 0 else seq - last_seq - 1):
                if count % THINK_EVERY == 0:
                    break
                missed = brain.tick(_tilt_deg(state), DT_TICK)
                if missed.kick is not None:
                    robot.do(missed.kick)
                count += 1
            last_seq = seq
            now = time.monotonic()
            snapshots.append((now, state))
            if len(snapshots) > 200:
                snapshots = snapshots[-200:]

            # Bóng mới từ lần think trước: lấy cái mới nhất có seen, và trạng thái lúc nó tới.
            for bseq, at, params in media.ball_since(last_ball_seq) if media is not None else ():
                last_ball_seq = bseq
                if not params.get("seen") or params.get("ray") is None:
                    continue
                st = snapshots[0][1]
                for t, s in snapshots:
                    if t <= at:
                        st = s
                pending_ball = (params, st)
                px, ray = params.get("px"), params.get("ray")
                if px is not None and ray is not None and not fitted:
                    ball_samples.append((tuple(px), tuple(ray)))

            if count % THINK_EVERY == 0:
                t0 = time.perf_counter()
                cam_pos, cam_quat, imu_quat, odom_pos, odom_xy, yaw = _pose_of(state)
                odom = (float(odom_pos[0]), float(odom_pos[1]), yaw)
                if prev_odom is None:
                    vel = np.zeros(3)
                else:
                    dt = max(now - prev_t, 1e-3)
                    d = np.array((odom[0] - prev_odom[0], odom[1] - prev_odom[1]))
                    c, s = math.cos(yaw), math.sin(yaw)
                    vel = np.array(
                        ((c * d[0] + s * d[1]) / dt, (-s * d[0] + c * d[1]) / dt, _wrap(yaw - prev_odom[2]) / dt)
                    )
                prev_odom, prev_t = odom, now

                # Bóng: chiếu bằng trạng thái lúc nó tới, rồi đưa về khung thân hiện tại.
                ball_b, ball_seen = np.zeros(2), False
                proj_ms = 0.0
                if pending_ball is not None:
                    params, at_state = pending_ball
                    cp, cq, iq, op, _, _ = _pose_of(at_state)
                    plane = floor_z(op[2], TRUNK_HEIGHT) + BALL_R
                    t1 = time.perf_counter()
                    at = project(params["ray"], cp, cq, iq, op, plane)
                    proj_ms = (time.perf_counter() - t1) * 1e3
                    if at is not None:
                        ball_b, ball_seen = to_body(at, odom_xy, yaw), True
                pending_ball = None

                # Cột: phát hiện mới nhất chưa dùng, đưa về khung thân hiện tại.
                posts_b, posts_seen = np.zeros((4, 2)), np.zeros(4, dtype=bool)
                with shared.lock:
                    have = shared.posts is not None and shared.post_seq != last_post_seq
                    if have:
                        last_post_seq = shared.post_seq
                        py, sy, pb, sb = shared.posts
                        post_ms, post_proj_ms, frame_ms = shared.post_ms, shared.post_proj_ms, shared.frame_ms
                    else:
                        post_ms = post_proj_ms = frame_ms = 0.0
                if have:
                    posts_b[0:2], posts_seen[0:2] = to_body(py, odom_xy, yaw), sy
                    posts_b[2:4], posts_seen[2:4] = to_body(pb, odom_xy, yaw), sb

                t2 = time.perf_counter()
                action = brain.think(odom, vel, ball_b, ball_seen, posts_b, posts_seen, 0.1)
                think_ms = (time.perf_counter() - t2) * 1e3
                intent = brain.tick(_tilt_deg(state), DT_TICK)

                # Tinh chỉnh nội tại khi đủ mẫu bóng.
                if not fitted and len(ball_samples) >= FIT_SAMPLES:
                    with shared.lock:
                        w, h = shared.frame_size
                        turn = shared.intrinsics.turn
                    got_intr = Intrinsics.fit_from_ball(ball_samples, turn, w, h)
                    with shared.lock:
                        shared.intrinsics = got_intr
                        shared.hfov = None  # bản đã khớp không bị dựng lại theo --hfov
                    fitted = True
                    print(f"[intent] nội tại tinh chỉnh từ {len(ball_samples)} lần thấy bóng — {got_intr}", flush=True)
                    shared.log.append((time.time(), "intrinsics", {"nguồn": "fit_from_ball", "mẫu": len(ball_samples),
                                                                    "fx": got_intr.fx, "fy": got_intr.fy,
                                                                    "cx": got_intr.cx, "cy": got_intr.cy}))

                if log_file is not None:
                    log_file.write(
                        json.dumps(
                            {
                                "t": time.time(),
                                "odom": [float(v) for v in odom],
                                "vel": [float(v) for v in vel],
                                "ball_b": [float(v) for v in ball_b],
                                "ball_seen": bool(ball_seen),
                                "posts_b": [[float(x), float(y)] for x, y in posts_b],
                                "posts_seen": [bool(v) for v in posts_seen],
                                "action": [float(v) for v in action],
                                "intent": {"twist": list(intent.twist), "head": list(intent.head), "kick": intent.kick},
                                "mode": int(intent.mode),
                                "ms": {
                                    "projection": round(proj_ms, 3),
                                    "post_detection": round(post_ms, 3),
                                    "post_projection": round(post_proj_ms, 3),
                                    "think": round(think_ms, 3),
                                    "frame_fetch": round(frame_ms, 3),
                                    "total": round((time.perf_counter() - t0) * 1e3, 3),
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    log_file.flush()
            else:
                intent = brain.tick(_tilt_deg(state), DT_TICK)

            # Gửi khi lệnh đổi, và nhắc lại mỗi KEEPALIVE_S (robotd bỏ lệnh sau 500 ms): đỡ 50 lần ghi socket mỗi giây trên A55.
            if intent.twist != sent_twist or now - sent_twist_t >= KEEPALIVE_S:
                robot.move(*intent.twist)
                sent_twist, sent_twist_t = intent.twist, now
            if sent_head is None or max(abs(a - b) for a, b in zip(intent.head, sent_head)) > HEAD_STEP or now - sent_head_t >= KEEPALIVE_S:
                robot.head(*intent.head, alpha=1.0)
                sent_head, sent_head_t = intent.head, now
            if intent.kick is not None:
                robot.do(intent.kick)
            count += 1
            if args.seconds and time.monotonic() - begun >= args.seconds:
                stop = True
    except KeyboardInterrupt:
        pass
    finally:
        shared.stop = True
        try:
            robot.move(0.0, 0.0, 0.0)
            robot.head(0.0, 0.0, 0.0, 0.0, alpha=1.0)
        except Exception as e:  # noqa: BLE001
            print(f"[intent] không gửi được lệnh dừng: {e}", file=sys.stderr)
        if log_file is not None:
            for t, what, body in shared.log:
                log_file.write(json.dumps({"t": t, "sự_kiện": what, "nội_dung": body}, ensure_ascii=False) + "\n")
            log_file.close()
        robot.close()
        if media is not None:
            media.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
