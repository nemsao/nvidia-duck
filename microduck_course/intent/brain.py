"""Não của robot thật: bản sao của não trong mô phỏng, chỉ dùng numpy (không cần Isaac Lab, không cần torch).

Một vịt, một môi trường; giữ đúng trạng thái và đúng công thức của mô phỏng để hai bản đọc song song:
  - perception.py: Estimator (trí nhớ bóng và sân trong khung odometry), BALL_R, MEMORY_S;
  - real_env_cfg.py: perceive.__call__ (khối quan sát bóng 6-D và khung thành 6-D), kick_view, gaze_view,
    shot_view, head_state, skill_state, GOAL_MEMORY_S và thứ tự 24 chiều của ObservationsCfg.PolicyCfg
    (bóng 6, khung 6, odom 3, đầu 2, kỹ năng 3, hành động trước 4; não bản 3 có 5 hành động, 25 chiều);
  - pollen_runtime.py: PollenRuntimeAction.process_actions / _update_skills / _update_gaze, PollenRuntimeActionCfg;
  - soccer_rl.py: HighLevelVelocityAction (WALK, DOWN, KICK), HighLevelVelocityActionCfg.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WALK, DOWN, KICK, PREP, READY = 0, 1, 2, 3, 4  # soccer_rl.HighLevelVelocityAction + pollen_runtime.PollenRuntimeAction
F32 = np.float32  # đồng hồ và tuổi ký ức cộng dồn bằng float32 như tensor của mô phỏng: ngưỡng (3 s, 0,6 s, ...) mới khớp từng nhịp


class Policy:
    """Chính sách chiến thuật xuất ra npz: chuẩn hoá quan sát rồi chạy các lớp Linear + ELU (bố cục torch Linear)."""

    def __init__(self, path: str):
        d = np.load(path)
        self.obs_mean = np.asarray(d["obs_mean"], dtype=np.float32)  # (24,)
        self.obs_std = np.asarray(d["obs_std"], dtype=np.float32)  # (24,)
        self.eps = float(np.asarray(d["eps"]).reshape(-1)[0])  # scalar
        # L = số khoá W (W0, b0, ..., W{L-1}, b{L-1}); W là (out, in) như torch.nn.Linear.
        self.layers = []
        while f"W{len(self.layers)}" in d.files:
            i = len(self.layers)
            self.layers.append((np.asarray(d[f"W{i}"], dtype=np.float32), np.asarray(d[f"b{i}"], dtype=np.float32)))

    def __call__(self, obs) -> np.ndarray:
        x = (np.asarray(obs, dtype=np.float32) - self.obs_mean) / (self.obs_std + self.eps)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(x))  # ELU sau mọi lớp trừ lớp cuối
        return np.asarray(x, dtype=np.float32)


@dataclass
class RuntimeCfg:
    """Mọi thông số của não, mặc định bằng PollenRuntimeActionCfg / HighLevelVelocityActionCfg của mô phỏng.

    field_x (nửa chiều dài sân, m) không có mặc định: bắt buộc truyền vào như Estimator(field_x=FIELD_X) của mô phỏng.
    """

    field_x: float  # nửa chiều dài sân (m), bắt buộc
    command_scale: tuple = (0.4, 0.3, 1.0)  # dải lệnh velstand được train
    kick_spot: tuple = (0.15, 0.05)  # kick_x_m, kick_y_m
    kick_tol: tuple = (0.04, 0.025)  # tol_x_m, tol_y_m
    kick_heading_deg: float = 15.0
    prep_s: float = 0.6  # settle 300 ms + ready 600 ms của soccer.rs, gộp lại
    kick_s: float = 0.5  # thời lượng cú sút
    kick_cooldown_s: float = 2.5
    fall_tilt_deg: float = 70.0
    up_tilt_deg: float = 20.0
    up_hold_s: float = 0.3
    camera_height: float = 0.24  # m
    neutral_down: float = 0.17  # rad camera chúc xuống khi lệnh đầu = 0
    max_head_pitch: float = 1.1  # dải lệnh đầu velstand được train
    max_head_yaw: float = 1.4
    head_rate: float = 2.0  # rad/s
    sweep_yaw: float = 1.0
    sweep_pitch: float = 0.3
    sweep_period_s: float = 4.0
    ball_r: float = 0.035  # BALL_R
    memory_s: float = 3.0  # MEMORY_S: quên bóng sau 3 s không thấy
    goal_memory_s: float = 20.0  # GOAL_MEMORY_S: quá lâu không thấy cột thì coi như không biết
    goal_look_height: float = 0.12  # gaze_view: độ cao nhìn vào khung thành
    # Não bản 3 (bài RealV3e): não tự xin sút, runtime sút kiểu soccer.rs. Mặc định tắt như PollenRuntimeActionCfg.
    kick_action: bool = False  # hành động thứ 5 > 0 là não xin sút (thay điều kiện kick_heading_deg)
    shot_half_width: float = 0.25  # m: đường bóng dự đoán phải cắt vạch khung trong ±0,25 m
    kick_bias_deg: tuple = (12.2, -1.4)  # hướng bóng so với thân: chân trái, chân phải
    kick_memory_s: float = 0.35  # kick_action: bóng phải được thấy trong ngần này giây
    prep_look: bool = False  # đứng chờ sút thì cúi đầu nhìn bóng
    kick_confirm_s: float = 0.0  # > 0: cuối lúc đứng nhìn bóng phải thấy bóng trong ngần này giây
    ready_s: float = 0.0  # > 0: sau prep_s, đầu về giữa ngần này giây rồi mới sút (ready_ms của soccer.rs)
    still_m: float = 0.0  # > 0: lúc đứng nhìn bóng, hai lần thấy cách nhau >= still_window_s phải lệch <= still_m
    still_window_s: float = 0.2
    prep_max_s: float = 0.0  # > 0: đứng nhìn bóng từ prep_s tới tối đa ngần này giây, chờ bóng nằm yên trong điểm sút
    kick_bias_slope: tuple = (0.0, 0.0)  # độ / cm bóng lệch ra ngoài so với kick_spot y: chân trái, chân phải

    @classmethod
    def v3e(cls, field_x: float) -> "RuntimeCfg":
        """Thông số runtime của bài RealV3e (real_env_cfg.MicroDuckSoccerRealV3eEnvCfg và các bài cha V3d, V3c, V3)."""
        return cls(field_x=field_x, kick_action=True, kick_spot=(0.09, 0.042), kick_tol=(0.025, 0.015), kick_memory_s=1.5,
                   prep_look=True, kick_confirm_s=0.35, prep_s=0.5, ready_s=0.6, still_m=0.015, still_window_s=0.2)

    @classmethod
    def v3f(cls, field_x: float) -> "RuntimeCfg":
        """Bài RealV3f: như v3e, đứng nhìn bóng 0,3–1,5 s chờ bóng nằm yên đúng điểm sút, hướng bóng theo độ lệch ngang."""
        cfg = cls.v3e(field_x)
        cfg.prep_s, cfg.prep_max_s = 0.3, 1.5
        cfg.kick_tol, cfg.kick_bias_slope = (0.025, 0.02), (7.0, -5.5)
        return cfg

    @classmethod
    def for_policy(cls, policy: "Policy", field_x: float) -> "RuntimeCfg":
        """Não 5 hành động là bản 3f (bản 3e dùng RuntimeCfg.v3e), 4 hành động là bản 1 / 2."""
        return cls.v3f(field_x) if policy.layers[-1][0].shape[0] == 5 else cls(field_x=field_x)


@dataclass
class Intent:
    """Lệnh cho robotd ở nhịp 50 Hz: vận tốc, đầu, sút (chỉ ở nhịp bắt đầu sút), chế độ."""

    twist: tuple[3]
    head: tuple[4]
    kick: str | None
    mode: int


class Brain:
    """Não của MỘT vịt: Estimator + PollenRuntimeAction + hành động trước + quan sát cuối, viết bằng numpy."""

    def __init__(self, policy: Policy, cfg: RuntimeCfg):
        self.policy, self.cfg = policy, cfg
        self.odom = np.zeros(3, dtype=np.float64)  # x, y, yaw
        self.ball = np.zeros(2, dtype=np.float64)
        self.ball_vel = np.zeros(2, dtype=np.float64)
        self.ball_age = F32(1e3)
        self.goal = np.zeros(2, dtype=np.float64)
        self.axis = np.zeros(2, dtype=np.float64)
        self.axis[0] = 1.0  # Estimator.__init__
        self.goal_age = F32(1e3)
        self.ball_seen = False
        self.mode, self.mode_time, self.up_time, self.clock = WALK, F32(0), F32(0), F32(0)
        self.kick_ready_at, self.kick_foot = F32(0), 0
        self.head_cmd = np.zeros(4, dtype=np.float64)  # neck_pitch, head_pitch, head_yaw, head_roll
        self.target = np.zeros(3, dtype=np.float64)
        self.gaze_goal = False
        self.kick_want = False
        self.settle_ref = np.zeros(2, dtype=np.float64)  # bóng (khung odom) ở lần thấy đầu tiên lúc đứng nhìn bóng
        self.settle_t = F32(-1)  # mode_time lúc đó, < 0 = chưa thấy
        self.last_action = np.zeros(5 if cfg.kick_action else 4, dtype=np.float64)
        self.obs = np.zeros(20 + len(self.last_action), dtype=np.float32)
        self.reset()

    # --- Estimator (perception.py) ---

    def reset(self):
        """Như Estimator.reset + PollenRuntimeAction.reset + HighLevelVelocityAction.reset. Vị trí bóng, khung thành và
        axis không bị xoá (Estimator.reset không đụng tới chúng). Không có sai số odometry ngẫu nhiên: odometry của
        robot thật tự có sai số của nó."""
        self.odom[:] = 0.0
        self.ball_vel[:] = 0.0
        self.ball_age = F32(1e3)
        self.goal_age = F32(1e3)
        self.ball_seen = False
        self.mode, self.mode_time, self.up_time, self.clock = WALK, F32(0), F32(0), F32(0)
        self.kick_ready_at, self.kick_foot = F32(0), 0
        self.head_cmd[:] = 0.0
        self.target[:] = 0.0
        self.gaze_goal = False
        self.kick_want = False
        self.settle_t = F32(-1)
        self.last_action[:] = 0.0

    def to_odom(self, rel_b):
        """Khung thân → khung odometry."""
        c, s = math.cos(self.odom[2]), math.sin(self.odom[2])
        return self.odom[:2] + np.stack((c * rel_b[..., 0] - s * rel_b[..., 1], s * rel_b[..., 0] + c * rel_b[..., 1]), -1)

    def to_body(self, p_odom):
        """Khung odometry → khung thân."""
        c, s = math.cos(self.odom[2]), math.sin(self.odom[2])
        d = np.asarray(p_odom, dtype=np.float64) - self.odom[:2]
        return np.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)

    def see_ball(self, rel_b, seen: bool, dt: float):
        """rel_b: bóng trong khung thân (từ camera). Cập nhật vị trí, vận tốc (khi thấy hai khung liền nhau)."""
        p = self.to_odom(np.asarray(rel_b, dtype=np.float64))
        both = bool(seen) and (self.ball_age <= F32(1.5 * dt))
        vel = 0.5 * self.ball_vel + 0.5 * (p - self.ball) / dt if both else np.zeros(2)
        self.ball_vel = vel if seen else self.ball_vel * 0.9
        self.ball = p if seen else self.ball
        self.ball_age = F32(0) if seen else self.ball_age

    def see_goal(self, posts_b, seen, attack: bool):
        """posts_b (2, 2): hai chân cột của một khung thành trong khung thân, thấy cả hai thì cập nhật tư thế sân."""
        both = bool(np.all(seen))
        p = self.to_odom(np.asarray(posts_b, dtype=np.float64))  # (2, 2)
        mid = p.mean(0)
        line = p[1] - p[0]
        normal = np.stack((-line[1], line[0]), -1)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-6)
        away = float(np.sign(((mid - self.odom[:2]) * normal).sum()))  # pháp tuyến hướng ra xa vịt
        normal = normal * (away if away != 0 else 1.0)
        axis = normal if attack else -normal
        goal = mid if attack else mid + 2 * self.cfg.field_x * axis
        if both:
            self.goal, self.axis, self.goal_age = goal, axis, F32(0)

    # --- perceive.__call__ (real_env_cfg.py) ---

    def _observe(self, vel, posts_seen) -> np.ndarray:
        c = self.cfg
        cy, sy = math.cos(self.odom[2]), math.sin(self.odom[2])
        known = self.ball_age < F32(c.memory_s)
        ball_vel_b = np.array((cy * self.ball_vel[0] + sy * self.ball_vel[1], -sy * self.ball_vel[0] + cy * self.ball_vel[1]))
        ball_obs = np.concatenate(
            (
                self.to_body(self.ball) if known else np.zeros(2),
                ball_vel_b if known else np.zeros(2),
                (float(self.ball_seen),),
                (min(float(self.ball_age / F32(c.memory_s)), 1.0),),
            )
        )
        g_known = self.goal_age < F32(c.goal_memory_s)
        axis_b = np.array((cy * self.axis[0] + sy * self.axis[1], -sy * self.axis[0] + cy * self.axis[1]))
        goal_now = bool(np.all(posts_seen[0:2]) or np.all(posts_seen[2:4]))
        goal_obs = np.concatenate(
            (
                self.to_body(self.goal) if g_known else np.zeros(2),
                axis_b if g_known else np.zeros(2),
                (float(goal_now),),
                (min(float(self.goal_age / F32(c.goal_memory_s)), 1.0),),
            )
        )
        head = self.head_cmd[1:3] / np.array((c.max_head_pitch, c.max_head_yaw))  # head_state
        busy = float(self.mode in (PREP, READY, KICK))  # skill_state
        rest = min(max(float((self.kick_ready_at - self.clock) / F32(c.kick_s + c.kick_cooldown_s)), 0.0), 1.0)
        skill = np.array((busy, rest, float(self.mode == DOWN)))
        self.obs = np.concatenate(
            (ball_obs, goal_obs, np.asarray(vel, dtype=np.float64), head, skill, self.last_action)
        ).astype(np.float32)
        return self.obs

    # --- nhịp 10 Hz: cuối bước môi trường rồi process_actions ---

    def think(self, odom, vel, ball_b, ball_seen, posts_b, posts_seen, dt: float = 0.1) -> np.ndarray:
        """odom = (x, y, yaw) do robot đưa vào (không tích phân vận tốc); vel = (vx, vy, wz) đo được; ball_b (2,) và
        posts_b (4, 2) trong khung thân; posts_seen (4,) bool. Trả hành động (4,) hoặc (5,) float32."""
        self.ball_age = self.ball_age + F32(dt)  # Estimator.step_odometry
        self.goal_age = self.goal_age + F32(dt)
        self.odom[:] = np.asarray(odom, dtype=np.float64)
        self.ball_seen = bool(ball_seen)
        self.see_ball(ball_b, self.ball_seen, dt)
        posts_b = np.asarray(posts_b, dtype=np.float64)
        posts_seen = np.asarray(posts_seen, dtype=bool)
        self.see_goal(posts_b[0:2], posts_seen[0:2], attack=True)
        self.see_goal(posts_b[2:4], posts_seen[2:4], attack=False)
        obs = self._observe(vel, posts_seen)
        action = self.policy(obs)
        self.last_action = np.asarray(action, dtype=np.float64)  # thô, không cắt
        self.target = np.clip(self.last_action[:3], -1.0, 1.0) * np.array(self.cfg.command_scale)  # process_actions
        self.gaze_goal = bool(self.last_action[3] > 0.0)
        if self.cfg.kick_action:
            self.kick_want = bool(self.last_action[4] > 0.0)
        return action

    # --- kick_view / gaze_view (real_env_cfg.py) ---

    def kick_view(self, heading_deg: float):
        rel = self.to_body(self.ball)
        to_goal = self.to_body(self.goal) - rel
        facing = (self.goal_age < F32(self.cfg.goal_memory_s)) and (
            abs(math.atan2(to_goal[1], to_goal[0])) <= math.radians(heading_deg)
        )
        if heading_deg >= 180.0:  # không đòi hướng khung (chế độ đá bóng gốc của Pollen): sút cả khi chưa biết khung ở đâu
            facing = True
        return rel, self.ball_age < F32(0.35), facing

    def shot_view(self):
        """Nếu sút ngay, đường bóng (hướng thân cộng độ lệch của chân sẽ dùng) có cắt vạch khung tấn công trong
        ±shot_half_width không. Trả bóng trong khung thân, thấy trong kick_memory_s, vào khung."""
        c = self.cfg
        rel, goal = self.to_body(self.ball), self.to_body(self.goal)
        cy, sy = math.cos(self.odom[2]), math.sin(self.odom[2])
        axis = np.array((cy * self.axis[0] + sy * self.axis[1], -sy * self.axis[0] + cy * self.axis[1]))
        out_cm = (abs(rel[1]) - c.kick_spot[1]) * 100.0
        bias = math.radians(c.kick_bias_deg[0]) + math.radians(c.kick_bias_slope[0]) * out_cm if rel[1] >= 0 else (
            math.radians(c.kick_bias_deg[1]) + math.radians(c.kick_bias_slope[1]) * out_cm)
        d = np.array((math.cos(bias), math.sin(bias)))
        along = float((d * axis).sum())
        t = float(((goal - rel) * axis).sum()) / max(along, 1e-3)
        miss = rel + t * d - goal
        lateral = -miss[0] * axis[1] + miss[1] * axis[0]
        on = (self.goal_age < F32(c.goal_memory_s)) and along > 0.2 and t > 0 and abs(lateral) <= c.shot_half_width
        return rel, self.ball_age < F32(c.kick_memory_s), on

    def gaze_view(self, goal_mode: bool):
        ball, ball_known = self.to_body(self.ball), self.ball_age < F32(self.cfg.memory_s)
        goal, goal_known = self.to_body(self.goal), self.goal_age < F32(self.cfg.goal_memory_s)
        target = goal if goal_mode else ball
        known = goal_known if goal_mode else ball_known
        height = self.cfg.goal_look_height if goal_mode else self.cfg.ball_r
        return target, known, height

    # --- _update_skills / _update_gaze (pollen_runtime.py) ---

    def _update_gaze(self, dt: float):
        """Đầu nhìn vào vật (bóng hoặc khung thành theo ước lượng); chưa biết vật ở đâu thì quét ngang."""
        c = self.cfg
        goal_mode = self.gaze_goal and not (c.prep_look and self.mode == PREP)  # đứng chờ sút: nhìn bóng để xác nhận
        target, known, height = self.gaze_view(goal_mode)
        dist = max(float(np.linalg.norm(target)), 0.05)
        yaw = math.atan2(target[1], target[0])
        down = math.atan2(c.camera_height - height, dist)
        sweep = c.sweep_yaw * math.sin(2 * math.pi * float(self.clock) / c.sweep_period_s)
        want_yaw = min(max(yaw if known else sweep, -c.max_head_yaw), c.max_head_yaw)
        want_pitch = min(max(down - c.neutral_down if known else c.sweep_pitch, -0.4), c.max_head_pitch)
        step = c.head_rate * dt
        self.head_cmd[1] += min(max(want_pitch - self.head_cmd[1], -step), step)
        self.head_cmd[2] += min(max(want_yaw - self.head_cmd[2], -step), step)

    def tick(self, tilt_deg: float, dt: float = 0.02) -> Intent:
        """_update_skills ở nhịp 50 Hz, không có hàng đợi trễ lệnh và không có EMA (robotd trên robot làm hai việc đó)."""
        c = self.cfg
        self.clock = self.clock + F32(dt)
        self.mode_time = self.mode_time + F32(dt)

        fell = (self.mode != DOWN) and (tilt_deg > c.fall_tilt_deg)
        if fell:
            self.mode, self.mode_time = DOWN, F32(0)
        down = self.mode == DOWN
        self.up_time = self.up_time + F32(dt) if (down and tilt_deg < c.up_tilt_deg) else F32(0)
        stood = down and (self.up_time >= F32(c.up_hold_s))
        if stood:
            self.mode, self.mode_time = WALK, F32(0)

        kicked = (self.mode == KICK) and (self.mode_time >= F32(c.kick_s))
        if kicked:
            self.mode, self.mode_time = WALK, F32(0)

        if c.kick_action:  # não xin sút; chỉ sút khi đường bóng dự đoán vào khung
            rel, fresh, facing = self.shot_view()
            facing = facing and self.kick_want
        else:
            rel, fresh, facing = self.kick_view(c.kick_heading_deg)
        spot = np.array(c.kick_spot)
        tol = np.array(c.kick_tol)
        err = np.abs(np.array((rel[0] - spot[0], abs(rel[1]) - spot[1])))
        in_spot = bool(np.all(err <= tol))
        loose = bool(np.all(err <= 2 * tol))
        start = (self.mode == WALK) and (self.clock >= self.kick_ready_at) and in_spot and fresh and facing
        if start:
            self.kick_foot = 1 if rel[1] < 0 else 0  # bóng bên phải → chân phải
            self.mode, self.mode_time = PREP, F32(0)
            self.settle_t = F32(-1)
        prep = self.mode == PREP
        sighted = prep and self.ball_age < F32(1e-6) and self.settle_t < 0  # lần thấy đầu tiên lúc đứng nhìn
        if c.prep_max_s > 0 and prep and self.ball_age < F32(1e-6):  # lệch quá still_m so với mốc: bóng còn lăn, lấy mốc mới
            sighted = sighted or float(np.linalg.norm(self.ball - self.settle_ref)) > c.still_m
        if sighted:
            self.settle_ref, self.settle_t = self.ball.copy(), self.mode_time
        ok = loose
        if c.kick_confirm_s > 0:  # phải vừa thấy bóng
            ok = ok and self.ball_age < F32(c.kick_confirm_s)
        if c.still_m > 0:  # và bóng đứng yên
            waited = self.mode_time - self.ball_age - self.settle_t
            moved = float(np.linalg.norm(self.ball - self.settle_ref))
            ok = ok and self.settle_t >= 0 and waited >= F32(c.still_window_s) and moved <= c.still_m
        if c.prep_max_s > 0:  # đứng nhìn tới khi bóng nằm yên đúng điểm sút; bóng ra khỏi vùng hoặc quá prep_max_s thì thôi
            go = prep and self.mode_time >= F32(c.prep_s) and ok and in_spot
            ready = go or (prep and (self.mode_time >= F32(c.prep_max_s) or not loose))
        else:
            ready = prep and self.mode_time >= F32(c.prep_s)
            go = ready and ok
        if ready:
            self.mode, self.mode_time = ((READY if c.ready_s > 0 else KICK) if go else WALK), F32(0)
        fire = go
        if c.ready_s > 0:  # đầu về giữa ready_s rồi mới sút (mạng sút được train từ tư thế nhìn thẳng)
            fire = self.mode == READY and self.mode_time >= F32(c.ready_s)
            if fire:
                self.mode, self.mode_time = KICK, F32(0)
        if fire:
            self.kick_ready_at = self.clock + F32(c.kick_s) + F32(c.kick_cooldown_s)
        self._update_gaze(dt)

        walking = self.mode == WALK
        looking = c.prep_look and self.mode == PREP  # đứng nhìn bóng: giữ lệnh đầu, vận tốc 0
        twist = tuple(float(v) for v in self.target) if walking else (0.0, 0.0, 0.0)
        head = tuple(float(v) for v in self.head_cmd) if (walking or looking) else (0.0, 0.0, 0.0, 0.0)
        kick = ("kick_right" if self.kick_foot == 1 else "kick_left") if fire else None
        return Intent(twist=twist, head=head, kick=kick, mode=self.mode)
