"""Tầng chiến thuật chạy như trên MicroDuck thật (robotd của Pollen), kế hoạch GĐ1:
  - lệnh (vx, vy, wz) trong dải velstand được train, lọc EMA cmd_alpha = 0,2 ở 50 Hz, trễ 1-2 bước tầng dưới (20-40 ms);
  - đầu nhìn theo bóng, hoặc theo khung thành khi hành động thứ 4 > 0 (đầu quét tìm khi chưa biết vật ở đâu), bằng lệnh
    head_pitch / head_yaw cho velstand (neck_pitch gần như không bám lệnh, check_head.py);
  - luật sút như soccer.rs: bóng (ước lượng) trong điểm sút (0,15; ±0,05) m ± (0,04; 0,025) m và hướng bóng → khung lệch
    <= 15° thì đứng yên 0,6 s (đầu về giữa), sút 0,5 s bằng chân phía có bóng, nghỉ 2,5 s mới được sút tiếp; bóng lệch
    khỏi điểm sút quá 2 lần sai số trong lúc đứng chờ thì thôi.
Đọc env.perception (perception.py, khối quan sát "ball" của real_env_cfg) của bước trước, như robot đọc trạng thái mới nhất.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils import configclass

from . import soccer_rl
from .perception import BALL_R


class PollenRuntimeAction(soccer_rl.HighLevelVelocityAction):
    PREP, READY = 3, 4  # đứng chờ sút; đầu về giữa trước khi sút (ready_s > 0)

    cfg: PollenRuntimeActionCfg

    def __init__(self, cfg: PollenRuntimeActionCfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self._target = torch.zeros(n, 3, device=self.device)
        self._queue = torch.zeros(cfg.max_delay_steps + 1, n, 3, device=self.device)
        self._delay = torch.ones(n, dtype=torch.long, device=self.device)
        self._gaze_goal = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._kick_want = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._ball_k = torch.zeros(n, device=self.device)  # 1/s, lực cản lăn của lượt (ball_damping)
        self._ball_a = torch.zeros(n, device=self.device)  # m/s², lực cản lăn kiểu giảm tốc đều của lượt (ball_decel)
        self._settle_ref = torch.zeros(n, 2, device=self.device)  # bóng (khung odom) ở lần thấy đầu tiên lúc đứng nhìn bóng
        self._settle_t = torch.full((n,), -1.0, device=self.device)  # mode_time lúc đó, < 0 = chưa thấy
        self._all_ids = torch.arange(n, device=self.device)
        self.head_cmd = torch.zeros(n, 4, device=self.device)  # neck_pitch, head_pitch, head_yaw, head_roll (so với tư thế gốc)
        self._body_cmd = torch.zeros(n, 6, device=self.device)
        self.kicks_started = torch.zeros(n, device=self.device)
        # check_kicks.py bật track_prep: đếm lý do thôi sút (ra khỏi vùng, không vừa thấy, chưa thấy lần nào lúc nhìn, chưa đủ
        # still_window_s, bóng còn lăn, chưa đúng điểm sút, quá prep_max_s, tổng).
        self.track_prep = False
        self.prep_stats = torch.zeros(8, device=self.device)
        self.gaze_enabled = True  # check_falls.py: tắt để so số lần ngã khi đầu đứng yên
        self.camera_hook = None  # real_env_cfg.perceive gắn vào: đặt camera theo đầu ở nhịp tầng dưới, ngay trước bước vật lý
        self.perception = None  # mắt và trí nhớ của chính vịt này (real_env_cfg.perceive gắn vào); trận 1 vịt dùng env.perception
        head = torch.tensor([("neck" in j) or ("head" in j) for j in self._joint_term._joint_names], device=self.device)
        self._lowpass = torch.where(head, cfg.head_lowpass, cfg.legs_lowpass)
        self._prev_targets = torch.zeros(n, len(head), device=self.device)
        self._fresh = torch.ones(n, dtype=torch.bool, device=self.device)
        cfg.low_level_observations.head_pose_commands.func = lambda dummy_env: self.head_cmd
        cfg.low_level_observations.head_pose_commands.params = dict()
        cfg.low_level_observations.body_pose_commands.func = lambda dummy_env: self._body_cmd
        cfg.low_level_observations.body_pose_commands.params = dict()

    @property
    def action_dim(self) -> int:
        return 5 if self.cfg.kick_action else 4  # bài RealV3: hành động thứ 5 > 0 là não xin sút

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        self._target[:] = torch.clamp(actions[:, :3], -1.0, 1.0) * self._scale
        self._gaze_goal[:] = actions[:, 3] > 0.0
        if self.cfg.kick_action:
            self._kick_want[:] = actions[:, 4] > 0.0

    def _update_skills(self, dt: float):
        c = self.cfg
        n = self.num_envs
        self.clock += dt
        self.mode_time += dt
        # Lệnh tới robotd trễ vài bước rồi qua bộ lọc EMA.
        self._queue = torch.roll(self._queue, 1, 0)
        self._queue[0] = self._target
        delayed = self._queue[self._delay, torch.arange(n, device=self.device)]
        self._hl_command += c.cmd_alpha * (delayed - self._hl_command)

        tilt = torch.rad2deg(torch.acos((-self._robot.data.projected_gravity_b.torch[:, 2]).clamp(-1.0, 1.0)))
        fell = (self.mode != self.DOWN) & (tilt > c.fall_tilt_deg)
        self.fell |= fell
        self.mode = torch.where(fell, self.DOWN, self.mode)
        self.mode_time = torch.where(fell, 0.0, self.mode_time)
        down = self.mode == self.DOWN
        self.up_time = torch.where(down & (tilt < c.up_tilt_deg), self.up_time + dt, torch.zeros_like(self.up_time))
        stood = down & (self.up_time >= c.up_hold_s)
        self.mode = torch.where(stood, self.WALK, self.mode)
        self.mode_time = torch.where(stood, 0.0, self.mode_time)

        kicked = (self.mode == self.KICK) & (self.mode_time >= c.kick_s)
        self.mode = torch.where(kicked, self.WALK, self.mode)
        self.mode_time = torch.where(kicked, 0.0, self.mode_time)
        p = self.perception if self.perception is not None else getattr(self._env, "perception", None)
        if p is not None:
            if c.kick_action:  # não xin sút; runtime chỉ sút khi đường bóng dự đoán vào khung (trợ lý ngắm)
                rel, fresh, facing = p.shot_view(c.shot_half_width, *c.kick_bias_deg, c.kick_memory_s, *c.kick_bias_slope,
                                                 c.kick_spot[1])
            else:
                rel, fresh, facing = p.kick_view(c.kick_heading_deg)
            spot = torch.tensor(c.kick_spot, device=self.device)
            tol = torch.tensor(c.kick_tol, device=self.device)
            err = torch.stack((rel[:, 0] - spot[0], rel[:, 1].abs() - spot[1]), -1).abs()
            in_spot = (err <= tol).all(-1)
            loose = (err <= 2 * tol).all(-1)
            # Luật của soccer.rs đòi hướng bóng → khung lệch <= kick_heading_deg; bài RealV3 để não tự xin sút, runtime chỉ sút
            # khi bóng nằm đúng điểm sút, vừa thấy, và đường bóng (đã tính độ lệch của chân) vào khung.
            aim = (self._kick_want & facing) if c.kick_action else facing
            start = (self.mode == self.WALK) & (self.clock >= self.kick_ready_at) & in_spot & fresh & aim
            self.kick_foot = torch.where(start, (rel[:, 1] < 0).long(), self.kick_foot)  # bóng bên phải → chân phải
            self.mode = torch.where(start, self.PREP, self.mode)
            self.mode_time = torch.where(start, 0.0, self.mode_time)
            self._settle_t = torch.where(start, -1.0, self._settle_t)
            prep = self.mode == self.PREP
            sighted = prep & (p.est.ball_age < 1e-6) & (self._settle_t < 0)  # lần thấy đầu tiên lúc đứng nhìn
            if c.prep_max_s > 0:  # lần thấy lệch quá still_m so với mốc: bóng còn lăn, lấy lần này làm mốc mới
                drift = torch.linalg.norm(p.est.ball - self._settle_ref, dim=-1)
                sighted = sighted | (prep & (p.est.ball_age < 1e-6) & (drift > c.still_m))
            self._settle_ref = torch.where(sighted[:, None], p.est.ball, self._settle_ref)
            self._settle_t = torch.where(sighted, self.mode_time, self._settle_t)
            ok = loose
            if c.kick_confirm_s > 0:  # bài RealV3e: phải vừa thấy bóng (đầu cúi nhìn bóng), không thì thôi sút
                ok = ok & (p.est.ball_age < c.kick_confirm_s)
            if c.still_m > 0:  # và bóng đứng yên: lần thấy mốc và lần cuối cách nhau >= still_window_s, lệch <= still_m
                moved = torch.linalg.norm(p.est.ball - self._settle_ref, dim=-1)
                waited = self.mode_time - p.est.ball_age - self._settle_t
                ok = ok & (self._settle_t >= 0) & (waited >= c.still_window_s) & (moved <= c.still_m)
            if c.prep_max_s > 0:
                # Như settle của soccer.rs: đứng nhìn tới khi bóng nằm yên đúng điểm sút (ít nhất prep_s); bóng ra khỏi vùng gấp
                # đôi sai số hoặc quá prep_max_s thì thôi.
                go = prep & (self.mode_time >= c.prep_s) & ok & in_spot
                ready = go | (prep & ((self.mode_time >= c.prep_max_s) | ~loose))
            else:
                ready = prep & (self.mode_time >= c.prep_s)
                go = ready & ok
            if self.track_prep and c.still_m > 0:
                fail = ready & ~go
                for j, bad in enumerate((~loose, p.est.ball_age >= c.kick_confirm_s, self._settle_t < 0,
                                         (self._settle_t >= 0) & (waited < c.still_window_s), moved > c.still_m, ~in_spot,
                                         self.mode_time >= max(c.prep_max_s, c.prep_s), torch.ones_like(fail))):
                    self.prep_stats[j] += (fail & bad).sum()
            # ready_s > 0 (bài RealV3e, như soccer.rs): sau lúc đứng nhìn bóng, đầu về giữa ready_s rồi mới sút — mạng sút được
            # train từ tư thế đứng nhìn thẳng, bắt đầu khi đầu còn cúi thì bóng gần như không đi.
            self.mode = torch.where(go, self.READY if c.ready_s > 0 else self.KICK, torch.where(ready & ~go, self.WALK, self.mode))
            self.mode_time = torch.where(ready, 0.0, self.mode_time)
            fire = go
            if c.ready_s > 0:
                fire = (self.mode == self.READY) & (self.mode_time >= c.ready_s)
                self.mode = torch.where(fire, self.KICK, self.mode)
                self.mode_time = torch.where(fire, 0.0, self.mode_time)
            self.kick_ready_at = torch.where(fire, self.clock + c.kick_s + c.kick_cooldown_s, self.kick_ready_at)
            self.kick_started |= fire
            self.kicks_started += fire.float()
        self._update_gaze(p, dt)
        walking = self.mode == self.WALK
        self._command[:] = torch.where(walking[:, None], self._hl_command, torch.zeros_like(self._hl_command))

    def _update_gaze(self, p, dt: float):
        """Đầu nhìn vào vật (bóng hoặc khung thành theo ước lượng); chưa biết vật ở đâu thì quét ngang."""
        c = self.cfg
        n = self.num_envs
        if not self.gaze_enabled:
            self.head_cmd.zero_()
            return
        if p is None:
            target, known, height = torch.zeros(n, 2, device=self.device), torch.zeros(n, dtype=torch.bool, device=self.device), BALL_R
        else:
            goal_mode = self._gaze_goal & ~(c.prep_look & (self.mode == self.PREP))  # đứng chờ sút: nhìn bóng để xác nhận
            target, known, height = p.gaze_view(goal_mode)
        dist = target.norm(dim=-1).clamp_min(0.05)
        yaw = torch.atan2(target[:, 1], target[:, 0])
        down = torch.atan2(c.camera_height - height, dist)
        sweep = c.sweep_yaw * torch.sin(2 * math.pi * self.clock / c.sweep_period_s)
        want_yaw = torch.where(known, yaw, sweep).clamp(-c.max_head_yaw, c.max_head_yaw)
        want_pitch = torch.where(known, down - c.neutral_down, torch.full_like(down, c.sweep_pitch)).clamp(-0.4, c.max_head_pitch)
        step = c.head_rate * dt
        self.head_cmd[:, 1] += (want_pitch - self.head_cmd[:, 1]).clamp(-step, step)
        self.head_cmd[:, 2] += (want_yaw - self.head_cmd[:, 2]).clamp(-step, step)

    def apply_actions(self):
        super().apply_actions()
        if self._counter == 1:  # vừa chạy một nhịp tầng dưới
            if self.camera_hook is not None:
                self.camera_hook()
            if self._ball is not None and (self.cfg.ball_damping[1] > 0 or self.cfg.ball_decel[1] > 0):
                # Lực cản lăn của sân, mỗi lượt một giá trị: ball_damping (bài RealV3e) làm vận tốc giảm theo e^(-k t) — bóng chậm
                # cứ bò mãi; ball_decel (bài RealV3g) làm tốc độ giảm đều a m/s² như lực cản lăn thật (và rolling friction của
                # MuJoCo trong duck-sim): cú sút 1,35 m/s đi 1,35² / 2a m, bóng chậm dừng hẳn. Isaac Lab không cản thì 3,3 m.
                dt = self._env.physics_dt * self.cfg.low_level_decimation
                lin = self._ball.data.root_lin_vel_w.torch
                f = torch.exp(-self._ball_k * dt)
                if self.cfg.ball_decel[1] > 0:
                    speed = torch.linalg.norm(lin[:, :2], dim=-1).clamp_min(1e-6)
                    f = f * (1.0 - self._ball_a * dt / speed).clamp(0.0, 1.0)
                f = f.unsqueeze(-1)
                vel = torch.cat((lin * f, self._ball.data.root_ang_vel_w.torch * f), -1)
                vel[:, 2] = lin[:, 2]  # không cản theo phương đứng
                self._ball.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=self._all_ids)

    def _command_mask(self, dim: int) -> torch.Tensor:
        mask = super()._command_mask(dim)
        if self.cfg.prep_look:  # đứng chờ sút vẫn giữ lệnh đầu (ô 51–54) để cúi nhìn bóng
            idx = torch.arange(dim, device=self.device)
            mask = mask & ~((self.mode == self.PREP)[:, None] & (idx >= 51) & (idx < 55))
        return mask

    def _shape_targets(self):
        """Góc đặt khớp như robotd trên robot thật (control.rs), khi bật robotd_targets: góc gốc + hệ số × tác động (1,0
        khi lệnh vận tốc <= 0,05 — "standing tuning", cả lúc sút — còn lại walk_action_scale), rồi lọc thông thấp
        y = a·x + (1 − a)·y_trước ở 50 Hz (a = 0,5 cho đầu, 0,7 cho chân; nhịp đầu không lọc). Pollen train velstand với hệ
        số 1,0 và không lọc. Quan sát vẫn nhận tác động thô, như robotd."""
        if not self.cfg.robotd_targets:
            return
        jt = self._joint_term
        t = jt._processed_actions
        stand = self._command.norm(dim=-1, keepdim=True) <= 0.05
        scale = torch.where(stand, 1.0, self.cfg.walk_action_scale)
        t[:] = jt._offset + scale * (t - jt._offset)
        prev = torch.where(self._fresh[:, None], t, self._prev_targets)
        t[:] = self._lowpass * t + (1.0 - self._lowpass) * prev
        self._prev_targets[:] = t
        self._fresh[:] = False

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        k = self.num_envs if isinstance(ids, slice) else len(ids)
        self._queue[:, ids] = 0.0
        self._hl_command[ids] = 0.0
        self._target[ids] = 0.0
        self.head_cmd[ids] = 0.0
        self._delay[ids] = torch.randint(1, self.cfg.max_delay_steps + 1, (k,), device=self.device)
        self._fresh[ids] = True
        self._kick_want[ids] = False
        self._settle_t[ids] = -1.0
        lo, hi = self.cfg.ball_damping
        self._ball_k[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)
        lo, hi = self.cfg.ball_decel
        self._ball_a[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)


@configclass
class PollenRuntimeActionCfg(soccer_rl.HighLevelVelocityActionCfg):
    class_type: type = PollenRuntimeAction
    command_scale: tuple[float, float, float] = (0.4, 0.3, 1.0)  # dải lệnh velstand được train (pad của Pollen cũng vậy)
    getup: bool = True
    cmd_alpha: float = 0.2  # robotd.toml
    max_delay_steps: int = 2  # trễ lệnh 1-2 bước tầng dưới (20-40 ms; Pollen ngẫu nhiên hoá 15-30 ms)
    prep_s: float = 0.6  # settle 300 ms + ready 600 ms của soccer.rs, gộp lại (ready_s = 0); bài RealV3e: chỉ phần nhìn bóng
    ready_s: float = 0.0  # > 0: sau prep_s, đầu về giữa ngần này giây rồi mới sút (ready_ms của soccer.rs)
    prep_max_s: float = 0.0  # > 0: đứng nhìn bóng từ prep_s tới tối đa ngần này giây, chờ bóng nằm yên trong điểm sút
    kick_bias_slope: tuple[float, float] = (0.0, 0.0)  # độ / cm bóng lệch ra ngoài so với kick_spot y: chân trái, chân phải
    still_m: float = 0.0  # > 0: lúc đứng nhìn bóng, bóng phải đứng yên (lệch <= still_m giữa hai lần thấy cách nhau
    still_window_s: float = 0.2  # >= ngần này giây); bóng còn lăn thì tới lúc sút đã ra khỏi tầm chân
    kick_cooldown_s: float = 2.5  # cooldown_ms
    kick_spot: tuple[float, float] = (0.15, 0.05)  # kick_x_m, kick_y_m
    kick_tol: tuple[float, float] = (0.04, 0.025)  # tol_x_m, tol_y_m
    kick_heading_deg: float = 15.0
    camera_height: float = 0.24  # m (check_head.py: 0,237-0,240 khi đứng)
    neutral_down: float = 0.17  # rad camera chúc xuống khi lệnh đầu = 0 (khoảng 10°)
    max_head_pitch: float = 1.1  # dải lệnh đầu velstand được train
    max_head_yaw: float = 1.4
    head_rate: float = 2.0  # rad/s
    sweep_yaw: float = 1.0
    sweep_pitch: float = 0.3
    sweep_period_s: float = 4.0
    kick_action: bool = False  # bài RealV3: thêm hành động thứ 5 để não tự xin sút (thay điều kiện kick_heading_deg)
    shot_half_width: float = 0.25  # m: đường bóng dự đoán phải cắt vạch khung trong ±0,25 m (miệng khung ±0,3 m, bóng 0,035 m)
    kick_bias_deg: tuple[float, float] = (12.2, -1.4)  # hướng bóng so với thân: chân trái, chân phải (check_pollen.py --test kick)
    kick_memory_s: float = 0.35  # kick_action: bóng phải được thấy trong ngần này giây (sát chân camera không thấy bóng)
    prep_look: bool = False  # bài RealV3e: đứng chờ sút thì cúi đầu nhìn bóng (giữ lệnh đầu, bỏ nhìn khung)
    kick_confirm_s: float = 0.0  # > 0: cuối lúc đứng chờ phải thấy bóng trong ngần này giây mới sút (soccer.rs settle + ready)
    ball_damping: tuple[float, float] = (0.0, 0.0)  # 1/s, lực cản lăn ngẫu nhiên mỗi lượt (bài RealV3e: 0,6–2,0)
    ball_decel: tuple[float, float] = (0.0, 0.0)  # m/s², lực cản lăn giảm tốc đều mỗi lượt (bài RealV3g: 0,5–1,5)
    robotd_targets: bool = False  # góc đặt khớp như robotd trên robot thật (eval_soccer.py --robotd_targets)
    walk_action_scale: float = 0.9  # policy.action_scale khi đi (robotd.toml); lúc đứng robotd dùng 1,0
    head_lowpass: float = 0.5  # policy.head_lowpass
    legs_lowpass: float = 0.7  # policy.legs_lowpass
