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
    PREP = 3

    cfg: PollenRuntimeActionCfg

    def __init__(self, cfg: PollenRuntimeActionCfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self._target = torch.zeros(n, 3, device=self.device)
        self._queue = torch.zeros(cfg.max_delay_steps + 1, n, 3, device=self.device)
        self._delay = torch.ones(n, dtype=torch.long, device=self.device)
        self._gaze_goal = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._kick_want = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.head_cmd = torch.zeros(n, 4, device=self.device)  # neck_pitch, head_pitch, head_yaw, head_roll (so với tư thế gốc)
        self._body_cmd = torch.zeros(n, 6, device=self.device)
        self.kicks_started = torch.zeros(n, device=self.device)
        self.gaze_enabled = True  # check_falls.py: tắt để so số lần ngã khi đầu đứng yên
        self.camera_hook = None  # real_env_cfg.perceive gắn vào: đặt camera theo đầu ở nhịp tầng dưới, ngay trước bước vật lý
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
        p = getattr(self._env, "perception", None)
        if p is not None:
            if c.kick_action:  # não xin sút; runtime chỉ sút khi đường bóng dự đoán vào khung (trợ lý ngắm)
                rel, fresh, facing = p.shot_view(c.shot_half_width, *c.kick_bias_deg, c.kick_memory_s)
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
            ready = (self.mode == self.PREP) & (self.mode_time >= c.prep_s)
            go = ready & loose
            self.mode = torch.where(go, self.KICK, torch.where(ready & ~loose, self.WALK, self.mode))
            self.mode_time = torch.where(ready, 0.0, self.mode_time)
            self.kick_ready_at = torch.where(go, self.clock + c.kick_s + c.kick_cooldown_s, self.kick_ready_at)
            self.kick_started |= go
            self.kicks_started += go.float()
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
            target, known, height = p.gaze_view(self._gaze_goal)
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
        if self.camera_hook is not None and self._counter == 1:  # vừa chạy một nhịp tầng dưới
            self.camera_hook()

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


@configclass
class PollenRuntimeActionCfg(soccer_rl.HighLevelVelocityActionCfg):
    class_type: type = PollenRuntimeAction
    command_scale: tuple[float, float, float] = (0.4, 0.3, 1.0)  # dải lệnh velstand được train (pad của Pollen cũng vậy)
    getup: bool = True
    cmd_alpha: float = 0.2  # robotd.toml
    max_delay_steps: int = 2  # trễ lệnh 1-2 bước tầng dưới (20-40 ms; Pollen ngẫu nhiên hoá 15-30 ms)
    prep_s: float = 0.6  # settle 300 ms + ready 600 ms của soccer.rs, gộp lại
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
    robotd_targets: bool = False  # góc đặt khớp như robotd trên robot thật (eval_soccer.py --robotd_targets)
    walk_action_scale: float = 0.9  # policy.action_scale khi đi (robotd.toml); lúc đứng robotd dùng 1,0
    head_lowpass: float = 0.5  # policy.head_lowpass
    legs_lowpass: float = 0.7  # policy.legs_lowpass
