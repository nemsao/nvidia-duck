"""Bản chép vector hoá soccer.rs của Pollen (robotd/src/soccer.rs) để đo làm mốc so trong mô phỏng.

Hai biến thể:
  - pollen: chép đúng máy trạng thái của Pollen. Robot của Pollen KHÔNG ngắm khung thành, chỉ sút theo hướng đang quay mặt.
  - pollen_aim: cùng máy trạng thái, thêm bước đi vòng ra điểm sau bóng trên đường khung → bóng để cú sút hướng về khung tấn công.

Sút không phải hành động: runtime tự sút khi bóng nằm trong điểm sút (xem pollen_runtime.py). Bộ điều khiển chỉ xuất lệnh
(vx, vy, wz) và lệnh đầu nhìn; đang đứng chờ / đang sút / đang ngã thì xuất lệnh vận tốc bằng 0.
"""

from __future__ import annotations

import math

import torch


class PollenSoccer:
    """Máy trạng thái soccer.rs chạy cho cả n sân một lúc: tìm bóng → tới gần → căn điểm sút."""

    SEARCH_VYAW = 0.5  # rad/s khi chưa thấy bóng
    APPROACH_M = 0.45  # gần hơn mức này thì chuyển sang căn điểm sút
    ALIGN_RAD = 0.25
    KICK_X_M, KICK_Y_M = 0.15, 0.05  # điểm sút (kick_x_m, kick_y_m)
    TOL_X_M, TOL_Y_M = 0.04, 0.025  # sai số điểm sút (tol_x_m, tol_y_m)
    K_X, K_Y, K_YAW = 1.2, 1.5, 1.5
    BEHIND_M, BEHIND_TOL_M, BEHIND_DOT_M = 0.25, 0.08, 0.1  # điểm sau bóng của pollen_aim
    BEHIND_RAD = math.radians(35.0)
    DT = 0.1  # bộ điều khiển được gọi mỗi 0,1 s
    GOAL_LOOK_STEPS, GOAL_PERIOD_STEPS = 15, 60  # 1,5 s nhìn khung trong mỗi 6 s

    def __init__(self, num_envs, device, ball_sl, goal_sl, skill_sl, command_scale, limits, aim=False, action_dim=4,
                 search_vyaw=SEARCH_VYAW):
        self.n, self.device = num_envs, device
        self.ball_sl, self.goal_sl, self.skill_sl = ball_sl, goal_sl, skill_sl
        self.scale = torch.tensor(command_scale, device=device)
        self.vx_max, self.vy_max, self.vyaw_max = limits  # vx_max, vy_max, vyaw_max của [soccer]
        self.aim, self.action_dim = aim, action_dim
        self.search_vyaw = search_vyaw  # 0,5 rad/s của Pollen rơi vào vùng chết của velstand v7 (gần như không quay)
        self.aligned = torch.zeros(num_envs, dtype=torch.bool, device=device)  # hysteresis của góc lệch
        self.lining = torch.zeros(num_envs, dtype=torch.bool, device=device)  # đang căn điểm sút
        self.foot = torch.ones(num_envs, device=device)  # +1 chân trái, -1 chân phải
        self.around = torch.zeros(num_envs, dtype=torch.bool, device=device)  # đang đi vòng ra sau bóng
        self.clock = torch.zeros(num_envs, dtype=torch.long, device=device)  # số bước, cho lịch nhìn khung

    def reset(self, dones=None):
        """Xoá trạng thái riêng của các sân vừa hết lượt."""
        ids = slice(None) if dones is None else dones.bool()
        self.aligned[ids] = False
        self.lining[ids] = False
        self.foot[ids] = 1.0
        self.around[ids] = False
        self.clock[ids] = 0

    def __call__(self, obs):
        o = obs["policy"]
        ball, goal, skill = o[:, self.ball_sl], o[:, self.goal_sl], o[:, self.skill_sl]
        ball_xy = ball[:, :2]
        x_b, y_b = ball[:, 0], ball[:, 1]
        ball_known, goal_known = ball[:, 5] < 1.0, goal[:, 5] < 1.0
        dist = ball_xy.norm(dim=-1)

        # pollen_aim: chưa đứng sau bóng trên đường khung → bóng thì đi vòng tới điểm P sau bóng 0,25 m.
        self.around &= ball_known & goal_known
        target = ball_xy
        if self.aim:
            to_goal = goal[:, :2] - ball_xy
            u = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            behind = ball_xy - self.BEHIND_M * u
            ahead = (ball_xy * u).sum(-1)  # bóng có nằm giữa vịt và khung không
            off = torch.acos((ahead / dist.clamp_min(1e-6)).clamp(-1.0, 1.0))  # vịt lệch đường khung nhìn từ bóng
            self.around |= ball_known & goal_known & ((ahead < self.BEHIND_DOT_M) | (off > self.BEHIND_RAD))
            self.around &= behind.norm(dim=-1) > self.BEHIND_TOL_M
            target = torch.where(self.around.unsqueeze(-1), behind, ball_xy)

        # Căn điểm sút: chọn chân một lần khi bóng vào tầm gần, giữ tới khi bóng rời tầm.
        lining = ball_known & (dist <= self.APPROACH_M) & ~self.around
        self.foot = torch.where(lining & ~self.lining, torch.where(y_b >= 0, 1.0, -1.0), self.foot)
        self.lining = lining

        # Tới gần: quay về phía đích (bóng, hoặc điểm sau bóng khi đi vòng), chỉ tiến khi đã thẳng hàng.
        bearing = torch.atan2(target[:, 1], target[:, 0])
        self.aligned = (self.aligned & (bearing.abs() <= 2 * self.ALIGN_RAD)) | (bearing.abs() < self.ALIGN_RAD)
        stop = torch.where(self.around, torch.zeros_like(dist), torch.full_like(dist, self.KICK_X_M))
        vx_app = torch.where(
            self.aligned, (self.K_X * (target.norm(dim=-1) - stop)).clamp(0.0, self.vx_max), torch.zeros_like(bearing)
        )
        vyaw_app = (self.K_YAW * bearing).clamp(-self.vyaw_max, self.vyaw_max)

        # Căn điểm sút: quay cho bóng về điểm sút của chân đã chọn, rồi mới trượt tới.
        err_x = x_b - self.KICK_X_M
        err_y = y_b - self.KICK_Y_M * self.foot
        aim = torch.atan2(err_y, x_b.clamp(min=self.KICK_X_M))
        turn = aim.abs() > self.ALIGN_RAD
        zero = torch.zeros_like(aim)
        vx_lin = torch.where(turn, zero, (self.K_X * err_x).clamp(-self.vx_max / 2, self.vx_max))
        vy_lin = torch.where(turn, zero, (self.K_Y * err_y).clamp(-self.vy_max, self.vy_max))
        vyaw_lin = (self.K_YAW * aim).clamp(-self.vyaw_max, self.vyaw_max)

        vx = torch.where(lining, vx_lin, vx_app)
        vy = torch.where(lining, vy_lin, zero)
        vyaw = torch.where(lining, vyaw_lin, vyaw_app)
        in_tol = lining & (err_x.abs() <= self.TOL_X_M) & (err_y.abs() <= self.TOL_Y_M)  # đứng yên để runtime sút
        vx, vy, vyaw = (torch.where(in_tol, zero, t) for t in (vx, vy, vyaw))
        # Chưa thấy bóng: quay tìm. Đang đứng chờ / đang sút / đang ngã: đứng yên.
        vx = torch.where(ball_known, vx, zero)
        vy = torch.where(ball_known, vy, zero)
        vyaw = torch.where(ball_known, vyaw, torch.full_like(vyaw, self.search_vyaw))
        idle = (skill[:, 0] > 0.5) | (skill[:, 2] > 0.5)
        vx, vy, vyaw = (torch.where(idle, zero, t) for t in (vx, vy, vyaw))

        twist = torch.stack(
            (vx.clamp(-self.vx_max, self.vx_max), vy.clamp(-self.vy_max, self.vy_max), vyaw.clamp(-self.vyaw_max, self.vyaw_max)),
            -1,
        )
        a = torch.zeros(self.n, self.action_dim, device=self.device)
        a[:, :3] = twist / self.scale
        if self.action_dim > 3:
            # Đầu nhìn bóng; pollen_aim chưa biết khung thì 1,5 s mỗi 6 s nhìn khung để đầu quét tìm.
            look_goal = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            if self.aim:
                look_goal = ~goal_known & ((self.clock % self.GOAL_PERIOD_STEPS) < self.GOAL_LOOK_STEPS)
            a[:, 3] = torch.where(look_goal, 1.0, -1.0)
        self.clock += 1
        return a
