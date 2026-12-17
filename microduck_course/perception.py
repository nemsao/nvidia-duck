"""Mắt và trí nhớ của vịt như trên robot thật (kế hoạch GĐ1): camera ở đầu, nhận bóng tím và cột khung thành, ước lượng
vị trí bằng odometry có trôi. Não chiến thuật chỉ thấy những gì ở đây trả ra, không thấy vị trí thật.

Camera: điểm head_camera của Pollen, gắn vào khâu jaw_soft của mô hình Isaac Lab (check_head.py: lệch MJCF < 1 mm, 0,01°).
Ảnh nhận trên lưới 320 x 180 ô (mediad lấy một mẫu mỗi ô 4 x 4 điểm của ảnh 1280 x 720), góc nhìn ngang 62° (IMX219) hoặc
85° (GC2093). Từ ô ảnh của vật, chiếu tia xuống mặt sàn bằng tư thế đầu (có sai số độ rơ khớp) để ra vị trí.

Hai cách nhận, cùng một đầu ra:
  - SensorModel (lúc train, không render): chiếu vị trí thật của bóng và cột vào ảnh, bỏ vật ngoài khung hình, quá xa
    (3 m như max_range_m của Pollen) hoặc nhỏ hơn 6 ô, thêm nhiễu ô ảnh và lỡ khung.
  - detect_* (lúc kiểm định, có ảnh render): chép ball.rs (Y >= 20, U >= 145, V >= 134; >= 6 ô; độ đầy >= 0,45; tỷ lệ
    cạnh <= 1,8, vật chạm mép ảnh bỏ qua tỷ lệ cạnh) cho bóng; cột vàng / xanh tách theo cột ảnh, chân cột là điểm thấp nhất.
Ước lượng (Estimator) giữ bóng và tư thế sân trong khung odometry: thấy thì cập nhật, không thấy thì trôi theo odometry.
"""

from __future__ import annotations

import math

import torch

from isaaclab.utils.math import quat_apply, quat_mul

GRID_W, GRID_H = 320, 180
HFOV_DEG = (62.0, 85.0)
# Camera (khung "world": x nhìn tới, y trái, z lên) trong khung jaw_soft của Isaac Lab, xyzw (check_head.py). Hướng nhìn theo
# head_camera của MJCF Pollen; vị trí dời tới trước 3,1 cm, ra trước mặt đầu 8 mm: mô hình Isaac Lab là đầu bản cũ, kính và vỏ
# mặt nhô tới z = -0,084 m nên đặt đúng điểm MJCF (z = -0,061 m) thì camera nằm trong vỏ đầu và chỉ thấy mặt trong.
CAM_POS = (0.0155, 0.0, -0.092)
CAM_QUAT = (0.0, 0.70711, 0.0, 0.70711)
BALL_R = 0.035
POST_W, POST_H = 0.025, 0.25
MIN_CELLS = 6.0
MAX_RANGE_M = 3.0
POST_RANGE_M = 4.0
MEMORY_S = 3.0  # quên bóng sau 3 s không thấy (memory_ms của Pollen)


class CameraRig:
    """Tư thế camera ở đầu theo khâu jaw_soft (mỗi bước), góc nhìn và sai số tư thế đầu (mỗi lượt)."""

    def __init__(self, env, num_envs: int, device, robot_name: str = "robot"):
        self.robot = env.scene[robot_name]
        self.head = self.robot.find_bodies("jaw_soft")[0][0]
        self.n, self.device = num_envs, device
        self.offset = torch.tensor(CAM_POS, device=device).expand(num_envs, 3)
        self.rot = torch.tensor(CAM_QUAT, device=device).expand(num_envs, 4)
        self.hfov = torch.full((num_envs,), math.radians(HFOV_DEG[0]), device=device)
        self.bias = torch.zeros(num_envs, 2, device=device)  # sai số cố định (lệch phương vị, lệch chúc) rad
        self.bias_deg = 1.0  # độ rơ khớp đầu: mỗi lượt lệch đều trong ±1°
        # Lệch chúc mỗi lượt lấy đều trong khoảng này (độ, âm = tia tính ra hướng lên, đoán bóng xa hơn): đầu bị trọng lực
        # kéo chúc thêm mà robotd không thấy vì tính tư thế từ góc servo; duck-sim đo được khoảng -2°. Bài RealV2 train với
        # (-3, 1); eval_soccer.py --cam_pitch_offset DEG đặt (DEG, DEG).
        self.pitch_offset_range = (0.0, 0.0)

    def reset(self, ids, hfov_choices=HFOV_DEG):
        k = len(ids) if not isinstance(ids, slice) else self.n
        pick = torch.randint(len(hfov_choices), (k,), device=self.device)
        self.hfov[ids] = torch.tensor([math.radians(h) for h in hfov_choices], device=self.device)[pick]
        self.bias[ids] = (torch.rand(k, 2, device=self.device) * 2 - 1) * math.radians(self.bias_deg)
        lo, hi = (math.radians(d) for d in self.pitch_offset_range)
        self.bias[ids, 1] += lo + (hi - lo) * torch.rand(k, device=self.device)

    def pose(self):
        pos = self.robot.data.body_pos_w.torch[:, self.head]
        quat = self.robot.data.body_quat_w.torch[:, self.head]
        return pos + quat_apply(quat, self.offset), quat_mul(quat, self.rot)

    def intrinsics(self):
        fx = (GRID_W / 2) / torch.tan(self.hfov / 2)
        return fx, fx, GRID_W / 2, GRID_H / 2

    @staticmethod
    def axes(quat):
        n = quat.shape[0]
        e = torch.eye(3, device=quat.device).unsqueeze(0).expand(n, 3, 3)
        return quat_apply(quat, e[:, 0]), quat_apply(quat, e[:, 1]), quat_apply(quat, e[:, 2])

    def project(self, points, cam_pos, cam_quat):
        """Điểm thế giới (n, 3) → (u, v) theo ô lưới, độ sâu. u từ trái, v từ trên."""
        fwd, left, up = self.axes(cam_quat)
        d = points - cam_pos
        depth = (d * fwd).sum(-1)
        fx, fy, cx, cy = self.intrinsics()
        safe = depth.clamp_min(1e-3)
        return cx - fx * (d * left).sum(-1) / safe, cy - fy * (d * up).sum(-1) / safe, depth

    def ray_to_plane(self, u, v, cam_pos, cam_quat, plane_z, jitter_rad: float = 0.0):
        """Tia qua ô (u, v), quay thêm sai số tư thế đầu, cắt mặt phẳng ngang z = plane_z. Trả vị trí, cắt được không."""
        fwd, left, up = self.axes(cam_quat)
        fx, fy, cx, cy = self.intrinsics()
        ray = fwd + ((cx - u) / fx).unsqueeze(-1) * left + ((cy - v) / fy).unsqueeze(-1) * up
        yaw = self.bias[:, 0] + torch.randn_like(self.bias[:, 0]) * jitter_rad
        pitch = self.bias[:, 1] + torch.randn_like(self.bias[:, 1]) * jitter_rad
        ray = ray + yaw.unsqueeze(-1) * torch.cross(up, ray, dim=-1) + pitch.unsqueeze(-1) * torch.cross(left, ray, dim=-1)
        t = (plane_z - cam_pos[:, 2]) / ray[:, 2].clamp(max=-1e-4)
        ok = (ray[:, 2] < -1e-3) & (t > 0)
        return cam_pos + t.unsqueeze(-1) * ray, ok


class SensorModel:
    """Nhận bóng và cột không cần render: chiếu vị trí thật vào lưới ảnh, áp các điều kiện của ball.rs, thêm nhiễu."""

    def __init__(self, rig: CameraRig, pixel_noise: float = 0.5, jitter_deg: float = 0.3, miss: float = 0.05):
        self.rig, self.pixel_noise, self.jitter, self.miss = rig, pixel_noise, math.radians(jitter_deg), miss
        # Bóng cắt mép ảnh (sát chân, đầu cúi hết cỡ): ball.rs vẫn nhận nếu phần trong ảnh đủ ô. Tắt (mặc định, như lúc train
        # bản 1–3d) thì cần tâm bóng nằm trong ảnh: ở 0,09–0,13 m mô hình không thấy bóng dù ảnh render 85° thấy 100%
        # (check_kick_view.py). Bài RealV3e bật.
        self.edge_partial = False

    def ball(self, ball_w, robot_xy, cam_pos, cam_quat, plane_z):
        u, v, depth = self.rig.project(ball_w, cam_pos, cam_quat)
        fx, _, _, _ = self.rig.intrinsics()
        radius = fx * BALL_R / depth.clamp_min(1e-3)
        if self.edge_partial:
            # Như detect_ball (ball.rs) trên phần đĩa còn trong ảnh: khung bao của đĩa ∩ ảnh, bán kính = nửa cạnh dài hơn, tâm lùi
            # từ mép không bị cắt vào trong. Tâm ngoài mép thì ước lượng lệch như trên ảnh thật.
            r = radius
            vt, vb = (v - r).clamp(0, GRID_H), (v + r).clamp(0, GRID_H)
            hw = (r**2 - (torch.minimum(torch.maximum(v, vt), vb) - v) ** 2).clamp_min(0).sqrt()  # nửa bề ngang ở hàng rộng nhất
            ul, ur = (u - hw).clamp(0, GRID_W), (u + hw).clamp(0, GRID_W)
            hh = (r**2 - (torch.minimum(torch.maximum(u, ul), ur) - u) ** 2).clamp_min(0).sqrt()
            vt, vb = (v - hh).clamp(0, GRID_H), (v + hh).clamp(0, GRID_H)
            bw, bh = ur - ul, vb - vt
            disk = (math.pi * r**2).clamp_min(1e-6)
            area = disk
            for d in (-u, u - GRID_W, -v, v - GRID_H):  # mỗi mép: d > 0 là tâm ở ngoài mép; giữ phần viên phân bên trong ảnh
                d = torch.maximum(torch.minimum(d, r), -r)
                area = area * (r**2 * torch.acos(d / r.clamp_min(1e-6)) - d * (r**2 - d**2).clamp_min(0).sqrt()) / disk
            inside = (depth > 0.05) & (bw > 0) & (bh > 0)
            big = (area >= MIN_CELLS) & (area / (bw * bh).clamp_min(1e-6) >= 0.45)
            rad = torch.maximum(bw, bh) / 2
            u = torch.where(ul <= 0, ur - rad, torch.where(ur >= GRID_W, ul + rad, 0.5 * (ul + ur)))
            v = torch.where(vt <= 0, vb - rad, torch.where(vb >= GRID_H, vt + rad, 0.5 * (vt + vb)))
        else:
            inside = (depth > 0.05) & (u >= 0) & (u < GRID_W) & (v >= 0) & (v < GRID_H)
            big = math.pi * radius**2 >= MIN_CELLS
        near = torch.linalg.norm(ball_w[:, :2] - robot_xy, dim=-1) <= MAX_RANGE_M
        seen = inside & big & near & (torch.rand_like(u) >= self.miss)
        noise = torch.randn(u.shape[0], 2, device=u.device) * self.pixel_noise
        pos, ok = self.rig.ray_to_plane(u + noise[:, 0], v + noise[:, 1], cam_pos, cam_quat, plane_z, self.jitter)
        return pos[:, :2], seen & ok

    def posts(self, posts_w, robot_xy, cam_pos, cam_quat, ground_z):
        """posts_w (n, k, 3): chân cột. Trả vị trí chân cột ước lượng (n, k, 2), thấy được (n, k)."""
        n, k, _ = posts_w.shape
        out, seen = torch.zeros(n, k, 2, device=posts_w.device), torch.zeros(n, k, dtype=torch.bool, device=posts_w.device)
        fx, _, _, _ = self.rig.intrinsics()
        for j in range(k):
            u, v, depth = self.rig.project(posts_w[:, j], cam_pos, cam_quat)
            wide = fx * POST_W / depth.clamp_min(1e-3) >= 1.0
            inside = (depth > 0.05) & (u >= 0) & (u < GRID_W) & (v >= 0) & (v < GRID_H)
            near = torch.linalg.norm(posts_w[:, j, :2] - robot_xy, dim=-1) <= POST_RANGE_M
            noise = torch.randn(n, 2, device=u.device) * self.pixel_noise
            pos, ok = self.rig.ray_to_plane(u + noise[:, 0], v + noise[:, 1], cam_pos, cam_quat, ground_z, self.jitter)
            out[:, j], seen[:, j] = pos[:, :2], inside & wide & near & ok & (torch.rand_like(u) >= self.miss)
        return out, seen


def rgb_to_yuv(rgb):
    """RGB 0..255 → Y, U, V 0..255 (BT.601, xám có U = V = 128), như khung UYVY mediad đọc."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y, 128 + 0.564 * (b - y), 128 + 0.713 * (r - y)


def detect_ball(rgb, y_min=20, u_min=145, v_min=134, min_cells=6, min_fill=0.45, max_aspect=1.8, stats=False):
    """Chép ball.rs trên ảnh đã ở lưới ô (n, H, W, 3). Gộp mọi ô tím thành một đốm (trên sân chỉ có bóng là tím; ball.rs
    lấy đốm lớn nhất). Trả tâm (u, v), bán kính theo ô, thấy được."""
    y, u, v = rgb_to_yuv(rgb.float())
    mask = (y >= y_min) & (u >= u_min) & (v >= v_min)
    n, h, w = mask.shape
    count = mask.sum((1, 2)).float()
    rows, cols = mask.any(2), mask.any(1)
    ar_h = torch.arange(h, device=rgb.device).expand(n, h)
    ar_w = torch.arange(w, device=rgb.device).expand(n, w)
    top = torch.where(rows, ar_h, h).min(1).values.float()
    bottom = torch.where(rows, ar_h, -1).max(1).values.float()
    left = torch.where(cols, ar_w, w).min(1).values.float()
    right = torch.where(cols, ar_w, -1).max(1).values.float()
    bw, bh = (right - left + 1).clamp_min(1), (bottom - top + 1).clamp_min(1)
    edge = (top <= 0) | (left <= 0) | (bottom >= h - 1) | (right >= w - 1)
    fill = count / (bw * bh)
    aspect = torch.maximum(bw, bh) / torch.minimum(bw, bh)
    ok = (count >= min_cells) & (fill >= min_fill) & (edge | (aspect <= max_aspect))
    # Vật chạm mép: bán kính theo cạnh không bị cắt (cạnh dài hơn), tâm lùi từ mép còn nguyên vào trong.
    radius = torch.maximum(bw, bh) / 2
    cu = torch.where(left <= 0, right + 0.5 - radius, torch.where(right >= w - 1, left - 0.5 + radius, (left + right + 1) / 2))
    cv = torch.where(top <= 0, bottom + 0.5 - radius, torch.where(bottom >= h - 1, top - 0.5 + radius, (top + bottom + 1) / 2))
    if stats:
        return cu, cv, radius, ok, {"cells": count, "fill": fill, "aspect": aspect, "edge": edge, "w": bw, "h": bh}
    return cu, cv, radius, ok


def detect_posts(rgb, color: str, k: int = 2, min_cells: int = 3):
    """Cột khung thành màu vàng (U thấp, V cao) hoặc xanh (U cao, V thấp): tách theo cột ảnh liền nhau, lấy k nhóm lớn
    nhất, chân cột là ô thấp nhất. Trả (n, k, 2) toạ độ ô của chân cột và thấy được; chân chạm đáy ảnh thì bỏ."""
    y, u, v = rgb_to_yuv(rgb.float())
    if color == "yellow":
        mask = (y >= 60) & (u <= 100) & (v >= 140)
    else:
        mask = (y >= 20) & (u >= 150) & (v <= 115)
    n, h, w = mask.shape
    col_count = mask.sum(1)  # (n, w)
    on = col_count > 0
    # Nhãn nhóm cột liền nhau: tăng mỗi khi bắt đầu một đoạn mới.
    start = on & ~torch.nn.functional.pad(on[:, :-1], (1, 0), value=False)
    label = torch.cumsum(start.long(), 1) * on.long()  # 0 = không có
    max_groups = 8
    label = label.clamp(max=max_groups)
    ar_h = torch.arange(h, device=rgb.device).view(1, h, 1)
    lowest = torch.where(mask, ar_h, -1).max(1).values  # (n, w) ô thấp nhất mỗi cột
    cells = torch.zeros(n, max_groups + 1, device=rgb.device).scatter_add_(1, label, col_count.float())
    u_sum = torch.zeros(n, max_groups + 1, device=rgb.device).scatter_add_(
        1, label, (torch.arange(w, device=rgb.device).float() + 0.5).expand(n, w) * col_count.float()
    )
    base = torch.full((n, max_groups + 1), -1.0, device=rgb.device).scatter_reduce_(1, label, lowest.float(), "amax")
    cells[:, 0] = 0
    order = cells.argsort(1, descending=True)[:, :k]
    got_cells = cells.gather(1, order)
    pu = u_sum.gather(1, order) / got_cells.clamp_min(1)
    pv = base.gather(1, order) + 1.0  # mép dưới của ô thấp nhất
    seen = (got_cells >= min_cells) & (pv < h)
    return torch.stack((pu, pv), -1), seen


class Estimator:
    """Trí nhớ của vịt trong khung odometry: bóng (vị trí, vận tốc, lần cuối thấy) và tư thế sân (tâm khung thành tấn
    công, hướng trục +x của sân). Odometry tích phân vận tốc đo được, có sai tỷ lệ và trôi góc mỗi lượt."""

    def __init__(self, num_envs: int, device, field_x: float):
        z = lambda *s: torch.zeros(num_envs, *s, device=device)  # noqa: E731
        self.n, self.device, self.field_x = num_envs, device, field_x
        self.odom = z(3)  # x, y, yaw
        self.scale = torch.ones(num_envs, device=device)
        self.yaw_bias = z()
        self.ball, self.ball_vel, self.ball_age = z(2), z(2), torch.full((num_envs,), 1e3, device=device)
        self.goal, self.axis, self.goal_age = z(2), z(2), torch.full((num_envs,), 1e3, device=device)
        self.axis[:, 0] = 1.0
        # Sai số odometry: tỷ lệ ±5% và trôi góc ±0,5°/s mỗi lượt, nhiễu mỗi bước (bộ đánh giá --stress nhân đôi).
        self.scale_err, self.yaw_bias_deg_s, self.noise_v, self.noise_w = 0.05, 0.5, 0.02, 0.05

    def reset(self, ids):
        k = len(ids) if not isinstance(ids, slice) else self.n
        self.odom[ids] = 0.0
        self.scale[ids] = 1 + (torch.rand(k, device=self.device) * 2 - 1) * self.scale_err
        self.yaw_bias[ids] = (torch.rand(k, device=self.device) * 2 - 1) * math.radians(self.yaw_bias_deg_s)
        self.ball_vel[ids] = 0.0
        self.ball_age[ids] = 1e3
        self.goal_age[ids] = 1e3

    def step_odometry(self, vel_b, yaw_rate, dt: float):
        """Đo vận tốc thân (khung thân) có nhiễu, cộng vào tư thế odometry. Trả vận tốc đo được (vx, vy, wz)."""
        v = vel_b * self.scale.unsqueeze(-1) + torch.randn_like(vel_b) * self.noise_v
        w = yaw_rate + self.yaw_bias + torch.randn_like(yaw_rate) * self.noise_w
        c, s = torch.cos(self.odom[:, 2]), torch.sin(self.odom[:, 2])
        self.odom[:, 0] += (c * v[:, 0] - s * v[:, 1]) * dt
        self.odom[:, 1] += (s * v[:, 0] + c * v[:, 1]) * dt
        self.odom[:, 2] += w * dt
        self.ball_age += dt
        self.goal_age += dt
        return torch.cat((v, w.unsqueeze(-1)), -1)

    def _frame(self, like):
        """cos, sin của hướng odometry và vị trí odometry, thêm chiều để khớp mảng (n, ..., 2)."""
        shape = (self.n,) + (1,) * (like.dim() - 2)
        return (torch.cos(self.odom[:, 2]).view(shape), torch.sin(self.odom[:, 2]).view(shape),
                self.odom[:, :2].view(shape + (2,)))

    def to_odom(self, rel_b):
        c, s, o = self._frame(rel_b)
        return o + torch.stack((c * rel_b[..., 0] - s * rel_b[..., 1], s * rel_b[..., 0] + c * rel_b[..., 1]), -1)

    def to_body(self, p_odom):
        c, s, o = self._frame(p_odom)
        d = p_odom - o
        return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)

    def see_ball(self, rel_b, seen, dt: float):
        """rel_b: bóng trong khung thân (từ camera). Cập nhật vị trí, vận tốc (khi thấy hai khung liền nhau)."""
        p = self.to_odom(rel_b)
        both = seen & (self.ball_age <= 1.5 * dt)
        vel = torch.where(both.unsqueeze(-1), 0.5 * self.ball_vel + 0.5 * (p - self.ball) / dt, torch.zeros_like(p))
        self.ball_vel = torch.where(seen.unsqueeze(-1), vel, self.ball_vel * 0.9)
        self.ball = torch.where(seen.unsqueeze(-1), p, self.ball)
        self.ball_age = torch.where(seen, torch.zeros_like(self.ball_age), self.ball_age)

    def see_goal(self, posts_b, seen, attack: bool):
        """posts_b (n, 2, 2): hai chân cột của một khung thành trong khung thân, thấy cả hai thì cập nhật tư thế sân."""
        both = seen.all(1)
        p = self.to_odom(posts_b)  # (n, 2, 2)
        mid = p.mean(1)
        line = p[:, 1] - p[:, 0]
        normal = torch.stack((-line[:, 1], line[:, 0]), -1)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        away = ((mid - self.odom[:, :2]) * normal).sum(-1, keepdim=True).sign()  # pháp tuyến hướng ra xa vịt
        normal = normal * torch.where(away == 0, torch.ones_like(away), away)
        axis = normal if attack else -normal
        goal = mid if attack else mid + 2 * self.field_x * axis
        self.goal = torch.where(both.unsqueeze(-1), goal, self.goal)
        self.axis = torch.where(both.unsqueeze(-1), axis, self.axis)
        self.goal_age = torch.where(both, torch.zeros_like(self.goal_age), self.goal_age)
