"""Hình học của robot thật (chỉ numpy): quaternion, chiếu tia xuống sàn, nội tại camera, dò cột khung thành.

Chép đúng công thức của robotd / mediad để số đo trên robot khớp với mô phỏng:
  - robotd/src/laser.rs: floor_z (L241-252), project (L254-284), imu_quat (L310-312);
  - kinematics/src/math.rs: Quat::rotate / conjugate / mul (Hamilton, w đứng đầu);
  - mediad/src/laser.rs: Geometry::ray (L88-101), undistort (L127-147);
  - uyvy/src/lib.rs: Turn::from_degrees (L46-56) — 0/90/180/270 → none/right/half/left;
  - perception.py: detect_posts (ngưỡng vàng / xanh, gộp cột, k = 2 nhóm lớn nhất).
"""

from __future__ import annotations

import math

import numpy as np

# Thứ tự quay của ảnh đã giao (MediaFrameHeader.rotate, độ theo chiều kim đồng hồ) → uyvy::Turn.
# Nguồn: uyvy/src/lib.rs L46-56 (`Turn::from_degrees`); mediad/src/main.rs L285-289 dùng chính hàm
# này cho `rotate`, và L474 ghi `frame_rotate = if flip_in_pipeline { 0 } else { rotate }` vào
# MediaFrameHeader (duck-ipc-proto/src/lib.rs L5021-5050).
TURNS = {0: "none", 90: "right", 180: "half", 270: "left"}

TRUNK_HEIGHT = 0.12  # kinematics/src/lib.rs: body trunk_base pos = (0, 0, 0.12)
BALL_R = 0.035  # [soccer] ball_radius_m


# --- quaternion, w đứng đầu (kinematics/src/math.rs) ---


def quat_normalize(q):
    """Chuẩn hoá độ dài; gần như 0 thì trả về đơn vị (như Quat::normalized)."""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.sqrt((q * q).sum()))
    return np.array((1.0, 0.0, 0.0, 0.0)) if n < 1e-12 else q / n


def quat_rotate(q, v):
    """Xoay vectơ v bằng q (q v q⁻¹), dạng tích có hướng như Quat::rotate."""
    w, x, y, z = (float(c) for c in np.asarray(q, dtype=np.float64).reshape(4))
    vx, vy, vz = (float(c) for c in np.asarray(v, dtype=np.float64).reshape(3))
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return np.array(
        (
            vx + w * tx + y * tz - z * ty,
            vy + w * ty + z * tx - x * tz,
            vz + w * tz + x * ty - y * tx,
        )
    )


def quat_conj(q):
    """Nghịch đảo của một quaternion đơn vị (Quat::conjugate)."""
    w, x, y, z = (float(c) for c in np.asarray(q, dtype=np.float64).reshape(4))
    return np.array((w, -x, -y, -z))


def quat_mul(a, b):
    """a * b: áp dụng b trước rồi a (thứ tự cha * con của kinematics)."""
    aw, ax, ay, az = (float(c) for c in np.asarray(a, dtype=np.float64).reshape(4))
    bw, bx, by, bz = (float(c) for c in np.asarray(b, dtype=np.float64).reshape(4))
    return np.array(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )
    )


def quat_axis_angle(axis, angle):
    """Quay `angle` rad quanh trục đơn vị `axis` (Quat::from_axis_angle)."""
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    s, c = math.sin(0.5 * angle), math.cos(0.5 * angle)
    return np.array((c, a[0] * s, a[1] * s, a[2] * s))


# --- chiếu tia xuống mặt phẳng ngang (robotd/src/laser.rs) ---


def floor_z(odom_z: float, trunk_height: float = TRUNK_HEIGHT) -> float:
    """Độ cao mặt sàn trong z của thế giới: 0 khi odometry đã có fix (odom_z > 0,05), còn lại
    lấy odom_z - trunk_height. robotd/src/laser.rs L246-252."""
    return 0.0 if odom_z > 0.05 else float(odom_z) - float(trunk_height)


def project(ray, cam_pos, cam_quat, imu_quat, odom_pos, plane_z, max_range: float = 3.0):
    """Tia camera [x, y, 1] qua FK đầu và thái độ IMU, cắt mặt phẳng ngang z = plane_z.

    Chép robotd/src/laser.rs L258-284: dir = R_imu (R_cam [x, y, 1]); origin = odom + R_imu cam_pos;
    từ chối khi dir_z > -1e-3 hoặc mặt phẳng không nằm dưới ống kính; từ chối khi xa quá max_range
    tính từ thân. Trả (x, y) của thế giới hoặc None.
    """
    cam_pos = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    odom_pos = np.asarray(odom_pos, dtype=np.float64).reshape(3)
    attitude = quat_normalize(imu_quat)  # robotd: imu_quat(...) = Quat::new(..).normalized()
    camera = quat_normalize(cam_quat)
    d = quat_rotate(attitude, quat_rotate(camera, (float(ray[0]), float(ray[1]), 1.0)))
    off = quat_rotate(attitude, cam_pos)
    origin = odom_pos + off
    drop = float(plane_z) - origin[2]
    if d[2] > -1e-3 or drop >= 0.0:
        return None
    t = drop / d[2]
    at = np.array((origin[0] + t * d[0], origin[1] + t * d[1]))
    if math.hypot(at[0] - odom_pos[0], at[1] - odom_pos[1]) > max_range:
        return None
    return at


def to_body(p_world, odom_xy, yaw: float):
    """Điểm thế giới (x, y) sang khung hướng của robot (+x phía trước, +y bên trái)."""
    d = np.asarray(p_world, dtype=np.float64)[..., :2] - np.asarray(odom_xy, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


# --- nội tại camera (mediad/src/laser.rs Geometry) ---


class Intrinsics:
    """fx, fy, cx, cy của khung ảnh ĐÃ GIAO, hệ số méo OpenCV k1 k2 p1 p2 k3 và lượt quay để ảnh
    thẳng đứng. `ray(u, v)` chép Geometry::ray (mediad/src/laser.rs L88-101)."""

    def __init__(self, fx, fy, cx, cy, dist=(), turn: str = "none"):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.dist = tuple(float(v) for v in dist)
        self.turn = turn if turn in ("none", "right", "half", "left") else "none"

    def __repr__(self):
        return f"Intrinsics(fx={self.fx:.3f}, fy={self.fy:.3f}, cx={self.cx:.3f}, cy={self.cy:.3f}, dist={self.dist}, turn={self.turn})"

    def undistort(self, xd: float, yd: float):
        """Toạ độ chuẩn hoá đã méo → chưa méo, lặp điểm bất động 8 vòng như cv2.undistortPoints.
        mediad/src/laser.rs L130-147."""
        d = self.dist
        if len(d) < 4:
            return xd, yd
        k1, k2, p1, p2 = d[0], d[1], d[2], d[3]
        k3 = d[4] if len(d) > 4 else 0.0
        x, y = xd, yd
        for _ in range(8):
            r2 = x * x + y * y
            radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x = (xd - dx) / radial
            y = (yd - dy) / radial
        return x, y

    def ray(self, u: float, v: float) -> np.ndarray:
        """Tia [x, y] (của [x, y, 1]) cho điểm ảnh của khung ĐÃ GIAO, trục cv2 của camera thẳng
        đứng: +x phải, +y xuống. mediad/src/laser.rs L88-101."""
        x, y = self.undistort((u - self.cx) / self.fx, (v - self.cy) / self.fy)
        if self.turn == "right":
            return np.array((-y, x))
        if self.turn == "half":
            return np.array((-x, -y))
        if self.turn == "left":
            return np.array((y, -x))
        return np.array((x, y))

    @classmethod
    def from_hfov(cls, width, height, hfov_deg: float, dist=(), turn: str = "none"):
        """Nội tại danh nghĩa: f = width / 2 / tan(hfov / 2), tâm ở giữa ảnh
        (mediad/src/camera.rs L61-63 nominal_focal_px)."""
        f = float(width) / 2.0 / math.tan(math.radians(float(hfov_deg)) / 2.0)
        return cls(f, f, float(width) / 2.0, float(height) / 2.0, dist, turn)

    @classmethod
    def fit_from_ball(cls, samples, turn: str = "none", width: int = 0, height: int = 0):
        """Khớp fx, cx, fy, cy bằng bình phương tối thiểu từ các cặp (px thẳng đứng, tia).

        `px` là điểm ảnh trong ảnh THẲNG ĐỨNG và `ray` là toạ độ chuẩn hoá của ảnh thẳng đứng,
        đúng như `BallSeen.px` / `BallSeen.ray`. Giả sử không có méo. Khi `turn` khác "none", cặp
        mẫu được đưa về khung đã giao trước khi khớp (cần width / height), nên kết quả là nội tại
        của khung đã giao — đúng thứ `ray()` dùng.
        """
        px = np.asarray([s[0] for s in samples], dtype=np.float64).reshape(-1, 2)
        ry = np.asarray([s[1] for s in samples], dtype=np.float64).reshape(-1, 2)
        if turn == "none" or not width or not height:
            xd, yd = ry[:, 0], ry[:, 1]
            u, v = px[:, 0], px[:, 1]
        else:
            w, h = float(width) - 1.0, float(height) - 1.0
            if turn == "right":
                xd, yd = ry[:, 1], -ry[:, 0]
                u, v = px[:, 1], h - px[:, 0]
            elif turn == "half":
                xd, yd = -ry[:, 0], -ry[:, 1]
                u, v = w - px[:, 0], h - px[:, 1]
            else:  # left
                xd, yd = -ry[:, 1], ry[:, 0]
                u, v = w - px[:, 1], px[:, 0]
        a = np.stack((xd, np.ones_like(xd)), -1)
        b = np.stack((yd, np.ones_like(yd)), -1)
        (fx, cx), *_ = np.linalg.lstsq(a, u, rcond=None)
        (fy, cy), *_ = np.linalg.lstsq(b, v, rcond=None)
        return cls(fx, fy, cx, cy, (), turn if (turn != "none" and width and height) else "none")


def turn_from_rotate(rotate) -> str:
    """MediaFrameHeader.rotate (0/90/180/270, độ theo chiều kim đồng hồ) → tên lượt quay của
    uyvy::Turn. Nguồn: uyvy/src/lib.rs L46-56; mediad/src/main.rs L285-289 và L474."""
    try:
        return TURNS[int(rotate) % 360]
    except (KeyError, TypeError, ValueError):
        return "none"


# --- dò cột khung thành trên bộ đệm UYVY (perception.detect_posts) ---


def _uyvy_grid(buf, width: int, height: int, step: int):
    """Lấy mẫu bộ đệm UYVY (U0 Y0 V0 Y1 mỗi cặp điểm) mỗi `step` điểm theo cả hai chiều.

    Trả (Y, U, V) dạng lưới (height // step, width // step): điểm ảnh (gx*step, gy*step) lấy luma
    của chính nó và chroma của cặp chứa nó.
    """
    data = np.asarray(buf, dtype=np.uint8).reshape(-1)
    gw, gh = width // step, height // step
    gx = np.arange(gw) * step
    gy = np.arange(gh) * step
    base = (gy[:, None] * width * 2) + (gx // 2)[None, :] * 4
    u = data[base]
    v = data[base + 2]
    y = np.where((gx % 2 == 0)[None, :], data[base + 1], data[base + 3])
    return y, u, v


ROT90 = {"none": 0, "right": -1, "half": 2, "left": 1}  # np.rot90: lưới khung đã giao → lưới thẳng đứng (Geometry::upright_px)


def detect_posts_uyvy(buf, width: int, height: int, color: str, step: int = 6, k: int = 2, min_cells: int = 3,
                      turn: str = "none"):
    """Bản numpy của perception.detect_posts, làm thẳng trên bộ đệm UYVY.

    Ngưỡng y hệt: vàng Y >= 60, U <= 100, V >= 140; xanh Y >= 20, U >= 150, V <= 115. Lưới lấy mẫu được
    xoay về ảnh thẳng đứng theo `turn` (như mediad Geometry::upright_px), để cột khung thành đứng dọc như
    ảnh của mô phỏng; gộp các cột ảnh liền nhau thành nhóm, lấy k nhóm lớn nhất, chân cột là mép dưới của
    ô thấp nhất, chân chạm đáy ảnh thẳng đứng thì bỏ. Trả (feet, seen): feet (2, 2) là chân cột trong
    toạ độ điểm ảnh của khung ĐÃ GIAO (thứ Intrinsics.ray nhận), seen (2,) bool.
    """
    y, u, v = _uyvy_grid(buf, width, height, step)
    dh, dw = y.shape  # lưới của khung đã giao
    if ROT90.get(turn, 0):
        y, u, v = (np.rot90(a, ROT90[turn]) for a in (y, u, v))
    if color == "yellow":
        mask = (y >= 60) & (u <= 100) & (v >= 140)
    else:
        mask = (y >= 20) & (u >= 150) & (v <= 115)
    gh, gw = mask.shape
    col_count = mask.sum(0).astype(np.float64)  # (gw,)
    on = col_count > 0
    start = on & ~np.concatenate(([False], on[:-1]))
    label = (np.cumsum(start) * on).astype(np.int64)  # 0 = không có
    max_groups = 8
    label = np.minimum(label, max_groups)
    lowest = np.where(mask, np.arange(gh)[:, None], -1).max(0).astype(np.float64)  # (gw,)
    cells = np.zeros(max_groups + 1, dtype=np.float64)
    np.add.at(cells, label, col_count)
    u_sum = np.zeros(max_groups + 1, dtype=np.float64)
    np.add.at(u_sum, label, (np.arange(gw) + 0.5) * col_count)
    base = np.full(max_groups + 1, -1.0, dtype=np.float64)
    np.maximum.at(base, label, lowest)
    cells[0] = 0.0
    order = np.argsort(-cells, kind="stable")[:k]
    got = cells[order]
    pu = u_sum[order] / np.maximum(got, 1.0)
    pv = base[order] + 1.0  # mép dưới của ô thấp nhất
    seen = (got >= min_cells) & (pv < gh)
    # Toạ độ lưới thẳng đứng → lưới khung đã giao (ngược của np.rot90 ở trên), rồi nhân step ra điểm ảnh.
    if turn == "right":
        du, dv = pv, dh - pu
    elif turn == "half":
        du, dv = dw - pu, dh - pv
    elif turn == "left":
        du, dv = dw - pv, pu
    else:
        du, dv = pu, pv
    feet = np.stack((du, dv), -1) * float(step)
    return feet, seen
