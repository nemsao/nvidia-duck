"""Bài tập một vịt, nhìn bằng camera thật: rê bóng một đoạn rồi sút vào khung thành.

Chuẩn bị cho trận đồng đội (soccer_team.py), dùng chung kỹ năng Pollen: velstand (đi bộ, tự đứng dậy) và
kick_left / kick_right (sút thật). Khác bài ghi bàn một vịt (soccer_score_env_cfg.py):
  - bóng màu hồng tím xuất hiện ngẫu nhiên trên sân; vịt chỉ biết bóng ở đâu qua camera RGB thật gắn trên thân
    (160 x 120 lúc train, 640 x 480 lúc xem; góc ngang 100°): tìm đốm màu bóng trong ảnh, chiếu tia từ camera
    xuống mặt sân. Ngoài khung hình thì chỉ còn vị trí nhớ và thời gian đã mất dấu; critic vẫn thấy bóng thật;
  - phải rê bóng (vịt sát bóng, bóng lăn, không phải cú sút) đủ dribble_m mét mới được sút: sút trúng khung và ghi
    bàn sau khi rê đủ mới có điểm lớn.
"""

import copy
import math
import os

import torch

import isaaclab.sim as sim_utils
from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.math import quat_apply, quat_mul

from isaaclab_assets.robots.microduck import MICRODUCK_ALLCOLLISIONS_CFG

from . import soccer_rl
from .soccer_env_cfg import FIELD_X, FIELD_Y, GOAL_HALF_W, ball_cfg, field_layout
from .soccer_score_env_cfg import GOAL_LINE, LOW_LEVEL, MicroDuckSoccerScoreEnvCfg
from .soccer_team import BALL_MASS, BALL_R, KICKS, VELSTAND

BALL_COLOR = (1.0, 0.1, 0.8)  # hồng tím: không trùng cỏ, vạch trắng, cột cam / xanh hay thân vịt
CAM_W, CAM_H = (int(x) for x in os.environ.get("DRILL_CAM", "160x120").split("x"))  # lúc train; DRILL_CAM=WxH để đổi
VIEW_W, VIEW_H = 640, 480  # lúc xem (play_mode): ít sân nên render nét không tốn
CAM_PATH = "{ENV_REGEX_NS}/Robot/trunk_base/DuckCam"
CAM_OFFSET = (0.08, 0.0, 0.02)  # m trong khung thân trunk_base: trước ngực (cao hơn thì thấy chính đầu vịt)
CAM_PITCH_DEG = 15.0  # chúc xuống để thấy bóng sát chân
CAM_ROT = (0.0, math.sin(math.radians(CAM_PITCH_DEG) / 2), 0.0, math.cos(math.radians(CAM_PITCH_DEG) / 2))  # xyzw
DRIBBLE_M = 0.5  # m rê bóng trước khi được sút
DRIBBLE_RADIUS = 0.15  # m: tâm thân vịt cách tâm bóng trong khoảng này coi như đang giữ bóng
UNSEEN_MAX_S = 3.0


def _drill_state(env):
    """Trạng thái rê bóng dùng chung giữa quan sát và phần thưởng (quan sát được dựng trước phần thưởng)."""
    if not hasattr(env, "drill_dist"):
        n = env.num_envs
        env.drill_dist = torch.zeros(n, device=env.device)
        env.drill_done = torch.zeros(n, dtype=torch.bool, device=env.device)
        env.drill_newly = torch.zeros(n, dtype=torch.bool, device=env.device)
        env.drill_kicks = torch.zeros(n, device=env.device)


def _kick_mode(env):
    term = env.action_manager.get_term("joint_pos")
    return term.mode == soccer_rl.HighLevelVelocityAction.KICK


# --- camera: bóng ở đâu ----------------------------------------------------------------------------


class ball_camera(ManagerTermBase):
    """Bóng nhìn từ vịt qua camera RGB: (vị trí 2, vận tốc 2 trong khung thân, đang thấy, thời gian mất dấu / 3 s).

    Tìm điểm ảnh màu bóng, lấy trọng tâm đốm, chiếu tia từ camera (tư thế camera = IMU + động học) xuống mặt phẳng
    ngang ở độ cao tâm bóng. Không thấy thì giữ vị trí nhớ (trên sân) và vận tốc 0.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.est = torch.zeros(n, 2, device=self.device)  # vị trí bóng ước lượng, khung sân
        self.vel = torch.zeros(n, 2, device=self.device)
        self.seen = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.unseen = torch.full((n,), UNSEEN_MAX_S, device=self.device)
        self.found = torch.zeros(n, dtype=torch.bool, device=self.device)  # đã thấy bóng ít nhất một lần trong lượt
        self.u = self.v = None  # toạ độ điểm ảnh, dựng theo kích thước ảnh đầu tiên
        self.robot = env.scene["robot"]
        self.body = self.robot.find_bodies("trunk_base")[0][0]
        self.offset = torch.tensor(CAM_OFFSET, device=self.device).expand(n, 3)
        self.rot = torch.tensor(CAM_ROT, device=self.device).expand(n, 4)

    def _follow_body(self, env):
        """Newton không cập nhật khung USD con của vịt, nên tự đặt camera theo thân mỗi bước; ảnh bước sau được chụp
        từ tư thế này (trễ một bước chiến thuật). Phép chiếu tia dùng đúng tư thế camera lúc chụp (cam.data)."""
        pos = self.robot.data.body_pos_w.torch[:, self.body]
        quat = self.robot.data.body_quat_w.torch[:, self.body]
        env.scene["duck_cam"].set_world_poses(
            pos + quat_apply(quat, self.offset), quat_mul(quat, self.rot), convention="world"
        )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.vel[env_ids] = 0.0
        self.seen[env_ids] = False
        self.unseen[env_ids] = UNSEEN_MAX_S
        self.found[env_ids] = False

    def __call__(self, env, min_pixels: int = 2):
        cam = env.scene["duck_cam"]
        rgb = cam.data.output["rgb"].torch[..., :3].float()
        if self.u is None or self.u.shape != rgb.shape[1:3]:
            h, w = rgb.shape[1:3]
            self.v, self.u = torch.meshgrid(
                torch.arange(h, device=self.device, dtype=torch.float32) + 0.5,
                torch.arange(w, device=self.device, dtype=torch.float32) + 0.5,
                indexing="ij",
            )
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        mask = (r > 110) & (b > 90) & (g < 0.55 * torch.minimum(r, b))
        count = mask.sum((1, 2)).float()
        hit = count >= min_pixels
        w = mask.float() / count.clamp_min(1.0)[:, None, None]
        u, v = (w * self.u).sum((1, 2)), (w * self.v).sum((1, 2))
        k = cam.data.intrinsic_matrices.torch
        ray = torch.stack(((u - k[:, 0, 2]) / k[:, 0, 0], (v - k[:, 1, 2]) / k[:, 1, 1], torch.ones_like(u)), dim=-1)
        ray = quat_apply(cam.data.quat_w_ros.torch, ray)
        origin = cam.data.pos_w.torch
        t = (env.scene.env_origins[:, 2] + BALL_R - origin[:, 2]) / ray[:, 2].clamp(max=-1e-4)
        ok = hit & (ray[:, 2] < -1e-3) & (t > 0) & (t < 5.0)
        meas = (origin + t[:, None] * ray)[:, :2] - env.scene.env_origins[:, :2]

        dt = env.step_dt
        both = ok & self.seen  # hai khung liền đều thấy: cập nhật vận tốc
        self.vel = torch.where(both[:, None], 0.5 * self.vel + 0.5 * (meas - self.est) / dt, torch.where(ok[:, None], self.vel, 0.0 * self.vel))
        self.est = torch.where(ok[:, None], meas, self.est)
        self.seen = ok
        self.found |= ok
        self.unseen = torch.where(ok, torch.zeros_like(self.unseen), (self.unseen + dt).clamp(max=UNSEEN_MAX_S))

        self._follow_body(env)
        pos, yaw = soccer_rl._robot(env)
        # Chưa thấy bóng lần nào trong lượt: không có gì để nhớ, vị trí bóng = vị trí vịt.
        est = torch.where(self.found[:, None], self.est, pos)
        return torch.cat(
            (
                soccer_rl._to_body(est - pos, yaw),
                soccer_rl._to_body(self.vel, yaw),
                self.seen.float().unsqueeze(-1),
                (self.unseen / UNSEEN_MAX_S).unsqueeze(-1),
            ),
            dim=-1,
        )


# --- rê bóng, sút --------------------------------------------------------------------------------


class dribble(ManagerTermBase):
    """Quãng rê bóng mới trong bước này (m). Ghi env.drill_dist, env.drill_done, env.drill_newly cho các khối khác."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        _drill_state(env)
        self.prev = torch.zeros(n, 2, device=self.device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._env.drill_dist[env_ids] = 0.0
        self._env.drill_done[env_ids] = False
        self._env.drill_newly[env_ids] = False
        self.fresh[env_ids] = True

    def __call__(self, env, radius: float, required: float):
        ball, _ = soccer_rl._ball(env)
        pos, _ = soccer_rl._robot(env)
        step = torch.linalg.norm(ball - self.prev, dim=-1).clamp(max=0.05)
        self.prev = ball.clone()
        close = torch.linalg.norm(ball - pos, dim=-1) < radius
        inc = torch.where(close & ~_kick_mode(env) & ~self.fresh & ~env.drill_done, step, torch.zeros_like(step))
        self.fresh[:] = False
        env.drill_dist += inc
        env.drill_newly = (env.drill_dist >= required) & ~env.drill_done
        env.drill_done |= env.drill_newly
        return inc


def dribble_complete(env):
    return env.drill_newly.float()


class shot_on_target(ManagerTermBase):
    """1 khi cú sút vừa xong mà bóng lăn đủ nhanh về phía giữa hai cột (đã rê đủ). Ghi env.drill_kicks: số cú sút
    vừa bắt đầu (để phạt sút bừa)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev_kick = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        _drill_state(env)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self.prev_kick[env_ids] = False

    def __call__(self, env, min_speed: float):
        term = env.action_manager.get_term("joint_pos")
        env.drill_kicks = term.kick_started.float()
        term.kick_started[:] = False
        kicking = _kick_mode(env)
        ended = self.prev_kick & ~kicking
        self.prev_kick = kicking
        ball, vel = soccer_rl._ball(env)
        t = (GOAL_LINE - ball[:, 0]) / vel[:, 0].clamp_min(1e-3)
        y_at = ball[:, 1] + vel[:, 1] * t
        on_target = (vel[:, 0] > 0) & (torch.linalg.norm(vel, dim=-1) > min_speed) & (y_at.abs() < GOAL_HALF_W)
        return (ended & on_target & env.drill_done).float()


def kick_started(env):
    return env.drill_kicks


def goal_after_dribble(env):
    return (soccer_rl.ball_crossed(env, GOAL_LINE, GOAL_HALF_W) & env.drill_done).float()


def near_ball_until_dribbled(env, std: float):
    return soccer_rl.near_ball(env, std) * (~env.drill_done).float()


def ball_to_goal_after_dribble(env):
    return soccer_rl.ball_velocity_to_goal(env, FIELD_X) * env.drill_done.float()


def is_down(env):
    term = env.action_manager.get_term("joint_pos")
    return (term.mode == soccer_rl.HighLevelVelocityAction.DOWN).float()


def drill_state(env):
    """Tiến độ rê bóng (0..1), đã rê đủ chưa, đang sút, đang ngã."""
    _drill_state(env)
    term = env.action_manager.get_term("joint_pos")
    return torch.stack(
        (
            (env.drill_dist / DRIBBLE_M).clamp(max=1.0),
            env.drill_done.float(),
            (term.mode == soccer_rl.HighLevelVelocityAction.KICK).float(),
            (term.mode == soccer_rl.HighLevelVelocityAction.DOWN).float(),
        ),
        dim=-1,
    )


# --- cấu hình --------------------------------------------------------------------------------------


@configclass
class ActionsCfg:
    joint_pos = soccer_rl.HighLevelVelocityActionCfg(
        asset_name="robot",
        policy_path=VELSTAND,
        low_level_decimation=LOW_LEVEL.decimation,
        low_level_actions=copy.deepcopy(LOW_LEVEL.actions.joint_pos),
        low_level_observations=copy.deepcopy(LOW_LEVEL.observations.policy),
        getup=True,
        kick_policy_paths=KICKS,
        debug_vis=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        robot = ObsTerm(func=soccer_rl.robot_on_field)
        robot_vel = ObsTerm(func=soccer_rl.robot_lin_vel_b)
        ball = ObsTerm(func=ball_camera)
        goal = ObsTerm(func=soccer_rl.goal_in_robot_frame, params={"goal_x": FIELD_X})
        own_goal = ObsTerm(func=soccer_rl.goal_in_robot_frame, params={"goal_x": -FIELD_X})
        drill = ObsTerm(func=drill_state)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        ball_true = ObsTerm(func=soccer_rl.ball_in_robot_frame)
        ball_field = ObsTerm(func=soccer_rl.ball_on_field)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    # Thứ tự quan trọng: shot_on_target đọc trạng thái rê bóng trước khi dribble cập nhật bước này.
    shot = RewTerm(func=shot_on_target, weight=30.0, params={"min_speed": 0.4})
    kick = RewTerm(func=kick_started, weight=-0.5)  # sút bừa
    dribble = RewTerm(func=dribble, weight=20.0, params={"radius": DRIBBLE_RADIUS, "required": DRIBBLE_M})
    dribbled = RewTerm(func=dribble_complete, weight=20.0)
    scored = RewTerm(func=goal_after_dribble, weight=100.0)
    own_goal = RewTerm(
        func=soccer_rl.ball_crossed, weight=-50.0, params={"goal_line_x": -GOAL_LINE, "half_width": GOAL_HALF_W}
    )
    near_ball = RewTerm(func=near_ball_until_dribbled, weight=0.1, params={"std": 0.3})
    ball_to_goal = RewTerm(func=ball_to_goal_after_dribble, weight=2.0)
    down = RewTerm(func=is_down, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    scored = DoneTerm(func=soccer_rl.ball_crossed, params={"goal_line_x": GOAL_LINE, "half_width": GOAL_HALF_W})
    own_goal = DoneTerm(func=soccer_rl.ball_crossed, params={"goal_line_x": -GOAL_LINE, "half_width": GOAL_HALF_W})


@configclass
class MicroDuckSoccerDrillEnvCfg(MicroDuckSoccerScoreEnvCfg):
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 25.0
        self.sim.use_newton_actuators = True
        # Thân va chạm toàn phần để ngã và tự đứng dậy thật (như trận đồng đội).
        self.scene.robot = MICRODUCK_ALLCOLLISIONS_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.sim.physics.solver_cfg.nconmax = 112
        self.sim.physics.solver_cfg.njmax = 8 * 112
        self.scene.ball = ball_cfg(BALL_R, BALL_MASS, BALL_COLOR)
        self.scene.duck_cam = CameraCfg(
            prim_path=CAM_PATH,
            update_period=self.decimation * self.sim.dt,  # một ảnh mỗi bước chiến thuật (10 Hz)
            offset=CameraCfg.OffsetCfg(pos=CAM_OFFSET, rot=CAM_ROT, convention="world"),
            spawn=sim_utils.PinholeCameraCfg(focal_length=8.8, horizontal_aperture=20.955, clipping_range=(0.02, 10.0)),
            data_types=["rgb"],
            width=CAM_W,
            height=CAM_H,
        )
        # Renderer Newton nhân thẳng cường độ đèn vào màu: đèn trời 750 (dành cho RTX) làm ảnh trắng xoá.
        # Trời dịu + một đèn mặt trời xiên để có sáng tối và bóng đổ.
        self.scene.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=0.45, color=(0.9, 0.9, 1.0))
        )
        self.scene.sun = AssetBaseCfg(
            prim_path="/World/sun",
            spawn=sim_utils.DistantLightCfg(intensity=0.8, color=(1.0, 0.97, 0.9)),
            init_state=AssetBaseCfg.InitialStateCfg(rot=(0.25, 0.25, 0.0, 0.933)),
        )
        # Bóng và vịt xuất hiện ngẫu nhiên khắp sân (cách thành 0,2 m).
        mx, my = FIELD_X - 0.2, FIELD_Y - 0.2
        self.events.reset_ball = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": {"x": (-mx, mx), "y": (-my, my)}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("ball")},
        )
        self.events.reset_base.params["pose_range"] = {
            "x": (-mx, mx), "y": (-my, my), "z": (-0.005, 0.005), "yaw": (-math.pi, math.pi)
        }

    def play_mode(self):
        super().play_mode()
        self.scene.duck_cam.width, self.scene.duck_cam.height = VIEW_W, VIEW_H
        # Cổng thứ hai (8081 trong container): ảnh camera mà bộ não dùng để tìm bóng, của sân 0.
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
        from isaaclab_visualizers.viser.viser_visualizer_cfg import ViserBackendCfg

        self.sim.visualizer_cfgs = [
            VisualizerCfg(backend=ViserBackendCfg(port=8080)),
            VisualizerCfg(
                backend=ViserBackendCfg(port=8081),
                streaming_view=True,
                streaming_sensor_prim_path=CAM_PATH,
                streaming_envs=[0],
            ),
        ]
