"""Bài đá bóng 1 vịt "sát robot thật" (kế hoạch GĐ1): não chiến thuật chỉ thấy những gì MicroDuck thật có.

Khác các bài drill / shoot / dribble:
  - tầng dưới là bộ não chính thức Pollen v10 (policies/pollen_v10: velstand = v7, kick trái / phải);
  - lệnh tới tầng dưới đi qua hành vi runtime của Pollen (pollen_runtime.py): dải lệnh velstand, lọc EMA 0,2, trễ 20-40 ms,
    đầu nhìn theo bóng hoặc khung thành, luật sút ở điểm sút (đứng chờ 0,6 s, sút 0,5 s, nghỉ 2,5 s);
  - mắt và trí nhớ (perception.py): camera ở đầu (62° hoặc 85°), bóng tím và cột khung thành vàng (tấn công) / xanh (nhà),
    ước lượng bằng odometry có trôi. Não không thấy vị trí thật; critic thì thấy;
  - lượt 120 s, bóng và vịt ngẫu nhiên khắp sân 3 x 2 m.
Hai biến thể: Real (mô hình cảm biến, không render, để train) và RealCam (render ảnh camera ở đầu, chạy bản chép ball.rs,
để kiểm định). RealCam: REAL_CAM_HFOV=62|85 chọn góc nhìn.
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
from isaaclab.sensors import CameraCfg
from isaaclab.utils.configclass import configclass

from . import soccer_rl
from .drill_env_cfg import MicroDuckSoccerDrillEnvCfg, TerminationsCfg, is_down
from .perception import (
    BALL_R,
    GRID_H,
    GRID_W,
    HFOV_DEG,
    MAX_RANGE_M,
    MEMORY_S,
    CameraRig,
    Estimator,
    SensorModel,
    detect_ball,
    detect_posts,
)
from .pollen_runtime import PollenRuntimeAction, PollenRuntimeActionCfg
from .soccer_env_cfg import FIELD_X, GOAL_HALF_W, WHITE, field_layout
from .soccer_score_env_cfg import GOAL_LINE, LOW_LEVEL, MicroDuckSoccerScoreEnvCfg

POLLEN_V10 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "policies", "pollen_v10")
VELSTAND_V10 = os.path.join(POLLEN_V10, "velstand.pt")
KICKS_V10 = (os.path.join(POLLEN_V10, "ball_kick_left.pt"), os.path.join(POLLEN_V10, "ball_kick_right.pt"))
YELLOW, BLUE = (1.0, 0.85, 0.05), (0.10, 0.35, 0.95)
GOAL_MEMORY_S = 20.0  # tư thế sân trôi theo odometry; quá lâu không thấy cột thì coi như không biết
CAM_PATH = "{ENV_REGEX_NS}/Robot/trunk_base/HeadCam"


def _pose(env, name: str = "robot"):
    """Vị trí (x, y) trong sân và hướng của vịt name."""
    robot = env.scene[name]
    return robot.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2], robot.data.heading_w.torch


class perceive(ManagerTermBase):
    """Khối quan sát "ball" (khối đầu tiên của nhóm policy): mỗi bước chiến thuật chạy mắt và trí nhớ của một vịt, gắn vào
    khối hành động của vịt đó (và env.perception với vịt "robot") rồi trả phần bóng: vị trí (2) và vận tốc (2) trong khung
    thân, thấy ở bước này, thời gian mất dấu / 3 s. Tham số robot / action / mirror cho trận 1 đấu 1 (match_env_cfg.py):
    vịt nào, khối hành động nào, và mirror = khung xanh (-x) là khung tấn công.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.robot_name = cfg.params.get("robot", "robot")
        self.action_name = cfg.params.get("action", "joint_pos")
        self.camera = "head_cam" in env.scene.sensors
        self.hfov_choices = (float(os.environ.get("REAL_CAM_HFOV", "62")),) if self.camera else HFOV_DEG
        if not self.camera and "hfov_choices" in cfg.params:  # bài RealV3e: (72, 85), camera thật face-board-v1 và duck-sim
            self.hfov_choices = tuple(cfg.params["hfov_choices"])
        self.rig = CameraRig(env, n, self.device, self.robot_name)
        self.rig.pitch_offset_range = tuple(cfg.params.get("pitch_offset_range", (0.0, 0.0)))  # bài RealV2: (-3, 1)
        self.model = SensorModel(self.rig)
        self.model.edge_partial = bool(cfg.params.get("edge_partial", False))  # bài RealV3e: bóng cắt mép ảnh vẫn thấy
        self.est = Estimator(n, self.device, FIELD_X)
        self.oracle_gaze = False  # check_real.py: đầu nhìn theo bóng thật để đo sai số ở mọi khoảng cách
        posts = [(FIELD_X, -GOAL_HALF_W), (FIELD_X, GOAL_HALF_W), (-FIELD_X, -GOAL_HALF_W), (-FIELD_X, GOAL_HALF_W)]
        if cfg.params.get("mirror", False):  # khung tấn công (hai cột đầu) là khung xanh ở -x
            posts = [(-x, -y) for x, y in posts]
        self.posts = torch.tensor([(x, y, 0.0) for x, y in posts], device=self.device)
        self.ball_obs = torch.zeros(n, 6, device=self.device)
        self.goal_obs = torch.zeros(n, 6, device=self.device)
        self.odom_obs = torch.zeros(n, 3, device=self.device)
        self.last = {}  # đo được ở bước này (để kiểm định)
        self.rig.reset(slice(None), self.hfov_choices)
        if self.action_name == "joint_pos":
            env.perception = self
        env.action_manager.get_term(self.action_name).perception = self
        if self.camera:
            # Camera ở đầu phải theo đầu sát lúc chụp: đặt trễ một bước chiến thuật (0,1 s) thì khi đầu quay nhanh, chỗ đặt
            # camera cũ đã nằm trong vỏ đầu. Tầng hành động gọi hàm này ở nhịp tầng dưới (trễ tối đa 20 ms).
            def follow():
                cam_pos, cam_quat = self.rig.pose()
                env.scene["head_cam"].set_world_poses(cam_pos, cam_quat, convention="world")

            env.action_manager.get_term(self.action_name).camera_hook = follow

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.rig.reset(ids, self.hfov_choices)
        self.est.reset(ids)

    def __call__(self, env, pitch_offset_range=(0.0, 0.0), hfov_choices=HFOV_DEG, edge_partial=False, robot="robot",
                 action="joint_pos", mirror=False):  # tham số đã đọc lúc dựng
        dt = env.step_dt
        origin = env.scene.env_origins
        robot = env.scene[self.robot_name]
        pos, yaw = _pose(env, self.robot_name)
        robot_w = pos + origin[:, :2]
        self.odom_obs = self.est.step_odometry(
            robot.data.root_lin_vel_b.torch[:, :2], robot.data.root_ang_vel_b.torch[:, 2], dt
        )
        cam_pos, cam_quat = self.rig.pose()
        ball_w = env.scene["ball"].data.root_pos_w.torch
        posts_w = self.posts.unsqueeze(0) + origin.unsqueeze(1)
        if self.camera:
            cam = env.scene["head_cam"]
            img = cam.data.output["rgb"].torch[..., :3]
            step = max(1, img.shape[2] // GRID_W)  # mediad lấy một mẫu mỗi ô; ảnh to hơn lưới thì lấy cách đều
            img = img[:, ::step, ::step]
            shot_pos, shot_quat = cam.data.pos_w.torch, cam.data.quat_w_world.torch  # tư thế lúc chụp ảnh này
            u, v, _, seen = detect_ball(img)
            ball_xy, ok = self.rig.ray_to_plane(u, v, shot_pos, shot_quat, origin[:, 2] + BALL_R, self.model.jitter)
            ball_xy = ball_xy[:, :2]
            seen = seen & ok & (torch.linalg.norm(ball_xy - robot_w, dim=-1) <= MAX_RANGE_M)
            post_xy, post_seen = [], []
            for color in ("yellow", "blue"):
                pix, got = detect_posts(img, color)
                for j in range(2):
                    xy, ok = self.rig.ray_to_plane(pix[:, j, 0], pix[:, j, 1], shot_pos, shot_quat, origin[:, 2], self.model.jitter)
                    post_xy.append(xy[:, :2])
                    post_seen.append(got[:, j] & ok)
            post_xy, post_seen = torch.stack(post_xy, 1), torch.stack(post_seen, 1)
            model_xy, model_seen = self.model.ball(ball_w, robot_w, cam_pos, cam_quat, origin[:, 2] + BALL_R)
            shot_u, shot_v, shot_depth = self.rig.project(ball_w, shot_pos, shot_quat)
            self.last = {"model_xy": model_xy - origin[:, :2], "model_seen": model_seen, "img": img,
                         "shot_uv": torch.stack((shot_u, shot_v, shot_depth), -1)}
        else:
            ball_xy, seen = self.model.ball(ball_w, robot_w, cam_pos, cam_quat, origin[:, 2] + BALL_R)
            post_xy, post_seen = self.model.posts(posts_w, robot_w, cam_pos, cam_quat, origin[:, 2])
            self.last = {}
        e = self.est
        ball_b = soccer_rl._to_body(ball_xy - robot_w, yaw)
        e.see_ball(ball_b, seen, dt)
        rel_posts = torch.stack([soccer_rl._to_body(post_xy[:, j] - robot_w, yaw) for j in range(4)], 1)
        # Những gì robot thật có ở bước này (check_intent.py đưa cho intent client): tư thế odometry, bóng và cột trong khung thân.
        self.last.update(ball_xy=ball_xy - origin[:, :2], seen=seen, ball_true=ball_w[:, :2] - origin[:, :2], ball_b=ball_b,
                         posts_b=rel_posts, posts_seen=post_seen, odom=e.odom.clone())
        e.see_goal(rel_posts[:, 0:2], post_seen[:, 0:2], attack=True)
        e.see_goal(rel_posts[:, 2:4], post_seen[:, 2:4], attack=False)

        c, s = torch.cos(e.odom[:, 2]), torch.sin(e.odom[:, 2])
        known = (e.ball_age < MEMORY_S).unsqueeze(-1)
        ball_vel_b = torch.stack((c * e.ball_vel[:, 0] + s * e.ball_vel[:, 1], -s * e.ball_vel[:, 0] + c * e.ball_vel[:, 1]), -1)
        self.ball_obs = torch.cat(
            (
                torch.where(known, e.to_body(e.ball), torch.zeros_like(e.ball)),
                torch.where(known, ball_vel_b, torch.zeros_like(ball_vel_b)),
                seen.float().unsqueeze(-1),
                (e.ball_age / MEMORY_S).clamp(max=1.0).unsqueeze(-1),
            ),
            -1,
        )
        g_known = (e.goal_age < GOAL_MEMORY_S).unsqueeze(-1)
        axis_b = torch.stack((c * e.axis[:, 0] + s * e.axis[:, 1], -s * e.axis[:, 0] + c * e.axis[:, 1]), -1)
        goal_now = post_seen[:, 0:2].all(1) | post_seen[:, 2:4].all(1)
        self.goal_obs = torch.cat(
            (
                torch.where(g_known, e.to_body(e.goal), torch.zeros_like(e.goal)),
                torch.where(g_known, axis_b, torch.zeros_like(axis_b)),
                goal_now.float().unsqueeze(-1),
                (e.goal_age / GOAL_MEMORY_S).clamp(max=1.0).unsqueeze(-1),
            ),
            -1,
        )
        term = env.action_manager.get_term(self.action_name)
        env.drill_kicks = term.kicks_started.clone()  # eval_soccer.py đếm cú sút qua tên này
        term.kicks_started.zero_()
        return self.ball_obs

    # --- cho tầng hành động (pollen_runtime.py) ---

    def kick_view(self, heading_deg: float):
        e = self.est
        rel = e.to_body(e.ball)
        to_goal = e.to_body(e.goal) - rel
        facing = (e.goal_age < GOAL_MEMORY_S) & (torch.atan2(to_goal[:, 1], to_goal[:, 0]).abs() <= math.radians(heading_deg))
        if heading_deg >= 180.0:  # không đòi hướng khung (chế độ đá bóng gốc của Pollen): sút cả khi chưa biết khung ở đâu
            facing = torch.ones_like(facing)
        return rel, e.ball_age < 0.35, facing

    def shot_view(self, half_w: float, bias_left_deg: float, bias_right_deg: float, memory_s: float = 0.35,
                  slope_left: float = 0.0, slope_right: float = 0.0, side_y: float = 0.042):
        """Nếu sút ngay bây giờ, đường bóng có vào khung tấn công (theo ước lượng) không: hướng thân cộng độ lệch của chân sẽ
        dùng (bóng bên trái → chân trái), cắt vạch khung cách tâm khung không quá half_w. Độ lệch đổi slope_* độ mỗi cm bóng
        lệch ra ngoài so với side_y (check_pollen.py --test kick --grid: bóng lệch ra ngoài thì bóng bay ra ngoài). Trả bóng
        trong khung thân, thấy trong memory_s giây gần nhất (bóng sát chân thì camera không thấy), vào khung."""
        e = self.est
        rel, goal = e.to_body(e.ball), e.to_body(e.goal)
        c, s = torch.cos(e.odom[:, 2]), torch.sin(e.odom[:, 2])
        axis = torch.stack((c * e.axis[:, 0] + s * e.axis[:, 1], -s * e.axis[:, 0] + c * e.axis[:, 1]), -1)
        out_cm = (rel[:, 1].abs() - side_y) * 100.0
        bias = torch.where(rel[:, 1] >= 0, math.radians(bias_left_deg) + math.radians(slope_left) * out_cm,
                           math.radians(bias_right_deg) + math.radians(slope_right) * out_cm)
        d = torch.stack((torch.cos(bias), torch.sin(bias)), -1)
        along = (d * axis).sum(-1)
        t = ((goal - rel) * axis).sum(-1) / along.clamp_min(1e-3)
        miss = rel + t.unsqueeze(-1) * d - goal
        lateral = -miss[:, 0] * axis[:, 1] + miss[:, 1] * axis[:, 0]
        on = (e.goal_age < GOAL_MEMORY_S) & (along > 0.2) & (t > 0) & (lateral.abs() <= half_w)
        return rel, e.ball_age < memory_s, on

    def gaze_view(self, goal_mode):
        e = self.est
        ball, ball_known = e.to_body(e.ball), e.ball_age < MEMORY_S
        if self.oracle_gaze:
            pos, yaw = soccer_rl._robot(self._env)
            ball, ball_known = soccer_rl._to_body(soccer_rl._ball(self._env)[0] - pos, yaw), torch.ones_like(ball_known)
        goal, goal_known = e.to_body(e.goal), e.goal_age < GOAL_MEMORY_S
        target = torch.where(goal_mode.unsqueeze(-1), goal, ball)
        known = torch.where(goal_mode, goal_known, ball_known)
        height = torch.where(goal_mode, torch.full_like(e.ball_age, 0.12), torch.full_like(e.ball_age, BALL_R))
        return target, known, height


def ball_obs(env, action: str = "joint_pos"):
    return env.action_manager.get_term(action).perception.ball_obs


def goal_obs(env, action: str = "joint_pos"):
    """Tâm khung thành tấn công (2) và hướng trục +x của sân (2) trong khung thân, thấy cột ở bước này, thời gian / 20 s."""
    return env.action_manager.get_term(action).perception.goal_obs


def odom_obs(env, action: str = "joint_pos"):
    """Vận tốc thân đo được (vx, vy, wz), có sai tỷ lệ và nhiễu như odometry."""
    return env.action_manager.get_term(action).perception.odom_obs


def head_state(env, action: str = "joint_pos"):
    term = env.action_manager.get_term(action)
    return term.head_cmd[:, 1:3] / torch.tensor((1.1, 1.4), device=env.device)


def term_last_action(env, action: str = "joint_pos"):
    """Hành động trước của riêng khối action (bằng mdp.last_action khi bài chỉ có một khối)."""
    am, start = env.action_manager, 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        if name == action:
            return am.action[:, start : start + dim]
        start += dim
    raise KeyError(action)


def skill_state(env, action: str = "joint_pos"):
    """Đang đứng chờ hoặc đang sút, thời gian nghỉ còn lại (0..1), đang ngã."""
    t = env.action_manager.get_term(action)
    busy = (t.mode == PollenRuntimeAction.PREP) | (t.mode == PollenRuntimeAction.READY) | (t.mode == t.KICK)
    rest = ((t.kick_ready_at - t.clock) / (t.cfg.kick_s + t.cfg.kick_cooldown_s)).clamp(0.0, 1.0)
    return torch.stack((busy.float(), rest, (t.mode == t.DOWN).float()), -1)


def true_ball(env):
    pos, yaw = soccer_rl._robot(env)
    ball, vel = soccer_rl._ball(env)
    return torch.cat((soccer_rl._to_body(ball - pos, yaw), soccer_rl._to_body(vel, yaw)), -1)


def true_goal(env):
    pos, yaw = soccer_rl._robot(env)
    goal = torch.tensor((FIELD_X, 0.0), device=env.device).expand_as(pos)
    return torch.cat((soccer_rl._to_body(goal - pos, yaw), torch.stack((torch.cos(yaw), -torch.sin(yaw)), -1)), -1)


@configclass
class ActionsCfg:
    joint_pos = PollenRuntimeActionCfg(
        asset_name="robot",
        policy_path=VELSTAND_V10,
        low_level_decimation=LOW_LEVEL.decimation,
        low_level_actions=copy.deepcopy(LOW_LEVEL.actions.joint_pos),
        low_level_observations=copy.deepcopy(LOW_LEVEL.observations.policy),
        kick_policy_paths=KICKS_V10,
        debug_vis=False,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        ball = ObsTerm(func=perceive)  # phải đứng đầu: chạy mắt và trí nhớ cho các khối sau
        goal = ObsTerm(func=goal_obs)
        odom = ObsTerm(func=odom_obs)
        head = ObsTerm(func=head_state)
        skill = ObsTerm(func=skill_state)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        ball = ObsTerm(func=ball_obs)
        goal = ObsTerm(func=goal_obs)
        odom = ObsTerm(func=odom_obs)
        head = ObsTerm(func=head_state)
        skill = ObsTerm(func=skill_state)
        last_action = ObsTerm(func=mdp.last_action)
        ball_true = ObsTerm(func=true_ball)
        goal_true = ObsTerm(func=true_goal)
        robot = ObsTerm(func=soccer_rl.robot_on_field)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


def reset_set_piece(env, env_ids, prob: float, ball_dist=(0.3, 1.0), ball_y=(-0.3, 0.3), behind=(0.15, 0.45), yaw_noise=0.35):
    """Bài RealV3f: một phần (prob) các lượt bắt đầu như đá phạt: bóng đứng yên cách vạch khung tấn công ball_dist m, vịt sau
    bóng behind m trên đường từ khung qua bóng, quay về khung (± yaw_noise rad). Chạy sau reset_ball và reset_base."""
    import isaaclab.utils.math as math_utils

    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)
    pick = env_ids[torch.rand(len(env_ids), device=env.device) < prob]
    k = len(pick)
    if k == 0:
        return
    dev = env.device

    def u(lo_hi):
        return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(k, device=dev)

    bx, by = FIELD_X - u(ball_dist), u(ball_y)
    to_goal = torch.stack((FIELD_X - bx, -by), -1)
    to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True)
    back = u(behind)
    origins = env.scene.env_origins[pick]
    ball = env.scene["ball"]
    pose = ball.data.default_root_pose.torch[pick].clone()
    pose[:, :3] += origins
    pose[:, 0] += bx
    pose[:, 1] += by
    ball.write_root_pose_to_sim_index(root_pose=pose, env_ids=pick)
    ball.write_root_velocity_to_sim_index(root_velocity=torch.zeros(k, 6, device=dev), env_ids=pick)
    robot = env.scene["robot"]
    pose = robot.data.default_root_pose.torch[pick].clone()
    pose[:, :3] += origins
    pose[:, 0] += bx - to_goal[:, 0] * back
    pose[:, 1] += by - to_goal[:, 1] * back
    yaw = torch.atan2(to_goal[:, 1], to_goal[:, 0]) + (2 * torch.rand(k, device=dev) - 1) * yaw_noise
    zero = torch.zeros(k, device=dev)
    pose[:, 3:7] = math_utils.quat_mul(pose[:, 3:7], math_utils.quat_from_euler_xyz(zero, zero, yaw))
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=pick)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch[pick].clone(), env_ids=pick)


class kick_reward(ManagerTermBase):
    """Thưởng cú sút (bài RealV3). Nhớ mỗi sân đã bao lâu từ lúc bắt đầu cú sút gần nhất (đọc kicks_started của tầng hành
    động ở bước này, trước khi perceive xoá). kind = "goal": 1 khi bóng vào khung tấn công trong window_s sau cú sút;
    kind = "shot": 1 vào lúc 0,6 s sau khi bắt đầu sút nếu bóng lăn nhanh hơn min_speed và đường thẳng của nó cắt miệng
    khung tấn công."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.age = torch.full((env.num_envs,), 1e3, device=env.device)

    def reset(self, env_ids=None):
        self.age[slice(None) if env_ids is None else env_ids] = 1e3

    def __call__(self, env, kind: str, window_s: float = 3.0, min_speed: float = 0.4):
        started = env.action_manager.get_term("joint_pos").kicks_started > 0
        before = self.age.clone()
        self.age.copy_(torch.where(started, torch.zeros_like(self.age), self.age + env.step_dt))
        if kind == "goal":
            scored = soccer_rl.ball_crossed(env, GOAL_LINE, GOAL_HALF_W)
            return (scored & (self.age <= window_s)).float()
        ball, vel = soccer_rl._ball(env)
        check = (before < 0.6) & (self.age >= 0.6)  # bóng vừa rời chân
        ahead = vel[:, 0] > 0.1
        y_at_line = ball[:, 1] + vel[:, 1] / vel[:, 0].clamp_min(0.1) * (GOAL_LINE - ball[:, 0])
        on_target = ahead & (torch.linalg.norm(vel, dim=-1) >= min_speed) & (y_at_line.abs() < GOAL_HALF_W - BALL_R)
        return (check & on_target).float()


@configclass
class RewardsCfg:
    scored = RewTerm(func=soccer_rl.ball_crossed, weight=100.0, params={"goal_line_x": GOAL_LINE, "half_width": GOAL_HALF_W})
    own_goal = RewTerm(func=soccer_rl.ball_crossed, weight=-100.0, params={"goal_line_x": -GOAL_LINE, "half_width": GOAL_HALF_W})
    ball_to_goal = RewTerm(func=soccer_rl.ball_velocity_to_goal, weight=2.0, params={"goal_x": FIELD_X})
    near_ball = RewTerm(func=soccer_rl.near_ball, weight=0.1, params={"std": 0.5})
    down = RewTerm(func=is_down, weight=-1.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.005)
    alive = RewTerm(func=mdp.is_alive, weight=-0.05)


@configclass
class MicroDuckSoccerRealEnvCfg(MicroDuckSoccerDrillEnvCfg):
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 120.0
        self.scene.duck_cam = None
        # Bóng thật chưa rõ khối lượng (Pollen chỉ ghi bóng train 15 g): ±20%; ma sát quanh 0,5 của ball.xml.
        self.events.ball_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("ball"), "mass_distribution_params": (0.8, 1.2), "operation": "scale",
                    "recompute_inertia": True},
        )
        self.events.ball_material = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("ball"), "static_friction_range": (0.3, 0.8),
                    "dynamic_friction_range": (0.3, 0.8), "restitution_range": (0.0, 0.3), "num_buckets": 64},
        )
        for name, cfg in field_layout(
            root="{ENV_REGEX_NS}/Field", visuals=False, goal_colors={1: YELLOW, -1: BLUE}, bar_color=WHITE
        ):
            setattr(self.scene, name, cfg)

    def play_mode(self):
        MicroDuckSoccerScoreEnvCfg.play_mode(self)
        for name, cfg in field_layout(
            root="{ENV_REGEX_NS}/Field", visuals=True, goal_colors={1: YELLOW, -1: BLUE}, bar_color=WHITE
        ):
            setattr(self.scene, name, cfg)


@configclass
class MicroDuckSoccerRealRobotdEnvCfg(MicroDuckSoccerRealEnvCfg):
    """Như bài Real, thêm góc đặt khớp như robotd trên robot thật: tác động × 0,9 khi đi (1,0 khi đứng), lọc đầu 0,5 /
    chân 0,7 (pollen_runtime._shape_targets)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.robotd_targets = True


@configclass
class MicroDuckSoccerRealV2EnvCfg(MicroDuckSoccerRealRobotdEnvCfg):
    """Bản 2 (kế hoạch GĐ4): như RealRobotd, thêm lệch chúc camera mỗi lượt trong -3..+1° (đầu chúc do độ rơ khớp mà
    robotd không thấy; duck-sim đo khoảng -2°, model_2999 mất 13 điểm ở -2°) và phạt phản lưới -150 (ngưỡng G4: <= 2%)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.ball.params = {"pitch_offset_range": (-3.0, 1.0)}
        self.rewards.own_goal.weight = -150.0


@configclass
class RewardsV3Cfg(RewardsCfg):
    goal_after_kick = RewTerm(func=kick_reward, weight=100.0, params={"kind": "goal", "window_s": 3.0})
    shot_on_target = RewTerm(func=kick_reward, weight=20.0, params={"kind": "shot", "min_speed": 0.4})


@configclass
class MicroDuckSoccerRealV3EnvCfg(MicroDuckSoccerRealV2EnvCfg):
    """Bản 3: như RealV2, nhưng não tự xin sút (hành động thứ 5; runtime chỉ còn đòi bóng đúng điểm sút) và được thưởng thêm
    khi sút: +100 nếu bàn đến trong 3 s sau cú sút, +20 cho cú sút có đường bóng hướng vào miệng khung. Cú sút của Pollen
    bay 3,3 m với 1,35 m/s, chân phải lệch ±3°, chân trái lệch đều +12° (check_pollen.py --test kick): đủ để sút thẳng vào
    khung từ khắp sân thay vì rê bóng."""

    rewards: RewardsV3Cfg = RewardsV3Cfg()

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.kick_action = True


@configclass
class MicroDuckSoccerRealV3cEnvCfg(MicroDuckSoccerRealV3EnvCfg):
    """Bản 3c: như RealV3 nhưng điểm sút đặt nơi cú sút của Pollen chạm bóng trong mô phỏng (check_pollen.py --test kick
    --grid): tâm bóng cách thân 0,07–0,11 m, lệch về phía chân sút 0,03–0,06 m thì bóng đi 1,3–1,45 m/s; từ 0,13 m trở ra
    chân trượt hết. Điểm sút của soccer.rs (0,15 ± 0,04 m) phần lớn ngoài tầm chân. Trên robot thật phải đo lại (GĐ5)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.kick_spot = (0.09, 0.042)
        self.actions.joint_pos.kick_tol = (0.025, 0.015)


@configclass
class MicroDuckSoccerRealV3dEnvCfg(MicroDuckSoccerRealV3cEnvCfg):
    """Bản 3d: như RealV3c nhưng sút theo trí nhớ: bóng ở điểm sút (0,09 m) nằm gần như dưới camera nên ít khi thấy; chỉ cần
    đã thấy trong 1,5 s gần nhất (soccer.rs giữ bóng bằng odometry, tới 10 s khi ở gần). Ở 1500 vòng bản 3c sút 0,03 lần/lượt."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.kick_memory_s = 1.5


@configclass
class MicroDuckSoccerRealV3eEnvCfg(MicroDuckSoccerRealV3dEnvCfg):
    """Bản 3e: sút kiểu soccer.rs. Đứng nhìn bóng 0,4 s, chỉ đi tiếp nếu vừa thấy bóng (0,35 s), rồi đầu về giữa 0,6 s mới
    sút (mạng sút của Pollen bắt đầu khi đầu còn cúi thì bóng không đi: check_kicks.py 0/32); mô hình cảm biến thấy cả
    bóng cắt mép ảnh như ball.rs (ở điểm sút 0,09 m ảnh render 85° thấy 100%, mô hình cũ 0%); góc nhìn 72° hoặc 85°
    (duck-sim và camera GC2093 của face-board-v1); bóng lăn có lực cản 0,6–2,0 /s (cú sút đi 0,7–2,2 m; duck-sim 0,6–1,2 m)."""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.ball.params = {"pitch_offset_range": (-3.0, 1.0), "hfov_choices": (72.0, 85.0), "edge_partial": True}
        a = self.actions.joint_pos
        a.prep_look, a.kick_confirm_s, a.ball_damping = True, 0.35, (0.6, 2.0)  # cú sút đi 0,7–2,2 m (duck-sim 0,6–1,2 m)
        a.prep_s, a.ready_s = 0.5, 0.6  # nhìn bóng 0,5 s rồi đầu về giữa 0,6 s (soccer.rs: settle 300 ms, ready 600 ms)
        a.still_m, a.still_window_s = 0.015, 0.2  # bóng phải đứng yên lúc nhìn (check_kicks.py: bóng trôi 6 cm khi chờ)


@configclass
class MicroDuckSoccerRealV3fEnvCfg(MicroDuckSoccerRealV3eEnvCfg):
    """Bản 3f: như RealV3e, nhưng (1) đứng nhìn bóng tới khi bóng nằm yên đúng điểm sút (0,3–1,5 s, như settle của soccer.rs;
    bản 3e đứng đúng 0,5 s và thôi sút 14/17 lần vì bóng còn lăn), (2) bộ ngắm tính hướng bóng theo độ lệch ngang của bóng,
    vùng sút ngang rộng hơn và (3) 30% lượt bắt đầu như đá phạt: bóng đứng yên cách khung 0,3–1 m, vịt sau bóng — nơi sút có
    lợi (bóng duck-sim chỉ lăn 0,6–1,2 m), để não tập sút."""

    def __post_init__(self):
        super().__post_init__()
        a = self.actions.joint_pos
        a.prep_s, a.prep_max_s = 0.3, 1.5
        # Bóng lệch về chân sút 0,022–0,062 m (bản 3e: 0,027–0,057); hướng bóng đổi theo độ lệch (lưới sút, x 0,07–0,09 m):
        # chân trái +7°/cm ra ngoài, chân phải -5,5°/cm.
        a.kick_tol, a.kick_bias_slope = (0.025, 0.02), (7.0, -5.5)
        self.events.set_piece = EventTerm(func=reset_set_piece, mode="reset", params={"prob": 0.3})


@configclass
class MicroDuckSoccerRealV3gEnvCfg(MicroDuckSoccerRealV3fEnvCfg):
    """Bản 3g: như RealV3f, nhưng bóng chịu lực cản lăn giảm tốc đều 0,5–1,5 m/s² (cú sút 1,35 m/s đi 0,6–1,8 m; duck-sim
    0,6–1,2 m) thay cho giảm theo e^(-k t): với kiểu cũ bóng chậm bò mãi, qua được kiểm tra "bóng yên" rồi vẫn trôi 2–3 cm
    trong 0,6 s đầu về giữa, tới lúc sút đã ở mép tầm chân (check_kicks.py, v3f vòng 4200: 49 cú, 8% bóng đi)."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.ball_damping, self.actions.joint_pos.ball_decel = (0.0, 0.0), (0.5, 1.5)


@configclass
class MicroDuckSoccerRealV3hEnvCfg(MicroDuckSoccerRealV3gEnvCfg):
    """Bản 3h: như RealV3g, nhưng lực cản bóng ngẫu nhiên rộng: theo tỉ lệ k 0–1,2 /s cộng giảm tốc đều 0–0,8 m/s². Bóng
    duck-sim (vết trọng tài, bóng lăn tự do) chậm dần theo tỉ lệ ~0,5 /s (0,05–0,15 m/s² ở 0,1–0,4 m/s): bóng đẩy nhẹ lăn
    thêm ~30 cm, còn với lực cản của bản 3g nó dừng sau ~1 cm, nên bản 3g rê bóng kém trong duck-sim (37/55, bản 2 43/55).
    Dải mới chứa cả bóng không cản của bản 2 và bóng duck-sim; sàn thật chưa đo."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.ball_damping, self.actions.joint_pos.ball_decel = (0.0, 1.2), (0.0, 0.8)


@configclass
class MicroDuckSoccerRealCamEnvCfg(MicroDuckSoccerRealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        hfov = math.radians(float(os.environ.get("REAL_CAM_HFOV", "62")))
        focal = 2.0
        self.scene.head_cam = CameraCfg(
            prim_path=CAM_PATH,
            update_period=self.decimation * self.sim.dt,
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
            # Cắt gần 5 cm cho chắc không vẽ mép mỏ hay vỏ đầu (bóng ở điểm sút vẫn cách camera hơn 15 cm).
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal, horizontal_aperture=2 * focal * math.tan(hfov / 2), clipping_range=(0.05, 10.0)
            ),
            data_types=["rgb"],
            width=GRID_W,
            height=GRID_H,
        )
        for name, cfg in field_layout(
            root="{ENV_REGEX_NS}/Field", visuals=True, goal_colors={1: YELLOW, -1: BLUE}, bar_color=WHITE
        ):
            setattr(self.scene, name, cfg)

    def play_mode(self):
        super().play_mode()
        self.scene.head_cam.width, self.scene.head_cam.height = 4 * GRID_W, 4 * GRID_H  # 1280 x 720 như camera thật
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
        from isaaclab_visualizers.viser.viser_visualizer_cfg import ViserBackendCfg

        self.sim.visualizer_cfgs = [
            VisualizerCfg(backend=ViserBackendCfg(port=8080)),
            VisualizerCfg(backend=ViserBackendCfg(port=8081), streaming_view=True, streaming_sensor_prim_path=CAM_PATH, streaming_envs=[0]),
        ]
