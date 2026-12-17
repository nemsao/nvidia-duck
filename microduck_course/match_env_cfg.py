"""Trận 1 đấu 1 giữa hai não bài Real, để xem (match.py): vịt A ở nửa sân -x tấn công khung vàng (+x), vịt B ở nửa sân +x
tấn công khung xanh (-x).

Mỗi vịt có mắt, trí nhớ và runtime Pollen riêng như lúc train (real_env_cfg.perceive, pollen_runtime.PollenRuntimeAction);
mắt của B lấy khung xanh làm khung tấn công nên não của nó vẫn "đá về khung tấn công" như lúc train. Vịt A dùng runtime của
bài RealV3h (não 5 hành động, sút kiểu soccer.rs), vịt B dùng runtime của bài RealV2 (não 4 hành động). Bàn của A là lượt
kết thúc "scored", của B là "own_goal"; sau mỗi bàn cả sân đặt lại như giao bóng: bóng giữa sân, mỗi vịt ở nửa sân nhà.
Hai vịt va chạm toàn thân với nhau và với bóng. Mắt của cả hai như camera GC2093 của face-board-v1 (85°).
"""

import copy

from isaaclab.envs import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.configclass import configclass

from .real_env_cfg import (
    MicroDuckSoccerRealV2EnvCfg,
    MicroDuckSoccerRealV3hEnvCfg,
    goal_obs,
    head_state,
    odom_obs,
    perceive,
    skill_state,
    term_last_action,
)

EYES = {"pitch_offset_range": (0.0, 0.0), "hfov_choices": (85.0,), "edge_partial": True}


def duck_obs(robot: str, action: str, mirror: bool) -> ObsGroup:
    """Quan sát của não một vịt, cùng thứ tự với ObservationsCfg.PolicyCfg của bài Real."""

    @configclass
    class DuckObsCfg(ObsGroup):
        ball = ObsTerm(func=perceive, params={**EYES, "robot": robot, "action": action, "mirror": mirror})
        goal = ObsTerm(func=goal_obs, params={"action": action})
        odom = ObsTerm(func=odom_obs, params={"action": action})
        head = ObsTerm(func=head_state, params={"action": action})
        skill = ObsTerm(func=skill_state, params={"action": action})
        last_action = ObsTerm(func=term_last_action, params={"action": action})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    return DuckObsCfg()


@configclass
class MicroDuckSoccerMatchEnvCfg(MicroDuckSoccerRealV3hEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e5  # trận không hết giờ; mỗi bàn thắng là một lượt
        # Vịt A: runtime của RealV3h; bóng lăn vừa phải, cố định (cú sút 1,35 m/s đi khoảng 1,3 m).
        a = self.actions.joint_pos
        a.ball_damping, a.ball_decel = (0.5, 0.5), (0.3, 0.3)
        # Vịt B: runtime của RealV2 trên robot_b, không cản bóng thêm lần nữa.
        b = copy.deepcopy(MicroDuckSoccerRealV2EnvCfg().actions.joint_pos)
        b.asset_name, b.term_name = "robot_b", "joint_pos_b"
        b.ball_damping, b.ball_decel = (0.0, 0.0), (0.0, 0.0)
        self.actions.joint_pos_b = b
        robot = self.scene.robot
        self.scene.robot_b = robot.replace(
            prim_path="{ENV_REGEX_NS}/RobotB",
            init_state=robot.init_state.replace(pos=(0.8, 0.0, robot.init_state.pos[2]), rot=(0.0, 0.0, 1.0, 0.0)),
        )
        self.sim.physics.solver_cfg.nconmax = 160  # thêm một vịt va chạm toàn thân
        self.sim.physics.solver_cfg.njmax = 8 * 160
        self.observations.policy = duck_obs("robot", "joint_pos", mirror=False)
        self.observations.policy_b = duck_obs("robot_b", "joint_pos_b", mirror=True)
        self.observations.critic = None
        # Giao bóng: bóng giữa sân, A ở nửa -x quay về +x, B ở nửa +x quay về -x.
        self.events.set_piece = None
        self.events.reset_ball.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}
        self.events.reset_base.params["pose_range"] = {
            "x": (-1.0, -0.6), "y": (-0.4, 0.4), "z": (-0.005, 0.005), "yaw": (-0.3, 0.3)
        }
        self.events.reset_robot_b = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.2, 0.2), "y": (-0.4, 0.4), "yaw": (-0.3, 0.3)},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg("robot_b"),
            },
        )
        self.events.reset_robot_b_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": SceneEntityCfg("robot_b")},
        )
