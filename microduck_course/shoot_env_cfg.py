"""Bài rê bóng rồi sút (drill_env_cfg.py), train tiếp từ não đã biết rê bóng để học SÚT.

Não drill gần như không bấm sút (phạt -0,5 mỗi cú sút, còn thưởng chỉ đến khi sút trúng khung sau khi rê đủ, nên
không bao giờ tình cờ tìm ra). Bài này giữ nguyên quan sát và hành động (não cũ nạp vào được), chỉ đổi phần thưởng:
  - chỉ phạt sút khi bóng ở xa (sút vào không khí);
  - thưởng nhỏ khi bắt đầu sút sát bóng, đã rê đủ và đang quay mặt về khung thành;
  - đã rê đủ thì thưởng quay mặt về khung thành khi đứng sát bóng;
  - bàn thắng có sút được thưởng nhiều hơn hẳn bàn đẩy bóng vào.
Kết quả lượt 2026-12-11_01-14-11_shoot (1500 vòng từ model_2999): học được quay mặt về khung (face_goal 0,03 -> 0,10)
nhưng vẫn không sút lần nào: đầu ra "sút" của não cũ nằm quá xa ngưỡng 0,5, nhiễu không vượt qua được.
"""

import torch

from isaaclab.managers import ManagerTermBase
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from . import soccer_rl
from .drill_env_cfg import MicroDuckSoccerDrillEnvCfg, RewardsCfg as DrillRewardsCfg, goal_after_dribble, shot_on_target
from .soccer_env_cfg import FIELD_X, GOAL_HALF_W
from .soccer_score_env_cfg import GOAL_LINE

KICK_RANGE = 0.3  # m: bóng trong khoảng này lúc bắt đầu sút thì coi là sút thật
FACE_COS = 0.7  # cos góc lệch giữa hướng vịt và hướng bóng -> khung thành (~45°)


def _ball_dist(env):
    pos, _ = soccer_rl._robot(env)
    ball, _ = soccer_rl._ball(env)
    return torch.linalg.norm(ball - pos, dim=-1)


def _facing_goal(env):
    """cos góc giữa hướng vịt và hướng từ bóng tới giữa khung thành."""
    _, yaw = soccer_rl._robot(env)
    ball, _ = soccer_rl._ball(env)
    to_goal = torch.stack((FIELD_X - ball[:, 0], -ball[:, 1]), dim=-1)
    to_goal = to_goal / torch.linalg.norm(to_goal, dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cos(yaw) * to_goal[:, 0] + torch.sin(yaw) * to_goal[:, 1]


def kick_far(env):
    """Cú sút vừa bắt đầu mà bóng ở xa."""
    return env.drill_kicks * (_ball_dist(env) > KICK_RANGE).float()


class kick_ready(ManagerTermBase):
    """1 khi bắt đầu sút sát bóng, đã rê đủ, đang quay mặt về khung thành. Ghi env.drill_kicked cho bàn thắng có sút."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        env.drill_kicked = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self._env.drill_kicked[slice(None) if env_ids is None else env_ids] = False

    def __call__(self, env):
        good = (env.drill_kicks > 0) & env.drill_done & (_ball_dist(env) < KICK_RANGE) & (_facing_goal(env) > FACE_COS)
        env.drill_kicked |= good
        return good.float()


def face_goal_with_ball(env):
    """Đã rê đủ và đứng sát bóng: quay mặt về khung thành (0..1)."""
    near = (_ball_dist(env) < KICK_RANGE) & env.drill_done
    return _facing_goal(env).clamp(min=0.0) * near.float()


def goal_after_kick(env):
    return (soccer_rl.ball_crossed(env, GOAL_LINE, GOAL_HALF_W) & env.drill_done & env.drill_kicked).float()


@configclass
class RewardsCfg(DrillRewardsCfg):
    # shot_on_target ghi env.drill_kicks: các khối dùng nó phải đứng sau (thứ tự khai báo = thứ tự tính).
    kick = None
    shot = RewTerm(func=shot_on_target, weight=60.0, params={"min_speed": 0.4})
    scored = RewTerm(func=goal_after_dribble, weight=30.0)  # đẩy bóng vào
    kick_far = RewTerm(func=kick_far, weight=-0.5)
    kick_ready = RewTerm(func=kick_ready, weight=5.0)
    face_goal = RewTerm(func=face_goal_with_ball, weight=0.5)
    scored_kick = RewTerm(func=goal_after_kick, weight=100.0)  # cộng thêm khi bàn thắng có sút


@configclass
class MicroDuckSoccerShootEnvCfg(MicroDuckSoccerDrillEnvCfg):
    rewards: RewardsCfg = RewardsCfg()
