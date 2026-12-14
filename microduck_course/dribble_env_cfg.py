"""Rê bóng về khung thành nhanh và chắc hơn, train tiếp từ não shoot (model_4499: rê được, quay mặt về khung).

Chưa dạy sút: bàn thắng do dẫn bóng vào lưới được thưởng đầy đủ. Giữ nguyên quan sát và hành động (não cũ nạp vào
được), chỉ đổi phần thưởng:
  - đã rê đủ dribble_m: thưởng tốc độ bóng lăn về khung khi vịt đang sát bóng (dẫn bóng, không phải đá bóng đi rồi đuổi);
  - đã rê đủ: thưởng giữ bóng sát chân;
  - bàn thắng sau khi rê đủ: +100 như bài drill.
"""

import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils.configclass import configclass

from . import soccer_rl
from .drill_env_cfg import MicroDuckSoccerDrillEnvCfg, goal_after_dribble
from .shoot_env_cfg import RewardsCfg as ShootRewardsCfg, _ball_dist
from .soccer_env_cfg import FIELD_X

CONTROL_RADIUS = 0.2  # m: bóng trong khoảng này coi như vịt đang dẫn bóng


def dribble_to_goal(env):
    """Tốc độ bóng về khung thành (m/s, -1..1) khi vịt đang sát bóng, sau khi đã rê đủ."""
    close = (_ball_dist(env) < CONTROL_RADIUS) & env.drill_done
    return soccer_rl.ball_velocity_to_goal(env, FIELD_X) * close.float()


def keep_ball(env, std: float):
    """Đã rê đủ: gần bóng thì được thưởng (0..1)."""
    return soccer_rl.near_ball(env, std) * env.drill_done.float()


@configclass
class RewardsCfg(ShootRewardsCfg):
    scored = RewTerm(func=goal_after_dribble, weight=100.0)
    dribble_to_goal = RewTerm(func=dribble_to_goal, weight=6.0)
    keep_ball = RewTerm(func=keep_ball, weight=0.5, params={"std": 0.2})


@configclass
class MicroDuckSoccerDribbleEnvCfg(MicroDuckSoccerDrillEnvCfg):
    rewards: RewardsCfg = RewardsCfg()
