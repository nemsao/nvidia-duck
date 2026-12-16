"""PPO cho tầng chiến thuật đá bóng (đầu vào ~19 số, đầu ra 3 lệnh vận tốc)."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SoccerScorePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32  # 3,2 s mỗi lần thu thập ở 10 Hz
    max_iterations = 1500
    save_interval = 100
    experiment_name = "microduck_soccer_score"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.8, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SoccerDrillPPORunnerCfg(SoccerScorePPORunnerCfg):
    """Bài rê bóng rồi sút, nhìn bằng camera (drill_env_cfg.py)."""

    max_iterations = 3000
    experiment_name = "microduck_soccer_drill"


@configclass
class SoccerShootPPORunnerCfg(SoccerDrillPPORunnerCfg):
    """Học sút (shoot_env_cfg.py): train tiếp từ não drill 160x120 đã biết rê bóng."""

    max_iterations = 1500
    run_name = "shoot"
    resume = True
    load_run = "2026-12-10_17-48-21"
    load_checkpoint = "model_2999.pt"


@configclass
class SoccerDribblePPORunnerCfg(SoccerDrillPPORunnerCfg):
    """Rê bóng về khung nhanh, chắc (dribble_env_cfg.py): train tiếp từ não shoot model_4499."""

    max_iterations = 1500
    run_name = "dribble"
    resume = True
    load_run = "2026-12-11_01-14-11_shoot"
    load_checkpoint = "model_4499.pt"


@configclass
class SoccerRealPPORunnerCfg(SoccerScorePPORunnerCfg):
    """Bài sát robot thật (real_env_cfg.py): lượt 120 s ở 10 Hz nên chiết khấu xa hơn (0,995: chân trời khoảng 20 s)."""

    max_iterations = 3000
    experiment_name = "microduck_soccer_real"
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class SoccerRealRobotdPPORunnerCfg(SoccerRealPPORunnerCfg):
    """Tinh chỉnh não bài Real (model_2999) với góc đặt khớp như robotd trên robot thật (real_env_cfg: RealRobotd)."""

    max_iterations = 1000
    run_name = "robotd"
    resume = True
    load_run = "2026-12-14_14-24-26"
    load_checkpoint = "model_2999.pt"


@configclass
class SoccerRealV2PPORunnerCfg(SoccerRealPPORunnerCfg):
    """Bản 2 của não bài Real, train từ đầu (real_env_cfg: RealV2 — góc khớp như robotd, đầu chúc, phạt phản lưới nặng hơn)."""

    max_iterations = 4000
    run_name = "v2"


@configclass
class SoccerRealV3PPORunnerCfg(SoccerRealPPORunnerCfg):
    """Bản 3 của não bài Real, train từ đầu (real_env_cfg: RealV3 — não tự xin sút, thưởng bàn thắng từ cú sút)."""

    max_iterations = 4000
    run_name = "v3"


@configclass
class SoccerRealV3bPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3 train tiếp từ vòng 500 của lượt đầu (khoản thưởng shot_ready bị lách: giữ bóng ở thế sút mà không sút)."""

    max_iterations = 3500
    run_name = "v3b"
    resume = True
    load_run = "2026-12-16_04-22-10_v3"
    load_checkpoint = "model_500.pt"


@configclass
class SoccerRealV3cPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3 train tiếp từ v3b (vòng 1200) với điểm sút trong tầm chân (real_env_cfg: RealV3c)."""

    max_iterations = 2000
    run_name = "v3c"
    resume = True
    load_run = "2026-12-16_05-00-28_v3b"
    load_checkpoint = "model_1200.pt"


@configclass
class SoccerRealV3dPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3 train tiếp từ v3c (vòng 1600) với sút theo trí nhớ (real_env_cfg: RealV3d)."""

    max_iterations = 1500
    run_name = "v3d"
    resume = True
    load_run = "2026-12-16_05-32-33_v3c"
    load_checkpoint = "model_1600.pt"


@configclass
class SoccerRealV3ePPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3e train tiếp từ v3d (vòng 3100): sút kiểu soccer.rs (nhìn bóng, bóng đứng yên, đầu về giữa rồi sút), mắt thấy bóng
    sát chân như ball.rs, bóng có lực cản (RealV3e)."""

    max_iterations = 2300
    run_name = "v3e"
    resume = True
    # Lượt đầu (2026-12-16_07-36-46_v3e) train tiếp từ v3d model_3100 với lực cản bóng 0,4–1,2 /s; tới vòng 3300 đổi sang
    # 0,6–2,0 /s cho khớp duck-sim (kick_protocol.py: bóng đi 0,6–0,8 m) và train tiếp từ đó.
    load_run = "2026-12-16_07-36-46_v3e"
    load_checkpoint = "model_3300.pt"


@configclass
class SoccerRealV3fPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3f train tiếp từ v3e (real_env_cfg: RealV3f — đứng nhìn chờ bóng yên, 30% lượt đá phạt gần khung)."""

    max_iterations = 2000
    run_name = "v3f"
    resume = True
    load_run = "2026-12-16_07-51-28_v3e"
    load_checkpoint = "model_3600.pt"


@configclass
class SoccerRealV3gPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3g train tiếp từ v3f (real_env_cfg: RealV3g — bóng chịu lực cản lăn giảm tốc đều)."""

    max_iterations = 1500
    run_name = "v3g"
    resume = True
    load_run = "2026-12-16_08-21-45_v3f"
    load_checkpoint = "model_4300.pt"


@configclass
class SoccerRealV3hPPORunnerCfg(SoccerRealV3PPORunnerCfg):
    """Bản 3h train tiếp từ v3g (real_env_cfg: RealV3h — lực cản bóng ngẫu nhiên rộng)."""

    max_iterations = 1500
    run_name = "v3h"
    resume = True
    load_run = "2026-12-16_09-32-29_v3g"
    load_checkpoint = "model_5800.pt"
