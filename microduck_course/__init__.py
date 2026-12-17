"""MicroDuck với vật dụng NVIDIA SimReady: sân "bàn làm việc tí hon", sân bóng (để xem, dùng chính sách đi bộ)
và bài RL học ghi bàn (tầng chiến thuật trên chính sách đi bộ)."""

import gymnasium as gym

_AGENT = "isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg:MicroDuckPPORunnerCfg"

gym.register(
    id="IsaacContrib-Velocity-Course-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.course_env_cfg:MicroDuckCourseEnvCfg",
        "rsl_rl_cfg_entry_point": _AGENT,
    },
)

gym.register(
    id="IsaacContrib-Soccer-Score-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_score_env_cfg:MicroDuckSoccerScoreEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerScorePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-MicroDuck",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.soccer_env_cfg:MicroDuckSoccerEnvCfg",
        "rsl_rl_cfg_entry_point": _AGENT,
    },
)

gym.register(
    id="IsaacContrib-Soccer-Team-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.soccer_team:MicroDuckSoccerTeamEnvCfg"},
)

gym.register(
    id="IsaacContrib-Soccer-Drill-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.drill_env_cfg:MicroDuckSoccerDrillEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerDrillPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-Shoot-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.shoot_env_cfg:MicroDuckSoccerShootEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerShootPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-Dribble-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dribble_env_cfg:MicroDuckSoccerDribbleEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerDribblePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-Real-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealRobotd-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealRobotdEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealRobotdPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV2-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV2EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV2PPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3PPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3b-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3bPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3c-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3cEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3cPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3d-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3dEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3dPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3e-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3eEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3ePPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3f-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3fEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3fPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3g-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3gEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3gPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-RealV3h-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealV3hEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealV3hPPORunnerCfg",
    },
)

gym.register(
    id="IsaacContrib-Soccer-Match-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.match_env_cfg:MicroDuckSoccerMatchEnvCfg"},
)

gym.register(
    id="IsaacContrib-Soccer-MatchRtx-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.match_env_cfg:MicroDuckSoccerMatchRtxEnvCfg"},
)

gym.register(
    id="IsaacContrib-Soccer-RealCam-MicroDuck",
    entry_point=f"{__name__}.soccer_rl:HierarchicalRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.real_env_cfg:MicroDuckSoccerRealCamEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:SoccerRealPPORunnerCfg",
    },
)
