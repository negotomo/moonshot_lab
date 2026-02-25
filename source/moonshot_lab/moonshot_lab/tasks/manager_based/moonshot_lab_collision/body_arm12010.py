
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg


USD_PATH = "C:/Users/negoro/workplace/moonshot_lab/source/USD/0_unmerged.usd"


JOINT_NAMES = [
    "limb_n_1_joint_roll_a_1",
    "limb_n_1_joint_pitch_a_1",
    "limb_n_1_joint_pitch_b_1",
    "limb_n_1_joint_roll_b_1",
    "limb_n_1_joint_roll_a_2",
    "limb_n_1_joint_pitch_a_2",
    "limb_n_1_joint_pitch_b_2",
    "limb_n_1_joint_roll_b_2",
]

# 初期関節角（必要に応じて各関節の安全範囲に合わせて変更してください）
INITIAL_JOINT_POS = {name: 0.0 for name in JOINT_NAMES}

# ------------------------------------------------------------------------------
# Articulation（多関節ロボット）コンフィグ
# ------------------------------------------------------------------------------
MOONSHOTLAB_CONFIG = ArticulationCfg(
    # 1) スポーン（USDファイルから読み込み）
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD_PATH,
        # 物理パラメータ(必要に応じて調整)
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,  # 収束性向上のためやや多め
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),

    # 2) 初期姿勢
    init_state=ArticulationCfg.InitialStateCfg(
        # ワールド原点付近に配置。必要に応じて高さ(z)を上げてください
        pos=(0.0, 0.0, 0.2),
        # rot=(w, x, y, z) なども指定可能
        joint_pos=INITIAL_JOINT_POS,
    ),

    # 3) アクチュエータ設定
    #    - ImplicitActuator は Isaac Lab 標準の暗黙PID系アクチュエータ
    #    - まずは全関節を1つのアクチュエータグループで制御
    actuators={
        "limb_actuator": ImplicitActuatorCfg(
            joint_names_expr=JOINT_NAMES,   # 正規表現/リストどちらも可。ここでは明示リスト
            effort_limit_sim=3000.0,         # 必要に応じて引き上げ/引き下げ
            stiffness=2000.0,                  # トルク制御寄り（位置剛性0）
            damping=100.0,                   # 基本の減衰。高すぎると重く、低すぎると不安定
        ),
    },
)

# __all__ = ["MOONSHOTLAB_CONFIG"]