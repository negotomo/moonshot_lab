
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import math
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.frame_transformer import FrameTransformerCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from dataclasses import field
import isaaclab.envs.mdp as mdp
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sensors.frame_transformer import OffsetCfg
from isaaclab.utils.math import quat_from_euler_xyz

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg # UniformPoseCommandCfgをインポート
# Reward/Termination（既存のあなたのモジュールを利用）
from ...manager_based.moonshot_lab.mdp.rewards import success_bonus, position_command_error, ee_orientation_error, get_ee_tcp_pose_w # <-- get_ee_tcp_pose_w を追加
from ...manager_based.moonshot_lab.mdp.terminations import ee_pose_threshold

# あなたのロボット定義
from .body_arm12010 import MOONSHOTLAB_CONFIG, JOINT_NAMES  # isort:skip

# エンドエフェクタ（EE）のリンク名（あなたの資産に合わせて正しい名称を使用）
EE_LINK_NAME = "limb_n_1_link_connector_b_2"

# ツール先端オフセット（必要なら調整）
OFFSET_X = -0.045

# ------------------------------------------------- Scene -------------------------------------------------
@configclass
class MoonshotLabSceneCfg(InteractiveSceneCfg):
    # ベクトル化環境
    num_envs = 32
    env_spacing = 2.5
    replicate_physics = True
    clone_in_fabric = False

    # ground
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(500.0, 500.0)),
    )

    # robot
    robot: ArticulationCfg = MOONSHOTLAB_CONFIG.replace(prim_path="{ENV_REGEX_NS}/a_0")

    # light
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )

    # FrameTransformer（目標サイトのフレームを管理）
    frames: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/a_0/" + EE_LINK_NAME, # Source frame for the FrameTransformer itself
        target_frames=[ # List of target frames
            FrameTransformerCfg.FrameCfg(
                name="ee_position", # Name of the frame
                prim_path="{ENV_REGEX_NS}/a_0/" + EE_LINK_NAME, # The prim to which this target frame refers
                offset=OffsetCfg( # Offset from the target prim's origin
                    pos=(OFFSET_X, 0.0, 0.0),
                    rot=quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)).tolist(),
                ),
            ),
        ],
    )




# ------------------------------------------------- MDP: Actions -------------------------------------------------


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    arm_ik = mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=JOINT_NAMES,             
        body_name=EE_LINK_NAME,
        controller=DifferentialIKControllerCfg(
            command_type="pose",              # 位置＋姿勢を制御
            use_relative_mode=True,           # 絶対Pose指令に合わせる
            ik_method="dls",
        ),
        scale=0.03,
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(
            pos=(OFFSET_X, 0.0, 0.0),
            rot=quat_from_euler_xyz(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(math.pi)).tolist(),
        ),
    )    

# ------------------------------------------------- MDP: Commands（EEゴール生成） -------------------------------------------------
@configclass
class CommandsCfg:
    ee_goal = UniformPoseCommandCfg(
        asset_name="robot",
        body_name=EE_LINK_NAME,
        resampling_time_range=(1e9, 1e10),  # 事実上無限大にして、Env側で毎ステップ更新するようにする
        ranges=UniformPoseCommandCfg.Ranges(pos_x=(0.0, 0.0), pos_y=(0.0, 0.0), pos_z=(0.0, 0.0),
                                            roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0),))

# ------------------------------------------------- MDP: Observations -------------------------------------------------
@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})

        # EE現在姿勢（ワールド）
        ee_pose_w = ObsTerm(func=get_ee_tcp_pose_w, params={"frame_name": "ee_position"})

        # ゴール姿勢（CommandManagerの 'ee_goal' をそのまま観測）
        goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_goal"})

        # 直前のアクション
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()

# ------------------------------------------------- MDP: Events（reset時の初期化） -------------------------------------------------
@configclass
class EventCfg:
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES),
            "position_range": (-0.1, 0.1),
            "velocity_range": (-0.1, 0.1),
        },
    )

# ------------------------------------------------- MDP: Terminations（終了条件） -------------------------------------------------
@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # 成功終端：EE現在姿勢がゴール姿勢に十分近い
    success = DoneTerm(
        func=ee_pose_threshold,
        params={
            "frame_name": "ee_position", # Modified to pass frame_name directly
            "command_name": "ee_goal",
            "pos_threshold": 0.04,     # 40mm（適宜調整）
            "rot_threshold": 0.17,    # 例：9度（必要なら有効化）
        },
    )

# ------------------------------------------------- MDP: Rewards（報酬） -------------------------------------------------
@configclass
class RewardsCfg:
    alive = RewTerm(func=mdp.is_alive, weight=-0.0001)
    # terminating = RewTerm(func=mdp.is_terminated, weight=-10.0)
    joint_vel = RewTerm(func=mdp.joint_vel_l1, weight=-0.0001, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)})
    # 位置誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    ee_pos_err = RewTerm(
        func=position_command_error,
        weight=-0.2,
        params={
            "frame_name": "ee_position", # Modified to pass frame_name directly
            "command_name": "ee_goal",
        },
    )
    # # 向き誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    # ee_ori_err = RewTerm(
    #     func=ee_orientation_error,
    #     weight=-0.1,
    #     params={
    #         "frame_name": "ee_position", # Modified to pass frame_name directly
    #         "command_name": "ee_goal",
    #     },
    # )
    # # 成功ボーナス
    # bonus_on_success = RewTerm(
    #     func=success_bonus,
    #     weight=+1.0,
    #     params={
    #         "frame_name": "ee_position", # Modified to pass frame_name directly
    #         "command_name": "ee_goal",
    #         "pos_threshold": 0.05,  # 50mm
    #         "rot_threshold": 0.175,  # 約10度
    #         "bonus_value": 10.0,
    #         "scale_with_time_left": False,
    #     },
    # )




# ------------------------------------------------- Env CFG（まとめ） -------------------------------------------------
@configclass
class MoonshotLabEnvCfg(ManagerBasedRLEnvCfg):
    episode_length_s = 20.0
    decimation = 2
    action_scale = 1.0

    # 物理ステップ
    sim: SimulationCfg = SimulationCfg(
        dt=1/120, render_interval=decimation, device="cuda:0"   # GPUなら "cuda:0"
    )

    scene: MoonshotLabSceneCfg = MoonshotLabSceneCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()         # ← コマンドは外部更新（Null）
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()