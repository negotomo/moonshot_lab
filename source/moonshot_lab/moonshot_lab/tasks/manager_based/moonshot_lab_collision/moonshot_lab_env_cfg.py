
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
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, quat_conjugate

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg # UniformPoseCommandCfgをインポート
# Reward/Termination（既存のあなたのモジュールを利用）
from ...manager_based.moonshot_lab_collision.mdp.rewards import success_bonus, ee_position_error, ee_orientation_error, get_ee_tcp_pose_w, penalty_specific_part_collision, ee_position_reward, ee_orientation_reward, ee_position_error_section, ee_orientation_error_section, position_error_RBF, orientation_error_RBF
from ...manager_based.moonshot_lab_collision.mdp.terminations import ee_pose_threshold 

# あなたのロボット定義
from .body_arm12010 import MOONSHOTLAB_CONFIG, JOINT_NAMES  # isort:skip

# エンドエフェクタ（EE）のリンク名（あなたの資産に合わせて正しい名称を使用）
EE_LINK_NAME = "limb_n_1_link_connector_b_2"

# ツール先端オフセット（必要なら調整）
OFFSET_X = -0.045

MOONSHOTLAB_CONFIG.spawn.activate_contact_sensors = True


def get_target_pose_error(env, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    if env_ids is None:
        env_ids = slice(None)

    # --- 1. ゴール情報の取得 ---
    # コマンドから目標位置(0:3)と目標回転(3:7)を取得
    command = env.command_manager.get_command("ee_goal")[env_ids]
    goal_pos = command[:, :3]
    goal_rot = command[:, 3:7]

    # --- 2. 現在の手先情報の取得 (ここを自力で書く) ---
    # FrameTransformerから直接データを取ります
    # "ee_position" は、FrameTransformerCfg で定義した target_frames の名前です
    frame_transformer = env.scene["frames"] # シーン内のコンポーネント名は "frames"
    
    # ターゲットフレームのインデックスを探す
    # (通常はリストの順番通りですが、安全のために名前検索します)
    try:
        frame_idx = frame_transformer.data.target_frame_names.index("ee_position")
    except ValueError:
        # 見つからない場合はとりあえず0番目を使うかエラーを出す
        # ここでは0番目と仮定します（target_frames=[...] の最初）
        frame_idx = 0
        
    # 位置と回転を取得
    # data.target_pos_w の形は (num_envs, num_frames, 3)
    curr_pos = frame_transformer.data.target_pos_w[env_ids, frame_idx, :]
    curr_rot = frame_transformer.data.target_quat_w[env_ids, frame_idx, :]

    # --- 3. 差分の計算 ---
    pos_error = goal_pos - curr_pos
    
    from isaaclab.utils.math import quat_mul, quat_conjugate
    # ゴールの回転 * 現在の逆回転
    rot_error = quat_mul(goal_rot, quat_conjugate(curr_rot))

    # --- 4. 結合して返す ---
    return torch.cat((pos_error, rot_error), dim=-1)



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

    # ContactSensor（衝突検出用センサー）
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/a_0/.*",  # ロボットの全パーツを監視対象にする
        history_length=3,
        track_air_time=False,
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
        scale=0.05,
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
        # 関節情報
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})

        # 相対ベクトル
        target_error = ObsTerm(func=get_target_pose_error)
        
        #前ステップの指令値
        last_action = ObsTerm(func=mdp.last_action)


        #絶対ベクトル
        # # EE現在姿勢
        # ee_pose_w = ObsTerm(func=get_ee_tcp_pose_w, params={"frame_name": "ee_position"})
        # # ゴール姿勢
        # goal_pose = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_goal"})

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
    # 成功条件（閾値）
    success = DoneTerm(
        func=ee_pose_threshold,
        params={
            "frame_name": "ee_position", # Modified to pass frame_name directly
            "command_name": "ee_goal",
            "pos_threshold": 0.01,     # 10mm（適宜調整）
            "rot_threshold": 0.175,    # 10度（適宜調整）
        },
    )

# ------------------------------------------------- MDP: Rewards（報酬） -------------------------------------------------
@configclass
class RewardsCfg:
    # alive = RewTerm(func=mdp.is_alive, weight=-0.0001)
    # terminating = RewTerm(func=mdp.is_terminated, weight=-10.0)
    joint_vel = RewTerm(func=mdp.joint_vel_l1, weight=-0.005, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)})

# ---------------------------------------------------------------------------------
    # # ただの差分
    #     # 位置誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    # ee_pos_err = RewTerm(
    #     func=ee_position_error,
    #     weight=-1.0,
    #     params={
    #         "frame_name": "ee_position", # Modified to pass frame_name directly
    #         "command_name": "ee_goal",
    #     },
    # )
    # # 向き誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    # ee_ori_err = RewTerm(
    #     func=ee_orientation_error,
    #     weight=-0.5,
    #     params={
    #         "frame_name": "ee_position", # Modified to pass frame_name directly
    #         "command_name": "ee_goal",
    #     },
    # )
# ---------------------------------------------------------------------------------
    # 位置誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    position_tracking = RewTerm(
        func=position_error_RBF, # tanhカーネル推奨
        weight=+1.0, 
        params={
            "std": 1.0, 
            "command_name": "ee_goal",
            "frame_name": "ee_position",
        },
    )
    # 向き誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    orientation_tracking = RewTerm(
        func=orientation_error_RBF, # 向きの誤差が減ると報酬
        weight=+1.0,  # 位置より少し優先度を下げるのがコツ（まずは場所に行くことが大事だから）
        params={
            "std": 1.0,
            "command_name": "ee_goal",
            "frame_name": "ee_position",
        },
    )

# ----------------------------------------------------------------------------------
    ## 逆数版
    # ee_pos_tracking = RewTerm(
    #     func=ee_position_reward,
    #     weight=1.0,   # プラスに変更 (1.0に近づくのを最大化するため)
    #     params={
    #         "frame_name": "ee_position",
    #         "command_name": "ee_goal",
    #     },
    # )

    # # 向き追従報酬 (func を変更し、weight を正の値にする)
    # ee_ori_tracking = RewTerm(
    #     func=ee_orientation_reward,
    #     weight=1.0,   # プラスに変更 (位置より少し優先度を下げるなら0.5など)
    #     params={
    #         "frame_name": "ee_position",
    #         "command_name": "ee_goal",
    #     },
    # )

    # 成功ボーナス
    bonus_on_success = RewTerm(
        func=success_bonus,
        weight=+500.0,
        params={
            "frame_name": "ee_position", # Modified to pass frame_name directly
            "command_name": "ee_goal",
            "pos_threshold": 0.01,  # 10mm
            "rot_threshold": 0.175,  # 約10度
            "bonus_value": 1.0,
            "scale_with_time_left": False,
        },
    )

    # 衝突ペナルティ
    collision_penalty = RewTerm(
        func=penalty_specific_part_collision,
        weight=-0.1,  # マイナスにすることでペナルティ（罰）になる
        params={
            # ロボットのアセット名 (通常 "robot")
            "asset_cfg": SceneEntityCfg(
                name="contact_forces",
                # 【重要】ここに衝突させたくないパーツの名前を正規表現で書く
                # 例: body_0_2 と body_0_3 だけペナルティにしたい場合
                body_names=[".*"], 
            ),
            "threshold": 1.0,  # 1.0ニュートン以上の力がかかったら検知
        },
    )





# ------------------------------------------------- Env CFG（まとめ） -------------------------------------------------
@configclass
class MoonshotLabEnvCfg(ManagerBasedRLEnvCfg):
    episode_length_s = 15.0
    decimation = 2
    action_scale = 1.0

    # 物理ステップ
    sim: SimulationCfg = SimulationCfg(
        dt=1/120, render_interval=decimation, device="cuda:0", gravity=[0.0, 0.0, -9.81]   # 120Hzで物理演算　decimation:物理シミュレーション何回に一回AIが観測、行動するか　120/2 = 60　GPUなら "cuda:0"
    )

    scene: MoonshotLabSceneCfg = MoonshotLabSceneCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()         # ← コマンドは外部更新（Null）
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()