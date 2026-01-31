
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
from ...manager_based.moonshot_lab_collision.mdp.rewards import success_bonus, position_command_error, ee_orientation_error, get_ee_tcp_pose_w, penalty_specific_part_collision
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

# -------------------------------------------------------------------------
# 追加: Tanhカーネルを使った報酬関数
# -------------------------------------------------------------------------
def position_command_error_tanh(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """位置の誤差が小さいほど 1.0 に近づく報酬 (Tanhカーネル)"""
    # 1. ゴール位置を取得
    command = env.command_manager.get_command(command_name)
    des_pos = command[:, :3]
    
    # 2. 現在の手先位置を取得
    asset = env.scene[asset_cfg.name]
    # body_idsはリストなので最初の要素を使う
    body_idx = asset_cfg.body_ids[0] 
    curr_pos = asset.data.body_pos_w[:, body_idx, :]
    
    # 3. 距離を計算
    distance = torch.norm(des_pos - curr_pos, dim=-1)
    
    # 4. Tanhで変換 (距離0なら1.0, 距離がstdなら約0.24, 遠いと0.0)
    return torch.exp(-torch.square(distance / std))
    # または厳密にTanhを使うなら: return 1.0 - torch.tanh(distance / std)


def orientation_command_error_tanh(env, command_name: str, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """向きの誤差が小さいほど 1.0 に近づく報酬"""
    from isaaclab.utils.math import quat_mul, quat_conjugate, quat_unique
    
    # 1. ゴール回転
    command = env.command_manager.get_command(command_name)
    goal_rot = command[:, 3:7]
    
    # 2. 現在の回転
    asset = env.scene[asset_cfg.name]
    body_idx = asset_cfg.body_ids[0]
    curr_rot = asset.data.body_quat_w[:, body_idx, :]
    
    # 3. 相対回転 (q_diff = goal * inv(curr))
    # quat_conjugateで逆回転を作り、掛け合わせる
    q_diff = quat_mul(goal_rot, quat_conjugate(curr_rot))
    # 一意にする（qと-qは同じ回転）
    q_diff = quat_unique(q_diff)
    
    # 4. 回転角度(ラジアン)を近似計算: 2 * acos(|w|) ではなく、ベクトル部のノルムから算出
    # (x, y, z) のノルムは sin(theta/2)。theta = 2 * asin(norm)
    rot_error = 2.0 * torch.asin(torch.clamp(torch.norm(q_diff[:, 0:3], dim=-1), max=1.0))
    
    # 5. カーネル適用
    return torch.exp(-torch.square(rot_error / std))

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
        # 関節情報（これはそのまま）
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot")})

        # 【変更】絶対座標(ee_pose_w / goal_pose)を削除して、これ1つにする！
        target_error = ObsTerm(func=get_target_pose_error)
        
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
    # alive = RewTerm(func=mdp.is_alive, weight=-0.0001)
    # terminating = RewTerm(func=mdp.is_terminated, weight=-10.0)
    joint_vel = RewTerm(func=mdp.joint_vel_l1, weight=-0.01, params={"asset_cfg": SceneEntityCfg("robot", joint_names=JOINT_NAMES)})
    # 位置誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    position_tracking = RewTerm(
        func=position_command_error_tanh, # tanhカーネル推奨
        weight=1.0, 
        params={
            "std": 0.2, 
            "command_name": "ee_goal",
            "asset_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME]),
        },
    )
    # 向き誤差の縮小（EE現在姿勢 ↔ ゴール姿勢）
    orientation_tracking = RewTerm(
        func=orientation_command_error_tanh, # 向きの誤差が減ると報酬
        weight=0.5,  # 位置より少し優先度を下げるのがコツ（まずは場所に行くことが大事だから）
        params={
            "std": 0.5,
            "command_name": "ee_goal",
            "asset_cfg": SceneEntityCfg("robot", body_names=[EE_LINK_NAME]),
        },
    )
    # 成功ボーナス
    bonus_on_success = RewTerm(
        func=success_bonus,
        weight=+1.0,
        params={
            "frame_name": "ee_position", # Modified to pass frame_name directly
            "command_name": "ee_goal",
            "pos_threshold": 0.05,  # 50mm
            "rot_threshold": 0.175,  # 約10度
            "bonus_value": 10.0,
            "scale_with_time_left": False,
        },
    )

    collision_penalty = RewTerm(
        func=penalty_specific_part_collision,
        weight=-1.0,  # マイナスにすることでペナルティ（罰）になる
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