# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer # 追加
from isaaclab.utils.math import wrap_to_pi, quat_error_magnitude # <-- quat_angle_diff を quat_error_magnitude に変更

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
import torch
from isaaclab.managers import SceneEntityCfg

def position_command_error(env, command_name: str, frame_name: str) -> torch.Tensor:
    """EEの現在位置とコマンドで出した目標位置の距離（L2ノルム）。小さいほど良い。"""
    # Retrieve EE pose from the custom function
    ee_pose_tcp = get_ee_tcp_pose_w(env, frame_name)
    ee_pos = ee_pose_tcp[:, 0:3]  # 現在位置 [x,y,z]

    # CommandManagerから「最新の目標」を取り出し（先頭3つが pos）
    cmd = env.command_manager.get_command(command_name)
    goal_pos = cmd[:, 0:3]

    # 位置の差分の長さ（=距離）の2乗。これが報酬の“元”になります。
    # バグ修正: torch.sum から torch.norm に変更
    pos_err = torch.norm(ee_pos - goal_pos, dim=1)
    return pos_err

def ee_orientation_error(env, command_name: str, frame_name: str) -> torch.Tensor:
    """EEの現在向きとコマンドで出した目標向きの角度差（ラジアン）。小さいほど良い。"""
    # Retrieve EE pose from the custom function
    ee_pose_tcp = get_ee_tcp_pose_w(env, frame_name)
    ee_quat = ee_pose_tcp[:, 3:7]  # 現在向き [w,x,y,z]

    # CommandManagerから「最新の目標」を取り出し（クォータニオンは通常3つ目から4要素）
    # ee_goal コマンドは [pos(3), quat(4)] の形式なので、quatは3番目から4要素
    cmd = env.command_manager.get_command(command_name)
    goal_quat = cmd[:, 3:7] # 目標向き [w,x,y,z]

    # 向きの角度差（ラジアン）
    # quat_error_magnitude は常に正の値を返すため、そのまま誤差として使える
    ori_err = quat_error_magnitude(goal_quat, ee_quat)
    return ori_err


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)

def success_bonus(env, command_name: str, frame_name: str,
                  pos_threshold: float = 0.005,  # 成功と見なす位置しきい値（m）
                  rot_threshold: float = 0.1,    # 成功と見なす向きのしきい値（rad）
                  bonus_value: float = 10.0,      # 付与するボーナスの値
                  scale_with_time_left: bool = False) -> torch.Tensor:
    """
    EE がゴール位置に到達した瞬間にスパースなボーナスを与える。
    - 到達判定は 'terminations.py' の ee_pose_threshold と同等の距離・角度判定。
    - この関数は、env に bonus_awarded_flag があることを前提とします。
    - ボーナスはエピソードごとに一度だけ与えられます。

    返り値: [num_envs] のテンソル（到達 env に bonus_value、それ以外は 0）
    """
    # Retrieve EE pose from the custom function
    ee_pose_tcp = get_ee_tcp_pose_w(env, frame_name)
    ee_pos = ee_pose_tcp[:, 0:3]                                       # [N, 3]
    ee_quat = ee_pose_tcp[:, 3:7]                                      # [N, 4]

    cmd = env.command_manager.get_command(command_name)              # [N, 7]
    goal_pos = cmd[:, 0:3]                                           # [N, 3]
    goal_quat = cmd[:, 3:7]                                          # [N, 4]

    # 位置と向きの誤差を計算
    dist = torch.norm(ee_pos - goal_pos, dim=1)                      # [N]
    ori_err = quat_error_magnitude(goal_quat, ee_quat)               # [N]

    # 位置と向きの両方がしきい値以内であれば到達とみなす
    reached = (dist <= pos_threshold) & (ori_err <= rot_threshold)   # [N] bool

    # まだボーナスを受け取っていない環境のみを対象とする
    true_reached = reached & ~env.bonus_awarded_flag

    # スパース: 到達している env にのみボーナス
    bonus = torch.zeros_like(dist)

    if scale_with_time_left:
        # 残り時間でスケール（早く到達するほどボーナスが少し大きい）
        total_steps = env.max_episode_length
        steps_elapsed = env.episode_length_buf
        frac_left = (total_steps - steps_elapsed).clamp(min=0) / total_steps
        scaled = bonus_value * (1.0 + frac_left)
        bonus[true_reached] = scaled[true_reached]
    else:
        bonus[true_reached] = bonus_value

    # ボーナスを与えた環境のフラグを立てる
    env.bonus_awarded_flag[true_reached] = True

    return bonus


def get_ee_tcp_pose_w(env: ManagerBasedRLEnv, frame_name: str) -> torch.Tensor:
    """Retrieves the pose of a specific frame from the FrameTransformer sensor in world frame.

    Args:
        env: The environment.
        frame_name: The name of the frame to retrieve from the FrameTransformer.

    Returns:
        The pose of the specified frame in world frame [num_env, 7]. Pose order is [x,y,z,qw,qx,qy,qz].
    """
    # Access the FrameTransformer sensor instance from the scene
    frame_transformer: FrameTransformer = env.scene.sensors["frames"]

    # Find the index of the frame_name
    try:
        # target_frame_names is a list of strings
        frame_idx = frame_transformer.data.target_frame_names.index(frame_name)
    except ValueError:
        raise ValueError(f"Frame '{frame_name}' not found in FrameTransformer sensor. Available frames: {frame_transformer.data.target_frame_names}.")

    # Retrieve the pose data for the specific frame using its index
    # target_pos_w has shape (num_envs, num_frames, 3)
    pos_w = frame_transformer.data.target_pos_w[:, frame_idx, :]
    quat_w = frame_transformer.data.target_quat_w[:, frame_idx, :]

    # Combine position and orientation into a single tensor
    return torch.cat((pos_w, quat_w), dim=-1) # (x,y,z,qw,qx,qy,qz)


def penalty_specific_part_collision(env, asset_cfg: SceneEntityCfg, threshold: float = 1.0):
    """
    特定のパーツが衝突（接触）した際にペナルティ（1.0）を返します。
    Config側で重み(weight)を負の値に設定して使用します。

    Args:
        env: 環境オブジェクト
        asset_cfg: ロボットと対象パーツを指定する設定
        threshold: 衝突とみなす力の閾値 (ニュートン)
    """
    # 引数名 asset_cfg を使用してセンサーを取得
    asset = env.scene.sensors[asset_cfg.name]
    
    # センサーのデータから力を取得
    # asset_cfg.body_ids には正規表現でフィルタリングされたIDが入ってきます
    contact_forces = asset.data.net_forces_w[:, asset_cfg.body_ids, :]
    
    # 力のベクトル(x,y,z)のノルム（大きさ）を計算 -> [num_envs, num_selected_bodies]
    forces_norm = torch.norm(contact_forces, dim=-1)
    
    # 各環境ごとに、指定パーツの中で最大の力を取得 -> [num_envs]
    max_force_per_env = torch.max(forces_norm, dim=1)[0]
    
    # 閾値を超えていれば 1.0 (衝突)、そうでなければ 0.0
    is_collision = (max_force_per_env > threshold).float()
    
    return is_collision