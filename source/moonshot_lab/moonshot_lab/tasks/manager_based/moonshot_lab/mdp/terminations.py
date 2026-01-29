import torch
from isaaclab.managers import SceneEntityCfg
from .rewards import get_ee_tcp_pose_w # <-- Add this import

def ee_pose_threshold(
    env, command_name: str, frame_name: str, pos_threshold: float, rot_threshold: float | None = None
) -> torch.Tensor:
    """EEが目標ポーズに十分近づいたら True（= 成功で終了）。"""
    
    # Retrieve EE pose from the custom function
    ee_pose_tcp = get_ee_tcp_pose_w(env, frame_name)
    ee_pos = ee_pose_tcp[:, 0:3]
    ee_quat = ee_pose_tcp[:, 3:7]  # (w,x,y,z)

    cmd = env.command_manager.get_command(command_name)
    goal_pos = cmd[:, 0:3]
    goal_quat = cmd[:, 3:7]  # (w,x,y,z)

    # Position check
    pos_dist = torch.norm(ee_pos - goal_pos, dim=1)
    pos_check = pos_dist <= pos_threshold

    # Orientation check (if required)
    if rot_threshold is not None:
        # dot product between quaternions
        dot_product = torch.abs(torch.sum(ee_quat * goal_quat, dim=1))
        # Clamp dot product to avoid acos errors
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        # Angle between quaternions (in radians)
        rot_dist = 2.0 * torch.acos(dot_product)
        rot_check = rot_dist <= rot_threshold
        return pos_check & rot_check
    else:
        return pos_check
