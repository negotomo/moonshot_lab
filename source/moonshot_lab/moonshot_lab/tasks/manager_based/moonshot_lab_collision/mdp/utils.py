from __future__ import annotations
import torch
from typing import TYPE_CHECKING

from isaaclab.sensors import FrameTransformer # 追加

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv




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