# -*- coding: utf-8 -*-
"""
USDプリムでゴールマーカーをスポーン／更新するヘルパー
- 各env配下 (/World/envs/env_{i}) に Xform を作り、その下に Sphere（位置）＋3軸（Cylinder）を生成
- batch([x,y,z,qw,qx,qy,qz]) を受け取って、各envのマーカーを移動・回転
- Isaac Sim / Omniverse Kit の USD API (pxr) を使用

使い方（例）:
    from usd_goal_marker import USDGoalMarkerManager

    # 1) 初回: 全envにゴールマーカーを生成
    USDGoalMarkerManager.spawn_for_all_envs(num_envs=env.scene.num_envs,
                                            base_ns="/World/envs",
                                            radius=0.02,
                                            axis_length=0.06)

    # 2) 目標姿勢のバッチ [N, 7] を受けて更新（random_port_link の末尾など）
    USDGoalMarkerManager.update_from_batch(env_ids=env_ids, batch=batch,
                                           base_ns="/World/envs")

注意:
- envのネームスペースが異なる場合は base_ns を調整してください（例: "/World" 直下複製の場合など）。
- 姿勢は Roll/Pitch/Yaw (XYZ) 回転で適用します（quat→Euler変換）。
"""

import math
from typing import Iterable, Optional, Sequence, Union

import numpy as np

# Omniverse / USD
import omni.usd
from pxr import Usd, UsdGeom, Gf, Sdf


# ----------------------------
# 内部ユーティリティ
# ----------------------------

def _get_stage() -> Usd.Stage:
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("USD stage is not available.")
    return stage


def _ensure_xform(stage: Usd.Stage, path: str) -> UsdGeom.Xform:
    """path の Xform を作成（存在しなければ）"""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        UsdGeom.Xform.Define(stage, path)
        prim = stage.GetPrimAtPath(path)
    return UsdGeom.Xform(prim)


def _ensure_arrowhead(stage: Usd.Stage, path: str, radius: float = 0.05, height: float = 0.1, color: Sequence[float] = (1.0, 0.9, 0.2)):
    """位置目印用の Cone を作成（存在しなければ）"""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        arrow = UsdGeom.Cone.Define(stage, path)
        arrow.GetRadiusAttr().Set(radius)
        arrow.GetHeightAttr().Set(height)
        arrow.GetAxisAttr().Set("X")  # Point along the X-axis
        # ディスプレイカラー（RGB, 0-1）
        arrow.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])


def _ensure_cylinder(stage: Usd.Stage, path: str, height: float, radius: float,
                     color: Sequence[float], axis: str):
    """軸（Cylinder）を作成。axis: 'X'|'Y'|'Z' に合わせて90度回転を付与"""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        cyl = UsdGeom.Cylinder.Define(stage, path)
        cyl.GetHeightAttr().Set(height)
        cyl.GetRadiusAttr().Set(radius)
        # Cylinder は Z 軸方向に伸びる形状なので、X/Y軸に向けるには回転を与える
        xform_api = UsdGeom.XformCommonAPI(cyl)
        if axis == 'X':
            # Z→X: Y軸に -90°
            xform_api.SetRotate(Gf.Vec3f(0.0, -90.0, 0.0))
            xform_api.SetTranslate(Gf.Vec3d(height / 2.0, 0.0, 0.0))
        elif axis == 'Y':
            # Z→Y: X軸に +90°
            xform_api.SetRotate(Gf.Vec3f(90.0, 0.0, 0.0))
            xform_api.SetTranslate(Gf.Vec3d(0.0, height / 2.0, 0.0))
        else:
            # Z→Z（そのまま）
            xform_api.SetRotate(Gf.Vec3f(0.0, 0.0, 0.0))
            xform_api.SetTranslate(Gf.Vec3d(0.0, 0.0, height / 2.0))
        cyl.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])


def _quat_to_euler_xyz(qw: float, qx: float, qy: float, qz: float) -> Sequence[float]:
    """クォータニオン→Euler (XYZ: roll, pitch, yaw) [rad]"""
    # 参考公式: 標準的な変換（右手系／列挙XYZ）
    # roll (X軸)
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # pitch (Y軸)
    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)  # 90度クランプ
    else:
        pitch = math.asin(sinp)

    # yaw (Z軸)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def _set_pose(xform: UsdGeom.Xform, pos: Sequence[float], quat: Sequence[float]):
    """Xform に位置＋回転を適用（回転はXYZ Eulerで）"""
    xform_api = UsdGeom.XformCommonAPI(xform)
    xform_api.SetTranslate(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))

    qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll, pitch, yaw = _quat_to_euler_xyz(qw, qx, qy, qz)
    xform_api.SetRotate(Gf.Vec3f(math.degrees(roll), math.degrees(pitch), math.degrees(yaw)))


# ----------------------------
# 公開マネージャ
# ----------------------------

class USDGoalMarkerManager:
    """
    各envにゴールマーカー Xform を作成し、球＋3軸を子として持たせる。
    - spawn_for_all_envs(...) で生成
    - update_from_batch(env_ids, batch, ...) で移動・回転
    """

    # キャッシュ: {env_id: xform_path}
    _CACHE = {}

    @staticmethod
    def _env_root(base_ns: str, env_id: int) -> str:
        # 典型的な Isaac Lab の複製先: /World/envs/env_{i}
        return f"{base_ns}/env_{env_id}"

    @classmethod
    def _marker_root(cls, base_ns: str, env_id: int) -> str:
        return f"{cls._env_root(base_ns, env_id)}/GoalMarker"

    @classmethod
    def spawn_for_all_envs(cls,
                           num_envs: int,
                           base_ns: str = "/World/envs",
                           radius: float = 0.02,
                           axis_length: float = 0.06,
                           axis_radius: float = 0.003,
                           arrow_color: Sequence[float] = (1.0, 0.9, 0.2),
                           axis_colors: Sequence[Sequence[float]] = ((1.0, 0.2, 0.2),  # X: red
                                                                     (0.2, 1.0, 0.2),  # Y: green
                                                                     (0.2, 0.6, 1.0))  # Z: blue
                           ) -> None:
        """
        全envにゴールマーカーを生成。すでに存在する場合はスキップ。
        """
        stage = _get_stage()

        for env_id in range(num_envs):
            root_path = cls._marker_root(base_ns, env_id)
            xform = _ensure_xform(stage, root_path)

            # 子プリム: Cone（矢印の先端）
            _ensure_arrowhead(stage, f"{root_path}/Arrowhead", radius=radius*1.5, height=radius*2, color=arrow_color)

            # 子プリム: 2軸（Cylinder） - X軸（赤）とY軸（緑）のみ
            _ensure_cylinder(stage, f"{root_path}/AxisX", height=axis_length, radius=axis_radius,
                             color=axis_colors[0], axis='X')
            _ensure_cylinder(stage, f"{root_path}/AxisY", height=axis_length, radius=axis_radius,
                             color=axis_colors[1], axis='Y')

            # 初期姿勢はゼロ（その場）
            _set_pose(xform, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0))
            cls._CACHE[env_id] = root_path

    @classmethod
    def update_from_batch(cls,
                          env_ids: Iterable[int],
                          batch: Union[np.ndarray, "torch.Tensor"],
                          env_origins: "torch.Tensor", # Added env_origins
                          base_ns: str = "/World/envs") -> None:
        """
        7次元バッチ [N, 7] = [x, y, z, qw, qx, qy, qz] を使って該当envのマーカーを更新
        env_ids: バッチの行と対応する環境ID
        """
        # 入力整形
        try:
            import torch
            if isinstance(batch, torch.Tensor):
                batch_np = batch.detach().cpu().numpy()
            else:
                batch_np = np.asarray(batch)
        except Exception:
            batch_np = np.asarray(batch)

        env_ids_list = list(int(i) for i in env_ids)
        if batch_np.ndim != 2 or batch_np.shape[1] != 7:
            raise ValueError(f"batch must be [N, 7], got {batch_np.shape}")

        if len(env_ids_list) != batch_np.shape[0]:
            raise ValueError(f"env_ids length ({len(env_ids_list)}) must match batch rows ({batch_np.shape[0]})")

        stage = _get_stage()

        for idx, env_id in enumerate(env_ids_list): # Use idx to get corresponding row from batch_tensor
            root_path = cls._CACHE.get(env_id, cls._marker_root(base_ns, env_id))
            xform = _ensure_xform(stage, root_path)  # 念のため確保（未spawnなら生成）
            
            # Subtract env_origin from the world position to place marker correctly
            pos_world = batch_np[idx, 0:3]
            pos_local = pos_world - env_origins[env_id].cpu().numpy() # Subtract env_origin
            
            quat = batch_np[idx, 3:7]
            _set_pose(xform, pos=pos_local, quat=quat)