"""
URDFユーティリティモジュール

このモジュールはURDFファイルのインポートと設定に関する機能を提供します。
URDFインポーターの初期化と、インポート設定のカスタマイズのためのユーティリティが含まれています。
"""

from typing import Any

ROOT_PATH = "/root/ros2_ws/models"


def init_urdf_importer() -> Any:
    from isaacsim.asset.importer.urdf import _urdf  # type: ignore

    # Acquire the URDF extension interface
    urdf_interface = _urdf.acquire_urdf_interface()
    # Set the settings in the import config
    import_config = _urdf.ImportConfig()
    # これを無効にしておかないとFixedJointがJointとしてインポートされない
    import_config.merge_fixed_joints = False
    # これを有効にしておかないとJointの当たり判定がおかしくなる
    import_config.convex_decomp = True
    # base_linkを固定しておくかどうか（False=Moveable, True=Static）
    import_config.fix_base = False
    import_config.make_default_prim = True
    import_config.self_collision = False
    import_config.create_physics_scene = False
    import_config.import_inertia_tensor = True
    import_config.default_drive_strength = 10000
    import_config.default_position_drive_damping = 10
    import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
    import_config.distance_scale = 1
    import_config.density = 0.0
    import_config.collision_from_visuals = True
    return import_config