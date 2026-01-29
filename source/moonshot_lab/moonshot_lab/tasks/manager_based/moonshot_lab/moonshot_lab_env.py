# -*- coding: utf-8 -*-
# moonshot_lab_env.py
#
# このファイルは、Isaac Lab の強化学習環境を定義します。
# 具体的には、ロボットが特定の目標地点に到達するタスクのための環境です。
# ManagerBasedRLEnv を継承しており、環境の初期化、リセット、ステップ処理を管理します.
import torch
import numpy as np
import omni.usd  # USD (Universal Scene Description) API への アクセスに使用
from pxr import Usd, UsdGeom, Gf  # USD シーングラフ操作のための Pixar のライブラリ

from isaaclab.envs import ManagerBasedRLEnv  # Isaac Lab のマネージャーベース強化学習環境の基底クラス
from isaaclab.utils.math import quat_from_matrix, matrix_from_quat, quat_mul  # クォータニオンと行列の変換、クォータニオン乗算のためのユーティリティ

from .moonshot_lab_env_cfg import MoonshotLabEnvCfg  # 環境設定を定義するカスタム設定クラス
from .mdp.usd_goal_marker import USDGoalMarkerManager  # USD上にゴールマーカーを表示・更新するためのマネージャー

# ロボットのボディにある目標地点のプリムパスに関する定数
# moonshot_lab_env_cfg.py 内の FrameTransformerCfg から抽出
BASE_LINK_PATH_REGEX = "base_link"
SITE_PRIM_PATHS = [
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_2/body_0_2",
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_3/body_0_3",
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_4/body_0_4",
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_5/body_0_5",
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_6/body_0_6",
    "base_link/body_n_1_link_base_0/body_n_1_link_connector_0_7/body_0_7",
]


class MoonshotLabEnv(ManagerBasedRLEnv):
    """
    MoonshotLab のためのカスタム強化学習環境。
    ManagerBasedRLEnv を継承し、特定のロボットとタスク要件に合わせて拡張されています。
    """

    def __init__(self, cfg: MoonshotLabEnvCfg, **kwargs):
        """
        環境の初期化。
        設定オブジェクトを読み込み、目標地点のパスやゴールマーカーなどをセットアップします。

        Args:
            cfg (MoonshotLabEnvCfg): 環境設定オブジェクト。
        """
        super().__init__(cfg)

        # a flag to track if the success bonus has been awarded
        self.bonus_awarded_flag = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # ロボットのボディ上の目標地点の完全なプリムパスを保存
        self.target_prim_paths = SITE_PRIM_PATHS
        self.target_frames = None  # これらのプリムの FrameStack オブジェクトを格納
        self._full_target_prim_paths = None  # 各環境における完全なプリムパスのリストを格納

        # 目標サイトのインデックスとコマンド名を初期化
        if not hasattr(self, "goal_site_indices"):
            self.goal_site_indices = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
            self.current_goal_command_name = "ee_goal"

        # コネクタリンクから実際の「ポート」への固定オフセット (現在は不要なので0.0)
        self.fixed_offset_pos = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        self.base_target_offset_x = 0.0  # URDFベースのオフセットで十分なはず

        # ゴールマーカーを生成し、すべての環境にスポーン (初期化時に実行)
        self.goal_marker = USDGoalMarkerManager()
        self.goal_marker.spawn_for_all_envs(
            num_envs=self.num_envs,
            base_ns="/World/envs",  # 各環境のベース名前空間
            radius=0.05,            # マーカーの半径
            axis_length=0.2,        # 軸の長さ
            axis_radius=0.006       # 軸の半径
        )

    def _initialize_first_step(self):
        """
        シミュレーションが完全に設定された後、最初のリセット時に一度だけ呼び出される初期化処理。
        ロボットの参照を取得し、すべての環境のすべての目標に対する完全なプリムパスを事前計算します。
        """
        self.robot = self.scene["robot"]  # シーンからロボットの Articulation オブジェクトを取得

        # すべての環境におけるすべての目標に対する完全なプリムパスを事前計算
        self._full_target_prim_paths = []
        for i in range(self.num_envs):
            robot_base_prim_path = f"/World/envs/env_{i}/a_0"  # 各環境におけるロボットのベースパス
            env_target_paths = []
            for path_suffix in SITE_PRIM_PATHS:
                full_path = f"{robot_base_prim_path}/{path_suffix}"  # 完全なプリムパスを構築
                env_target_paths.append(full_path)
            self._full_target_prim_paths.append(env_target_paths)

    def _update_goal_command(self, env_ids: torch.Tensor):
        """
        指定された環境の目標コマンドを更新します。
        現在のロボットのボディポーズに基づいて、目標のワールドポーズを計算します。
        """
        num_updates = len(env_ids)
        stage = omni.usd.get_context().get_stage()

        target_pos = torch.zeros((num_updates, 3), dtype=torch.float32, device=self.device)
        target_quat = torch.zeros((num_updates, 4), dtype=torch.float32, device=self.device)  # クォータニオン (w,x,y,z)

        for idx, env_id in enumerate(env_ids):
            # 現在の環境で選択された目標の完全なプリムパスを取得
            selected_target_idx = self.goal_site_indices[env_id]
            full_prim_path = self._full_target_prim_paths[env_id][selected_target_idx]

            # USD Prim オブジェクトを取得
            prim = stage.GetPrimAtPath(full_prim_path)
            if not prim.IsValid():
                raise RuntimeError(f"Target prim not found at path: {full_prim_path} for env {env_id}")

            # そのプリムのワールド変換行列を計算
            transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())

            # 変換行列から位置とクォータニオンを分解
            gf_translation = transform.ExtractTranslation()  # Gf.Vec3d
            gf_rotation = transform.ExtractRotationQuat()  # Gf.Quatd (w,x,y,z)

            # PyTorch テンソルに変換して保存
            target_pos[idx] = torch.tensor([gf_translation[0], gf_translation[1], gf_translation[2]], device=self.device)
            target_quat[idx] = torch.tensor([gf_rotation.GetReal(), gf_rotation.GetImaginary()[0], gf_rotation.GetImaginary()[1], gf_rotation.GetImaginary()[2]], device=self.device)

        # 目標姿勢はターゲットプリムの姿勢と同じ
        goal_quat = target_quat

        # --- ここからカスタム変更: 目標地点の向きをY軸を中心に180度回転 ---
        # ユーザーの要望により、目標地点のクォータニオンをY軸を中心に180度回転させます。
        # これにより、目標姿勢のX軸とZ軸が反転します。

        # Y軸を中心に180度回転させるクォータニオン (w, x, y, z)
        # Y軸180度回転は (w=0, x=0, y=1, z=0) または (w=0, x=0, y=-1, z=0)
        # ここでは (0, 0, 1, 0) を使用して、目標のX軸とZ軸の方向を反転させます。
        rot_180_y_quat = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=self.device)
        # 各環境に対応させるため、バッチサイズ (num_resets) に拡張
        rot_180_y_quat = rot_180_y_quat.unsqueeze(0).repeat(num_updates, 1)

        # 既存の goal_quat に Y軸180度回転クォータニオンを適用
        # Isaac Lab の quat_mul はクォータニオンの乗算を行います (q_new = q_orig * q_rot)。
        goal_quat = quat_mul(goal_quat, rot_180_y_quat)
        # --- カスタム変更ここまで ---

        # 固定オフセットを位置に適用 (現在は0.0)
        # target_quat は既に (w,x,y,z) 形式
        rot_matrix = matrix_from_quat(target_quat)  # オフセットを回転させるための回転行列 (元の target_quat から取得)

        # 目標の新しい姿勢によって固定オフセットを回転
        offset_in_world = torch.bmm(rot_matrix, self.fixed_offset_pos.repeat(num_updates, 1).unsqueeze(-1)).squeeze(-1)

        goal_pos = target_pos + offset_in_world
        goal_pos[:, 0] += self.base_target_offset_x  # 以前の変更により現在は0.0

        # 位置と姿勢 (クォータニオン) を結合してバッチを作成
        batch = torch.cat([goal_pos, goal_quat], dim=1)

        # コマンドマネージャーを通じて目標ポーズを環境に設定
        goal_term = self.command_manager.get_term(self.current_goal_command_name)
        goal_term.command[env_ids] = batch
        # ゴールマーカーの表示を更新
        self.goal_marker.update_from_batch(env_ids=env_ids, batch=batch, env_origins=self.scene.env_origins)

    def _reset_idx(self, env_ids: torch.Tensor):
        """
        指定された環境IDの環境をリセットします。
        ランダムな目標地点を選択し、そのワールドポーズを取得してコマンドとして設定します。

        Args:
            env_ids (torch.Tensor): リセットする環境のIDのテンソル。
        """
        super()._reset_idx(env_ids)

        # reset the bonus awarded flag
        self.bonus_awarded_flag[env_ids] = False

        if self._full_target_prim_paths is None:
            self._initialize_first_step()

        num_resets = len(env_ids)
        new_indices = torch.randint(0, len(self.target_prim_paths), (num_resets,), device=self.device)
        self.goal_site_indices[env_ids] = new_indices
        
        # 初回のリセット時に目標コマンドを更新
        self._update_goal_command(env_ids)
        

    def _step(self, actions: torch.Tensor):
        """
        環境の1ステップを進めます。
        毎ステップ、目標コマンドを更新し、その後、基底クラスのステップ処理を呼び出します。

        Args:
            actions (torch.Tensor): 各環境におけるエージェントのアクション。
        """
        # すべての環境のIDを取得
        all_env_ids = torch.arange(self.num_envs, device=self.device)
        # 毎ステップ、目標コマンドを更新
        self._update_goal_command(all_env_ids)
        
        super()._step(actions)