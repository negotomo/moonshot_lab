# convert_urdf.py
from isaacsim import SimulationApp

# 1. 何よりも先に SimulationApp を起動する（これが omni モジュールを読み込めるようにする魔法です）
# headless=True にすることで、画面（GUI）を出さずにバックグラウンドで高速に処理します
simulation_app = SimulationApp({"headless": True})

# 2. SimulationApp が起動した "後" に、必要なモジュールをインポートする
import omni.kit.commands
from pxr import Usd, UsdPhysics
import omni.usd
from urdf import init_urdf_importer

def main():
    print("URDFのインポート設定を読み込んでいます...")
    import_config = init_urdf_importer()

    # ▼ 入力するURDFと、出力するUSDのパス ▼
    urdf_path = "C:/Users/negoro/workplace/moonshot_lab/source/USD/0.urdf"
    output_usd_path = "C:/Users/negoro/workplace/moonshot_lab/source/USD/0_unmerged.usd"

    print(f"変換を開始します...\n入力: {urdf_path}\n出力: {output_usd_path}")

    # Omniverseの変換コマンドを実行
    omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=urdf_path,
        import_config=import_config,
        dest_path=output_usd_path
    )
    
    print("USDの事後処理（Articulation Rootの整理）を行います...")

    # 出力されたUSDをステージとして開く
    omni.usd.get_context().open_stage(output_usd_path)
    stage = omni.usd.get_context().get_stage()

    # 一番上の親プリム（デフォルトプリム）を取得
    default_prim = stage.GetDefaultPrim()
    if not default_prim.IsValid():
        default_prim = list(stage.GetPseudoRoot().GetChildren())[0]

    # 1. まず、ステージ内のすべてのプリムから Articulation Root を「全削除」する
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            print(f"削除: {prim.GetPath()} の Articulation Root を消去しました。")

    # 2. 一番上の親（default_prim）にのみ、改めて Articulation Root を「1つだけ」付与する
    if default_prim.IsValid():
        UsdPhysics.ArticulationRootAPI.Apply(default_prim)
        print(f"付与: {default_prim.GetPath()} に単一の Articulation Root を設定しました。")

    # 上書き保存
    stage.GetRootLayer().Save()
    print("変換とクリーンアップが完了しました！")

if __name__ == "__main__":
    main()
    # 処理が終わったらアプリを終了させる
    simulation_app.close()