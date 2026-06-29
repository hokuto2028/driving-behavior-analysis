from NGSIM_env.data.ngsim import *
import argparse
import os
import shutil

parser = argparse.ArgumentParser()
parser.add_argument("path", help="the path to the NGSIM csv file")
parser.add_argument("--scene", help="location", default="us-101")
args = parser.parse_args()

path = args.path
scene = args.scene

reader = ngsim_data(scene)
reader.read_from_csv(path)
reader.clean()

# まず基本の NGSIM_env に保存
base_save_path = os.path.join("NGSIM_env", "data", "processed", scene)
os.makedirs(base_save_path, exist_ok=True)
reader.dump(folder=base_save_path)

# 各 merge 環境にも同じ処理済みデータをコピー
target_envs = [
    "NGSIM_env_8_merge",
    "NGSIM_env_9_merge",
    "NGSIM_env_11_merge",
    "NGSIM_env_13_merge",
    "NGSIM_env_15_merge",
]

for env_name in target_envs:
    target_path = os.path.join(env_name, "data", "processed", scene)

    if os.path.exists(target_path):
        shutil.rmtree(target_path)

    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    shutil.copytree(base_save_path, target_path)

    print(f"Copied processed data to {target_path}")