# driving-behavior-analysis

人間の運転データを用いて，運転行動の特徴を分析するためのプログラムです．
自車両の位置や速度だけでなく，周囲車両との距離や速度差などに着目し，運転判断に関わる特徴量を抽出します．
抽出した特徴量をもとに逆強化学習を行い，人間の運転行動に近い走行を再現することを目的としています．

## 概要

本プログラムでは，NGSIMの車両軌跡データを用いて，対象車両と周囲車両の関係性を分析します．
複数の候補軌跡を生成し，各軌跡の特徴量を計算したうえで，人間の実際の軌跡と比較します．
また，MaxEnt IRLにより報酬関数の重みを学習し，人間らしい走行判断の分析を行います．

本リポジトリは，研究で使用したプログラムのうち，公開可能な範囲に限定して整理したものです．
大容量のデータファイルや実験結果は含めていません．

## 主な機能

* 対象車両と周囲車両の関係性の取得
* 距離，速度差などの特徴量計算
* 候補軌跡の生成
* MaxEnt IRLによる報酬関数の重み学習
* 学習結果のログ出力
* 人間軌跡と生成軌跡の可視化

## ファイル構成

```text
program/
├── dump_data.py
├── folder_create.py
├── personal_IRL_8_mergeonly_allmerge.py
├── personal_IRL_8_mergeonly_graph.py
├── personal_IRL_9_mergeonly_allmerge.py
├── personal_IRL_9_mergeonly_graph.py
├── personal_IRL_11_mergeonly_allmerge.py
├── personal_IRL_11_mergeonly_graph.py
├── personal_IRL_13_mergeonly_allmerge.py
├── personal_IRL_13_mergeonly_graph.py
├── personal_IRL_15_mergeonly_allmerge.py
├── personal_IRL_15_mergeonly_graph.py
├── NGSIM_env/
├── NGSIM_env_8_merge/
├── NGSIM_env_9_merge/
├── NGSIM_env_11_merge/
├── NGSIM_env_13_merge/
└── NGSIM_env_15_merge/
```

## 使用技術

* Python
* NumPy
* matplotlib
* csv
* MaxEnt IRL
* NGSIM vehicle trajectory data

## データの準備・処理方法

本リポジトリには，NGSIMの元データや処理済みデータは含めていません．
そのため，プログラムを実行する前に，各自でNGSIMデータを取得し，`dump_data.py` を用いてプログラムで読み込める形式に変換する必要があります．

### 1. NGSIMデータの取得

NGSIMの車両軌跡データをCSV形式で取得します．
取得したCSVファイルは，任意の場所に保存してください．

例：

```text
~/Downloads/Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv
```

### 2. `dump_data.py` の実行

`program` フォルダに移動し，`dump_data.py` を実行します．
このとき，`path` には取得したNGSIMの元CSVファイルの場所を指定します．

```bash
cd program
python dump_data.py [NGSIMのCSVファイルのパス]
```

例えば，CSVファイルを `Downloads` フォルダに保存した場合は，以下のように実行します．

```bash
python dump_data.py "$HOME/Downloads/Next_Generation_Simulation__NGSIM__Vehicle_Trajectories_and_Supporting_Data.csv"
```

ファイル名に空白が含まれる場合は，パス全体を `"` で囲んでください．

```bash
python dump_data.py "$HOME/Downloads/Next Generation Simulation NGSIM Vehicle Trajectories.csv"
```

`dump_data.py` では，NGSIMの元CSVファイルを読み込み，クリーニング処理を行ったうえで，プログラムで使用する処理済みデータを作成します．

### 3. 出力されるデータ

`dump_data.py` を実行すると，処理済みデータはまず以下のフォルダに保存されます．

```text
program/NGSIM_env/data/processed/us-101/
```

その後，各特徴量数に対応する環境フォルダにもコピーされます．

```text
program/NGSIM_env_8_merge/data/processed/us-101/
program/NGSIM_env_9_merge/data/processed/us-101/
program/NGSIM_env_11_merge/data/processed/us-101/
program/NGSIM_env_13_merge/data/processed/us-101/
program/NGSIM_env_15_merge/data/processed/us-101/
```

各フォルダには，以下のような処理済みファイルが作成・配置されます．

```text
vehicle_record_file.csv
trajectory_set
```

### 4. データに関する注意

`data/` フォルダやCSVファイルは `.gitignore` によりGitの管理対象外にしています．
そのため，処理済みデータを作成してもGitHubには反映されません．
プログラムを実行する場合は，各自のローカル環境でデータを用意してください．

## 操作方法

本リポジトリでは，`program` フォルダ内の Python ファイルを実行して，特徴量数ごとの学習と可視化を行います．

### 1. 出力用フォルダの作成

最初に，学習結果やグラフを保存するためのフォルダを作成します．

```bash
cd program
python folder_create.py
```

このコマンドにより，出力用フォルダが作成されます．

### 2. 学習プログラムの実行

実行するファイルを選択します．

```bash
python personal_IRL_8_mergeonly_allmerge.py
```

実行すると，MaxEnt IRL により報酬関数の重みを学習し，結果が `result/` フォルダ内に保存されます．

### 3. グラフ作成プログラムの実行

学習結果や車両軌跡を可視化する場合は，対応する graph プログラムを実行します．

```bash
python personal_IRL_8_mergeonly_graph.py
```

作成されたグラフは，`result_graph/` フォルダ内に保存されます．

## 実行順序の例

基本的には，以下の順番で実行します．

```bash
cd program
python dump_data.py [NGSIMのCSVファイルのパス]
python folder_create.py
python personal_IRL_8_mergeonly_allmerge.py
python personal_IRL_8_mergeonly_graph.py
```

9，11，13，15 の場合も，同じように対応するファイルを実行します．

例：

```bash
python personal_IRL_11_mergeonly_allmerge.py
python personal_IRL_11_mergeonly_graph.py
```

すでに処理済みデータを用意している場合は，`dump_data.py` の実行は不要です．
その場合は，`folder_create.py` を実行した後に学習プログラムを実行してください．

## Reference

This project is based on the following work:

```bibtex
@article{huang2021driving,
  title={Driving Behavior Modeling Using Naturalistic Human Driving Data With Inverse Reinforcement Learning},
  author={Huang, Zhiyu and Wu, Jingda and Lv, Chen},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  year={2021},
  publisher={IEEE}
}
```
