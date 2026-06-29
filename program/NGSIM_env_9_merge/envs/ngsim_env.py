from __future__ import division, print_function, absolute_import
from gym.envs.registration import register
import numpy as np

from NGSIM_env_9_merge import utils
from NGSIM_env_9_merge.envs.common.observation import observation_factory
from NGSIM_env_9_merge import utils
from NGSIM_env_9_merge.envs.common.abstract import AbstractEnv
from NGSIM_env_9_merge.road.road import Road, RoadNetwork
from NGSIM_env_9_merge.vehicle.behavior import IDMVehicle
from NGSIM_env_9_merge.vehicle.humandriving import HumanLikeVehicle, NGSIMVehicle
from NGSIM_env_9_merge.road.lane import LineType, StraightLane
from NGSIM_env_9_merge.utils import *
from NGSIM_env_9_merge.data.data_process import build_trajecotry

class NGSIMEnv(AbstractEnv): # ()の中のやつが親クラス．AbstractEnvクラスを継承している．
    """
    A highway driving environment with NGSIM data.
    """
    def __init__(self, scene, period, vehicle_id, IDM=False): # scene: NGSIMデータの1シーン（周囲の車両情報を含む） period: 解析したい時間範囲（フレーム範囲など） vehicle_id: 注目する「ego車」のID IDM: TrueならIDM（Intelligent Driver Model）を使うモードで動作
        self.vehicle_id = vehicle_id # 対象の車両IDをインスタンス変数に保存
        self.scene = scene # シーンデータ全体を保存
        self.trajectory_set = build_trajecotry(scene, period, vehicle_id) # build_trajecotry()を呼び出して、指定した車両とその周囲の車両の軌跡をまとめて作成する。ego車両の一つの軌跡と周囲の車の情報を含む．
        self.ego_length = self.trajectory_set['ego']['length'] / 3.281 # 単位変換（feet → meters）。NGSIMはフィート単位なので、1フィート ≈ 0.3048m。ここでは 3.281 で割ることで、メートル単位に変換
        self.ego_width = self.trajectory_set['ego']['width'] / 3.281 # 単位変換（feet → meters）。
        self.ego_trajectory = self.trajectory_set['ego']['trajectory'] # ego車の軌跡データ（位置や速度の時系列）を保存
        self.duration = len(self.ego_trajectory) - 3 # シミュレーションの期間（ステップ数）を決定
        self.surrounding_vehicles = list(self.trajectory_set.keys()) # trajectory_setのキー（'ego', 他車ID...）をリスト化
        self.surrounding_vehicles.pop(0) # 最初の要素 'ego' を削除 → 残りは「周囲車両」のリスト
        self.run_step = 0 # 現在のシミュレーションステップを初期化
        self.human = False # デフォルトでは「人間操作ではない」フラグ
        self.IDM = IDM # コンストラクタ引数で渡されたIDMモードを保持
        #print("NGSIM_env_9_merge_9ですよ")
        super(NGSIMEnv, self).__init__() # 親クラス（スーパークラス）の初期化メソッドを呼び出し

    def process_raw_trajectory(self, trajectory):
        trajectory = np.array(trajectory) # リストをNumPy配列に変換
        for i in range(trajectory.shape[0]): # 各時刻のデータを処理(軌跡の各フレーム（各行）に対してループ)
            x = trajectory[i][0] - 6 # 元データの座標・速度を取り出す(x は 車両位置のx座標から6を引く)
            y = trajectory[i][1] # 元データの座標・速度を取り出す(y は 車両位置のy座標)
            speed = trajectory[i][2] # 元データの座標・速度を取り出す(speed は 車両の速度)
            trajectory[i][0] = y / 3.281 # メートル単位に変換
            trajectory[i][1] = x / 3.281 # メートル単位に変換
            trajectory[i][2] = speed / 3.281 # 速度をメートル毎秒に変換

        return trajectory

    def default_config(self):
        config = super().default_config()
        config.update({
            "observation": {"type": "Kinematics"},
            "vehicles_count": 10,
            "show_trajectories": True,
            "screen_width": 800,
            "screen_height": 300,
        })

        return config

    def reset(self, human=False, reset_time=1):
        '''
        Reset the environment at a given time (scene) and specify whether use human target 
        '''

        self.human = human # 人間の走行データを使うかどうかを指定するフラグ # True にすると人間の運転行動を模倣するようなモード
        self._create_road() # 道路ネットワークを生成する内部関数
        self._create_vehicles(reset_time) # 初期状態の車両を生成．引数 reset_time で、どの時刻のシーンから始めるかを指定
        self.steps = 0 # 環境内のシミュレーションステップ数をリセット

        return super(NGSIMEnv, self).reset() # super() は親クラス (AbstractEnv) の reset() メソッドを呼び出し． # NGSIM_env_9_merge.envs.common.abstract.pyのreset関数が動く．

    def _create_road(self):
        """
        Create a road composed of NGSIM road network
        """
        net = RoadNetwork()
        c, s, n = LineType.CONTINUOUS_LINE, LineType.STRIPED, LineType.NONE

        if self.scene == 'us-101':
            length = 2150 / 3.281 # m
            width = 12 / 3.281 # m
            ends = [0, 560/3.281, (698+578+150)/3.281, length]

            # first section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, c]]
            for lane in range(5):
                origin = [ends[0], lane * width]
                end = [ends[1], lane * width]
                net.add_lane('s1', 's2', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            # merge_in lanes
            net.add_lane('merge_in', 's2', StraightLane([480/3.281, 5.5*width], [ends[1], 5*width], width=width, line_types=[c, c], forbidden=True))

            # second section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, n], [s, c]]
            for lane in range(6):
                origin = [ends[1], lane * width]
                end = [ends[2], lane * width]
                net.add_lane('s2', 's3', StraightLane(origin, end, width=width, line_types=line_types[lane]))
            
            # third section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, c]]
            for lane in range(5):
                origin = [ends[2], lane * width]
                end = [ends[3], lane * width]
                net.add_lane('s3', 's4', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            # merge_out lanes
            net.add_lane('s3', 'merge_out', StraightLane([ends[2], 5*width], [1550/3.281, 7*width], width=width, line_types=[c, c], forbidden=True))

            self.road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])
        
        elif self.scene == 'i-80':
            length = 1700 / 3.281
            lanes = 6 
            width = 12 / 3.281
            ends = [0, 600/3.281, 700/3.281, 900/3.281, length]
            
            # first section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, n], [s, c]]
            for lane in range(lanes):
                origin = [ends[0], lane * width]
                end = [ends[1], lane * width]
                net.add_lane('s1', 's2', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            # merge_in lanes
            net.add_lane('s1', 's2', StraightLane([380/3.281, 7.1*width], [ends[1], 6*width], width=width, line_types=[c, c], forbidden=True))

            # second section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, n], [s, n]]
            for lane in range(lanes):
                origin = [ends[1], lane * width]
                end = [ends[2], lane * width]
                net.add_lane('s2', 's3', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            # merge_in lanes
            net.add_lane('s2', 's3', StraightLane([ends[1], 6*width], [ends[2], 6*width], width=width, line_types=[s, c]))

            # third section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, n], [s, n]]
            for lane in range(lanes):
                origin = [ends[2], lane * width]
                end = [ends[3], lane * width]
                net.add_lane('s3', 's4', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            # merge_in lane
            net.add_lane('s3', 's4', StraightLane([ends[2], 6*width], [ends[3], 5*width], width=width, line_types=[n, c]))

            # forth section
            line_types = [[c, n], [s, n], [s, n], [s, n], [s, n], [s, c]]
            for lane in range(lanes):
                origin = [ends[3], lane * width]
                end = [ends[4], lane * width]
                net.add_lane('s4', 's5', StraightLane(origin, end, width=width, line_types=line_types[lane]))

            self.road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])

    def _create_vehicles(self, reset_time):
        """
        Create ego vehicle and NGSIM vehicles and add them on the road.
        """
        whole_trajectory = self.process_raw_trajectory(self.ego_trajectory) # self.ego_trajectory（生の軌跡データ）を process_raw_trajectory に渡して処理．座標系調整・単位変換（feet → m）を行い、NumPy 配列に変換
        ego_trajectory = whole_trajectory[reset_time:] # これがシミュレーション開始時点からの軌跡データ
        ego_acc = (whole_trajectory[reset_time][2] - whole_trajectory[reset_time-1][2]) / 0.1 # 初期加速度を計算
        self.vehicle = HumanLikeVehicle.create(self.road, self.vehicle_id, ego_trajectory[0][:2], self.ego_length, self.ego_width,
                                               ego_trajectory, acc=ego_acc, velocity=ego_trajectory[0][2], human=self.human, IDM=self.IDM) # HumanLikeVehicle.create(...) が 自車の Vehicle インスタンス を作成． 
        self.road.vehicles.append(self.vehicle) # その自車両を道路上に「追加」するための準備 

        for veh_id in self.surrounding_vehicles: # 周囲車両（ego 以外）のIDリストを順に処理するループ
            other_trajectory = self.process_raw_trajectory(self.trajectory_set[veh_id]['trajectory'])[reset_time:] # 各周囲車両の軌跡データを取り出し、処理（座標・単位変換）．reset_time: 以降のフレームのみ使用
            self.road.vehicles.append(NGSIMVehicle.create(self.road, veh_id, other_trajectory[0][:2], self.trajectory_set[veh_id]['length']/3.281,
                                                          self.trajectory_set[veh_id]['width']/3.281, other_trajectory, velocity=other_trajectory[0][2])) # NGSIMVehicle.create(...) が 周囲車両の Vehicle インスタンス を作成


    def save_vehicle_snapshot(self):
        """
        現在の road.vehicles の状態を保存する。
        """

        snapshot = []
        for v in self.road.vehicles:
            if type(v).__name__ == "HumanLikeVehicle":
                # HumanLikeVehicle用の保存
                snapshot.append({
                    "cls": type(v),
                    "vehicle_ID": v.vehicle_ID,
                    #"position": v.position.copy(),  # 初期位置[181.89897594  18.4052874 ]
                    "position": [181.89897594, 18.4052874 ], 
                    "length": v.LENGTH,
                    "width": v.WIDTH,
                    "trajectory": v.ngsim_traj,    # または v.traj
                    "velocity": v.velocity,
                    "acc": v.acc,
                    "human": v.human,
                    "IDM": v.IDM
                })
            else:
                # IDMVehicleなどその他の車両用の保存
                snapshot.append({
                    "cls": type(v),
                    "position": v.position.copy(),
                    "heading": v.heading,
                    "velocity": v.velocity,
                    "target_lane_index": v.target_lane_index,
                    "target_velocity": v.target_velocity,
                    "length": v.LENGTH,
                    "width": v.WIDTH
                })
            #print(v, v.position)
        return snapshot


    def restore_vehicle_snapshot(self, snapshot, human=False, reset_time=20):
        """
        保存した snapshot から road.vehicles を完全復元する。
        """
        self.human = human # 人間の走行データを使うかどうかを指定するフラグ # True にすると人間の運転行動を模倣するようなモード
        self._create_road() # 道路ネットワークを生成する内部関数

        self.road.vehicles = []

        whole_trajectory = self.process_raw_trajectory(self.ego_trajectory) # self.ego_trajectory（生の軌跡データ）を process_raw_trajectory に渡して処理．座標系調整・単位変換（feet → m）を行い、NumPy 配列に変換
        ego_trajectory = whole_trajectory[reset_time:] # これがシミュレーション開始時点からの軌跡データ
        ego_acc = (whole_trajectory[reset_time][2] - whole_trajectory[reset_time-1][2]) / 0.1 # 初期加速度を計算

        self.vehicle = HumanLikeVehicle.create(self.road, self.vehicle_id, ego_trajectory[0][:2], self.ego_length, self.ego_width,
                                               ego_trajectory, acc=ego_acc, velocity=ego_trajectory[0][2], human=self.human, IDM=self.IDM) # HumanLikeVehicle.create(...) が 自車の Vehicle インスタンス を作成． 
        self.road.vehicles.append(self.vehicle) # その自車両を道路上に「追加」するための準備 

        for data in snapshot:  # ← ここで snapshot はリストなので、1台ずつ取り出す
            cls = data["cls"]
            if cls.__name__ == "IDMVehicle":
                v = IDMVehicle.create(
                    self.road,
                    position=data["position"],
                    heading=data.get("heading", 0),
                    velocity=data.get("velocity", 0),
                    target_lane_index=data.get("target_lane_index", None),
                    target_velocity=data.get("target_velocity", 15),
                    length=data.get("length", 4.0),
                    width=data.get("width", 2.0)
                )
                #print("確認します", data["position"], v.position, v.velocity, v.acc)
            elif cls.__name__ == "HumanLikeVehicle":
                continue
            else:
                raise ValueError(f"Unsupported vehicle type: {cls.__name__}")

            self.road.vehicles.append(v)
            #print(self.road.vehicles[-1])
            #print(v, v.position)

        self.steps = 0 # 環境内のシミュレーションステップ数をリセット
        return super(NGSIMEnv, self).reset() # super() は親クラス (AbstractEnv) の reset() メソッドを呼び出し． # NGSIM_env_9_merge.envs.common.abstract.pyのreset関数が動く．





    def step(self, action=None):
        """
        Perform a MDP step
        """
        if self.road is None or self.vehicle is None: # 環境の中に「道路 (self.road)」と「車両 (self.vehicle)」が存在しない場合はエラーを出す
            raise NotImplementedError("The road and vehicle must be initialized in the environment implementation")

        features = self._simulate(action) # _simulate() は、指定された action を実際に適用し、車両や周囲の環境を1ステップ先へ進める関数
        obs = self.observation.observe() # エージェント（車両）から見える情報を観測として取得．self.observation は観測空間（観測器）を表すオブジェクトで、observe() が現在の状態をまとめて返す
        terminal = self._is_terminal() # エピソードが終了したかどうかを判定．例：事故発生 (self.vehicle.crashed == True)．走行区間の終了．オフロードに出た．terminal は True なら終了、False なら続行
        #if terminal:
            #print("終了します")

        # 学習アルゴリズムの解析やデバッグ用に追加情報をまとめた辞書
        info = {
            "velocity": self.vehicle.velocity, # 現在の速度
            "crashed": self.vehicle.crashed, # 衝突したかどうか
            'offroad': not self.vehicle.on_road, # オフロードに出たかどうか
            "action": action, # エージェントが取った行動
            "time": self.time # 現在のシミュレーション時間ステップ
        }

        return obs, features, terminal, info

    def _simulate(self, action):
        """
        Perform several steps of simulation with the planned trajectory
        """
        trajectory_features = [] # 各シミュレーションステップで得られる特徴量（self._features()の出力）を保存するリスト
        self.trajectory_positions = []  # ここに各ステップの位置を保存
        if self.human:
            self.human_trajectory_positions = []  # ここに各ステップの位置を保存

        T = action[2] if action is not None else 5 # action が [目標位置, 目標速度, 時間] のような構造なら、action[2] が予定走行時間

        for i in range(int(T * self.SIMULATION_FREQUENCY)-1): # T秒間をシミュレーションするループ（1秒あたりのステップ数は self.SIMULATION_FREQUENCY）．1秒あたり SIMULATION_FREQUENCY 回（例：10Hz や 20Hz）シミュレーションする # AbstractEnvよりSIMULATION_FREQUENCYは10となっている
            if i == 0: # 最初のステップのみ、計画された軌跡を車両にセット
                if action is not None: # sampled goal # サンプリングされた目標値が与えられた場合
                    self.vehicle.trajectory_planner(action[0], action[1], action[2]) # 目標位置、目標速度、予定走行時間を車両の軌跡プランナーに渡す # 与えられた action（例：目標位置・速度・到達時間）を使って、将来の軌跡を計画
                else: # human goal # 人間の走行データを使う場合
                    self.vehicle.trajectory_planner(self.vehicle.ngsim_traj[self.vehicle.sim_steps+T*10][1], 
                                                   (self.vehicle.ngsim_traj[self.vehicle.sim_steps+T*10][0]-self.vehicle.ngsim_traj[self.vehicle.sim_steps+T*10-1][0])/0.1, T) # 人間の走行データから目標位置と速度を計算し、軌跡プランナーに渡す
                    #print("human start:", self.vehicle.ngsim_traj[0][1], self.vehicle.ngsim_traj[0][0] )
                    #print("human goal:", self.vehicle.ngsim_traj[self.vehicle.sim_steps+T*10][1], self.vehicle.ngsim_traj[self.vehicle.sim_steps+T*10][0] )
                self.run_step = 1 # 計画された軌跡のステップカウンタをリセット

            self.road.act(self.run_step) # 道路上の全車両に対して行動を実行させる．ego車両は計画された軌跡に従い、周囲車両はNGSIMデータに基づく行動を取る
            self.road.step(1/self.SIMULATION_FREQUENCY) # 道路上の全車両の状態を1ステップ進める．1/self.SIMULATION_FREQUENCY はステップ時間（例：0.1秒）
            self.time += 1 # 環境全体の時間ステップを進める
            self.run_step += 1 # 計画された軌跡のステップカウンタを進める



             # --- ここで位置を取得して保存 ---
            ego_vehicle = self.vehicle  # 自車
            ego_pos = {'x': ego_vehicle.position[0], 'y': ego_vehicle.position[1]}
            #print(v.LENGTH, v.WIDTH)

            surrounding_pos = []
            for v in self.road.vehicles:
                if v is not ego_vehicle:
                    surrounding_pos.append({'x': v.position[0], 'y': v.position[1]})

            self.trajectory_positions.append({
                'ego': ego_pos,
                'surrounding': surrounding_pos
            })

            # 🔵 human=True の場合は人間の軌跡として記録（ego だけ）
            if self.human:
                #ego_pos['x'] += 6
                self.human_trajectory_positions.append({
                    'ego': ego_pos
                })
            #print(self.human_trajectory_positions)
            #print(self.human_trajectory_positions)



            features = self._features() # 現在の状態から特徴量を計算．_features() は手作りの特徴量を計算する関数
            trajectory_features.append(features) # 現在の特徴量をリストに追加
                
                
            
            self._automatic_rendering() # 自動レンダリングを行う関数（可視化が有効な場合に画面表示を更新） # 親クラス(abstract.py)の_automatic_render関数が呼ばれる

            # Stop at terminal states
            if self.done or self._is_terminal() and not self.human: # エピソードが終了状態になったらループを抜ける
            #if self.done or self._is_terminal():
                break

        #print("human trajectory:", ego_pos)
        self.enable_auto_render = False # シミュレーション終了後、自動レンダリングを無効化

        human_likeness = features[-1] # 最後の特徴量セットの最後の要素（人間らしさスコア）を取得
        interaction = np.max([feature[-2] for feature in trajectory_features]) # 軌跡全体での最大の相互作用スコアを計算
        trajectory_features = np.sum(trajectory_features, axis=0) # 軌跡全体の特徴量をステップごとに合計 # axis=0は要素ごとにという意味
        trajectory_features[-1] = human_likeness # 最後の要素を人間らしさスコアに更新

        #if self.human:
            #print("結果を表示しまーす", self.human_trajectory_positions)
        
        return trajectory_features # 合計された特徴量を返す

    def _features(self):
        """
        Hand-crafted features
        :return: the array of the defined features
        """
        # ego motion # 自車の運動（位置・速度・加速度・加加速度）」 を求める重要な部分です。つまり、ego車（＝学習対象の車）がどんな動きをしているかを数値化している
        ego_longitudial_positions = self.vehicle.traj.reshape(-1, 2)[self.time-3:, 0] # reshape(-1, 2)：軌跡データを [x, y] 形式に変換． [self.time-3:, 0]：現在時刻 self.time の3フレーム前から今まで（直近3フレーム）を取り出し、[ , 0] で x 成分（＝前後方向）だけを抽出 # 直近の前後方向の位置履歴（x座標）」を取り出している
        ego_longitudial_speeds = (ego_longitudial_positions[1:] - ego_longitudial_positions[:-1]) / 0.1 if self.time >= 3 else [0] # 過去3フレームの間で、前後方向の速度を求めている
        ego_longitudial_accs = (ego_longitudial_speeds[1:] - ego_longitudial_speeds[:-1]) / 0.1 if self.time >= 3 else [0] # 過去の速度変化から、前後方向の加速度を算出している
        ego_longitudial_jerks = (ego_longitudial_accs[1:] - ego_longitudial_accs[:-1]) / 0.1 if self.time >= 3 else [0] # 運転の滑らかさ」を評価するための値。jerkが大きい → 急な加減速が多く、快適性が低い

        ego_lateral_positions = self.vehicle.traj.reshape(-1, 2)[self.time-3:, 1] # 直近の横方向の位置履歴（y座標）
        ego_lateral_speeds = (ego_lateral_positions[1:] - ego_lateral_positions[:-1]) / 0.1 if self.time >= 3 else [0] # 横方向の速度を計算
        ego_lateral_accs = (ego_lateral_speeds[1:] - ego_lateral_speeds[:-1]) / 0.1 if self.time >= 3 else [0] # 横方向の加速度

        # travel efficiency
        ego_speed = abs(ego_longitudial_speeds[-1]) # 最新の前後方向の速度．車がどれくらい速く走っているか（効率性）」を評価

        # comfort
        ego_longitudial_acc = ego_longitudial_accs[-1] # 前後方向の加速度 [m/s²]
        ego_lateral_acc = ego_lateral_accs[-1] # 横方向の加速度 [m/s²]
        ego_longitudial_jerk = ego_longitudial_jerks[-1] # 前後方向のジャーク（加加速度） [m/s³]
 
        # time headway front (THWF) and time headway behind (THWB)
        THWFs = [100]; THWBs = [100] # THWFs: ego車から見た前方車との時間的距離（Time Headway Front）を入れるリスト。THWBs: ego車から見た後方車との時間的距離（Time Headway Behind）を入れるリスト。
        for v in self.road.vehicles: # 道路上のすべての車両 v をチェック
            if v.position[0] > self.vehicle.position[0] and abs(v.position[1]-self.vehicle.position[1]) < self.vehicle.WIDTH and self.vehicle.velocity >= 1: # egoより前方にいる車 かつ.  同一車線または非常に近い横位置（車線が近い) かつ　ego車が動いている（停止中は除外）時
                THWF = (v.position[0] - self.vehicle.position[0]) / self.vehicle.velocity # (距離差) / ego速度 → 何秒後にその車に追いつくか（時間的車間距離 [s]）を計算
                THWFs.append(THWF) 
            elif v.position[0] < self.vehicle.position[0] and abs(v.position[1]-self.vehicle.position[1]) < self.vehicle.WIDTH and v.velocity >= 1: # egoより後方にいる車．同じ車線近辺．後続車 v が走行中
                THWB = (self.vehicle.position[0] - v.position[0]) / v.velocity # ego車との後方時間的距離（「何秒で追いつかれるか」）
                THWBs.append(THWB)

        # 最小値を取って指数変換
        THWF = np.exp(-min(THWFs)) # min(THWFs) → 一番近い（＝最も危険な）前方車との距離を抽出 # ここのTHWFsが大きくなりすぎたら，np.exp(-x)のxが大きくなりすぎて，オーバーフローする可能性あり．(実際にid=4で発生した)
        THWB = np.exp(-min(THWBs)) # np.exp(-x) → 安全度を0〜1スケールに変換する非線形関数

        # avoid collision
        collision = 1 if self.vehicle.crashed or not self.vehicle.on_road else 0 # 事故を起こしたら報酬を大きく減らすために、1 or 0 のバイナリ値で表現

        # interaction (social) impact
        social_impact = 0 # ego車の運転が周囲の人間ドライバーに与える影響を評価
        for v in self.road.vehicles: # 周囲にいるすべての車（v）をチェック
            if isinstance(v, NGSIMVehicle) and v.overtaken and v.velocity != 0: # isinstance(v, NGSIMVehicle)：人間運転の実測データ車両だけ対象．v.overtaken：ego車に**追い越された（overtaken）**車両．v.velocity != 0：停止中の車は除外
                social_impact += np.abs(v.velocity - v.velocity_history[-1])/0.1 if v.velocity - v.velocity_history[-1] < 0 else 0 # v.velocity_history[-1]: 直前の時刻での速度。v.velocity - v.velocity_history[-1]: 直近の速度変化。それが 負（減速） のときだけ評価

        ################合流車線にいる場合に着目した報酬関数######################
        execute = True # 強制実行フラグ（デバッグ用）(これはずっとTrueのままにしておく結果が出なかったから)

        if self.vehicle.lane_index[2] == 5 or execute:

            #merge_lane = 5 #GPTが考えたやつ
            #merge_lane = 4 #俺が考えたやつ
            merge_lane = self.vehicle.lane_index[2] - 1
            # 初期値を設定
            #merge_feature = 0
            #merge_feature = ego_acc
            #for v in self.road.vehicles:
                #print(v.lane_index)

            # あとこれに，s2とs3の区間の間っていう条件を追加してもいいかもね

            D_front = 50  # 前方50m以内
            D_back  = 50  # 後方50m以内

            ego_lane = self.vehicle.lane_index
            #print("Ego車のlane_index:", ego_lane)

            # 隣レーンの前50mに車がいるか調べる
            front_vehicles = [
                v for v in self.road.vehicles
                if v.lane_index[2] == merge_lane
                and 0 <= (v.position[0] - self.vehicle.position[0]) <= D_front
            ]   

            # 隣レーンの後50mに車がいるか調べる
            behind_vehicles = [
                v for v in self.road.vehicles
                if v.lane_index[2] == merge_lane
                and -D_back <= (v.position[0] - self.vehicle.position[0]) < 0
            ]

            # 隣レーンギャップ
            side_vehicles = [
                v for v in self.road.vehicles
                if abs(v.lane_index[2] - merge_lane) == 1
                and abs(v.position[0] - self.vehicle.position[0]) <= D_front
            ]

            ################GPTさんのやつ##################################################
            # 連続特徴量の計算
            if front_vehicles:
                front_vehicle = min(front_vehicles, key=lambda v: v.position[0])
                dist_front = front_vehicle.position[0] - self.vehicle.position[0]
                rel_v_front = self.vehicle.velocity - front_vehicle.velocity
            else:
                dist_front = D_front
                rel_v_front = 0

            if behind_vehicles:
                behind_vehicle = max(behind_vehicles, key=lambda v: v.position[0])
                dist_back = self.vehicle.position[0] - behind_vehicle.position[0]
                rel_v_back = self.vehicle.velocity - behind_vehicle.velocity
            else:
                dist_back = D_back
                rel_v_back = 0

            if side_vehicles:
                side_front = min([v.position[0] for v in side_vehicles]) - self.vehicle.position[0]
                side_back  = self.vehicle.position[0] - max([v.position[0] for v in side_vehicles])
            else:
                side_front = D_front
                side_back  = D_back
            ##############################################################################



            ################単純に前方に車がいるかどうかで減速・加速を判断######################

            # egoの最新の縦方向加速度
            ego_acc = ego_longitudial_accs[-1] if len(ego_longitudial_accs) > 0 else 0

            # 速度差分（直近2フレーム）
            if len(ego_longitudial_speeds) >= 2:
                ego_speed_diff = ego_longitudial_speeds[-1] - ego_longitudial_speeds[-2]
            else:
                ego_speed_diff = 0


            # 合流心理報酬特徴量
            if front_vehicles and behind_vehicles:
                #print("渋滞してるよー")
                merge_feature = -ego_acc  # 渋滞: 減速が正
                #merge_feature = -ego_speed_diff  # 渋滞: 減速が正
            elif behind_vehicles:
                #print("後方のみだよー")
                merge_feature = ego_acc   # 後方のみ: 加速が正
                #merge_feature = ego_speed_diff 
            elif not front_vehicles and not behind_vehicles:
                #print("車いないよー")
                merge_feature = ego_acc   # 車がいない: 加速が正
                #merge_feature = ego_speed_diff 
            else:
                #print("前方のみだよー")
                merge_feature = -ego_acc  # 前方のみの場合は減速が正
                #merge_feature = -ego_speed_diff 
            ##############################################################################

            ##############################################################################

            #merge_feature = 0  # 初期化

            ######################################################################
            # Merge ramp distance feature based on rm = -exp(-(x-L)^2/(10L))
            ######################################################################

            # ❶ ランプ区間の終端位置（合流開始位置）
            #L = 420  # 例：実験環境のランプ終端 x 座標（要調整）

            #x = self.vehicle.position[0]  # ego の進行方向位置 (m)

            # ❷ ego がランプ上にいるかどうかの判定
            # lane_index (type, start, ID) の ID が merge_lane の場合にランプにいるとみなす
            #if self.vehicle.lane_index[2] == merge_lane:
                #merge_distance = -np.exp(-((x - L) ** 2) / (10 * L))
            #else:
                #merge_distance = 0.001

            #print("merge_distance:", merge_distance)

            # ★ 直前速度を保持するための辞書
            if not hasattr(self, "_prev_vel"):
                self._prev_vel = {}


            # --- Simple Gap Acceptance (distance-based) ---

            if front_vehicles:
                front_vehicle = min(front_vehicles, key=lambda v: v.position[0])
                #dist_front = front_vehicle.position[0] - self.vehicle.position[0]
                GA_front = front_vehicle.position[0] - self.vehicle.position[0]
                GA_front_v = front_vehicle.velocity  # new: 前方車の速度
                #GA_front_v = self.vehicle.velocity- front_vehicle.velocity  # new: 前方車の速度


                # 初回は加速度0
                prev_v = self._prev_vel.get(front_vehicle, GA_front_v)
                GA_front_a = (GA_front_v - prev_v) / 0.1

                # 保存
                self._prev_vel[front_vehicle] = GA_front_v

                GA_front_a = np.clip(GA_front_a / 3.0, -1.0, 1.0)
            else:
                #dist_front = D_front
                GA_front = D_front
                GA_front_v = 0 # 0割を防止するための小さな値
                GA_front_a = 0

            if behind_vehicles:
                behind_vehicle = max(behind_vehicles, key=lambda v: v.position[0])
                #dist_back = self.vehicle.position[0] - behind_vehicle.position[0]
                GA_back = self.vehicle.position[0] - behind_vehicle.position[0]
                GA_back_v = behind_vehicle.velocity  # new: 後方車の速度
                #GA_back_v = self.vehicle.velocity - behind_vehicle.velocity  # new: 後方車の速度

                prev_v = self._prev_vel.get(behind_vehicle, GA_back_v)
                GA_back_a = (GA_back_v - prev_v) / 0.1
                self._prev_vel[behind_vehicle] = GA_back_v

                GA_back_a = np.clip(GA_back_a / 3.0, -1.0, 1.0)
            else:
                #dist_back = D_back
                GA_back = D_back
                GA_back_v= 0 # 0割を防止するための小さな値
                GA_back_a = 0

            if front_vehicles and behind_vehicles:
                distance = GA_back - GA_front
            else:
                distance = 0



            # 前方車がいない → 隙間十分　　
            # 後方車がいない → 隙間十分
            #GA_front = min(dist_front, 50.0) / 50.0 if front_vehicles else 1.0
            #GA_back  = min(dist_back, 50.0) / 50.0 if behind_vehicles else 1.0


            # ============================
            # 隣レーンの交通量を特徴量として追加
            # ============================

            # 隣レーンにいる車の総数（前後±50m）
            num_side_cars = len(front_vehicles) + len(behind_vehicles)

            # 正規化：多すぎる場合は1.0にクリップ
            side_density = min(num_side_cars / 10.0, 1.0)  # 10台以上なら飽和
            side_density = max(side_density, 0)

            ##########################################################
            # 隣レーン平均速度 vs 自レーン平均速度
            ##########################################################

            # 1) 自レーンの車（前後50m）
            same_lane_cars = [
                v for v in self.road.vehicles
                if v.lane_index[2] == self.vehicle.lane_index[2]
                and abs(v.position[0] - self.vehicle.position[0]) <= 50
            ]

            # 2) 隣レーンの車（前後50m）
            neighbor_lane_cars = [
                v for v in self.road.vehicles
                if abs(v.lane_index[2] - self.vehicle.lane_index[2]) == 1
                and abs(v.position[0] - self.vehicle.position[0]) <= 50
            ]

            # 速度平均（いなければ自分の速度とする → ゼロ除算・学習不安定回避）
            same_lane_speed = np.mean([v.velocity for v in same_lane_cars]) if same_lane_cars else self.vehicle.velocity
            neighbor_lane_speed = np.mean([v.velocity for v in neighbor_lane_cars]) if neighbor_lane_cars else self.vehicle.velocity

            # 差分（隣レーン - 自レーン）
            lane_speed_diff = neighbor_lane_speed - same_lane_speed

            # 正規化（速度差 [-20, 20] km/h ≒ [-5.5, 5.5] m/s としてクリップ）
            #lane_speed_diff = np.clip(lane_speed_diff / 10.0, -1.0, 1.0)



            # ============================
            # 白線からの距離を特徴量として追加
            # ============================

            # ① Ego がいるレーンを取得
            ego_lane_obj = self.road.network.get_lane(self.vehicle.lane_index)

            # ② Ego 車両の横方向位置（y座標）
            ego_y = self.vehicle.position[1]

            # ③ レーン幅（white line boundary に必要）
            lane_width = ego_lane_obj.width  # highway-env standard: 4 m

            # ④ レーン中心から見た白線（境界）の位置
            #    ego_lane_obj.position(x, 0)[1] で centerline の y を取得
            lane_center_y = ego_lane_obj.position(self.vehicle.position[0], 0)[1]

            left_boundary_y  = lane_center_y + lane_width / 2  # 上側白線
            right_boundary_y = lane_center_y - lane_width / 2  # 下側白線

            # ⑤ 白線までの距離（絶対値）を計算し、最小距離を採用
            dist_left  = abs(ego_y - left_boundary_y)
            dist_right = abs(ego_y - right_boundary_y)
            nearest_lane_marking = min(dist_left, dist_right)

            # ⑥ 正規化（0～1）※ 近づくほど 1 になるように
            #    距離0m → 1（白線に乗っている）
            #    距離2m → 0（普通に走行）
            lane_marking_feature = np.exp(-nearest_lane_marking)  # exp(-d)
            ######################################################################
        else:
            merge_feature = 0
            dist_front = 0; rel_v_front = 0
            dist_back  = 0; rel_v_back  = 0
            side_front = 0; side_back   = 0
            GA_front_v = 0; GA_front_a  = 0
            GA_back_v  = 0; GA_back_a   = 0
            GA_front   = 0; GA_back = 0


        #lane = self.vehicle.lane_index[2]  # lane_index[2] が現在のレーン番号
        #if lane == 6:
            #lane_fet = 1
        #else:
            #lane_fet = -1

        # ego vehicle human-likeness
        #print(self.human_trajectory_positions)
        #print(self.human_trajectory_positions)
        ego_likeness = self.vehicle.calculate_human_likeness(self.human_trajectory_positions) # ego車の行動（軌跡・速度変化・加速度など）が、実際の人間運転データにどれだけ近いか を定量化する関数

        # feature array
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, dist_front, dist_back, side_front, side_back, ego_likeness]) 
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, side_front, side_back, ego_likeness]) 
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_distance, ego_likeness]) 

        fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            THWF, THWB, collision, social_impact, merge_feature, ego_likeness]) # 特徴量が9個のバージョン
        
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #collision, social_impact, ego_likeness]) # 特徴量が6個のバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, lane_fet, ego_likeness]) # 特徴量が9個のバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, GA_back, GA_back_v, GA_front, ego_likeness]) # 特徴量が12個のバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, GA_back, GA_back_v, GA_front, GA_front_v, ego_likeness]) # 特徴量が12個のバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, GA_back, GA_front, ego_likeness]) # 車両（ego 車両）の走行状態を表す 9個の特徴量（features） を1つのベクトルとしてまとめている
        
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, GA_back, GA_back_v, GA_front, GA_front_v, ego_likeness]) # 特徴量が12個に増えたバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_feature, GA_back, GA_back_v, GA_front, GA_front_v,ego_likeness]) # 特徴量が13個に増えたバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_feature, GA_back, GA_back_v, GA_front, GA_front_v, distance, ego_likeness]) # 特徴量が14個に増えたバージョン

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_feature, GA_back, GA_back_v, GA_front, GA_front_v, lane_marking_feature, ego_likeness])

        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_feature, GA_back, GA_back_v, GA_back_a, GA_front, GA_front_v, GA_front_a, side_density, lane_speed_diff, ego_likeness])
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, merge_feature, GA_back, GA_back_v, GA_back_a, GA_front, GA_front_v, GA_front_a, side_density, lane_speed_diff, ego_likeness])
        #fetures = np.array([ego_speed, abs(ego_longitudial_acc), abs(ego_lateral_acc), abs(ego_longitudial_jerk),
                            #THWF, THWB, collision, social_impact, ego_likeness])
        #print(fetures[8])
        #print(fetures)

        return fetures

    def _is_terminal(self):
        """
        The episode is over if the ego vehicle crashed or go off road or the time is out.
        """
        return self.vehicle.crashed or self.time >= self.duration or self.vehicle.position[0] >= 2150/3.281 or not self.vehicle.on_road
    
    def sampling_space(self):
        """
        The target sampling space (longitudinal speed and lateral offset)
        """
        lane_center = self.vehicle.lane.start[1] # 車線の中心のy座標を取得 # 
        current_y = self.vehicle.position[1] # 現在の車両のy座標を取得 # self.vehicleがngsim_env.pyの164行目で作成されたHumanLikeVehicleインスタンスである．そこのhumandriving.pyのpositionを参照している．
        current_speed = self.vehicle.velocity # 現在の車両の速度を取得 # self.vehicleがngsim_env.pyの164行目で作成されたHumanLikeVehicleインスタンスである．そこのhumandriving.pyのvelocityを参照している．
        lateral_offsets = np.array([lane_center-12/3.281, current_y, lane_center+12/3.281]) # 車線の左端、現在位置、右端のy座標を計算して配列に格納
        #lateral_offsets = np.linspace(current_y - 4.0, current_y + 4.0, 10)
        min_speed = current_speed - 5 if current_speed > 5 else 0 # 最小速度を計算（現在速度-5m/s、ただし0未満にはならないようにする）
        max_speed = current_speed + 5 # 最大速度を計算（現在速度+5m/s）
        target_speeds = np.linspace(min_speed, max_speed, 10) # 最小速度から最大速度までを10等分した配列を作成

        return lateral_offsets, target_speeds # 目標の横方向オフセットと速度の配列を返す
