from __future__ import division, print_function
import numpy as np
import matplotlib.pyplot as plt
from NGSIM_env_13_merge.vehicle.control import ControlledVehicle
from NGSIM_env_13_merge import utils
from NGSIM_env_13_merge.vehicle.dynamics import Vehicle
from NGSIM_env_13_merge.vehicle.behavior import IDMVehicle
from NGSIM_env_13_merge.vehicle.control import MDPVehicle
from NGSIM_env_13_merge.vehicle.planner import planner

class NGSIMVehicle(IDMVehicle):
    """
    Use NGSIM human driving trajectories.
    """
    # Longitudinal policy parameters
    ACC_MAX = 5.0 # [m/s2]  """Maximum acceleration."""
    COMFORT_ACC_MAX = 3.0 # [m/s2]  """Desired maximum acceleration."""
    COMFORT_ACC_MIN = -3.0 # [m/s2] """Desired maximum deceleration."""
    DISTANCE_WANTED = 1.0 # [m] """Desired jam distance to the front vehicle."""
    TIME_WANTED = 0.5 # [s]  """Desired time gap to the front vehicle."""
    DELTA = 4.0  # [] """Exponent of the velocity term."""

    # Lateral policy parameters [MOBIL]
    POLITENESS = 0.1  # in [0, 1]
    LANE_CHANGE_MIN_ACC_GAIN = 0.2 # [m/s2]
    LANE_CHANGE_MAX_BRAKING_IMPOSED = 2.0 # [m/s2]
    LANE_CHANGE_DELAY = 1.0  # [s]

    # Driving scenario
    SCENE = 'us-101'

    def __init__(self, road, position, # road: 道路オブジェクト, position: 初期位置(x,y)
                 heading=0, # heading: 初期向き(ラジアン)
                 velocity=0, # velocity: 初期速度(m/s)
                 target_lane_index=None, # target_lane_index: 目標車線インデックス
                 target_velocity=None, # target_velocity: 目標速度(m/s)
                 route=None, # route: ルート情報
                 enable_lane_change=False, # only changed here # enable_lane_change: 車線変更を有効にするかどうか
                 timer=None, # timer: タイマー
                 vehicle_ID=None, v_length=None, v_width=None, ngsim_traj=None): # vehicle_ID: NGSIM車両ID, v_length: 車両長さ, v_width: 車両幅, ngsim_traj: NGSIM軌跡データ
        super(NGSIMVehicle, self).__init__(road, position, heading, velocity, target_lane_index, target_velocity, route, enable_lane_change, timer) # 親クラス(IDMVehicle)の初期化メソッドを呼び出し

        self.ngsim_traj = ngsim_traj # NGSIM軌跡データをインスタンス変数に格納
        self.traj = np.array(self.position) # 軌跡データをNumPy配列に変換して格納
        self.vehicle_ID = vehicle_ID # NGSIM車両IDをインスタンス変数に格納
        self.sim_steps = 0  # シミュレーションステップ数を初期化
        self.overtaken = False # 追い越しフラグを初期化
        self.appear = True if self.position[0] != 0 else False # 出現フラグを初期化
        self.velocity_history = [] # 速度履歴を初期化
        self.heading_history = [] # 進行方向履歴を初期化
        self.crash_history = [] # 衝突履歴を初期化
        self.overtaken_history = [] # 追い越し履歴を初期化

        # Vehicle length [m]
        self.LENGTH = v_length # 車両の長さ
        # Vehicle width [m]
        self.WIDTH = v_width  # 車両の幅
    
    # @classmethodの意味として，インスタンス(この場合では，x = NGSIMVehicle(...))がなくても，NGSIMVehicle.create(...)のようにクラスから直接呼び出せる．
    @classmethod
    def create(cls, road, vehicle_ID, position, v_length, v_width, ngsim_traj, heading=0, velocity=15):
        """
        Create a new NGSIM vehicle .

        :param road: the road where the vehicle is driving
        :param vehicle_id: NGSIM vehicle ID
        :param position: the position where the vehicle start on the road
        :param v_length: vehicle length
        :param v_width: vehicle width
        :param ngsim_traj: NGSIM trajectory
        :param velocity: initial velocity in [m/s]. If None, will be chosen randomly
        :param heading: initial heading

        :return: A vehicle with NGSIM position and velocity
        """

        v = cls(road, position, heading, velocity, vehicle_ID=vehicle_ID, v_length=v_length, v_width=v_width, ngsim_traj=ngsim_traj)

        return v

    def act(self):
        """
        Execute an action when NGSIM vehicle is overriden.

        :param action: the action
        """
        if not self.overtaken: # このNGSIM車両が制御を上書きされているか（override）」**を示している．通常は False（実データ通りに動く）．もし True の場合、この車両をシミュレーション制御に切り替えるという意味
            return

        if self.crashed: # 車両がクラッシュ状態なら行動を行わず停止
            return

        action = {} # この車両の行動（アクセル・ステアリング）を格納する辞書を初期化
        front_vehicle, rear_vehicle = self.road.neighbour_vehicles(self) # 道路上の周囲車両情報を取得します。→ この関数は「自分の前方・後方に最も近い車両」を返します。→ IDM（加減速モデル）や MOBIL（車線変更モデル）で必要

        # Lateral: MOBIL
        self.follow_road() # 自分の走行している道路形状に沿うように基礎的な向きを維持
        if self.enable_lane_change: # enable_lane_change が True のとき
            self.change_lane_policy() # MOBIL（Minimizing Overall Braking Induced by Lane changes）という車線変更モデルを用いて、「今 lane change すべきか」を判断します
        action['steering'] = self.steering_control(self.target_lane_index) # 車線変更が決まった場合、ターゲット車線に合わせるためのステアリング角度を計算

        # Longitudinal: IDM
        action['acceleration'] = self.acceleration(ego_vehicle=self, front_vehicle=front_vehicle, rear_vehicle=rear_vehicle) # IDM（Intelligent Driver Model）を用いて、前方車との距離や相対速度から適切な加減速を計算します。ここで ego_vehicle=self として渡すのは、「このNGSIM車両自身を主体として扱う」ため
        action['acceleration'] = np.clip(action['acceleration'], -self.ACC_MAX, self.ACC_MAX) # 物理的に不可能な急加速・急減速を防ぐため、加速度を上限 (ACC_MAX) と下限で制限
        self.action = action # 計算した行動（steering・acceleration）を保存

    def step(self, dt):
        """
        Update the state of a NGSIM vehicle.
        If the front vehicle is too close, use IDM model to override the NGSIM vehicle.
        """
        self.appear = True if self.ngsim_traj[self.sim_steps][0] != 0 else False
        self.timer += dt
        self.sim_steps += 1
        self.heading_history.append(self.heading)
        self.velocity_history.append(self.velocity)
        self.crash_history.append(self.crashed)
        self.overtaken_history.append(self.overtaken)

        # Check if need to overtake
        front_vehicle, rear_vehicle = self.road.neighbour_vehicles(self)
        if front_vehicle is not None and isinstance(front_vehicle, NGSIMVehicle) and front_vehicle.overtaken:
            gap = self.lane_distance_to(front_vehicle)
            desired_gap = self.desired_gap(self, front_vehicle)
        elif front_vehicle is not None and (isinstance(front_vehicle, HumanLikeVehicle) or isinstance(front_vehicle, MDPVehicle)):
            gap = self.lane_distance_to(front_vehicle)
            desired_gap = self.desired_gap(self, front_vehicle)
        else:
            gap = 100
            desired_gap = 50
  
        if gap >= desired_gap and not self.overtaken:
            self.position = self.ngsim_traj[self.sim_steps][:2]
            lateral_velocity = (self.ngsim_traj[self.sim_steps+1][1] - self.position[1])/0.1
            heading = np.arcsin(np.clip(lateral_velocity/utils.not_zero(self.velocity), -1, 1))
            self.heading = np.clip(heading, -np.pi/4, np.pi/4)     
            self.velocity = (self.ngsim_traj[self.sim_steps+1][0] - self.position[0])/0.1 if self.position[0] != 0 else 0
            self.target_velocity = self.velocity                    
            self.lane_index = self.road.network.get_closest_lane_index(self.position)
            self.lane = self.road.network.get_lane(self.lane_index)
        elif int(self.ngsim_traj[self.sim_steps][3]) == 0 and self.overtaken:          
            self.position = self.ngsim_traj[self.sim_steps][:2]
            self.velocity = self.ngsim_traj[self.sim_steps][2]
        else:
            self.overtaken = True

            # Determine the target lane
            target_lane = int(self.ngsim_traj[self.sim_steps][3])
            if self.SCENE == 'us-101':
                if target_lane <= 5:
                    if 0 < self.position[0] <= 560/3.281:
                        self.target_lane_index = ('s1', 's2', target_lane-1)
                    elif 560/3.281 < self.position[0] <= (698+578+150)/3.281:
                        self.target_lane_index = ('s2', 's3', target_lane-1)
                    else:
                        self.target_lane_index = ('s3', 's4', target_lane-1)
                elif target_lane == 6:
                    self.target_lane_index = ('s2', 's3', -1)
                elif target_lane == 7:
                    self.target_lane_index = ('merge_in', 's2', -1)
                elif target_lane == 8:
                    self.target_lane_index = ('s3', 'merge_out', -1)
            elif self.SCENE == 'i-80':
                if target_lane <= 6:
                    if 0 < self.position[0] <= 600/3.281:
                        self.target_lane_index = ('s1','s2', target_lane-1)
                    elif 600/3.281 < self.position[0] <= 700/3.281:
                        self.target_lane_index = ('s2','s3', target_lane-1)
                    elif 700/3.281 < self.position[0] <= 900/3.281:
                        self.target_lane_index = ('s3','s4', target_lane-1)
                    else:
                        self.target_lane_index = ('s4','s5', target_lane-1)
                elif target_lane == 7:
                    self.target_lane_index = ('s1', 's2', -1)

            super(NGSIMVehicle, self).step(dt)

        self.traj = np.append(self.traj, self.position, axis=0)

    def check_collision(self, other):
        """
        Check for collision with another vehicle.

        :param other: the other vehicle
        """
        if not self.COLLISIONS_ENABLED or not other.COLLISIONS_ENABLED or self.crashed or other is self:
            return

        # Fast spherical pre-check
        if np.linalg.norm(other.position - self.position) > self.LENGTH:
            return
        
        # if both vehicles are NGSIM vehicles and have not been overriden
        if isinstance(self, NGSIMVehicle) and not self.overtaken and isinstance(other, NGSIMVehicle) and not other.overtaken:
            return 

        # Accurate rectangular check
        if utils.rotated_rectangles_intersect((self.position, 0.9*self.LENGTH, 0.9*self.WIDTH, self.heading),
                                              (other.position, 0.9*other.LENGTH, 0.9*other.WIDTH, other.heading)) and self.appear:
            self.velocity = other.velocity = min([self.velocity, other.velocity], key=abs)
            self.crashed = other.crashed = True

class HumanLikeVehicle(IDMVehicle):
    """
    Create a human-like (IRL) driving agent.
    """    
    TAU_A = 0.2 # [s]
    TAU_DS = 0.1 # [s]
    PURSUIT_TAU = 1.5*TAU_DS # [s]
    KP_A = 1 / TAU_A
    KP_HEADING = 1 / TAU_DS
    KP_LATERAL = 1 / 0.2 # [1/s]
    MAX_STEERING_ANGLE = np.pi / 3  # [rad]
    MAX_VELOCITY = 30 # [m/s]

    def __init__(self, road, position, # road：車両を配置する道路オブジェクト． position：車両の初期位置（x,y）のリストまたは配列
                 heading=0, # heading：車両の初期向き（ラジアン）
                 velocity=0, # velocity：車両の初期速度（m/s）
                 acc=0, # acc：車両の初期加速度（m/s^2）
                 target_lane_index=None, # target_lane_index：目標車線のインデックス（タプル）
                 target_velocity=15, # 目標速度
                 route=None, # route：車両のルート（経路）
                 timer=None, # timer：シミュレーションタイマーオブジェクト
                 vehicle_ID=None, v_length=None, v_width=None, ngsim_traj=None, human=False, IDM=False): # vehicle_ID：車両のID． v_length：車両の長さ（m）． v_width：車両の幅（m）． ngsim_traj：NGSIMの軌跡データ． human：人間らしさを加えるかどうかのフラグ． IDM：IDMモデルを使うかどうかのフラグ
        super(HumanLikeVehicle, self).__init__(road, position, heading, velocity, target_lane_index, target_velocity, route, timer) # 親クラス（IDMVehicle）の初期化メソッドを呼び出し

        self.ngsim_traj = ngsim_traj # 外部から渡された軌跡データをインスタンス変数に格納
        self.traj = np.array(self.position) # 車両の現在位置を NumPy 配列として保持
        self.sim_steps = 0 # シミュレーションステップ数の初期化
        self.vehicle_ID = vehicle_ID # 車両IDをインスタンス変数に格納
        self.planned_trajectory = None # 計画された軌跡を格納する変数を初期化
        self.human = human # 人間らしさを加えるかどうかのフラグをインスタンス変数に格納
        self.IDM = IDM # IDM（Intelligent Driver Model）に基づく自動運転
        self.velocity_history = [] # 速度履歴を格納するリストを初期化
        self.heading_history = [] # 進行方向履歴を格納するリストを初期化
        self.crash_history = [] # 衝突履歴を格納するリストを初期化
        self.acc = acc # 初期加速度をインスタンス変数に格納
        self.steering_noise = None # ステアリングノイズを初期化
        self.acc_noise = None # 加速度ノイズを初期化

        self.LENGTH = v_length # Vehicle length [m] # 車両の長さをインスタンス変数に格納
        self.WIDTH = v_width # Vehicle width [m] # 車両の幅をインスタンス変数に格納

    # @classmethod が付いているので インスタンスを作らなくてもクラスから直接呼べる
    @classmethod
    def create(cls, road, vehicle_ID, position, v_length, v_width, ngsim_traj, heading=0, velocity=0, acc=0, target_velocity=15, human=False, IDM=False):
        """
        Create a human-like (IRL) driving vehicle in replace of a NGSIM vehicle.
        """
        v = cls(road, position, heading, velocity, acc, target_velocity=target_velocity, 
                vehicle_ID=vehicle_ID, v_length=v_length, v_width=v_width, ngsim_traj=ngsim_traj, human=human, IDM=IDM) # cls(...) は HumanLikeVehicle(...) と同じ意味引数を __init__ に渡して、初期化済みインスタンスを作成
       
        return v
    
    def trajectory_planner(self, target_point, target_speed, time_horizon):
        """
        Plan a trajectory for the human-like (IRL) vehicle.
        """
        s_d, s_d_d, s_d_d_d = self.position[0], self.velocity * np.cos(self.heading), self.acc # Longitudinal # s_d: 現在のx座標, s_d_d: 現在のx方向速度, s_d_d_d: 現在のx方向加速度
        c_d, c_d_d, c_d_dd = self.position[1], self.velocity * np.sin(self.heading), 0 # Lateral # c_d: 現在のy座標, c_d_d: 現在のy方向速度, c_d_dd: 現在のy方向加速度
        target_area, speed, T = target_point, target_speed, time_horizon # target_area: 目標y座標, speed: 目標速度, T: 時間ホライズン

        if not self.human: # もし，人間らしさを加えるフラグがFalseならば
            target_area += np.random.normal(0, 0.2) # 目標y座標に平均0，標準偏差0.2の正規分布ノイズを加える

        path = planner(s_d, s_d_d, s_d_d_d, c_d, c_d_d, c_d_dd, target_area, speed, T) # planner関数を呼び出して軌跡を計画 # init関数は呼ばれない． planner関数は，5次多項式を使って軌跡を計画する関数
        
        self.planned_trajectory = np.array([[x, y] for x, y in zip(path[0].x, path[0].y)]) # 計画された軌跡をNumPy配列に変換して格納 # path[0].x, path[0].y は軌跡の各時刻での座標。それらを (x, y) のペアにして numpy 配列に変換
        #[[10.0, 3.5],
        #[10.2, 3.48],
        #[10.4, 3.45],
        #...] みたいな感じ

        if self.IDM: # もし，IDMモデルを使うフラグがTrueならば
            self.planned_trajectory = None # 計画された軌跡をNoneに設定

        # if constant velocity:
        #time = np.arange(0, T*10, 1)
        #path_x = self.position[0] + self.velocity * np.cos(self.heading) * time/10
        #path_y = self.position[1] + self.velocity * np.sin(self.heading) * time/10
        #self.planned_trajectory = np.array([[x, y] for x, y in zip(path_x, path_y)])

    def act(self, step):
        if self.planned_trajectory is not None: # 事前に計画された走行経路（trajectory_planner() で作られたもの）→ つまり、「目標となる軌跡」がすでに存在する場合の分岐
            self.action = {'steering': self.steering_control(self.planned_trajectory, step),
                           'acceleration': self.velocity_control(self.planned_trajectory, step)} # steering_control() 関数を呼び出し、現在の状態と planned_trajectory をもとにどのくらいハンドルを切るか（曲がり角度）を決定． velocity_control() は軌跡上の目標速度と現在速度を比較して加速度を決定
        elif self.IDM: # 軌跡が計画されていないが、IDMモード（物理モデル）で動かす場合」の処理
            super(HumanLikeVehicle, self).act()
        else:
            return # 実際の実運転データセットを用いる

    def steering_control(self, trajectory, step):
        """
        Steer the vehicle to follow the given trajectory.

        1. Lateral position is controlled by a proportional controller yielding a lateral velocity command
        2. Lateral velocity command is converted to a heading reference
        3. Heading is controlled by a proportional controller yielding a heading rate command
        4. Heading rate command is converted to a steering angle

        :param trajectory: the trajectory to follow
        :return: a steering wheel angle command [rad]
        """
        target_coords = trajectory[step]
        # Lateral position control
        lateral_velocity_command = self.KP_LATERAL * (target_coords[1] - self.position[1])

        # Lateral velocity to heading
        heading_command = np.arcsin(np.clip(lateral_velocity_command/utils.not_zero(self.velocity), -1, 1))
        heading_ref = np.clip(heading_command, -np.pi/4, np.pi/4)

        # Heading control
        heading_rate_command = self.KP_HEADING * utils.wrap_to_pi(heading_ref - self.heading)

        # Heading rate to steering angle
        steering_angle = np.arctan(self.LENGTH / utils.not_zero(self.velocity) * heading_rate_command)
        steering_angle = np.clip(steering_angle, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)

        return steering_angle

    def velocity_control(self, trajectory, step):
        """
        Control the velocity of the vehicle.

        Using a simple proportional controller.

        :param trajectory: the trajectory to follow
        :return: an acceleration command [m/s2]
        """
        target_velocity = (trajectory[step][0] - trajectory[step-1][0]) / 0.1
        acceleration = self.KP_A * (target_velocity - self.velocity)

        return acceleration

    def step(self, dt):
        self.sim_steps += 1
        self.heading_history.append(self.heading)
        self.velocity_history.append(self.velocity)
        self.crash_history.append(self.crashed)

        super(HumanLikeVehicle, self).step(dt)
        
        self.traj = np.append(self.traj, self.position, axis=0)
    
    def calculate_human_likeness(self, human_traj):
        # --- ここ：NGSIM の代わりに自分で記録した human trajectory を使う ---
        # env を参照できる構造なら self.env でアクセス可能
        # [{ "ego": {x:..., y:...}}, ... ] → [[x,y], [x,y], ...] の形に変換
        #print(human_traj)
        traj = np.array([[step["ego"]["x"], step["ego"]["y"]] for step in human_traj])

        # 現在の ego の軌跡
        original_traj = traj.reshape(-1, 2)

        #original_traj = self.ngsim_traj[:self.sim_steps+1,:2] # 実際の NGSIM の人間運転軌跡．[:self.sim_steps+1, :2] によって、シミュレーション中と同じ長さ（ステップ数）までの [x, y] 座標を取り出し
        #if self.human and self.sim_steps < 10:
            #print("Original traj shape:", original_traj)
        #if self.human and self.sim_steps > 48:
            #print("Original traj shape:", original_traj)
        #print(self.sim_steps)
        #print("Original traj shape:", original_traj[self.sim_steps-1])
        ego_traj = self.traj.reshape(-1, 2) # シミュレーションで生成された AI（ego車）の軌跡．.reshape(-1, 2) で、時系列 [x, y] の形に整形
        #print(ego_traj[-1])
        #print(original_traj[self.sim_steps-1], ego_traj[-1])
        #ADE = np.mean([np.linalg.norm(original_traj[i] - ego_traj[i]) for i in range(ego_traj.shape[0])]) # Average Displacement Error (ADE) # 各時刻 i で、実際の位置 original_traj[i] とシミュレーションの位置 ego_traj[i] のユークリッド距離を計算。（つまり「どれだけズレているか」）
        FDE = np.linalg.norm(original_traj[self.sim_steps-1] - ego_traj[-1]) # Final Displacement Error (FDE) # 軌跡の最終時刻（-1）での位置誤差。シミュレーションが終わったとき、最終的にどれだけ位置がずれているか
        
        return FDE # ADE+FDEとしている論文もあるらしい
