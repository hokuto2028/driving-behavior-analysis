from __future__ import division, print_function, absolute_import
import copy
import gym
from gym import spaces
from gym.utils import seeding

from NGSIM_env_15_merge import utils
from NGSIM_env_15_merge.envs.common.observation import observation_factory
from NGSIM_env_15_merge.envs.common.finite_mdp import finite_mdp
from NGSIM_env_15_merge.envs.common.graphics import EnvViewer
from NGSIM_env_15_merge.vehicle.behavior import IDMVehicle
from NGSIM_env_15_merge.vehicle.control import MDPVehicle
from NGSIM_env_15_merge.vehicle.dynamics import Obstacle


class AbstractEnv(gym.Env): # AbstractEnv が gym.Env（Gym の基本環境クラス）を継承している
    """
    A generic environment for various tasks involving a vehicle driving on a road.

    The environment contains a road populated with vehicles, and a controlled ego-vehicle that can change lane and
    velocity. The action space is fixed, but the observation space and reward function must be defined in the
    environment implementations.
    """
    #########################################################
    # ここのデータは，importされるたときに一度だけ読み込まれる．
    metadata = {'render.modes': ['human', 'rgb_array']} # 環境がどのような描画モードをサポートしているかを指定する辞書．'human' → 人間が見る用（画面に直接ウィンドウ表示）'rgb_array' → プログラムが扱う用（画像データとしてRGB配列で返す）

    # A mapping of action indexes to action labels 
    # 行動（action）を定義した辞書
    ACTIONS = {0: 'LANE_LEFT',
               1: 'IDLE',
               2: 'LANE_RIGHT',
               3: 'FASTER',
               4: 'SLOWER'}

    # A mapping of action labels to action indexes
    # すなわち「行動名 → 数値ID」への変換辞書
    ACTIONS_INDEXES = {v: k for k, v in ACTIONS.items()} # ACTIONS.itemの中身は[(0, 'LANE_LEFT'), (1, 'IDLE'), (2, 'LANE_RIGHT'), (3, 'FASTER'), (4, 'SLOWER')]となっている．
    # kにはACTIONSのキーが入り，vには値("LANE_LEFT"など)が入る．これをもとにvをキーとしてkを値とする辞書を作成している．要するにACTIONSの逆引き辞書を作成している．

    # The frequency at which the system dynamics are simulated [Hz]
    # シミュレーションの更新周波数（Hz）
    SIMULATION_FREQUENCY = 10

    # The maximum distance of any vehicle present in the observation [m]
    # 「観測可能な最大距離（視野範囲）」を定義
    PERCEPTION_DISTANCE = 6.0 * MDPVehicle.SPEED_MAX
    #########################################################
 

    def __init__(self, config=None):
        # Configuration
        self.config = self.default_config() # 環境のデフォルト設定を取得して self.config に格納
        if config:
            self.config.update(config) # 外部から渡された config があれば、デフォルト設定に上書き

        # Seeding
        self.np_random = None # NumPy のランダム生成器用の変数を初期化
        self.seed() # ランダムシードを設定するメソッドを呼ぶ

        # Scene
        self.road = None # シミュレーション対象の「道路」の変数を初期化
        self.vehicle = None # シミュレーション対象の「車両」の変数を初期化

        # Spaces
        self.observation = None # 現在の観測情報（状態）を格納する変数
        self.action_space = None # 行動空間 (action space) を格納する変数
        self.observation_space = None # 観測空間 (observation space) を格納する変数
        self.define_spaces() # 観測空間と行動空間を定義するメソッドを呼び出す

        # Running
        self.time = 0  # Simulation time # シミュレーション時間を初期化
        self.steps = 0  # Actions performed # 実行されたアクション数を初期化
        self.done = False # エピソードの終了フラグを初期化

        # Rendering
        self.viewer = None # 描画を行うためのオブジェクト（通常はウィンドウやキャンバス）を格納する変数
        self.automatic_rendering_callback = None # 自動レンダリングのための コールバック関数 を格納する変数。例えば、環境の状態が変わるたびに自動で画面を更新したい場合に使用
        self.should_update_rendering = True # 描画の更新が必要かどうかを示すフラグ
        self.rendering_mode = 'human' # 描画モードを 'human' に設定（人間が見る用の描画）
        self.offscreen = self.config.get("offscreen_rendering", False) # 設定辞書 self.config から "offscreen_rendering" の値を取得．設定がなければデフォルトで False
        self.enable_auto_render = False # 自動描画（シミュレーションステップごとに自動で画面更新）を有効化するかのフラグ

        self.reset() # 環境を初期状態にリセット

    @classmethod
    def default_config(cls):
        """
        Default environment configuration.

        Can be overloaded in environment implementations, or by calling configure().
        :return: a configuration dict
        """
        return {
            "observation": {"type": "TimeToCollision"}, # 観測値（state）の種類を指定。ここでは「衝突までの時間」を観測値として使う
            "policy_frequency": 1,  # [Hz] # ポリシーが実行される周波数（Hz）．1秒に1回アクションを決定
            "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle", # 他の車両のタイプを指定。ここでは IDM（Intelligent Driver Model）車両 が使用
            #"screen_width": 640,  # [px] # 画面の幅
            "screen_width": 1600,  # [px] # 画面の幅
            "screen_height": 10,  # [px] # 画面の高さ
            #"screen_height": 320,  # [px] # 画面の高さ
            "centering_position": [0.5, 0.5], # カメラや画面上の中心位置
            "show_trajectories": False # 軌跡を表示するかどうかのフラグ
        }

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        #print("seedはこちらー!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", seed)
        return [seed]

    def configure(self, config):
        if config:
            self.config.update(config)

    # Gym環境の観測空間 (observation_space) と 行動空間 (action_space) を定義する重要な関数
    def define_spaces(self):
        self.action_space = spaces.Discrete(len(self.ACTIONS)) # Gym の spaces モジュールを使って、行動空間 (action space) を定義

        if "observation" not in self.config: # 環境設定に "observation" がない場合はエラーを出す
            raise ValueError("The observation configuration must be defined")
        self.observation = observation_factory(self, self.config["observation"]) # observation_factory が 観測オブジェクトを生成する工場関数．self.config["observation"]["type"]（例えば "TimeToCollision"）を元に、適切な Observation クラスを作成．つまり、この行で self.observation が Observation クラスのインスタンスになる
        self.observation_space = self.observation.space() # Observation クラスの space() メソッドを呼び、Gym 用の観測空間 を取得

    def _reward(self, action):
        """
        Return the reward associated with performing a given action and ending up in the current state.

        :param action: the last action performed
        :return: the reward
        """
        raise NotImplementedError

    def _is_terminal(self):
        """
        Check whether the current state is a terminal state
        :return:is the state terminal
        """
        raise NotImplementedError

    def _cost(self, action):
        """
        A constraint metric, for budgeted MDP.

        If a constraint is defined, it must be used with an alternate reward that doesn't contain it as a penalty.
        :param action: the last action performed
        :return: the constraint signal, the alternate (constraint-free) reward
        """
        raise NotImplementedError

    def reset(self):
        """
        Reset the environment to it's initial configuration
        :return: the observation of the reset state
        """
        self.time = 0 # シミュレーション時間をリセット
        self.done = False # エピソードの終了フラグをリセット
        self.define_spaces() #  観測空間（observation space）と行動空間（action space） を定義する関数を呼び出す． define_spaces関数に移動する．(104行目)

        return self.observation.observe() # 初期状態の観測を返す

    def step(self, action):
        """
        Perform an action and step the environment dynamics.

        The action is executed by the ego-vehicle, and all other vehicles on the road performs their default
        behaviour for several simulation timesteps until the next decision making step.
        :param int action: the action performed by the ego-vehicle
        :return: a tuple (observation, reward, terminal, info)
        """
        if self.road is None or self.vehicle is None:
            raise NotImplementedError("The road and vehicle must be initialized in the environment implementation")

        self._simulate(action)

        obs = self.observation.observe()
        reward = self._reward(action)
        terminal = self._is_terminal()

        info = {
            "velocity": self.vehicle.velocity,
            "crashed": self.vehicle.crashed,
            "action": action,
        }

        try:
            info["cost"] = self._cost(action)
        except NotImplementedError:
            pass

        return obs, reward, terminal, info

    def _simulate(self, action=None):
        """
        Perform several steps of simulation with constant action
        """
        for _ in range(int(self.SIMULATION_FREQUENCY // self.config["policy_frequency"])):
            if action is not None and self.time % int(self.SIMULATION_FREQUENCY // self.config["policy_frequency"]) == 0:
                # Forward action to the vehicle
                self.vehicle.act(self.ACTIONS[action])

            self.road.act()
            self.road.step(1/self.SIMULATION_FREQUENCY)
            self.time += 1

            # Automatically render intermediate simulation steps if a viewer has been launched
            # Ignored if the rendering is done offscreen
            self._automatic_rendering()

            # Stop at terminal states
            if self.done or self._is_terminal():
                break

        self.enable_auto_render = False


    #def render(self, mode='rgb_array'):
        """
        Render the environment.

        Create a viewer if none exists, and use it to render an image.
        """
        #self.render_mode = "rgb_array"

        #if self.render_mode is None:
            #assert self.spec is not None
            #gym.logger.warn(
                #"You are calling render method without specifying any render mode. "
                #"You can specify the render_mode at initialization, "
                #f'e.g. gym.make("{self.spec.id}", render_mode="rgb_array")'
            #)
            #return
        #if self.viewer is None:
            #self.viewer = EnvViewer(self)

        #self.enable_auto_render = True

        #self.viewer.display()

        #if not self.viewer.offscreen:
            #print("通ったよーーーーーーーーーーーーーーーーーーーーーーーーーーーーーん")
            #self.viewer.handle_events()
        #if self.render_mode == "rgb_array":
            #print("通ったよーーーん")
            #image = self.viewer.get_image()
            #return image
        
    def render(self, mode='human'):
        """
        Render the environment.

        Create a viewer if none exists, and use it to render an image.
        :param mode: the rendering mode
        """
        self.rendering_mode = mode

        if self.viewer is None:
            self.viewer = EnvViewer(self, offscreen=self.offscreen)

        self.enable_auto_render = not self.offscreen

        # If the frame has already been rendered, do nothing
        if self.should_update_rendering:
            self.viewer.display()

        if mode == 'rgb_array':
            image = self.viewer.get_image()
            #if not self.viewer.offscreen:
                #self.viewer.handle_events()
            #self.viewer.handle_events()
            return image
        elif mode == 'human':
            if not self.viewer.offscreen:
               self.viewer.handle_events()
                

        self.should_update_rendering = False

    def close(self):
        """
        Close the environment.

        Will close the environment viewer if it exists.
        """
        self.done = True
        if self.viewer is not None:
            self.viewer.close()

        self.viewer = None

    def get_available_actions(self):
        """
        Get the list of currently available actions.

        Lane changes are not available on the boundary of the road, and velocity changes are not available at
         maximal or minimal velocity.

        :return: the list of available actions
        """
        actions = [self.ACTIONS_INDEXES['IDLE']]
        
        for l_index in self.road.network.side_lanes(self.vehicle.lane_index):
            if l_index[2] < self.vehicle.lane_index[2] and self.road.network.get_lane(l_index).is_reachable_from(self.vehicle.position):
                actions.append(self.ACTIONS_INDEXES['LANE_LEFT'])
            if l_index[2] > self.vehicle.lane_index[2] and self.road.network.get_lane(l_index).is_reachable_from(self.vehicle.position):
                actions.append(self.ACTIONS_INDEXES['LANE_RIGHT'])

        if self.vehicle.velocity_index < self.vehicle.SPEED_COUNT - 1:
            actions.append(self.ACTIONS_INDEXES['FASTER'])
        if self.vehicle.velocity_index > 0:
            actions.append(self.ACTIONS_INDEXES['SLOWER'])

        return actions

    def _automatic_rendering(self):
        """
        Automatically render the intermediate frames while an action is still ongoing.
        This allows to render the whole video and not only single steps corresponding to agent decision-making.

        If a callback has been set, use it to perform the rendering. This is useful for the environment wrappers
        such as video-recording monitor that need to access these intermediate renderings.
        """
        if self.viewer is not None and self.enable_auto_render:
            self.should_update_rendering = True

            if self.automatic_rendering_callback:
                self.automatic_rendering_callback()
            else:
                self.render(self.rendering_mode)

    def simplify(self):
        """
        Return a simplified copy of the environment where distant vehicles have been removed from the road.

        This is meant to lower the policy computational load while preserving the optimal actions set.

        :return: a simplified environment state
        """
        state_copy = copy.deepcopy(self)
        state_copy.road.vehicles = [state_copy.vehicle] + state_copy.road.close_vehicles_to(state_copy.vehicle, self.PERCEPTION_DISTANCE)

        return state_copy

    def change_vehicles(self, vehicle_class_path):
        """
        Change the type of all vehicles on the road
        :param vehicle_class_path: The path of the class of behavior for other vehicles
                             Example: "highway_env.vehicle.behavior.IDMVehicle"
        :return: a new environment with modified behavior model for other vehicles
        """
        vehicle_class = utils.class_from_path(vehicle_class_path)

        env_copy = copy.deepcopy(self)
        vehicles = env_copy.road.vehicles
        for i, v in enumerate(vehicles):
            if v is not env_copy.vehicle and not isinstance(v, Obstacle):
                vehicles[i] = vehicle_class.create_from(v)
                
        return env_copy

    def set_preferred_lane(self, preferred_lane=None):
        env_copy = copy.deepcopy(self)
        if preferred_lane:
            for v in env_copy.road.vehicles:
                if isinstance(v, IDMVehicle):
                    raise NotImplementedError
                else:
                    raise NotImplementedError
                    # Vehicle with lane preference are also less cautious
                    v.LANE_CHANGE_MAX_BRAKING_IMPOSED = 1000

        return env_copy

    def set_route_at_intersection(self, _to):
        env_copy = copy.deepcopy(self)
        for v in env_copy.road.vehicles:
            if isinstance(v, IDMVehicle):
                v.set_route_at_intersection(_to)

        return env_copy

    def randomize_behaviour(self):
        env_copy = copy.deepcopy(self)
        for v in env_copy.road.vehicles:
            if isinstance(v, IDMVehicle):
                v.randomize_behavior()

        return env_copy

    def to_finite_mdp(self):
        return finite_mdp(self, time_quantization=1/self.config["policy_frequency"])

    def __deepcopy__(self, memo):
        """
        Perform a deep copy but without copying the environment viewer.
        """
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k not in ['viewer', 'automatic_rendering_callback']:
                setattr(result, k, copy.deepcopy(v, memo))
            else:
                setattr(result, k, None)

        return result
