#ChatGPTさんの見解
#複数人の軌跡データをまとめて 平均的な報酬関数 を学習したい場合は以下のようにすればいい．
#
#1.データ収集の変更
#今は vehicle_id = 317 の1台だけを学習対象としている．env.reset(reset_time=start, human=True) で対象車両の人間軌跡を取得．human_traj_features に人間軌跡の特徴量を保存
#学習したい 車両IDのリスト を用意
#
#2.学習したい 車両IDのリスト を用意
#複数人データをまとめる場合、MaxEnt IRL の式は変えずに
#human_feature_exp += human_traj_features[index]
#を全車両分 に対して行うだけ
#最終的な勾配は
#grad = human_feature_exp - feature_exp - 2*lam*theta
#で計算可能
#
#3.特徴量の正規化
#現状は1車両分で最大値 max_v を計算している．複数車両分をまとめる場合は、全車両の軌跡を使って 最大値・最小値を計算 する必要がある
#これで行きますか



#renderの描画はできた
#


#必要なモジュールのインポート
import matplotlib.pyplot as plt

from NGSIM_env_13_merge.envs.ngsim_env import NGSIMEnv
import matplotlib.pyplot as plt
from NGSIM_env_13_merge.utils import *
import numpy as np
import csv
from NGSIM_env_13_merge.utils import *

# 再現性のための乱数シード固定
import random
seed = 42
np.random.seed(seed)
random.seed(seed)

import os

save_dir = "result_graph/図/9"
os.makedirs(save_dir, exist_ok=True)

#traj = 1軌跡
#buffer_scene = 1時刻(1シーン) [traj_1, traj_2, traj_3, ..., traj_N]
#buffer = 全訓練データ [buffer_scene_1, buffer_scene_2, ..., buffer_scene_N]


#ハイパーパラメータの設定
# parameters
n_iters = 200   #IRLの学習回数
lr = 0.05   #学習率
lam = 0.01  #正規化係数
feature_num = 13 #特徴量の次元
vehicle_id = 63   #学習対象の車両ID #686, 1845, 1789, 1583, 6, 2159, # 2000はうまくいった
period = 0  #軌跡の番号
render_env = False   #シミュレーションの可視化
error_count = 0
#print("通りました1")

#NGSIMEnvのクラスを利用して環境を作成する
# create environment
print('Target Vehicle: {}'.format(vehicle_id))
# ngsim_env.pyのinit関数が動く
env = NGSIMEnv(scene='us-101', period=period, vehicle_id=vehicle_id, IDM=False) #IDMがFalseの場合は人間データに基づく軌跡再生
env.seed(seed)
# 画像サイズの調整
env.config["screen_width"] = 1000
env.config["screen_height"] = 300
env.config["centering_position"] = [0.5, 0.5]
env.config["show_trajectories"] = False
    
#print("通りました2")    
# reset environment
env.reset() #道路の環境を作成したり，車を配置したりしている
length = env.vehicle.ngsim_traj.shape[0] #envに登録された車両IDのデータ長を取得
#print("dataはこれ！", length)

# create training log
#学習用のlogファイルを作成．
with open('result_graph/9/{}/{}/training_log_{}_mergeonly_{}.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'w') as csvfile:  
#with open('result_graph/9/{}/{}/training_log_{}_mergeonly_{}_function.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'w') as csvfile: 
    csvwriter = csv.writer(csvfile)  
    csvwriter.writerow(['iteration', 'human feature', 'trajectory feature', 'feature norm', 'weights', 'human likeness', 'mean human likeness', 'likelihood'])  

# Data collection
buffer = [] #データを一時的に貯めるためのリスト
human_traj_features = [] #人間ドライバーの軌跡から抽出した「特徴量ベクトル（features）」を保存していくリスト
timesteps = np.linspace(10, length-60, num=50, dtype=np.int16) #軌跡データの中から均等に分布する 50 個の時刻（フレーム）を作る
train_steps = np.random.choice(timesteps, size=35, replace=False) #上で作った timesteps の中から、ランダムに35個を訓練用データ # seedが固定されていないので、毎回異なる35個が選ばれる
print(timesteps)
#train_steps = train_steps
#test_steps = train_steps
test_steps = [t for t in timesteps if t not in train_steps] #残りの 15 個（50−35＝15）をテスト用として使う。 # 一番最初のtは もし，if t not in train_stepsがTurueならば，test_steps.append(t)を実行する、という意味
#print(train_steps, test_steps)

#########################################
# train_stepsが以下の場合を考える．
#
# timesteps = array([10, 15, 20, 25, 30, 35, ..., 245, 250], dtype=int16)
# 
# timestepsの中からランダムに35この時刻を選ぶので以下のようになる．
# train_steps = array([10, 15, 25, 35, 40, 50, 60, 70, 75, 90, 95, 100, 110, 115, 130, 135, 145, 150, 155, 165, 170, 175, 180, 185, 190, 200, 205, 210, 215, 225, 230, 235, 240, 245, 250])
#
# test_stepsは，train_stepsに含まれない残りの15個になる．
#########################################

#render_env = True  #シミュレーションの可視化

# run training set
# 先ほどサンプリングした train_steps（35個程度）の各時刻から、一つずつシーン（車両周辺の状況）を再現して訓練サンプルを作成
#for start in range(5):
for start in timesteps:

    # calculate human trajectory feature
    # ここからは人間が実際に取った行動を再現する．
    #env.reset(reset_time=start+50, human=True) # human=True によって、実際のドライバーの次の挙動を再生する
    #print("人間の環境スタートします")
    env.reset(reset_time=start, human=True) # human=True によって、実際のドライバーの次の挙動を再生する
    obs, features, terminated, info = env.step()
    #print("人間の特徴量を取得しました！！", features)

    # go to the scene
    # NGSIMEnv 環境を「その時刻の交通状態」にリセット
    #env.reset(reset_time=start+50)
    env.reset(reset_time=start)

    # determine target sampling space
    # 対象車両が取り得る 横方向オフセット（lateral） と 目標速度（target speed） の候補を取得
    lateral_offsets, target_speeds = env.sampling_space()
            
    # set up buffer of the scene
    # このシーン（時刻 start）におけるすべての候補軌跡を格納するリスト
    buffer_scene = []

    # lateral and speed trajectory sampling
    print('scene: {}, sampling...'.format(start))
    # 横方向の変化量(車線方向)と目標速度の全組み合わせを試す．つまり、「もしこのタイミングで○○方向に××km/h出したらどうなるか？」を全て試す。
    for lateral in lateral_offsets:
        for target_speed in target_speeds:
            # sample a trajectory
            action = (lateral, target_speed, 5) # lateral：横方向の移動目標（例：レーンチェンジ). target_speed：目標速度. 5：軌跡の長さ or 計画時間（例：5秒間シミュレーション）
            obs, features, terminated, info = env.step(action) # env.step(action) により、その行動を取った場合のシミュレーション結果を取得。obs：観測された状態（位置・速度など）. features：この軌跡の特徴ベクトル＋人間らしさ（後述）. terminated：軌跡が途中で終わった（衝突など）. info：追加情報


            # render env
            # render_env = True のとき、画面に軌跡を描画して確認
            if render_env:
                env.render()
                    
            # get the features
            # 最初から最後の1つ前は，指定した特徴量，最後はヒューマンライクネスなのでその二つを分離させる
            traj_features = features[:-1]
            human_likeness = features[-1]

            # add the trajectory to scene buffer
            # 各候補軌跡を [行動, 特徴量, 類似度]として保存．こうして「いろいろな候補軌跡と、その人間らしさ」を蓄積
            # 1つの軌跡に対して，1個保存する．(１つの軌跡に対して，特徴ベクトルが1つできる)
            buffer_scene.append([lateral, target_speed, traj_features, human_likeness])
            #print("特徴量を受け取りました！！", traj_features)

            # go back to original scene
            # 新しい行動を試す前に、再び同じ初期状態に戻す．これにより、常に同じ「開始条件」で異なる行動を比較できる．
            env.reset(reset_time=start)
            #env.reset(reset_time=start+50)
        
    # calculate human trajectory feature
    # ここからは人間が実際に取った行動を再現する．
    #env.reset(reset_time=start+50, human=True) # human=True によって、実際のドライバーの次の挙動を再生する
    env.reset(reset_time=start, human=True) # human=True によって、実際のドライバーの次の挙動を再生する
    obs, features, terminated, info = env.step()
    #print("人間の特徴量を取得しました！！", features)

    # eliminate invalid examples
    # 途中でクラッシュや停止があった場合や「人間らしさ」が異常（閾値超過）な場合は無効
    if terminated or features[-1] > 2.5: 
        if(terminated):
            error_count += 1
            #print("衝突エラー：", error_count)
            continue
        elif(features[-1] > 2.5):
            error_count += 1
            #print("ヒューマンエラー：", error_count)
            continue

    # process data
    # 実際の人間軌跡もこのシーンの候補リストに加える
    human_traj = features[:-1]
    buffer_scene.append([0, 0, features[:-1], features[-1]]) # (lateral, target_speed) = (0,0) は「人間そのものの行動」という意味
    #print("人間の特徴量!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!", features[:-1])

    # add generated and human trajectories to buffer
    human_traj_features.append(human_traj) # 各時刻における「人間の特徴量」を保存（IRLで平均を計算する）
    buffer.append(buffer_scene) # すべてのシーンの「候補軌跡＋人間軌跡」を保存（学習全体で使う）
    #print("通ってます1")
    #print("buffer is ", buffer)

#print("通ってます2")

if error_count >= 35 or len(buffer) == 0:
        print(f"⚠️ 車両 {vehicle_id} のデータは不十分なためスキップします。（errorcount={error_count}） (buffer_len={len(buffer)})")

else:
    # normalize features
    # すべてのシーン (buffer) のすべての軌跡 (buffer_scene) の特徴ベクトル部分 (traj[2]) を取り出してリスト化。その全体に対して各次元ごとに最大値と最小値を求める
    max_v = np.max([traj[2] for traj in buffer_scene for buffer_scene in buffer], axis=0) #特徴量ごとに最大値を求める(正規化に利用) # axis=0は，traj[2] がベクトルや配列（たとえば時系列の速度）なら、その要素ごとの最大値を取る
    min_v = np.min([traj[2] for traj in buffer_scene for buffer_scene in buffer], axis=0) #特徴量ごとに最初値を求める
    max_v[6] = 1.0 # 7番目（index=6）の特徴だけは、明示的に最大値を 1.0 に設定(衝突の重みは一律)
    #print("それぞれの最大値と最初値はこちら！！！！！！", max_v, min_v)

    # 各特徴を正規化
    for scene in buffer:
        for traj in scene:
            for i in range(feature_num):
                if max_v[i] == 0:
                    traj[2][i] = 0.0
                else:
                    traj[2][i] /= max_v[i] #最大値で割ることで正規化可能


    #print("通りました3")

    #### MaxEnt IRL ####
    # initialize weights
    # 重みの初期化
    theta = np.random.normal(0, 0.05, size=feature_num) # 平均 0、標準偏差 0.05 の正規分布から乱数で初期値を設定(特徴量が8個なので8次元ベクトル)
    #print("最初の重みはこちら！！" , theta)

    # iterations
    # 初期化(Adam最適化法)
    beta1 = 0.9; beta2 = 0.999; eps = 1e-8 # 一次モーメント（平均）の減衰率, 二次モーメント（分散）の減衰率, 二次モーメント（分散）の減衰率の設定
    pm = None # 勾配の指数移動平均
    pv = None # 勾配²の指数移動平均
    grad_log = [] # 勾配²の指数移動平均(収束の安定性の確認などに利用)
    human_likeness_log = [] # 各イテレーションでの「人間らしさ」スコア (学習進行中のパフォーマンス可視化に利用)

    #print("通りました4")

    # 報酬関数の重みを学習する
    for iteration in range(n_iters): # n_itersは反復回数
        print('iteration: {}/{}'.format(iteration+1, n_iters))

        # fix collision feature's weight
        theta[6] = -10 # 衝突ペナルティの大きさは固定で-10の重み
        #print("それぞれの重みはこちら！！", iteration, theta)

        # 各種変数の初期化
        feature_exp = np.zeros([feature_num]) # モデルが生成する軌跡の特徴量期待値(今のθでの平均的な行動傾向)
        human_feature_exp = np.zeros([feature_num]) # 人間軌跡の特徴量平均(実際の人間行動)
        index = 0 # human_traj_features[index] を参照するためのインデックス
        log_like_list = [] # 各シーンごとの対数尤度(どれくらい人間行動を説明できたか)
        iteration_human_likeness = [] # 各シーンにおける“上位軌跡”の人間らしさ (評価指標的に利用)
        num_traj = 0 # シーン数のカウント(平均を取るために使用)

        # 各シーンごとの処理
        # softmaxの分母（Σ exp(reward_all)）には、「人間軌跡＋その他の候補軌跡」 がすべて入っています。これにより：人間軌跡が「どれくらい報酬が高いか（選ばれやすいか）」を他の軌跡との比較で評価できる
        for scene in buffer: # buffer の中には「35個のシーン（train_steps）」が入っている。各シーンには複数の軌跡候補 (trajectory) があり、trajectory[2]は特徴量ベクトルで，trajectory[3]は人間らしさスコアがある．
            # compute on each scene
            scene_trajs = [] # そのシーン内で計算した結果（報酬と特徴量）を一時的にまとめるリスト
            for trajectory in scene: # 1つの軌跡を取り出して，報酬を計算する
                reward = np.dot(trajectory[2], theta) # 特徴ベクトルと現在のθを用いて計算する．
                #print("計算した結果このようになりました", trajectory[2], theta, reward)
                scene_trajs.append((reward, trajectory[2], trajectory[3])) # 報酬，特徴量，ヒューマンライクネス

            # calculate probability of each trajectory
            # 軌跡ごとの確率を計算
            rewards = [traj[0] for traj in scene_trajs] # 各軌跡の報酬を取り出す
            probs = [np.exp(reward) for reward in rewards] # 各軌跡の報酬を指数関数に変換する
            probs = probs / np.sum(probs) # 正規化を行なって確率分布にする．
            #if iteration == 0: #or iteration == 1:
                #print("rewardはこちら", reward)
            #全ての軌跡は確率的に選ばれる．その計算方法が，probs = probs/np.sum(probs)であるだけ．
            ####################
            #例えば、シーン内に3つの軌跡があり、報酬が [0.2, 1.0, 2.0] だった場合：

            #rewards = [0.2, 1.0, 2.0]
            #probs = np.exp(rewards) / np.sum(np.exp(rewards))
            # → [0.10, 0.24, 0.66]

            #報酬が高い軌跡（2.0）は、報酬が低い軌跡（0.2）よりも 6倍以上 選ばれやすくなる．また，軌跡の数はこれより多いので，報酬が低いものはさらに選ばれにくくなる．
            ####################

            # calculate feature expectation with respect to the weights
            # 特徴量の期待値を計算
            traj_features = np.array([traj[1] for traj in scene_trajs]) # 各軌跡の特徴ベクトルだけを取り出す
            feature_exp += np.dot(probs, traj_features) # feature expectation # 確率分布 probs に基づいて、特徴ベクトルの加重平均を取る．つまり，今のパラメータ θ のもとで、エージェントが平均的に取る行動の特徴量（期待値）となる．
            ####################
            #例えば、シーン内に3つの軌跡があり、報酬が [0.2, 1.0, 2.0] だった場合：

            #rewards = [0.2, 1.0, 2.0]
            #probs = np.exp(rewards) / np.sum(np.exp(rewards))
            # → [0.10, 0.24, 0.66]

            #つまり、今の θ では traj3 が一番「良さそう（報酬が高い）」だから、エージェントが traj3 を選ぶ確率が一番高い（0.66）という意味

            #そして、各軌跡の特徴ベクトルを次のように仮定します：
            #軌跡	φ（特徴ベクトル）
            #traj1	[0.2, 0.4, 0.4]
            #traj2	[0.3, 0.6, 0.1]
            #traj3	[0.5, 0.2, 0.3]

            #特徴量の期待値（feature expectation）は各次元ごとに計算すると，
            #次元	計算式	結果
            #φ₁	0.10×0.2 + 0.24×0.3 + 0.66×0.5	= 0.02 + 0.072 + 0.33 = 0.422
            #φ₂	0.10×0.4 + 0.24×0.6 + 0.66×0.2	= 0.04 + 0.144 + 0.132 = 0.316
            #φ₃	0.10×0.4 + 0.24×0.1 + 0.66×0.3	= 0.04 + 0.024 + 0.198 = 0.262

            #この [0.422, 0.316, 0.262] は：今のパラメータ θ において、モデルが「平均的に取るであろう軌跡の特徴」となる．
            #報酬の高い軌跡（ここでは traj3, reward=2.0, 確率=0.66）がより強く反映されている ことがわかる。(つまり，特徴ベクトルがtraj3に似るようになる)
            ####################


            # calculate likelihood
            # 対数尤度の計算
            log_like = np.log(probs[-1] / np.sum(probs)) # 実際の人間の軌跡(probs[-1])が，モデルの確率分布でどれくらい高く評価されているか計算
            # log_like が大きい（0 に近い） → モデルが人間の行動をよく説明できている
            # log_like が小さい（負の大きな値） → モデルが人間の行動を説明できていない
            log_like_list.append(log_like) # シーンごとに計算した log_like をリストに追加しておく

            # select trajectories tp calculate human likeness
            # 人間らしさのモニタリング
            idx = probs.argsort()[-3:][::-1] # probs.argsort() は確率が小さい順に並んだ軌跡の インデックス を返す． # [-3:] で上位3つ（確率の大きいもの）を選びます。[::-1] で降順に並べ替え、確率の高い順 のインデックスになります。 # 軌跡ごとに選ばれる．
            iteration_human_likeness.append(np.min([scene_trajs[i][-1] for i in idx])) # モデルが上位で選ぶ軌跡の中で、最も人間らしいかどうかの下限値」を記録．(ヒューマンライクネスを見て，一番小さいやつが人間らしいのでそれを追加する)
            
            # calculate human trajectory feature
            # 人間軌跡の特徴量を足す
            human_feature_exp += human_traj_features[index] # index は現在処理しているシーンのインデックス. human_feature_exp は 全シーンの人間軌跡の特徴量の累積. ここで 現在のシーンの人間軌跡特徴量を加算することで，IRL での勾配計算に必要な「人間軌跡の特徴量期待値」を作る #  要素ごとに計算する．

            # go to next trajectory
            num_traj += 1 #処理したシーン数をカウント. 後で平均を取るときに利用
            index += 1 #human_traj_features はリスト形式で順番に格納されているので、次のシーンを参照するためにインデックスを進める
        
        # compute gradient
        # 勾配計算
        grad = human_feature_exp - feature_exp - 2*lam*theta #human_feature_exp:人間軌跡の特徴量の 平均的な累積. #feature_exp:モデルが生成した軌跡の 期待特徴量. #θ の L2 正則化項. λ は正則化係数
        grad = np.array(grad, dtype=float) #float 型の NumPy 配列 に変換して、以降の Adam 更新に使える形にする

        # update weights
        # Adamによる重み更新
        if pm is None:
            pm = np.zeros_like(grad)
            pv = np.zeros_like(grad)

        pm = beta1 * pm + (1 - beta1) * grad #勾配の 1次モーメント（平均）
        pv = beta2 * pv + (1 - beta2) * (grad*grad) #勾配の 2次モーメント（分散）
        #初期ステップでは pm と pv がゼロに近いため、バイアスがかかる．これを補正して 正しい平均・分散の推定値 を求める
        mhat = pm / (1 - beta1**(iteration+1)) #バイアス補正
        vhat = pv / (1 - beta2**(iteration+1)) #バイアス補正
        update_vec = mhat / (np.sqrt(vhat) + eps) #重み更新用ベクトルの計算
        update_vec[6] = 0 # collisionの重みを更新しないようにするため
        theta += lr * update_vec #θの更新

        # add to training log
        # 学習ログの保存
        with open('result_graph/9/{}/{}/training_log_{}_mergeonly_{}.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'a') as csvfile:  #CSVファイルを開く
        #with open('result_graph/9/{}/{}/training_log_{}_mergeonly_{}_function.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'a') as csvfile:  #CSVファイルを開く
            csvwriter = csv.writer(csvfile)
            csvwriter.writerow([iteration+1, np.array(human_feature_exp/num_traj), np.array(feature_exp/num_traj), np.linalg.norm(human_feature_exp/num_traj - feature_exp/num_traj),
                                theta, iteration_human_likeness, np.mean(iteration_human_likeness), np.sum(log_like_list)/num_traj]) # np.array(feature_exp/num_traj), np.linalg.norm(human_feature_exp/num_traj - feature_exp/num_traj), theta, iteration_human_likeness,np.mean(iteration_human_likeness), np.sum(log_like_list)/num_traj]は変化する．
            #iteration:学習回数，human_feature_exp/num_traj:人間軌跡の特徴量，feature_exp/num_traj:モデルが生成した軌跡の特徴量期待値，human_feature_exp/num_traj - feature_exp/num_traj:モデル軌跡と人間軌跡の距離，theta:重み，iteration_human_likeness:各シーンの軌跡の human_likeness 値，iteration_human_likeness：human_likeness の平均値，human_likeness の平均値：対数尤度の平均

    # run test
    # create testing log
    with open('result_graph/9/{}/{}/testing_log_{}_mergeonly_{}.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'w') as csvfile:   # 特定の車両のテストログを書き込むCSVファイルを新規作成
    #with open('result_graph/9/{}/{}/testing_log_{}_mergeonly_{}_function.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'w') as csvfile:   # 特定の車両のテストログを書き込むCSVファイルを新規作成
        csvwriter = csv.writer(csvfile)  
        csvwriter.writerow(['scene', 'human likeness', 'weights', 'max features', 'min features', 'FDE']) 

    
    
    #env_test = NGSIMEnv_test(scene='us-101', period=period, vehicle_id=vehicle_id, IDM=False) #テスト用の環境を作成
    #env_test.reset()
    #env_test.seed(seed)
    #render_env = True

    ###############ここら辺で，テスト用のシーンを回して，軌跡を描画###############
    # 背景画像取得
    #background = env.render(mode="rgb_array") # reset時の背景画像を取得できる

                # 描画
    #plt.figure(figsize=(12,3))
    #plt.imshow(background)
        
    #if len(ego_positions) > 0:
        #x_e, y_e = zip(*ego_positions)
        #plt.plot(x_e, y_e, linewidth=3, color="red", alpha=0.8)

    #plt.axis("off")
    #plt.title(f"Ego trajectory (lateral={lateral}, speed={target_speed}) at t={start}")
    #plt.show()
    #fig = env.render(mode="rgb_array")  # ← 画像として取得
    #plt.imshow(fig)
    #plt.axis("off")
    #plt.savefig(f"scene_start_{start}.png", dpi=300, bbox_inches='tight')
    #plt.show()
    ###############ここまで###############

    # begin testing
    # begin testing

    import matplotlib.patches as patches
#if True:
# begin testing
    # ==== 追加：軌跡データ保存用 ====
    all_ego_traj = []
    human_traj = []
    #surround_traj = []

    for start in range(1): # test_steps はテスト用に選んだフレーム番号のリスト（例：35個中の15個など）． 1つの start（時刻）ごとに環境（env）をリセットし、その時刻から軌跡生成を行う
    #for iteration in range(30):

        # まずは人間の軌跡を確保する．
        print("人間のデータで環境を回します！")
        env.reset(reset_time=25, human=True) # human=True によって、実際のドライバーの次の挙動を再生する
        obs, features, terminated, info = env.step()

        # 人間の ego 軌跡
        human_traj = [{'x': p['ego']['x'], 'y': p['ego']['y']} 
                      for p in env.human_trajectory_positions]
        #print("人間の軌跡はこちら！！", human_traj[-1])
        #print("データ長はこちら！！", len(human_traj))

        # 人間の周囲車軌跡
        #surround_traj = []
        #for p in env.human_trajectory_positions:
        #for p in env.trajectory_positions:
            #surr = p.get('surrounding', [])  # ← これで KeyError を防げる
            #surround_traj.append([{'x': v['x'], 'y': v['y']} for v in surr])
            #for v in p['surrounding']:
                #surround_traj.append(v['x'], v['y'], c='gray', s=10)


        # go to the scene
        #env_test.reset(reset_time=20) # start秒の状況に車を配置する
        env.reset(reset_time=25)

        # --- renderで背景画像を取得 ---
        #img_array = env.render(mode="rgb_array")

        # determine target sampling space
        lateral_offsets, target_speeds = env.sampling_space() # 最終目標位置，最終目標速度を決める
        #lateral_offsets, target_speeds = env_test.sampling_space() # 最終目標位置，最終目標速度を決める
            
        # set up buffer of the scene
        buffer_scene = [] # このシーン（時刻 start）におけるすべての候補軌跡を格納するリスト

        # lateral and speed trajectory sampling
        print('scene: {}, sampling...'.format(start))
        for lateral in lateral_offsets: # 目標位置を変える
            for target_speed in target_speeds: # 目標速度を変える
                # --- 環境復元（reset ではなく snapshot で戻す）---
                #env_test.restore_vehicle_snapshot(snapshot_test)

                # sample a trajectory
                action = (lateral, target_speed, 5) # 行動を定義する
                #obs, features, terminated, info = env_test.step(action) # actionをもとに行動する
                obs, features, terminated, info = env.step(action) # actionをもとに行動する

                # ego
                ego_pos = [{'x': p['ego']['x'], 'y': p['ego']['y']} 
                           for p in env.trajectory_positions]  # ego車の軌跡を保存
                all_ego_traj.append(ego_pos)


                # --- 道路情報取得 ---
                # --- 道路パラメータ ---
                #lane_length = 1450 / 3.281  # m
                #lane_width = 12 / 3.281  
                #num_lanes = 6

                #plt.figure(figsize=(100,1.7))
                #plt.subplots_adjust(top=0.9, bottom=0.3)
                
                #ax = plt.gca()

                # --- 道路背景 ---
                #plt.fill_between([0, lane_length], -lane_width/2, num_lanes*lane_width-lane_width/2, color='#444444', zorder=0)

                # --- 車線位置（0, 1.88, 5.64,...） ---
                #lane_positions = [-lane_width/2] + [lane_width/2 + lane_width * i for i in range(num_lanes)]

                # --- 道路描画 ---
                #for i, y in enumerate(lane_positions):
                    #y = i * lane_width
                    #if i == 0 or i == num_lanes:
                        #plt.plot([0, lane_length], [y, y], color='white', linewidth=3, zorder=1)  # 道路端
                    #else:
                       #plt.plot([0, lane_length], [y, y], color='white', linestyle='--', linewidth=1, zorder=1)  # 車線



                # ego車
                #ego_pos = env.vehicle.position # [x, y]
                # --- 最初の位置だけ取得 ---
                #first_pos = env.trajectory_positions[0]  # 最初のステップ
                #ego_start = first_pos['ego']  
                # 周囲車の最初の位置
                #surrounding_start = first_pos['surrounding'] 


                # 周囲車も含めて描画用リスト作成
                #vehicles = [(ego_pos[0], ego_pos[1], 'red')]  # egoは赤
                #for v in env.road.vehicles:
                    #if v != env.vehicle:
                        #vehicles.append((v.position[0], v.position[1], 'gray'))

                # extent計算（座標系に合わせる）
                #all_x = [v[0] for v in vehicles]
                #all_y = [v[1] for v in vehicles]
                #x_min, x_max = min(all_x) , max(all_x) 
                #y_min, y_max = min(all_y) , max(all_y) 


                # 四角で車を描画
                #car_length = 4.0  # 車長[m]
                #car_width = 2.5   # 車幅[m]
                #ego = env.vehicle
                #car_length = ego.LENGTH
                #car_width  = ego.WIDTH

                # ego車の四角（始点を座標に）
                #rect_ego = patches.Rectangle(
                    #(ego_start['x']- car_length/2, ego_start['y'] - car_width/2),  # xは始点、yは中心に合わせる
                    #car_length, car_width,
                    #facecolor='red', edgecolor='black'
                #)
                #ax.add_patch(rect_ego)

                # 周囲車も四角で描画
                # 周囲車の四角を描画
                #for veh_obj, v_start in zip(env.road.vehicles[1:], surrounding_start):

                    #car_length = veh_obj.LENGTH
                    #car_width = veh_obj.WIDTH

                    #rect = patches.Rectangle(
                        #(v_start['x'] - car_length/2, v_start['y'] - car_width/2),
                        #car_length, car_width,
                        #facecolor='gray', edgecolor='black'
                    #)
                    #ax.add_patch(rect)


                # 軌跡もプロット
                #positions = env.trajectory_positions
                #ego_x = [p['ego']['x'] for p in positions]
                #ego_y = [p['ego']['y'] for p in positions]
                #plt.plot(ego_x, ego_y, label='Ego Trajectory', color='red', linewidth=2)

                #for p in positions:
                    #for v in p['surrounding']:
                        #plt.scatter(v['x'], v['y'], c='gray', s=10)

                # --- 人間の軌跡（blue） ---
                #if hasattr(env, "human_trajectory_positions") and len(env.human_trajectory_positions) > 1:
                    #human_x = [p['ego']['x'] for p in env.human_trajectory_positions]
                    #human_y = [p['ego']['y'] for p in env.human_trajectory_positions]
                    #plt.plot(human_x, human_y, color='blue', linewidth=2, label='Human Trajectory')


                # 座標範囲と軸設定
                #plt.xlim(160, 260)
                #plt.ylim(-lane_width/2, num_lanes * lane_width-lane_width/2)
                #plt.ylim(3 * lane_width-lane_width/2, num_lanes * lane_width-lane_width/2)
                #plt.gca().invert_yaxis()  # 下向きに
                #plt.xlabel("X [m]")
                #plt.ylabel("Y [m]")
                #plt.legend()
                #print("表示しまーす1")
                #plt.show()

                # render env
                #if render_env:
                    #env_test.render("rgb_array") # シミュレーションの描画
                # render env
                if render_env:
                    env.render("rgb_array") # シミュレーションの描画
                    
                # get the features
                traj_features = features[:-1] # humanlikeness以外の特徴量を取り出す
                human_likeness = features[-1] # humanlikenessを取り出す

                # add the trajectory to scene buffer
                buffer_scene.append([lateral, target_speed, traj_features, human_likeness]) # bufferに追加する．

                # go back to original scene
                env.reset(reset_time=25) # start秒に戻して再度actionを定義して行動する．

        # normalize features 
        for traj in buffer_scene: # 1つずつbuffer_sceneの特徴量とhumanlikenessの配列を取り出す
            for i in range(feature_num): # 特徴量の数だけ計算する
                if max_v[i] == 0: 
                    traj[2][i] = 0 # 最大が0なら全て0にする
                else:
                    traj[2][i] /= max_v[i] # 正規化を行う
        
        # evaluate trajectories
        reward_HL = [] # 評価結果を入れる空リストを用意
        for trajectory in buffer_scene: # すべての軌跡（サンプリングした各走行パターン）に対して順番に評価
            reward = np.dot(trajectory[2], theta) # 特徴ベクトル trajectory[2] と重みベクトル theta の内積を取る
            reward_HL.append([reward, trajectory[3]]) # reward, human likeness # 計算した報酬と対応するヒューマンライクネスを1ペア

        # calculate probability of each trajectory
        rewards = [traj[0] for traj in reward_HL] # reward_HL の中から「報酬値（index 0）」だけをリストに取り出す
        ##################################################
        #例：
        #reward_HL = [[0.2, 1.0], [0.8, 0.5], [0.5, 0.7]]
        #なら
        #rewards = [0.2, 0.8, 0.5]
        ##################################################
        probs = [np.exp(reward) for reward in rewards] # 報酬を指数関数に変換→ ここでは softmax関数の分子部分 を計算
        probs = probs / np.sum(probs) # 全体の合計を 1 にして、確率に変換

        # select trajectories to calculate human likeness
        idx = probs.argsort()[-3:][::-1] # 確率が高い順に上位3つの軌跡を選び、その**インデックス（位置）**を取得
        HL = np.min([reward_HL[i][-1] for i in idx]) # 上位3軌跡の中で、一番小さいヒューマンライクネス値を取ります

        # add to testing log
        with open('result_graph/9/{}/{}/testing_log_{}_mergeonly_{}.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'a') as csvfile:    # ファイルの書き込み
        #with open('result_graph/9/{}/{}/testing_log_{}_mergeonly_{}_function.csv'.format(seed, vehicle_id, vehicle_id, feature_num), 'a') as csvfile:    # ファイルの書き込み
            csvwriter = csv.writer(csvfile)  
            csvwriter.writerow([start, HL, theta, max_v, min_v, [reward_HL[i][-1] for i in range(len(reward_HL))]])

# 従来の方法なら指定なしでいい
plt.rcParams.update({
    "font.size": 40,
    "axes.titlesize": 36,
    "axes.labelsize": 36,
    "xtick.labelsize": 36,
    "ytick.labelsize": 36,
    "legend.fontsize": 26,
})

# ---------- 3つ並べるための描画領域 ----------
fig, axes = plt.subplots(3, 1, figsize=(30, 20))
#fig, axes = plt.subplots(3, 1, figsize=(30, 6)) #従来の方法
plt.subplots_adjust(top=0.95, bottom=0.1, hspace=0.8, left=0.05, right=0.95)

plot_idx = []

# idx の先頭3つを取得
for val in idx[:3]:
    if val < len(all_ego_traj):
        plot_idx.append(val)

#print(plot_idx)

for i, traj_idx in enumerate(plot_idx):
    #print(i, traj_idx)
    ax = axes[i]   # ← これが大事！ここに全部描画する！！

    # --- 道路情報取得 ---
    # --- 道路パラメータ ---
    lane_length = 1450 / 3.281  # m
    lane_width = 12 / 3.281  
    num_lanes = 6

    #plt.figure(figsize=(100,1.7))
    #plt.subplots_adjust(top=0.9, bottom=0.3)
                
    #ax = plt.gca()

    # --- 道路背景 ---
    ax.fill_between([0, lane_length], -lane_width/2, num_lanes*lane_width-lane_width/2, color='#444444', zorder=0)

    # --- 車線位置（0, 1.88, 5.64,...） ---
    lane_positions = [-lane_width/2] + [lane_width/2 + lane_width * i for i in range(num_lanes)]

    # --- 道路描画 ---
    for i, y in enumerate(lane_positions):
        #y = i * lane_width
        if i == 0 or i == num_lanes:
            ax.plot([0, lane_length], [y, y], color='white', linewidth=3, zorder=1)  # 道路端
        else:
            ax.plot([0, lane_length], [y, y], color='white', linestyle='--', linewidth=1, zorder=1)  # 車線



    # ======== ① 人間の軌跡（blue） ========
    if len(human_traj) > 0:
        h_x = [p['x'] for p in human_traj]
        h_y = [p['y'] for p in human_traj]
        ax.plot(h_x, h_y, color='blue', linewidth=3, label="Human Trajectory")

    # ======== ③ ego_traj（最初の1本）を太い赤線で描画 ========
    if len(all_ego_traj) > 0:
        first_ego = all_ego_traj[traj_idx]  # idx は上位3つの軌跡インデックスのリスト
        f_x = [p['x'] for p in first_ego]
        f_y = [p['y'] for p in first_ego]
        ax.plot(f_x, f_y, color='red', linewidth=4, label='Sampling Trajectory')

        # ========= ここから四角（rectangle）を描く =========
        ego = env.vehicle
        car_length = ego.LENGTH
        car_width = ego.WIDTH

        # "最初の点" を rectangle の中心にする
        ego_rect = patches.Rectangle(
            (f_x[0] - car_length/2, f_y[0] - car_width/2),
            car_length,
            car_width,
            facecolor="red",
            edgecolor="black",
            linewidth=1.5
        )
        ax.add_patch(ego_rect)


    # 人間の周囲車
    #for step in surround_traj:
        #for v in step:
            #ax.scatter(v['x'], v['y'], c='lightblue', s=8)
    positions = env.trajectory_positions
    # 最大周囲車数を取得（インデックス対応）
    max_sur = max(len(p['surrounding']) for p in positions)

    # 車ごとに軌跡を描く
    for veh_idx in range(max_sur):
        traj_x = []
        traj_y = []

        for p in positions:
            if veh_idx < len(p['surrounding']):
                traj_x.append(p['surrounding'][veh_idx]['x'])
                traj_y.append(p['surrounding'][veh_idx]['y'])

        # その車両が少しでも存在していたら描画
        if len(traj_x) > 0:
            ax.plot(traj_x, traj_y, color='gray', linewidth=1)

    #ego_pos = env.vehicle.position # [x, y]
    # --- 最初の位置だけ取得 ---
    first_pos = env.trajectory_positions[0]  # 最初のステップ
    #ego_start = first_pos['ego']  
    # 周囲車の最初の位置
    surrounding_start = first_pos['surrounding'] 

    for veh_obj, v_start in zip(env.road.vehicles[1:], surrounding_start):

        car_length = veh_obj.LENGTH
        car_width = veh_obj.WIDTH

        rect = patches.Rectangle(
            (v_start['x'] - car_length/2, v_start['y'] - car_width/2),
            car_length, car_width,
            facecolor='gray', edgecolor='black'
        )
        ax.add_patch(rect)


    # 周囲車も含めて描画用リスト作成
    #vehicles = [(ego_pos[0], ego_pos[1], 'red')]  # egoは赤
    #for v in env.road.vehicles:
        #if v != env.vehicle:
            #vehicles.append((v.position[0], v.position[1], 'gray'))

    # extent計算（座標系に合わせる）
    #all_x = [v[0] for v in vehicles]
    #all_y = [v[1] for v in vehicles]
    #x_min, x_max = min(all_x) , max(all_x) 
    #y_min, y_max = min(all_y) , max(all_y) 


    # 四角で車を描画
    #car_length = 4.0  # 車長[m]
    #car_width = 2.5   # 車幅[m]
    ego = env.vehicle
    car_length = ego.LENGTH
    car_width  = ego.WIDTH

    # ego車の四角（始点を座標に）
    #rect_ego = patches.Rectangle(
        #(ego_start['x']- car_length/2, ego_start['y'] - car_width/2),  # xは始点、yは中心に合わせる
        #car_length, car_width,
        #facecolor='red', edgecolor='black'
    #)
    #ax.add_patch(rect_ego)

    # 周囲車も四角で描画
    # 周囲車の四角を描画
    #for veh_obj, v_start in zip(env.road.vehicles[1:], surrounding_start):

        #car_length = veh_obj.LENGTH
        #car_width = veh_obj.WIDTH

        #rect = patches.Rectangle(
            #(v_start['x'] - car_length/2, v_start['y'] - car_width/2),
            #car_length, car_width,
            #facecolor='gray', edgecolor='black'
        #)
        #ax.add_patch(rect)


    # 軌跡もプロット
    #positions = env.trajectory_positions
    #go_x = [p['ego']['x'] for p in positions]
    #ego_y = [p['ego']['y'] for p in positions]
    #ax.plot(ego_x, ego_y, label='Ego Trajectory', color='red', linewidth=2)

    #for p in positions:
        #for v in p['surrounding']:
            #ax.scatter(v['x'], v['y'], c='gray', s=10)

    # --- 人間の軌跡（blue） ---
    #if hasattr(env, "human_trajectory_positions") and len(env.human_trajectory_positions) > 1:
        #human_x = [p['ego']['x'] for p in env.human_trajectory_positions]
        #human_y = [p['ego']['y'] for p in env.human_trajectory_positions]
        #ax.plot(human_x, human_y, color='blue', linewidth=2, label='Human Trajectory')


    # 座標範囲と軸設定
    ax.set_xlim(200, 290)
    #ax.ylim(-lane_width/2, num_lanes * lane_width-lane_width/2)
    ax.set_ylim(3 * lane_width-lane_width/2, num_lanes * lane_width-lane_width/2)
    ax.invert_yaxis()  # 下向きに
    #従来の方法
    #ax.set_xlabel("X [m]")
    #ax.set_ylabel("Y [m]")
    ax.set_xlabel("X [m]", labelpad=25)
    ax.set_ylabel("Y [m]", labelpad=30)
    ax.legend()
    ax.tick_params(axis='x', pad=15)
    ax.tick_params(axis='y', pad=15)

    #======= タイトルに reward を表示 =======
    reward_value = reward_HL[traj_idx][0]  # reward_HL に保存した reward
    prob_value = probs[traj_idx]
    HL_value = reward_HL[traj_idx][-1]
    ax.set_title(f"Trajectory {traj_idx} | Reward: {reward_value:.2f} | Prob: {prob_value:.2f} | HL: {HL_value:.2f}", pad=30)

#print(probs)
#print(reward_HL)
#print("表示しまーす")

# ======== 図の保存 ========
save_path = os.path.join(
    save_dir,
    f"trajectory_vehicle{vehicle_id}_feature{feature_num}.png"
)

plt.savefig(save_path, dpi=300, bbox_inches="tight")
print(f"図を保存しました: {save_path}")

#plt.show()




    # --- プロット例 ---
    #import matplotlib.pyplot as plt

    #for scene in all_scenes:
        #for traj in scene['scene_buffer']:
            #ego_x = [step['ego']['x'] for step in traj['trajectory']]
            #ego_y = [step['ego']['y'] for step in traj['trajectory']]
            #plt.plot(ego_x, ego_y, alpha=0.5)
    #plt.xlabel("x [m]")
    #plt.ylabel("y [m]")
    #plt.title("All Ego Trajectories")
    #plt.show()


 



