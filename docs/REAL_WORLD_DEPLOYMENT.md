# MiniPi 実機デプロイ & リアルワールド適応 設計書

> **目的**: シミュレーションで学んだWorld Modelとポリシーを実機MiniPiに展開し、
> 現実世界の初見タスク（不整地、滑りやすい床、外乱等）にオンラインで適応する。
>
> **前提**: `TECHNICAL_GUIDE.md` の内容を理解していること。

---

## 1. ビジョン

```
実機MiniPi → 歩行しながらリアルデータ収集
    ↓
World Model を実世界ダイナミクスで更新
    ↓
更新されたWMで想像ロールアウト → 新ポリシー生成
    ↓
実機にポリシー反映 → 初見環境に適応
    ↑                              ↓
    └──────── 繰り返し ────────────┘
```

現在のコードベースはシミュレーション上のMBPO (Model-Based Policy Optimization) を
実装しており、アーキテクチャの基盤は実機適応に対応可能な設計になっている。
本ドキュメントでは、シミュレーションから実機への段階的な移行ロードマップを定義する。

---

## 2. 現アーキテクチャの実機適応性分析

### 2.1 実機でそのまま使える要素

| 要素 | ファイル | 実機適用性 |
|------|---------|-----------|
| World Model (GRU ensemble ×5) | `rsl_rl_rwm/rsl_rl/modules/system_dynamics.py` | ~3.9Mパラメータ、推論は軽量。エッジGPU (Jetson等) で動作可能 |
| ポリシー (MLP 256×256×256) | `rsl_rl_rwm/rsl_rl/modules/actor_critic.py` | ~200Kパラメータ、1ms以下で推論可能 |
| 歩行生成器 (Gait Generator) | `source/.../mdp/gait.py` | 決定論的クロック信号。実機でそのまま動作 |
| 不確実性推定 | ensemble disagreement | 実機で最も価値がある。未知領域を検知 |
| RWM-U ペナルティ | `uncertainty_penalty_weight` | 実世界の未知ダイナミクスに対する安全弁 |
| 状態表現 (45dim) | 全コンポーネントが実機センサで取得可能 | 下記詳細参照 |

### 2.2 状態ベクトル (45dim) の実機取得方法

| 成分 | 次元 | シミュレータソース | 実機センサ | 備考 |
|------|------|------------------|-----------|------|
| `base_lin_vel` | 3 | `root_lin_vel_b` | IMU + 状態推定器 | 直接計測不可、EKF等で推定が必要 |
| `base_ang_vel` | 3 | `root_ang_vel_b` | IMU ジャイロスコープ | 直接取得可能 |
| `projected_gravity` | 3 | `projected_gravity_b` | IMU 加速度計 | 姿勢推定(quaternion)から計算 |
| `joint_pos` | 12 | `joint_pos - default_joint_pos` | エンコーダ | 直接取得可能。デフォルト位置の定義が必要 |
| `joint_vel` | 12 | `joint_vel - default_joint_vel` | エンコーダ微分 or 速度センサ | ノイズフィルタリング要 |
| `joint_torque` | 12 | `applied_torque` | 電流センサ × トルク定数 | モータドライバから取得可能 |

**最大の課題: `base_lin_vel` の推定**
- シミュレータでは ground truth が利用可能
- 実機では IMU + 脚のキネマティクス + 接触検知を組み合わせた状態推定器が必要
- 参考実装: Unitree SDK の速度推定、MIT Cheetah の EKF

### 2.3 実機で追加が必要な要素

| 要素 | 理由 | 優先度 |
|------|------|--------|
| 状態推定器 (State Estimator) | `base_lin_vel` の推定 | **必須** |
| 安全制約層 (Safety Layer) | トルク/関節/姿勢のハードリミット | **必須** |
| リアルタイム制御ループ | 50Hz制御周期の保証 | **必須** |
| 非同期学習ループ | WM更新+想像をバックグラウンド実行 | Phase 3で必要 |
| データロガー | 実機データのReplay Buffer書き出し | Phase 2で必要 |
| ポリシー検証機構 | 更新後ポリシーの安全性チェック | Phase 3で必要 |

### 2.4 報酬関数の実機計算可能性

Pi_Isaaclab由来の報酬のうち、実機で計算できるもの:

| 報酬 | Weight | 実機計算 | 方法 |
|------|--------|---------|------|
| `track_lin_vel_xy_exp` | 1.0 | 可能 | 状態推定器の速度 vs コマンド |
| `track_ang_vel_z_exp` | 2.0 | 可能 | IMUジャイロ vs コマンド |
| `flat_orientation_l2` | -30.0 | 可能 | IMU加速度計 → gravity vector |
| `dof_acc_l2` | -2.5e-7 | 可能 | エンコーダ速度の差分 |
| `action_rate_l2` | -0.01 | 可能 | アクション差分 |
| `feet_air_time` | 0.75 | 可能 | 足裏力センサ or 電流変化検知 |
| `tracking_feet_swing_height` | 5.0 | **近似可能** | フォワードキネマティクス (URDF + joint_pos) |
| `tracking_contacts_shaped_force` | -2.0 | 可能 | 足裏力センサ × gait desired_contact |
| `tracking_contacts_shaped_vel` | -2.0 | **近似可能** | FK + joint_vel → 足先速度 |
| `feet_distance` | -100.0 | **近似可能** | FK → 両足のy座標差 |
| `feet_slide` | -0.25 | **困難** | 足裏スリップセンサが必要 |

**注意**: 想像ロールアウト内では上記の多くがゼロ埋め（現状の実装通り）。
実機データからWMを更新する際の報酬は別途設計が必要（Phase 2参照）。

---

## 3. 実装ロードマップ

### Phase 1: Zero-Shot Transfer（シム学習ポリシーの直接展開）

**目的**: シミュレータで学んだポリシーを変更なしで実機に載せ、ベースライン性能を確認。

**必要な実装**:

```
新規ファイル:
  scripts/deployment/
  ├── minipi_state_estimator.py    # 状態推定器
  ├── minipi_safety_layer.py       # 安全制約層
  ├── minipi_gait_generator_rt.py  # リアルタイム歩行生成器
  ├── minipi_deploy.py             # メインデプロイスクリプト
  └── minipi_hardware_interface.py # ハードウェア通信
```

#### 3.1.1 制御ループ構造

```python
# minipi_deploy.py (概念設計)

class MiniPiDeployment:
    def __init__(self, policy_path, device="cuda:0"):
        # ポリシーロード (JIT or ONNX)
        self.policy = load_policy(policy_path, device)

        # 歩行生成器 (既存の GaitGenerator をそのまま使用)
        self.gait_generator = GaitGenerator(num_envs=1, device=device, ...)

        # 安全制約
        self.safety = SafetyLayer(
            torque_limit=20.0,           # [Nm]
            joint_pos_limit=0.9,         # soft limit factor
            max_pitch_roll=0.8,          # [rad] 転倒閾値
            emergency_stop_gravity_z=-0.5  # projected_gravity_z の閾値
        )

        # 状態推定器
        self.estimator = StateEstimator()

        # 観測バッファ
        self.last_action = torch.zeros(1, 12, device=device)

    def step(self, raw_sensor_data):
        """50Hz制御ループの1ステップ"""
        # 1. 状態推定 (IMU + エンコーダ → 45dim state)
        state_45 = self.estimator.update(raw_sensor_data)

        # 2. 歩行生成器の更新
        self.gait_generator.step_contact_targets()

        # 3. 観測ベクトル構築 (56dim)
        obs = self._build_observation(state_45)  # state(48) + gait(8)

        # 4. ポリシー推論
        with torch.inference_mode():
            action = self.policy({"policy": obs})

        # 5. 安全制約の適用
        safe_action = self.safety.clip(action, state_45)

        # 6. ハードウェアに送信
        self.last_action = safe_action
        return safe_action

    def _build_observation(self, state_45):
        """45dim state → 56dim observation (既存フォーマットに合わせる)"""
        base_lin_vel = state_45[:, 0:3]
        base_ang_vel = state_45[:, 3:6]
        projected_gravity = state_45[:, 6:9]
        joint_pos = state_45[:, 9:21]
        joint_vel = state_45[:, 21:33]
        # joint_torque (33:45) は観測には含まれない

        command = self.velocity_command  # ジョイスティック or 自律ナビ

        obs = torch.cat([
            base_lin_vel,                                    # 3
            base_ang_vel,                                    # 3
            projected_gravity,                               # 3
            command,                                         # 3
            joint_pos,                                       # 12
            joint_vel,                                       # 12
            self.last_action,                                # 12
            self.gait_generator.gaits,                       # 4
            torch.stack([
                self.gait_generator.first_foot_swing_height_target,
                self.gait_generator.second_foot_swing_height_target
            ], dim=-1),                                      # 2
            torch.stack([
                self.gait_generator.gait_indices,
                self.gait_generator.swing_height_indices
            ], dim=-1),                                      # 2
        ], dim=-1)  # Total: 56
        return obs
```

#### 3.1.2 安全制約層

```python
# minipi_safety_layer.py (概念設計)

class SafetyLayer:
    """ポリシー出力に対するハード制約。WM/ポリシーより優先される。"""

    def __init__(self, torque_limit, joint_pos_limit, max_pitch_roll,
                 emergency_stop_gravity_z):
        self.torque_limit = torque_limit
        self.joint_pos_limit = joint_pos_limit
        self.max_pitch_roll = max_pitch_roll
        self.emergency_stop_gravity_z = emergency_stop_gravity_z

    def clip(self, action, state_45):
        """アクションを安全範囲にクリップ + 緊急停止判定"""
        projected_gravity = state_45[:, 6:9]

        # 緊急停止: 大きく傾いたら全関節をデフォルト位置に戻す
        gravity_z = projected_gravity[:, 2]
        if gravity_z > self.emergency_stop_gravity_z:
            # 注: gravity_z は通常 -1.0 (直立)、0に近づくと倒れている
            return self._emergency_pose()

        # 関節角度制限: URDFのjoint limitsの90%に制限
        action = action.clamp(-self.joint_pos_limit, self.joint_pos_limit)

        # アクション変化率制限: 急激な動きを抑制
        action = self._rate_limit(action)

        return action

    def _emergency_pose(self):
        """緊急時: 膝を曲げてしゃがむ姿勢"""
        return torch.zeros(1, 12)  # デフォルト関節角度

    def _rate_limit(self, action, max_delta=0.1):
        """1ステップあたりのアクション変化量を制限"""
        delta = action - self.last_action
        delta = delta.clamp(-max_delta, max_delta)
        return self.last_action + delta
```

#### 3.1.3 状態推定器

```python
# minipi_state_estimator.py (概念設計)

class StateEstimator:
    """IMU + エンコーダ → 45dim RWM状態ベクトル"""

    def __init__(self, dt=0.02):  # 50Hz
        self.dt = dt
        # MiniPi のデフォルト関節角度 (flat_env_cfg.py の init_state から)
        self.default_joint_pos = torch.zeros(12)  # 全て0.0
        self.default_joint_vel = torch.zeros(12)
        self.prev_joint_vel = torch.zeros(12)

    def update(self, imu_data, encoder_data, current_data):
        """
        Args:
            imu_data: dict with keys:
                - 'gyro': (3,) angular velocity [rad/s]
                - 'accel': (3,) linear acceleration [m/s^2]
                - 'quaternion': (4,) orientation quaternion
            encoder_data: dict with keys:
                - 'joint_pos': (12,) joint angles [rad]
                - 'joint_vel': (12,) joint velocities [rad/s]
            current_data: dict with keys:
                - 'torque': (12,) estimated joint torques [Nm]

        Returns:
            state: (1, 45) normalized state tensor
        """
        # Angular velocity (body frame) - 直接取得
        base_ang_vel = imu_data['gyro']  # (3,)

        # Projected gravity (body frame)
        quat = imu_data['quaternion']
        projected_gravity = self._quat_to_projected_gravity(quat)  # (3,)

        # Base linear velocity (body frame) - 推定が必要
        # 方法1: IMU積分 (ドリフトあり、短期間のみ)
        # 方法2: 脚キネマティクス + 接触検知 (推奨)
        # 方法3: 外部モーションキャプチャ (デバッグ用)
        base_lin_vel = self._estimate_linear_velocity(
            imu_data, encoder_data, projected_gravity
        )  # (3,)

        # Joint state (relative to default)
        joint_pos_rel = encoder_data['joint_pos'] - self.default_joint_pos  # (12,)
        joint_vel_rel = encoder_data['joint_vel'] - self.default_joint_vel  # (12,)
        joint_torque = current_data['torque']  # (12,)

        # 45dim state vector
        state = torch.cat([
            base_lin_vel,       # 3
            base_ang_vel,       # 3
            projected_gravity,  # 3
            joint_pos_rel,      # 12
            joint_vel_rel,      # 12
            joint_torque,       # 12
        ]).unsqueeze(0)  # (1, 45)

        return state

    def _quat_to_projected_gravity(self, quat):
        """クォータニオンから体座標系での重力ベクトルを計算"""
        # Isaac Lab と同じ計算: R^T @ [0, 0, -1]
        # quat = [w, x, y, z] (convention確認が必要)
        ...

    def _estimate_linear_velocity(self, imu_data, encoder_data, gravity):
        """脚キネマティクスベースの速度推定

        接地脚のFK + joint_vel → 接地点速度 → ベース速度を逆算
        接地判定は gait_generator の desired_contact_states を利用
        """
        # TODO: 実装 (Unitree SDK / MIT Cheetah の手法を参考)
        ...
```

#### 3.1.4 ポリシーのエクスポート

```python
# 現状のコードにない。追加が必要。
# rsl_rl_ppo_cfg.py の resume チェックポイントから JIT/ONNX にエクスポート

def export_policy_jit(checkpoint_path, output_path, obs_dim=56, device="cpu"):
    """TorchScript形式でエクスポート (エッジデバイス向け)"""
    from rsl_rl.modules import ActorCritic

    checkpoint = torch.load(checkpoint_path, map_location=device)

    actor_critic = ActorCritic(
        num_actor_obs=obs_dim,
        num_critic_obs=obs_dim,
        num_actions=12,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
    )
    actor_critic.load_state_dict(checkpoint["model_state_dict"])
    actor_critic.eval()

    # Actor のみエクスポート
    traced = torch.jit.trace(
        actor_critic.actor,
        torch.randn(1, obs_dim)
    )
    traced.save(output_path)
    print(f"Exported JIT policy to {output_path}")
```

#### 3.1.5 Phase 1 の成果物と判断基準

| 指標 | 成功基準 | 測定方法 |
|------|---------|---------|
| 自立歩行 | 10秒以上連続歩行 | 目視 + IMUログ |
| 速度追従 | コマンド速度の50%以上を達成 | 状態推定器の速度ログ |
| 転倒率 | 1分あたり3回以下 | 安全停止の発動回数 |
| 姿勢安定性 | pitch/roll < 0.3 rad (17度) | IMUログ |

---

### Phase 2: オフライン実機適応（最も現実的な次ステップ）

**目的**: 実機で収集したデータでWMをfinetuneし、実世界のダイナミクスに適応。

```
Phase 2 のデータフロー:

実機歩行 (Phase 1 のポリシー)
    ↓ データロガー
実機データ CSV (state_action_data_real.csv)
    ↓ PCに転送
オフライン学習 (scripts/model_based/train.py)
    ├── WM finetune (実機データで)
    ├── RWM-U (uncertainty_penalty=-1.0)
    └── 新ポリシー生成
    ↓
実機に再デプロイ → Phase 1 を繰り返し
```

#### 3.2.1 実機データロガー

```python
# scripts/deployment/minipi_data_logger.py (概念設計)

class RealWorldDataLogger:
    """実機歩行データを RWM フォーマットで記録

    出力フォーマット: collect_data_from_pi.py と同一
    [state(45), action(12), contact(4), termination(1)] = 62列 CSV
    """

    def __init__(self, output_dir="assets/data_minipi_real"):
        self.buffer = []
        self.output_dir = output_dir

    def log_step(self, state_45, action_12, contact_4, termination_1):
        """1制御ステップのデータを記録

        Args:
            state_45: (45,) 状態推定器の出力
            action_12: (12,) ポリシーのアクション出力
            contact_4: (4,) [l_calf, r_calf, l_ankle_roll, r_ankle_roll]
                       足裏力センサから閾値判定 (>1N → 1.0, else 0.0)
            termination_1: (1,) 転倒フラグ (安全層の緊急停止 → 1.0)
        """
        row = np.concatenate([
            state_45.cpu().numpy(),
            action_12.cpu().numpy(),
            contact_4.cpu().numpy(),
            termination_1.cpu().numpy()
        ])
        self.buffer.append(row)

    def save(self, filename="state_action_data_0.csv"):
        """CSVに書き出し (既存のオフライン学習パイプラインと互換)"""
        data = np.array(self.buffer)
        path = os.path.join(self.output_dir, filename)
        np.savetxt(path, data, delimiter=",", fmt="%.6f")
        print(f"Saved {data.shape[0]} steps to {path}")
```

#### 3.2.2 接触データの取得

```python
# contact_4 の取得方法

# 方法1: 足裏力センサ (推奨)
contact = (force_sensor_reading > 1.0).float()  # N単位の閾値

# 方法2: 電流変化検知 (力センサなしの場合)
# 接地時にモータ電流が急変する → 閾値で検知
# 精度は劣るが、追加センサ不要

# 方法3: gait_generator の desired_contact_states を代用 (非推奨)
# 実際の接触ではなく期待値 → WMの学習データとして不正確
```

#### 3.2.3 正規化パラメータの再キャリブレーション

現在の正規化パラメータ (`rsl_rl_ppo_cfg.py:94-127`) はシミュレータデータ基準。
実機データで再計算が必要。

```bash
# 実機データから正規化パラメータを計算
python scripts/reinforcement_learning/model_based/compute_normalization.py \
  --data_path assets/data_minipi_real/state_action_data_0.csv \
  --state_dim 45 --action_dim 12
```

**出力**: `state_data_mean`, `state_data_std`, `action_data_mean`, `action_data_std`
→ `minipi_flat_cfg.py` の `DataConfig` に反映

#### 3.2.4 WMのfinetuneワークフロー

```bash
# Step 1: シミュデータ + 実機データを結合 (optional)
cat assets/data_minipi/state_action_data_0.csv \
    assets/data_minipi_real/state_action_data_0.csv \
    > assets/data_minipi_mixed/state_action_data_0.csv

# Step 2: オフライン学習 (RWM-U)
# minipi_flat_cfg.py で以下を設定:
#   - dataset_folder: "data_minipi_real" (実機データのみ) or "data_minipi_mixed"
#   - uncertainty_penalty_weight: -1.0 (RWM-U 有効化)
#   - resume_path: シミュ学習済みWMのパス (transfer learning)
python scripts/reinforcement_learning/model_based/train.py --task minipi_flat
```

#### 3.2.5 RWM-U が実機適応で重要な理由

```
シミュレータで学んだWM:
  - 理想的な摩擦、剛体、遅延なしの物理を学習済み
  - 実世界のダイナミクスでは予測が不正確な領域がある

実機データでfinetuneしたWM:
  - 実世界の一部を学習 (収集データがカバーする範囲のみ)
  - 未経験の状況 (新しい床材、外乱) では予測が不確実

→ アンサンブルの意見が割れる = epistemic uncertainty が高い
→ uncertainty_penalty_weight = -1.0 で報酬からペナルティ
→ ポリシーは「WMが自信のない領域」を避けて保守的に行動
→ 安全な歩行を維持しながら、WMが確実に予測できる範囲で最適化
```

#### 3.2.6 Phase 2 の成果物と判断基準

| 指標 | Phase 1比 | 測定方法 |
|------|----------|---------|
| 歩行安定性 | 転倒率50%減 | 安全停止回数 |
| 速度追従 | コマンドの70%以上 | 速度推定ログ |
| WM予測精度 | autoregressive error 30%減 | オフライン評価 |
| 不整地対応 | 5mm以下の段差を通過 | 実機テスト |

---

### Phase 3: オンライン実機適応（最終目標）

**目的**: 歩行中にリアルタイムでWMを更新し、ポリシーを改善し続ける。

```
Phase 3 のアーキテクチャ:

┌─────────────────────────────────────────────┐
│ 実機 MiniPi                                  │
│                                              │
│  [制御ループ] 50Hz                            │
│   sensor → state_estimator → policy → motor  │
│              ↓                               │
│         data_logger                          │
│              ↓                               │
│  [学習ループ] ~0.1Hz (バックグラウンド)         │
│   replay_buffer → WM update → imagine →      │
│   PPO update → policy swap                   │
│                                              │
│  [安全監視] 50Hz                              │
│   safety_layer (常時アクティブ)                │
│   policy_validator (swap前チェック)            │
└─────────────────────────────────────────────┘
```

#### 3.3.1 非同期学習ループ

現在の `MBPOOnPolicyRunner.learn()` は同期的 (1 iteration = real rollout → WM update → imagine → PPO update)。
実機では制御ループを止めずに学習を回す必要がある。

```python
# scripts/deployment/minipi_online_adaptation.py (概念設計)

import threading
import queue

class OnlineAdaptation:
    """制御ループと学習ループを非同期で実行"""

    def __init__(self, policy, world_model, config):
        self.policy = policy
        self.world_model = world_model
        self.replay_buffer = ReplayBuffer(config.buffer_size)
        self.data_queue = queue.Queue(maxsize=10000)
        self.policy_lock = threading.Lock()

        # 学習パラメータ
        self.wm_update_interval = 500    # 500ステップ毎にWM更新
        self.policy_update_interval = 1000  # 1000ステップ毎にポリシー更新
        self.imagination_envs = 512      # 実機では控えめに
        self.imagination_steps = 24

    def control_loop(self, dt=0.02):
        """50Hz制御ループ (メインスレッド)"""
        while self.running:
            sensor_data = self.hardware.read_sensors()
            state = self.estimator.update(sensor_data)

            # ポリシー推論 (ロック付き)
            with self.policy_lock:
                obs = self.build_observation(state)
                action = self.policy(obs)

            safe_action = self.safety.clip(action, state)
            self.hardware.send_command(safe_action)

            # データをキューに入れる (学習スレッドへ)
            self.data_queue.put_nowait((state, action, contact, termination))

            time.sleep(max(0, dt - elapsed))

    def learning_loop(self):
        """学習ループ (バックグラウンドスレッド)"""
        step_count = 0
        while self.running:
            # キューからデータを取り出してReplay Bufferに格納
            while not self.data_queue.empty():
                data = self.data_queue.get()
                self.replay_buffer.insert(data)
                step_count += 1

            if step_count < self.wm_update_interval:
                time.sleep(0.1)  # データが貯まるまで待機
                continue

            # World Model 更新
            wm_loss = self.update_world_model()
            print(f"WM loss: {wm_loss:.4f}")

            if step_count >= self.policy_update_interval:
                # 想像ロールアウト → PPO更新
                new_policy = self.imagination_and_update()

                # ポリシー検証
                if self.validate_policy(new_policy):
                    with self.policy_lock:
                        self.policy = new_policy
                    print("Policy updated!")
                else:
                    print("Policy rejected (safety check failed)")

                step_count = 0

    def validate_policy(self, new_policy):
        """新ポリシーの安全性チェック (想像空間内)

        WM内で100エピソード試行:
        - 転倒率 < 10%
        - 平均速度追従 > 現ポリシーの80%
        - epistemic uncertainty の平均 < 閾値
        """
        ...

    def start(self):
        self.running = True
        self.learning_thread = threading.Thread(target=self.learning_loop, daemon=True)
        self.learning_thread.start()
        self.control_loop()  # メインスレッドで実行
```

#### 3.3.2 計算リソースの見積もり

| 処理 | 頻度 | GPU所要時間 (Jetson Orin) | 備考 |
|------|------|--------------------------|------|
| ポリシー推論 | 50Hz | ~0.5ms | MLP 200Kパラメータ |
| WM forward (単発) | 50Hz (ログ用) | ~2ms | GRU ensemble ×5 |
| WM gradient update | ~0.1Hz | ~5秒/iteration | 10 mini-batch × 1000サンプル |
| Imagination rollout | ~0.01Hz | ~30秒 | 512env × 24step × 5ensemble |
| PPO update | ~0.01Hz | ~2秒 | 標準PPO |
| **合計 (学習1サイクル)** | | **~37秒** | 制御ループに影響なし |

**結論**: Jetson Orin クラスのエッジGPUなら、制御50Hz + バックグラウンド学習は十分に実現可能。
想像環境数を512に抑えれば、約40秒で1学習サイクルが回る（25歩歩くごとに1回更新）。

#### 3.3.3 ポリシー検証機構

```python
class PolicyValidator:
    """新ポリシーをデプロイ前に想像空間内で検証

    WMの信頼性が高い領域でのみ検証結果を信頼する。
    epistemic uncertainty が高い場合は「判定不能」として保守的に棄却。
    """

    def validate(self, new_policy, world_model, num_episodes=100):
        results = self.run_imagination_episodes(
            new_policy, world_model, num_episodes
        )

        checks = {
            "survival_rate": results.survival_rate > 0.9,     # 90%以上生存
            "velocity_tracking": results.mean_vel > 0.3,       # 最低速度
            "orientation_stable": results.max_tilt < 0.5,      # 姿勢安定
            "uncertainty_low": results.mean_uncertainty < 0.5,  # WM信頼度
        }

        passed = all(checks.values())
        return passed, checks
```

#### 3.3.4 Phase 3 の成果物と判断基準

| 指標 | 目標 | 測定方法 |
|------|------|---------|
| 適応速度 | 新環境で5分以内に安定歩行 | 転倒率の時系列 |
| 外乱耐性 | 10N横力に耐える | 制御実験 |
| 不整地 | 10mm段差を通過 | 実機テスト |
| 床面変化 | 摩擦係数0.3の面で歩行 | 滑りやすいシート上テスト |
| 継続学習 | 24時間連続稼働 | 耐久テスト |

---

## 4. 実装の優先順位

### 最小構成 (Phase 1 に必要な最小セット)

```
[優先度: 必須]
1. ハードウェア通信インターフェース (MiniPi SDKに依存)
2. 状態推定器 (base_lin_vel が最難関)
3. 安全制約層 (トルク制限 + 緊急停止)
4. ポリシーのJITエクスポート
5. 50Hz制御ループ

[優先度: 高]
6. 接触検知 (足裏力センサ or 電流推定)
7. 歩行生成器のリアルタイム版

[優先度: 中]
8. データロガー (Phase 2 準備)
9. 正規化パラメータの再計算スクリプト

[優先度: 低]
10. 非同期学習ループ (Phase 3)
11. ポリシー検証機構 (Phase 3)
```

### 工数見積もり

| タスク | 想定工数 | 依存関係 |
|--------|---------|---------|
| ハードウェアIF | 1-2週間 | MiniPi SDK |
| 状態推定器 | 2-3週間 | ハードウェアIF |
| 安全制約層 | 1週間 | なし |
| JITエクスポート | 1-2日 | なし |
| 制御ループ統合 | 1週間 | 上記全て |
| **Phase 1 合計** | **5-7週間** | |
| データロガー | 2-3日 | Phase 1 |
| 正規化再計算 | 1日 | データロガー |
| オフラインfinetune検証 | 1-2週間 | 正規化 |
| **Phase 2 合計** | **2-3週間** | |
| 非同期学習ループ | 2-3週間 | Phase 2 |
| ポリシー検証 | 1週間 | 非同期ループ |
| 統合テスト | 2週間 | 上記全て |
| **Phase 3 合計** | **5-6週間** | |

---

## 5. 既存コードとの対応関係

### 再利用可能なコンポーネント

| 既存コード | 用途 | 変更の要否 |
|-----------|------|-----------|
| `mdp/gait.py` GaitGenerator | 実機でもそのまま | 変更不要 |
| `system_dynamics.py` SystemDynamicsEnsemble | WMの推論・学習 | 変更不要 |
| `actor_critic.py` ActorCritic | ポリシー推論 | JITエクスポート追加 |
| `mbpo_ppo.py` MBPOPPO | 学習アルゴリズム | 非同期化が必要(Phase3) |
| `replay_buffer.py` ReplayBuffer | データ管理 | 実機データ入力IF追加 |
| `manager_based_mbrl_env.py` の報酬計算ロジック | 想像空間での報酬 | 実機用に分離 |
| `collect_data_from_pi.py` のデータフォーマット | データ形式の参照 | 実機版を新規作成 |
| `compute_normalization.py` | 正規化パラメータ計算 | 実機データ対応済み |
| `minipi_flat_cfg.py` のオフライン設定 | Phase 2 の設定ベース | パス変更のみ |

### 新規作成が必要なコンポーネント

| ファイル | 内容 | Phase |
|---------|------|-------|
| `scripts/deployment/minipi_deploy.py` | メインデプロイスクリプト | 1 |
| `scripts/deployment/minipi_state_estimator.py` | IMU+エンコーダ→状態 | 1 |
| `scripts/deployment/minipi_safety_layer.py` | ハード制約 | 1 |
| `scripts/deployment/minipi_hardware_interface.py` | モータ通信 | 1 |
| `scripts/deployment/export_policy.py` | JIT/ONNXエクスポート | 1 |
| `scripts/deployment/minipi_data_logger.py` | 実機データ記録 | 2 |
| `scripts/deployment/minipi_online_adaptation.py` | 非同期学習 | 3 |
| `scripts/deployment/minipi_policy_validator.py` | ポリシー安全検証 | 3 |

---

## 6. リスクと対策

| リスク | 影響度 | 対策 |
|--------|-------|------|
| `base_lin_vel` 推定精度が低い | **高** | Phase 1 で外部モーキャプを併用して精度検証。脚キネマティクス推定器の精度が不足ならEKFを導入 |
| Sim-to-Real Gap が大きい | **高** | Phase 1 で定量評価。Gap が大きければ domain randomization を強化して再学習 |
| 実機データが少ない (数千ステップ) | **中** | シミュデータとの混合学習。RWM-U ペナルティで少データ領域の過学習を防止 |
| 安全層が保守的すぎて歩けない | **中** | パラメータチューニング。想像空間で事前検証 |
| Jetson の計算能力不足 | **低** | ensemble を 5→3 に削減、imagination envs を 512→128 に削減 |
| モータ通信遅延 | **中** | 遅延を状態に含める (obs に 1-2ステップ前のアクションを追加) |

---

## 7. 参考文献・関連プロジェクト

- **RWM論文**: [arXiv:2501.10100](https://arxiv.org/abs/2501.10100) - オンラインMBRL
- **RWM-U論文**: [arXiv:2504.16680](https://arxiv.org/abs/2504.16680) - オフラインMBRL + 不確実性
- **Pi_Isaaclab**: `/workspace/Pi_Isaaclab/` - MiniPi の報酬設計・歩行生成器の元実装
- **MIT Cheetah**: 脚ロボットの状態推定 (EKF) の参考実装
- **Unitree SDK**: Go1/G1 の速度推定手法 (類似ハードウェア)
- **DreamWaQ**: Dreamer ベースの四足歩行適応 (類似コンセプト)
