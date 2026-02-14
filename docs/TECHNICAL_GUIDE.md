# Robotic World Model (RWM) 技術ガイド

## 1. プロジェクト概要

**Robotic World Model (RWM)** は、ETH Zurich が開発したモデルベース強化学習(MBRL)フレームワーク。NVIDIA Isaac Lab を拡張し、「ニューラルネットワークで物理シミュレータを学習する」ことでロボットのポリシーを効率的に訓練する。

### 2つの手法

| 手法 | 論文 | 特徴 |
|------|------|------|
| **RWM** | [arXiv:2501.10100](https://arxiv.org/abs/2501.10100) | オンライン学習。シミュレータと並行してダイナミクスモデルを更新 |
| **RWM-U** | [arXiv:2504.16680](https://arxiv.org/abs/2504.16680) | オフライン学習。事前学習済みモデルのみで方策を訓練。不確実性ペナルティで安全性確保 |

### 何ができるか

1. **World Model の学習**: ロボットの物理ダイナミクスをニューラルネットで近似
2. **Imagination によるポリシー訓練**: 学習済みダイナミクスモデル内で数千環境を仮想ロールアウト → シミュレータ不要
3. **Sim-to-Real Transfer**: 不確実性を考慮したオフライン学習で実機展開可能
4. **可視化**: 学習済みモデルの自己回帰予測を Isaac Lab 上でリアルタイム描画

---

## 2. コア技術: System Dynamics Ensemble

**ファイル**: `rsl_rl_rwm/rsl_rl/modules/system_dynamics.py`

ロボットの「世界モデル」の中核。状態遷移関数 $s_{t+1} = f(s_{t-H:t}, a_{t-H:t})$ をニューラルネットで学習する。

### アーキテクチャ

```
入力: 状態履歴 (H steps) + 行動履歴 (H steps)
  ↓
[Base Network] GRU (2層, hidden=256) or MLP
  ↓
[Ensemble Heads] × N個 (通常5個)
  ├── State Mean & Std → 次状態の確率分布（アレアトリック不確実性）
  ├── Contact Predictions → 接地状態（シグモイド）
  └── Termination → エピソード終了判定
```

### 状態表現 (45次元, MiniPi の場合)

| 成分 | 次元 | 説明 |
|------|------|------|
| base_lin_vel | 3 | ベース線速度 [m/s] |
| base_ang_vel | 3 | ベース角速度 [rad/s] |
| projected_gravity | 3 | 射影重力ベクトル |
| joint_pos | 12 | 関節角度（デフォルトからの相対値）|
| joint_vel | 12 | 関節角速度 |
| joint_torque | 12 | 関節トルク |

### 不確実性の2種類

| 種類 | 計算方法 | 意味 |
|------|---------|------|
| **Aleatoric** (偶然的) | 個別モデルの予測分散 | 環境の本質的なノイズ |
| **Epistemic** (認識論的) | アンサンブル間の予測分散 | データ不足による不確実性 |

**Epistemic不確実性**がRWM-Uの鍵。データが少ない領域ではアンサンブルの予測がばらつく → ペナルティとして報酬から差し引く → 未知領域への過度な楽観を防止。

---

## 3. 訓練パイプライン

### 3段階パイプライン

```
[Stage 1: INIT]  →  [Stage 2: PRETRAIN]  →  [Stage 3: FINETUNE]
  初期データ収集       PPO + World Model学習      Imagination ロールアウト
  (オプション)         (メインの事前学習)          (モデルベースポリシー最適化)
```

### Stage 1: INIT（初期探索）

- **目的**: 多様な初期データの収集
- **手法**: 通常のPPO（報酬重み緩和版）
- **World Model**: 訓練しない
- **報酬**: `flat_orientation_l2=0.0`（転倒ペナルティ無効）で幅広い動きを誘導
- **出力**: 探索的な方策

```bash
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Init-v0 --headless
```

### Stage 2: PRETRAIN（事前学習、最重要）

- **目的**: PPO方策とWorld Modelを同時に学習
- **手法**: MBPOOnPolicyRunner
  - PPOで方策を訓練（Isaac Lab シミュレータ上）
  - 収集された遷移データでWorld Modelを教師あり学習
  - Replay Buffer にデータ蓄積
- **World Model 学習**:
  - Multi-horizon autoregressive training（1, 2, ... 8ステップ先を予測）
  - Bootstrap ensemble（各メンバーがランダムサブセットで学習）
  - 状態 + 接触 + 終了 の同時予測
- **Imagination**: まだ無効 (`num_envs=0`)
- **推奨設定**: 4096 envs, 2000 iterations
- **出力**: 事前学習済みWorld Modelチェックポイント + PPO方策

```bash
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Pretrain-v0 --headless --num_envs 4096
```

### Stage 3: FINETUNE（モデルベース微調整）

- **目的**: 学習済みWorld Modelを活用してポリシーを高速改善
- **手法**: MBPO-PPO（Model-Based Policy Optimization）
  - **Real rollout**: 少数環境（10個）で実シミュレータと対話
  - **Imagination rollout**: 大量仮想環境（8192個）でモデル内ロールアウト
  - 両方のデータでPPO更新
- **World Modelの活用**:
  - アンサンブルからランダムにメンバー選択 → 探索促進
  - 不確実性ペナルティ（RWM-U）で過度な楽観抑制
- **データ効率**: 実環境10 envs vs 想像8192 envs → 約800倍のデータ増幅

```bash
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Finetune-v0 --headless \
  --checkpoint <pretrain_checkpoint> \
  --system_dynamics_load_path <dynamics_model.pt>
```

### オフライン訓練（RWM-U）

シミュレータ不要。事前学習済みWorld Modelと初期状態データのみで方策訓練。

```bash
python scripts/reinforcement_learning/model_based/train.py --task minipi_flat
```

---

## 4. Imagination（想像ロールアウト）の仕組み

**ファイル**: `source/mbrl/mbrl/mbrl/envs/manager_based_mbrl_env.py`

```
1. 方策がアクション出力
2. アクションを正規化 → 履歴バッファに追加
3. System Dynamics のフォワードパス:
   入力: state_history, action_history, model_id
   出力: predicted_state, aleatoric_unc, epistemic_unc, contacts, termination
4. 予測状態を逆正規化
5. ロボット固有の状態パース（速度、関節角、トルク等）
6. 報酬関数の計算（予測状態から）
7. エピソード管理（終了判定、リセット、コマンド再サンプリング）
```

### Imagination が計算できる報酬 vs できない報酬

| 報酬 | 計算可能 | 方法 |
|------|---------|------|
| track_lin_vel_xy | Yes | 予測速度 vs コマンド |
| track_ang_vel_z | Yes | 予測角速度 vs コマンド |
| feet_air_time | Yes | 予測接触状態から |
| flat_orientation_l2 | Yes | 予測重力ベクトルから |
| dof_acc_l2 | Yes | 予測joint_velの差分 |
| action_rate_l2 | Yes | アクション差分 |
| tracking_contacts_shaped_force | 近似 | 予測接触 × gait desired_contact |
| feet_slide | No | 足のworld座標なし |
| feet_distance | No | body位置なし |
| tracking_feet_swing_height | No | 足高さなし |

---

## 5. ロボット固有の実装パターン

### 新ロボット追加時のチェックリスト

各ロボット実装に必要なファイル:

```
config/<robot>/
├── __init__.py              # Gym 登録（Init/Pretrain/Finetune/Visualize）
├── flat_env_cfg.py          # 環境設定（報酬、観測、ロボット設定）
├── agents/
│   └── rsl_rl_ppo_cfg.py    # PPO/MBPO設定、正規化パラメータ
└── envs/
    ├── <robot>_manager_based_mbrl_env.py       # Imagination ロジック
    └── <robot>_manager_based_visualize_env.py  # 可視化ロジック
```

### MiniPi 実装の技術ポイント

**Gait Generator 統合** (Pi_Isaaclab からの移植):
- `GaitGenerator` クラス: クロックベースの歩行信号生成
- 観測に8次元追加: `gaits(4) + swing_targets(2) + clock(2)`
- 報酬に3項追加: `tracking_feet_swing_height(w=5.0)`, `tracking_contacts_shaped_force(w=-2.0)`, `tracking_contacts_shaped_vel(w=-2.0)`
- **なぜ必要か**: Gait generatorなしでは `flat_orientation_l2=-30.0` のペナルティが支配的で、「立つだけで歩かない」が最適解になる

**Init順序の注意点**:
- `gait_generator` は `load_managers()` のオーバーライド内で作成（`ObservationManager` の初期化前に必要）
- `_init_additional_attributes()` では作成しない（タイミングが遅い）

**Visualize環境のMRO**:
```python
class MiniPiManagerBasedVisualizeEnv(ManagerBasedVisualizeEnv, MiniPiManagerBasedMBRLEnv):
    def step(self, action):
        self.gait_generator.step_contact_targets()
        return ManagerBasedVisualizeEnv.step(self, action)  # 明示的に親クラスを指定
```

---

## 6. オフライン訓練環境 (scripts/model_based/)

シミュレータなしの pure Python 環境。

**ファイル構成**:
```
scripts/reinforcement_learning/model_based/
├── train.py                # メインの訓練スクリプト
├── envs/
│   ├── base.py             # BaseEnv（共通ロジック）
│   ├── minipi_flat.py      # MiniPi固有のImagination実装
│   └── anymal_d_flat.py    # ANYmal D固有
└── configs/
    ├── base_cfg.py          # 共通設定
    ├── minipi_flat_cfg.py   # MiniPi設定
    └── anymal_d_flat_cfg.py # ANYmal D設定
```

**オンライン環境との差異**:
- Isaac Lab の `ManagerBasedRLEnv` を継承しない
- 状態正規化は `dataset.normalize() / denormalize()` で実施
- コマンド（速度指令）はランダムサンプリング
- 報酬の重みは config dict で指定（`RewardManager` 不使用）

---

## 7. 可視化 (Visualize)

**原理**: 実ロボットと想像ロボットを並べて表示

- **偶数インデックス環境** → 実シミュレータ（PPO制御）
- **奇数インデックス環境** → World Model の予測に基づく状態リセット

`ManagerBasedVisualizeEnv.step()`:
1. 実環境でPPO → 物理シミュレーション
2. 同じアクションをWorld Modelに入力 → 予測状態を取得
3. 想像環境のロボットを予測状態にリセット
4. → 実と想像のズレが World Model の精度を視覚的に示す

```bash
# 可視化
python visualize.py --task Template-Isaac-Velocity-Flat-MiniPi-Visualize-v0 \
  --num_envs 10 --load_run <run_name>

# 動画保存
python visualize.py --task Template-Isaac-Velocity-Flat-MiniPi-Visualize-v0 \
  --num_envs 10 --headless --video --video_length 300 --load_run <run_name>
```

---

## 8. 重要な設計判断と根拠

| 判断 | 根拠 |
|------|------|
| Ensemble size = 5 | Epistemic不確実性推定の精度 vs 計算コスト |
| History horizon = 32 | マルコフ性の近似に十分な時間窓 |
| Forecast horizon = 8 | Autoregressive training の累積誤差制御 |
| GRU (not Transformer) | 履歴を逐次処理、メモリ効率が良い |
| 状態正規化 | 異なるスケールの物理量（角度 vs トルク）の統一 |
| Imagination 8192 envs | GPU並列で高速。実環境の800倍のデータ効率 |
| Gait generator を環境に組み込み | World Modelはクロック信号を予測しない。環境側で生成してポリシーに与える |

---

## 9. トラブルシューティング・ノウハウ

### 「ロボットが立つだけで歩かない」

**症状**: `feet_air_time ≈ 0`, `error_vel_xy > 1.0`

**原因**: 歩行を促す正の報酬信号が弱い。`flat_orientation_l2=-30.0` のペナルティに対抗する信号がない。

**解決策**: Gait generator + tracking_feet_swing_height (w=5.0) を追加。Pi_Isaaclab パターン。

### ObservationManager の初期化エラー

**症状**: `AttributeError: object has no attribute 'xxx'`

**原因**: 観測関数が `env.xxx` にアクセスするが、`load_managers()` 時点で未初期化。

**解決策**: `load_managers()` をオーバーライドし、`super().load_managers()` の前に必要な属性を作成。

```python
def load_managers(self):
    self.gait_generator = GaitGenerator(...)  # super() の前に作成
    super().load_managers()
```

### Visualize 環境の obs 形式エラー

**症状**: `TypeError: tuple indices must be integers or slices, not str`

**原因**: `RslRlVecEnvWrapper` は `obs` を plain tensor で返すが、`ActorCritic.get_actor_obs()` は `obs["policy"]` の dict アクセスを期待。

**解決策**: visualize.py でobs を dict でラップ:
```python
policy_obs, _, _, _ = env.step(actions)
obs = {"policy": policy_obs}
```

### headless モードでの viewport エラー

**症状**: `ModuleNotFoundError: No module named 'omni.kit.viewport'`

**解決策**: try/except でラップ:
```python
try:
    from omni.kit.viewport.menubar.lighting.actions import _set_lighting_mode
    _set_lighting_mode("Grey Studio")
except (ImportError, ModuleNotFoundError):
    pass
```

---

## 10. MiniPi コマンドリファレンス

```bash
# Stage 1: Init（初期探索データ収集）
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Init-v0 --headless --num_envs 2048

# Stage 2: Pretrain（World Model + PPO 同時学習）
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Pretrain-v0 --headless --num_envs 4096

# Stage 3: Finetune（Imagination ロールアウト付き）
python train.py --task Template-Isaac-Velocity-Flat-MiniPi-Finetune-v0 --headless \
  --checkpoint logs/rsl_rl/minipi_flat/<run>/model_2000.pt \
  --system_dynamics_load_path logs/rsl_rl/minipi_flat/<run>/model_2000.pt

# オフライン訓練（シミュレータ不要）
python scripts/reinforcement_learning/model_based/train.py --task minipi_flat

# 可視化
python visualize.py --task Template-Isaac-Velocity-Flat-MiniPi-Visualize-v0 \
  --num_envs 10 --load_run <run_name>

# 動画保存
python visualize.py --task Template-Isaac-Velocity-Flat-MiniPi-Visualize-v0 \
  --num_envs 10 --headless --video --video_length 300 --load_run <run_name>
```

---

## 11. ファイルマップ

### オンライン（Isaac Lab 連携）

```
source/mbrl/mbrl/
├── mbrl/envs/
│   ├── manager_based_mbrl_env.py          # Imagination 基底クラス
│   └── manager_based_visualize_env.py     # 可視化基底クラス
└── tasks/manager_based/locomotion/velocity/
    ├── mdp/
    │   ├── gait.py                        # GaitGenerator クラス
    │   ├── observations.py                # カスタム観測関数
    │   └── rewards.py                     # カスタム報酬関数
    └── config/minipi/
        ├── flat_env_cfg.py                # 環境設定（報酬・観測・ロボット）
        ├── agents/rsl_rl_ppo_cfg.py       # アルゴリズム設定
        └── envs/
            ├── minipi_manager_based_mbrl_env.py      # Imagination 実装
            └── minipi_manager_based_visualize_env.py  # 可視化実装

scripts/reinforcement_learning/rsl_rl/
├── train.py        # オンライン訓練スクリプト
├── visualize.py    # 可視化スクリプト
└── play.py         # 推論スクリプト
```

### オフライン（シミュレータ不要）

```
scripts/reinforcement_learning/model_based/
├── train.py                     # オフライン訓練
├── envs/minipi_flat.py          # MiniPi Imagination 環境
└── configs/minipi_flat_cfg.py   # MiniPi 設定
```

### rsl_rl_rwm（外部ライブラリ）

```
rsl_rl_rwm/rsl_rl/
├── modules/
│   ├── system_dynamics.py       # World Model (Ensemble)
│   └── actor_critic.py          # PPO Actor-Critic
├── algorithms/
│   ├── ppo.py                   # 標準PPO
│   └── mbpo_ppo.py              # MBPO-PPO（World Model統合）
└── runners/
    ├── on_policy_runner.py      # 標準PPOランナー
    └── mbpo_on_policy_runner.py # MBPOランナー（Pretrain/Finetune用）
```

---

## 12. 実機デプロイ・リアルワールド適応

実機MiniPiへの展開と現実世界での適応学習については、別ドキュメントに詳細を記載:

**→ [REAL_WORLD_DEPLOYMENT.md](./REAL_WORLD_DEPLOYMENT.md)**

Phase 1 (Zero-Shot Transfer) → Phase 2 (オフライン実機適応) → Phase 3 (オンライン適応) の
3段階ロードマップ、概念設計コード、安全制約、計算リソース見積もりを含む。
