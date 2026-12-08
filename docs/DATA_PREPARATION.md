# 📦 数据准备与 32D 球面动作先验构建 (Data Preparation)

本文档说明 **HoloBoxing-Turtle** 的动作数据来源、零扫腿四模态切片构建方法，以及统一 32D 球面动作先验（Spherical Latent Motion Prior）的训练与三门禁校验流程。

> [!IMPORTANT]
> **版权与合规声明**：本仓库**不包含**任何第三方受限原始数据集（如 InterHuman、SMPL 人体模型参数文件、RoboStriker 原始资产）或官方冻结的底层 HoloMotion V2 权重。请先按照 [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion/blob/master/holoboxing/README.zh-CN.md) 官方教程自行获取基础资产与前置数据。

---

## 1. 基础数据源准备（沿用 HoloMotion 官方管线）

1. **基础环境与资产**：按照 [docs/ENVIRONMENT.md](ENVIRONMENT.md) 克隆 `HorizonRobotics/HoloMotion`（推荐锁定至 `f52dd81`），准备：
   - 官方冻结底层控制器：`HoloMotion/models/holomotion-v2`
   - Unitree G1 拳击仿真资产：`HoloMotion/holoboxing/assets`
   - 官方基线对照模型（用于生成对抗/热身轨迹，如官方参考流程训练得到的站立基线策略）
2. **外部公开人体/机器人动作数据**（用于前期探索与基础站立/出拳先验）：
   - **InterHuman**（配对交互动作，用于官方参考流程的监督初始化，需配合相应 SMPL 模型与独立重定向环境）
   - **RoboStriker**（机器人格斗动作先验与风格参考）

---

## 2. Unified-V9 零扫腿四模态数据集（325 条纯净切片）

早期版本（`v1–v3`）混合了扫腿动作导致低趴姿偶发抬腿失衡。在 `Unified-V9` 架构大重构中，我们通过**仿真回放采集 + 物理过滤**构建了 **325 条零扫腿纯净四模态切片**，按运动家族零泄漏划分 Train / Val / Test：

| 模态子集 | 切片数量 | 核心动作内容 | 对应专家头 |
| :--- | :---: | :--- | :---: |
| `low_plank_crawl` | 99 | 稳定低趴支撑、八字前臂承重与小幅抗撞微调 | `H1`（前 30s 防守） |
| `antipin_dual_escape` | 66 | 俯卧撑顶翻（Buck-Flip）与强力爬行挣脱骑背压制 | `H2`（3D 防压背） |
| `prone_to_deepsquat` | 50 | 低趴 → 屈膝收脚 → 稳态深蹲起身过渡桥接 | `H3`（30s 破僵起身） |
| `v10n_deepsquat_punch` | 110 | 深蹲稳态连续交替快拳与靶心瞄准 | `H3`（站立/深蹲打点） |
| **总计** | **325** | **0% 扫腿动作，覆盖全周期四大战术模态** | 共享 32D 先验 |

### 执行数据采集与先验训练

```bash
source scripts/env_setup.sh

# Step 1: 采集四模态零扫腿轨迹切片
python scripts/data/harvest_4modal_data.py

# Step 2: 零家族泄漏划分 + 训练统一 32D 球面动作先验 (S^31 Decoder)
python scripts/data/build_and_train_unified_prior.py

# Step 3: Gate 3 MuJoCo 实机物理闭环瓶颈验证
python scripts/data/verify_prior_gate3.py
```

---

## 3. 32D 球面动作先验验证标准（参考基准）

成功构建的统一 32D 先验应达到以下三项验证指标（我们实测基准）：

| 验证门禁 | 评测内容 | 实测基准 |
| :--- | :--- | :--- |
| **Gate 1 · 重建精度** | 10,190 个未见测试滑动窗口 | 位置误差 **`1.724 cm`**，旋转误差 **`2.891°`** |
| **Gate 2 · 球面覆盖度** | 50,000 次 $S^{31}$ 均匀采样 | 低趴 (`<0.42m`) `53.56%` · 深蹲 (`0.42–0.60m`) `27.71%` · 站立 (`>0.60m`) `18.74%` · 快拳 (`>2.5 m/s`) `94.08%` (`p95 = 10.07 m/s`) |
| **Gate 3 · 物理闭环** | 经 32D 解码瓶颈在 MuJoCo 中实时闭环跟踪 | 稳态深蹲高度 `0.504 m`，闭环跟踪位置误差 **`3.19 cm`** |

---

## 4. 早期腿部探索数据脚本（可选）

如果你对我们最初如何从扫堂腿实验发现“乌龟流”感兴趣，可参考 `scripts/early_exploration/`：
- `build_sweep_dataset.py` & `train_sweep_rl.py`：扫堂腿数据准备与早期 RL 实验；
- `build_antipin_dataset.py` & `train_antipin_v2.py`：初代骑背压制状态采集与反杀训练。
