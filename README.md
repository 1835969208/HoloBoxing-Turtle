<div align="center">

# 🐢 HoloBoxing-Turtle

**基于 HoloMotion 的人形机器人“乌龟流”搏击策略：以静制动、3D 防骑背反杀与双活塞直拳**

*Low-Posture Figure-8 Splay, Blindspot-Free 3D Anti-Pin Reversal & Dual-Piston Straight Jab for Unitree G1 Humanoid Boxing*

<p align="center">
  <a href="README.md"><strong>简体中文</strong></a> ·
  <a href="README_en.md">English</a> ·
  <a href="docs/STRATEGY.md">策略与架构详解</a> ·
  <a href="docs/EVOLUTION.md">多版本迭代评测</a> ·
  <a href="docs/DATA_PREPARATION.md">数据准备</a> ·
  <a href="docs/ENVIRONMENT.md">环境配置</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Robot-Unitree%20G1%20(29--DOF)-0ea5e9?style=flat-square" alt="Unitree G1"/>
  <img src="https://img.shields.io/badge/Base%20Framework-HoloMotion%20V2-2563eb?style=flat-square" alt="HoloMotion V2"/>
  <img src="https://img.shields.io/badge/ONNX-11.11%20MB%20%7C%20115.7%20FPS-10b981?style=flat-square" alt="ONNX"/>
  <img src="https://img.shields.io/badge/297--Model%20Gauntlet-71.04%25%20WR%20%7C%2081.48%25%20NL-f59e0b?style=flat-square" alt="Benchmark"/>
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776ab?style=flat-square" alt="Python"/>
  <img src="https://img.shields.io/badge/License-MIT-64748b?style=flat-square" alt="MIT License"/>
</p>

</div>

---

## 🎬 实战高光演示 (Live Combat Highlights)

以下四段动图均由 **官方 MuJoCo 评测引擎（`holoboxing.evaluation`）** 实时仿真录制，展示终版模型 `v6_unified_v9_splay_v3_champ.onnx` 的核心战术闭环：

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_01_splay_ko_fastpunch.gif" alt="Figure-8 Splay KO FastPunch" width="100%"/><br/>
      <strong>① 八字低头抗撞 · 5.56s 以静制动 KO 高分快拳手 (<code>v14m</code>, 1000:1)</strong>
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_02_antipin_reversal_ko.gif" alt="3D Anti-Pin Back-Ride Reversal KO" width="100%"/><br/>
      <strong>② 3D 防骑背反杀 · 被压背瞬间顶翻逆转 KO (<code>PINS64</code> 89.1% 不败)</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_03_post30_piston_jab.gif" alt="Post-30s Stand-Up and Dual-Piston Straight Jab" width="100%"/><br/>
      <strong>③ 30s 破僵起身 · <code>v15j</code> 高频双活塞直拳点数完胜 (28:12)</strong>
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_04_vs_v2_96_zero_loss_ko.gif" alt="Zero-Loss KO vs V2-96 Baseline" width="100%"/><br/>
      <strong>④ 零失分横扫 · 6.22s 干净 KO 基线策略 (<code>V2-96</code>, 1000:0)</strong>
    </td>
  </tr>
</table>

---

## 📖 目录

- [一、缘起与初心：我们为什么开源“乌龟流”](#-一缘起与初心我们为什么开源乌龟流)
- [二、核心策略与系统架构](#-二核心策略与系统架构)
- [三、多迭代版本模型与 297 模型全库评测](#-三多迭代版本模型与-297-模型全库评测)
- [四、快速上手与一键对战评测](#-四快速上手与一键对战评测)
- [五、依赖环境、数据准备与完整训练流程](#-五依赖环境数据准备与完整训练流程)
- [六、仓库目录结构](#-六仓库目录结构)
- [七、诚实复盘：当前弱点与社区共建](#-七诚实复盘当前弱点与社区共建)
- [八、致谢、HoloMotion 引用与开源协议](#-八致谢holomotion-引用与开源协议)

---

## 💡 一、缘起与初心：我们为什么开源“乌龟流”

1. **一次来自“腿部技能探索”的意外发现**  
   参加 H-Bot / HoloBoxing 机器人拳击竞赛时，我们一开始并不是为了“防守反击”，而是想做一些真正有意思的动作拓展——尝试在冻结的 [HoloMotion V2](https://github.com/HorizonRobotics/HoloMotion) 底层控制器上训练人形机器人的**腿部格斗技能**（例如**扫堂腿 `sweep`**、**正蹬腿 `chest-kick`**）。但在强化学习训练扫堂腿的过程中，我们意外观察到一个极具启发性的涌现策略：**当机器人压低重心、稳守 `0.30 m` KO 红线之上并保持大支撑面低趴时，高重心主动进攻的对手极易在冲撞中自身失衡绊倒触发 3 秒 KO**——这就是我们“**以静制动**”乌龟流策略的由来。
2. **遗憾落败，但希望传承“乌龟流”的意志**  
   非常遗憾，我们队伍最终止步初赛，未能继续站上决赛舞台。但我们在整套“乌龟流”的工程演进中沉淀了大量关于**统一 32D 球面动作先验、无盲区 3D 物理门控、抗骑背反杀、真实失分触发机制与 Pass-3D 算子融合编译**的实战经验。我们决定把**全部核心代码、6 代里程碑策略模型和评测体系**完整开源，希望能为仍在征战比赛的选手以及人形机器人对抗控制研究者提供灵感，**欢迎大家在比赛中继续进化、传承“乌龟流”的意志！**
3. **直面短板，诚邀交流**  
   我们的策略并非无敌——面对**静态或极低侵略性的站立选手**时，目前仍缺乏足够稳定、高命中率的破僵打击手段（详见 [第七节复盘](#-七诚实复盘当前弱点与社区共建)）。如果你有更好的破僵或融合思路，非常欢迎在 [Issues](../../issues) 中留言交流！

---

## 🧠 二、核心策略与系统架构

在 H-Bot 竞赛框架中，底层控制器由官方冻结的 **HoloMotion V2** 负责将高层输出的未来 5 帧稀疏位姿轨迹（`20/40/60/80/100 ms` × 骨盆/双腕/双踝 × `9D` = `225` 维）转化为 Unitree G1 的 29 个关节力矩控制。

我们的终版架构 **`Unified-V9 Splay v3`** 将多代演化成果统一至 **单主干 3-Head + 共享 32D 球面动作先验 + 无盲区 3D 物理门控路由器** 的单文件无状态 ONNX 模型中：

<p align="center">
  <img src="assets/figures/turtle_architecture.svg" alt="HoloBoxing-Turtle System Architecture" width="98%"/>
</p>

### 四大核心技术亮点

1. **前 30s 动态抗撞八字低头趴地（`H1`）**：开局 **`1.19 s`** 稳定落位至双腕八字大张（`wsep = 0.708 m`）、双肘贴地（`elb_z = 0.158 m`）、低头避击（`head_z = 0.266 m`）；受撞挤压时自动激活横向微调与前臂抗翻支撑，80 场高压冲撞 KO 率再降 **`27.3%`**（`11/80 → 8/80`）。
2. **100% 冻结 3D 防骑背反杀（`H2`）与无死区互补门控**：用 3D 躯干主轴投影（`along ∈ [-0.26, +0.40] m`）替代传统球形距离门控消除方位盲区；用互补陡峭斜坡 `g_pin_esc` / `g_not_pin` 彻底消灭灰色僵死区，Held-Out `PINS64` 压背测试达成 **`89.06%` 不败 / `81.25%` 反杀胜率**。
3. **30s 破僵起身 + `v15j` 高频双活塞直拳 + 真实失分触发门控（`H3`）**：
   - 完整移植 `Resonance-Drive` 双活塞直拳组合器（`2.85 Hz`、`±2.8 cm` 窄走廊），站立横向走廊收窄 **`31.3%`**，骨盆/躯干统一靶心率高达 **`94.51%`**；
   - 抬脚无关高度估计 + 真空区切换带 `[0.450, 0.475] m`，彻底解决下砸背锤与水平刺拳异频相消；
   - **用“真实失分触发（`sdiff ≤ -2`）”替代“纯距离误触”**：面对贴身但打不到低头八字的高站姿对手稳趴满 30s 绝不陪打；一旦遇到真能低打拿分的深蹲快拳手立即满额唤醒直拳止损。
4. **Pass-3D 极致算子融合编译**：零禁用算子（无 `Atan`/`Einsum`/`ScatterND`/`Loop`/`If`），单文件仅 **`11.11 MB`**（远小于 `50 MB` 竞赛红线），空闲 NVIDIA L40 上含底层 HoloMotion V2 的**全链路平均时延 `8.646 ms`（`115.66 FPS`）**，`output_sanitization = 0`。

> 详细数学门控公式与物理修复剖析请参阅 👉 **[docs/STRATEGY.md](docs/STRATEGY.md)**。

---

## 📊 三、多迭代版本模型与 297 模型全库评测

为了方便社区进行消融实验和演进复现，我们在 [`checkpoints/`](checkpoints/) 中完整开源了 **6 个关键迭代版本的自包含 ONNX 模型**：

<p align="center">
  <img src="assets/figures/evolution_benchmark.svg" alt="Benchmark Evolution" width="98%"/>
</p>

### 3.1 六代开源模型版本演进对照表

| 版本 | 模型文件 (`checkpoints/`) | 体积 | 核心迭代变化 | 关键评测亮点 |
| :---: | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.82 MiB` | `Sweep-v1-v3`：扫堂腿训练中意外涌现的低姿抗摔雏形 | 发现“以静制动”物理优势 |
| **v2** | `v2_antipin_agg84.onnx` | `6.65 MiB` | `4A-AntiPin-Agg84`：引入抗骑背反杀（Anti-Pin）的低趴爬行版本 | 初步实现被骑背掀翻反杀 |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `22.97 MiB` | `4A-AntiPin-v8`：防坐地 `0.6s` 极速下扑 + `1.2s` 关断 + 30s 深蹲紧肘摆拳 | `PINS64: 82.8%`；L40 全链路 `7.45 ms` |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.02 MiB` | **`Unified-V9 DeepSquat30s`**：剔除扫腿、重构四模态 32D 共享球面先验 + 3D 无盲区门控 + Pass-3D 融合 | 体积减半；L40 **`7.22 ms`**；官方 10 场 **`8W/2D/0L`**；`PINS64` 胜率 `89.06%` |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.02 MiB` | **`Unified-V9 Splay v2-stable`**：八字低头防翻 + 解除后 30s 侧翻劫持 + `G1` 防后仰门控 + Phase 5F 仰卧救回 | **297 模型全库**：胜率由 `54.7%` 飙升至 **`67.00%`**（`199W/25D/73L`） |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.59 MiB`** | **`Unified-V9 Splay v3`（推荐终版）**：动态抗撞八字 + `v15j` 高频双活塞直拳 + **真实失分门控** + 无死区防压背 + 6 类对手 PPO | **297 模型全库：`211W/31D/55L`（`71.04%` WR / `81.48%` NL）**；`ko80: 8/80`；靶心率 **`94.51%`**；L40 **`8.65 ms`** |

### 3.2 `Splay v2-stable` vs. `Splay v3` 门禁与全库明细

| 评测维度 | 核心指标 | `v5 (Splay v2-stable)` | **`v6 (Splay v3 终版)`** | 变化 |
| :--- | :--- | :---: | :---: | :---: |
| **Gate 1 · 八字抗撞** | 80 场高压冲撞被 KO 数 (`ko80`) | `11 / 80` | **`8 / 80`** | **`-27.3%`** |
| **Gate 2 · 直拳形态** | 站立横向走廊 `glove_lat_m` / 靶心率 | `0.1870 m` / — | **`0.1284 m` / `94.51%`** | **收窄 `31.3%`** |
| **Gate 3 · 压背反杀** | Held-Out `PINS64` 不败率 / 胜率 | `87.50%` NL | **`89.06%` NL / `81.25%` WR** | 死区彻底消除 |
| **Gate 3 · 巅峰十场** | 官方 10 场（红蓝双边） / `Box4` | `7W / 1D / 2L` | **`8W / 0D / 2L` / `3W / 0D / 1L`** | 双杀 `v14m`/`agg84`/`V2-96` |
| **Gate 4 · 297 全库** | 官方 `evaluate_match`（`valid=297, err=0`） | `199W / 25D / 73L` (`67.00%`) | **`211W / 31D / 55L` (`71.04%` WR / `81.48%` NL)** | **`+12W, -18L`（负场 `-24.7%`）** |
| **同源内战 (`unified-v9`)** | 对阵 29 个历史统一架构版本 | `26W / 1D / 2L` | **`28W / 1D / 0L`** | **零败绩横扫** |
| **合规 & 性能 (L40)** | `validate(full_chain=True)` | `PASS` / `10.51 MB` | **`PASS` / `11.11 MB` / `8.646 ms` (`115.66 FPS`)** | `san=0`, `max_diff=5.35e-6` |

> 完整演进分析与各对手家族分项战绩见 👉 **[docs/EVOLUTION.md](docs/EVOLUTION.md)**，原始脱敏 JSON 指标位于 [`benchmarks/`](benchmarks/)。

---

## 🚀 四、快速上手与一键对战评测

### 1. 环境准备（依赖官方 HoloMotion）

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws

# 克隆本仓库与官方 HoloMotion（锁定已验证版本 f52dd81）
git clone https://github.com/1835969208/HoloBoxing-Turtle.git
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..

# 激活你的 Python 3.11 + PyTorch CUDA 环境后安装依赖
cd HoloBoxing-Turtle
pip install -r requirements.txt
pip install -e .

# 加载无硬编码路径的环境变量
export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source scripts/env_setup.sh
```

> 请先按照 [HoloMotion 官方指南](https://github.com/HorizonRobotics/HoloMotion/blob/master/holoboxing/README.zh-CN.md) 放置冻结底层模型 `HoloMotion/models/holomotion-v2` 与仿真资产 `HoloMotion/holoboxing/assets`。详见 **[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)**。

### 2. 一键校验与 60s 官方对战

```bash
# 校验模型契约 + 测量全链路推理时延 + 运行 60s 红蓝对战（v6 终版 vs v1 原型）
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/demo_v6_vs_v1
```

### 3. 校验预训练模型 SHA-256

```bash
cd checkpoints && shasum -a 256 -c SHA256SUMS.txt
```

---

## 🛠️ 五、依赖环境、数据准备与完整训练流程

本仓库提供从**数据采集 → 统一 32D 球面先验 → 监督蒸馏 → 专家 PPO → 多阶段闭环精调 → Pass-3D 融合导出 → 多门禁验收**的整套训练代码（所有脚本均已重构为通过环境变量解析路径，无硬编码绝对路径）：

```bash
source scripts/env_setup.sh

# 【Stage 1】四模态零扫腿数据采集与统一 32D 球面动作先验训练 (详见 docs/DATA_PREPARATION.md)
python scripts/data/harvest_4modal_data.py
python scripts/data/build_and_train_unified_prior.py
python scripts/data/verify_prior_gate3.py

# 【Stage 2】冻结 32D 解码器：3-Head SL/DAgger 热启动 -> 独立专家 PPO -> 60s 闭环联调
python scripts/train/train_phase2_sl_distill.py
python scripts/train/train_phase3_specialist_ppo.py
python scripts/train/train_phase4_e2e_60s.py

# 【Stage 3】Unified-V9 DeepSquat30s (v4) -> Splay v1 -> Splay v2-stable (v5)
python scripts/train/train_phase5a_master_polish.py
python scripts/train/train_phase5d_splay_headdown.py
python scripts/train/train_phase5f_antifall_supine.py

# 【Stage 4】Unified-V9 Splay v3 终版 (v6)：动态抗撞八字 + v15j 双活塞直拳 + 6 类对手联合 PPO
python scripts/train/train_phase6a_h1_dynstab_splay.py
python scripts/train/train_phase6b_h3_v15jab_polish.py
python scripts/train/train_phase6e_master_v3.py

# 【Stage 5】Pass-3D 算子融合单文件 ONNX 导出与一致性校验
python scripts/export/export_splay_v3_master_final.py

# 【Stage 6】四项验收门禁（Gate 1 八字抗撞 / Gate 2-3 直拳与 PINS64 / 297 模型全库对战）
python scripts/eval/eval_phase6a_splay_gate1.py
python scripts/eval/eval_phase6b_gates23.py
python scripts/eval/run_all_models_gauntlet_v3.py
```

> 若想回顾我们最初探索扫堂腿与初代抗压背的代码，请参阅 `scripts/early_exploration/`。

---

## 🗂️ 六、仓库目录结构

```text
HoloBoxing-Turtle/
├── README.md                              # 中文主文档（本页）
├── README_en.md                           # English README
├── LICENSE                                # MIT 开源协议
├── CITATION.cff                           # 学术引用元数据
├── pyproject.toml / requirements.txt      # 依赖与可编辑包配置
├── assets/
│   ├── gifs/                              # 4 段官方 MuJoCo 实战回放动图
│   └── figures/                           # 系统架构图 & 多版本评测演进矢量图 (SVG)
├── checkpoints/                           # 6 代里程碑自包含 ONNX 模型 + SHA256SUMS
├── benchmarks/                            # 脱敏后的官方门禁校验与 297 全库评测 JSON
├── docs/
│   ├── STRATEGY.md                        # 乌龟流核心机理、3D 门控与算子融合详解
│   ├── EVOLUTION.md                       # 6 代版本演进对照与比赛深度复盘
│   ├── DATA_PREPARATION.md                # 四模态去扫腿数据与 32D 球面动作先验构建
│   └── ENVIRONMENT.md                     # 软硬件依赖、HoloMotion 对接与 Docker 配置
├── src/turtle_boxing/
│   ├── paths.py                           # 环境变量统一路径解析器（零硬编码）
│   ├── gate_geometry.py                   # 无盲区 3D 压背/侧翻/真实失分/防后仰门控
│   ├── unified_policy.py                  # Unified-V9 共享先验 3-Head 核心策略
│   ├── v3_piston_jab_policy.py            # v15j 共振双活塞直拳组合器移植
│   ├── contacts/                          # 官方冲量计分、爬行与快拳接触力学模块
│   └── legacy/                            # 基础残差/深蹲策略公共基类
└── scripts/
    ├── env_setup.sh                       # 路径无关环境初始化脚本
    ├── early_exploration/                 # 早期扫堂腿 & 初代抗骑背探索脚本（乌龟流起源）
    ├── data/                              # 四模态数据采集、32D 先验训练与 Gate 3 校验
    ├── train/                             # Phase 2 -> Phase 6E 全流程训练脚本
    ├── export/                            # Pass-3D 算子融合 ONNX 编译器（v4/v5/v6）
    └── eval/                              # Gate 1~4、官方 10 场、297 全库评测与快捷对战脚本
```

---

## 🔍 七、诚实复盘：当前弱点与社区共建

虽然“乌龟流”在面对主动进攻拳手、冲撞型对手和压背爬虫时表现极具统治力，但我们在实战中也清楚暴露了一个核心短板：

> [!WARNING]
> **当前核心弱点：面对“静态或极低侵略性”的站立选手，缺乏足够稳定高效的打击策略。**
> - 前 30s 处于低趴防守等待状态，若对手同样消极观望不进攻，有效进攻窗口被压缩至后 30s；
> - 30s 起身后切换的 `v15j` 双活塞直拳虽然在靶心率与横向走廊上已有显著改善，但在面对稳态高架防守或微退步静态站立对手时，连续破防并打出 `≥ 5 N·s / 20 ms` 合法得分的稳定性仍有明显提升空间。

**我们非常欢迎大家一起探讨破局思路！** 例如：
- 基于对手近 `N` 秒位移/攻势熵的**动态提前破僵门控**（对手不动则提前起身压迫）；
- 面向静立高架靶的**切角步法 + 肋部/头部高低变线连击策略**；
- 结合真实线上对手分布的**非对称自博弈课程学习**。

👉 欢迎直接提交 **[静态对手破僵思路讨论 Issue](../../issues/new?template=static_opponent_idea.md)** 或 Pull Request，一起把“乌龟流”推向下一代！

---

## 🙏 八、致谢、HoloMotion 引用与开源协议

### 特别致谢
- 本项目的底层全身运动控制、物理仿真环境、参考训练框架与官方裁判评测工具链均构建于 **[HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)**（HoloBoxing）之上，衷心感谢地平线机器人团队的开源贡献与赛事组织！
- 感谢 **Unitree Robotics** 提供的 G1 人形机器人平台与开源生态，以及社区在物理仿真格斗领域的先驱研究（如 RoboStriker、SLMP、GGSD、SMPLOlympics）。

### 引用方式 (Citation)

如果你的研究、开源项目或竞赛方案参考了本仓库，请同时引用 **HorizonRobotics/HoloMotion** 与本项目：

```bibtex
@misc{holomotion2026,
  title        = {HoloMotion: Whole-Body Control Foundation Model and HoloBoxing},
  author       = {{Horizon Robotics}},
  year         = {2026},
  howpublished = {\url{https://github.com/HorizonRobotics/HoloMotion}}
}

@misc{holoboxing_turtle2026,
  title        = {HoloBoxing-Turtle: Low-Posture Splay, 3D Anti-Pin Reversal, and Dual-Piston Jab Strategy for Humanoid Boxing},
  author       = {{HoloBoxing-Turtle Authors}},
  year         = {2026},
  howpublished = {\url{https://github.com/1835969208/HoloBoxing-Turtle}}
}
```

### 开源协议
本项目代码与自训练高层策略权重采用 **[MIT License](LICENSE)** 开源。第三方底层控制器、仿真资产及原始人体动作数据集请遵循其各自官方许可协议。
