<div align="center">

<img src="assets/figures/hero_banner.svg" alt="HoloBoxing-Turtle 与 v6 关键指标" width="100%"/>

<br/>

<p align="center">
  <a href="https://github.com/1835969208/HoloBoxing-Turtle/actions/workflows/ci.yml">
    <img src="https://github.com/1835969208/HoloBoxing-Turtle/actions/workflows/ci.yml/badge.svg?branch=main" alt="Repository checks"/>
  </a>
  <a href="https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&amp;xhsshare=pc_web&amp;xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&amp;xsec_source=pc_share">
    <img src="https://img.shields.io/badge/%E5%B0%8F%E7%BA%A2%E4%B9%A6-%E4%B9%8C%E9%BE%9F%E6%B5%81%E7%AD%96%E7%95%A5%E5%88%86%E4%BA%AB-ff2442?style=for-the-badge" alt="小红书帖子"/>
  </a>
  <a href="mailto:19198259867@163.com">
    <img src="https://img.shields.io/badge/Email-19198259867%40163.com-0ea5e9?style=for-the-badge" alt="Email"/>
  </a>
  <img src="https://img.shields.io/badge/License-MIT-475569?style=for-the-badge" alt="MIT"/>
</p>

<p align="center">
  <b>简体中文</b> ·
  <a href="README_en.md">English</a> ·
  <a href="docs/STRATEGY.md">📖 架构详解</a> ·
  <a href="docs/EVOLUTION.md">📈 评测报告</a> ·
  <a href="docs/DATA_PREPARATION.md">📦 数据先验</a> ·
  <a href="docs/ENVIRONMENT.md">⚙️ 环境配置</a> ·
  <a href="https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&amp;xhsshare=pc_web&amp;xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&amp;xsec_source=pc_share">📕 小红书分享帖</a>
</p>

</div>

<img src="assets/figures/divider.svg" width="100%"/>

## 🎬 实战名场面 (Live MuJoCo Highlights)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_01_splay_ko_fastpunch.gif" width="100%"/><br/>
      <b>🛡️ 以静制动</b> · 八字低头抗撞 <code>5.56s</code> KO 快拳手 (<code>1000:1</code>)
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_02_antipin_reversal_ko.gif" width="100%"/><br/>
      <b>🔄 防骑背反杀</b> · 被压背瞬间俯卧撑顶翻 KO (<code>89.1%</code> 不败)
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_03_post30_piston_jab.gif" width="100%"/><br/>
      <b>🥊 30s 破僵直拳</b> · 八字稳趴准时起身 + <code>2.85 Hz</code> 双活塞直拳零封 (<code>91:0</code>)
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_04_vs_v2_96_zero_loss_ko.gif" width="100%"/><br/>
      <b>⚡ 零失分横扫</b> · <code>6.22s</code> 干净 KO 官方基线 (<code>1000:0</code>)
    </td>
  </tr>
</table>

<img src="assets/figures/divider.svg" width="100%"/>

## 🌱 开源初心：从“扫堂腿”意外诞生的乌龟流

> **“本来想练绝世腿法，结果悟出了以静制动。”**

- 🎯 **意外的涌现**：我们最初想在冻结的 [HoloMotion V2](https://github.com/HorizonRobotics/HoloMotion) 控制器上拓展 **扫堂腿、正蹬腿** 等腿部技能，却在 RL 训练中意外发现——**压低重心稳守 `0.30 m` KO 红线之上时，主动冲撞的站立对手极易自己绊倒 KO**，“乌龟流”由此诞生。
- 🔥 **意志的传承**：很遗憾我们队伍止步初赛，但整套低姿博弈、3D 防压背与算子融合架构很有实战与研究趣味。我们将 **训练代码、算子融合导出器、评测脚本和 6 代 ONNX 模型** 完整开源，**希望大家在赛场上继续传承“乌龟流”的意志！**
- 🦵 **未竟的腿法梦**：虽然我们阴差阳错走通了乌龟流，但心里依然保留着最初的执念——**衷心希望有选手能真正训练出“一击必杀”的腿部攻击技能**（哪怕脚击本身不计分，一记干净利落的扫堂腿或正蹬重击直接踢倒对手，依然是瞬间 `+1000` 分的一击 KO！）。
- 🤝 **开放的破局**：当前策略面对 **全程静止/极度保守的站立选手** 仍缺乏稳定的高命中破防手段，诚邀大家在 [Issues](../../issues) 中一起交流碰撞！

<p align="center">
  <a href="assets/figures/turtle_out_poster.png"><img src="assets/figures/turtle_out_poster.png" alt="乌龟流 OUT！项目漫画海报" width="420"/></a>
</p>

<img src="assets/figures/divider.svg" width="100%"/>

## 🧠 一图看懂战术与架构

### 1. 60 秒战术状态机

<p align="center">
  <img src="assets/figures/tactical_state_machine.svg" alt="60s Tactical State Machine" width="100%"/>
</p>

### 2. 三大核心支柱 (`Unified-V9 Splay v3`)

<table>
  <tr>
    <td width="33%" valign="top">
      <h4>🛡️ 动态八字抗撞 (Head 1)</h4>
      <ul>
        <li><code>1.19s</code> 极速落位八字低头防线</li>
        <li>受挤压自动激活横向微调支撑</li>
        <li>80 场高压碰撞 KO 率 <b>-27.3%</b></li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h4>🔄 3D 零盲区防骑背 (Head 2)</h4>
      <ul>
        <li>100% 冻结反杀专家，零遗忘</li>
        <li>躯干 3D 主轴投影 + 无死区斜坡</li>
        <li><code>PINS64</code> 压背测试 <b>89.1% 不败</b></li>
      </ul>
    </td>
    <td width="34%" valign="top">
      <h4>🥊 双活塞直拳 + 失分触发 (Head 3)</h4>
      <ul>
        <li><code>2.85 Hz</code> 直刺，靶心率 <b>94.5%</b></li>
        <li><b>真实失分触发</b>替代距离误触，不陪高站姿空耗，遇深蹲低打秒反击</li>
      </ul>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/figures/turtle_architecture.svg" alt="System Architecture" width="98%"/>
</p>

> 📐 完整门控公式、32D 球面动作先验与 Pass-3D 算子融合细节见 👉 **[docs/STRATEGY.md](docs/STRATEGY.md)**

<img src="assets/figures/divider.svg" width="100%"/>

## 🗺️ 六代版本迭代路线与评测

<p align="center">
  <img src="assets/figures/tech_roadmap.svg" alt="乌龟流六代模型演进路线" width="100%"/>
</p>

<p align="center">
  <img src="assets/figures/evolution_benchmark.svg" alt="全库胜率、不败率与负场，ONNX 体积和 v6 门禁指标" width="100%"/>
</p>

### 开源模型矩阵（均位于 [`checkpoints/`](checkpoints/)）

| 代际 | 模型文件 | 体积 | 一句话定位 | 核心战绩 |
| :---: | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.8 MiB` | 扫堂腿 RL 意外涌现的低姿雏形 | 验证“以静制动”路线 |
| **v2** | `v2_antipin_agg84.onnx` | `6.7 MiB` | 初代低趴爬行 + 骑背顶翻反杀 | 打通防压背机制 |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `23.0 MiB` | `0.6s` 防坐地极速稳趴 + 30s 深蹲摆拳 | `PINS64: 82.8%` · `7.45 ms` |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.0 MiB` | **32D 球面先验大统一** + Pass-3D 算子融合 | 体积 **-56%** · 官方 10 场 **`8W/2D/0L`** |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.0 MiB` | 八字低头趴地 + 防后仰门控 + 仰卧救回 | 297 全库 **`67.0%` 胜率** (`199W/25D/73L`) |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.6 MiB`** | **动态抗撞八字 + 双活塞直拳 + 真实失分触发** | 297 全库 **`71.0%` 胜率 / `81.5%` 不败** (`211W/31D/55L`) |

> 📊 297 模型分家族明细与门禁 JSON 数据见 👉 **[docs/EVOLUTION.md](docs/EVOLUTION.md)** & **[`benchmarks/`](benchmarks/)**

<img src="assets/figures/divider.svg" width="100%"/>

## ⚡ 3 分钟快速上手

### 1. 安装与对接 HoloMotion

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws
git clone https://github.com/1835969208/HoloBoxing-Turtle.git
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..

cd HoloBoxing-Turtle && pip install -r requirements.txt && pip install -e .
export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source scripts/env_setup.sh
```

> 底层控制器 `holomotion-v2` 与仿真资产准备请参考 **[docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)**。

### 2. 一键校验 + 60s 红蓝实战（v6 终版 vs v1 原型）

```bash
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/demo_v6_vs_v1
```

> [!NOTE]
> 数据采集阶段依赖源策略产物与回放输入。路径与用法见[动作数据与先验](docs/DATA_PREPARATION.md)。

<details>
<summary><b>训练、导出与评测入口</b></summary>

先配置 [HoloMotion 环境](docs/ENVIRONMENT.md)，再准备对应阶段的输入。各训练脚本注明必填参数和所需中间检查点。

| 阶段 | 入口 |
| --- | --- |
| 数据与先验 | [动作数据准备](docs/DATA_PREPARATION.md) |
| 三头训练 | [监督热启动](scripts/train/train_phase2_sl_distill.py) · [专家 PPO](scripts/train/train_phase3_specialist_ppo.py) · [60 秒联调](scripts/train/train_phase4_e2e_60s.py) |
| v4 → v5 | [联合精调](scripts/train/train_phase5a_master_polish.py) · [八字抗撞](scripts/train/train_phase5d_splay_headdown.py) · [仰卧恢复](scripts/train/train_phase5f_antifall_supine.py) |
| v6 | [动态八字](scripts/train/train_phase6a_h1_dynstab_splay.py) · [双活塞直拳](scripts/train/train_phase6b_h3_v15jab_polish.py) · [联合 PPO](scripts/train/train_phase6e_master_v3.py) |
| 导出与评测 | [Pass-3D 导出](scripts/export/export_splay_v3_master_final.py) · [门禁 1](scripts/eval/eval_phase6a_splay_gate1.py) · [门禁 2/3](scripts/eval/eval_phase6b_gates23.py) · [全库对战](scripts/eval/run_all_models_gauntlet_v3.py) |

</details>

<details>
<summary><b>🗂️ 点击展开：仓库目录结构</b></summary>

<br/>

```text
HoloBoxing-Turtle/
├── assets/                 # 实战 GIF 动图 & 架构/路线图/评测 SVG
├── checkpoints/            # v1 ~ v6 六代自包含 ONNX 模型 + SHA256SUMS
├── benchmarks/             # 官方门禁与 297 模型全库评测 JSON
├── docs/                   # 架构机理 / 版本演进 / 数据准备 / 环境配置
├── src/turtle_boxing/      # 3-Head 策略、3D 门控几何、双活塞直拳、环境变量路径解析
└── scripts/                # early_exploration / data / train / export / eval 全套脚本
```

</details>

<img src="assets/figures/divider.svg" width="100%"/>

## 本地检查

| 命令 | 用途 |
| --- | --- |
| `make check` | 用 Python 和 Git 运行全部仓库检查 |
| `make lint` | 检查 Python 语法 |
| `make audit-privacy` | 检查文件名、内容和受限资产 |
| `make verify-checksums` | 按 SHA-256 清单校验六代 ONNX |
| `make quick-match` | 配置 HoloMotion 后运行 v6 对 v1 |

## 🧩 当前弱点与两大社区心愿

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>⚠️ 挑战 1：攻克“静态 / 保守站立”选手</h4>
      <p>前 30s 低趴防守会将主动拿分窗口压缩至后 30s；起身后面对全程静止或高架保守观望的对手，连续打出 <code>≥ 5 N·s / 20 ms</code> 有效冲量的稳定性仍不够高。</p>
      <ul>
        <li>💡 检测对手连续零推进时<b>动态提前起身</b>？</li>
        <li>💡 侧向切角步法 + 肋部/头部高低变线连击？</li>
      </ul>
      <p>👉 <a href="../../issues/new?template=static_opponent_idea.md"><b>提交静态靶破局 Idea</b></a></p>
    </td>
    <td width="50%" valign="top">
      <h4>🦵 心愿 2：炼成“一击必杀”的腿部绝技</h4>
      <p>乌龟流源于我们对腿法的探索，但真正兼具平衡与爆发力的必杀腿技仍是未竟之梦！规则虽不给脚击单独计 1 分，但<b>直接踢倒/扫倒对手 = 3 秒一击必杀 (+1000 分 KO)</b>！</p>
      <ul>
        <li>⚡ <b>爆发扫堂腿</b>：贴地扫击支撑踝关节瞬间破坏重心</li>
        <li>⚡ <b>重炮正蹬腿</b>：高冲量踹击躯干正面一击放倒（早期尝试见 <code>scripts/early_exploration/</code>）</li>
      </ul>
      <p>👉 <a href="../../issues/new?template=one_hit_ko_leg_skill.md"><b>交流必杀腿法训练思路</b></a></p>
    </td>
  </tr>
</table>

<img src="assets/figures/divider.svg" width="100%"/>

## 📬 联系与社区交流 (Contact &amp; Social)

- 📕 **小红书图文分享**：[🐢乌龟流搏击策略分享｜地平线机甲巅峰赛（安的死噶）](https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&xhsshare=pc_web&xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&xsec_source=pc_share)
- 📧 **联系邮箱**：[19198259867@163.com](mailto:19198259867@163.com)（欢迎技术交流、比赛策略探讨与 VLA / 具身智能合作联系！）

<img src="assets/figures/divider.svg" width="100%"/>

## 🙏 致谢与引用 (Citation)

本项目构建于地平线开源的全身运动控制基座 **[HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)**（HoloBoxing）与 **Unitree G1** 平台之上，致敬官方团队的出色工作！若本项目对你有帮助，请同时引用 `HoloMotion` 与本仓库：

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

<div align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a> · May the Turtle Will Live On 🐢🥊</sub>
</div>
