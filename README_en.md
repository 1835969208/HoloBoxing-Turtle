<div align="center">

<img src="assets/figures/hero_banner_en.svg" alt="HoloBoxing-Turtle and key v6 metrics" width="100%"/>

<br/>

<p align="center">
  <a href="https://github.com/1835969208/HoloBoxing-Turtle/actions/workflows/ci.yml">
    <img src="https://github.com/1835969208/HoloBoxing-Turtle/actions/workflows/ci.yml/badge.svg?branch=main" alt="Repository checks"/>
  </a>
  <a href="https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&amp;xhsshare=pc_web&amp;xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&amp;xsec_source=pc_share">
    <img src="https://img.shields.io/badge/Xiaohongshu-Strategy%20Post-ff2442?style=for-the-badge" alt="Xiaohongshu Post"/>
  </a>
  <a href="mailto:19198259867@163.com">
    <img src="https://img.shields.io/badge/Email-19198259867%40163.com-0ea5e9?style=for-the-badge" alt="Email"/>
  </a>
  <img src="https://img.shields.io/badge/License-MIT-475569?style=for-the-badge" alt="MIT"/>
</p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="docs/STRATEGY.md">📖 Architecture</a> ·
  <a href="docs/EVOLUTION.md">📈 Benchmarks</a> ·
  <a href="docs/DATA_PREPARATION.md">📦 Data &amp; Prior</a> ·
  <a href="docs/ENVIRONMENT.md">⚙️ Environment</a> ·
  <a href="https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&amp;xhsshare=pc_web&amp;xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&amp;xsec_source=pc_share">📕 Xiaohongshu Post</a>
</p>

</div>

<img src="assets/figures/divider.svg" width="100%"/>

## 🎬 Live MuJoCo Highlights

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_01_splay_ko_fastpunch.gif" width="100%"/><br/>
      <b>🛡️ Stillness Overcomes Motion</b> · <code>5.56s</code> Counter KO vs FastPunch (<code>1000:1</code>)
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_02_antipin_reversal_ko.gif" width="100%"/><br/>
      <b>🔄 3D Anti-Pin Reversal</b> · Instant Buck-Flip KO (<code>89.1%</code> Non-Loss)
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_03_post30_piston_jab.gif" width="100%"/><br/>
      <b>🥊 30s Breakout Jab</b> · Clean Stand-Up + <code>2.85 Hz</code> Dual-Piston Jab Shutout (<code>91:0</code>)
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_04_vs_v2_96_zero_loss_ko.gif" width="100%"/><br/>
      <b>⚡ Zero-Loss Sweep</b> · <code>6.22s</code> Clean KO vs Baseline (<code>1000:0</code>)
    </td>
  </tr>
</table>

<img src="assets/figures/divider.svg" width="100%"/>

## 🌱 Origin Story: How Leg Sweeps Birthed the "Turtle Style"

- 🎯 **Serendipitous Discovery**: We originally set out to train **leg combat skills (leg sweeps & chest kicks)** on top of the frozen [HoloMotion V2](https://github.com/HorizonRobotics/HoloMotion) controller. During RL training, an unexpected tactic emerged: holding a wide, low stance safely above the `0.30 m` KO line caused aggressive upright strikers to trip over us into 3-second KOs.
- 🔥 **Passing the Torch**: Although our team stopped at the preliminaries, we are open-sourcing our **training code, fused ONNX exporters, evaluation scripts, and six milestone models** so the community can carry the Turtle Style forward!
- 🦵 **Our Unfinished Dream — One-Hit-KO Leg Skills**: Even though our leg-skill experiments led us to the Turtle Style, we still hope a competitor out there truly masters a **one-hit-KO leg attack** (a clean leg sweep or explosive front chest kick that topples the opponent straight into a `+1000` KO!).
- 🤝 **Open Challenge**: Our main limitation is **breaking passive / static upright opponents** consistently—join the discussion in [Issues](../../issues)!

<p align="center">
  <a href="assets/figures/turtle_out_poster.png"><img src="assets/figures/turtle_out_poster.png" alt="Turtle Style OUT! illustrated project poster" width="420"/></a>
</p>

<img src="assets/figures/divider.svg" width="100%"/>

## 🧠 Tactics & Architecture at a Glance

<p align="center">
  <img src="assets/figures/tactical_state_machine_en.svg" alt="60s Tactical State Machine" width="100%"/>
</p>

<table>
  <tr>
    <td width="33%" valign="top">
      <h4>🛡️ Dynamic Splay (Head 1)</h4>
      <ul>
        <li><code>1.19s</code> rapid head-down bracing</li>
        <li>Lateral micro-shift under impact</li>
        <li>Collision KOs cut by <b>27.3%</b></li>
      </ul>
    </td>
    <td width="33%" valign="top">
      <h4>🔄 3D Anti-Pin (Head 2)</h4>
      <ul>
        <li>100% frozen specialist, zero forgetting</li>
        <li>3D spine projection + zero-deadzone ramp</li>
        <li><b>89.1% non-loss</b> on <code>PINS64</code></li>
      </ul>
    </td>
    <td width="34%" valign="top">
      <h4>🥊 Piston Jab + Score Gate (Head 3)</h4>
      <ul>
        <li><code>2.85 Hz</code> straight jab, <b>94.5%</b> bullseye</li>
        <li><b>Real score-deficit trigger</b> replaces distance false alarms</li>
      </ul>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/figures/turtle_architecture_en.svg" alt="System Architecture" width="100%"/>
</p>

<img src="assets/figures/divider.svg" width="100%"/>

## 🗺️ Technical Evolution Roadmap & Benchmarks

<p align="center">
  <img src="assets/figures/tech_roadmap_en.svg" alt="Six generations of Turtle Style" width="100%"/>
</p>

<p align="center">
  <img src="assets/figures/evolution_benchmark_en.svg" alt="Gauntlet win rate, non-loss rate and losses, ONNX sizes, and v6 gate metrics" width="100%"/>
</p>

| Gen | Checkpoint ([`checkpoints/`](checkpoints/)) | Size | Milestone Summary | Key Result |
| :---: | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.8 MiB` | Emergent low-posture prototype from leg-sweep RL | Counter-momentum proof |
| **v2** | `v2_antipin_agg84.onnx` | `6.7 MiB` | First low-crawl policy with back-ride reversal | Anti-pin unlocked |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `23.0 MiB` | `0.6s` safe fast-drop + 30s deep-squat hooks | `PINS64: 82.8%` · `7.45 ms` |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.0 MiB` | **Unified 32D Spherical Prior** + Pass-3D fusion | `-56%` size · Official 10: **`8W/2D/0L`** |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.0 MiB` | Head-down splay + anti-backfall gate + supine recovery | 297 Gauntlet: **`67.0%` WR** |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.6 MiB`** | **Dynamic splay + dual-piston jab + score-deficit gate** | 297 Gauntlet: **`71.04%` WR / `81.48%` NL** (`211W/31D/55L`) |

<img src="assets/figures/divider.svg" width="100%"/>

## ⚡ 3-Minute Quick Start

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws
git clone https://github.com/1835969208/HoloBoxing-Turtle.git
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..

cd HoloBoxing-Turtle && pip install -r requirements.txt && pip install -e .
export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source scripts/env_setup.sh

# Validate contract + benchmark latency + run 60s official match (v6 vs v1)
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/demo_v6_vs_v1
```

> [!NOTE]
> The data collection stage expects source policies and replay inputs. See [Data Preparation](docs/DATA_PREPARATION.md) before running it.

<details>
<summary><b>Training, export &amp; evaluation entry points</b></summary>

Prepare [HoloMotion](docs/ENVIRONMENT.md) and the inputs for the stage you plan to run. The training scripts specify their CLI flags and required intermediate checkpoints.

| Stage | Entry points |
| --- | --- |
| Data & prior | [Data preparation](docs/DATA_PREPARATION.md) |
| Three-head training | [Supervised warm start](scripts/train/train_phase2_sl_distill.py) · [Specialist PPO](scripts/train/train_phase3_specialist_ppo.py) · [60-second closed-loop training](scripts/train/train_phase4_e2e_60s.py) |
| v4 → v5 | [Joint fine-tuning](scripts/train/train_phase5a_master_polish.py) · [Splay defense](scripts/train/train_phase5d_splay_headdown.py) · [Supine recovery](scripts/train/train_phase5f_antifall_supine.py) |
| v6 | [Dynamic splay](scripts/train/train_phase6a_h1_dynstab_splay.py) · [Dual-piston jabs](scripts/train/train_phase6b_h3_v15jab_polish.py) · [Joint PPO](scripts/train/train_phase6e_master_v3.py) |
| Export & evaluation | [Pass-3D export](scripts/export/export_splay_v3_master_final.py) · [Gate 1](scripts/eval/eval_phase6a_splay_gate1.py) · [Gates 2/3](scripts/eval/eval_phase6b_gates23.py) · [Gauntlet](scripts/eval/run_all_models_gauntlet_v3.py) |

</details>

<img src="assets/figures/divider.svg" width="100%"/>

## Local checks

| Command | Purpose |
| --- | --- |
| `make check` | Run repository checks with Python and Git |
| `make lint` | Check Python syntax |
| `make audit-privacy` | Scan filenames and content for sensitive data and restricted assets |
| `make verify-checksums` | Verify all six ONNX files against the SHA-256 manifest |
| `make quick-match` | Run v6 vs v1 after configuring HoloMotion |

## 🧩 Open Challenges &amp; Community Wishlist

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>⚠️ Challenge 1: Breaking Static Upright Opponents</h4>
      <p>Against completely stationary or passive upright guards, spending 30s in low defense leaves only 30s to score, where landing consistent <code>≥ 5 N·s / 20 ms</code> strikes remains unstable.</p>
      <p>👉 <a href="../../issues/new?template=static_opponent_idea.md"><b>Share Static-Opponent Breakout Ideas</b></a></p>
    </td>
    <td width="50%" valign="top">
      <h4>🦵 Wish 2: True One-Hit-KO Leg Attack Skills</h4>
      <p>While foot contacts don't add 1 point directly, an explosive <b>leg sweep</b> or <b>front chest kick</b> that topples the opponent triggers an instant <b>+1000-point KO</b>! Early scripts are in <code>scripts/early_exploration/</code>—we hope someone makes this dream reality!</p>
      <p>👉 <a href="../../issues/new?template=one_hit_ko_leg_skill.md"><b>Discuss One-Hit-KO Leg Skills</b></a></p>
    </td>
  </tr>
</table>

<img src="assets/figures/divider.svg" width="100%"/>

## 📬 Contact &amp; Community

- 📕 **Xiaohongshu Illustrated Post**: [🐢 Turtle-Style Combat Strategy Share | Horizon Mecha Competition](https://www.xiaohongshu.com/discovery/item/6b183ffd000000000f033825?source=webshare&xhsshare=pc_web&xsec_token=ABZs1ZPixS-fHj_QJUKneRt7ZlsrOzEvPhtvaJEtaV6ns=&xsec_source=pc_share)
- 📧 **Email**: [19198259867@163.com](mailto:19198259867@163.com) (Open to technical discussions, humanoid RL ideas, and VLA / Embodied AI opportunities!)

<img src="assets/figures/divider.svg" width="100%"/>

## 🙏 Acknowledgements & Citation

Built upon **[HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)** and **Unitree G1**. Please cite both `HoloMotion` and this repository if you build upon our work:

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
