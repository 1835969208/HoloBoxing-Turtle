<div align="center">

<img src="assets/figures/hero_banner.svg" alt="HoloBoxing-Turtle Banner" width="100%"/>

<br/>

<p align="center">
  <img src="https://img.shields.io/badge/Robot-Unitree%20G1-0ea5e9?style=for-the-badge&logo=robotframework&logoColor=white" alt="Unitree G1"/>
  <img src="https://img.shields.io/badge/Base-HoloMotion%20V2-2563eb?style=for-the-badge" alt="HoloMotion V2"/>
  <img src="https://img.shields.io/badge/Gauntlet-211W%20%2F%2031D%20%2F%2055L-10b981?style=for-the-badge" alt="297 Gauntlet"/>
  <img src="https://img.shields.io/badge/ONNX-11.1%20MB%20%C2%B7%20115.7%20FPS-8b5cf6?style=for-the-badge" alt="ONNX"/>
  <img src="https://img.shields.io/badge/License-MIT-475569?style=for-the-badge" alt="MIT"/>
</p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="docs/STRATEGY.md">📖 Architecture</a> ·
  <a href="docs/EVOLUTION.md">📈 Benchmarks</a> ·
  <a href="docs/DATA_PREPARATION.md">📦 Data &amp; Prior</a> ·
  <a href="docs/ENVIRONMENT.md">⚙️ Environment</a>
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
- 🔥 **Passing the Torch**: Although our team stopped at the preliminaries, we are open-sourcing our **entire training codebase and 6 milestone models** so the community can carry the Turtle Style forward!
- 🦵 **Our Unfinished Dream — One-Hit-KO Leg Skills**: Even though our leg-skill experiments led us to the Turtle Style, we still hope a competitor out there truly masters a **one-hit-KO leg attack** (a clean leg sweep or explosive front chest kick that topples the opponent straight into a `+1000` KO!).
- 🤝 **Open Challenge**: Our main limitation is **breaking passive / static upright opponents** consistently—join the discussion in [Issues](../../issues)!

<img src="assets/figures/divider.svg" width="100%"/>

## 🧠 Tactics & Architecture at a Glance

```mermaid
flowchart LR
    A(["⏱️ 0s Start"]) --> B["🛡️ Head 1 · Figure-8 Low Splay<br/>0.71m Arm Span · Active Roll-Bracing"]
    B -- "Back-Mounted<br/>(3D Spine Pin Gate)" --> C["🔄 Head 2 · Frozen Anti-Pin<br/>Push-Up Buck-Flip / Crawl Tear-Out"]
    C -- "Escaped" --> B
    B -- "t ≥ 30s Breakout<br/>or Score Deficit ≤ -2" --> D["🥊 Head 3 · Rise + Dual-Piston Jab<br/>2.85Hz Straight Jab / Dorsal Hammer"]
    D -- "Pinned" --> C
```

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
  <img src="assets/figures/turtle_architecture.svg" alt="System Architecture" width="98%"/>
</p>

<img src="assets/figures/divider.svg" width="100%"/>

## 🗺️ Technical Evolution Roadmap & Benchmarks

<p align="center">
  <img src="assets/figures/tech_roadmap.svg" alt="Technical Evolution Roadmap" width="99%"/>
</p>

<p align="center">
  <img src="assets/figures/evolution_benchmark.svg" alt="Benchmark Evolution" width="98%"/>
</p>

| Gen | Checkpoint ([`checkpoints/`](checkpoints/)) | Size | Milestone Summary | Key Result |
| :---: | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.8 MiB` | Emergent low-posture prototype from leg-sweep RL | Counter-momentum proof |
| **v2** | `v2_antipin_agg84.onnx` | `6.7 MiB` | First low-crawl policy with back-ride reversal | Anti-pin unlocked |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `23.0 MiB` | `0.6s` safe fast-drop + 30s deep-squat hooks | `PINS64: 82.8%` · `7.45 ms` |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.0 MiB` | **Unified 32D Spherical Prior** + Pass-3D fusion | `-56%` size · Official 10: **`8W/2D/0L`** |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.0 MiB` | Head-down splay + anti-backfall gate + supine recovery | 297 Gauntlet: **`67.0%` WR** |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.6 MiB`** | **Dynamic splay + dual-piston jab + score-deficit gate** | 297 Gauntlet: **`71.0%` WR / `81.5%` NL** |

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

<details>
<summary><b>🛠️ Click to expand: Full Training &amp; Export Pipeline (Stage 1 ~ Stage 6)</b></summary>

<br/>

```bash
source scripts/env_setup.sh

# Stage 1: 4-Modal Zero-Sweep Data & Unified 32D Spherical Prior
python scripts/data/harvest_4modal_data.py
python scripts/data/build_and_train_unified_prior.py
python scripts/data/verify_prior_gate3.py

# Stage 2: 3-Head SL/DAgger -> Specialist PPO -> 60s Closed-Loop Polish
python scripts/train/train_phase2_sl_distill.py
python scripts/train/train_phase3_specialist_ppo.py
python scripts/train/train_phase4_e2e_60s.py

# Stage 3: v4 (DeepSquat30s) -> Splay v1 -> v5 (Splay v2-stable)
python scripts/train/train_phase5a_master_polish.py
python scripts/train/train_phase5d_splay_headdown.py
python scripts/train/train_phase5f_antifall_supine.py

# Stage 4: v6 Final (Dynamic Splay H1 + Dual-Piston Jab H3 + 6-Family PPO)
python scripts/train/train_phase6a_h1_dynstab_splay.py
python scripts/train/train_phase6b_h3_v15jab_polish.py
python scripts/train/train_phase6e_master_v3.py

# Stage 5 & 6: Pass-3D Fused ONNX Export & Multi-Gate Evaluation
python scripts/export/export_splay_v3_master_final.py
python scripts/eval/eval_phase6a_splay_gate1.py
python scripts/eval/eval_phase6b_gates23.py
python scripts/eval/run_all_models_gauntlet_v3.py
```

</details>

<img src="assets/figures/divider.svg" width="100%"/>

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
