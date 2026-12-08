<div align="center">

# 🐢 HoloBoxing-Turtle

**Low-Posture Figure-8 Splay, Blindspot-Free 3D Anti-Pin Reversal & Dual-Piston Straight Jab for Unitree G1 Humanoid Boxing on HoloMotion**

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="README_en.md"><strong>English</strong></a> ·
  <a href="docs/STRATEGY.md">Strategy &amp; Architecture (CN)</a> ·
  <a href="docs/EVOLUTION.md">Benchmarks &amp; Evolution (CN)</a> ·
  <a href="docs/DATA_PREPARATION.md">Data Prep</a> ·
  <a href="docs/ENVIRONMENT.md">Environment</a>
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

## 🎬 Live Combat Highlights

All four clips below are rendered directly from the official MuJoCo evaluation engine (`holoboxing.evaluation`) running our final single-file model `v6_unified_v9_splay_v3_champ.onnx`:

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_01_splay_ko_fastpunch.gif" alt="Figure-8 Splay KO FastPunch" width="100%"/><br/>
      <strong>① Figure-8 Low Splay · 5.56s Counter-Momentum KO vs FastPunch (<code>v14m</code>, 1000:1)</strong>
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_02_antipin_reversal_ko.gif" alt="3D Anti-Pin Back-Ride Reversal KO" width="100%"/><br/>
      <strong>② 3D Anti-Pin Escape · Instant Buck-Flip Reversal KO (<code>PINS64</code> 89.1% Non-Loss)</strong>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_03_post30_piston_jab.gif" alt="Post-30s Stand-Up and Dual-Piston Straight Jab" width="100%"/><br/>
      <strong>③ Post-30s Breakout Rise · <code>v15j</code> Dual-Piston Straight Jab Win (28:12)</strong>
    </td>
    <td align="center" width="50%">
      <img src="assets/gifs/demo_04_vs_v2_96_zero_loss_ko.gif" alt="Zero-Loss KO vs V2-96 Baseline" width="100%"/><br/>
      <strong>④ Clean Sweep · 6.22s Zero-Loss KO vs Baseline (<code>V2-96</code>, 1000:0)</strong>
    </td>
  </tr>
</table>

---

## 💡 Origin Story & Why We Open-Source This

1. **An Unexpected Discovery Born from Leg-Skill Exploration**  
   When we joined the H-Bot / HoloBoxing humanoid combat competition, our original goal was to push humanoid skill boundaries by training **leg combat techniques** (such as leg sweeps and front chest kicks) on top of the frozen [HoloMotion V2](https://github.com/HorizonRobotics/HoloMotion) whole-body controller. During reinforcement learning for leg sweeps, an unexpected emergent behavior appeared: when the robot dropped into a wide, low-center-of-mass stance safely above the `0.30 m` KO height threshold, aggressive upright strikers frequently tripped over our braced low posture and suffered rapid 3-second KOs. From that serendipitous discovery, we systematized the **"Turtle Style" (stillness overcoming motion)** combat paradigm.
2. **Passing the Torch**  
   Although our team unfortunately did not advance to the finals, we believe this strategy—and the full engineering stack behind it—is unique and valuable for the humanoid RL community. We are open-sourcing our complete training pipeline, 3D gating geometry, Pass-3D fused ONNX exporters, 6 milestone checkpoints, and evaluation suite so others can carry the Turtle Style forward in future matches and research.
3. **Honest Limitations & Community Call**  
   Our main open weakness is **dealing consistently with passive / static upright opponents** (see [Limitations & Open Discussion](#-limitations--open-discussion)). Ideas, discussions, and PRs are warmly welcomed!

---

## 🧠 System Architecture (`Unified-V9 Splay v3`)

Built strictly on top of the frozen **HoloMotion V2** low-level controller (`obs [1, 1097] -> target_pose [1, 225]` at 50 Hz, 200 Hz MuJoCo physics), `Unified-V9 Splay v3` unifies three specialist heads over a **single shared 32D Spherical Latent Motion Prior ($S^{31}$)** routed by differentiable, blindspot-free 3D physical gates:

<p align="center">
  <img src="assets/figures/turtle_architecture.svg" alt="HoloBoxing-Turtle System Architecture" width="98%"/>
</p>

- **Head 1 (`H1`) — Dynamic Roll-Bracing Figure-8 Splay (`0–30 s`)**: Settles in `1.19 s` to wide forearm bracing (`wsep = 0.708 m`, `elb_z = 0.158 m`, `head_z = 0.266 m`), dynamically shifting under impact to cut high-pressure collision KOs by **`27.3%`** (`11/80 → 8/80`).
- **Head 2 (`H2`) — 100% Frozen 3D Anti-Pin Specialist**: Uses 3D spine-axis projection (`along ∈ [-0.26, +0.40] m`) and deadzone-free complementary ramps to trigger explosive push-up buck-flips or crawl tear-outs when back-mounted (**`89.06%` non-loss / `81.25%` win rate** on held-out `PINS64`).
- **Head 3 (`H3`) — Post-30s Breakout Rise + `v15j` Dual-Piston Straight Jab + Dorsal Hammer**: Grafts a `2.85 Hz` straight piston jab (`±2.8 cm` lateral corridor, **`94.51%`** unified pelvis/torso bullseye ratio) with vacuum-zone target height switching `[0.450, 0.475] m` and a **Real Score-Deficit Counter Gate (`sdiff ≤ -2`)** that wakes up `H3` early only when an opponent genuinely scores on our low posture.
- **Pass-3D Operator-Fused ONNX**: Stateless single-file **`11.11 MB`** (`< 50 MB` limit), zero forbidden operators, **`8.646 ms` full-chain mean latency (`115.66 FPS`)** on idle NVIDIA L40, `output_sanitization = 0`, `max_abs_diff = 5.35e-6`.

---

## 📊 Multi-Iteration Checkpoints & Benchmarks

Six milestone `.onnx` checkpoints are included under [`checkpoints/`](checkpoints/) for full ablation and head-to-head comparison:

<p align="center">
  <img src="assets/figures/evolution_benchmark.svg" alt="Benchmark Evolution" width="98%"/>
</p>

| Version | Checkpoint (`checkpoints/`) | Size | Key Architectural Milestone | Benchmark Highlights |
| :---: | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.82 MiB` | `Sweep-v1-v3`: Emergent low-posture prototype from leg-sweep RL | Validated counter-momentum low defense |
| **v2** | `v2_antipin_agg84.onnx` | `6.65 MiB` | `4A-AntiPin-Agg84`: First low-crawl policy with back-ride reversal | Enabled anti-pin escapes |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `22.97 MiB` | `4A-AntiPin-v8`: Safe `0.6 s` fast-drop + `1.2 s` cutoff + 30s squat hooks | `PINS64: 82.8%`; `7.45 ms` full-chain (L40) |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.02 MiB` | **`Unified-V9 DeepSquat30s`**: Zero-sweep 4-modal 32D shared prior + 3D blindspot-free gates + Pass-3D fusion | `-56%` size; **`7.22 ms`** L40; Official 10-bout **`8W/2D/0L`**; `PINS64: 89.06%` WR |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.02 MiB` | **`Unified-V9 Splay v2-stable`**: Head-down splay + post-30s anti-roll release + `G1` anti-backfall gate + Phase 5F supine recovery | **297-Model Gauntlet**: `54.7% → 67.00%` WR (`199W/25D/73L`) |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.59 MiB`** | **`Unified-V9 Splay v3` (Final)**: Dynamic splay + `v15j` dual-piston straight jab + **real score-deficit gate** + deadzone-free anti-pin + 6-family PPO | **297-Model Gauntlet: `211W/31D/55L` (`71.04%` WR / `81.48%` NL)**; `ko80: 8/80`; `94.51%` bullseye; **`8.65 ms`** L40 |

---

## 🚀 Quick Start & Full Pipeline

### 1. Setup Environment

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws
git clone https://github.com/1835969208/HoloBoxing-Turtle.git
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..

cd HoloBoxing-Turtle
pip install -r requirements.txt
pip install -e .

export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source scripts/env_setup.sh
```

Follow the official [HoloMotion HoloBoxing Guide](https://github.com/HorizonRobotics/HoloMotion/blob/master/holoboxing/README.md) to download the frozen `holomotion-v2` low-level controller and simulation assets.

### 2. Validate & Run a 60s Official Match

```bash
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/demo_v6_vs_v1
```

### 3. End-to-End Training & Export Pipeline

```bash
source scripts/env_setup.sh

# Stage 1: Zero-Sweep 4-Modal Data & Unified 32D Spherical Motion Prior
python scripts/data/harvest_4modal_data.py
python scripts/data/build_and_train_unified_prior.py
python scripts/data/verify_prior_gate3.py

# Stage 2: 3-Head SL/DAgger Warm-Start -> Specialist PPO -> 60s Closed-Loop Polish
python scripts/train/train_phase2_sl_distill.py
python scripts/train/train_phase3_specialist_ppo.py
python scripts/train/train_phase4_e2e_60s.py

# Stage 3: DeepSquat30s (v4) -> Splay v1 -> Splay v2-stable (v5)
python scripts/train/train_phase5a_master_polish.py
python scripts/train/train_phase5d_splay_headdown.py
python scripts/train/train_phase5f_antifall_supine.py

# Stage 4: Splay v3 Final (v6): Dynamic Splay + v15j Dual-Piston Jab + 6-Family PPO
python scripts/train/train_phase6a_h1_dynstab_splay.py
python scripts/train/train_phase6b_h3_v15jab_polish.py
python scripts/train/train_phase6e_master_v3.py

# Stage 5 & 6: Pass-3D Fused ONNX Export & Multi-Gate Evaluation
python scripts/export/export_splay_v3_master_final.py
python scripts/eval/eval_phase6a_splay_gate1.py
python scripts/eval/eval_phase6b_gates23.py
python scripts/eval/run_all_models_gauntlet_v3.py
```

---

## 🔍 Limitations & Open Discussion

> [!WARNING]
> **Known Weakness — Static / Passive Upright Opponents**:  
> When an opponent remains completely stationary or keeps a conservative upright high guard, spending the first 30 seconds in low defense compresses our scoring window to the final 30 seconds, where breaking through static upright stances consistently above the `5 N·s / 20 ms` scoring impulse threshold remains an open challenge.

If you have ideas on **dynamic early-breakout gating**, **angle-cutting straight jab combinations**, or **self-play curricula against passive defenders**, please open a discussion using our [Strategy Idea Issue Template](../../issues/new?template=static_opponent_idea.md)!

---

## 🙏 Acknowledgements, Citation & License

This work is built upon **[HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion)** (HoloBoxing benchmark, frozen whole-body controller, and official evaluation tooling) and the **Unitree G1** humanoid platform. We deeply appreciate the Horizon Robotics team for open-sourcing HoloMotion.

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

Released under the **[MIT License](LICENSE)**.
