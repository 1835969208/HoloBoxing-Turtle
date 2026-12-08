# ⚙️ 依赖环境与 HoloMotion 对接指南 (Environment Setup)

本项目高层训练与 MuJoCo-Warp 并行仿真需在 **Linux x86-64 + NVIDIA GPU** 环境下运行，并依赖官方 [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion) 仓库与评测镜像。

---

## 1. 实测验证的软硬件环境

| 组件 | 我们训练与验收实测版本 | 说明 |
| :--- | :--- | :--- |
| **操作系统** | Ubuntu 22.04 LTS (Linux x86-64) | macOS 仅适用于代码阅读、文档分析与轻量化评测查看 |
| **GPU 硬件** | NVIDIA L40 (48 GB) × 1~8（单卡可跑，8 卡用于全库评测与 Phase 5F/6 加速） | 推荐单卡显存 ≥ 24 GB |
| **Python** | `3.11.18` | 推荐 `3.10` 或 `3.11` |
| **PyTorch & CUDA** | `torch==2.9.1+cu128`（CUDA 12.8 Runtime） | 请按本机驱动匹配对应 PyTorch CUDA wheel |
| **物理仿真引擎** | `mujoco==3.5.0`, `mujoco-warp==3.5.0`, `warp-lang==1.11.0` | 注意：人体动作重定向工具链可能需要独立的 Warp 版本，请遵循 HoloMotion 官方分环境指引 |
| **ONNX 推理与导出** | `onnx==1.18.0`, `onnxruntime-gpu==1.22.0` | 用于 Pass-3D 导出及 CUDA-EP 精度/延迟校验 |
| **HoloMotion 基座** | [`HorizonRobotics/HoloMotion`](https://github.com/HorizonRobotics/HoloMotion) @ `f52dd81` | 提供底层冻结控制器 `HoloMotion V2`、仿真环境与官方裁判评测工具 |
| **官方评测 Docker** | `horizonrobotics/holomotion:holoboxing-eval-v12-amd64` | 用于严格合规校验（format / size / contract / latency）与官方 60s 对战 |

---

## 2. 一步步安装配置

### Step 1: 克隆主仓库与官方 HoloMotion

建议采用如下整洁的工作区布局：

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws

# 1. 克隆本仓库
git clone https://github.com/1835969208/HoloBoxing-Turtle.git

# 2. 克隆官方 HoloMotion 并切到验证过的基线提交
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..
```

> 请按照 [HoloMotion HoloBoxing 官方中文教程](https://github.com/HorizonRobotics/HoloMotion/blob/master/holoboxing/README.zh-CN.md) 完成官方底层模型（`HoloMotion/models/holomotion-v2`）和仿真资产（`HoloMotion/holoboxing/assets`）的下载与放置。

### Step 2: 创建 Python 虚拟环境并安装依赖

```bash
python3.11 -m venv ~/holoboxing_ws/envs/holoboxing
source ~/holoboxing_ws/envs/holoboxing/bin/activate

# 先安装匹配 CUDA 的 PyTorch
pip install --upgrade pip
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# 安装本项目依赖与可编辑包
cd ~/holoboxing_ws/HoloBoxing-Turtle
pip install -r requirements.txt
pip install -e .
```

### Step 3: 配置路径环境变量（零硬编码）

所有脚本均通过环境变量解析工作目录，不再依赖任何机器专属绝对路径：

```bash
export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source ~/holoboxing_ws/HoloBoxing-Turtle/scripts/env_setup.sh
```

### Step 4: 拉取官方评测 Docker 镜像（用于合规验证与标准对战）

```bash
docker pull horizonrobotics/holomotion:holoboxing-eval-v12-amd64
```

---

## 3. 快速验证环境是否就绪

使用仓库自带的终版冠军 ONNX 进行单模型合规校验与 60s 实战对战：

```bash
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/smoke_test
```

若 `validate` 输出 `format_check: PASS`、`size_check: PASS`、`contract_check: PASS`、`output_sanitization: 0`，即代表环境完全就绪！
