# 环境配置与 HoloMotion 对接

[返回主页](../README.md) · [动作数据与先验](DATA_PREPARATION.md) · [模型与校验](../checkpoints/README.md) · [版本与评测](EVOLUTION.md)

训练和 MuJoCo-Warp 并行仿真使用 Linux x86-64 与 NVIDIA GPU。HoloMotion 基座锁定为 [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion/tree/f52dd81) 的 `f52dd81`。

| 组件 | 验证环境 |
| --- | --- |
| 操作系统与 GPU | Ubuntu 22.04 LTS，NVIDIA L40（48 GB）。单卡可运行，建议 ≥24 GB，全库评测和训练可多卡加速 |
| Python 与 PyTorch | Python `3.11.18`（支持 `3.10–3.11`），`torch==2.9.1+cu128`（CUDA 12.8） |
| 仿真 | `mujoco==3.5.0`、`mujoco-warp==3.5.0`、`warp-lang==1.11.0` |
| ONNX | `onnx==1.18.0`、`onnxruntime-gpu==1.22.0` |
| 官方评测镜像 | `horizonrobotics/holomotion:holoboxing-eval-v12-amd64` |

## 克隆并安装

```bash
mkdir -p ~/holoboxing_ws && cd ~/holoboxing_ws
git clone https://github.com/1835969208/HoloBoxing-Turtle.git
git clone https://github.com/HorizonRobotics/HoloMotion.git
cd HoloMotion && git checkout f52dd81 && cd ..

python3.11 -m venv ~/holoboxing_ws/envs/holoboxing
source ~/holoboxing_ws/envs/holoboxing/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

cd HoloBoxing-Turtle
python -m pip install -r requirements.txt
python -m pip install -e .
```

> [!IMPORTANT]
> 按 [HoloMotion 官方教程](https://github.com/HorizonRobotics/HoloMotion/blob/f52dd81/holoboxing/README.zh-CN.md) 准备底层模型 `HoloMotion/models/holomotion-v2` 和物理资产 `HoloMotion/holoboxing/assets`。人体动作重定向可单独配置 Warp 环境。

## 设置路径并运行评测

```bash
export HOLOBOXING_ROOT=~/holoboxing_ws
export HOLOMOTION_ROOT=~/holoboxing_ws/HoloMotion
source scripts/env_setup.sh

docker pull horizonrobotics/holomotion:holoboxing-eval-v12-amd64
```

从仓库根目录运行 v6 对 v1。脚本先检查 v6 ONNX 契约并记录全链路延迟，再执行 60 秒官方对局。

```bash
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/smoke_test
```

> [!TIP]
> 在 `outputs/smoke_test/validate_red.json` 检查格式、体积、张量契约和两项输出修正计数。严格时延判定以官方镜像和评测设置为准。
