# 动作数据与 32D 球面先验

[返回主页](../README.md) · [环境配置](ENVIRONMENT.md) · [策略架构](STRATEGY.md) · [版本与评测](EVOLUTION.md)

## 准备基础资产

按 [HoloMotion 官方教程](https://github.com/HorizonRobotics/HoloMotion/blob/f52dd81/holoboxing/README.zh-CN.md) 准备官方冻结控制器 `HoloMotion/models/holomotion-v2`、Unitree G1 仿真资产 `HoloMotion/holoboxing/assets` 和用于采集对抗轨迹的基线模型。早期监督初始化使用 InterHuman 配对动作及独立 SMPL 重定向环境，RoboStriker 提供机器人动作参考。

> [!IMPORTANT]
> 请从原发布方获取并按许可使用第三方数据、人体模型和官方权重。仓库提供项目自身的策略模型和流程代码。

## 采集与训练

Unified-V9 通过仿真回放采集与物理过滤保留 325 条零扫腿切片。训练、验证和测试集按动作家族隔离。

| 模态 | 切片 | 对应专家与用途 |
| --- | ---: | --- |
| `low_plank_crawl` | 99 | H1，低趴支撑与抗撞 |
| `antipin_dual_escape` | 66 | H2，顶翻与爬行脱困 |
| `prone_to_deepsquat` | 50 | H3，低趴到深蹲过渡 |
| `v10n_deepsquat_punch` | 110 | H3，深蹲出拳 |

配置 [仿真环境](ENVIRONMENT.md) 后，按 [采集脚本](../scripts/data/harvest_4modal_data.py) 顶部的路径准备工作区里的源策略、骑背样本和参考动作。训练脚本沿用历史工作区布局，要求 `HOLOBOXING_ROOT/HoloMotion` 为官方仓库，训练用的 HoloBoxing 资产位于 `HoloMotion/thirdparties/HoloMotion_assets/holoboxing`，底层权重位于 `HoloMotion/models/holomotion-v2`。准备完成后，从仓库根目录执行。

```bash
source scripts/env_setup.sh
python scripts/data/harvest_4modal_data.py --mode low_crawl &&
python scripts/data/harvest_4modal_data.py --mode antipin &&
python scripts/data/harvest_4modal_data.py --mode standup &&
python scripts/data/harvest_4modal_data.py --mode v10n_punch &&
python scripts/data/build_and_train_unified_prior.py &&
python scripts/data/verify_prior_gate3.py
```

## 三项验证基准

| 门禁 | 方法 | 实测 |
| --- | --- | --- |
| 重建精度 | 10,190 个未见滑动窗口 | 位置误差 `1.724 cm`，旋转误差 `2.891°` |
| 球面覆盖 | 在 $S^{31}$ 均匀采样 50,000 次 | 低趴 `< 0.42 m` 占 `53.56%`，深蹲 `0.42–0.60 m` 占 `27.71%`，站立 `> 0.60 m` 占 `18.74%`。快拳 `> 2.5 m/s` 占 `94.08%`，速度 p95 为 `10.07 m/s` |
| 物理闭环 | 经 32D 解码器在 MuJoCo 闭环跟踪 | 稳态深蹲高度 `0.504 m`，闭环中目标位置平均重建误差 `3.19 cm` |

> [!TIP]
> [早期探索脚本](../scripts/early_exploration/)包含扫堂腿数据采集与训练（`build_sweep_dataset.py`、`train_sweep_rl.py`）和初代防骑背流程（`build_antipin_dataset.py`、`train_antipin_v2.py`）。
