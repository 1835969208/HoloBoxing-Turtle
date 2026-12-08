# 乌龟流策略与架构

[返回主页](../README.md) · [版本与评测](EVOLUTION.md) · [动作数据与先验](DATA_PREPARATION.md) · [环境配置](ENVIRONMENT.md)

乌龟流利用低姿支撑诱使冲撞的高重心对手失衡。比赛为 60 秒单回合，场地 5 m × 5 m。骨盆或躯干连续 3 秒低于 `0.30 m` 判 KO，计 `+1000` 分。八字低趴时质心约为 `0.36–0.41 m`，站立对攻约为 `0.75–0.80 m`。

![乌龟流系统架构](../assets/figures/turtle_architecture.svg)

Unitree G1（29-DOF）的高层策略以 `50 Hz` 向冻结的 HoloMotion V2 控制器发送目标位姿，MuJoCo 以 `200 Hz` 仿真。三个专家头共享一个冻结的动作解码器。各头输出 32 维潜变量 $z \in \mathbb{R}^{32}$，约束 $\lVert z \rVert_2=1$，先归一化到球面 $S^{31}$，再由共享解码器逐头解码。3D 门控在 225 维位姿空间混合各分支，并对融合结果做旋转正交化。

## 三个专家头

| 专家头 | 职责 | v6 验证结果 |
| --- | --- | --- |
| **H1 动态八字** | 前 30 秒低头稳趴，受撞时横向微调。静稳速度 `0.087 m/s`，受压时 `0.209 m/s` | `1.19 s` 落位。腕距 `0.708 m`，肘高 `0.158 m`，头高 `0.266 m`。高压冲撞被 KO 从 `11/80` 降至 `8/80` |
| **H2 防骑背** | 压背时顶翻或爬行脱困。Phase 5A 接入专家头后冻结权重 | `PINS64` 不败率 `89.06%`，反杀胜率 `81.25%` |
| **H3 起身与直拳** | 30 秒后起身破僵，按对手高度选择双活塞直拳或低位背锤 | 站立拳手组横向走廊 `0.1870 → 0.1284 m`，靶心命中率 `94.51%` |

H1 使用 `h1_b65` 的 `65/35` 权重融合引入 `p5f_5` 的起身能力，缓解长期静卧后的膝关节死点。训练入口见 [H1 动态抗撞](../scripts/train/train_phase6a_h1_dynstab_splay.py) 和 [专家 PPO](../scripts/train/train_phase3_specialist_ppo.py)。

H3 在 `opp_z ≥ 0.475 m` 使用站立 `2.85 Hz`（压低 `2.45 Hz`）的五帧双活塞直拳，中线走廊 `±2.8 cm`，`dyaw_scale = 0.24`，`piston_yaw_couple = 0.40`。在 `opp_z ≤ 0.450 m` 切入低位背锤。使用 `opp_z_true = clamp(clamp(ego_h, 0.34, 1.2) + opp_dz, 0, 1.2)` 修正起身时的高度估计，切换带保留在 `[0.450, 0.475] m`。当 `t ∈ [29.7, 32.7] s` 且 `dxy > 1.45 m`，将 `H3_raw` 的距离输入限幅至 `0.90 m`，保护远距起身。实现见 [双活塞组合器](../src/turtle_boxing/v3_piston_jab_policy.py) 和 [H3 精调](../scripts/train/train_phase6b_h3_v15jab_polish.py)。

## 3D 门控

![60 秒战术状态机](../assets/figures/tactical_state_machine.svg)

门控用连续的 `ramp(x, lo, hi)` 过渡，详见 [门控几何实现](../src/turtle_boxing/gate_geometry.py)。

| 门控 | 核心条件或公式 |
| --- | --- |
| 3D 压背 `g_pin` | 将对手投影到我方躯干主轴。约束 `along ∈ [-0.26, +0.40] m`、`dz > 0.025 m` |
| 压背脱困 | `g_pin_esc = ramp(g_pin, 0.08, 0.22)` 与 `g_not_pin = ramp(0.22 - g_pin, 0, 0.14)` 互补 |
| 侧翻急救 | `g_emg_eff = g_emg * (1 - g_brk)`，30 秒后交给 H3 恢复 |
| 防后仰交接（`g_sq` / `G1`） | `ramp(up_z, 0.58, 0.72) * ramp(h_pelv, 0.14, 0.28) * ramp(0.34 - fwd_z, 0, 0.16)` |
| 前 30 秒失分反击 | `g_counter_pre30 = has_t * ramp(56.0 - t_rem, 0, 0.5) * ramp(-1.5 - sdiff, 0, 0.5)`，在开局约 4 秒后、`sdiff ≤ -2` 时激活 H3 |

## ONNX 接口与 Pass-3D 导出

| 张量 | 形状 | 内容 |
| --- | --- | --- |
| `obs` | `float32[1, 1097]` | 自身 10 帧历史（1080）+ 对手 5 关键点（15）+ 剩余时间（1）+ 分差（1） |
| `target_pose` | `float32[1, 225]` | 未来 `20/40/60/80/100 ms` × 骨盆、双腕、双踝 × 9D 位姿 |

单文件内包含归一化、门控、共享解码器和旋转正交化，上限为 `50 MB`（严格小于）。Pass-3D 导出避开 `Atan`、`Einsum`、`ScatterND`、`Loop`、`If`。v4 导出为 `700` 个节点（`404` 个非常量节点），CUDA-EP 对 PyTorch 的最大绝对误差为 `4.12e-6`，L40 平均 `7.224 ms`（`138.4 FPS`）。

> [!NOTE]
> v6 为 `11,106,870 bytes`，输出修正为 `0`，ORT 最大绝对误差 `5.35e-6`。空闲 L40 上含底层控制的全链路均值为 `8.646 ms`（`115.66 FPS`）。该计时排除输出修正和物理步进。见 [导出脚本](../scripts/export/export_splay_v3_master_final.py) 与 [校验 JSON](../benchmarks/v6_splay_v3_validate.json)。
