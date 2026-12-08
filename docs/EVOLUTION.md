# 版本演进与评测

[返回主页](../README.md) · [模型与校验](../checkpoints/README.md) · [策略架构](STRATEGY.md) · [原始评测 JSON](../benchmarks/)

乌龟流源于扫堂腿与正蹬腿实验。扫堂腿强化学习中，训练策略压低重心准备出腿，部分主动冲撞的站立对手先失衡倒地。后续版本补上防骑背、30 秒起身和失分反击。

![乌龟流六代模型演进路线](../assets/figures/tech_roadmap.svg)

## 297 模型全库对战

使用官方 `holoboxing.evaluation.evaluate_match`，每局最多 60 秒。v5 和 v6 各有 297 场有效对局，Splay v1 的公布汇总含 296 场。胜率为胜场占比，不败率计入平局。Splay v1 是 v4 之后的八字过渡版。

| 版本 | 胜 / 平 / 负 | 胜率 | 不败率 |
| --- | ---: | ---: | ---: |
| Splay v1 | 162 / 46 / 88 | 54.73% | 70.27% |
| v5 · Splay v2-stable | 199 / 25 / 73 | 67.00% | 75.42% |
| **v6 · Splay v3** | **211 / 31 / 55** | **71.04%** | **81.48%** |

![胜率、不败率、负场数、ONNX 体积与 v6 门禁](../assets/figures/evolution_benchmark.svg)

v6 相比 v5 净增 12 胜、少负 18 场（`−24.7%`）。相同口径的家族结果见 [v5 全库汇总](../benchmarks/gauntlet_297_v5_splay_v2_summary.json) 和 [v6 全库汇总](../benchmarks/gauntlet_297_v6_splay_v3_summary.json)。

| 对手组 | 局数 | v5（胜 / 平 / 负） | v6（胜 / 平 / 负） |
| --- | ---: | ---: | ---: |
| 轻量组（`< 15 MB`） | 144 | 102 / 12 / 30 | 104 / 14 / 26 |
| 重量组（`≥ 15 MB`） | 153 | 97 / 13 / 43 | 107 / 17 / 29 |
| 高频拳手 `fast-punch-v1` | 61 | 35 / 6 / 20 | 38 / 6 / 17 |
| 同源 `unified-v9` | 29 | 26 / 1 / 2 | **28 / 1 / 0** |
| `v7-candidates` | 12 | 6 / 1 / 5 | 10 / 0 / 2 |
| `normal64-zeroloss-v10` / `v92` | 10 | 3 / 2 / 5 | 9 / 0 / 1 |

## 验收门禁与运行时

| 项目 | 结果 | 数据 |
| --- | --- | --- |
| Gate 1 · 动态八字 | `1.19 s` 落位。腕距 `0.708 m`、肘高 `0.158 m`、头高 `0.266 m`。被 KO `11/80 → 8/80` | [Gate 1](../benchmarks/v6_splay_v3_gate1.json) |
| Gate 2 · 直拳 | 站立拳手组横向走廊 `0.1870 → 0.1284 m`（`−31.3%`），靶心率 `94.51%`（混合组 `85.85%`） | [Gate 2 / 3](../benchmarks/v6_splay_v3_gate23.json) |
| Gate 3 · 压背 | 未见 `PINS64` 不败率 `89.06%`，反杀胜率 `81.25%` | [Gate 2 / 3](../benchmarks/v6_splay_v3_gate23.json) |
| v6 ONNX | `11.11 MB`，输出修正 `0`，ORT 最大绝对误差 `5.35e-6` | [运行时校验](../benchmarks/v6_splay_v3_validate.json) · [误差记录](../benchmarks/v6_splay_v3_gate23.json) |
| v6 L40 全链路 | `8.646 ms`（`115.66 FPS`），含高层策略和底层控制器，排除输出修正及物理步进 | [运行时校验](../benchmarks/v6_splay_v3_validate.json) |

> [!NOTE]
> 评测项目的样本和口径各异。v4 的 [官方 10 场评测](../benchmarks/v4_deepsquat30s_official10.json) 为 `8W/2D/0L`，全库胜率使用上表的独立场次。

## 比赛复盘

面对全程静止或高架保守选手，前 30 秒低趴将主动得分窗口压缩至后 30 秒。准时起身后，逼近和稳定产生 `≥ 5 N·s / 20 ms` 合法冲量仍是难点。297 模型库涵盖多代拳手、爬行、扫腿和防压背策略，线上仍可能出现未见站姿与节奏。

欢迎通过 [静态对手议题模板](https://github.com/1835969208/HoloBoxing-Turtle/issues/new?template=static_opponent_idea.md) 或 PR 交流提前起身、移动切角和专项自博弈。扫堂腿与正蹬腿仍是待攻克的模拟比赛技能。规则中脚击本身不单计 1 分，将对手放倒并保持 3 秒可获得 `+1000` KO 分。
