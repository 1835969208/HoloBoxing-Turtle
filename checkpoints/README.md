# 六代 ONNX 模型

[返回主页](../README.md) · [版本与评测](../docs/EVOLUTION.md) · [环境配置](../docs/ENVIRONMENT.md) · [SHA-256 清单](SHA256SUMS.txt)

![乌龟流模型演进路线](../assets/figures/tech_roadmap.svg)

所有模型采用 HoloBoxing 无状态单文件接口，输入 `obs: float32[1, 1097]`，输出 `target_pose: float32[1, 225]`。高层以 `50 Hz` 向官方冻结的 HoloMotion V2 控制器发送目标。模型大小均低于 `50 MB` 上限。

| 版本 | 文件 | 大小 | 变化与评测 |
| --- | --- | ---: | --- |
| v1 | [v1_sweep_prototype.onnx](v1_sweep_prototype.onnx) | 3.82 MiB | 扫堂腿 RL 涌现低姿抗撞 |
| v2 | [v2_antipin_agg84.onnx](v2_antipin_agg84.onnx) | 6.65 MiB | 低趴爬行与初代防骑背 |
| v3 | [v3_antipin_v8_fastdrop.onnx](v3_antipin_v8_fastdrop.onnx) | 22.97 MiB | `0.6 s` 稳趴，30 秒深蹲起身。PINS64 `82.8%`，L40 `7.45 ms` |
| v4 | [v4_unified_v9_deepsquat30s.onnx](v4_unified_v9_deepsquat30s.onnx) | 10.02 MiB | 32D 球面先验与 Pass-3D 融合。官方 10 场 `8W/2D/0L`，L40 `7.22 ms` |
| v5 | [v5_unified_v9_splay_v2_stable.onnx](v5_unified_v9_splay_v2_stable.onnx) | 10.02 MiB | 八字低头、防后仰与仰卧恢复。全库胜率 `67.00%` |
| **v6** | [v6_unified_v9_splay_v3_champ.onnx](v6_unified_v9_splay_v3_champ.onnx) | **10.59 MiB** | 动态八字、双活塞直拳、失分触发。全库胜率 **`71.04%`**、不败率 **`81.48%`** |

> [!TIP]
> v6 适合快速体验。模型为 `11,106,870 bytes`（`11.11 MB`），L40 全链路 `8.646 ms`（`115.66 FPS`）。

## 校验与快速对局

从仓库根目录校验六代模型。

```bash
(cd checkpoints && shasum -a 256 -c SHA256SUMS.txt)
```

准备官方控制器与仿真资产后，从仓库根目录运行。

```bash
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/v6_vs_v1
```
