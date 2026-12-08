# 🤖 预训练策略模型清单 (Pretrained ONNX Checkpoints)

本目录收录了“乌龟流”策略演进过程中的 **6 个关键里程碑自包含 ONNX 模型**。所有模型均严格满足 H-Bot / HoloBoxing 官方高层策略接口契约：

- **输入**：`obs` (`float32`, shape `[1, 1097]`)
- **输出**：`target_pose` (`float32`, shape `[1, 225]`)
- **控制频率**：50 Hz（底层由官方冻结的 `HoloMotion V2` 转换为 Unitree G1 29-DOF 关节指令）
- **自包含无状态**：无需外部权重文件、无禁用 ONNX 算子、文件体积均远低于 `50 MB` 竞赛红线。

---

## 模型版本总表

| 版本 | 文件名 | 大小 | 架构与核心升级 | 核心评测表现 |
| :--- | :--- | :---: | :--- | :--- |
| **v1** | `v1_sweep_prototype.onnx` | `3.82 MiB` | `Sweep-v1-v3` · 扫堂腿实验意外涌现的低姿抗撞雏形 | 验证低重心“以静制动”路线 |
| **v2** | `v2_antipin_agg84.onnx` | `6.65 MiB` | `4A-AntiPin-Agg84` · 加入防骑背反杀的低趴爬行版 | 具备初步抗压背能力 |
| **v3** | `v3_antipin_v8_fastdrop.onnx` | `22.97 MiB` | `4A-AntiPin-v8` · 防坐地 `0.6s` 极速稳趴 + 30s 深蹲紧肘摆拳 | `PINS64: 82.8%`；L40 全链路 `7.45 ms` |
| **v4** | `v4_unified_v9_deepsquat30s.onnx` | `10.02 MiB` | **`Unified-V9 DeepSquat30s`** · 零扫腿四模态 32D 球面先验 + 3-Head 共享主干 + 3D 无盲区门控 + Pass-3D 融合 | 官方 10 场 **`8W/2D/0L`**；`PINS64` 胜率 `89.06%`；L40 **`7.22 ms` (138.4 FPS)** |
| **v5** | `v5_unified_v9_splay_v2_stable.onnx` | `10.02 MiB` | **`Unified-V9 Splay v2-stable`** · 低头八字趴地 + 解除后 30s 侧翻劫持 + `G1` 防后仰门控 + Phase 5F 仰卧救回 | **297 模型全库：`199W/25D/73L` (`67.00%` WR)** |
| **v6 🏆** | **`v6_unified_v9_splay_v3_champ.onnx`** | **`10.59 MiB`** | **`Unified-V9 Splay v3`（推荐终版）** · 动态抗撞八字 + `v15j` 高频双活塞直拳 + 真实失分触发门控 + 无死区互补防压背 | **297 模型全库：`211W/31D/55L` (`71.04%` WR / `81.48%` NL)**；`ko80: 8/80`；直拳靶心率 `94.51%`；L40 **`8.65 ms` (115.7 FPS)** |

---

## 完整性校验 (SHA-256)

可运行以下命令校验所有模型文件完整性：

```bash
cd checkpoints
shasum -a 256 -c SHA256SUMS.txt
```

## 快速实战对比（新旧版本内战）

```bash
# 让 v6 终版冠军（红方）对战 v1 起源原型（蓝方）
bash scripts/eval/run_quick_match.sh \
  checkpoints/v6_unified_v9_splay_v3_champ.onnx \
  checkpoints/v1_sweep_prototype.onnx \
  outputs/v6_vs_v1
```
