---
name: 🐢 静态/低攻对手破僵思路讨论 (Static Opponent Strategy Idea)
about: 分享你针对静态或高站姿保守型对手的破僵/稳定打击方案，共同迭代乌龟流！
title: "[Strategy Idea] "
labels: enhancement, discussion
---

### 问题背景 / Context
当前 `Unified-V9-Splay-v3` 在面对主动进攻、冲撞或压背对手时表现强劲，但在面对**全程静止站立或极低侵略性的保守型对手**时，30s 起身后的稳定持续打击效率仍有提升空间。

### 你的思路 / Proposed Idea
<!-- 描述你的奖励设计、门控条件、动作先验或出拳组合器思路 -->

### 预期改动模块 / Target Module
- [ ] `gate_geometry.py`（门控条件 / 提前破僵策略）
- [ ] `v3_piston_jab_policy.py`（直拳/连击频率与轨迹）
- [ ] `train_phase6b_h3_v15jab_polish.py`（进攻头 RL 奖励）
- [ ] 其他：

### 预期效果或实验结果 / Expected Impact or Results
<!-- 如有本地仿真战绩或回放观察，欢迎附在这里 -->
