# 任务2新增版本：DeepSeek 学生 + MoT 动作 expert

实现版本 `1.0.0-mot`，验证日期 **2026-10-27**。模型、配置、联合蒸馏训练、推理、checkpoint 与所有测试代码都在 [model.py](model.py)，运行仅依赖标准库和 PyTorch。此文件自包含，不导入原版本。

原 [../model.py](../model.py) 的最终 VLM hidden → memory → 独立 cross-attention DiT 版本保留。本目录新增逐层连接的 **Mixture of Transformers（MoT）**。MoT 表示视觉语言/动作两套 Transformer 权重通过注意力连接；DeepSeek 主干内部的 routed MoE FFN 是另一层面的专家机制。

## 逐层结构与设计依据

300B 配置保留原学生的 40 层、width 5120、20 encoder + 20 decoder、224 个 routed experts（top-6）、专家 FFN 2048，以及 CED/CSA2/mHC/Engram/ViT 的参考实现；来源和已有简化见 [原版本说明](../README.md) 与 [固定上游记录](../references/sources.json)。

每个 VLM 层对应一个动作 expert，共 **40 对**，tiny 为 **8 对**。动作用 width 1024、FFN 4096 的轻量流；其注意力 heads=64、head_dim=512、RoPE_dim=64 与对应 VLM 层一致。动作 Q 低秩为 256，分组输出低秩为 128，作为显式学生配置降低动作流的参数/计算量；不是官方给定或实验证明最优的数值。tiny 的动作宽度为 32，与 VLM 的 64 区分。

每一层的执行是：

```text
归一化后的前缀 h_l ── VLM 原生 KV 投影 ── KV_prefix_l
       │                                      │
       └─ 原生稀疏注意力 + MoE/mHC ── h_(l+1)  │
                                              ▼
状态/带噪动作 a_l ── 自己的 Q/KV ── 联合注意力(prefix + suffix)
                                      │
                               动作输出投影 + dense FFN ── a_(l+1)
```

- 使用 VLM **对应层、注意力更新前**的原生 KV，不使用最终层 hidden 作为动作条件 memory。
- 动作 Q 对 `concat(KV_prefix_l, KV_state/actions_l)` 只做 **一次 softmax**（含该层 attention sink）；没有独立的 cross-attention 子层。
- DeepSeek 参考使用共享 latent K=V；动作流沿用相同 KV/head/RoPE 几何和输出 inverse RoPE。因此无需额外前缀 KV 连接层，新增前缀适配参数为 **0**。动作 expert 自身的 Q/KV/输出/FFN 参数计入动作组。
- 前缀查询保留原生 CSA2 的局部/压缩全局稀疏规则，只读取前缀；动作查询读取有效的未压缩前缀及状态/动作。这是 **具有不同查询可见性规则的 MoT 适配**，没有把 DeepSeek 的前缀稀疏注意力替换成 dense，也没有声称动作流实现了 CSA2 索引检索。
- 状态 token 读取前缀和状态；50 个动作 token 读取前缀、状态和全部动作。前缀不能读取状态、动作或时间。时间通过动作 expert 的 AdaLN 调制进入。
- 训练的 `VLA.forward` 按层交替执行两条流；`VLA.prefill`/`ActionMoT` 是同一计算的缓存路径。两套权重独立，依 token 类型固定路由，连接在注意力层。

这一设计借鉴 [π₀ 论文附录 B 的逐层 action expert 机制](https://www.physicalintelligence.company/download/pi0.pdf)，并适配现有 DeepSeek 学生。它是本任务新增的架构设计，不是 DeepSeek 官方机器人模型或 π₀ 的完整复现。

## 参数与预算

参数以 meta 实例全部注册的 `nn.Parameter.numel()` 统计，包含视觉、embedding/LM head、Engram、VLM、动作流，无占位参数。

| 配置 | 实际参数量 | VLM / 动作层数 | VLM / 动作宽度 | 验证范围 |
|---|---:|---:|---:|---|
| tiny | 699,968 | 8 / 8 | 64 / 32 | tiny 数值验证 |
| tiny_teacher | 2,083,216 | 8 / 8 | 96 / 48 | tiny 数值验证 |
| student30b | 30,658,843,280 | 40 / 40 | 5120 / 1024 | 仅 meta 构建与计数 |
| student300b | 300,002,407,056 | 40 / 40 | 5120 / 1024 | 仅 meta 构建与计数 |

300B 配置精确总数 **300,002,407,056（300.002407B）**，动作 MoT 为 **1,334,304,288（1.334304B）**。从原版本的 12 层 DiT 改成 40 层动作 expert 后，动作参数增加；为保留约 300B 总预算，沿用原有有效 Engram 容量校准方法，将每个 hash 的 bucket 数调整为 **668673**，未减少主干专家数或增加无用参数。分组和完整配置见 [parameter_report.json](parameter_report.json)。`student30b` 沿用容量档位名，实际为 30.658843B。

## 联合训练

学生视觉、VLM、动作 expert 与训练用 hidden adapter 置于同一个 AdamW，计算一次总损失、一次 `loss.backward()` 和一次 `optimizer.step()`。教师冻结，在 `no_grad()` 下生成文本 logits/hidden 目标。

```text
L = L_flow + 0.5*L_KD_KL + 0.1*L_hidden + 0.1*L_text_CE + 0.01*L_indexer
x_t = t*noise + (1-t)*actions
velocity_target = noise-actions
```

动作 flow loss 通过各层共享前缀 KV 回传至学生 VLM/视觉；KL/hidden/CE 蒸馏不直接训练动作 expert。原教师无机器人动作头，动作 supervision 来自轨迹 flow target。每次训练首步都独立审计 flow 与 KD 的梯度依赖，记录在训练 JSON；flow 对所有 8 个 tiny 层的原生 KV 投影均有非零梯度。

测试用固定 dummy batch、噪声和时间观察训练链路。测试教师为随机 tiny_teacher 或它保存后的 checkpoint，不代表真实蒸馏效果。非 tiny 的教师 checkpoint 需要本文件约定的参考格式；没有实现官方权重转换。

## 十步推理与输入范围

推理缓存每层 VLM 原生前缀 KV 一次，执行 **10 步 Euler**，每一步遍历全部动作 expert，输出 `[B,50,32]`。batch 为张量第一维。正式输入为 3–16 视角、100–200 文本 token，支持 padding mask。546px 每视角 184 个 token，总前缀 652–3144；84px tiny 每视角 8 个 token。

tiny 的 hook 实测为：**1 次视觉前缀计算、8 次原生 KV 投影、10 次速度预测、80 次动作层计算**。大配置的对应层数为 40，但没有做大配置数值推理。缓存仅含图像/文本；状态 token 在每个去噪步重新计算。

## 实测结果

环境：Windows / PyTorch 2.10.0+cu128 / RTX 3080 Ti Laptop。所有数值测试用 tiny 宽度和 dummy 输入。

- **57 组**：视角 3–16、文本 100/200、batch 1/2，另含 150 token，均实际 10 步。
- **4 组 546px**：覆盖 3/16 视角、100/200 token、batch 1/2 的边界组合，最大前缀 3144，均实际 10 步。
- 单一完整前缀/动作联合注意力矩阵的独立 SDPA oracle，与动作流实现的最大误差 **1.1921e-07**；原生前缀查询块也与 oracle 一致。
- 缓存/逐层联合路径的速度误差 **0**，完整十步轨迹误差 **0**；batch/single 最大误差 **4.7684e-7**。
- 分别扰动全部 8 层缓存都改变动作输出；改变状态/动作/时间不改变 VLM hidden。另检查 padding、前缀因果性、mHC Sinkhorn、稀疏/稠密 oracle。
- 自动测试联合训练 5 次更新：总 loss **3.451066 → 3.353106**；独立最大视角 5 次更新：**3.304334 → 3.212700**。
- 546px、B=2、16 视角、200 token 联合训练 2 次更新：**3.368264 → 3.337530**。这里的 2/5 是优化器更新次数，推理去噪仍为 10 步。
- checkpoint 参数/缓冲区逐值相同，恢复后十步输出一致；CPU FP32 与 CUDA BF16 独立推理均通过。BF16 使用 546px 最大输入。


## 复现命令

在本目录运行（当前机器带 torch 的解释器为 `C:/app/miniforge/python.exe`）：

```powershell
python model.py describe --output parameter_report.json
python model.py test --device cuda --output test_results.json
python model.py train --device cuda --views 16 --text-length 200 --batch-size 2 --steps 5 --checkpoint artifacts/student.pt --output train_results.json
python model.py train --device cuda --views 16 --text-length 200 --batch-size 2 --image-size 546 --steps 2 --checkpoint artifacts/student_fullres.pt --output train_fullres_results.json
python model.py infer --device cpu --checkpoint artifacts/test_student.pt --views 16 --text-length 200 --batch-size 2 --num-steps 10 --output inference_results_cpu.json
python model.py infer --device cuda --dtype bfloat16 --checkpoint artifacts/student_fullres.pt --views 16 --text-length 200 --batch-size 2 --num-steps 10 --output inference_results_bf16.json
```
