# Omni100T — 2030 workload 参考模型

`model.py` 是一个 99.46T 参数参考架构的单文件 PyTorch 定义，用于 workload 建模，不用于训练。
它在 meta 设备上实例化完整配置（不分配内存），逐算子记录 FLOPs 和各类字节量。

依赖：PyTorch（CPU 即可），不依赖 `transformers`。


## 架构要点

| 模块 | 设计 | 关键数字 |
| --- | --- | --- |
| 主干 | 96 层，d 16384，128 头 × 128 | 词表 524,288 |
| 注意力 | 每 4 层 1 层全局（MLA latent KV），其余 SWA 窗口 4096；层间两两共享 KV；>256K 走块压缩 + 稀疏选块 | 全局 KV 13.3 KB/token |
| MoE | 1024 专家 + 1 共享，阈值路由动态 top-k | k ∈ [8, 24]，均值 16 |
| 条件记忆 | 每 8 层：n-gram 哈希表（池化内存）+ fast weight（精确 delta rule） | 表 31.5T；状态 192 MiB/序列 |
| 深度 | 16 前导 + 64 循环 core + 16 尾部，逐 token halting | 1–4 次，记账期望 2 次 |
| 残差 | 4-stream mHC 式门控残差 | 残差激活 ×4 |
| 输出 | LM head + MTP×2 + block-diffusion drafter | 草稿块 4–20 token |
| 精度 | MXFP4 权重，FP8 激活 / KV / 记忆表，FP32 fast-weight 状态 | 4.25 bit/权重 |

参数共 99.46T：路由专家 67.83T（68%）、记忆表 31.46T（32%）、其余 0.17T。
每 token 激活约 1.2T（单次 core），按期望 2 次循环约 2.0T。

## 主要可调参数（`Omni100TConfig`）

| 参数 | 默认 | 影响 |
| --- | --- | --- |
| `k_avg` | 16 | meta 上 MoE 每 token 激活专家数 |
| `expected_loops` | 2.0 | meta 上 core 的期望循环次数（显式传 `n_loops` 时不生效） |
| `weight_bits` / `act_bits` / `kv_bits` / `mem_bits` / `state_bits` | 4.25 / 8 / 8 / 8 / 32 | 字节量换算精度 |
| `swa_window` / `swa_spec_margin` | 4096 / 32 | SWA 窗口；为回滚多留的行数 |
| `dense_ctx_limit` / `select_blocks` | 262144 / 1024 | 长上下文切换点；每 query 选取的原始块数 |
| `fw_dim` / `fw_chunk` | 2048 / 64 | fast-weight 状态尺寸；状态提交周期 |

## 记录字段

每条记录包含：`flops`，以及 `weight_bytes` / `act_bytes` / `kv_read` / `kv_write` / `state_bytes`（这几项汇总为 `hbm_bytes`）、`pool_read` / `pool_write`（池化内存）、`a2a_bytes`（MoE all-to-all）。
`mult` 字段是期望值缩放的倍率：第 2 次及以后的 core 循环记录为 `expected_loops − 1`，其余记录为 1。

