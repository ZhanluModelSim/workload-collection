# Omni20T v2 — 模型架构与算法说明

**PyTorch 参考实现：** [`model.py`](model.py)  
**用途：** 面向约 20T 参数的多模态自回归模型的**工作负载（Workload）建模参考实现**，不是预训练权重检查点，也不是经过优化的分布式实现。

## 1. v2 版本的主要变化

1. **每个 Token 在每个 MoE 层恰好激活 20 个专家：** Router 选出 19 个路由专家（`k_min=k_max=k_avg=19`），再加上 **1 个始终启用的共享专家**（`n_shared_experts=1`）。这取代了上一版可变的 Routed Top-15～23 配置。每次执行 MoE 时都会选用这 20 个专家；路由专家内部的 Channel Gating 是**独立机制**。
2. **128 个物理层划分为 24 层 Prelude + 80 层 Core + 24 层 Coda。** 中间 **80 层 Core 总共执行两遍**；默认配置不使用基于数据的提前退出（`max_loops=2`、`expected_loops=2.0`、`fixed_core_loops=True`）。第一遍执行全部 MoE 子层，第二遍仅重复 **80 层 Core 中的 20 个 MoE 子层**（`repeat_core_moe_ratio=0.25`）。80 个 Attention 子层在两遍中均执行。第二遍不向 KV Cache 追加新条目，也不更新 Engram/Fast-Weight 记忆。

这些配置保持此前约 20T 的模型规模，以及 Global:SWA=1:7 的混合注意力比例。**Attention 等效执行深度为 24 + 80 × 2 + 24 = 208 层**；MoE 子层的**累计执行次数为 126 + 20 = 146 次层级执行**，因为前两个物理层使用 Dense FFN。

## 2. 主要超参数

| 类别 | 参数 | 数值 |
|---|---|---:|
| 总规模 | 包含 Engram 的总参数量 | **约 20.01T** |
| 静态记忆 | Engram 表参数量 | **4.9283T（约 24.6%）** |
| 路由容量 | Routed MoE 参数量 | **15.017T** |
| 主干网络 | `d_model` | **8192** |
| 主干网络 | `n_layers` | **128** |
| 主干网络 | `core_start`、`core_end`（零起始索引切片） | **24、104** |
| 主干网络 | Prelude / Core / Coda | **24 / 80 / 24** |
| 循环 | `max_loops`、`expected_loops` | **2、2.0** |
| 循环 | `fixed_core_loops` | **True** |
| Attention | `n_heads`、`head_dim` | **64、128** |
| Attention | Global : SWA | **16 : 112 = 1 : 7** |
| Attention | `swa_window`、`swa_kv_heads` | **4096、8** |
| Attention | SWA / Global 的跨层 KV 共享数量 | **4 / 4** |
| Attention | `q_latent_dim`、`kv_latent_dim`、`rope_dim` | **2048、512、64** |
| 长上下文 | `dense_ctx_limit` | **262144 tokens** |
| 长上下文 | `compress_block`、`select_blocks` | **64、1024** |
| FFN | `first_dense_layers`、`dense_ff` | **2、28672** |
| MoE | 物理 MoE 层数 | **126** |
| MoE | `n_experts` | **每层 2048 个路由专家** |
| MoE | `n_shared_experts` | **每层 1 个** |
| MoE | `expert_ff`、`shared_ff` | **2368、2368** |
| MoE | Routed `k_min=k_max=k_avg` | **19** |
| MoE | 总激活专家数 | **20 = 19 Routed + 1 Shared** |
| MoE | 单个 Routed SwiGLU 专家 | **58,195,968 参数** |
| 动态通道 | `expert_channel_groups` | **37 组 × 每组 64 Channels** |
| 动态通道 | `expert_channel_utilization` | **28/37 ≈ 75.7%** |
| 循环 | `repeat_core_moe_ratio` | **0.25**（第二遍执行 20/80 个 Core MoE 层） |
| Engram | `mem_every` | **8**（共 16 个 Memory Layers） |
| Engram | `ngram_orders`、`mem_heads` | **(2, 3)、8** |
| Engram | `mem_rows`、`mem_dim` | **每张表 37,600,000 行、512 维** |
| Fast Weights | `fw_dim`、`fw_chunk` | **1024、64** |
| 残差结构 | `n_streams`、`sinkhorn_iters` | **4、3** |
| MTP | `mtp_depth`、`mtp_loss_weight` | **2、0.3** |
| 草稿模型 | `draft_layers`、`draft_d`、`draft_steps` | **4、2048、4** |
| 草稿模型 | `draft_len`、`draft_ctx` | **16、64** |
| 精度统计 | 权重 / 激活 / KV / Engram / 状态 bit 数 | **4.25 / 8 / 8 / 8 / 32** |

每个 MoE 层中，被选中的专家占全部可用专家的比例为 **20 / (2048 + 1) = 0.976%**；仅计算路由专家的选择比例则为 **19 / 2048 = 0.928%**。这些数字描述的是**专家选择率**，不等于经过通道门控后实际参与 GEMM 的有效 Channel 比例。每层的共享专家始终执行，且本版不会动态裁剪其通道。

## 3. Decoder Block 与数据流

```text
文本 / 图像 / 视频 / 音频 / 动作
              │
      模态编码器 / Embedding
              │   d_model = 8192
              ▼
         四路残差状态
              │
      Prelude：24 层 × 1 遍
              │
      Core：80 层 × 2 遍
              │   第 1 遍：完整 Attention、MoE 和记忆操作
              │   第 2 遍：完整 Attention、选定的 25% MoE、不写入记忆
              ▼
        Coda：24 层 × 1 遍
              │
        最终 RMSNorm / LM Head
           ├── AR 下一 Token 预测
           ├── 两步 MTP 辅助预测头
           └── 四层块扩散草稿模型
```

每个 `DecoderLayer` 首先执行混合 Attention，然后可选执行条件记忆子层，最后执行 Dense SwiGLU FFN（第 1～2 层）或 MoE（第 3～128 层）。各操作均封装在 **mHC 风格的四路残差混合**中。代码中的层索引从零开始：Prelude 为 `[0:24]`、Core 为 `[24:104]`、Coda 为 `[104:128]`。

### 3.1 混合注意力：SWA + MLA 风格 Global Attention

- **SWA（112 层）：** 使用 4096 Token 的因果滑动窗口；64 个 Query Heads 和 8 个共享 KV Heads（GQA）。KV 输出在同一 Prelude/Core/Coda 区域内的相邻层组之间共享。固定窗口大小限制了 SWA KV 状态的容量。
- **Global（16 层）：** 使用 MLA 风格的 Query 和 KV 投影，512 维潜空间 KV 加 64 维 RoPE 分量，并支持跨层 KV 共享。
- **超过 256K Token 的上下文：** 对每 64 个 Token 构建一个池化块摘要，最多选择 1024 个原始块，并保留 4096 Token 的局部窗口。参考实现仍保留原始 Latent KV，因此它改变的是计算和访问模式，并没有完全替换历史 KV 存储。
- **Looped Core 的缓存语义：** 第一遍写 KV Cache；第二遍读取已写入的 KV，**不会**为同一个 Token 再追加一份 KV。

### 3.2 MoE：19 个 Routed + 1 个 Shared

每个专家都是 SwiGLU FFN，包含三个不带 Bias 的矩阵（`gate`、`up`、`down`）：

`3 × d_model × expert_ff = 3 × 8192 × 2368 = 58,195,968`

即每个专家有 **58,195,968 个参数**。

Router 为每个 Token 对全部 **2048 个路由专家**打分，选取**得分最高的 19 个专家**，并利用归一化的 Sigmoid 门控权重组合其输出。同时执行一个共享专家，将其输出加到结果中。因此总激活专家数**恰好为 20**，而不是“20 Routed + 1 Shared”。代码仍保留 `route_threshold` 参数，但由于最小路由数固定为 19，该阈值无法将激活路由专家数降到 19 以下。

- **Core 第一遍：** 80 个 MoE 层都执行各自的 19+1 专家。
- **Core 第二遍：** 仅 20 个均匀间隔的 MoE 层重复执行专家计算，但 80 个 Attention 层全部执行。
- **Prelude 和 Coda：** 所有 MoE 层各执行一次。

因此，物理网络保留 **126 个 MoE 层**及其全部参数，但一次前向共进行 **146 次 MoE 层级执行**（126 次首次执行 + 20 次重复执行）。共享专家在每一次 MoE 执行中都参与计算。

### 3.3 动态 FFN Channel 选择

轻量级 Channel Router 为每个 Token 选择 **37 个连续通道组中的 28 个**，即在每个 2368 维路由专家 FFN 中激活 `28 × 64 = 1792` 个中间通道。这使 Routed Expert 的 GEMM 算术量约为完整宽度的 **75.7%**，同时完整专家参数矩阵仍然保留。共享专家执行全部通道。

CPU 参考实现会显式切分选中的通道组，只执行对应的 GEMM。实际加速器若要获得可接受的吞吐，需要使用融合/分组 Kernel。Meta Tracer 假设通道选择真正生效，并估算多个 Token 所触及通道组的并集所带来的权重访问量。不同 Token 选择不同通道组可能降低 Token 之间的权重复用率。

### 3.4 Engram 风格的静态条件记忆

每隔 8 个 Transformer 层设置一个条件记忆模块。它将 Token 的 2-gram 和 3-gram 哈希映射到**每个记忆层 16 张独立表**（2 种 n-gram 阶数 × 8 个 Heads）。每张表有 3760 万行、每行 512 维 Embedding；全部 **16 个 Memory Layers** 合计约 **4.928T 个记忆表参数**。查表向量经投影后，根据当前 Token 状态进行门控，再将记忆输出加入 Decoder Block。

记忆表访问被单独建模为 **Pooled Memory 流量**。这种 Engram 风格的表属于参数化哈希记忆，**不等于**外部语义向量检索，也不等于跨 Session 的 Agent Memory。

### 3.5 Delta Rule Fast Weights

每个记忆层都维护一个 Session 专属的 **1024 × 1024 FP32 状态矩阵**。Delta Rule 的更新形式为：

\[
S_t=S_{t-1}+\beta_t(v_t-S_{t-1}k_t)k_t^\top
\]

通过 \(S_tq_t\) 读取状态。Chunkwise Parallel 实现采用三角矩阵求解，每个 Chunk 最多处理 **64 个 Token**；未完成的 Chunk 保留待提交的 Key/Update 行。16 个 Memory Layers 的已提交 Fast Weight 状态合计 **64 MiB/Session**，不含临时 Checkpoint 和 Pending Rows。状态仅在 Core 第一遍更新，不会在第二遍重复更新。

### 3.6 多流门控残差（mHC 风格）

模型不只维护一个残差张量，而是为每层维护 **4 路残差流**。动态门控决定如何在各子层执行前组合这四路输入，以及如何将子层输出写回。一个 4×4 的混合矩阵通过 **3 轮 Sinkhorn 迭代**进行归一化，以近似满足双随机约束，从而支持深层及循环网络中更稳定的特征传播。

### 3.7 MTP、草稿生成、验证与回滚

- **MTP：** 两级辅助 Token 预测，训练损失权重为 0.3。
- **Block-Diffusion Drafter：** 4 层、2048 维的网络，默认生成 **16-Token 草稿块**，采用 **4 次去噪/精炼步骤**，条件输入为最近 64 个主干 Hidden States。
- **Verification：** 主干网络可在一次调用中对候选 Token Block 打分。Cache Snapshot/Rollback 机制负责删除被拒绝的 KV，并一致性地重建 Fast Weight 状态。
- **局限：** 这里提供的是算法参考实现，尚不包含完整优化的投机调度器、接受策略或经过验证的加速结果。

### 3.8 多模态编码

模型支持**文本、448×448 图像 Patch（每图输出 256 Tokens）、逐帧图像编码的视频、音频（在参考输入速率下约 25 Tokens/s）以及动作/环境状态特征**的 Embedding 或 Encoder。各模态最终进入同一个 8192 维主干 Token 流。该实现并不是完整的多模态预训练或 Serving 技术栈。

## 4. 参数量与运行时含义

- **总参数量约 20.01T**，包含 **约 4.93T Engram**、**约 15.02T Routed Experts**，以及共享专家、Router、投影层、Embedding、Attention、多模态编码器和输出头。
- **Attention 等效深度：** `24 + 80 × 2 + 24 = 208` 次层级执行，**并不代表有 208 组独立权重**。
- **MoE 等效深度：** `126 + 20 = 146` 次 MoE 层级执行，但物理 MoE 参数集仍只有 126 组。
- **静态专家选择比例：** `(19 routed + 1 shared)/(2048 routed + 1 shared) = 0.976%`；Routed Expert 实际参与 GEMM 的 Channel 比例另外降为 28/37。
- **权重量化注意事项：** MXFP4 和 FP8 在这里是 **Tracer 的统计假设**，并非已完整实现的低比特 PyTorch Kernel。Meta 模型也不会实际分配 20T 权重。
- **Memory/KV 注意事项：** 模型对长上下文选块、实际触及的专家和存储量采用近似统计，并没有模拟完整的设备放置和网络拓扑。

## 5. Tracer：`python model.py --meta` 已验证的运行结果

该次 Meta Workload 的设置为：**Prefill 8192 Tokens / Batch 1**；**Decode Batch 64 / Context 131072**；**Verify Batch 64 / Context 131072 / 每请求 17 Tokens**。

| 阶段 | TFLOPs/Token | Routed FFN FLOPs 占比 | Routed + Shared FFN 占比 |
|---|---:|---:|---:|
| Prefill 8K | 约 0.36 | 68.8% | **73.6%** |
| Decode 128K | 约 0.84 | 29.1% | **31.1%** |
| Verify 128K | 约 0.84 | 29.1% | **31.1%** |

以上均为**逻辑工作负载估算**，不是实测硬件延迟或功耗。比例受上下文长度、Batch Size、实际循环/FFN 执行策略与 Attention 表示方式影响，不能把 128K 的占比直接外推到所有上下文长度。

## 6. 代码运行方法

依赖 **Python 和 PyTorch**（不依赖 `transformers`）。

```bash
python model.py          # 运行 Tiny CPU 自测（不分配真实 20T 张量）
python model.py --meta   # 自测 + 完整 20T 元数据和 Workload 统计
```

Python API 示例：

```python
import torch
from model import Omni20TConfig, Omni20TForCausalLM, Tracer, param_breakdown

cfg = Omni20TConfig.reference_20t()
cfg.validate_reference()
with torch.device("meta"):
    model = Omni20TForCausalLM(cfg)

params = param_breakdown(model)
print("total T:", params["TOTAL"] / 1e12)

tracer = Tracer(cfg)
with torch.no_grad(), tracer.run("prefill"):
    model(torch.zeros(1, 128, dtype=torch.long, device="meta"), logits_to_keep=1)
print(tracer.totals("prefill"))
```

### 实际完成的验证

- Python 字节码编译：成功。
- Tiny CPU 测试：完整前向与增量解码一致性、投机回滚、训练反向传播、多模态前向与 Drafter 冒烟测试均通过。
- 完整 20T Meta 测试：参数统计、Attention/KV 统计以及各阶段 Tracer 报告均通过。
- **尚未测试：** 使用真实 20T 权重进行的完整训练或生产级推理。

## 7. 后续研究需要注意的设计限制

1. 固定 **19+1 个专家**意味着有意取消此前动态 16～24 个专家的配置；专家内部的通道选择仍然是动态的。
2. Core 第二遍只重复 **25% 的 MoE** 是一项研究假设，尚未验证其能否保持模型精度。需要通过训练和消融实验评估。
3. 跨层共享 KV、长上下文选块、逐 Token 动态通道选择和多流残差，均需要专门的高效实现才能获得实际 NPU 吞吐收益。
4. All-to-All 字节统计表示逻辑上的 Dispatch/Return 流量；实际物理网络流量取决于专家放置、模型/序列并行策略及互联拓扑。
5. Omni20T 的定位是**模型容量与工作负载分析以及架构原型研究**，并非预测这一组合一定是未来的最优架构。