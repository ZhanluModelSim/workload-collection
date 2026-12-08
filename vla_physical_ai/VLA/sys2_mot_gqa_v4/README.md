# GQA MoT VLA v4：完整 patch 序列

动作第 i 层读取对应 VLM 层的完整 K/V，联合读取状态/动作 KV。新 checkpoint 格式为 `mot-gqa-full-patches-4.0.0`，因视觉投影输入宽度改变而拒绝旧格式。

[当前架构图 SVG][PNG](model-architecture.png)。

## VLM

参考百B VLM常规的模型架构参数；没有窗口/线性注意力，因为序列长度1k~10k量级，没有长序列收益，所以用常用的GQA；其余核心架构就是MoT，参考典型的VLA模型架构，动作专家可以利用跨模态、多层的视觉语言特征，更充分利用VLM基模能力

- VLM：40 层、width=5120、64Q/8KV、head_dim=512、rope_dim=64，Q rank=1280、O rank=1024、O groups=8。
- MoE：224 routed、top-6、1 shared，expert_dim=2048；视觉塔ViT仍为 32 层、width=1024、546×546，逐 patch 独立投影，无空间 token 合并。
- 主干每层为 `h = h + attention(norm1(h))`，然后 `h = h + MoE(norm2(h))`；不再有 HyperMix、mHC 多路 hidden 或 Sinkhorn。
- 前缀是完整的 `[B,S,5120]`，`S=1562V+T=4786..25192`，全局因果注意力；没有窗口、稀疏检索或 CED KV 共享。
- 动作两版均为 40 层、width=1024、64Q/8KV、head_dim=512，Q rank=256、O rank=128，FFN=4096。
- 输入格式也保持一致：状态 token + 50 个动作 token；时间用于调制；输出 `[B,50,32]`，十步 Euler。


## 不合并 patch 后的序列长度

```text
每图输入 546×546 → 14×14 patch → 39×39=1521 个 ViT token
→ 每个 token 独立投影 1024→5120→5120（GELU）
→ 加 39 个换行 token 和 2 个首尾 token → 1562 token/图
```

| 视角数 | 文本 token | VLM 前缀长度 |
|---:|---:|---:|
| 3 | 100 | 4786 |
| 3 | 200 | 4886 |
| 16 | 100 | 25092 |
| 16 | 200 | 25192 |

VLM 全部层保留完整 S；动作 Query 仍为 51 个，MoT 的联合 KV 长度为 S+51。Tiny 的 84×84 图像对应 6×6 patch +6 换行+2边界=44 token/图，tiny 前缀范围为 232..904。可见序列未通过 resize、token 截断或修改视角数来缩短。

本次只将 align1 的输入从 9×vision_width 改为 vision_width，删除 unfold/合并处理，MLP 输出宽度仍相同。两版各减少 **41,943,040** 参数；动作模块不变。此前移除 Engram 的 8,342,503,424 参数另计，未用其他容量填补到名义 300B。

## 精确参数比较

采用真实注册参数的 meta 计数，不分配完整大模型权重，不重调 MoE 容量，不加占位参数。

| 参数项 | 普通残差 GQA MoT | 普通残差 GQA 双系统 |
|---|---:|---:|
| VLM（含视觉、Embedding、lm_head） | 291,566,543,360 | 291,566,543,360 |
| DiT blocks | 1,646,645,760 | 2,663,982,080 |
| 动作模块输入/输出、时间、条件接口 | 2,251,808 | 7,496,736 |
| 完整动作模块 | **1,648,897,568** | **2,671,478,816** |
| 全模型 | **293,215,440,928** | **294,238,022,176** |

双系统全模型比 MoT 多 1,022,581,248 参数，即 **0.3487474%**；动作模块自身多 **62.0161%**。总量近似一致不代表两个 DiT 一样大。保留同一套层数/宽度/头几何时，双系统自然多出独立 cross-attention：

| 动作模块组成 | MoT | 双系统 |
|---|---:|---:|
| 联合 attention | 891,343,360 | 0 |
| 独立 self-attention | 0 | 891,343,360 |
| 独立 cross-attention | 0 | 891,343,360 |
| FFN | 503,316,480 | 503,316,480 |
| 时间调制 | 251,904,000 | 377,856,000 |
| blocks 的 norm | 81,920 | 122,880 |
| 输入/输出及条件接口 | 2,251,808 | 7,496,736 |


## 测试

在对应模型目录执行；本机 Python 为 `C:\app\miniforge\python.exe`。

```powershell
python model.py describe --output parameter_report.json
python model.py test --device cuda --artifacts artifacts --output test_results.json
python model.py train --config tiny --device cuda --steps 5 --checkpoint artifacts/student.pt --output train_results.json
python model.py infer --config tiny --device cpu --num-steps 10 --output inference_cpu.json
python model.py infer --config tiny --device cuda --dtype bfloat16 --batch-size 2 --views 16 --text-length 200 --num-steps 10 --output inference_bf16.json
```
