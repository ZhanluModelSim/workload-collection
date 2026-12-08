# System2：DeepSeek-V4.1-Flash 蒸馏学生 + action DiT

## 学生设计

| 配置项 | 官方 V4.1-Flash 教师 | 本项目 student300b |
|---|---|---|
| CED 层数 | 20 encoder + 20 decoder | 保留 20 + 20 |
| hidden / heads / head dim | 5120 / 64 / 512 | 保留 |
| Q rank / O rank / O groups | 1280 / 1024 / 8 | 保留 |
| routed experts / 每 token 激活 | 384 / 6 | **224 / 6** |
| shared experts | 1 | 1 |
| 专家 intermediate width | 2304 | **2048** |
| CSA2 / window | Full、Reindex、Reuse / 128 | 保留层级和共享规则 |
| mHC streams / Sinkhorn | 4 / 20 次 | 保留 single-pass 混合方式 |
| Engram | 2 处，官方约 196B 记忆参数 | 2 处，缩小哈希桶，合计约 9.488B（含投影） |
| 视觉 | 32 层、width 1024、patch14、3×3 unshuffle | 保留 |
| 动作模块 | 无机器人动作头 | 新增 12 层、width 1024、16 heads、FFN 4096 的 DiT |

压缩主要作用在专家容量和条件记忆容量上，保留深度、主干宽度和注意力几何，便于让学生逐 token 学习教师表征和输出分布。新专家、缩小的 Engram 及动作头都需要训练；没有假设“裁掉权重后自然获得已蒸馏模型”。压缩后每 token 仍激活 6 个专家，训练容量和激活计算量应分别评估。

Engram 每个 `(n-gram,head)` 的 bucket 数为 **746497**，2/3/4-gram 各 8 个 heads，embedding dim 256。代码通过 meta 模型计数，将这一有效记忆容量按 1024 桶步长校准，使**包含 VLM、Engram、视觉和 DiT 的完整学生**接近 300B；没有添加不参与计算的占位参数。

| 配置 | 实际参数量 | 用途 |
|---|---:|---|
| tiny | 786,816 | 自动训练/推理测试 |
| tiny_teacher | 2,066,224 | 冻结的 dummy 教师；更宽、更多专家 |
| student30b | 29,697,150,096 | 中间容量配置 |
| student300b | **299,997,015,184** | 约 300B 蒸馏学生设计 |

300B 参数分组：视觉 **0.485B**，embedding + LM head **1.324B**，Engram **9.488B**，action DiT **0.373B**，其余 Transformer **288.328B**。单独 BF16 权重约 **558.79 GiB**，训练还需梯度、优化器与激活。此单进程纯 torch 参考脚本没有实现专家并行、参数分片或分布式 300B 训练部署。

## 具体计算路径

视觉分支采用带 2D RoPE 的双向 ViT，经 3×3 pixel-unshuffle 和两层 MLP 映射到语言宽度；每张图包含 start/end 和每行 newline token，之后接文本 token。图像与文本一起进入因果 CED 主干。

主干注意力包括窗口原始 latent KV、按比率池化的全局 latent KV、低秩 Q/分组低秩 O、learned attention sink 和输出逆 RoPE。Full 层生成共享 KV/index key，Reindex 层只重新选 Top-K，Reuse 层复用索引；decoder 第一层从最终 encoder 表征投影全局 KV，后续 decoder 层共享它。稀疏索引器包含候选块预筛选，压缩块只有在因果上完整可见后才能被查询。

本实现对整个条件序列运行 encoder 和 decoder，再将表征交给 action DiT。它没有实现官方 CED 的部署侧 prefill/回放优化，不能据此宣称达到教师的 8B prefill 激活或 890 bytes/token KV 指标。

MoE 使用 `sqrt(softplus)` 分数、选择用的图像/文本独立纠偏 bias、无偏分数计算路由权重、top-k routed experts 和一个 shared expert。训练时更新负载纠偏 buffer。mHC 的每个子层生成下一子层用的 pre-mix，当前层通过 post 和双随机残差矩阵回写四路流。

动作 DiT 使用 50 个并行 action token，包含带噪动作、动作位置、机器人状态和时间条件，通过双向 self-attention 和对 VLM 条件的 cross-attention 预测动作速度。一次采样只运行一次 VLM 和各层 cross-KV 投影，默认 10 步 Euler 从噪声积分到动作。`batch_size` 作为张量的第一维并行计算，推理不逐个 sample 调用模型。

纯 torch 参考实现的明确差异：

- 使用 FP32/BF16，不模拟官方 FP4/FP8 量化；数值统计使用 `eps=1e-6`。
- Engram 使用已 tokenize 的原始 ID 计算确定性哈希；未复用官方 tokenizer 压缩映射。学生记忆需重新学习。
- 短上下文使用 RoPE，无百万上下文 YaRN 外推。视觉 RoPE 为本文件定义的二维通道布局，未做官方权重布局转换。
- 稀疏注意力用 query chunk + gather 实现；索引分数仍有二次复杂度，未声称具备官方内核性能。
- 不含 DSpark；本任务通过 DiT 生成动作，没有实现自回归文本采样或图像生成。
- checkpoint 是本文件的 schema；官方分片/量化权重需要单独转换，不能直接传给 `--teacher-checkpoint`。

## 输入与序列长度

图像 `[B,V,3,H,H]`，归一化到 `[-1,1]`；文本整数 `[B,T]`；状态 `[B,32]`。`V=3..16`，`T=100..200`，支持 `view_mask`、`text_mask`。文本 tokenizer、图像 resize/normalize 和真实机器人动作归一化由外部负责。

300B 默认 `H=546`，满足教师最小像素要求并可被 `14*3` 整除：每图 39×39 个 ViT patch，unshuffle 后为 13×13 个视觉 token，加 13 个 newline 和 start/end，**每视角 184 token**。条件序列为 `184*V+T`，范围 **652–3144**。50 个 action token 属于单独的 DiT 序列，输出 `[B,50,32]`。

tiny 默认 `H=84`，每图 8 个带分隔符的 token，以加快测试。自动测试另外用 tiny 宽度和 **546×546** 输入验证了正式序列长度；CLI 也支持 `--image-size 546` 进行训练和推理。

## 蒸馏与动作训练

冻结教师。总损失为：

```text
L = L_flow + 0.5*L_KD_KL + 0.1*L_hidden + 0.1*L_text_CE + 0.01*L_indexer
```

`L_KD_KL` 在有效文本位置对齐教师/学生 logits，温度 2；`L_hidden` 对齐归一化文本 hidden，宽度不一致时有训练专用线性 adapter；`L_text_CE` 是下一个文本 token 监督。原教师没有 action head，因此动作头使用机器人轨迹的 flow-matching 目标，不虚构教师动作标签。

`t~Beta(1.5,1)*0.999+0.001`，`x_t=t*noise+(1-t)*actions`，速度目标 `noise-actions`。dummy 测试固定一批输入、噪声和时间，以检查 loss 变化。Top-K 本身不可微，`L_indexer` 使用停止梯度的主注意力分布训练索引器，且排除 padding query，避免索引器成为没有梯度的分支。

采用 AdamW、梯度裁剪、非有限值检查；checkpoint 包含模型配置/参数/buffer、优化器、distiller、步数、RNG 与源码 SHA256。脚本提供保存/加载，没有实现训练恢复 CLI。

### VLM 蒸馏与动作生成是联合训练

`train_dummy` 的一个训练 step 中，学生 `VLA.forward` 同时产生 VLM 表征/logits 和动作速度，计算上述五项损失后执行一次总损失 `backward()` 和一次 `optimizer.step()`。同一个 AdamW 包含 `student.parameters()`（学生 VLM、视觉编码器、动作 DiT 全部参数）与训练用 hidden adapter；教师冻结并在 `no_grad()` 下生成目标。

学生 VLM 到动作 DiT 的 `hidden → memory → cross-KV` 链路没有 detach，因此动作 flow loss 会回传到学生 VLM；VLM 的 KL/hidden/CE 等损失不直接训练动作头，动作头通过 flow loss 学习。这是一次联合优化，不是先蒸馏完 VLM 再固定 VLM 单独训练动作头，也不假设教师具有机器人动作头。

## 复现命令

在本目录运行：

```powershell
python model.py describe --output parameter_report.json
python model.py test --output test_results.json
python model.py train --views 16 --text-length 200 --batch-size 2 --steps 5 --checkpoint artifacts/student.pt --output train_results.json
python model.py train --image-size 546 --views 16 --text-length 200 --batch-size 2 --steps 2 --checkpoint artifacts/fullres_student.pt --output train_fullres_results.json
python model.py infer --checkpoint artifacts/student.pt --dtype bfloat16 --views 16 --text-length 200 --batch-size 2 --output inference_results_bf16.json
python model.py infer --device cpu --checkpoint artifacts/student.pt --views 3 --text-length 100 --batch-size 2 --output inference_results_cpu.json
python model.py infer --checkpoint artifacts/fullres_student.pt --views 16 --text-length 200 --batch-size 2 --output inference_fullres_results.json
```

`--teacher-checkpoint artifacts/dummy_teacher.pt` 可测试外部 checkpoint 教师路径；该文件由 `test` 生成，仍是随机小教师。大配置训练不会自动用随机 tiny 教师替代真实教师。训练参考路径使用 FP32；BF16 推理已实测。
