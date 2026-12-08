# system1：纯 PyTorch OpenPI / pi0

## 文件

- `model.py`：全部架构、参数规格、带/不带缓存的推理、dummy 数据、测试和 CLI，版本 `1.1.0`。
- `parameter_report.json`：meta 实例化后的参数量与分组统计。
- `test_results.json`：57 组 tiny 基线测试、4 组 tiny_reference 新几何测试及缓存/批量/梯度检查。
- `inference_reference_bf16.json`：新几何 tiny 模型的 BF16 十步采样。
- `references/`：固定上游版本、原始参考文件、SHA256 与许可证，运行代码不导入这些文件。

## 架构和扩展

3.3b 基线保持 pi0：共享的 SigLIP So400m/14 编码每路 224×224 图像，输出每路 256 个 patch token；文本使用 Gemma-1 词嵌入和 `sqrt(width)` 缩放。VLM 与较小的动作 expert 拥有各自的 RMSNorm、GEGLU 和注意力投影，逐层对接前缀与动作信息。

| 规格 | VLM / expert 层数 | VLM / expert 宽度 | FFN 宽度 | 实际参数量 | BF16 权重 GiB |
|---|---:|---|---|---:|---:|
| tiny | 2 / 2 | 64 / 32 | 128 / 64 | 178,016 | 0.00033 |
| 3.3b | 18 / 18 | 2048 / 1024 | 16384 / 4096 | 3,238,048,528 | 6.031 |
| 6.6b | 29 / 29 | 3072 / 1536 | 12288 / 6144 | 6,574,538,016 | 12.246 |
| 9.9b（参考 10B） | 50 / 50 | 3072 / 1536 | 12288 / 6144 | 10,249,335,072 | 19.091 |

6.6b/9.9b 架构如下：

| 字段 | 3.3b 基线 | 6.6b | 9.9b（参考页 VLA-10B） |
|---|---|---|---|
| VLM Q / KV heads / head dim | 8 / 1 / 256 | 12 / 4 / 256 | 12 / 4 / 256 |
| Action Q / KV heads / head dim | 8 / 1 / 256 | 12 / 3 / 128 | 12 / 3 / 128 |
| 词表 | 257152 | 262144 | 262144 |
| 视觉 depth / width / FFN / heads | 27 / 1152 / 4304 / 16 | 27 / 1408 / 6144 / 16 | 27 / 1408 / 6144 / 16 |
| 新增前缀 KV 投影参数 | 0 | **68,419,584** | **117,964,800** |

参考页的大档名称是 **10B**，报告中的预算参数量为 10.1942B；这里保留原任务的 `9.9b` 配置名作为该几何的入口，不把实际参数量伪称为 9.9B。6.6B 的参考预算为 6.5689B，实际模型为 6.574538B。所有实际值都由注册 Parameter 计数，不添加无用权重凑数。

### 独立 GQA 与前缀连接

参考页的 VLM KV 是 `4×256`，动作 KV 是 `3×128`，不能直接拼接。该参考工程是负载分析，未定义可执行的连接算子。按用户确认的方案，每层增加一份 `Linear(H_vlm, 2*Nkv_action*D_action, bias=False)`：将该层归一化前缀 hidden 映射为动作 K/V，并在动作 head dimension 上施加 RoPE。29/50 层的投影参数分别单列为 68.420M / 117.965M。

投影只在一次前缀 prefill 中执行，每层一次，十步去噪复用其结果；动作 token 仍使用动作 expert 自己的 Q/K/V。3.3b 与 tiny 基线因头几何一致，继续直接共享前缀 K/V，不增加投影。联合前向分别在两个 query 空间中计算，支持不同 head dimension。

此次参考的是主干、动作流、词表和视觉塔的**几何配置**。保留原任务实现的 pi0 状态 token、action/time MLP、分块掩码和十步 flow 采样，不切换为参考分析的 pi0.5 状态离散化/AdaLN 口径。参考预算还采用其视觉与辅助组件的估算公式，因此其总量不等同于本文件的可执行 Parameter 总量；新增投影和实际视觉/辅助组件均如实计数。

本实现对齐架构与采样计算流程；没有实现官方 checkpoint 键名转换，也没有加载官方权重进行数值对照。大模型规格为近似 B 级名称，未用无用参数凑整到 3.3/6.6/9.9B。

## 输入与序列长度

输入图像为归一化浮点张量 `[B,V,3,224,224]`，文本为已 tokenize 的整数 `[B,T]`，状态为 `[B,32]`。tokenizer 和真实机器人动作/状态归一化由调用方完成；dummy 数据在文件内生成。

`V=3..16`，`T=100..200`，可提供 boolean `view_mask` 和 `text_mask`，支持 batch 内不同有效视角/文本长度。视角顺序由调用方固定，所有视角共用视觉权重。

- 前缀长度：`256*V+T`，范围 **868–4296**。
- 后缀长度：1 个状态 token + 50 个动作 token，共 **51**。
- 联合前向总长度：**919–4347**。
- 输出：`[B,50,32]`。

## 与 OpenPI 相同的推理范式

1. 图像与文本前缀之间采用双向注意力，一次 prefill，保留每层 K/V。
2. 状态单独成块，不能看到动作；50 个动作彼此双向可见，均可看到状态和有效前缀。前缀不能看到状态或动作。
3. 从高斯噪声 `x_1` 开始，每步组合状态、带噪动作、正弦时间嵌入，运行动作 expert 预测速度。
4. 使用代码中的噪声时间约定 `t:1→0`，Euler 更新 `x←x-v/num_steps`，默认 10 步。前缀不重复计算，缓存不追加动作 token。

`velocity_joint` 独立计算联合前向，供检查缓存实现的数值等价性；它不复用 prefill 的结果。

## 运行

在本目录运行；已安装 PyTorch 时无需安装其他依赖。

```powershell
python model.py describe --output parameter_report.json
python model.py test --output test_results.json
python model.py infer --config tiny --device cpu --views 16 --text-length 200 --batch-size 2
python model.py infer --config tiny_reference --dtype bfloat16 --views 16 --text-length 200 --batch-size 2 --num-steps 10
```

数值测试只使用 tiny 和 tiny_reference。tiny_reference 保留大规格的 12Q/4KV 与 12Q/3KV 头分组及两倍 head-dimension 比例，缩小宽度和深度以验证新路径。3.3b/6.6b/9.9b 通过同一 `Pi0(Config)` 定义构建；大配置只做 meta 形状与参数量检查，不实际运行。采样过程中不搬运模型层。

## 实测结果

57 组小模型覆盖每一个视角数 3–16、文本 100/200、batch 1/2，另测 150 token。小模型保留 224×224 输入和每视角 256 token，覆盖实际序列长度。还检查了带 padding 时缓存与联合前向一致性、Euler 轨迹一致性、固定噪声复现、batch 与逐样本一致性、padding 内容不变性、缓存不被修改、10 步采样和梯度回传到视觉编码器。

每组 tiny 测试通过 hook 统计实际动作速度预测次数为 10、图像前缀计算次数为 1，再写入报告的 `observed_calls`。57 组小模型测试和所有采样一致性检查均使用 10 步。

另用 tiny_reference 跑 4 组端点输入 `(B,V,T)=(1,3,100),(2,3,200),(1,16,100),(2,16,200)`，均为十步采样。检查 action cache 的 3KV 目标形状、前缀投影每层只执行一次、缓存/联合前向和 Euler 轨迹一致性、批量与逐样本一致性、padding 不变性，以及前缀投影和视觉编码器的非零梯度；BF16 最大输入采样也通过。结果在 `geometry_cases` / `geometry_checks` 中。

这些是随机权重的功能测试；参数量、数值可运行与机器人策略效果是不同的验证项目。

## 上游与版本

- [OpenPI pi0](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py)
- [Gemma 配置与计算](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py)
- [SigLIP](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/siglip.py)
