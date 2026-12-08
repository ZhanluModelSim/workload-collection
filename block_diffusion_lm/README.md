# Block Diffusion 与 Loop 参考实现

独立 PyTorch 模型，包含标准 block diffusion 训练／推理和共享层 Loop。
`model.py` 是模型定义的唯一入口，仅依赖 PyTorch 与 Python 标准库，可单文件交付。
当前契约 bundle **3**，standard **v1**，loop **v1**；张量、mask、状态和精度约定见
[模型契约](CONTRACT.md)。

2030 年 10T 研究设计另设两个独立成型的可执行模型目录：标准块扩散见 [Block dLLM](../models/block_dllm/README.md)；带共享 Core 循环与跨窗深度 KV 的单请求生成见 [Loop Block dLLM](../models/loop_block_dllm/README.md)。

## 命令

在仓库根目录运行，环境需 Python 3.11+、PyTorch；测试另需 pytest。

```bash
# 查看命令
python -m dllm_sim.reference --help

# CPU dense / meta MoE 示例
python -m dllm_sim.reference demo
python -m dllm_sim.reference demo --device meta --moe

# 导出 TP/EP 推理工作量；不加 --output 则输出完整 JSON
python -m dllm_sim.reference export --tp 2 --ep 4 --output /tmp/block-diff.json

# 捕获真实训练前向／反向算子，stdout 显示摘要
python -m dllm_sim.reference trace --device meta --output /tmp/training-trace.json
python -m dllm_sim.reference trace --device cpu --optimizer adamw

# 验证
python -m pytest src/dllm_sim/reference/tests -q
```

`demo` 固定揭示顺序以重放两块推理；`export` 输出语义工作量 JSON；`trace` 输出
PyTorch 实际算子捕获。三者均不代表真实 NPU 时延，推理 JSON 也不是目标模拟器的原生 IR。

## 目录

```text
src/dllm_sim/reference/
├── model.py              # 通用 backbone、标准训练／推理、Loop
├── recipes/alodlm.py     # ALoDLM 数据、Gate、反馈、停止和 loss
├── workload.py           # 推理调度、TP/EP 与语义事件
├── training_workload.py  # 训练前向／反向／AdamW 算子捕获
├── __main__.py           # 统一命令：demo / export / trace
├── tests/                # 数值、梯度、状态、CPU/meta、独立交付和命令验收
├── CONTRACT.md           # 完整模型契约
├── README.md
└── LICENSE
```

## Python 接口

直接从模型定义导入：

```python
from dllm_sim.reference.model import (
    BlockDiffusionModel, LoopedModel, LoopSpec, ModelConfig, TrainingSpec,
)

standard = BlockDiffusionModel(ModelConfig())
loop = LoopedModel(ModelConfig(), LoopSpec(loop_start=0, loop_end=2, max_depth=3))
```

- `BlockDiffusionModel.forward_training(...)`：保持梯度，标签同位置对齐，不做 next-token shift。
- `BlockDiffusionModel(...)`：执行一次 `prefill`、`denoise` 或 `commit`；外部驱动去噪调度。
- `LoopedModel(...)`：固定深度共享层循环；`begin()`／`step()` 支持逐轮反馈和外部停止策略。
- `recipes.alodlm.ALoDLMModel`：组合 Loop 与 ALoDLM 专属策略。

当前 Loop 支持 dense／MoE 和梯度传播，使用完整窗口，无持久 KV cache。
标准模型和 Loop 都是单 rank 数值参考；分布式执行、采样、框架注册和后端 kernel 映射
由接收方适配。训练捕获目前针对标准 block diffusion，推理事件工具尚无 Loop 专属账本。

## 验证

2026-11-11：Python 3.13.15、PyTorch 2.15.0+cpu、pytest 9.2.0，**182 项测试通过**。
覆盖标准模型与 Loop 的数值／梯度／状态、ALoDLM、CPU/meta、隔离单文件加载，
以及统一命令的示例、TP/EP 导出和训练捕获。未覆盖真实 NPU 或接收方后端集成。
本次整理未修改 `model.py`，契约版本保持不变。

## 单文件交付

推荐使用仓库自带的导出脚本（自动生成 `source_commit.txt`、`SHA256SUMS` 并验证隔离加载）：

```bash
./zhanlu_adapters/export_handoff.sh /tmp/npu-model-handoff
# 如需同时交付 ALoDLM recipe：
./zhanlu_adapters/export_handoff.sh --with-alodlm /tmp/npu-model-handoff
```

需要 ALoDLM 策略时另行交付 recipe。交付后记录文件 SHA-256，接收方按声明的契约子集验收。

## 来源与历史

来源是 `ZhanluModelSim/torchtitan-npu-simulator` 的
[raw 模型](https://github.com/ZhanluModelSim/torchtitan-npu-simulator/blob/2e988ab42d56c43c19c781eb8e9afc1f446693f4/torchtitan_npu/simulator/raw_model/block_diff/model.py)，
本地已修正状态、数值与统计语义。遵循 [BSD 许可证](LICENSE)。
迁移记录、旧验收和训练侧 patch 集统一保存在原 Hub 仓 `CARI-DAAL/d-llm` 的 `docs/archive/npu_simulator/README.md`。

已移除旧 stacked-expert／recipe checkpoint 转换、`raw_reference` 导入兼容层和旧示例命令。
加载当前 `state_dict` 使用 `load_state_dict(..., strict=True)`；ALoDLM 参数位于
`loop.backbone.*` 和 `exit_gate.*`。历史格式转换可从 Git 历史恢复，不在当前运行接口中维护。
