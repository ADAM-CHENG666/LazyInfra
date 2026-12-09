# 第 23 章 · 新模型接入方法论与验收标准

> 适配不是让训练命令不报错，而是让一份发布权重、一份样本和一套训练配置，在目标框架里得到可解释的前向、反向、更新与保存结果。本节先建立通用方法，再用三种框架组合说明代码该放哪里、怎样启动、出了问题怎样定位。

## 23.1 计算图差异分析与并行选型

拿到模型发布目录时，先不要修改分布式训练代码。发布件通常有 `config.json`、tokenizer 或 processor、权重文件、生成配置，有时还有自定义模型源码。它们回答的问题不同：配置描述**该建什么层**，权重给出**层里的数值**，tokenizer 和模板决定**输入及监督位置**。三个文件分别能加载，仍不足以说明它们指向同一个模型。

新模型接入至少要交付六件事：正确编码样本；按配置建出每个全局层；把源权重放进对应参数；在目标并行布局下执行前反向；能保存、恢复并继续更新；能说明精度和速度与参考实现的差异。推理模型还要验收缓存与逐 token 解码，多模态模型还要验收 processor、占位符和模态特征的顺序。

:::flow 一次模型适配的依赖顺序
固定参考发布件与输入 > 样本编码和监督位置 > 配置与逐层结构 > 权重映射与本地分片 > 单卡前反向 > 多卡多步与恢复 > 稳态性能
:::

### 先判断“新”在哪里

有的模型已被 Transformers 和训练后端支持，只需接入数据与模板；有的只有 HF 参考实现，必须新增目标框架的层；还有的虽能构图，却缺少并行权重映射、反向算子或 checkpoint 转换。先按下表检查差距，再决定改哪些仓库。

| 交付物 | 从哪里查 | 最小判定 |
|---|---|---|
| 输入契约 | tokenizer、chat template、processor、固定样本 | `input_ids`、位置、标签、忽略位置和文档边界可重放 |
| 结构契约 | `config.json`、参考源码、每层参数清单 | 层数、层型、头数、专家数、共享权重与实际模块一致 |
| 数值契约 | 发布权重和参考实现 | 每个源键有去向；同输入的关键中间结果可比较 |
| 分布式契约 | 后端的并行规则 | 每张卡持有的全局坐标、通信和状态归属明确 |
| 训练契约 | 优化器、调度器、checkpoint | 连续两次更新和保存后恢复的下一次更新一致 |
| 性能契约 | 稳态日志、profiler、显存记录 | 记录实际命中的算子、有效 token、吞吐和瓶颈 |

这里有四个容易混淆的名字：产品名、HF `config.model_type`、训练前端的 `model_type`、后端注册名。它们可以不同。不要靠模型目录名猜结构；以发布件中的配置、权重键和参考源码为准。先固定模型 revision、依赖版本、精度、训练目标和一小份输入，之后才讨论“对齐”。

**适配边界也要写清。** 是只支持纯文本，还是图像、视频、音频都支持？是从 HF 权重导入训练，还是只从随机初始化开始？要导回 HF 吗？支持哪些 TP、PP、CP、EP、FSDP 组合？没有验收过的组合应列为待验证，不能从单卡结果推断它们可用。

### 并行选型从哪个约束开始

先固定一个可手算的小输入，建立单卡或最小拓扑参考。再给目标输入列出每卡的常驻状态、激活、临时缓冲和通信量。根据第一个超出的预算选并行轴。

- 多个副本的权重、梯度和优化器状态占满显存，先看 [ZeRO/FSDP 的分片范围](data-parallel.md#72-zero-123-与-fsdp优化器状态梯度和参数分片)。
- 单层投影过大，检查张量并行的切分坐标以及是否满足头数、专家数和内核限制。若主要是层堆栈太深，检查流水线的切层和最慢 stage。[模型切分](model-parallel.md)
- 单条序列仍过长，先查该层保留完整 KV、稀疏历史还是递推状态，再选择支持相应跨段依赖的 CP 路径。[CP 的跨卡历史与负载](model-parallel.md#82-cp跨卡历史因果负载与变长调度)
- 专家参数和路由载荷占主导时，分别算专家归属、单专家矩阵和最热设备的负载，判断是否需要 EP 或 ETP。[专家并行](expert-parallel.md)

每加一轴，把其他条件固定，先对齐这一轴引入的张量切片、通信和梯度，再对比目标拓扑上的峰值与整步时间。

## 23.2 权重转换、算子对齐与数值验收 SOP

从全局坐标到本地存储顺序逐项核对，再检查改动在几次完整更新中是否保持训练语义。

### 权重分片实例：先确定坐标，再确定存储顺序

先在**全局逻辑模型**上描述一个参数，再写它怎样落到 rank。HF 线性层权重常按 `[out, in]` 存储。以 4 个 Q 头、2 个 K 头、2 个 V 头、TP=2 为例，每两个 Q 头共用一组 K/V。若在头维切分，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 应拿 `Q2,Q3,K1,V1`。源文件即使按 `[全部 Q;全部 K;全部 V]` 排列，也不能直接把整个拼接张量平分，因为那会拆散查询头与它对应的 K/V 组。

真正的转换器要再考虑每个头内的通道、融合 QKV 的本地顺序、RoPE 的配对、偏置和词表 padding。常见 TP 方案把 QKV、gate/up 的输出通道切给不同 rank，把 attention 输出投影、FFN down 投影的输入通道切开并在需要处归约；具体轴和通信仍以目标模块为准，GDN 的短卷积与递推状态也要跟所属头一起定位。MoE 还要区分“哪个 rank 拥有专家”（EP）与“专家矩阵在拥有它的 rank 间怎样再切”（专家 TP）。PP 决定全局层落在哪一段。**FSDP/ZeRO 的参数分片主要是状态存储与按需聚合，不等于给模型的 Q/K/V 或专家重新定义语义。**

验收时先给全局参数的每个坐标一个整数来源标记，检查切片和重排后的本地来源；再用同一权重与输入比较本地投影。只做“导入→导出”的往返测试不够：若导入和导出都把同两行写反，往返仍可能相等。更多按行号追权重的手算例见[训练实战](training-onboarding.md#从全局权重追到每张卡的行号)。

### 所有组合都按同一顺序验收

下面的顺序可以避免把数据错误误判成算子错误，也避免用单次前向替代训练验收。比较不同框架时，先固定逻辑样本、初始权重、loss 分子和分母、有效 token 数、随机种子及训练状态；允许不同内核存在合理的浮点误差，但要事先写出容差和比较位置。

| 阶段 | 保存的证据 | 出现偏差先查 |
|---|---|---|
| 输入 | token、位置、模板边界、label mask、processor 输出 | 模板、padding、packing、截断、特殊 token |
| 结构 | 按全局层号的层型、参数名、形状、dtype、共享关系 | 配置解析、逐层表、模型注册、PP 层号 |
| 权重 | 源键覆盖率、本地坐标、HF 导出与独立前向 | 融合顺序、转置、TP/EP/PP owner、量化尺度 |
| 单卡数值 | 各种层型的中间激活、logits、loss、输入和参数梯度 | mask、RoPE、GDN 状态、路由、norm、kernel/dtype |
| 分布式训练 | 多卡重组后的结果、至少两次更新、保存恢复后的下一次更新 | 梯度归约、loss 归一、optimizer/RNG/数据游标、通信顺序 |
| 性能 | 同工作量稳态 token/s、显存峰值、profiler 和实际后端 | 数据等待、fallback、重算、collective、布局转换、小算子 |

**保存与恢复要做同一下一批。** 完成第一次更新后保存模型、优化器、调度器、随机状态和数据游标；一路不退出直接处理第二批，另一路重启后处理同一第二批。比较恢复后的输入、前向、梯度、参数和优化器状态。若前向一致但更新不同，先看优化器步数、学习率及一阶、二阶矩。

性能优化从**已对齐的基线**开始：锁定代码版本、模型与数据、有效 token、全局 batch、精度、并行拓扑和测量窗口；一次只改一个开关。先看时间线判定瓶颈属于计算、通信、数据还是内存，再决定改 kernel、融合、切分、重算、通信重叠或数据流水。若更换 kernel 后变快却出现首个梯度偏差，应回到该算子的数值对照。单机短步、纯结构检查或成功注册都只是阶段证据，不等于完整模型的精度、收敛和性能验收。[TorchTitan 模型验收建议](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md) · [Megatron-SWIFT 快速开始](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Megatron-SWIFT/Quick-start.md)

## 23.3 三种训练栈的职责划分与接入案例

### 三种组合怎样分工

| 组合与适用场景 | 输入和训练入口 | 模型层、配置和切分 | 权重与训练状态 |
|---|---|---|---|
| **ms-swift + mcore-bridge + Megatron Core**：大模型全参训练、TP/PP/EP 等模型并行 | Swift 注册模型、模板、processor、数据与 `megatron sft` 等入口 | Bridge 把 HF 配置变成 Core 配置、注册 Loader 和 layer spec；Core 提供并行模块与调度 | Bridge 做 HF↔Core 权重映射；训练器保存分布式训练状态 |
| **ms-swift + TorchTitan + FSDP2**：希望用 Swift 的数据与模板、由 PyTorch 原生训练栈执行 | Swift 编码样本；两者之间需要明确的数据适配器；TorchTitan recipe 启动训练 | TorchTitan 的 `model.py`、`flavors.py`、`sharding.py` 和 recipe 定义结构、切分与训练设置 | `state_dict_adapter.py` 负责 HF 映射；TorchTitan checkpointer 保存权重与训练状态 |
| **Transformers + TRL + PEFT + DeepSpeed**：模型已有 HF 实现，做 SFT/LoRA 并按需用 ZeRO 节省显存 | HF tokenizer/processor 与 TRL `SFTTrainer` | Transformers 定义层；PEFT 选可训练参数；DeepSpeed ZeRO 切参数、梯度和优化器状态 | HF/PEFT 格式保存基座或 adapter；Trainer/DeepSpeed 保存恢复状态 |

第二种是**组合方案**，不是所有版本的 ms-swift 都自带 `swift titan` 命令。先检查当前版本是否已有数据桥接；没有时，实现 Swift 编码结果到 TorchTitan data loader 的适配。模型结构仍由 TorchTitan 定义，不能让两边各构造一份互不一致的模型。[Swift 自定义模型文档](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Customization/Custom-model.md) · [TorchTitan 添加模型指南](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/README.md) · [TRL SFT](https://huggingface.co/docs/trl/sft_trainer)

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

以 [Qwen3-Next-80B-A3B-Instruct 的发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)为例，HF `model_type` 是 `qwen3_next`，配置中有 48 层、`full_attention_interval=4`、512 个专家及每 token 选 10 个专家。它同时有线性注意力和全注意力层，因此不能把“第一层能跑”当作整模型已适配。这里选 BF16、纯文本 SFT 作为验收范围；FP8、超长上下文和其他训练目标需要另加证据。

**1. 前端认出模型和样本。** Swift 的 `swift/model/models/qwen.py` 通过 `ModelMeta` 注册模型 ID、架构名与模板：此例的 Instruct 版本关联 `qwen3_nothinking`，Thinking 版本关联 `qwen3_thinking`。在 `swift/template/templates/qwen.py` 定义的对应模板中核对角色、终止符、生成后缀和 loss mask，不能只因网络结构相同就混用。先打印一个问题和回答编码后的 token、标签及忽略位置。Swift 的 `model_type` 是前端注册键，不能代替 HF 配置里的 `qwen3_next`。[Swift 自定义模型文档](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Customization/Custom-model.md)

**2. Bridge 按配置建逐层模块。** `src/mcore_bridge/config/parser.py` 把 HF 字段映射到 Core 的模型配置；`src/mcore_bridge/model/gpts/qwen3_next_gdn.py` 一类 Loader 按全局层型选择 GDN 或全注意力 layer spec，配置归一化、MoE 与本地 PP/VPP 层号，并用 `register_model(ModelMeta(...))` 把 `qwen3_next` 关联到 Loader 和 Bridge。先复用 Core 原语；只有计算、通信或反向确实缺少能力时才改 Core。此例还要记录最终选中 Core GDN 还是其他实现，避免同名配置在不同后端走出不同的数值和速度。不要根据平均频率重建不规则的逐层表，也不要把 PP 段内层号误当全局层号。[Bridge 配置解析](https://github.com/modelscope/mcore-bridge/blob/main/src/mcore_bridge/config/parser.py) · [Qwen3-Next 模型定义](https://github.com/modelscope/mcore-bridge/blob/main/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

| 发布配置字段 | Bridge/Core 中的含义 | 最先检查的证据 |
|---|---|---|
| `num_hidden_layers` | `num_layers`，再由 PP/VPP 分配全局层 | 所有 48 个全局层各出现一次，层型和顺序一致 |
| `full_attention_interval` | `linear_attention_freq` 与 layer spec 的选择 | GDN 与全注意力的层号逐一对应参考实现 |
| `num_key_value_heads` | `num_query_groups`，与 Q 头一起约束 TP | 每个 TP rank 的 Q/K/V 头来源和数量正确 |
| `num_experts`、`num_experts_per_tok` | `num_moe_experts`、`moe_router_topk` | 专家 owner、路由 top-k 与参考实现一致 |

**3. Bridge 映射权重。** 在模型专属 Bridge 的 attention/MLP 转换方法中，把 GDN 投影、全注意力 QKV、路由器、共享专家和普通专家的源键映到目标模块；反向导出也要定义。对每个全局层记录源键、目标键、形状和 owner，明确 TP 切哪一维、EP 分哪些专家、PP 拿哪些层。缺失键要逐项解释，不能靠宽松加载掩盖。Core 负责已注册模块的前反向和分布式调度，权重名字不一致本身通常不需要改 Core。[Bridge 权重接口](https://github.com/modelscope/mcore-bridge/blob/main/src/mcore_bridge/bridge/gpt_bridge.py)

**4. 分两次启动。** 先用缩小层数、保留至少一个 GDN 层、一个全注意力层和一个 MoE 层的配置做短程结构与数值检查；这一步不能声称完整发布权重已被验证。再用发布配置、足够的设备和真实权重跑多步。下面是 Swift 的 Megatron SFT **命令骨架**；`TP`、`PP`、`EP`、进程数和批量大小需按参数量、显存与整除条件确定，80B 模型没有通用的“单机八卡配方”。

```bash
NPROC_PER_NODE="$LOCAL_GPUS" megatron sft \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct \
  --dataset /path/to/sft.jsonl \
  --tuner_type full \
  --finetune true \
  --load_hf_weights true \
  --tensor_model_parallel_size "$TP" \
  --pipeline_model_parallel_size "$PP" \
  --expert_model_parallel_size "$EP" \
  --micro_batch_size "$MBS" \
  --global_batch_size "$GBS" \
  --lr "$LR" \
  --train_iters 2 \
  --output_dir /path/to/run
```

启动后先看日志里的实际模型类型、模板、每段全局层号、并行组和 checkpoint 加载覆盖率，不能仅凭进程未报错判断装载成功。[Megatron-SWIFT 快速开始](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Megatron-SWIFT/Quick-start.md)

**5. 验收与优化。** 在参考实现和目标实现间固定同一输入，先比 token 与 mask，再按 GDN 状态更新、全注意力 Q/K/V 与 RoPE、router top-k 与专家输出的顺序找首次偏差；随后比较 logits、loss、输入梯度和参数梯度。验证两次更新、保存、恢复后的第三次更新，最后做 HF 导回对照。性能排查先按 GDN/全注意力/MoE 分层计时，查看专家 dispatch/combine、TP/PP 通信、重算、算子 fallback、BF16/FP8 实际路径及数据等待。先确认数值和工作量相同，再比较稳态 token/s 与显存。

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

[Qwen/Qwen3.5-9B 的配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json)同时包含 `text_config` 和 `vision_config`；文本部分有 32 层，`layer_types` 明确列出三层 GDN 后接一层全注意力的重复结构。本例只接入**纯文本 SFT**：先决定如何跳过视觉输入，再核对文本 tokenizer、模板和标签。若要训练图文，必须另接 processor、视觉塔、图文特征拼接及其 checkpoint，不能沿用这里的纯文本结论。

**1. 模型归 TorchTitan。** 当前 Qwen3.5 实现的 `torchtitan/models/qwen3_5/model.py` 定义单卡模块，`flavors.py` 的 `MODEL_FLAVORS` 注册规格名及对应的架构参数，`build_model_config()` 再按并行配置构造逐层模型配置。选 `9B` 得到纯文本 decoder；`9B_mm` 才会加视觉塔。新层或新注意力模式先在 `model.py` 写出清晰的单卡前向。

`sharding.py` 为 embedding、GDN/全注意力、MLP、norm 和输出头声明 TP/SP 等 placement，公共训练流程再调用模型的 `parallelize()` 并应用激活重算、编译与 FSDP2；`state_dict_adapter.py` 映射 HF 权重。比如启用 TP 时，GDN 投影沿输出/头维切，depthwise conv 权重沿输出通道切，本地递推只处理本卡的头，输出投影再按输入维切并汇总。只启用 FSDP2 时，TP 轴不切头；FSDP2 沿数据并行 mesh 切参数、梯度和优化器状态。若再加 TP、CP，需明确各自 mesh 轴与每层输入/输出布局。[TorchTitan Qwen3.5 配置](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/qwen3_5/flavors.py) · [TorchTitan 分片定义](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/qwen3_5/sharding.py) · [TorchTitan checkpoint 指南](https://github.com/pytorch/torchtitan/blob/main/docs/checkpoint.md)

**2. 数据归 Swift，接口由适配器负责。** 用 Swift 模板产生 `input_ids`、`labels`、位置和文档边界，写一个 TorchTitan data loader 适配器或使用当前版本已经验证的桥接实现。适配器必须让 Titan 的一个训练微批保留相同的有效 token、监督 token 和 packing 边界；不要把 Swift 的原始对话 JSON 直接交给另一个默认模板再编码一次。先把这批张量落盘，独立于分布式训练比对。若使用视觉数据，还要传递图像网格和 patch 对应关系。

**3. 配置与启动。** 在自己的 `your_recipes/qwen35.py` 中定义 `qwen35_9b_text_sft()`，先创建 `ParallelismConfig(data_parallel_shard_degree=N)`，再用 `build_model_config("9B", parallelism=parallelism)` 构造与之匹配的模型配置，最后返回 `Trainer.Config`，填入 HF 初始权重路径、Swift 数据适配器、loss、优化器、激活重算、checkpoint 和短步数。这个顺序重要：模型的 `ShardingConfig` 要根据 recipe 的并行设置生成。TorchTitan 官方 Qwen3.5 文档提供模型实现，但没有把这些发布规格的训练 recipe 标为端到端验证；`your_recipes.qwen35` 是适配者创建的可导入 Python 模块。先以 `N=1` 完成参考对齐，再改为目标 FSDP 度数，并让 `NGPU` 等于并行度乘积。可先用 `--print-config` 检查最终配置，再真正启动。[TorchTitan 配置指南](https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/README.md) · [Qwen3.5 模型说明](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/qwen3_5/README.md)

```bash
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft ./run_train.sh --print-config
NGPU="$LOCAL_GPUS" MODULE=your_recipes.qwen35 CONFIG=qwen35_9b_text_sft ./run_train.sh
```

**4. 验收与优化。** 用 HF→Titan 权重映射覆盖率、每种层型的同输入前向与梯度、FSDP2 分片前后的全局结果、两步更新和分布式 checkpoint 恢复做精度验收。Qwen3.5 的 GDN 要查递推状态和文档边界，全注意力要查 RoPE、mask 与 packed 输入；不能只比最后一个 logit。速度从 data loader 等待、GDN 与全注意力 kernel、FSDP all-gather/reshard、激活重算和编译开销分别采样。若引入 TP/CP，再查 mesh 布局变换与通信重叠；若只是 FSDP2，先别把 TP 的 QKV 行切分规则套上去。

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

对于 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)，Transformers 已有 `qwen3` 模型类：配置在 `src/transformers/models/qwen3/configuration_qwen3.py`，逐层结构与前向在 `modeling_qwen3.py`。这个组合的“适配”主要是确认 HF 版本能按发布配置构图和加载、TRL 监督位置正确、LoRA 确实覆盖预期模块，以及 DeepSpeed 切分和保存可恢复。无需复制一套 Transformer 层。如果某个**真正的新架构**还未进入 Transformers，则先在对应模型包实现 `PretrainedConfig`、`PreTrainedModel` 和因果语言模型输出，让配置类的 `model_type` 与模型类的 `config_class` 对上，再注册到 `AutoConfig` / `AutoModelForCausalLM`。独立发布的自定义模型可通过 `register_for_auto_class()` 写入 `auto_map`；调用者加载远程代码前要固定并检查代码 revision。TRL 和 PEFT 不负责补齐缺失的网络计算。[Qwen3 模型层](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) · [Transformers 自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

**1. 确认模型与数据。** 先用 `AutoConfig`、tokenizer 和 `AutoModelForCausalLM` 在单卡装载发布权重，检查 missing/unexpected keys、共享词嵌入和一次前向。TRL 的 `SFTTrainer` 接对话数据时，检查 chat template 生成的角色边界、`<|im_end|>`、label mask 和截断位置。若目标是只训练 assistant 回复，要设置 `assistant_only_loss=True` 并验证模板生成了正确的 assistant token mask；默认的对话语言模型数据可能对整段文本计算 loss。PEFT 的 `LoraConfig` 要明确目标模块；`target_modules="all-linear"` 是一种覆盖策略，必须打印实际被包装的层，并确认输出头是否在预期范围内。[TRL SFT 指南](https://huggingface.co/docs/trl/sft_trainer) · [PEFT LoRA 配置](https://huggingface.co/docs/peft/package_reference/lora)

**2. 定义训练配置并启动。** 在 TRL 的 SFT 配置里放模型、数据、模板、序列长度、LoRA、batch 与学习率；在 `ds_zero2.json` 中选择 ZeRO 阶段和 BF16。下面的两卡、20 步命令用于展示配置关系，不代表推荐超参数；第 10 步的 checkpoint 可供恢复对照。`trl sft` 的具体参数名以所安装 TRL 版本的 `--help` 为准；也可在 Python 中构造 `SFTConfig`、`SFTTrainer` 和 `LoraConfig`。ZeRO-2 切优化器状态和梯度，不在这里重定义 QKV 等层的计算；模型仍放不下时再评估 ZeRO-3 的参数分片及其额外通信。[TRL CLI](https://github.com/huggingface/trl/blob/main/docs/source/clis.md) · [DeepSpeed ZeRO 指南](https://huggingface.co/docs/transformers/deepspeed)

```json
{
  "bf16": {"enabled": "auto"},
  "zero_optimization": {"stage": 2},
  "train_micro_batch_size_per_gpu": "auto",
  "gradient_accumulation_steps": "auto"
}
```

```bash
trl sft \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --dataset_name trl-lib/Capybara \
  --use_peft \
  --lora_target_modules all-linear \
  --assistant_only_loss true \
  --eos_token '<|im_end|>' \
  --deepspeed ds_zero2.json \
  --nproc_per_node 2 \
  --dtype bfloat16 \
  --bf16 true \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --max_steps 20 \
  --save_strategy steps \
  --save_steps 10 \
  --output_dir ./qwen3-sft
```

**3. 验收与优化。** 先比较模板编码和训练前 logits，再核对 LoRA 可训练参数清单、非零梯度、一次更新后的输出，以及禁用 adapter、启用 adapter、合并 adapter 三条路径。恢复测试要包含优化器、调度器和数据进度，不能只重新加载 adapter。速度先看有效 token 占比、padding/packing、data loader、注意力实现、ZeRO 通信和 CPU offload；小模型用 ZeRO-3 未必更快，选择哪一级要看显存压力与稳态测量。
