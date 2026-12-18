# 第 24 章 · 预训练与微调的新模型接入实战

接入新模型时，最早的问题常常出现在训练启动之前。权重文件能读入，张量形状也都对，但目标框架可能把门控权重当成另一条支路的权重。等到训练几千步再看 loss，很难从曲线上找到这次转换出了什么问题。本章从两条长度为 4 的样本开始，把差异定位到第一层 MLP，再用同一批数据检查预训练和监督微调各自的梯度与参数更新。

我们使用 [Qwen3 接入实验脚本](../labs/onboarding_qwen3.py)。脚本用 Hugging Face Transformers 构建缩小的 Qwen3，随机初始化后保存并重新读取 checkpoint。词表大小为 128，隐藏维度为 32，共有两层。目标实现逐层替换 MLP，其余模块沿用 Transformers。这个范围使我们可以在 CPU 上运行单进程和双进程实验。生产框架的数据模板、完整的模型并行和分布式续训将在对应步骤接上。

第 23 章给出了[新模型接入的验收顺序](adaptation.md#232-权重转换算子对齐与数值验收-sop)。本章先运行一个有意写错的转换器，再沿着数据流检查每个步骤。只需 CPU 就能完成这一组对照。后面用[训练栈 A](adaptation.md#233-三种训练栈的职责划分与接入案例)说明如何把同一套检查迁移到实际训练框架。

## 24.1 训练入口与样本契约

### Qwen3 参考模型与运行环境

从仓库根目录运行下面的命令。第一次运行需要安装依赖。模型权重由脚本在本地生成。

```bash
uv run --python 3.12 --with transformers==4.57.3 --with torch==2.9.1 \
  python labs/onboarding_qwen3.py
```

下面各段代码摘自完整脚本，按脚本中的变量名讲解。复现实验时直接运行上面的命令即可。

脚本使用 Python 3.12、PyTorch 2.9.1、Transformers 4.57.3，固定 `torch.manual_seed(7)` 并将 CPU 计算线程数设为 1。首次运行需要下载软件依赖，无需下载预训练权重。运行结束时应先看到一行 `swapped`，再看到 PT、SFT 各两步的核对结果。第一行中的非零误差来自有意交换的两块权重。

先看脚本里的 `make_reference()`。它固定了模型结构、注意力实现和本次用来核对结果的权重来源。这份能独立运行的实现是我们的***参考实现***。把同一份输入交给两种实现，逐层比较输出，就能找到第一处偏差。

```python
config = Qwen3Config(
    vocab_size=128, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    head_dim=8, tie_word_embeddings=False, use_cache=False,
    bos_token_id=1, eos_token_id=2,
)
with TemporaryDirectory() as folder:
    Qwen3ForCausalLM(config).save_pretrained(folder)
    reference = Qwen3ForCausalLM.from_pretrained(
        folder, attn_implementation="eager"
    ).train()
```

生产接入也从可重放的参考开始。把同一个 checkpoint 交给 Transformers 和目标框架，记录权重版本、模型配置、tokenizer 版本、模板、精度。先关闭 packing 和随机扰动，导出两边实际送入模型的一批数据。这样，比较 logits 前就能先排除输入差异。[Transformers v4.57.3 的 Qwen3 实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)

这里的 `vocab_size=128` 只用于固定 ID 的数值实验。真实分词器产生的 ID 可能超出这个范围。若要接入已发布的模型，应使用配套的配置、权重、分词器、对话模板，不能把生产样本直接交给这个缩小的词表。

### PT/CPT 与 SFT 样本契约

***样本契约***说明训练入口传给模型的张量各自代表什么。脚本已经给出两个样本的 token ID。预训练（PT）让所有能被前文预测的 token 参与损失。监督微调（SFT）的实验约定是前两个位置属于提示，后两个位置属于回答，其中 token `2` 表示结束。两种任务都把完整序列放进 `input_ids`。

```python
ids = torch.tensor([[11, 12, 42, 2], [13, 12, 88, 2]])

pt_labels = ids.clone()
sft_labels = ids.clone()
sft_labels[:, :2] = -100

for labels in (pt_labels, sft_labels):
    print(labels[:, 1:].tolist(), int((labels[:, 1:] != -100).sum()))
```

```text
[[12, 42, 2], [12, 88, 2]] 6
[[-100, 42, 2], [-100, 88, 2]] 4
```

为什么要看 `labels[:, 1:]`？位置 $t$ 的 logits 预测位置 $t+1$ 的 token。以第一条 SFT 样本为例，位置 1 读入提示中的 token `12`，它的 logits 用来预测位置 2 的 `42`。因此要保留的是 `labels[0, 2]`。位置 0 的 logits 对应目标 `-100`，损失函数跳过它。提示中的两个 token 仍供模型读取。这里的 `-100` 是损失函数的忽略标记，注意力能读到哪些位置由注意力掩码决定。[Transformers v4.57.3 因果语言模型损失](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py)

把原始文本接进来时，先用生产模板编码一句短文本或一轮对话，再打印 token、对应文本、位置、有效目标。检查截断是否删掉回答，末尾的结束 token 是否应该计入 loss。引入 padding 后，检查 padding 对应的注意力和损失掩码。引入 packing 后，再检查独立样本的注意力可见范围及边界处的训练目标。脚本里的固定 ID 使我们能单独验证位置对齐，实际模板产生的前缀和结束标记则要按模型版本检查。

以上两条样本各占一行，注意力自然不会跨行。若为了减少填充，把这八个位置放到同一行，段与段之间的边界就得显式给出。保持每个目标的预测位置不变，可以把两种布局作为彼此的对照。

沿用 [§18.1 的监督定义](finetuning.md#181-监督目标)，第 $t$ 行的 `logits[t]` 预测 `input_ids[t+1]`。因此，计算损失之前，标签需要相对于输入左移一次。这个操作可以在数据侧或模型内部完成。[图 24.2](#fig-24-2) 展示的是移位后的结果。

<span id="fig-24-2"></span>

[![图 24.2　两条各含 4 个 token 的独立样本打包后，PT/CPT 有 6 个有效预测目标。SFT 仅监督回答和结束符，共 4 个目标。](../figures/onb-pt-sft-packing-mask.svg)](../figures/onb-pt-sft-packing-mask.svg)

本书绘制 · SVG · [查看大图](../figures/onb-pt-sft-packing-mask.svg)

#### 打包后的注意力与位置编号

图中的两条样本 A、B 共用一个长度为 8 的序列。累计长度 `cu_seqlens = [0, 4, 8]` 表示 A 占位置 0～3，B 占位置 4～7。本例要求打包后与分别计算等价，因此 B 中的查询只能读取 B 的键和值。在这种配置下，需要向注意力内核传入分段边界或分块对角的因果掩码。

关闭 dropout，固定 B 的内容和位置编号，只替换 A 中的普通 token。即使某行不参与损失计算，其隐藏状态也可能被后续位置读取，因此还应单独扰动 A 的末位输入，同时保持分段信息不变。比较 B 的首个监督位置和其余有效位置的 logits，结果应与扰动前及 B 单独运行时一致。多模态样本还可以交换两张图片，核对图像占位符和视觉特征网格的对应关系。

本例中，B 在物理位置 4 处从位置编号 0 重新开始，使旋转位置编码（RoPE）采用与 B 单独运行时相同的位置。位置编号和注意力可见范围由不同的输入控制，重置位置编号本身不能阻止跨文档注意力。不同模型的[位置编号生成方式](https://github.com/modelscope/ms-swift/blob/826c877/swift/template/templates/glm.py#L440-L459)可能不同，验证时应检查模型实际收到的 `position_ids`。

#### 标签移位与有效监督位置验证

A 的结束符位于位置 3，应保留 `logits[2] → EOS_A`。第 3 行之后已经是另一条样本，因此应排除 `logits[3] → input_ids[4]`。屏蔽这一项时，使用哪个下标取决于接口约定。

| 标签约定 | 损失函数中的配对 | 排除从 A 到 B 的预测 |
| --- | --- | --- |
| 标签与输入对齐，如常见的 HF 因果语言模型接口 | `logits[:-1]` 与 `labels[1:]` | `labels[4] = -100` |
| 数据侧已移位，如图中的 Megatron 训练示例 | 预测行与同下标的标签和掩码配对 | `loss_mask[3] = 0` |

若用 `torch.roll` 循环左移，还要将 `loss_mask[7]` 置零，以免最后一行预测序列开头。PT/CPT 在每段中各有 3 个目标。SFT 只监督每段的回答和结束符，合计 4 个目标。如果截断使 B 丢失了结束符，SFT 的有效目标数就降到 3。

以下用同一串 token ID 比较监督范围。每个问题简化为一个 token，`12` 表示助手标记，`42` 和 `88` 是两条回答，`2` 表示结束符。实际训练时 PT 与 SFT 还可能使用不同模板。

```python
ids = [11, 12, 42, 2, 13, 12, 88, 2]
labels = [-100, -100, 42, 2, -100, -100, 88, 2]
pairs = [(i, y) for i, y in enumerate(labels[1:]) if y != -100]
print(pairs)
# [(1, 42), (2, 2), (5, 88), (6, 2)]
```

第一对 `(1, 42)` 表示模型根据截至位置 1 的前缀预测位置 2 的回答，第二对 `(2, 2)` 表示根据回答预测结束符。若直接枚举未移位的 `labels`，目标总数仍是 4，第一对却变成了 `(2, 42)`。此时第 2 行已经可以读取答案本身。

在仓库根目录运行 [`python labs/onboarding_tp.py`](../labs/onboarding_tp.py)。脚本按各段起止位置独立生成预测行与目标 ID 的配对，再与上面的 SFT 结果逐项比较。实际接入时，可在损失函数入口记录样本编号、预测行和目标 ID，检查标签是否恰好移位一次。

#### 跨微批和数据并行副本的损失归约

即使每一行的目标正确，汇总损失时仍可能改变各个 token 的权重。另取两个回答长度不同的样本，分别分给两个数据并行（DP）副本。第一个副本有 1 个有效目标，损失和为 2，第二个有 3 个，损失和为 3。

- 让每个目标等权，平均损失为 $(2+3)/(1+3)=1.25$。
- 先在副本内求均值再平均，结果为 $(2/1+3/3)/2=1.50$。此时第一个副本的单个目标获得了更大的权重。

如果训练目标是全局 token 等权，分母应包含本次更新中所有微批和副本的有效目标。假设梯度通信对两个副本求平均，且框架没有额外的微批缩放，则每个副本将局部损失和乘以 $2/4$ 后反向传播。通信再除以 2，每个目标的梯度权重就是 $1/4$。

一般地，设数据副本数为 $D$，全局有效目标数为 $N$。在没有其他缩放的条件下，梯度通信求平均时，局部损失和乘以 $D/N$。通信只求和时，乘以 $1/N$ 即可。若训练器或通信层已经做了缩放，要把这些系数一起计入。推导见[第 1 章](foundations.md#两-rank两-microbatch-的全局-token-mean)。

### 训练栈职责与调用入口

输入、标签、文档边界都已确定。把实验迁移到生产框架时，若分词后的 ID 已经不同，应先检查模板。若 ID 和标签相同，第一层输出仍然不同，就要检查配置映射和权重布局。

在 Megatron-SWIFT 中，可把下面两行分别保存到预训练和 SFT 的 JSONL 文件中，分别交给 `megatron pt` 和 `megatron sft`。预训练入口使用生成模板。SFT 需要再检查所选对话模板和 loss 配置怎样处理 assistant 内容及结束标记。单条记录适合检查编码，24.4 节的两步试跑需要准备足够的样本。[Megatron-SWIFT 4.2 Quick Start](https://swift.readthedocs.io/en/v4.2/Megatron-SWIFT/Quick-start.html) · [ms-swift 自定义数据集](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Customization/Custom-dataset.md) · [Mcore-Bridge](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Megatron-SWIFT/Mcore-Bridge.md)

```jsonl
{"messages":[{"role":"assistant","content":"月亮绕地球运行，地球绕太阳运行。"}]}
{"messages":[{"role":"user","content":"月亮绕什么运行？"},{"role":"assistant","content":"月亮绕地球运行。"}]}
```

[图 24.1](#fig-24-1) 展示了从原始样本到并行计算的三个环节。训练前端 `ms-swift` 负责准备数据，桥接层 `mcore-bridge` 根据配置构建模型并转换权重，Megatron Core 负责执行并行计算。出现偏差时，先找出哪一项中间结果与参考值不同，再检查生成它的代码。

<span id="fig-24-1"></span>

[![图 24.1　GLM-5.3-Flash 接入训练栈 A 时的职责划分。样本编码、权重映射和并行计算分别由哪些模块完成，以及各阶段需要对照的结果。](../figures/onb-three-repo-chain.svg)](../figures/onb-three-repo-chain.svg)

本书绘制 · SVG · [查看大图](../figures/onb-three-repo-chain.svg)

排查接入问题时，先确定哪个模块负责产生出错的中间结果。以 GLM-5.3-Flash 为例，HF 配置中的 `model_type` 是 `glm5_next`。模型同时使用线性注意力（Kimi Delta Attention，KDA）、稀疏或全注意力、混合专家（MoE）、多 token 预测（MTP）。可以从 [Swift 接入 PR #10131](https://github.com/modelscope/ms-swift/pull/10131) 和 [Bridge 接入 PR #194](https://github.com/modelscope/mcore-bridge/pull/194/files) 了解前端和桥接层分别为这个模型增加了哪些支持。

| 模块 | 相关接口 | 应优先核对的结果 |
| --- | --- | --- |
| `ms-swift` 编码样本并启动训练 | `ModelMeta`、对话模板、处理器（processor）、`megatron pt`、`megatron sft` | 角色标记、结束符、图像占位顺序、token ID、位置编号、监督范围 |
| `mcore-bridge` 构建模型并转换权重 | HF `config.json`、[模型加载器与权重转换器](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L596) | 各层的类型、全局层号、参数名、投影矩阵行序、专家编号 |
| Megatron Core 执行并行计算和梯度同步 | `GPTModel`、`ColumnParallelLinear`、`RowParallelLinear`、专家派发与合并、梯度归约、`torch_dist` 检查点 | 固定输入和权重后的中间激活、梯度、通信顺序、更新后的训练状态 |

#### 代码版本与模型加载验证

记录复现实验所需的模型版本、启动命令、固定样本、参考输出。本例沿着 [Swift 训练入口](https://github.com/modelscope/ms-swift/blob/826c877/swift/megatron/trainers/base.py#L204-L208) 和 [Bridge 权重加载代码](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L596) 追踪模型加载过程。两个链接均指向本例使用的源码版本。复现时还需记录 Megatron Core 的版本。在各节点的训练进程内执行以下代码，确认 Python 解释器和三个模块的实际加载路径。若进程加载了环境中安装的旧包，修改工作目录中的源码就不会生效。

```python
import sys
import swift
import mcore_bridge
import megatron.core

print(sys.executable)
for module in (swift, mcore_bridge, megatron.core):
    print(module.__name__, module.__file__)
```

本例中，PT 和 CPT 使用 `megatron pt`，对文档内的后续 token 计算损失。SFT 使用 `megatron sft`，先按对话模板编码，再按本例的设置只监督助手回答和结束符。两种入口可以共用模型构建与权重映射代码。

第一行是当前 Python 解释器的路径，接下来三行是各模块的名称和文件路径。例如，若修改的是工作目录里的 Swift，输出却指向 `site-packages/swift/__init__.py`，应先核实进程是否加载了预期的源码。

**构建模型与加载权重是两个步骤。** 打开 Swift 的 [`swift/megatron/trainers/base.py`](https://github.com/modelscope/ms-swift/blob/826c877/swift/megatron/trainers/base.py#L196-L212)。在 `prepare_model` 中，`get_mcore_model` 根据配置创建本进程负责的模型。此时即使层数和形状都正确，参数也可能仍是初始化时的值。接下来要按权重来源检查两个不同的入口。

- **从 HF 权重开始训练。** 当 `args.mcore_model is None` 时，`_prepare_peft_model` 调用 `self.bridge.load_weights(models, args.model_dir)`。在调用后抽取第一层的一个投影矩阵，按分片规则与源文件逐行比较，再核对固定样本的首层输出。
- **从原生检查点续训。** 按[§23.3 的示例](adaptation.md#233-三种训练栈的职责划分与接入案例)用 `--mcore_model` 指定检查点，并设置 `--finetune false`。训练器在 [`_load_checkpoint`](https://github.com/modelscope/ms-swift/blob/826c877/swift/megatron/trainers/base.py#L118-L128) 中调用 `load_mcore_checkpoint`。记录恢复后的迭代号和已消费样本数 `consumed_train_samples`，供 §24.3 核对下一批数据。

若模型要求冻结视觉编码器或索引器，可在一次更新前后逐元素比较冻结参数。同时选择一个梯度非零的可训练参数作对照，确认其数值确实发生了变化。学习率为零的预热步骤无法区分这两种情况。

[Bridge 的 GLM 对照测试](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/tests/test_glm5_next.py#L699-L742)用小模型分别检查权重导出和梯度。前者能发现导出时遗漏的参数，后者能发现前向结果接近时仍存在的导数偏差。两个测试都没有使用 SFT 的回答掩码，仍需单独检查真实训练样本的监督范围。

:::fold Lab · 在 mcore-bridge 中复核 GLM 的两项 CUDA 测试
以下命令在 `mcore-bridge` 仓库的 `89633e2` 版本根目录执行。需要支持 BF16 的 CUDA 设备、NCCL、包含 `glm5_next` 的 Transformers，以及具备混合层接口并应用了配套补丁的 Megatron-LM。可对照 [Bridge 的依赖检查](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L57-L82) 区分缺少接口与缺少补丁两类错误。使用单进程环境，保持 `GLM5_PARALLEL_TEST` 未设置。

```bash
python -m pytest -q -rs \
  tests/test_glm5_next.py::test_glm5_cuda_forward_and_checkpoint_parity \
  tests/test_glm5_next.py::test_glm5_bf16_forward_and_gradient_parity
```

1. 第一项对比两端的 logits，随后将模型导出为 HF 权重。测试先比较参数名集合，再逐个比较张量，还单独检查 `A_log` 等参数是否保持 FP32。
2. 第二项将 BF16 模型的 logits 转成 FP32，以所有元素的平方均值作为损失。反向传播后，测试把 HF 中 `q_proj.weight` 的梯度与 KDA 的 `in_proj.weight.grad.chunk(3)[0]` 比较，还检查了跨层连接和稀疏注意力中的两组梯度。

检查输出中的 `passed` 和 `skipped` 数量。若 [CUDA 不可用或进程数不符](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/tests/test_glm5_next.py#L162-L177)，测试可能被跳过。即使两项都通过，也只验证了这组小模型和输入。
:::

#### 模型注册与权重映射流程

假设新模型沿用已有的分词器和模板，只将一部分注意力层替换为线性注意力。此时可以先选取包含两种层的最小子图，按照[模型注册入口](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L718)逐项检查。

| 代码位置 | 检查内容 | 验证方法 |
| --- | --- | --- |
| `register_model` | 模型类型与加载器的对应关系 | 核对 `Glm5NextLoader` 和 `Glm5NextBridge` 的类名与源文件 |
| [`get_transformer_layer_spec`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L619-L715) | 不同类型的层在模型中的位置 | 按全局层号列出期望层型，在各流水线阶段对照实际模块 |
| [`_set_layer_attn`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L495-L503) | 不同注意力层的转换方法 | 各选一层 KDA 和稀疏注意力（DSA），记录参数名及实际调用的转换函数 |
| `_set_kda_state` | 查询投影矩阵的第 0 行 | 在分片前和本地拼接后记录行号与数值，用单位向量检查投影输出 |

实际跟踪时，可在 [`_set_layer_state`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L508-L521) 记录 `layer_idx` 和映射结果 `(hf_idx, branch, symbol)`。本例将一个 HF 块拆成注意力和前馈两个子层。这两个子层的 `layer_idx` 不同，读取权重时却对应同一个 `hf_idx`。若只有专家层加载失败，先核对前馈分支的标记是否为 `E`，再查各个专家的参数名。

一份源权重可能对应多个分片，因此不能只比较参数名的数量。为每个源参数记录目标参数名、切分轴、全局区间、逆变换。遇到缺失的参数名时，先核对它是否为共享参数的别名。新增参数应有初始化记录，应从源权重加载却没有映射的参数则应触发报错。

另一个可参考的实例是 [Megatron-SWIFT 4.6 的 MiniMax 接入教程](https://swift.readthedocs.io/zh-cn/v4.6/Megatron-SWIFT/Custom-Model.html)。在比较初次转换结果后，至少执行一次非零更新，再核对导出的权重。否则，即使导出程序读取的是初始权重，也可能通过检查。

### 小结

- 两个入口先核对实际 batch。检查逐位置的目标以及有效目标数可以找到移位、截断和监督范围的问题。
- 用同一份 checkpoint 和同一批张量建立 Transformers 对照，之后才有条件检查目标框架的权重与计算。
- 打包必须保持段内注意力和监督边界。损失归约按本次更新的有效目标计数，并计入数据并行组的梯度缩放。

### 问：把回答的第一个 token 设为忽略标签，会漏掉哪一项监督？

第一条样本的回答从位置 2 开始。若误用 `labels[:, :3] = -100`，第一条样本还会训练哪个目标？

只剩位置 3 的 token `2`，由位置 2 的 logits 预测。位置 2 的 token `42` 仍是输入，但它对应的监督被删掉。两条样本总共剩 2 个有效目标。

### 问：去掉第二条样本的结束标记监督，移位前后分别要改哪个位置？

保持图 24.2 的八个输入不变，把 B 的结束标记从监督中去掉。分别列出未移位标签和已移位掩码要改的下标。改变 A 的末词还会影响 B 吗？

改 `labels[7]` 或 `loss_mask[6]`，按接口二选一。有效目标剩三个。只改 A 的末词时，段间隔离正确的 B 不应变化。若预测有变，检查注意力边界及跨段持久状态。

## 24.2 模型构建与权重分片

确认两个实现使用相同的输入和预测目标后，固定这批数据，开始检查模型。分布式训练会将同一份逻辑权重切分到不同进程。验证时，需要先确定每个进程持有的全局参数，再核对这些参数在本地张量中的排列顺序。

### SwiGLU 的通道映射与张量并行

先只替换 MLP。对一个行向量 $x\in\mathbb{R}^{1\times h}$，记门控、上投影和下投影权重为 $W_g,W_u\in\mathbb{R}^{m\times h}$ 和 $W_d\in\mathbb{R}^{h\times m}$。PyTorch 的线性层使用 $xW^\top$。因此 Qwen3 的 ***SwiGLU*** MLP 输出是

$$
y = \bigl[\operatorname{SiLU}(xW_g^\top)\odot(xW_u^\top)\bigr]W_d^\top.
$$

其中 $\odot$ 表示逐元素乘法。第 $j$ 个中间通道同时用到 $W_g$ 的第 $j$ 行、$W_u$ 的第 $j$ 行和 $W_d$ 的第 $j$ 列。这样就能决定怎样做***张量并行***（TP）。把中间通道分给两个 rank，每个 rank 取一组相同的 $j$，独立算出它对 $y$ 的贡献，最后相加。[Transformers v4.57.3 的 Qwen3 MLP](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py) · [Megatron Core 张量并行层](https://docs.nvidia.com/megatron-core/developer-guide/0.20.0/apidocs/core/core.tensor_parallel.layers.html)

实验的 $h=32$、$m=64$。每个 rank 各取 32 行 gate、32 行 up、32 列 down。将本 rank 的 gate 和 up 按这个顺序拼起来，得到形状为 $(64,32)$ 的权重，通过一次线性运算得到两条支路的投影。

```python
def split(mlp, rank, broken):
    gate = mlp.gate_proj.weight.chunk(2, dim=0)[rank]
    up = mlp.up_proj.weight.chunk(2, dim=0)[rank]
    down = mlp.down_proj.weight.chunk(2, dim=1)[rank]
    return torch.cat((up, gate) if broken else (gate, up)), down

# ParallelMLP.forward 中一个分片的计算
gate, up = F.linear(x, fused).chunk(2, dim=-1)
part = F.linear(F.silu(gate) * up, down)
```

这里的 `rank` 是 TP 组内的编号。记 $J_r$ 为分给进程 $r$ 的通道集合，把 $\mathbf W_g,\mathbf W_u$ 的行和 $\mathbf W_d$ 的列分别限制在 $J_r$ 上。设门控与上投影的逐元素乘积为 $\mathbf z$，下投影中第 $k$ 个输出分量为

$$y_k=\sum_{j=1}^m z_j(W_d)_{kj}=\sum_r\underbrace{\sum_{j\in J_r}z_j(W_d)_{kj}}_{y_{r,k}}.$$

这正是脚本里 `parts` 的含义。每片先算出一个宽度仍为 32 的局部输出，最后按元素求和。若误用拼接，输出宽度就变成 64。更难发现的错误发生在求和之前。

现在把 `broken` 设为真。权重形状完全相同。如果导出器也按 `up, gate` 拆开，导入和导出仍能逐元素往返。实际执行时，前向第一块会送进 SiLU。于是实现算成了 $\operatorname{SiLU}(xW_u^\top)\odot(xW_g^\top)$。逐元素乘法可以交换，SiLU 施加在哪个操作数上却会改变结果。取 $h=m=1$、$x=1$、$W_g=1$、$W_u=2$、$W_d=1$，正确输出约为 $1.4621$，交换后约为 $1.7616$。

脚本用前向钩子取出参考模型第一层 MLP 的真实输入 $x$，再把这一模一样的 $x$ 交给两份 MLP。最大绝对误差直接来自这次替换。

```text
swapped: round_trip=OK first_mlp_max_error=5.449e-04
```

检查生产权重时，除了把分片重新拼回去，还要用目标算子执行一次前向计算，检查目标实现从哪一段取 gate。若完整模型的 logits 已经不同，就先比较第一层注意力和 MLP 的输出，找到最先偏离参考的模块，再查看该模块的权重布局。

#### 分片输出与输入梯度的归约

在单进程实验中，两个分片的 `part` 直接相加。双进程时，每个 rank 只计算自己的 `part`，用一次 `all_reduce` 得到相同的完整 $y$。设各 rank 的前向输入都是 $x$，局部输出为 $y_r=f_r(x)$。因为 $y=\sum_r y_r$，从这个完整输出传回的上游梯度 $g=\partial L/\partial y$ 原样传给每个 $y_r$。另一方面，每个分片对 $x$ 产生一项梯度，需再求和才能得到完整的 $\partial L/\partial x$。

| 脚本中的算子 | 前向计算 | 反向计算 |
| --- | --- | --- |
| `CopyToTP` | 将同一份输入交给本地分片 | 对各分片的输入梯度求和 |
| `SumFromTP` | 对分片输出求和 | 原样返回上游梯度 |

这个实验的两个 rank 都计算同一个完整 loss。若在 `SumFromTP.backward()` 中再归约，上游梯度就被算了两次。第 24.3 节的参数梯度检查能捕捉这种前向完全一致的错误。

***进程组***限定一次通信有哪些 rank 参加。实验只有一组 TP，默认组恰好满足条件。再加上***数据并行***（DP）时，各模型副本分别读取不同样本。设 TP=2、DP=2，取 TP 组 `{0,1}` 和 `{2,3}`，DP 组 `{0,2}` 和 `{1,3}`。此时需要在各自的 TP 组内合成 MLP 输出，跨 DP 副本同步的是同一参数分片的梯度。沿用全局组会把不同样本的 MLP 输出相加。生产实现从框架取得 TP 组和组内 rank，并把同一个组传给切片逻辑与通信算子。

将局部计算写成 $\mathbf y_r=f_r(\mathbf x)$。由 $\mathbf y=\sum_r\mathbf y_r$，传给每一片的梯度都是同一个 $\mathbf g=\nabla_{\mathbf y}\mathcal L$。将梯度按列向量表示，若 $\mathbf J_r$ 为 $f_r$ 对输入的雅可比矩阵，链式法则给出

$$\nabla_{\mathbf y_r}\mathcal L=\mathbf g,\qquad \nabla_{\mathbf x}\mathcal L=\sum_r \mathbf J_r^\top\mathbf g.$$

因此在双进程分支中，`SumFromTP` 只在前向归约，`CopyToTP` 只在反向归约。两者都使用同一组进程。

:::fold Lab · 两个自定义求导操作
```python
class CopyToTP(torch.autograd.Function):
    """The replicated input receives a gradient contribution from each shard."""
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        total = grad.contiguous().clone()
        dist.all_reduce(total)
        return total


class SumFromTP(torch.autograd.Function):
    """Each rank evaluates the same loss. Do not sum its gradient a second time."""
    @staticmethod
    def forward(ctx, x):
        total = x.clone()
        dist.all_reduce(total)
        return total

    @staticmethod
    def backward(ctx, grad):
        return grad
```

可以先在单进程模式下运行。此时两片在同一个计算图里，PyTorch 会自动累加共享输入的梯度。双进程中两个局部计算图相互独立，所以需要显式归约。脚本只在整个作业恰好是一个 TP 组时使用默认进程组。
:::

### 权重分片与本地行号

两个分片的形状完全相同，装入的却可能是不同通道的权重。要核对某个通道，先从全局编号找出负责它的进程和本地行号。

#### 全局通道与本地行号

设一个线性层有 4 个输出通道，按顺序均分给两个张量并行（TP）进程。通道从 0 编号。对通道 3 计算 `divmod(3, 2)` 得到商 1、余数 1，说明它位于 TP 组内编号为 1 的进程，本地行号为 1。

分布式进程的编号称为 **rank**。上面的商是组内 rank。若模型还使用流水线并行（PP），必须先确定该层所属的流水线阶段，才能把组内编号转换成全局 rank。

#### 8 卡集群中稠密层与专家层的进程分组

假设一个模型有 8 层，层号为 0～7，其中两层各有 4 个专家。每张 GPU 对应一个进程，全局 rank 记为 R0～R7。图 24.3 采用 PP 坐标变化最慢的编号顺序（PP-last）。同一进程在稠密层和专家层中承担的任务不同。

- **稠密层**采用 `TP=2, DP=2, PP=2, CP=1`。张量并行坐标 $t$、数据副本 $d$、流水线阶段 $p$ 各取 0 或 1，全局 rank 为 $t+2d+4p$。这里没有沿序列切分输入。
- **专家层**采用 `ETP=2, EP=2, PP=2`。专家内张量并行（ETP）坐标 $u$、专家并行（EP）坐标 $e$、流水线阶段 $p$ 也各取 0 或 1，全局 rank 为 $u+2e+4p$。这三个维度已经用完 8 个进程，每个专家只有一份数据并行副本。

<span id="fig-24-3"></span>

[![图 24.3　8 卡并行配置下的进程分组。稠密层和专家层共用流水线阶段划分，但阶段内部的通信组不同。](../figures/onb-parallel-coords-8gpu.svg)](../figures/onb-parallel-coords-8gpu.svg)

本书绘制 · SVG · [查看大图](../figures/onb-parallel-coords-8gpu.svg)

以全局第 6 层、通道 3、数据副本 0 的稠密权重为例。每个流水线阶段负责 4 层，因此第 6 层在阶段 1，本地层号是 2。通道 3 属于 TP 组内的进程 1，本地行号是 1。由[图 24.3](#fig-24-3) 的编号规则可得，全局 rank 为 $1+2\times0+4\times1=5$。这行权重应位于 R5，另一个数据副本在 R7 的相同本地位置。

再看阶段 1 中的专家层。R5 和 R7 的专家内张量并行坐标都为 1，专家并行坐标却分别为 0 和 1。它们持有不同专家的参数。若沿用稠密层的检查方法，要求两边的权重相同，就会把正确的专家分片误判为副本不同步。

更改编号规则后，物理编号相同的进程可能承担不同任务。例如，若数据副本坐标变化最慢（DP-last），映射改为 $t+2p+4d$，按固定顺序 `(t, d, p)` 记录坐标，R2 就从 `(0, 1, 0)` 变为 `(0, 0, 1)`。因此，比较日志时应先从 `parallel_state` 读取实际的通信组成员。

全局批大小也取决于分组。假设每个数据副本累积 3 个微批，每个微批有 2 条样本，两个数据副本共处理 2 × 3 × 2 = 12 条样本。两个流水线阶段处理的是同一批样本的不同层，样本数只计算一次。

层类型同样由全局层号决定。另设一个更深的混合注意力模型，全局层号能被 4 整除的层采用全注意力，其余层采用线性注意力。若第二个阶段从全局第 10 层开始，其本地第 0 层应采用线性注意力。连续分层时，先用 `global_idx = stage_offset + local_idx` 恢复全局层号，再判断 `global_idx % 4 == 0`。这里 10 除以 4 余 2，误用本地编号 0 则会构建全注意力层。只检查隐藏维度无法发现这一错误。

#### SwiGLU 门控行配对与分支连续布局

确定了参数所属的进程，还要核对本地行序。以[第 23 章的分片实例](adaptation.md#权重分片实例先确定坐标再确定存储顺序)为基础，我们先分析前馈层的两路投影，再考察注意力层的头分组。两种布局见[图 24.4](#fig-24-4)。

下面换用 [`onboarding_tp.py`](../labs/onboarding_tp.py) 的小矩阵。Qwen3 实验交换了两个分支的位置。这个实验保持两个分支的先后顺序，却把「先切通道再拼接」误写成「先拼接再连续切片」。两种错误都可以通过往返检查。

<span id="fig-24-4"></span>

[![图 24.4　SwiGLU 中同一通道的门控投影与上投影需要配对，GQA 中的查询头需要与对应的键值头配对。分片后即使张量形状正确，配对仍可能出错。](../figures/onb-weight-sharding-contract.svg)](../figures/onb-weight-sharding-contract.svg)

本书绘制 · SVG · [查看大图](../figures/onb-weight-sharding-contract.svg)

设输入维度为 3，中间层有 4 个通道，两个无偏置的投影矩阵 `gate` 和 `up` 的形状均为 `[4, 3]`。第 $i$ 个通道先对门控分支的输出应用 SiLU，再与上投影分支的同号输出相乘。记两个矩阵的第 $i$ 行为 $g_i$ 和 $u_i$，则该通道的输出为

$$h_i=\operatorname{SiLU}(g_i x)\,(u_i x).$$

假设本地算子将权重的前一半解释为门控分支，后一半解释为上投影分支。要在本地计算 $h_i$，两行就要分配到同一个进程，并在各自分支中占据相同的位置。

| 本地权重的构造方式 | R0 本地行序 | R1 本地行序 |
| --- | --- | --- |
| 先按通道配对，在本地拼接两路投影 | `g0, g1, u0, u1` | `g2, g3, u2, u3` |
| 将完整的 `[gate; up]` 沿行对半切分 | `g0, g1, g2, g3` | `u0, u1, u2, u3` |

两种布局在每个进程上都得到形状为 `[4, 3]` 的矩阵。但第二种布局中，R0 把 `g2` 当成了 `u0`。按[图 24.4A](#fig-24-4)，取输入 $x=[1,0,0]^\top$，两路投影矩阵的首列分别为 `[1, 2, 3, 4]` 和 `[10, 20, 30, 40]`。此时第 0 个通道本应计算 $\operatorname{SiLU}(1)\times10$，错误分片却得到 $\operatorname{SiLU}(1)\times3$。

接下来用下投影矩阵 `down` 将 4 个通道映射回 3 维。设首行为 `[1, 2, 3, 4]`，其余行全零。正确分片下，R0 计算 $h_0+2h_1\approx77.7744$，R1 计算 $3h_2+4h_3\approx885.6838$。两项在 TP 组内求和，得到与单进程参考实现一致的首个输出分量 963.4582。

若导入时直接对半切分，导出时再依次拼接，原始权重仍可逐元素恢复。往返验证检查的是两个转换能否相互抵消，独立的前向验证才能检查算子是否按预期使用了各行。

#### 双进程分片与梯度验证

用未经分片的 `gate` 和 `up` 直接计算参考输出，可以避免参考实现和并行实现共用同一处切分错误。再将两个进程的局部结果相加，与参考输出逐项比较。两种切分都能还原原始权重，但错误切分会使首个输出分量从 963.4582 变成 4116.2451。

:::fold Lab · 用单进程和双进程复现分片错误
在仓库根目录执行下面的命令。第一条在一个进程内分别计算两个分片，第二条通过 Gloo 在本机启动两个 CPU 进程。

```bash
python labs/onboarding_tp.py
python -m torch.distributed.run --standalone --nproc-per-node=2 labs/onboarding_tp.py
```

脚本将 `gate` 和 `up` 除首列外的元素设为零。两种运行方式中，进程 0 均应输出以下结果。`roundtrip` 表示未执行参数更新时，导出的权重与源权重逐元素相等。`y[0]` 是首个输出分量，`dx[0]` 是损失对首个输入分量的导数。

```text
broken=False roundtrip=True y[0]=963.4582 dx[0]=2027.4911
broken=True roundtrip=True y[0]=4116.2451 dx[0]=8236.8485
```

对比两行的 `dx[0]`，错误切分也改变了输入梯度。如果只比较 `roundtrip`，两种错误都无法发现。
:::

实验用最终输出的首个分量作为损失。每个进程贡献一个局部结果 $y_r$，总损失为 $L=y_0[0]+y_1[0]$，因此两个局部输出的上游梯度都是 `[1, 0, 0]`。同一输入参与两项计算，所以输入梯度需要求和。每个分片中的参数只参与其中一项，因此在这个 TP 组内保留各自的参数梯度即可。

脚本先在各进程上对局部首分量反向传播，再用 [Gloo 的 `all_reduce`](https://docs.pytorch.org/docs/stable/distributed.html) 分别对输出和输入梯度求和。这里显式计算局部梯度，不依赖通信操作自动求导。

:::fold 推导 · 验证首个输入分量的梯度
将首个输入分量记为 $z$，第 $i$ 个通道的 `gate`、`up` 首列元素和 `down` 系数分别记为 $a_i,b_i,c_i$。第一个输出为 $\sum_i c_i\,\operatorname{SiLU}(a_i z)b_i z$。对乘积求导，在 $z=1$ 处有

$$
\frac{\partial L}{\partial z}
=\sum_i c_i b_i\big[\operatorname{SiLU}(a_i)+a_i\operatorname{SiLU}'(a_i)\big].
$$

向量 $a$ 和 $c$ 都是 `[1, 2, 3, 4]`，且 $b_i=10a_i$。代入后得到 2027.4911。

若只想检查通道归属，可以清空梯度，单独取 $h_0$ 为损失。此时 R0 的两个投影矩阵中都只有第 0 行第 0 列的梯度非零，R1 没有梯度贡献。将同一全局层移到另一流水线阶段再做一次检查，可以验证层号映射。
:::

:::fold 算例 · BF16 舍入可能掩盖分支互换
设两路权重分别为对角矩阵 $\operatorname{diag}(10,20)$ 和 $\operatorname{diag}(31,47)$。输入 `[1, 0]` 时，第一个通道的正确结果约为 309.9859，交换两路权重后约为 310.0000。二者舍入到 BF16 都是 310。

换用 `[-1, 0]`，正确结果约为 0.0141，交换后约为 $1.1\times10^{-11}$。也可以直接比较激活函数之前的投影值，确定是哪一路发生了变化。
:::

#### GQA 与 KDA 的投影映射验证

***分组查询注意力***（GQA）把多个查询头分给同一组键和值头。实验配置有 4 个查询头和 2 个键值头，头维度为 8。第 0、1 个查询头读第 0 个键值头，第 2、3 个查询头读第 1 个键值头。若目标实现把完整的查询组切给不同的 rank，这个配置可恰好让两边各拿一组。以下用 PyTorch 权重的行号核对归属。

| TP rank | 查询头 | 键值头 | `q_proj` 行范围 | `k_proj` 和 `v_proj` 行范围 |
| --- | --- | --- | --- | --- |
| 0 | 0、1 | 0 | `[0:16]` | `[0:8]` |
| 1 | 2、3 | 1 | `[16:32]` | `[8:16]` |

假如先按 `[Q 的全部行, K 的全部行, V 的全部行]` 拼接，再平均切成两块，第一块的 32 行全是 Q。这个错误和 gate、up 交换一样，能通过形状检查。目标算子若要求每组内部按 `[Q 组, K 头, V 头]` 排列，应先依据上表取出各组，再按目标布局拼接。输出投影 `o_proj` 的列也跟着对应的查询头走。

此处给出了检查注意力分片的办法，脚本仍执行 Transformers 的注意力。真正替换时，先在固定输入上对照分头后的 Q、K、V，再检查 Q/K 归一化、RoPE 及输出投影。更高的 TP 度数下，键值头数可能少于 TP rank 数，须核对目标实现的支持条件及其键值头共享规则。[Transformers v4.57.3 的 Qwen3Attention](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3/modeling_qwen3.py)

为了识别每个头的来源，可以用***哨兵值***，即在测试权重中预先写入的可区分标记。按[图 24.4B](#fig-24-4)，在 4 个查询头的首列写入 10～13，在键头写入 20、21，在值头写入 30、31。输入首个单位向量，读出投影结果。
- 按 `[Q, K, V]` 顺序观察时，R0 应得到 `[10, 11, 20, 30]`，R1 应得到 `[12, 13, 21, 31]`。若算子按组交错存放，先按实际布局列出期望顺序。
- 每个头有多个通道时，可以在 FP32 测试中用 `1000 × 投影编号 + 10 × 头号 + 通道号` 编码。设 Q、K、V 分别编号 1、2、3，每个头有 4 个通道，头号和通道号从 0 开始。标记 1023 就表示 Q 的 2 号头的 3 号通道。扩大头数或通道数时要适当增大各项的间距，并确认转换精度后标记仍互异。再在非对角位置设置不对称标记，用其他单位向量检查是否误转置。

[GLM 的 KDA 转换代码](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L469)也先确定各路投影的归属，再按本地算子的要求拼接。导入完整权重时，`_set_kda_state` 对 Q、K、V 分别调用 `_split_tp`，沿第 0 维取出各自的本地行，再用 `torch.cat(parts, dim=0)` 拼入 `in_proj`。三路短卷积权重也按相同规则拼入 `conv1d`。导出时先用 `chunk(3, dim=0)` 拆开三路，再分别收集各进程的分片。

[图 24.4B](#fig-24-4) 中的 4∶2∶2 是 GQA 示例的头数比例，KDA 的分片宽度要按其自身配置核对。

#### 专家映射、共享词表与补齐槽

权重分片控制了每个进程读取哪些参数。有些参数还涉及动态路由、跨阶段共享或词表补齐，单独比较投影输出无法覆盖这些情况。

**专家映射。** 设 `ETP=1, EP=2`。固定路由，让两个 token 都只选择全局专家 E3，检查派发后的逐专家计数。E3 应收到两行有效输入，其余专家都应为零。若通信缓冲区经过补齐，应排除填充行。再让一个 token 以 0.25 和 0.75 的权重选择 E0 和 E3。若专家输出分别为 2 和 6，加权合并后应得到 5。给定单位上游梯度，两路专家输出收到的梯度应分别为 0.25 和 0.75。

**共享词嵌入与输出头（Tied Embeddings）。** 两份权重在加载时相等，更新后是否仍然相等？让输入查表和输出投影产生不同的梯度贡献，比较一次更新前后的参数。同一进程内，共享参数应只在优化器中登记一次，并累加两路梯度。若参数分别保存在流水线的首尾阶段，还需核对更新前的梯度同步，以及更新后、恢复后两份权重的一致性。

**词表并行交叉熵。** 按词表切分输出时，每个进程只保存一部分词表。以 [Megatron Core 的 `vocab_parallel_cross_entropy`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ops/loss/cross_entropy.py)为例，`target_mask` 用于判断目标 ID 是否在当前进程负责的区间 `[vocab_start, vocab_end)`。若 ID 在区间外，该进程将 `target_mask` 置为真，跳过目标项的提取。这个标记与控制某个位置是否参与训练的 `loss_mask` 作用不同。

设 R0 负责 ID 0～2，R1 负责 ID 3～5，目标为 4。只有 R1 用本地下标 `4 - 3 = 1` 提取目标分数，但两个进程的 logits 都要参与 softmax 归一化。若六个分数均为零，且不启用标签平滑，目标的概率是 $1/6$。R1 上目标项的梯度为 $1/6-1=-5/6$，其余五项各为 $1/6$。以此为对照，分别改变目标 ID 和词表大小。

- **忽略位置。** 若 6 个 logits 都是零，目标为 `-100`，且未启用标签平滑，各进程都找不到对应的目标项。这条实现路径在应用损失掩码前仍产生 $\ln 6$ 的损失，每个 logit 的梯度为 $1/6$。训练器需同时从损失和有效目标数中排除该位置。辅助预测头也需要自己的掩码。
- **补齐词表。** 若 5 个真实类别补齐到 6 行，目标是一个真实类别，所有 logits 仍为零。若第 6 行参与 softmax 归一化，目标概率就从 $1/5$ 降为 $1/6$，损失从 $\ln5$ 变为 $\ln6$，补齐行也会收到 $1/6$ 的梯度。对照两端损失前，要先核对是否将补齐行排除在归一化之外。详细推导见[附录 R](reference.md#手算分片词表的损失梯度与标签归属)。

### Qwen Flash-Next 并行约束

前面的例子沿通道或专家维度切分参数。长序列训练还可能通过***上下文并行***（CP）将同一条序列分给多个进程。这样一来，后一段序列所依赖的历史信息可能保存在另一个进程中。

以 [Qwen Flash-Next 的混合架构](qwen.md#522-从-qwen-到-qwen38)为例，不同子层需要的历史信息不同。下面列出三种实现方式及各自的适用条件。

| 子层 | 计算所需的历史信息 | 一种 CP 实现 |
| --- | --- | --- |
| 稀疏注意力（QSA） | 候选历史块的键和值 | 保留本地查询，通过 AllGather 收集完整 KV，反向归约后取回本地 KV 梯度。注意汇集时的显存峰值 |
| 门控 DeltaNet（GDN） | 前面位置累积的递推状态 | 用 All-to-All 将序列分片转换成头分片，各进程计算完整序列后做逆交换。无法均分头时，可汇集全序列、重复计算再切片 |
| PLE 的 n-gram 查表与短卷积 | 相邻位置的输入。短卷积需要的历史跨度为（核宽 − 1）× 扩张率 | 关闭序列并行（SP）且所需历史不超过本地分片长度时，可交换相邻分片的边界数据（halo）和对应梯度。否则可汇集全序列 |

**用同一条序列检查跨分片依赖。** 设 `CP=2`，R0 保存位置 0～3，R1 保存位置 4～7。先让两段属于同一篇文档，再将位置 4 改为新文档的起点。比较两次实验中位置 3 对位置 4 的影响。

1. 对 QSA，固定候选集合包含位置 0～4，关闭注意力 dropout 和其他分数偏置。只检查单个头对 V 加权求和的结果，取值位置在门控和输出投影之前。将 Q、K、V 置零，只给位置 3 的 V 的一个通道加 1。同一文档内，位置 4 对这五个位置的得分相同，该通道输出应为 $1/5$。若文档间隔离，输出应为零。
2. 对 GDN，为不同头设置不同衰减率，逐头比较单进程与并行结果。核对交换后的逻辑头号、序列顺序和逆交换的目标进程，并检查新文档起点是否重置了递推状态。
3. 对短卷积，取核宽 3、扩张率 1，只让前一位置的系数为 1，其余为零。给位置 3 的输入加 1，同一文档内位置 4 的卷积输出也应增加 1。若位置 4 是新文档的起点，输出应保持不变。

采用等长连续分片时，物理序列长度应能被 CP 并行度整除。采用 GDN 头交换时，还要核对头数或各投影段的通道宽度能否均分。若同时使用 PP，确认各阶段没有重复切分已经分片的序列，且文档边界完整传递到每一层。详见[§8.2 上下文并行](model-parallel.md#82-上下文并行与长序列注意力)。

补齐后还要区分逻辑长度与物理存储位置。[Bridge 的打包测试](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/tests/test_glm5_next.py#L488-L499)给出两段各含 2 个有效 token 的样本。每段补齐到 3 个位置后，`cu_seqlens_q` 为 `[0, 2, 4]`，而 `cu_seqlens_q_padded` 为 `[0, 3, 6]`。按物理位置取第二段时应从下标 3 开始。若从 2 开始，就会把第一段的填充位读入第二段。

### MTP 目标、权重与阶段归属

主实验只有下一 token 的损失。若待接入的模型还使用***多 token 预测***（MTP），先从同一批样本列出更远的目标，再映射新增的权重。设某路输出在位置 $t$ 预测 $x_{t+k}$。若 batch 中的 labels 仍按原始 token 位置保存，就取 `labels[:, k:]` 与该路的 `logits[:, :-k]` 对齐。沿用第一条 SFT 样本，$k=1$ 时头两个目标分别为 `-100` 和 `42`，$k=2$ 时位置 0、1 的目标分别为 `42` 和 `2`。这个对照只规定损失的位置。分支使用哪些中间状态和 token embedding，由模型结构决定。

生产接入时还要核对新增权重以及共享的 embedding 或输出层归属流水线并行（PP）的哪个 stage。先比较各路目标数和 loss，再比较加权后的总 loss。若启用 packing，检查预测目标仍落在同一文档内。若启用上下文并行（CP），分片边界处的后续 token 或掩码可能需要从相邻 rank 取得。[Megatron Core 的 MTP 实现](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_token_prediction.py)

现在将两条样本打包，仍然要求主头和辅助头的预测都不跨越文档边界。图 24.5 用同一组全局下标标出了两路监督。

<span id="fig-24-5"></span>

[![图 24.5　左图比较主头和辅助头的有效预测位置。右图展示减少主干层数后，辅助头参数在源文件和目标模型中的位置。](../figures/onb-mtp-mask-and-stage.svg)](../figures/onb-mtp-mask-and-stage.svg)

本书绘制 · SVG · [查看大图](../figures/onb-mtp-mask-and-stage.svg)

**各预测头的有效位置。** 将两段文档 `[甲1, 甲2, 甲3]` 和 `[乙1, 乙2]` 打包，按[图 24.5](#fig-24-5) 分别列出预测关系。

| 预测头 | 有效预测 | 按预测行排列的掩码 | 有效目标数 |
| --- | --- | --- | ---: |
| 主头 | 甲1→甲2、甲2→甲3、乙1→乙2 | `[1, 1, 0, 1, 0]` | 3 |
| 辅助头 | 甲1→甲3 | `[1, 0, 0, 0, 0]` | 1 |

只改动「甲3」的 token ID，主头在「甲2」处和辅助头在「甲1」处的目标应同步变化，乙文档的所有目标保持不变。若按头分别取平均，两个损失和的分母分别为 3 和 1。此时总损失为 $\mathcal L_{\text{main}}+\lambda\mathcal L_{\text{MTP}}$，辅助头权重由 [`mtp_loss_scaling_factor`](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/multi_token_prediction.md#related-arguments) 控制。检查归一化时，应核对实际参与反向传播的损失及其分母。

**减少层数后的源参数名。** 假设源模型有 45 个主干块，首个辅助头保存在 `layers.45`。为缩小实验规模，只保留 5 个主干块。此时目标模型将辅助头编号为 5，但原始文件中的 `layers.5` 仍是主干块。

[本例的转换器](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L537-L590)中，一个 HF 块对应两个混合子层。转换器按 `self.config.num_layers // 2 + layer_idx` 生成参数名。若直接将配置改为 10 个子层，首个辅助头就会读取第 5 块。

以 `model.language_model.layers.45.eh_proj.weight` 为例。可以在抽取小模型时将它显式改名为 `model.language_model.layers.5.eh_proj.weight`，也可以由加载器单独记录源主干深度，始终从第 45 块读取。导出小模型时，再按导出的主干深度 5 写回参数名。若整个参数名前缀缺失，该版本在非适配器加载路径上还可能随机初始化。因此应将加载后的 `eh_proj.weight` 与源文件中的对应张量逐项比较。

**只包含 MTP 的流水线阶段。** 末阶段可能没有主干层。以 [Megatron Core v0.18.0 的 `GPTModel`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/models/gpt/gpt_model.py#L149-L166) 为例，`pre_process` 或 `mtp_process` 为真时都会创建词嵌入。因此，即使末阶段的主干层列表为空，也要核对该阶段的嵌入权重。用微批编号对齐上一阶段传来的隐藏状态和本阶段的输入，再检查辅助损失的梯度能否传到共享权重和主干。

关闭 MTP 后，确认训练器不再创建和更新辅助参数，损失中只保留主头的贡献。对本例的完整模型，Bridge 在 [`mtp_num_layers=0` 时过滤第 45 块的辅助参数](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/tests/test_glm5_next.py#L502-L522)，第 44 块的主干参数仍须正常加载。

到这里，我们已经确定了固定样本、每个预测头的目标和各进程应持有的权重。保留下表中的记录，就可以用相同的输入和参数对照两个实现的计算结果。

| 检查项目 | 固定与记录项 | 用于复核的结果 |
| --- | --- | --- |
| **模型与代码环境** | HF revision、safetensors 索引、HF `model_type`、Swift/Bridge 注册名、`ms-swift` / `mcore-bridge` / `Megatron Core` commit 与进程内 `__file__` | 模型文件清单、实际加载的模块路径和参数名映射 |
| **样本与监督契约** | PT/SFT 入口、训练与冻结参数、模板、tokenizer/processor、`position_ids` 与 `cu_seqlens` | 对同一样本，分别记录参考实现和训练器的 `input_ids`、`position_ids`、`labels`、有效目标数、跨段隔离测试结果 |
| **层图与权重分片** | 全局层号→层型表、本地 PP/VPP 层号、SwiGLU/QKV/KDA 槽位、专家编号、tied 参数、MTP 深度映射 | 逐层映射表、哨兵值分片检查、独立参考前向、不更新直接导出结果 |
| **并行范围说明** | 明确列出已验证与待验证的 TP/SP/PP/VPP/CP/EP/FSDP 组合、精度与序列长度 | 每新增一个并行轴补一份单轴验证记录 |

### 小结

- SwiGLU 按中间通道切分 gate、up 的行和 down 的列。权重往返一致无法保证前向计算一致。
- GQA 以查询组核对头的归属。MTP 要分别核对每条预测支路的目标和 loss。
- 通信的参与者由进程组确定。对应的梯度归约方向可从 $y=\sum_r f_r(x)$ 推出。
- 流水线分组决定层的归属，专家并行分组决定专家的归属。局部偏移量应能反查全局层号和通道号。

### 问：四个 rank 的输出形状相同，为什么只能在 TP 组内求和？

假设 TP 组为 `{0,1}` 和 `{2,3}`，两个 DP 副本读入不同的样本。请按样本列出可以相加的 rank。

每个局部输出都是隐藏维度为 $h$ 的贡献，但只对产生它的那批样本有意义。rank 0 的贡献应和 rank 1 的贡献合成，跨 DP 副本要等到反向时归约对应参数分片的梯度。

### 问：模型层迁到另一个流水线阶段后，通道编号和本地行号会变吗？

让第 6 层、通道 3 从 R5 迁到另一个流水线阶段，TP 和 DP 坐标保持不变。在本章 8 卡编号下，它应落到哪里？哪些检查应依然相同？

阶段从 1 变为 0，得到 R1。本地行仍是 1，本地层号要按新的层表查。保持全局层号、逻辑输入和权重不变时，该层的参考输出与全局参数梯度应在容差内相同。

## 24.3 数值对齐、回归与断点恢复

参数映射正确后，两个实现仍可能因梯度归约、优化器更新或检查点恢复方式不同而产生偏差。沿用[第 23 章的验收顺序](adaptation.md#232-权重转换算子对齐与数值验收-sop)，先比较单步计算，再比较连续两步，最后在两步之间插入一次保存和恢复。每次都记录最早出现差异的张量及其位置。

### Qwen3 的两步更新对照

脚本把两个 MLP 都换成并行实现，注意力、嵌入层、归一化层、输出投影保持原样。为防止参考模型与待测模型共享可训练参数，先复制整份模型，再替换每一层的 MLP。

```python
def convert(reference, distributed, broken=False):
    model = copy.deepcopy(reference)
    for layer in model.model.layers:
        layer.mlp = ParallelMLP(layer.mlp, distributed, broken)
    return model
```

每轮比较前，两边分别清空梯度。以下代码中，`a` 是独立的参考模型，`b` 是按正确顺序转换的模型，两个优化器都使用学习率 0.1 的 SGD。两个模型读取相同的 `ids` 与 `labels`，各自计算 logits 与 loss。我们已经在 24.1 节数过有效目标，可以显式计算一次交叉熵，核对模型内部完成的移位。

```python
expected, actual = [m(input_ids=ids, labels=labels) for m in (a, b)]
manual = F.cross_entropy(
    expected.logits[:, :-1].reshape(-1, 128),
    labels[:, 1:].reshape(-1),
)
torch.testing.assert_close(manual, expected.loss)
torch.testing.assert_close(actual.logits, expected.logits, rtol=1e-4, atol=1e-6)
torch.testing.assert_close(actual.loss, expected.loss)
expected.loss.backward()
actual.loss.backward()
check_parameters(a, b, gradients=True)
for opt in optimizers:
    opt.step()
check_parameters(a, b, gradients=False)
```

`check_parameters()` 按参数的计算语义对齐张量。普通参数按名称直接比较。对 MLP 分片，先把目标框架的 `fc1` 沿第 0 维拆回 gate、up，再到参考模型取出对应的行。对 `fc2` 则取参考模型的对应列。例如 `fc1` 的第一半梯度应当与下列切片一致。

```python
actual_gate_grad, _ = target_layer.mlp.fc1[i].grad.chunk(2, dim=0)
expected_gate_grad = reference_layer.mlp.gate_proj.weight.grad.chunk(2, dim=0)[rank]
torch.testing.assert_close(actual_gate_grad, expected_gate_grad, rtol=1e-4, atol=1e-6)
```

第一次反向覆盖了 TP 的梯度归约。更新后再跑一遍，让第二步前向读到刚更新的参数。预训练和 SFT 每次都从同一组初始权重起跑。下面是本章的 CPU 实测输出。loss 是该步更新前的值。

```text
PT step=1 targets=6 loss=4.863265 logits/grad/weights=OK
PT step=2 targets=6 loss=4.307654 logits/grad/weights=OK
SFT step=1 targets=4 loss=4.826433 logits/grad/weights=OK
SFT step=2 targets=4 loss=4.085986 logits/grad/weights=OK
```

***数值对齐***应记录第一个超出容差的量。若 logits 已经不同，比较中间激活。若只有 loss 不同，检查目标移位、有效目标数和归一化。比如两个 microbatch 分别有 1 个、3 个有效目标，就应把它们的损失和相加后除以 4，分别求平均再等权相加会把第一批的单个目标算重。若前向结果全部对齐，梯度从某一层起变成 2 倍，可以回看哪次归约重复累加了相同的上游量。若梯度也对齐，参数更新才出现差异，检查更新步、学习率、梯度裁剪、优化器状态。CPU FP32 容差直接服务于本实验。切换 BF16 或融合算子后，再用固定样本和高精度对照确定新条件的容差。

上面的断言按每个参数的逻辑分片比较。脚本中的 `rtol=1e-4` 和 `atol=1e-6` 用于本实验的 FP32 对照。不同平台上末位数字可能变化。迁移到 BF16 或更大的模型时，怎样区分正常舍入与权重映射错误？

### 逐级验收与容差校准

若在同一次实验中同时改变并行配置、计算精度和重算策略，观察到的差异就难以归因。[图 24.6](#fig-24-6) 给出从 CPU 到多机训练的五个验证阶段。每个阶段内尽量一次只改变一个条件。若验证失败，使用最近一次通过的配置作对照。

<span id="fig-24-6"></span>

[![图 24.6　从 CPU 参考计算到目标多机配置的五个验证阶段。图中列出了各阶段应比较的结果和仍需验证的范围。](../figures/onb-progressive-ladder.svg)](../figures/onb-progressive-ladder.svg)

本书绘制 · SVG · [查看大图](../figures/onb-progressive-ladder.svg)

| 验证阶段 | 固定条件 | 主要比较内容 | 后续仍需验证 |
| --- | --- | --- | --- |
| 0　CPU | 线性层算例和发布权重清单 | 参数名、数据类型、监督范围、哨兵值、FP64 前向、梯度、一次 SGD 更新、零步导出 | GPU 内核、低精度舍入、跨卡通信 |
| 1　单卡或最小子图 | 保留实际宽度，覆盖各类层和 MTP | 两端逐层激活、logits、损失、输入与参数梯度、连续两步更新、重复运行的波动 | 跨进程分片与通信 |
| 2　少量 GPU | 逻辑权重和全局批次不变，分别测试 `TP=2`、`CP=2`、`PP=2`、`EP=2`，再与 `TP=2` 开启 SP 的结果对照 | 还原到全局坐标后的输出与梯度、文档边界、空专家、复制参数 | 多种并行方式的组合 |
| 3　完整模型 | 在能容纳完整权重的最小配置上恢复全部层 | 多步参数增量、检查点恢复后第一批的更新、完整 HF 权重导出 | 目标序列长度和跨机通信 |
| 4　目标多机配置 | 正式数据、序列长度、并行度、精度、重算策略 | 先比较短程损失、梯度范数和复制参数，再测稳态吞吐与显存峰值 | 改动融合算子或计算精度后需重新检查数值 |

**单卡无法容纳完整模型时**，可以选取发布权重中的完整层，保留原始宽度。若只保留权重矩阵的前几行，点积、归一化和注意力分布都可能改变。存在跨层依赖时，还需保留产生和使用中间状态的层，例如 [CSA2 的生产层与消费层](deepseek.md#csa2-的生产层消费层与搜索范围)。使用真实输入和跨层状态，先对照子图的前向结果、输入梯度和参数梯度。子图仍超过单卡容量时，可在能容纳它的最少设备上建立参考。

选择少卡配置时还要检查框架的约束。例如，[§23.3 中的 MoE 模型](adaptation.md#233-三种训练栈的职责划分与接入案例)在指定版本上启用多路 TP 时也要开启 SP。此时可先用稠密层子图比较 `TP=2` 下关闭和开启 SP 的结果，再用 `TP=2` 且开启 SP 的配置验证 MoE。记录每次实际运行的组合，避免将子图的结论直接推广到完整模型。

**确定误差容限前**，先将分片还原到相同的逻辑坐标。比较时区分以下三种情况。

1. 本应有限的张量中出现 `NaN` 或 `Inf` 时，记录第一个异常位置，停止对该张量计算汇总误差。
2. token ID、位置编号、损失掩码、权重行号应逐元素一致。对于 MoE，若输入的路由分数和并列处理规则相同，Top-k 索引也应一致。若两端分别计算路由分数，接近并列的候选可能因舍入而交换次序，应同时记录分数、索引和最终输出的变化。
3. 对浮点张量同时记录最大绝对误差和相对 $L_2$ 误差。前者检查误差最大的单个元素，后者衡量整个张量相对于参考值的偏差。

例如，参考输出为 $R=[3,4]$，候选输出为 $C=[3,4.01]$。最大绝对误差 $\max_i |C_i-R_i|$ 为 0.01。差值向量的长度为 0.01，参考向量的长度为 5，因此相对误差 $\|C-R\|_2/\|R\|_2$ 为 0.002，即 0.2%。若参考张量全为零，相对误差没有定义，应记为 `N/A`，只比较绝对误差。

确定容差时，先固定精度、输入和随机状态，让两个实现各自重复运行，记录同一实现的波动。再比较改变归约顺序前后的误差。FP64、BF16 和 FP8 的舍入误差不同，应分别校准。保留最大误差所在的全局下标，才能从异常元素追到对应的进程和权重行。

#### 单卡到两卡列并行手算

下面用同一组数值连接阶段 0 和阶段 2。设线性层为 $Y=XW$，矩阵 $W$ 的每一列对应一个输出特征。取非对称权重，即使误转置后形状不变，也能从输出发现差异。

$$
X=\begin{bmatrix}1&2\\3&4\end{bmatrix},\quad
W=\begin{bmatrix}2&0\\1&3\end{bmatrix},\quad
Y=XW=\begin{bmatrix}4&6\\10&12\end{bmatrix}.
$$

只对第二个 token 的两个输出求和，得到损失 $L=10+12=22$。第一行不参与损失计算，因此输出梯度的第一行为零。由矩阵乘法的求导规则可得

$$
dY=\begin{bmatrix}0&0\\1&1\end{bmatrix},\quad
dX=dY\,W^\top=\begin{bmatrix}0&0\\2&4\end{bmatrix},\quad
dW=X^\top dY=\begin{bmatrix}3&3\\4&4\end{bmatrix}.
$$

PyTorch 的 `Linear.weight` 存储的是 $W^\top$。以学习率 0.1 执行一步 SGD，两行权重的增量均为 `[-0.3, -0.4]`。可在仓库根目录运行 [`python labs/onboarding_linear_sgd.py`](../labs/onboarding_linear_sgd.py) 核对上述结果。

:::fold Lab · 用 PyTorch 验证线性层的梯度和参数更新
以下代码在 CPU 上使用 FP64。脚本正常退出表示前向、输入梯度、权重梯度、更新量的断言全部通过。

```python
import torch

x = torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64, requires_grad=True)
w = x.new_tensor([[2., 0.], [1., 3.]])
layer = torch.nn.Linear(2, 2, bias=False, dtype=x.dtype)
with torch.no_grad():
    layer.weight.copy_(w.T)
before = layer.weight.detach().clone()

y = layer(x)
loss = y[1].sum()
torch.testing.assert_close(y, x.new_tensor([[4., 6.], [10., 12.]]))
loss.backward()
torch.testing.assert_close(x.grad, x.new_tensor([[0., 0.], [2., 4.]]))
torch.testing.assert_close(layer.weight.grad, x.new_tensor([[3., 4.], [3., 4.]]))

torch.optim.SGD(layer.parameters(), lr=0.1).step()
torch.testing.assert_close(
    layer.weight.detach() - before, x.new_tensor([[-0.3, -0.4], [-0.3, -0.4]])
)
```

:::

接着按输出特征将 $W$ 分为两列，两个进程都读取完整的 $X$。下表给出两卡列并行的手算结果。

| 进程 | 持有的权重列 | 局部输出列 | 对第二个 token 输入梯度的贡献 |
| --- | --- | --- | --- |
| R0 | `[2, 1]` | `[4, 10]` | `[2, 1]` |
| R1 | `[0, 3]` | `[6, 12]` | `[0, 3]` |

前向时沿输出特征维拼接两列，即可还原 $Y$。反向时在 TP 组内对输入梯度执行 AllReduce SUM，得到第二行 `[2, 4]`。权重梯度分别对应两列，无须在该组内求和。如果局部输出正确，拼接后却不一致，先检查列序。若完整输出一致但输入梯度偏小，可分别检查两项贡献和归约结果。

### 训练框架中的数值回归案例

上例中，改变参与损失计算的行或遗漏一次梯度归约，都可能使参数更新出错。下面的两起公开案例分别涉及辅助头的损失掩码和复制参数的梯度同步。[图 24.7](#fig-24-7) 列出了故障现象和修复后的验证范围。

<span id="fig-24-7"></span>

[![图 24.7　GLM-5.3-Flash 的 MTP 掩码缺失与日志重复归一化，以及 Qwen3.5 在张量并行和序列并行下的 LoRA 参数不一致。](../figures/onb-bug-forensics-cases.svg)](../figures/onb-bug-forensics-cases.svg)

本书绘制 · SVG · [查看大图](../figures/onb-bug-forensics-cases.svg)

#### GLM-5.3-Flash MTP 掩码缺失

在 GLM-5.3-Flash 的 SFT 任务中开启 MTP 后，开发者发现梯度异常，而日志中的辅助损失却很小。[问题报告 #10686](https://github.com/modelscope/ms-swift/issues/10686) 和[修复记录 #10687](https://github.com/modelscope/ms-swift/pull/10687#experiment-results) 描述了两个独立问题。

1. **反向传播使用了错误的监督范围。** 调用 `process_mtp_loss` 时漏传了 `loss_mask`，辅助头使用了全 1 掩码。回忆 §24.2 的词表并行交叉熵示例。对于有效目标，交叉熵对 logits 的梯度为 $p-y$，其中 $p$ 是预测概率，$y$ 是目标的独热向量。在这条实现路径中，忽略位置没有进程扣除目标项。若再缺少损失掩码，该位置就会保留整个概率向量 $p$ 作为梯度，而预期梯度应为零。提问和填充位置因而也可能影响主干更新。
2. **日志额外缩小了损失值。** 统计代码将已按 token 平均的辅助损失又除以 `num_microbatches * n_steps`。只修复日志，仍无法纠正反向传播中的错误。

修复同时补传了掩码并移除了多余的除法。公开记录包含故障日志和修复后的单元测试。若要验证完整 GPU 训练，还需固定同一批 SFT 样本，分别开关 MTP，检查每个位置的梯度贡献和多步训练结果。

#### Qwen3.5 的 LoRA 复制参数同步

[mcore-bridge PR #173](https://github.com/modelscope/mcore-bridge/pull/173#observed) 记录了另一种情况。Qwen3.5 使用 `TP=4` 和序列并行（SP）进行 LoRA 微调。训练 3 步后，四个进程中本应相同的 `lora_B` 出现了差异，报告中的四个观测值分别为 `0 / 0 / 0 / 0.007745`。导出程序只读取 rank 0，因此导出的对应权重仍为零。

§24.2 中，分片权重的梯度可以保存在本地。排查 LoRA 时，要分别查明 `lora_A` 和 `lora_B` 的哪些维度被切分，哪些参数在 TP 组内**复制**。本例中，SP 将部分激活沿序列维分配给不同进程，复制的因子在各进程上处理不同的序列片段。每个副本只能计算局部梯度，更新前还需对各片段的贡献求和。受影响的参数缺少 SP 同步标记，导致各进程直接用局部梯度更新了副本。

补充同步标记并在 TP 组内求和后，第 3 步的四份参数恢复一致。若要进一步确定差异是否在第 1 步就已消失，可以在第一次梯度归约完成后、优化器更新前比较四份梯度。对于按行或列切分的因子，应按全局行列号拼接后再与参考梯度比较。

### 优化器状态与多步数值一致性

第 1 步计算损失时，优化器还没有更新参数。即使两套实现的首步损失相同，随后计算的梯度或参数增量也可能不同。固定下一批输入和随机状态后，这些差异可能到第 2 步前向时才反映在损失上。

对于前面的 SGD 算例，固定学习率后，参数增量与梯度成正比。换用 AdamW 后，接近零的梯度也可能产生较大的更新。设两条路径的初始权重相同，首步一阶矩和二阶矩都为零，忽略权重衰减。经过偏差校正，首步参数增量为

$$
\Delta \theta_1 = -\eta \cdot \frac{g}{|g| + \epsilon}.
$$

其中，$\Delta\theta_1$ 是首次更新后的参数值减去初始值，$\eta$ 是学习率，$g$ 是该参数的梯度，$\epsilon$ 是防止分母为零的稳定项。

令 $\epsilon=10^{-8}$。假设同一个标量参数在参考实现与并行实现中的梯度分别为 $+10^{-8}$ 和 $-10^{-8}$。二者的绝对误差为 $2\times10^{-8}$，只检查 `atol=1e-4` 时会通过。但相对于参考梯度，其误差为 200%。

代入上式，参考实现的参数增量为 $-0.5\eta$，并行实现为 $+0.5\eta$。两条路径在第一次更新后就相差一个学习率。比较第二次前向时，可以让两端加载同一份更新后的权重，以判断差异是否由上一步更新引入。

:::flow 第二次前向结果超出容差时的复查步骤
保存首步状态｜记录裁剪前后的梯度、Adam 的一阶矩、二阶矩、步数、更新后权重 > 固定第二次前向的输入｜两端加载相同权重，恢复相同随机状态，读取相同的第二批数据 > 比较前向结果｜若偏差消失，检查首步更新量。若仍有偏差，定位最早出现差异的算子 > 比较完整更新｜恢复同一份优化器状态和数据游标，再比较第二次更新
:::

对于 MoE，还需检查没有收到 token 的专家。若某个专家首步没有参与计算，归约后其梯度可能是 `None`，也可能是全零张量。[PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) 会跳过梯度为 `None` 的参数。显式零梯度仍可触发步数更新、动量衰减以及已启用的权重衰减。若两端处理方式不同，这个专家下一次收到 token 时，参数或优化器状态可能已经不同。

### 连续运行与断点恢复

两步都跑通后，把同样的检查用在***断点恢复***上。第一步更新后保存检查点。一条分支继续训练，另一条分支重新创建模型和优化器，加载检查点后执行相同的第二步。确认两个分支读到相同的下一批数据，随后比较 loss、学习率和最终权重。如果换成无动量 SGD、固定学习率和同一批输入，缺少许多训练状态也可能碰巧通过。下面用带动量的 SGD、会改变学习率的调度器，以及由随机数生成器采样的输入来做这个试验。

在仓库根目录运行 [Qwen3 断点恢复实验](../labs/onboarding_qwen3_resume.py)。它导入前一个实验的 `convert` 与 `make_reference`。本例使用单进程模拟两片 MLP，数据由 CPU 随机生成。

```bash
uv run --python 3.12 --with transformers==4.57.3 --with torch==2.9.1 \
  python labs/onboarding_qwen3_resume.py
```

第一步使用学习率 0.1，步末将学习率减半。第二步更新前，调度器和优化器都应给出 0.05。以下是脚本恢复状态的关键部分。

```python
restored, restored_opt, restored_sched = make_training()
state = torch.load(path, weights_only=True)
restored.load_state_dict(state["model"])
restored_opt.load_state_dict(state["optimizer"])
restored_sched.load_state_dict(state["scheduler"])
torch.set_rng_state(state["rng"])
if drop_momentum:
    for slot in restored_opt.state.values():
        slot.pop("momentum_buffer", None)
assert restored_opt.param_groups[0]["lr"] == 0.05
actual_ids, actual_loss = train_step(restored, restored_opt, restored_sched)
```

```text
resume: batch/loss/lr/weights=OK
no momentum: batch/loss/lr=OK max_weight_error=2.546e-02
```

两行都读到了相同的第二批数据。设两步梯度为 $\mathbf g_1,\mathbf g_2$，动量系数为 0.9。连续训练时第二步的更新方向为 $0.9\mathbf g_1+\mathbf g_2$。若只丢掉动量，更新方向就变成 $\mathbf g_2$。两次更新后的权重相差 $0.05\times0.9\mathbf g_1$，虽然更新前的损失完全相同。

构造新模型会消耗随机数，所以在重建对象、加载状态后恢复 RNG。第二步的 loss 在更新前计算。即使忘了加载动量，恢复分支也能用同一批数据得到相同的 loss，差异要到参数更新后才看得出来。

真实训练还要恢复采样器和数据游标、各 rank 的 RNG、梯度缩放器等用到的状态，并从完整优化器步后的 checkpoint 重放。先测试相同拓扑下的续训，再按 checkpoint 格式和优化器状态的重分片能力测试拓扑变更。以 Megatron-SWIFT 4.2 为例，全参数训练保存用于续训的 checkpoint 时启用优化器和 RNG 保存，恢复时使用 `--mcore_model` 及 `--finetune false --no_load_optim false --no_load_rng false`。另行导出的 safetensors 适合加载模型权重。数据续接则要检查所用数据管道，例如该版本文档注明 streaming 数据集不支持跳过已消费数据。[Megatron-SWIFT 4.2 checkpoint 参数](https://swift.readthedocs.io/en/v4.2/Megatron-SWIFT/Command-line-parameters.html#megatron-parameters) · [Megatron Core 分布式 checkpoint](https://docs.nvidia.com/megatron-core/developer-guide/0.18.1/api-guide/core/dist_checkpointing.html)

#### AdamW 状态与数据游标

第二步的计算依赖第一步留下的状态。训练在两步之间中断时，恢复过程也必须重建这些状态。按照[第 23 章的恢复方法](adaptation.md#所有组合都按同一顺序验收)，从相同的模型和数据顺序出发，比较两条训练路径。

- **连续运行**。连续完成 4 次更新，记录第 4 批的输入、损失、梯度、参数增量。
- **断点恢复**。第 3 次更新后保存检查点，在新进程中恢复训练，使用同一批数据执行第 4 次更新。

先核对加载后的模型权重、优化器的一阶矩、二阶矩、步数 `step`、学习率调度器、随机数生成器（RNG）状态。再检查数据游标，即下一批应从哪个样本的哪个位置开始读取。第 4 批的 token ID 和有效目标数一致后，再比较这一步的损失、梯度和参数增量。

<span id="fig-24-8"></span>

[![图 24.8　比较连续训练和断点恢复后的第 4 次更新。下半部分展示优化器步数缺失的后果和逐位一致的恢复案例。](../figures/onb-checkpoint-resume-diff.svg)](../figures/onb-checkpoint-resume-diff.svg)

本书绘制 · SVG · [查看大图](../figures/onb-checkpoint-resume-diff.svg)

[图 24.8](#fig-24-8) 下半部分给出了两项公开记录。

- [Plumbline](https://arxiv.org/abs/2611.13393) 的 [§4.2.2](https://arxiv.org/html/2611.13393v1#S4.SS2.SSS2.Px5) 报告，GLM-5.3-Flash 将优化器状态卸载到 CPU 后，恢复时遗漏了优化器步数。这改变了 Adam 的偏差校正因子。恢复后的损失相对连续训练偏离 3.7%，而无中断重复运行的最大波动为 0.02%。
- [NVIDIA 的 Megatron Core 实验](https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/) 展示了连续训练和恢复训练逐位一致的条件。除了保存完整训练状态，实验还保持并行拓扑、样本顺序、容器环境、CUDA、cuDNN、NCCL、PyTorch、Transformer Engine 的版本一致。

如果重启时因扩缩容改变了 TP/PP/EP/DP 度数，需要按 [Megatron Core 分布式优化器 checkpoint 格式文档](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing#distributed-optimizer-checkpoint-formats) 另做一次跨拓扑恢复测试，核对参数和优化器分片重映射回全局坐标后是否一致。

#### 断点恢复后的训练连续性验证

为了分别观察数据游标、随机状态和优化器步数的影响，我们用两个标量权重做一次恢复实验。每批只有一个向量。给向量加入少量高斯噪声，模拟随机数据增强，然后用加噪后的输入 $x$ 计算损失 $(w^\top x-1)^2/2$。

完整恢复时，第 4 步的参数增量与连续训练完全一致。若只将 AdamW 的步数清零，第 4 步的损失仍为 1.88136739，参数增量的最大绝对差却达到 0.01247308。

:::fold Lab · 比较三种恢复错误最早出现的位置
在仓库根目录运行 [`python labs/onboarding_resume.py`](../labs/onboarding_resume.py)。脚本在第 3 次优化器和学习率调度器更新后、读取第 4 批之前保存检查点。原进程继续完成第 4 步，另一个进程从同一份文件重建训练状态。每次只改变一项。下表给出 CPU、FP64 下的一次结果，随机数和末位小数可能随环境变化。

脚本从 `[0.25, -0.5]` 开始训练，初始学习率为 0.05，每两次更新后减半。第 3 步结束时，保存的 `cursor=3` 指向下标为 3 的第 4 批。正确恢复后，加噪前的向量为 `[-2, 1]`，本次更新使用的学习率为 0.025。先核对这两个值，再比较加噪后的输入、梯度和参数增量。

| 恢复时的改动 | 读到的批次 | 更新前损失 | 本步计算最早出现差异的位置 | 参数增量的最大绝对差 |
| --- | ---: | ---: | --- | ---: |
| 完整恢复 | 4 | 1.88136739 | 无 | 0 |
| 只把 AdamW 步数清零 | 4 | 1.88136739 | 参数增量 | 0.01247308 |
| 换随机种子 | 4 | 1.91683589 | 加噪后的输入 | 0.00062373 |
| 游标退一格 | 3 | 0.01626053 | 样本编号 | 0.01243860 |
:::

只将 AdamW 步数清零时，第 4 批输入和更新前的权重都没有改变，所以损失和梯度相同。差异出现在优化器更新时。以 $\beta_1=0.9$ 为例，正确的一阶矩校正分母是 $1-0.9^4=0.3439$，步数清零后却变成 $1-0.9=0.1$。已有的一阶矩被保留，却按第一次更新进行校正。对二阶矩，若 $\beta_2=0.999$，正确的校正分母为 $1-0.999^4\approx0.003994$，清零后为 0.001。两项校正对更新量的影响不同，因为二阶矩在分母中还要开平方。

若将数据游标回退一批，恢复后的损失反而降到约 0.0163。此时进程重新读取第 3 批，却使用了原本为第 4 步生成的噪声。与第 3 步相比，加噪后的输入已经改变，不能仅凭损失下降就断定模型记住了这批数据。实际的数据加载器可能打乱样本顺序、按进程分片或提前读取数据。若预取队列中还有两批，直接从文件读取位置恢复就可能跳过这两批。应记录训练已经使用的样本，并逐项核对恢复后首批的样本 ID、文档内偏移和打包边界。

本实验只涉及一个 CPU 随机源和一份优化器状态。多卡训练还需逐进程恢复随机状态，核对参数和优化器矩的分片。所有必要文件都可读之后才能将检查点标记为完整。可以在保存过程中中断一次训练，验证重启时能否回退到上一份完整检查点。

> 将检查点用于[第 25 章的 RL 训练](rl-onboarding.md#252-两轮训练与权重发布闭环)时，保留对应的权重版本、对话模板和固定样本，供生成端核对[工具调用中的动作预测位置](agent-rollout.md#区分模型能读的内容和要学的动作)。

### 小结

- 逐步对齐输入、logits、损失、梯度、更新后的权重，按首次偏离的位置定位故障。
- 恢复成功要通过下一批数据和下一次更新的对照。只检查加载完成或更新前的 loss 会漏掉动量等状态。
- 权重分片、激活、梯度、更新量应在统一的全局布局下比较，容差需要结合精度和参考实现的误差确定。

### 问：恢复训练时丢失了优化器状态，哪项检查会最先失败？

恢复前清空 `state["optimizer"]["state"]`，保留优化器参数组里的学习率。哪项比较会首先报错？

下一批数据、更新前的 loss 和学习率仍相等。第二步更新用到的动量发生变化，因此最终权重比较首先报错。

### 问：只把优化器里的学习率减半，调度器的日志能反映这次变化吗？

在恢复脚本里只把优化器参数组的学习率减半，调度器状态保持不动。日志里的损失、梯度、学习率、参数增量中，哪一项最早暴露问题？

更新前读取参数组就能看到学习率不符。相同输入的损失和梯度仍一样。固定其他状态，AdamW 当次的梯度更新和解耦权重衰减都随学习率减半。只打印调度器缓存的上一次学习率可能漏掉这个差异。

## 24.4 启动与训练故障排查

小规模实验可以检查分片、参数更新和恢复逻辑。扩展到多机后，数据路径、通信组和异步执行顺序都会发生变化。排查时先区分三种情况。进程没有继续执行时，比较各进程最后完成的操作。损失突然增大时，定位最早出现数值异常的张量。若异常只在开启异步操作后出现，还应检查缓冲区的读写顺序。

### 双进程启动与集合通信检查

单进程已经覆盖权重切分和数学计算。用下面的命令运行双进程，让目标模型的每个进程只计算一份 MLP 分片，同时验证跨进程的集合通信。为了逐项比较，每个进程还保留一份完整的参考模型，因此这个实验不能用来估算 TP 节省的显存。

```bash
uv run --python 3.12 --with transformers==4.57.3 --with torch==2.9.1 \
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
  labs/onboarding_qwen3.py
```

本次使用 Gloo，两个进程都进入同样的前向和反向，rank 0 打印结果。验收时应看到同样的故意交换错例和 4 行 `logits/grad/weights=OK`。仅看到一份输出是脚本的日志选择。要检查两个 rank 是否都走到某一步，可临时在每个进程打印全局 rank、组内 rank、张量形状、调用编号。

例如怀疑 MLP 前向的 `all_reduce` 时，可以在 `SumFromTP.forward()` 中给归约加两行打印。两边相同编号的日志应显示相同形状。若一个 rank 先报错，先读它的错误栈，再解释另一 rank 为何停在通信上。

```python
print(f"rank={dist.get_rank()} before mlp reduce shape={tuple(total.shape)}", flush=True)
dist.all_reduce(total)
print(f"rank={dist.get_rank()} after mlp reduce", flush=True)
```

多个 MLP 会反复调用这个算子。需要定位其中一次时，再给日志附上训练步、层号和调用顺序。还可在启动命令前设置 `TORCH_CPP_LOG_LEVEL=INFO TORCH_DISTRIBUTED_DEBUG=DETAIL`，让 PyTorch 检查集合通信调用的一致性。调完之后用正常日志配置做性能测量。[PyTorch 分布式调试](https://docs.pytorch.org/docs/stable/distributed.html#torch-distributed-debug)

### Megatron-SWIFT 的最小训练配置

把同样的顺序移到生产框架，先让受支持的 Qwen3 checkpoint 和少量数据在最小拓扑上通过。下面是 Megatron-SWIFT 4.2 的 GPU 启动模板。在已经安装相容依赖的环境中，将 `MODEL_DIR` 设为带有配置、tokenizer 和权重的本地模型目录，`PT_DATA` 与 `SFT_DATA` 分别设为足量的两种 JSONL 样本。每次调用使用单独的输出目录。该模板需要兼容的 CUDA 环境，未在本章的 CPU 环境中执行。前文 GLM 接入示例使用单独标注的源码版本，运行下面的命令时应使用本段对应的版本。[Megatron-SWIFT 4.2 启动示例](https://swift.readthedocs.io/en/v4.2/Megatron-SWIFT/Quick-start.html) · [Megatron-SWIFT 4.2 参数说明](https://swift.readthedocs.io/en/v4.2/Megatron-SWIFT/Command-line-parameters.html)

```bash
run_qwen3_smoke_test() {
  local task="$1" data="$2" output="$3"
  CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 megatron "$task" \
    --model "$MODEL_DIR" --dataset "$data" --output_dir "$output" \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 \
    --micro_batch_size 1 --global_batch_size 1 \
    --max_length 128 --packing false --train_iters 2 \
    --lr 1e-5 --save_steps 1 --no_save_optim false --no_save_rng false
}
run_qwen3_smoke_test pt "$PT_DATA" ./runs/qwen3-pt
run_qwen3_smoke_test sft "$SFT_DATA" ./runs/qwen3-sft
```

首次加载后先确认模型名、层数和精度，再检查 batch。预训练与 SFT 各跑到两次更新，检查第 1 步产出的可恢复 checkpoint，并按上节办法重放第 2 步。核对有效目标时使用生产 batch 的真实 token，正文给出的 6 和 4 属于 CPU 固定样本。接着将可见设备改为 `0,1`、`NPROC_PER_NODE` 改为 2、TP 改为 2，继续保持 PP、CP 与 DP 为 1，仍用相同的 batch 条件核对。引入新的架构或布局时逐项变动，保留上一次可工作的配置和样本。

| 首个异常 | 观察位置 | 接着核对 |
| --- | --- | --- |
| 进程组未就绪 | 各 rank 的初始化日志 | 进程数、设备绑定、通信后端、rendezvous 地址 |
| checkpoint 加载时报 shape 错误 | 首个缺失键或不匹配键 | 层索引、Q/K/V 头数、切片维度、TP 组内 rank |
| 集合通信停住 | 每个 rank 最后一次进入和离开的调用 | 首个异常 rank、调用顺序、参与者、张量形状、数据类型 |
| loss 为 NaN 或突变 | 有效目标数和首个非有限张量 | 全部目标被掩蔽、输入范围、首个出现非有限值的算子、其精度 |
| 首步或恢复时报 CUDA OOM | 失败发生在加载、前向、反向还是更新 | 该阶段的峰值显存，以及权重、激活和优化器状态的占用 |

遇到性能或显存问题时保留原样本并记录失败阶段。比如更新后才出现显存峰值，先看优化器是否在第一次更新时分配状态。缩短序列能削减激活，但未必消除这部分开销。找到了最早失败的位置，再选相应的测量点。

### 启动失败与运行挂起

进程可能在等待数据、点对点消息、集合通信、设备事件。假设 rank 0 报告 NCCL 超时，只能据此确定它等待的通信未按时完成。要知道原因，还需检查同一通信组的其他进程是否也发起了这次操作。

:::flow 集合通信超时的排查顺序
定位通信组｜从报错进程的日志中找出训练步、微批、进程组和组内通信序号，列出应该参与这次操作的 rank。 > 找出缺席的进程｜按执行阶段对齐组内日志。若某个进程没有进入这次通信，检查它最后完成的操作和第一条异常记录。 > 核对通信调用｜若所有进程都发起了通信，逐次核对操作顺序、组成员、张量形状和数据类型。 > 采集调用栈｜若调用记录一致而训练仍未推进，采集各进程的调用栈，检查主机线程在等待什么，同时核对设备端的执行进度。
:::

<span id="fig-24-9"></span>

[![图 24.9　通过各进程的执行阶段定位 R2 在读取数据时提前退出的问题。下半部分展示 BLOOM-176B 训练中两次评估挂起的排查过程。](../figures/onb-rank-stage-hang.svg)](../figures/onb-rank-stage-hang.svg)

本书绘制 · SVG · [查看大图](../figures/onb-rank-stage-hang.svg)

**检查是否有进程提前退出。** 在[图 24.9A](#fig-24-9) 中，两个节点各运行两个进程。R0、R1 和 R3 都在等待反向传播中的 AllReduce。按模块导入、模型构建与建组、读取数据、前向计算、反向归约排列各进程的日志，可以看到 R2 在读取数据时就因文件未挂载而退出。应在 R2 所在节点用相同的解释器和环境变量读取这个样本，修复挂载后再重放。不同节点的时钟若未同步，不能仅凭时间戳判断事件先后。

**检查集合通信调用顺序。** 如果所有进程都进入了反向传播，按进程组比较各次集合通信的序号、操作、组成员、张量形状、数据类型。多个 NCCL 进程组交替通信时，在切换前对前一组未完成的异步操作调用 `Work.wait()`，建立所需的 CUDA 流依赖。优先记录不改变控制流的日志，因为额外插入 `dist.barrier()` 可能改变故障发生的时序。

若最后一条记录是流水线阶段间的点对点通信，改按训练步、微批编号和传输方向配对。例如，阶段 1 等待第 2 个微批的前向激活时，先查阶段 0 是否已为该微批发起发送。若阶段 0 正在等第 1 个微批的反向梯度，就要对照两端的流水线调度顺序。

**检查主机端调用栈。** GPU 利用率高也可能伴随训练停滞。BLOOM-176B 在 [2022 年 4 月 30 日](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md#2022-04-30-hanging-at-eval) 的第 45,000 步评估时挂起，GPU 利用率仍为 100%，也没有触发 NCCL 超时。[5 月 18 日再次出现故障](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md#2022-05-18-hanging-at-eval-redux)时，开发者采集各进程的调用栈，将原因定位到 PyTorch `DataLoader` 的多进程死锁问题（`pytorch/pytorch#25158`）。将验证集加载器设为 `num_workers=0` 后，评估恢复正常。

扩大训练规模前，可先减少模型层数，同时保留全部层型，用固定短样本完成至少两次真实更新并检查进程退出状态。例如，取 `DP=2`、`micro_batch_size=1`、`global_batch_size=4`，关闭批大小预热。每个副本每步应累积 $4/(2\times1)=2$ 个微批。

| 启动故障现象 | 优先检查的记录 | 验证方法 |
| --- | --- | --- |
| 参数缺失或函数签名不符 | 各节点解释器及三个模块的 `__file__` | 核对提交版本与安装包，单独构建模型 |
| 单机正常，多机挂起 | 模型目录、数据挂载、缓存、NCCL 网卡设置 | 在故障节点单独读样本并测试通信组 |
| 仅 rank 0 仍在输出日志 | 各进程执行阶段、组成员、最后完成的操作、调用栈 | 区分进程提前退出、加载器死锁和通信错序 |
| 首步正常，第二步显存不足或数值异常 | 首步末显存占用、优化器新增状态与参数增量 | 按实际微批数连续执行更新。若首步创建两份 FP32 优化器矩，每 1 亿个本地参数额外占用 2 × 4 × 10⁸ 字节，约合 0.745 GiB |

#### 集合通信调用顺序不一致导致的挂起

考虑同一个 TP 组中的两个进程。分别给各进程在该组内发起的集合通信编号，在发起前和等待完成后各记录一次。下表只列出发起记录。

| 组内序号 | R0 | R1 |
| --- | --- | --- |
| 16 | AllReduce，FP32，8 个元素 | AllReduce，FP32，8 个元素 |
| 17 | AllReduce，FP32，1 个元素 | AllGather，BF16，每卡 8 个元素 |
| 18 | AllGather，BF16，每卡 8 个元素 | 未见记录 |

首次差异出现在第 17 次调用。R0 发起 AllReduce，R1 却发起 AllGather。即使 R0 已将第 18 次操作加入异步队列，也应从第 17 次开始检查。

例如，如果只有 R0 进入计算日志指标的分支，且该分支中包含一次归约，R1 就会跳过归约，直接发起下一次收集。可以让所有组员共同完成归约，只让 R0 写日志。重放时核对第 17、18 次调用，并确认所有异步操作都已完成。

### 非有限值与损失突增的定位

如果各进程都在执行，损失却突然增大或出现 `NaN`，先从最近一次正常的检查点恢复权重、优化器、学习率调度器、随机状态、数据游标。若检查点距异常还有多步，按原数据顺序逐步重放到异常步。跳过中间更新直接运行异常批次，可能因模型状态不同而无法复现。保留原来的精度、融合算子、并行拓扑、dropout 设置、随机状态。若一开始就切换到 FP32，低精度计算中出现的溢出可能无法复现。

<span id="fig-24-10"></span>

[![图 24.10　按计算顺序定位首个异常张量。K2-V2 的训练案例说明了在线回滚和离线故障复现各自的作用。](../figures/onb-nan-replay-waterfall.svg)](../figures/onb-nan-replay-waterfall.svg)

本书绘制 · SVG · [查看大图](../figures/onb-nan-replay-waterfall.svg)

第一轮重放沿[图 24.10](#fig-24-10) 的计算顺序检查各个张量。损失突增时，所有值仍可能是有限数，因此还应对照正常步骤中的数值范围。

| 检查阶段 | 记录和比较的内容 |
| --- | --- |
| 1　输入与分母 | 各副本和全局的有效目标数。若整批标签均为 `-100`，直接除以目标数会产生 `0/0`。多模态输入还要检查像素值和网格信息 |
| 2　逐层前向 | 归一化输出、QK 点积最大值、GDN 或 KDA 递推状态范数，以及 MoE 路由分数 |
| 3　交叉熵 | logits 的有限性和范围、补齐词表行、辅助头掩码是否退化为全 1，以及损失是否按预期用 FP32 累加 |
| 4　反向梯度 | 若启用损失缩放，记录缩放因子、还原（`unscale`）前后的权重梯度 `dW` 和 DP 分母。比较输入梯度 `dX` 时也要换算到同一尺度 |
| 5　裁剪和参数更新 | 裁剪前后的梯度范数、同一参数更新前后的值及 Adam 的一阶矩、二阶矩和 `step` |
| 6　下次读取 | 下一步实际读取的参数与上一步更新结果是否一致，是否存在异步写入 |

例如，两个副本分别有 2 个和 6 个有效目标，只有后者的梯度异常偏大。可以在单卡上以相同精度重算这 6 项，先比较未归一化的梯度和，再检查用于缩放的分母。若 DP 通信求平均，且没有其他缩放，两端应将各自的损失和乘以 2/8。若第二个副本误用本地均值，每项的系数就从 1/4 变成 1/6，只会使这项贡献变小。要解释观测到的放大，还应检查是否漏乘了 1/4，或是否仍带有损失缩放因子。

第二轮重放只改变一个条件，例如将可疑算子切换到 FP32、替换一个融合内核或缩小并行规模。若异常消失，再恢复原配置验证修复。自动化定位方法可参考 [MindSpore 精度调优案例](https://www.mindspore.cn/mindformers/docs/zh-CN/r1.3.2/acc_optimize/acc_optimize.html)、[TTrace](https://arxiv.org/html/2506.09280) 和 [OpGuard](https://www.usenix.org/system/files/osdi26-zhou-ziming.pdf)。

在线训练还需考虑中断成本。[K2-V2 技术报告 §3.5](https://www.llm360.ai/reports/K2_V2_report.pdf#page=22) 记录了 70B 模型预训练约第 464,000 步时的一次损失突增。系统在告警后中止作业并从稳定检查点重启，损失恢复正常。回滚能让训练继续，单凭恢复后的曲线却无法判断是哪一个样本或算子触发了异常。保留对应的数据游标和检查点，才能在离线环境继续复现。

### 异步 ReduceScatter 与 CPU 暂存生命周期

如果故障只在开启通信重叠或 CPU 暂存后出现，应检查一段缓冲区能否安全复用。假设 CPU 已经发起异步梯度归约（ReduceScatter，RS），GPU 仍在读取上一批梯度。此时若下一批计算清零或改写同一块显存，归约可能混入两批数据。相关原理见[§6.3 集合通信](communication.md#63-张量布局与三种基本集体通信)和[§22.1 通信与计算重叠](optimization.md#221-算子融合与通信计算重叠)。

<span id="fig-24-11"></span>

[![图 24.11　异步 ReduceScatter 中的梯度缓冲区和 CPU 暂存中的拷贝顺序。只有依赖旧数据的读取完成后，才能重用相应的存储空间。](../figures/onb-async-buffer-lifecycle.svg)](../figures/onb-async-buffer-lifecycle.svg)

本书绘制 · SVG · [查看大图](../figures/onb-async-buffer-lifecycle.svg)

以 [Megatron Core DDP](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/distributed/distributed_data_parallel.py) 启用分布式优化器和梯度通信重叠的情形为例。[图 24.11A](#fig-24-11) 给出一个梯度桶（bucket）从累积到复用的顺序。桶把多个参数的梯度组织到连续缓冲区中，便于合并通信。

1. 各微批反向传播时，将权重梯度累积到参数的 `main_grad` 中。它通常指向桶内 `grad_data` 的一段。若用独立的高精度缓冲区累积，还需在通信前将累积结果复制到桶中。
2. 最后一个微批中，某个桶的梯度准备就绪后，框架可以异步发起 ReduceScatter，与其他层的反向传播重叠。
3. 更新参数前，框架调用 `finish_grad_sync()` 等待梯度同步，分布式优化器随后读取本进程负责的梯度分片，执行 `step()`。待相关操作完成后才能清零并复用缓冲区。

对照 [Core v0.18.0 的梯度桶实现](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/distributed/param_and_grad_buffer.py#L591-L672)，当 `overlap_grad_reduce=True` 且只有一个分布式优化器实例时，通信调用使用 `async_op=True`。检查归约结果时，同时记录桶的 `gradient_scaling_factor` 和通信操作。框架可以在通信前缩放梯度，也可以选择 SUM 或 AVG。只看到 SUM，无法判断最终梯度是否已按副本数取平均。

检查空专家或部分参数冻结的配置时，应确认所有需要通信的桶都完成了同步。使用自定义内存池时还要区分两种复用。PyTorch 的 [`Tensor.record_stream()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html) 可让缓存分配器延后重用存储块，但无法阻止程序主动改写一个仍在使用的张量。手动管理的缓冲区需要通过 CUDA 事件等机制建立先后依赖。

**连续两次归约。** 让两个进程分别输入 `[1, 2, 3, 4]` 和 `[10, 20, 30, 40]`，执行 ReduceScatter SUM 后，两个进程应分别得到 `[11, 22]` 和 `[33, 44]`。第二次将两组输入都放大 100 倍，期望结果分别为 `[1100, 2200]` 和 `[3300, 4400]`。先串行运行，再用不同的输入和输出缓冲区异步提交两次操作，最后换回待测的缓冲区复用策略。若只有复用缓冲区时第一次输出混入第二组数值，应核对缓冲区地址和释放事件，并用显式等待验证。

:::fold Lab · 用两个进程核对同步和异步归约的结果
在仓库根目录运行[归约实验](../labs/onboarding_rs.py)。需要支持 `reduce_scatter_tensor` 的 PyTorch Gloo 后端。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 labs/onboarding_rs.py
```

脚本先同步执行两次归约，再用 `async_op=True` 连续提交两次归约。两组输入和输出各自占用独立的缓冲区。等两个 `work.wait()` 都返回后，脚本逐元素核对两次结果。两个进程的输出顺序可能不同。

```text
R0 sync=async first=[11.0, 22.0] second=[1100.0, 2200.0]
R1 sync=async first=[33.0, 44.0] second=[3300.0, 4400.0]
```

这里先在 CPU 上确定分片顺序和期望值。迁移到 GPU 后，还要沿时间线检查通信流最后一次读取旧数据与计算流第一次覆写同一地址的先后关系。CPU 实验无法验证这项跨流依赖。
:::

**CPU 暂存与回传。** 将数据从固定主机内存（pinned memory）复制回 GPU（H2D）后，在拷贝流上记录完成事件。确认事件完成再复用主机槽位，并给每次写入编号。例如，槽位 3 的第 7 次写入对应当前微批，即使地址没变，读到第 8 次写入的数据也说明复用过早。反方向复制（D2H）完成后，若释放 GPU 源张量，还应移除以该地址为键的旧缓存记录，以免其他层复用同一地址时误读先前的 CPU 副本。

### 小结

- 先用单进程固定样本验证数学和权重语义，再用双进程检查分片、通信和梯度。
- 故障日志要保留各 rank 的调用顺序。停在集合通信的进程可能正在等一个已经提前退出的进程。
- 出现非有限值时应从首个异常张量追溯输入与算子。异步归约及主机暂存必须等数据消费者完成后才能复用缓冲区。

### 问：只有一个 rank 记录了进入集合通信，下一条日志应加在哪里？

在第一步反向，rank 0 打印即将进入集合通信，rank 1 没有对应记录。下一条日志应加在哪里？

先看 rank 1 在此之前最后完成的阶段和第一个异常。在 rank 1 上记录进入反向以及对应层的前后顺序，检查它是否在同一次调用前就退出，或者因为条件分支跳过了这次通信。

### 问：TP 组内读到不同的等长样本，怎样在前向计算前发现？

双进程实验能通过。若把其中一个进程的 SFT 批次替换为另一条等长样本，集合通信的形状检查能否发现？如何在前向开始前定位？

不能。先在同一 TP 组内核对样本 ID、token ID、有效标签、位置。小规模实验可在两个进程打印完整张量。若使用不同的 DP 副本，样本允许不同，不能把该检查扩大到整个作业。

## 24.5 稳态性能测量与分析

假设新配置使每步训练时间缩短了 20%。如果新配置多截断了一部分回答，或者计时没有包含数据加载的等待，这个数值就不能说明相同的工作量完成得更快。因此，性能对照还要复用 §24.1 记录的样本、分段边界和有效目标数。

### 有效吞吐量的统计范围

同一个 token 可能被多张卡处理，也可能只提供上下文。要比较训练速度，先区分读入了多少内容、其中有多少预测参与了训练。

完成模型加载和预热后，在固定时间窗口内统计单位时间完成的训练量，得到***稳态吞吐量***。下面用 $P$ 表示整个训练作业在窗口内读入的非 padding token 数，$S$ 表示其中参与主损失的有效目标数，$T$ 表示从窗口起点到最慢 rank 完成所有测量步的耗时。分别报告 $P/T$ 与 $S/T$。SFT 的提示增加模型工作量，回答的监督范围决定有效目标数，所以不能用同一个计数替代这两项。窗口内的每一步以一次完整优化器更新为单位，包括它的所有 microbatch。

**计时范围。** 依据编译日志、显存占用和步时序列判断预热何时结束。若第 1 步耗时 10 秒，后面 9 步各耗时 1 秒，包含首次编译和优化器状态创建的整体平均步时为 1.9 秒，稳态步时则为 1 秒。这两个指标应分别报告。

正式计时时关闭性能分析器，让所有进程从同一起点开始，连续运行完整的稳态窗口，等待设备任务和最慢进程完成后再停止计时。各配置都应计入数据加载等待。

例如，4 张 GPU 使用 `DP=2, TP=2`，两个数据副本各处理一条含 4 个 token 的样本。每个 TP 组内的两张卡计算同一条样本，因此全局共有 8 个内容 token。若窗口用时 2 秒，全局吞吐为每秒 4 个 token，再除以 4 张卡，得到每卡吞吐量（Tokens per GPU per Second，TGS）为 1 token/s/GPU。

#### GPU 计时与全局计数

以下代码插入 GPU 训练循环。假设每个进程已绑定自己的 CUDA 设备，`step()` 消费真实 batch，完成一次更新，并返回该副本这一整步的两个整数计数。若 batch 在多个模型并行 rank 间复制，只让一个代表 rank 计数。若 CP 切分序列，在计数前先汇总该副本的不同序列分片，或从切分前的 batch 取计数。累积值可以直接来自训练循环已有的计数，避免为统计额外同步。

```python
from time import perf_counter

import torch
import torch.distributed as dist


def measure_window(step, count_here, device, warmup=10, measured=30):
    for _ in range(warmup):
        step()
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    started = perf_counter()
    input_tokens = 0
    target_tokens = 0
    for _ in range(measured):
        inputs, targets = step()
        if count_here:
            input_tokens += inputs
            target_tokens += targets

    torch.cuda.synchronize(device)
    elapsed = torch.tensor(perf_counter() - started, device=device, dtype=torch.float64)
    peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
    counts = torch.tensor([input_tokens, target_tokens], device=device, dtype=torch.int64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    return {
        "mean_step_seconds": elapsed.item() / measured,
        "input_tokens_per_second": counts[0].item() / elapsed.item(),
        "target_tokens_per_second": counts[1].item() / elapsed.item(),
        "max_peak_allocated_gib": peak.item() / (1024 ** 3),
    }
```

CUDA 的工作是异步提交的。窗口末尾的同步等待 GPU 实际完成，否则计时可能只覆盖 CPU 提交工作。这里的峰值是 PyTorch 张量分配峰值。分析 OOM 时还应看 allocator 保留显存和设备总占用，因为部分通信库的分配位于 PyTorch allocator 之外。[PyTorch CUDA 内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management) · [PyTorch CUDA 内存分析](https://docs.pytorch.org/docs/stable/torch_cuda_memory)

比较之前固定硬件、模型、数据顺序、序列长度分布、global batch size 和精度。明确窗口是否包含数据等待、日志、评估、checkpoint。上面的窗口包含 `step()` 内的数据等待。单独评估周期性存盘的代价时，另外记录包含存盘的端到端时间。若还要报告 MFU，设 $F_{\mathrm{model}}$ 为同一窗口内模型前向和反向的有效 FLOP 数，$C_i$ 为第 $i$ 块 GPU 在对应精度下的理论峰值，MFU 可估为 $F_{\mathrm{model}}/(T\sum_i C_i)$。记录 FLOP 估算采用的序列长度、是否纳入 MTP，以及对激活重计算的处理。

举一个计数核对。若 TP=2、DP=1，一步读入 4096 个非 padding token、1024 个有效目标，耗时 0.5 秒，则吞吐分别为 8192 和 2048 token/s。如果两个 TP rank 各报一遍相同的计数，两项吞吐都会翻倍。先检查归约结果，再解释优化是否有效。

#### 有效目标计数与吞吐量对照

按[§21.1 的 A/B/A 方法](performance.md#建立可复现的训练基准)，在同一组独占节点上依次测量原实现 A、候选实现 B、原实现 A。每轮从同一检查点恢复模型、优化器、调度器、随机状态、数据游标，先用少量步骤验证数值一致性，再测稳态吞吐。

仍用图 24.2 的两条样本。假设每个测量窗口重复这对样本 100 次，四卡共处理 800 个非填充 token。SFT 计入 400 个目标，有效监督占比为 400/800 = 50%。文档式训练计入 600 个，占 75%。下表的时间为教学假设。

| 窗口 | 秒数 | 内容 token/秒/卡 | SFT 目标/秒/卡 |
| --- | ---: | ---: | ---: |
| 原实现 A₁ | 20 | 10.00 | 5.00 |
| 候选 B | 16 | 12.50 | 6.25 |
| 回到原实现 A₂ | 22 | 9.09 | 4.55 |

先比较 A₁ 和 B。处理相同的 800 个 token，耗时从 20 秒降到 16 秒，缩短了 20%。每卡每秒处理的 token 数却从 10 增至 12.5，提升了 25%。这是因为吞吐量与耗时成反比。

再看 A₂。恢复原实现后，同样的工作却用了 22 秒。把两个基线窗口合在一起，每处理 800 个 token 平均需要 21 秒。以此为参照，B 节省了 $5/21\approx23.81\%$ 的时间，吞吐量增幅为 $21/16-1=31.25\%$。两次基线测量相差 2 秒，还需重复实验，估计系统波动对结论的影响。

若 B 的日志显示每卡每秒处理 9.375 个监督目标，反推得到 $9.375\times16\times4=600$ 个目标，恰好与文档式训练相同。此时应比较预测行和目标 ID，判断是候选实现改变了监督范围，还是日志使用了错误的计数掩码。

### 执行时间线与跨进程到达偏差

确认工作量相同后，可以另外采集执行时间线（trace），找出决定整步耗时的操作。沿时间线比较计算、通信和主机等待的先后依赖，往往能区分两种表面相似的 GPU 等待。

沿用 24.2 节的计算，可以预料两份 MLP 分片各自要做较小的 GEMM，还要花时间合成输出及输入梯度。要知道 GPU 实际在等什么，另跑一个短的 PyTorch Profiler 窗口，标出取 batch、前向、反向、优化器更新，并同时查看各 rank 的 CPU 和 CUDA 事件。下列代码假设所有 rank 一起执行，并且每个 rank 都能写入 `./traces`。打开 rank 对应的 trace 文件，沿时间轴找更新完成前哪些工作挡住了下一步。[PyTorch Profiler 调度](https://docs.pytorch.org/docs/stable/profiler.html)

```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./traces"),
) as prof:
    for _ in range(5):
        step()
        prof.step()
```

若 rank 0 的通信区间很长，而 rank 1 在这次通信之前有更长的数据等待，先缩小数据等待再复测。若两边都很早进入通信，并且通信结束后 GEMM 才能继续，通信就位于当前关键路径上，可以试验不同 TP 布局或重叠配置。若换了 packing 策略，同时比较输入 token/s、有效目标 token/s 以及有效目标计数，确认所见增益来自更高的处理效率还是样本构成变化。用同一批数据和无 profiler 的窗口复测，只改一个设置，就能把时间线上的解释和实际吞吐接起来。

<span id="fig-24-12"></span>

[![图 24.12　Domyn 1T MoE 训练中优化器计算位置对 GPU 等待时间的影响，以及 MegaScale 中不同进程到达同步点的时间差。](../figures/onb-perf-trace-evidence.svg)](../figures/onb-perf-trace-evidence.svg)

本书绘制 · SVG · [查看大图](../figures/onb-perf-trace-evidence.svg)

**等待主机完成计算。** 在 JUPITER 集群上训练 Domyn 1T MoE 时，[PyTorch 与 TorchTitan 的工程记录](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/)给出了 rank 0 的单步时间线。启用 FSDP CPU 卸载后，Muon 优化器的 Newton-Schulz 正交化在 72 核 Grace CPU 上执行，优化器步骤耗时 41.7 秒，GPU 在反向结束后等待了约 34 秒。

保持参数卸载策略不变，只将正交化计算移回 GPU，优化器步骤缩短到 2.2 秒，每卡吞吐从每秒 441 个 token 提升到 597 个，增幅约为 35%。优化器只是整步的一部分，其耗时降幅不能直接用于推算整步吞吐收益。

报告中从约 90 到约 1300 token/s/GPU 的整体提升还包含激活重算、卸载、通信和 FlexShard 等多项改动，序列长度也发生了变化。最终配置中，每个数据并行副本使用 384 张 GH200，4 个副本共使用 1536 张。

**等待其他进程进入通信。** [MegaScale §6.3](https://arxiv.org/html/2402.15627#S6.SS3) 描述了大规模训练中的慢节点问题。同一通信组内，各进程到达同步点的时间可能不同，这种现象称为到达偏差（arrival skew）。较早进入 AllReduce 的进程可能需要等待较晚到达的进程，因此测到的通信耗时还包含等待。

[图 24.12B](#fig-24-12) 的时间线简化了通信过程。部分进程之间可以提前传输数据，等待与传输可能重叠。排查时应先对齐各进程的时间线，比较它们开始通信的时刻。若只有一个进程持续晚到，检查它此前的算子执行时间、设备频率和主机端的垃圾回收停顿。若各进程到达时间接近，再检查链路带宽和网络拥塞。

假设对齐设备时间线后看到 R0 在 10 ms 时进入 AllReduce，R1 在 16 ms 时才进入，两者都在 18 ms 时完成。R0 记录的耗时是 8 ms，R1 只有 2 ms。两者的差值恰好等于 6 ms 的到达偏差。要判断传输是否也变慢，还需在相同消息大小和通信组下，让两端同时就绪再测一次。

### 性能对照实验记录

一份可复核的性能报告应保留每轮实验的原始计数和测量条件。下表列出了复算吞吐量、显存峰值和数值误差所需的信息。

| 项目 | 记录内容 | 需要排除的干扰 |
| --- | --- | --- |
| 配置与拓扑 | 模型和三个代码仓库的版本、各项并行度、精度、重算与卸载设置 | 模型或序列长度不同 |
| 稳态窗口 | 预热步数、起止步号、A/B/A 各轮耗时、波动范围 | 编译开销混入计时，或基线本身有漂移 |
| 吞吐量 | 全局非填充 token 数、有效目标数及占比、设备数、窗口总耗时 | 跨进程重复计数或遗漏数据加载等待 |
| 显存峰值 | 已分配、已保留和设备总占用的峰值，以及各自出现的阶段 | 只在前向结束时采样，遗漏优化器初始化或保存检查点时的峰值 |
| 执行时间线 | 实际执行的内核、计算与通信重叠、主机等待、各进程到达时刻 | 将等待慢进程的时间全部计为网络传输 |
| 数值复核 | 各阶段的输出与更新误差，特别是更换内核、精度或重叠策略后的结果 | 改变了监督范围或计算结果 |

**显存峰值的测量。** 在各进程完成预热后，使用 [`torch.cuda.reset_peak_memory_stats()`](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.memory.reset_peak_memory_stats.html) 重置峰值统计。窗口结束后，分别读取 [`torch.cuda.max_memory_allocated()` 和 `torch.cuda.max_memory_reserved()`](https://docs.pytorch.org/docs/2.15/notes/cuda.html#memory-management)。前者统计张量占用的峰值，后者统计缓存分配器管理的显存峰值。两项峰值可能出现在不同时间，不能直接相减来估计某个时刻的空闲缓存。保留各进程的记录，并标出最大值及对应的进程。

另做一次分阶段测量，覆盖首次更新和保存检查点。若设备总占用明显高于分配器记录，还需核查其他显存分配。

改动融合内核、精度或通信重叠策略后，将 §24.3 中单卡、少卡与目标配置的数值复核结果一并附上。

回到最初的两条样本。权重往返只能说明转换可逆，第一层 MLP 的对照检验了算子怎样解释这些权重。PT 与 SFT 的 6 个和 4 个目标又给出了性能计数的参照。若一次优化连有效目标数都改变了，就应先回到样本与标签检查，再讨论加速比。

### 小结

- 吞吐窗口在预热后开始，以最慢 rank 的完成时间和全作业的不重复 token 数计算。同时报告输入和有效目标两种口径。
- 时间线用来定位关键路径。对照实验每次只改一个设置，再用正常训练窗口测吞吐和峰值显存。
- 吞吐量应按全局逻辑样本计数，显存按各进程的峰值报告，性能优化后须复核数值一致性。

### 问：每步耗时不变，有效目标吞吐量为什么能翻倍？

两个配置的 GPU 时间线和每步时间基本相同，第二种配置的有效目标 token/s 高出一倍。能从这两项读出什么？

同一时间窗口内第二种配置计到了约两倍有效目标。先查是否把 TP 副本重复计数。若计数正确，再比较回答长度、监督掩码和输入 token 数。需要固定这些条件，才能判断实现有没有更快。

### 问：同一批数据从 SFT 换成 PT，目标吞吐量提高能算作加速吗？

单进程参考每步处理两条样本。双进程 TP 组用 0.02 秒完成同一批次的一次 SFT 更新，每秒处理多少个有效目标？如果改成 PT，目标吞吐量变大能否算作加速？

SFT 的全局目标吞吐为 $4/0.02=200$ 个/秒。相同步时下 PT 为 $6/0.02=300$ 个/秒。差异来自监督范围，输入 token 数和耗时都没有改变。
