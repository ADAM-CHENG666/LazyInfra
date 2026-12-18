# 第 23 章 · 新模型接入方法论与验收标准

拿到一个新发布的模型，能用它回答问题，离在自己的机器上训练它还有多远？可能只差一个对话模板，也可能要给训练框架补一种从未实现过的注意力层。

从准备样本到更新和保存权重，用到的整套工具叫**训练栈**。把发布的模型放进这套工具，让它按预定目标学习，换到多张卡上仍能算对，中断后还能接着训练，这个过程叫**新模型接入**。即使模型架构很熟悉，从单卡微调换到新的分布式框架时，也要重新核对发生变化的部分。

本章从 Qwen3-0.6B 的发布目录出发，试着用两张卡做[监督微调（SFT）](finetuning.md#181-监督目标)。用户问 `1+1?`，助手只答了一个 `2`，训练时究竟要给几次预测计分？沿着这条对话，我们从第一个要预测的词元，一直查到重启后的第二次参数更新。

## 23.1 计算图差异分析与并行选型

### 从发布目录到第一个监督位置

打开 Hugging Face（HF）上的 [Qwen3-0.6B 发布目录](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)，把版本固定在 `c1899de`。先找出建模型、装权重和读样本分别要用哪些文件。

[![Qwen3-0.6B 的模型配置、单文件权重、分词文件和内嵌对话模板](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

- **建什么层。** [`config.json`](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) 中的 `model_type=qwen3` 和 `architectures=["Qwen3ForCausalLM"]` 给出模型类型和任务类。先记下 28 层、隐藏宽度 1024、每层 16 个查询头和 8 组键值头，待会儿用它们检查建出的模型。
- **往层里装什么。** `model.safetensors` 的文件头列出参数名、形状和数据类型。先找第 0 层的投影权重，看看目标框架里有没有对应的参数。遇到多文件发布，先从 `model.safetensors.index.json` 的 `weight_map` 找到目标参数所在的文件。
- **模型读到什么。** `tokenizer_config.json` 里的 [`chat_template`](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) 把对话排成文本。分词器（Tokenizer）按 `tokenizer.json` 中的词表和合并规则把文本编码成[词元（token）](foundations.md#从输入文本到预测标签)编号。`generation_config.json` 管生成时的默认设置，训练时给哪些词计分还要另定。

**先查手上的版本支持到哪一步。** 在候选框架的模型注册表中搜 `qwen3`，顺着注册项找到建层代码和权重加载器，再查这套实现支持的精度、并行方式和反向计算。本例可以把层数缩到 1，保留头宽和分组方式，核对参数名和形状，跑一次前向、反向和更新。如果只找到了推理入口，还得另外验证训练。

**如果训练栈都不支持。** 先找发布方提供的原始实现，保存同一条样本的输入和逐层输出，作为参考。本例可以用 [Transformers 的 Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py)。再从目标框架里找计算过程最接近的模型，列出需要替换的层、配置和权重映射。连可运行的参考都没有时，先按论文或发布说明写一个小规模的参考算子，用手算和梯度检查验证新算子。尚无独立依据的部分要单列出来，留待整网对照。

**用一条对话检查训练目标。** 用户问 `1+1?`，助手答 `2`。我们希望模型学会答出 `2`，然后结束这一轮。把两条消息交给发布分词器，设 `add_generation_prompt=False`，渲染出的助手段如下。`\n` 表示换行。

`<|im_start|>assistant\n<think>\n\n</think>\n\n2<|im_end|>\n`

`<think>` 和 `</think>` 之间留空，答案 `2` 后面还有结束符 `<|im_end|>` 和一个换行。先按词元本身的位置填标签。给哪个词元的预测计分，就把它的编号（ID）抄进标签，其余填 `-100` 表示忽略。下面把两种标法并排放在一起，整条对话从 0 开始编号。

| 下标 | 输入词元 | ID | 忽略尾换行 | 计入尾换行 |
|---:|---|---:|---:|---:|
| 15 | 答案前 `\n\n` | 271 | `-100` | `-100` |
| 16 | 答案 `2` | 17 | 17 | 17 |
| 17 | 结束符 | 151645 | 151645 | 151645 |
| 18 | 结束符后 `\n` | 198 | `-100` | 198 |

两边输入完全相同，**多计分的一次预测出现在读完结束符之后**。按[第 18 章的标签移位规则](finetuning.md#标签移位与忽略索引)，模型读到下标 15 的词元时得到一行词表分数 `logits[15]`，用它预测下一格的 `labels[16]`，也就是答案 `2` 的编号 17。`labels[15]` 填 `-100`，忽略的是上一行对两个换行的预测。

沿用[前一行预测下一格](architectures.md#预测行与标签对齐)的规则，第 16 行预测结束符，第 17 行预测尾换行。把计分各行的[交叉熵](architectures.md#23-损失函数与反向梯度的起点标签移位与单卡交叉熵手算)加起来求平均，得到这条样本的损失（loss）。忽略尾换行，分母是 2。计入尾换行，分子多了一项，分母变成 3。后面统一用两个目标作参考。[第 23.3 节](adaptation.md#233-三种训练栈的职责划分与接入案例)会追到训练模板，找出第三个目标是怎样产生的。

### 计算图与六份接入契约

如果标签已经相同，第 15 行预测 `2` 的分数却不同，就得沿[一次参数更新](foundations.md#11-数据流全景前向反向与优化器更新)追到产生这行分数的运算。把这些运算按输入和输出连起来，就得到**计算图**。

先把样本、模型结构和参数值分开看。下图以第 23.3 节的组合 A 为例。上路由 Swift 准备输入，中路由 Bridge 按配置建层，下路把发布权重填进这些层。三路在 Megatron Core 前向时汇合。层数不符就查中路，形状正确但数值错位就查下路。

**试着把 Qwen3 接到一套已有的注意力实现上。** 假设它已经支持[分组查询注意力](model-parallel.md#分组查询注意力的按头切分)，却只会在投影后直接对查询（Q）和键（K）做[旋转位置编码（RoPE）](architectures.md#rope)。对照发布配置、权重名和[参考前向的运算顺序](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py#L208-L249)，能找出两处需要改动的地方。

- **投影的输出宽度。** 旧实现若用隐藏宽度除以查询头数，会算出每头 `1024 / 16 = 64` 维。配置明确写着 `head_dim=128`。把这个值传给建层函数，Q 投影的输出宽度应为 `16 × 128 = 2048`，K 和值（V）各为 `8 × 128 = 1024`。输出投影再把 2048 维映回 1024 维。
- **投影之后的运算。** 第 0 层还有 `self_attn.q_norm.weight` 和 `self_attn.k_norm.weight`，各 128 个数。给注意力模块添上两套按头归一化的 RMSNorm，把这两个参数装进去。前向先把 Q、K 拆成头，分别在最后 128 维上归一化，再做 RoPE。V 仍直接用投影结果。原来的分组、因果掩码和注意力计算可以沿用。

怎么知道改对了？固定同一份输入，先逐头比较投影，再比归一化和旋转的结果。若投影一致，旋转前就有差异，直接检查 `q_norm`、`k_norm` 的权重和 `rms_norm_eps=1e-6`。确认这两步后，再比较注意力输出以及传回投影层的梯度。

把每一项预期和核对方法写在一起，就是本章说的**接入契约**。下表按检查对象分成六类，最后一列标出它们在第 23.2 节的验收步骤。

| 契约 | 用 Qwen3-0.6B 核对什么 | 步骤 |
|---|---|---|
| 输入 | 打印末四个词元和标签，确认只有第 15、16 行计分。拼接样本时检查文档边界 | 1、2 |
| 结构 | 按配置核对 28 层、头宽和 Q/K 归一化，检查词嵌入与输出层共享同一份权重 | 2 |
| 数值 | 从首层源权重独立算投影，再比两行词表分数、损失和梯度 | 3、4、5 |
| 分布式 | 标出各卡持有的参数和梯度范围，按全局坐标拼回后与参考比较 | 6 |
| 训练 | 用同一批数据跑第二次更新，核对连续训练与断点恢复的参数增量 | 6 |
| 性能 | 固定长度、批量和卡数，记录整步耗时、非填充词元吞吐和峰值显存 | 7 |

### 从显存瓶颈选择并行方案

先算这次两卡全参数微调的预算。假设每张显卡（GPU）有 8 GB，按十进制计。给中间结果（激活）、通信缓冲、临时工作区和安全余量合计预留 2.4 GB，剩下 **5.6 GB** 放常驻训练状态。这是为了演示选型给出的预算，实际预留多少要按目标序列长度和微批实测。

Qwen3-0.6B 的词嵌入和输出层共享权重，只计一次，共 596,049,920 个参数。假设每个参数的 [BF16 权重](precision.md#141-bf16fp8fp4-的数据表示量化尺度与累加精度)和 BF16 梯度各占 2 字节，优化器另存一份 FP32 主权重和 Adam 的一阶、二阶矩估计，每份 4 字节，合计 12 字节。普通数据并行（DP）让两张卡分头读样本，每张卡仍要存这 16 字节。换用 [ZeRO](data-parallel.md#72-zero-与-fsdp-的状态切分)，就可以把其中一部分分给两张卡。

| 两卡方案 | 每卡每个参数摊到的字节 | 每卡常驻 | 能放进 5.6 GB 吗 |
|---|---|---:|---|
| 普通 DP | `2 + 2 + 12 = 16` | 9.54 GB | 超出 3.94 GB |
| ZeRO-1 分优化器状态 | `2 + 2 + 12/2 = 10` | 5.96 GB | 超出 0.36 GB |
| ZeRO-2 再分梯度 | `2 + 2/2 + 12/2 = 9` | 5.36 GB | 余约 0.24 GB |

两卡分摊梯度，每卡又省下约 0.60 GB，常驻状态降到了预算以内。**这次先试 ZeRO-2**，每卡仍保留完整权重。每卡一次送入的样本叫一个微批。每个微批 1 条，累积 4 个微批再更新，两卡合计每步 8 条。跑完包含优化器更新的完整一步，按[峰值时同时存活的张量](foundations.md#13-显存账本按张量存活时间计算峰值)复核。若实际用 [FP32 保存梯度分片](#check-ch23-gradient-bytes)，或归约时临时保留了整块梯度，先修正预算。

**如果模型更大，对话也更长，先改哪一项？** 把微批降到 1，用短输入试跑，记下峰值出现在装载、前向、反向还是更新。保持其他设置不变，再把序列加长。

- **短输入也装不下。** 权重常驻占得多，先试 ZeRO-3 或全分片数据并行（FSDP）。若逐层聚合时一个大矩阵仍放不下，再用张量并行（TP）切开这次运算。单层能放下，但很多层叠在同一张卡上超限，可用流水线并行（PP）分放层段。
- **短输入能跑，长输入在反向时超限。** 先用激活重计算，换取显存空间。仍超限时，考虑用上下文并行（CP）分段处理序列。对既有大矩阵又有长序列的模型，可以先用 TP=2 跑通短输入，再在四张卡上试 TP=2、CP=2。两维独立分组时，四卡只组成一个模型副本，原来两份 DP 的批量要重新折算。
- **峰值集中在专家层。** [混合专家模型（MoE）](moe.md#31-从-dense-到-moe共享专家top-k-与活跃参数)按输入选择子网络。许多专家权重挤在同一卡上时，用专家并行（EP）分放。若单个专家仍太大，再切分专家内部的矩阵（ETP）。

每次只增加一种切分，先看原来的峰值有没有降下来，再量通信多花的时间。如果任务允许冻结原模型，只训练[低秩适配（LoRA）](finetuning.md#186-lora-与-qlora)的小矩阵，梯度和优化器状态要按新的可训练参数量重算。

:::fold 扩到多卡前的切分检查
记下[进程编号（rank）和通信组](communication.md#61-集群中的-gpu进程与通信组)及设备连接方式（拓扑），确认设备能成组、总批量能分给各副本。

- TP 核对矩阵维度和头组能否整分、计算内核支持的布局以及能否复制键值头。PP 按全局层号查每段的起止层。
- CP 核对全注意力能否读到远端键值、递推层能否接上前段状态。EP 核对专家分组和词元发出、收回的对应关系。

切分条件不满足就降低并行度或换方案。详见[第 7 章的状态切分](data-parallel.md#72-zero-与-fsdp-的状态切分)、[第 8 章的模型切分](model-parallel.md)和[第 9 章的专家并行](expert-parallel.md#91-ep-与-etp-的切分逻辑)。
:::

### 问：第 15 格标签填了 -100，为什么训练时还要用第 15 行预测答案？

**第 15 格的 `-100` 略过了第 14 行对换行的预测。** 第 15 行要预测的是下一格的答案。把未移位的标签往前对齐一行，就能看到哪两行要计分。

| 分数行 | 下一格的标签 | 计分对象 |
| ---: | --- | --- |
| 14 | `labels[15] = -100` | 忽略换行 |
| 15 | `labels[16] = 17` | 答案 `2` |
| 16 | `labels[17] = 151645` | 结束符 |

现在只把 `labels[16]` 也改成 `-100`。少掉的正是第 15 行对答案的预测，分母从 2 降到 1。若程序还在给答案计分，先查交叉熵取的是哪一行分数。

### 问：两卡 ZeRO-2 还剩 0.24 GB，把梯度分片换成 FP32 够用吗？

<span id="check-ch23-gradient-bytes"></span>

**不够。每卡要多留约 0.60 GB。** 只替换常驻的梯度分片，权重和优化器状态都不动。BF16 梯度每个参数占 2 字节，两卡分摊后每卡占 1 字节。换成 FP32，每卡就要占 2 字节。

把多出的 1 字节乘上 596,049,920 个参数，就能算出这笔差额。按原表的口径重算，每卡每个参数占 $2+4/2+12/2=10$ 字节，常驻约 5.96 GB，超过 5.6 GB 的预算约 0.36 GB。

如果实现只在归约时临时转成 FP32，先看那一刻还有哪些张量存活。此时要重算的是峰值，表里的常驻梯度仍按它实际保存的精度记。

## 23.2 权重转换、算子对齐与数值验收 SOP

回到两卡的 Qwen3-0.6B。按第 23.1 节的预算，先试用 BF16 梯度分片的 ZeRO-2。两卡各存一份完整的投影矩阵，整步峰值显存还要实测。若要接入一个按头拆分投影的 TP 后端，就得另写一段权重转换。下面用同一层试做 TP=2，看看将来遇到单层过大的模型时，转换器要怎样写。

### 权重分片实例：先确定坐标，再确定存储顺序

取预测 `2` 的第 15 行。[注意力层](architectures.md#单行查询的-kv-读取与汇总)用权重把输入变换成 Q、K 和 V，这一步叫投影。Qwen3-0.6B 每两个查询头共用一组 K/V。先把一层缩成 4 个 Q 头和 2 组 K/V，分给两个进程，用[组内编号（rank）](communication.md#61-集群中的-gpu进程与通信组)区分它们。

假设目标算子约定每组按两个 Q 头、一个 K 头、一个 V 头排列。每个头先只留一行权重，输入取 1，省去偏置，输出就等于权重。Q 的四行是 10、11、12、13，K 的两行是 20、21，V 的两行是 30、31。按这个约定，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 拿 `Q2,Q3,K1,V1`。

- 先按共享关系分组，再把两组分给两个进程，rank 0 输出 `[10,11,20,30]`，rank 1 输出 `[12,13,21,31]`。
- 将 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两个输出变成 `[10,11,12,13]` 和 `[20,21,30,31]`。rank 0 的最后一格本该是 V0，却拿到了 Q3。

把两份错误分片按顺序拼回去，恰好能还原源权重。要查出这个错，得绕过转换器，按全局头号从源权重取行，独立算一次参考投影。

**把同一规则用到发布权重。** 打开 [`model.safetensors`](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/model.safetensors)，取 `model.layers.0.self_attn` 下面的 `q_proj.weight`、`k_proj.weight` 和 `v_proj.weight`。按 `[输出维度, 输入维度]` 看，Q 矩阵是 `[2048, 1024]`，K 和 V 各是 `[1024, 1024]`。每头占 128 行。第 0 组从 Q 取前 256 行，从 K、V 各取前 128 行，一组共 512 行。

一层共有 8 组。沿用图中的布局，rank 0 放第 0 至 3 组，rank 1 放第 4 至 7 组。以 rank 0 的本地第 384 行为例，前 256 行是 Q0、Q1，接着 128 行是 K0，所以下标 384 正好指向 V0 的首行。用 CPU 读取这个版本的 BF16 权重，**这一行的首值约为 `0.012146`**。直接对半切会读到 Q 的第 384 行，首值约为 `-0.011230`。只看两份分片的形状 `[2048, 1024]`，看不出这个差别。 换到 [rank 1 的同一行](#check-ch23-qkv-row)，还能取到 V0 吗？

:::fold 用 PyTorch 和 safetensors 转换首层权重
在含有该版本 `model.safetensors` 的目录中运行。先把每个矩阵的行分成 8 组，沿组内的行轴拼接 Q、K、V，再按组分给两个 rank。这里在 CPU 上构造两份分片，目标布局由上面的算子约定决定。

```python
import torch
from safetensors import safe_open

prefix = "model.layers.0.self_attn."
with safe_open("model.safetensors", framework="pt", device="cpu") as f:
    q, k, v = [f.get_tensor(prefix + p + "_proj.weight") for p in "qkv"]

groups = torch.cat([q.reshape(8, 256, 1024),
                    k.reshape(8, 128, 1024),
                    v.reshape(8, 128, 1024)], dim=1)
shards = groups.reshape(4096, 1024).chunk(2, dim=0)
for rank, shard in enumerate(shards):
    for j in range(4):
        g = 4 * rank + j
        start = 512 * j
        assert torch.equal(shard[start:start+256], q[256*g:256*(g+1)])
        assert torch.equal(shard[start+256:start+384], k[128*g:128*(g+1)])
        assert torch.equal(shard[start+384:start+512], v[128*g:128*(g+1)])
print(shards[0][384, 0].item(), q[384, 0].item())
```

还可以用首分量为 1、其余为 0 的输入向量做投影。输出恰好取出每行的首值，便于核对装入目标模块后的行序。换后端时先查本地排列，再检查头内 RoPE 分量配对、偏置、词表补齐行、共享参数和量化尺度。切分中有意复制的参数还要检查梯度同步。 [第 24 章的权重分片算例](24-training-onboarding.md#权重分片与本地行号)
:::

### 所有组合都按同一顺序验收

六份契约写明了要检查的对象，下面的七步按依赖关系排列。前两步固定输入和结构，第 3 至 5 步查数值，第 6 步分别查分布式计算和训练恢复，最后才量性能。发现偏差时，先在最小的出错范围内修正，再往下走。

**1. 固定参考。** 保存「1+1? → 2」的原始对话、编码结果和微批顺序，固定训练目标与初始状态。记录权重、分词器或多模态处理器、代码、算子（单个运算）的版本和执行后端。用高精度小算例查计算规则，用同精度参考衡量误差。

每份验收记录都写明「当前布局」和「本次检查对象」。以首层投影为例，两种布局要查的内容不同。

- **主例用两卡 ZeRO-2，TP=1。** 逐卡核对完整的投影权重，再按全局参数坐标拼回两卡的梯度分片。
- **上面的 TP=2 分组例要核对本地行号与全局头号。** 按图中的顺序排列发布权重，行号从 0 数。此时本地下标 384 在 rank 0 指向 V0 首行，在 rank 1 指向 V4 首行。

**2. 核对输入和权重。** 先比词元、位置、可见范围、标签偏移和忽略位置。把多篇样本[拼进一条序列（packing）](finetuning.md#184-序列打包packing)时还要对照文档边界。再按映射逐层查结构、形状、数据类型、共享关系和实际装入的数值，登记新增、忽略和复制的参数。

**3. 单独验证算子的前向和反向。** 沿用 TP=2 的简化算例，rank 0 就算读对了 V0 的值 30，也可能漏掉它对梯度的贡献。固定两端的输入、权重和后面传来的梯度（上游梯度），分别比较输出、输入梯度和权重梯度。

整条对话的交叉熵会通过后续各层，把梯度传回这次投影。若只看最后的 loss，很难分清哪一路漏传了梯度。先把后面的网络拿掉，人为给 Q0、V0 两个输出分别传回 1、2，其余传 0。两路系数不同，即使接反也能看出来。把 Q0 的输出加上两倍 V0 的输出，就能产生这组已知梯度。这个临时目标只用来测试投影，第 4 步再换回对话的交叉熵。

$$
L=x(w_Q+2w_V),\qquad \frac{\partial L}{\partial x}=w_Q+2w_V.
$$

- $x$ 是本地输入，取 1。
- $w_Q$、$w_V$ 是 Q0、V0 的标量权重，分别取 10、30。
- $L$ 是测试目标，两个输出的系数为 1、2。按图中四行的顺序，上游梯度是 `[1,0,0,2]`。
- $\partial L/\partial x$ 表示输入变化对目标的影响，即本地输入梯度。

代入得 $1\times10+2\times30=70$，输入梯度也是 70。两行权重的系数分别是 $x$ 和 $2x$，所以四行的权重梯度为 `[1,0,0,2]`。

若保留 V0 的值 30，却切断它的求导路径，目标仍是 70，输入梯度只剩 10，V0 的权重梯度从 2 变成了 0。如果前面的层装有 LoRA 适配器，它收到的梯度也会受影响。即使中间层的权重冻结，梯度仍要穿过这些层。

:::fold 低精度和特殊算子的复验条件
分别记录前向、反向、本地累加和跨卡汇总（归约）的精度，核实实际运行的内核和数据类型。初查时可关闭随机丢弃激活的 dropout，最终用目标配置复验。

前向用 [8 位浮点数 FP8](precision.md#从一个点积理解-fp8-的缩放与误差)、反向用 BF16 时，先对齐 FP8 格式、共享尺度的范围、舍入、饱和与累加规则。反向取的是高精度原值，还是从 FP8 还原的近似值？用实际取值和同一上游梯度构造参考。 [Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

按算子支持的功能，分别测因果边界、状态清零、跨段历史和专家结果归并。
:::

**4. 拼回模型，核对整条样本。** 先比第 15、16 行的 logits，再分开比交叉熵之和、分母 2 和梯度。尾换行一旦参与计分，分子和分母会一起变，只比较均值可能漏掉差异。各微批或数据副本的目标数不同时，用第 23.3 节的两条对话复核。

计数、下标和标签要逐项一致。浮点数允许多大误差（容差），要在比较前定好。

:::fold 确定数值容差和路由检查点
先排除本应有限的张量中的无效值（NaN）与无穷大（Inf）。报告最大绝对误差和相对误差，近零处用绝对误差。重复运行参考版本，结合随机波动、归约顺序和梯度、更新对误差的敏感程度确定容差。 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

若模型要选择专家（路由），先固定分数核对规则，再查低精度下接近平局时的选择和输出。递推层还要对照留给下一步的状态。
:::

**5. 找到第一次偏差。** 假设第 15 行的分数超出容差。沿计算图找到第一个超差的层，换上同一份参考激活，对齐掩码、位置和传入状态，再算一次。偏差消失，就沿原输入往上游查。仍有偏差，就在这一层把运算拆开比较。

| 最早出现的异常 | 先做哪次对照 |
|---|---|
| 输入 ID 相同，目标数从 2 变成 3 | 并排打印助手掩码、移位前的 `labels[18]` 和移位后的第 17 行标签，查尾换行和重复移位 |
| 权重形状都对，首层投影就不同 | 用上面的单位向量试投影。主例逐卡对照完整投影与源权重，TP=2 分组例则查 rank 0 的本地下标 384 是否对应 V0 首行 |
| 投影相同，注意力分数不同 | 先比 Q/K 归一化，再比 RoPE 的位置编号。只有拼接后才错，就改动前一篇，检查后一篇的掩码和初态 |
| 单卡前向一致，梯度不同 | 用实际输入和相同的上游梯度重放第 3 步，检查是否切断了某个分支 |
| 单卡正确，扩卡后梯度恰好减半 | 核对全局有效目标数，查两卡归约时有没有把已归一化的梯度又平均一次 |
| 重启后首个 loss 相同，更新量却不同 | 对照下一批样本、学习率、优化器步数和动量，按第 6 步重放 |

修正后先复验出错的算子，再复验整条样本。

**6. 分开验证分布式更新和断点恢复。**

**先用小配置查转换和计算。** 按第 23.1 节的假设，单卡全参数训练仅常驻状态就要 9.54 GB，一张 8 GB 卡放不下。先减少层数，保留要测的层型和头布局，核对权重转换、前向和反向。结果只适用于小配置实际跑过的路径。

**再对照完整模型。** 用显存足够的单卡，或能独立完成全模型更新的多卡实现作参考。两端固定初始权重、优化器状态和监督规则，按相同的全局顺序用同一批 8 条样本做一次更新。目标端用两卡 ZeRO-2，每卡累积 4 条。有效目标数必须完全相同。核对整步损失总和，再按全局参数坐标对齐梯度和参数增量，三者的误差都要在预先约定的容差内。缺少这样的参考时，记录「全模型更新待验证」。

**固定两卡 ZeRO-2 布局，单独验证断点恢复。** 第一次更新后，保存[完整训练存档](pretraining.md#172-检查点保存与训练恢复)（Checkpoint），包括模型、优化器、学习率调度器、随机状态、下一批数据的位置和用到的精度状态。

图中上路连续运行，下路从存档重启。第二步给两路送入同一批样本，比较前向结果、梯度、参数增量和优化器状态。θ₁、θ₂ 是两次更新后的权重。图中每步一个微批，若累积多个微批就比完一次完整更新。 [第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准) · [连续运行与断点恢复](24-training-onboarding.md#连续运行与断点恢复)

即使第二步的前向结果和梯度都相同，两路更新后的权重也可能不同。以带动量的随机梯度下降（SGD）为例，更新还会用到上一步留下的动量。[用 Q0 和 V0 手算两步](#check-ch23-resume)就能看到差异最早出现在哪里。

**CPU 小模型实测。** 用发布分词器、原词表和随机初始化的一层 Qwen3（隐藏宽度 32，4 个 Q 头、2 组 KV 头）做同样的对照。用带动量的 SGD 在「1+1? → 2」上更新一次，把模型和优化器存入内存。连续与恢复两路都用「2+2? → 4。」做第二步。

两路的第二步 loss、Q 投影梯度及增量、更新后的全部参数逐元素一致。实验限于 CPU 单进程内存恢复，未覆盖发布权重、退出进程后从磁盘重启或多卡训练。

要复现漏掉 SGD 动量的情况，可以用[第 24 章的 Qwen3 恢复脚本](https://github.com/LazyAGI/LazyInfra/blob/b72a00e813a1f30e7c7af4631397a25fa0fbee55/labs/onboarding_qwen3_resume.py)。这个 CPU 实验改用两层 Qwen3 和随机输入。在仓库根目录运行 `python labs/onboarding_qwen3_resume.py`，对照两行输出。`resume` 完整恢复，第二步更新后的权重与连续训练一致。`no momentum` 只删掉动量，第二步的损失仍相同，最大权重误差 `max_weight_error` 却大于 0。

**7. 建立性能基线（Baseline）。** 少算一个目标也可能更快。用数值通过的版本作对照，固定代码、模型、样本长度分布、全局批量、精度和拓扑。预热后取相同的稳态窗口，每次只改一项。

提问 `1+1?` 不计入损失，模型仍要读它。算吞吐时每个非填充词元只数一次，监督目标数另报。记录整步耗时、吞吐、各卡峰值显存、实际内核和时间线，检查通信等待或布局转换是否抵消了提速。优化后按影响范围复验。 [第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径) · [第 22 章的交付方法](optimization.md#224-组合优化稳态交付与回退)

### 问：两份 QKV 分片形状相同，本地第 384 行分别对应哪个头？

<span id="check-ch23-qkv-row"></span>

**rank 0 取 V0，rank 1 取 V4。** 沿用每组 512 行、每个 rank 放 4 组的排法。下标从 0 开始，前 256 行放两个 Q 头，接着 128 行放 K。两个 rank 的第 384 行都落在本地第一组 V 的开头，区别在于本地第一组的全局编号。

- **rank 0 从第 0 组开始。** 本地第 384 行是 V0 的首行，对应 `v_proj.weight` 的第 0 行，首值约为 `0.012146`。
- **rank 1 从第 4 组开始。** 本地第 384 行是 V4 的首行。前面已经排了 4 个 V 头，每头 128 行，所以要取源矩阵的第 $4\times128=512$ 行，首值约为 `0.034180`。

取首分量为 1、其余全为 0 的输入，两个本地投影输出的第 384 项保留六位小数后，就该分别得到这两个数。如果两份分片都读出第一个数，先查计算源行号时有没有加上前四组的偏移。

只查这两个数，能证明其余通道都排对了吗？可以用[附录 A.1 的实验二](labs.md#实验二融合权重张量并行分片错位探针)试一试。在仓库根目录运行 [`python3 labs/fused_shard_probe.py`](../labs/fused_shard_probe.py)。这次切的是前馈层的门控和上投影。两种切法都能拼回原矩阵，再看 `divergent feature IDs`。第一次输入只暴露通道 0、2 的错误，换一个输入才发现通道 1、3 也错了。

### 问：Q0 和 V0 的梯度接反了，为什么用全 1 的上游梯度查不出来？

**两个相同的数交换位置，结果不会变。** 回到输入为 1 的四行投影。若给每个输出都传回 1，交换 Q0 和 V0 的上游梯度，输入梯度中这两项的贡献仍是 $10+30=40$，对应的权重梯度也都是 1。

把 K0 和 Q1 的上游梯度都改成 0。第一轮让 V0 的梯度是 Q0 的两倍，第二轮调换这两个数。

- 上游梯度为 `[1,0,0,2]` 时，输入梯度应为 $10+2\times30=70$。
- 换成 `[2,0,0,1]`，输入梯度应为 $2\times10+30=50$。

如果两路接反，第一轮会得到 50，第二轮反而得到 70。

两轮都记录四行权重的梯度。输入取 1 时，它们应当和这一轮的上游梯度逐项相同。若第一轮权重梯度是 `[2,0,0,1]`，就能把问题定位到第 0 行和第 3 行。

### 问：断点恢复后第二步的前向和梯度都对，为什么更新后的权重却变了？

<span id="check-ch23-resume"></span>

**梯度只告诉我们这一步往哪边走，更新量还取决于此前积累的动量。** 试着只把存档里的动量拿掉。沿用前面只取 Q0 和 V0 的测试目标 $L=x(w_Q+2w_V)$。带动量的 SGD 每一步都把上步动量的一部分加到本步梯度上，再按学习率从权重里减去相应的量。

$$
m_t=\mu m_{t-1}+g_t,\qquad w_t=w_{t-1}-\eta m_t.
$$

- 按 Q0、V0 的顺序记两行权重，初值为 $w_0=(10,30)$。$w_t$ 表示第 $t$ 次更新后的权重。
- $g_t$ 是本步对两行权重的梯度。输入 $x$ 依次取 1、2，梯度分别为 $(1,2)$、$(2,4)$。
- $m_t$ 是本步动量，初值 $m_0=(0,0)$。动量系数 $\mu=0.5$，每步保留上次的一半。
- $\eta=0.1$ 是学习率，决定从权重里减去多少倍动量。

第一步更新后，存档里有权重 $w_1=(9.9,29.8)$ 和动量 $m_1=(1,2)$。即使只恢复权重，第二步的损失仍是 $2(9.9+2\times29.8)=139$，梯度也相同。差异出在更新时。

- 连续运行或完整恢复，第二步动量为 $0.5(1,2)+(2,4)=(2.5,5)$，权重到 (9.65, 29.3)。
- 漏掉动量，第二步只减去本步梯度的 0.1 倍，权重到 (9.7, 29.4)。

两路的损失都是 139，更新后两行权重却分别相差 0.05 和 0.1。遇到梯度一致、更新不同，优先对照步数、学习率和优化器里保存的历史。

装有 PyTorch 时，可以从仓库根目录运行 [`python labs/onboarding_resume.py`](../labs/onboarding_resume.py)，看第 24 章的 AdamW 实验。先比 `none` 和 `step` 两行。只把优化器步数清零，两行的损失仍相同，`step` 行却显示 `first=delta`，说明最先出现差异的是参数增量。再看读错批次的 `cursor` 行，第一处差异就提前到了 `batch`。

## 23.3 三种训练栈的职责划分与接入案例

### 三套训练栈的职责对照

选训练栈时，先用第 23.1 节的方法确认候选版本能建出需要的层、装入权重并求梯度。再考虑手头的设备、已有的数据处理代码，以及交付时需要的是完整训练存档、发布权重还是适配器。

- **模型已有 Transformers 实现，想尽快跑通微调。** 从组合 C 开始。可以沿用发布分词器和模型类，先验一条对话，再按显存预算决定是否加 DeepSpeed。只交付 LoRA 适配器时再接 PEFT。
- **需要把专家和层段分到不同设备。** 若已有 Megatron Core 集群，且 Bridge 覆盖目标层型，可选组合 A。先核实模型规格、权重转换和通信组约束，尤其是混合层与专家并行。
- **希望保留 Swift 的数据处理，同时在 PyTorch 中改训练循环和切分方式。** 组合 B 可以复用 TorchTitan 的模型和 FSDP2 配置。代价是要自己维护微批接口、样本进度和恢复逻辑。

| 职责 | A · Qwen3-Next · Swift + Bridge + Megatron Core | B · Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | C · Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据与监督 | ms-swift 套用模板、编码并启动 SFT | ms-swift 编码，自建适配器交给 TorchTitan 并提供监督计数 | Hugging Face（HF）分词器与模板编码，TRL `SFTTrainer` 构造监督标签 |
| 模型与权重 | mcore-bridge 翻译 HF 配置和权重，构建 Megatron Core 模型 | TorchTitan 定义模型与切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 直接装载 HF 模型，PEFT 注入 LoRA |
| 并行与训练状态 | Megatron Core 执行 TP、PP、EP 和训练状态保存，Bridge 可另导出 HF 权重 | TorchTitan 编排第二代全分片数据并行（FSDP2）并保存训练状态，自建加载器负责数据进度 | 训练器经分布式运行库 Accelerate 接入 DeepSpeed 并保存续训状态，PEFT 导出适配器 |

下面先把 Qwen3-0.6B 的训练目标对齐，再分别看换模型结构和换训练器时需要增加的代码。三套组合按公开源码核对，未做 GPU 端到端验证。

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

把 `1+1? → 2` 作为 `messages` 交给 TRL，设 `assistant_only_loss=True`。为什么明明只学助手的回答，仍然多出一次预测？要看训练模板把助手回答的边界画在哪里。

所引版本识别出 Qwen3 模板后，换用带监督标记的[训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/trl/chat_templates/qwen3_training.jinja#L53-L81)。用发布分词器和这份模板实际渲染，设 `enable_thinking=False` 时，第 15 至 18 位的助手掩码是 `[0, 1, 1, 1]`。最后一个 1 落在结束符之后的换行上。

按这份标记保留词元 ID，最后四个标签就是 `[-100, 17, 151645, 198]`。要和参考端一样只给答案和结束符计分，在数据整理时把未移位的 `labels[18]` 设为 `-100`，其余非目标位置也忽略。再核对第 15、16 行的预测，分母就回到了 2。

不要把 `18` 写成所有样本共用的固定下标。换一个长度不同的回答，按模板标出的助手区间定位结束符和尾换行，只忽略约定排除的那一格。用 `2+2? → 4。` 复验，答案里的句号仍要计分，这次应有三个目标。两条样本都通过后，再对照梯度和一次更新。

:::fold 组合 C 的装载、可训练参数和保存方式
Transformers 已支持 `qwen3`，可直接构造 `Qwen3ForCausalLM`。装载后查词嵌入与输出层是否共享权重。新架构若尚未支持，先补配置类、模型实现和 `AutoModelForCausalLM` 注册。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

用 PEFT 的 `all-linear` 给匹配的线性层加 LoRA，对 `PreTrainedModel` 会排除输出层。记录 `requires_grad=True` 的参数，分别核对冻结权重和适配器的梯度与增量。

两卡 ZeRO-2 仍各存一份参数。批量、累积和 BF16 可在 DeepSpeed 侧设为 `"auto"`，启动后核对解析值。续训保存原生 Checkpoint，重启后对照下一批更新。发布适配器时用同一版本基座重载，比对启用与合并后的输出。

所引 TRL 提交依赖 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`，PEFT 扩展依赖 `peft>=0.18.0`，DeepSpeed 扩展依赖 `deepspeed>=0.18.6` 并排除 Transformers 5.1.0。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md#qwen3_trainingjinja) · [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed) · [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)
:::

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

如果训练框架已经能处理前面的 Qwen3，换个模型名能不能接入 Qwen3-Next？先看前四层。原来的建层循环每次都创建同一种注意力。Qwen3-Next Instruct 的前 3 层用[门控增量网络（GDN）](qwen.md#qwen3-next-的-gated-deltanet-状态更新与分块手算)，第 4 层才用带输出门的全注意力。只把层数改成 48，第一层就建错了。

沿着所引 Bridge 的 GDN 实现，可以把这项适配拆成三处改动。

1. **解析配置。** 将 `full_attention_interval=4` 映射到 `linear_attention_freq`，按全局层号排出 12 组「三层 GDN、一层全注意力」。全注意力层还要把 `num_key_value_heads` 对应到 `num_query_groups`。
2. **按层建模块。** 查看 `Qwen3NextLoader` 中的 `_patch_gdn_layer_specs`。全注意力层用 `GatedSelfAttention`，其余层用 `GatedDeltaNet`。前者核对输出门，后者还要保存短卷积和递推状态。
3. **按层装权重。** `_set_layer_attn` 根据层型分别查找 `linear_attn.` 和 `self_attn.` 下的参数。以非 LoRA 的融合输入投影为例，GDN 要把 `in_proj_qkvz.weight` 与 `in_proj_ba.weight` 按键头分组，在每组内部拼好再写入 `in_proj.weight`。若后端分开建两套投影，就分别映射。把普通 QKV 的转换器直接套上去会漏掉这一组参数。

先取一个四层小配置，分别核对前三层的递推状态和第四层的注意力输出，再检查 MoE 从 512 个路由专家中选出的 10 个专家及其结果归并。数据侧用 Swift 为 Instruct 版选择 `qwen3_nothinking` 模板，重新确认监督区间。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L672-L691) · [Bridge 配置](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge 模型与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

若像前面的例子那样设 TP=2，先检查[序列并行（SP）](model-parallel.md#序列并行的激活布局与通信量)。SP 在 TP 组内按序列位置分摊部分激活。所引 Swift 版本默认关闭 SP，Megatron Core `core_v0.18.0` 的 MoE 训练前向却要求注意力 TP 组大于 1 时开启 SP，否则抛出 `ValueError`。此时显式传 `--sequence_parallel true`。TP=1 时 Swift 会关闭 SP。

:::fold 组合 A 的启动参数、版本与断点恢复
以下是全参数微调片段。`HF_MODEL`、`SFT_DATA`、`TP` 分别表示模型、数据和张量并行组大小。启动还需设备数、PP、EP、批量、学习率和输出路径。

```bash
megatron sft --model "$HF_MODEL" --dataset "$SFT_DATA" \
  --bridge_backend mcore-bridge --template qwen3_nothinking \
  --tuner_type full --bf16 true --save_safetensors false \
  --tensor_model_parallel_size "$TP" --sequence_parallel true
```

使用 PP 或虚拟流水线（VPP，每卡承担多个不连续层段）时，按全局层号查本地切片。启用多词元预测（MTP）时，两端还要对齐额外的预测目标。

首次装载用固定 HF 快照。恢复时保持拓扑和非流式数据不变，给 `--mcore_model` 指定 Core 原生 Checkpoint，并设置 `--finetune false`。比较已消费样本数、下一批标签与参数增量。

此模型要求 `transformers>=4.57`。Quick Start 推荐 `megatron-core>=0.18,<0.21`、`mcore-bridge>=1.6.5`、`transformer-engine>=2.3`。官方 LoRA 示例另注明 packing 需要 `mcore-bridge>=1.4.0`。 [Swift 参数默认值](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L637-L643) · [TP = 1 时的处理](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L963-L966) · [Core MoE 检查](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/transformer/moe/moe_layer.py#L620-L624) · [Swift 官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh) · [第 24 章的训练栈职责与入口](24-training-onboarding.md#训练栈职责与调用入口) · [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py) · [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md#L80-L95)
:::

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

换个任务，假设已有 Swift 的对话处理代码，想把结果交给 TorchTitan 训练 Qwen3.5-9B。先用目标模型的模板和词表重新编码两条对话。下面只画出词元的相对位置，用 `P` 表示前缀末位，`E` 表示结束符。假设答案里的 `4` 和句号各占一格。

**从 Swift 取出未移位的标签。** 在[模板编码输出](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/template/base.py#L1259-L1285)处取 `input_ids` 和 `labels`。本例只用计分、忽略两种取值，按前面的目标排除尾换行。第一条对话的输入末段是 `[P, 2, E, 换行]`，标签末段是 `[-100, 2, E, -100]`，答案和标签还在同一格。若另有非二值的 `loss_scale`，要把权重与标签一起移位并接入加权损失。

**在适配器里只移位一次。** TorchTitan 的[交叉熵](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)直接比较同一行的 logits 和标签。对每条独立对话保留输入，另建一个等长的目标数组，令 `target[:-1] = labels[1:]`、`target[-1] = -100`，再把等长的输入和目标交给 [`TextSequence`](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/dataset.py#L43-L65)。这样 `P` 这一行恰好预测答案。先逐条移位再拼接，可以避免上一条的末位预测下一条的开头。

**组装微批。** [`TextCollator`](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/collators.py#L65-L106) 将 `input_ids` 写入 `input`，把 `target` 写入 `labels`，再补齐位置 `positions` 和填充掩码 `padding_mask`。掩码为真表示填充，填充位的标签一律为 `-100`。它根据有效标签、位置和掩码生成[微批接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36)需要的本地监督计数 `loss_token_counts` 和路由计数 `routing_token_counts`。后者单独计算，提问虽然不计入损失，也可能参与路由。

| 对话 | 输入位置末段 | 与 logits 对齐的标签末段 | 本地 `loss_token_counts` |
|---|---|---|---|
| A `1+1?` → `2` | `P, 2, E, 换行, pad, pad` | `2, E, -100, -100, -100, -100` | 2 |
| B `2+2?` → `4。` | `P, 4, 。, E, 换行, pad` | `4, 。, E, -100, -100, -100` | 3 |


两条对话分别有 2、3 个目标。先在单卡累积两批，再改成两张 DP 卡各算一批，整步分母都应为 5。想查出训练器有没有把各批的均值直接平均，可以让两张卡[各多读一次对话 A](#check-ch23-global-loss)。

:::fold 组合 B 的模型规格、数据接入与多卡复验
纯文本选 `9B`，只建文本解码器，从 `model.language_model.*` 取权重。按 `text_config` 核对 32 层中三层 GDN、一层全注意力的循环，登记跳过的视觉参数和未训练的附加模块。图文任务选 `9B_mm`，按 `vision_config` 核对图像占位符、特征和位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

自行编写训练配置和数据接入代码（recipe）。设数据并行分片数为 `N`，用 `ParallelismConfig(data_parallel_shard_degree=N)` 和 `build_model_config("9B", parallelism=parallelism)` 定义切分和模型，通过 `Trainer.Config` 接入加载器、loss、训练步数与 Checkpoint。

首次装载 HF 权重时设置 `hf_assets_path` 和 `checkpointer.initial_load_in_hf`。单机启动时用 `MODULE` 和 `CONFIG` 指定自建 recipe，让 `NGPU` 与各并行度的乘积一致，再用 `./run_train.sh --print-config` 核对解析出的配置。

拼接样本时分别检查全注意力的可见范围和 GDN 的状态边界。扩大 FSDP2 分片后比对全局 loss、梯度和恢复后的下一批。再加 TP 或 CP 时，按模型规格分别核对 GDN 的头分片或跨段历史。所引版本的 Python、PyTorch 每日构建版和模型依赖见项目安装说明。 [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py) · [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)
:::

### 从发布目录到恢复训练

回到开头的任务。这个版本的 Qwen3-0.6B 已有 Transformers 实现，可以直接装载发布权重。我们选组合 C 做全参数微调，先在数据整理时排除尾换行，让两次预测都与参考对齐。两卡按预算先试 ZeRO-2，各自保留完整的投影矩阵，因此这次可以省去 TP 转换。

单张 8 GB 卡放不下完整训练状态。先用小配置核对权重转换、前向和反向。再让全模型参考端和两卡 ZeRO-2 各用同一批 8 条样本更新一次，逐项核对结果。最后固定两卡布局，用下一批样本对照连续训练和重启续训的第二步。参数增量也对得上，再测吞吐和峰值显存。

:::flow Qwen3-0.6B 的接入与验收
固定发布版本｜查清配置、权重、分词器和训练入口 > 对齐一条对话｜只在第 15、16 行计分 > 验证小配置｜保留层型和头布局，查权重转换、前向和反向 > 选择全模型参考｜用显存足够的单卡或能独立完成更新的多卡实现 > 对照两卡 ZeRO-2｜同批 8 条，核对目标数、损失总和、梯度和参数增量 > 验证断点恢复｜固定布局，第二步更新与连续训练一致后再测性能
:::

[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)把这套检查用到预训练（PT）和监督微调实战。强化学习（RL）还要核对生成端。[第 25 章](rl-onboarding.md#251-训练端与生成端的数值对齐)固定前缀和动作，比较逐词元的对数概率（Logprob），再检查[更新后的生成副本](rl-onboarding.md#252-两轮训练与权重发布闭环)是否用上新权重和对应的缓存。

### 问：同一条对话在两套训练栈里都只算两个目标，怎样看出标签多移了一次？

**把每个目标 ID 和实际取分的行号一起打印出来。** 先找答案 `2`。组合 C 用 Qwen3-0.6B 的分词器，整理数据时把答案的编号 17 放在 `labels[16]`，交给负责移位的损失函数。组合 B 换了模型和分词器，适配器把答案的编号移到与前缀末位 `P` 对齐的那一格，交叉熵直接比较同一行。两条路径都应由读完前缀时得到的那行分数去预测 `2`。

回到第 23.1 节的编码。若先在适配器里移一次，再在损失函数里移一次，计分的就从第 15、16 行变成了第 14、15 行。答案和结束符都还在，分母也仍是 2。最先暴露问题的是答案的编号 17 配到了第 14 行。

### 问：Qwen3-Next 的前四层分到两段流水线上，第二段为什么容易建错层？

**第二段的本地第 2 层，已经是全局第 4 层。** 从第 1 层开始数，前三层是 GDN，第 4 层是带输出门的全注意力。先把这个四层算例从中间切开，每段各放两层。

- **第一段**放全局第 1、2 层，两层都用 GDN。
- **第二段**放全局第 3、4 层，先用一层 GDN，再用一层带输出门的全注意力。

若每段都从 1 重新数，第二段的第 2 层也会建成 GDN。查这段最后一层时，先确认建层和装权重用的都是全局层号 4。这里应当查找 `self_attn.` 下的权重，若加载器还在找 `linear_attn.`，先核对层号偏移和层型映射。

### 问：两张卡都累积两个微批，为什么直接平均四个微批的损失会算错？

<span id="check-ch23-global-loss"></span>

**微批等权时，短回答里的每个目标占比更大。** 把答案 `2` 和结束符记作对话 A 的两个目标。对话 B 的答案 `4。` 多一个句号，共三个目标。若希望每个目标占同样的权重，就要按[第 7 章的全局归一化方法](data-parallel.md#微批累积与有效-token-归一化)分别累加整步的损失和目标数。

- rank 0 送 A、A，本地计数 $2+2=4$。rank 1 送 A、B，计数 $2+3=5$。训练器在 DP 组内求和，整步分母为 $4+5=9$。
- 假设 A、B 的损失和分别是 4、9。三条 A 加一条 B 的全局平均为 $(4+4+4+9)/9=7/3$。
- 若把每批均值等权平均，结果是 $(2+2+2+3)/4=9/4$，A 的每个目标占 $1/4\times1/2=1/8$，B 的每个目标只占 $1/4\times1/3=1/12$。按全局目标数平均，每个都占 $1/9$。

若平均损失偏小，先查提问有没有混进分母。两卡各用全局分母 9 归一化本地损失后，梯度贡献应当求和。若框架默认求平均，检查是否有补偿，避免再除一次卡数。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)
