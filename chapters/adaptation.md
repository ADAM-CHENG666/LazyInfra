# 第 23 章 · 新模型接入方法论与验收标准

用户问 `1+1?`，助手答 `2`。用这条对话给 Qwen3-0.6B 做[监督微调（SFT）](finetuning.md#181-监督目标)，我们希望模型学会答出 `2`，然后结束这一轮。按这个目标，有两次预测要计分。可换了一套训练工具，同一条样本却有三次预测计分。多出来的一次在预测什么？

从准备样本到更新权重，用到的整套工具叫**训练栈**。接入新模型时，先用已验证的训练栈跑一条样本，留下参考结果。再把同一条样本交给新训练栈，沿着一次参数更新，找两边最早出现差异的地方。

## 23.1 计算图差异分析与并行选型

### 从发布目录到第一个监督位置

原始消息里，助手只写了一个 `2`。模型还得分清谁在说话、这一轮在哪里结束。Qwen3 发布目录里的[对话模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)负责把角色和消息排成文本。排好这条对话，助手部分如下。`\n` 表示换行。

`<|im_start|>assistant\n<think>\n\n</think>\n\n2<|im_end|>\n`

`assistant` 标明接下来是助手的回答。这个模板在 `<think>` 和 `</think>` 之间放推理过程。本例只有答案，这一段就留空。`</think>` 后换两行才到 `2`。模板在 `2` 后补上结束符 `<|im_end|>`，再换一次行。**多出来的那次预测，目标就是结束符后的换行。**

分词器（Tokenizer）把排好的文本切成[词元（token）](foundations.md#从预测下一个-token-到一次参数更新)，再查出各自的词表编号（ID）。这里两个连续换行合成一个词元，与单个换行有不同的 ID。整段对话从 0 开始编号。看末尾四个位置，先把标签写在对应的词元旁边。

| 下标 | 输入词元 | ID | 标签 |
|---:|---|---:|---:|
| 15 | 答案前 `\n\n` | 271 | `-100` |
| 16 | 答案 `2` | 17 | 17 |
| 17 | 结束符 | 151645 | 151645 |
| 18 | 结束符后 `\n` | 198 | `-100` |

**输入 ID 由分词器决定，标签由训练目标决定。** 按[第 18 章的做法](finetuning.md#标签移位与忽略索引)，要给哪个词元的预测计分，就把它的 ID 抄进标签，其余位置填 `-100`，表示忽略。只保留答案和结束符，便得到 `[-100, 17, 151645, -100]`。若把尾换行也算上，最后一个标签就从 `-100` 变成 `198`。

第 15 行的标签是 `-100`，为什么还要用这一行预测 `2`？因为这里的 `-100` 忽略的是**第 14 行对这两个换行的预测**。模型依然读得到这两个换行。读到这里，它给词表里每个词元打出一个分数，这一整行分数记作 `logits[15]`。正确答案在下一格，`labels[16]` 就是 `2` 的编号 17。

第 16 行读到 `2`，再预测结束符。无论选哪些词元计分，都用[前一行预测下一格](architectures.md#预测行与标签对齐)，这就是标签移位。两边的差别只在第 17 行预测尾换行时是否计分。把参与计分的各行[交叉熵](architectures.md#23-损失函数与反向梯度的起点标签移位与单卡交叉熵手算)加起来求平均，就是这条样本的损失（loss）。多算一次，分母便从 2 变成 3。第 23.3 节会沿这条样本查到设置尾换行标签的那一步。

:::fold 复算这四个位置用到的发布文件
本例用 [Hugging Face（HF）发布版本](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 中的分词器在本地复算。图中 `tokenizer_config.json` 里的 `chat_template` 就是对话模板。给用户和助手分别填入 `1+1?` 和 `2`，设 `add_generation_prompt=False` 渲染完整对话。`generation_config.json` 管生成时的默认设置。

[![Qwen3-0.6B 的模型配置、单文件权重、分词文件和内嵌对话模板](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

分词器按词表和合并规则（图中的 BPE）编码。Transformers 按 `config.json` 建立 `Qwen3ForCausalLM`，从 `model.safetensors` 读入权重。这个版本只有一份权重文件，分多个文件发布时可按索引查找参数。
:::

### 计算图与六份接入契约

如果两边都只给答案和结束符计分，损失却不同，就比较第 15、16 行的词表分数。假如第 15 行已经不同，该从哪里查起？

把各个运算的输入和输出连起来，就得到**计算图**。沿[第 1 章的一次参数更新](foundations.md#11-数据流全景前向反向与优化器更新)，往前可以追到这两行分数用过的输入和权重，往后可以核对损失传回的梯度和更新后的权重。

对照之前，先写清楚**预期结果和核对方法**。例如，两端都应只在第 15、16 行计分，打印预测行和对应标签就能验证。这样的约定，本章称为「接入契约」。按检查对象分成下面六类。

| 契约 | 核对的证据 |
|---|---|
| 输入 | 词元、位置、可见范围、有效标签和样本拼接处的文档边界 |
| 结构 | `model_type=qwen3` 的 28 层，每层 16 个查询头、8 组键值头，词嵌入与输出层共享权重 |
| 数值 | 每段权重的来源和去向，同一输入下的前向结果与梯度 |
| 分布式 | 每个进程持有的权重、词元和训练状态，通信后的数据布局与梯度归属 |
| 训练 | 连续更新两步，与第一步后保存、重启再更新一步的结果 |
| 性能 | 同样本、同设备布局下的整步耗时、每秒非填充词元数与峰值显存 |

结构对了，数值也可能错。比如模型建出的层数和形状都符合配置，装载时却把两行权重放反了。

:::fold 从图中区分建层和装载权重
下图以第 23.3 节的组合 A 为例。上路由 Swift 准备输入，中路由 Bridge 按配置和模块规格建层，下路把发布权重填进这些层。三路在 Megatron Core 前向时汇合。层数不符，先查中路。形状正确但权重错位，先查下路。
:::

### 从显存瓶颈选择并行方案

要核对某一行权重，还得知道哪张卡存着它。这取决于训练时把什么分给了各张卡。

假设用两张显卡（GPU）做全参数微调。每张卡都放得下用 [16 位浮点格式 BF16](precision.md#141-bf16fp8fp4-的数据表示量化尺度与累加精度) 保存的 Qwen3-0.6B，也算得动单层。加上梯度和优化器留给下一步的历史数据（优化器状态），显存就不够了。

普通数据并行（DP）只分样本，每张卡仍要存一整份训练状态。改用 ZeRO 的第二阶段（ZeRO-2），两卡各常驻约一半梯度和优化器状态，权重仍各存一份。每卡一次拿到的样本组成一个微批。若每个微批只有 1 条样本，累积 4 个微批再更新，两卡合计每步 8 条。

换一个模型或加长对话，先按目标批量和长度估算[显存峰值](foundations.md#13-显存账本按张量存活时间计算峰值)，把中间结果（激活）和临时缓冲也算进去。优先解决让程序跑不起来或占用最大的那一项。

- **训练状态重复存储。** ZeRO 第一阶段分优化器状态，第二阶段再分梯度，第三阶段再分权重。全分片数据并行（FSDP）也能分摊这三项。
- **一层就放不下。** 用张量并行（TP）把一次矩阵运算分给多张卡。单层放得下但层数太多，可用流水线并行（PP）把不同层段交给不同卡。
- **长序列的激活太大。** 先试反向时重算部分激活，或用上下文并行（CP）把一条序列分段。
- **专家权重太多。** [混合专家层（MoE）](moe.md#31-从-dense-到-moe共享专家top-k-与活跃参数)按输入选择子网络（专家）。用专家并行（EP）分放专家，单个专家仍太大，再切分专家内部的矩阵（ETP）。

选出的方案还得能在现有设备上运行。比如两张卡组不出 TP=4。先在最少设备上留下参考，核对同批输入在每张卡上的分布、输出和梯度，再测整步峰值显存与耗时。一次只增加一种并行方式。

:::fold 扩到多卡前的切分检查
记下[进程编号（rank）和通信组](communication.md#61-集群中的-gpu进程与通信组)及设备连接方式（拓扑），确认设备能成组、总批量能分给各副本。

- TP 核对矩阵维度和头组能否整分、计算内核支持的布局以及能否复制键值头。PP 按全局层号查每段的起止层。
- CP 核对全注意力能否读到远端键值、递推层能否接上前段状态。EP 核对专家分组和词元发出、收回的对应关系。

切分条件不满足就降低并行度或换方案。详见[第 7 章的状态切分](data-parallel.md#72-zero-与-fsdp-的状态切分)、[第 8 章的模型切分](model-parallel.md)和[第 9 章的专家并行](expert-parallel.md#91-ep-与-etp-的切分逻辑)。
:::

若两卡用 ZeRO-2 仍超预算，重看峰值时还存着什么。权重占得多就试 ZeRO-3，激活占得多就试重计算。若冻结原模型，只训练[低秩适配（LoRA）](finetuning.md#186-lora-与-qlora)的小矩阵，梯度和优化器状态也要按新的可训练参数量重算。

## 23.2 权重转换、算子对齐与数值验收 SOP

刚才的 ZeRO-2 让每张卡保留完整权重，可以直接和参考模型逐项对照。换成 TP，一层的权重分给了两张卡。即使两边拿到的行数都对，也可能各自拿错了行。

### 权重分片实例：先确定坐标，再确定存储顺序

取预测 `2` 的第 15 行。[注意力层](architectures.md#同一行查询如何访问-kv)用权重把输入变换成查询（Q）、键（K）和值（V），这一步叫投影。Qwen3-0.6B 每两个查询头共用一组 K/V。沿用[第 8 章的按头切分](model-parallel.md#分组查询注意力的按头切分)，把一层缩成 4 个 Q 头和 2 组 K/V，分给两个进程（TP=2）。

用[通信组内的编号（rank）](communication.md#61-集群中的-gpu进程与通信组)区分两个进程。图中括号圈出了共用 K0、V0 的 Q0 和 Q1，合并投影时 rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 拿 `Q2,Q3,K1,V1`。

每个头只留一行权重，输入取 1，省去偏置。输出就等于拿到的权重。假设 Q 的四行是 10、11、12、13，K 的两行是 20、21，V 的两行是 30、31。

- 按图中顺序分组，rank 0 输出 `[10,11,20,30]`，rank 1 输出 `[12,13,21,31]`。
- 将 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两个输出变成 `[10,11,12,13]` 和 `[20,21,30,31]`。rank 0 的最后一格本该是 V0，却拿到了 Q3。

把两份错误分片按顺序拼回去，恰好能还原源权重。要查出这个错，得绕过转换器，按全局头号从源权重取行，独立算一次参考投影。

:::fold 从四行算例到实际权重映射
在 Hugging Face（HF）的线性层里，权重常按 `[out, in]` 排列，每行产生一个输出分量，每列对应一个输入分量。一个头往往占多行。记下源参数名、全局层号、切分轴和范围，以及目标模块、rank 和本地位置。TP 切矩阵轴，PP 分层，EP 分专家。若只切存储，先拼回逻辑参数再比。

按内核要求检查本地排列、漏行、重复和错序。刻意复制的部分还要核对副本与梯度同步。头内检查[旋转位置编码（RoPE）](architectures.md#rope)的分量配对，另查偏置、词表补齐行、共享参数和量化尺度。 [第 24 章的权重分片算例](24-training-onboarding.md#权重分片与本地行号)
:::

### 所有组合都按同一顺序验收

一次投影能暴露分片错位，却查不出求梯度和恢复训练时的错误。把验收排成七步标准操作流程（SOP），每一步都用上一步核对过的结果作参考。

**1. 固定参考。** 保存「1+1? → 2」的原始对话、编码结果和微批顺序，固定训练目标与初始状态。记录权重、分词器或多模态处理器、代码、算子（单个运算）的版本和执行后端。用高精度小算例查计算规则，用同精度参考衡量误差。

**2. 核对输入和权重。** 先比词元、位置、可见范围、标签偏移和忽略位置。把多篇样本[拼进一条序列（packing）](finetuning.md#184-序列打包packing)时还要对照文档边界。再按映射逐层查结构、形状、数据类型、共享关系和实际装入的数值，登记新增、忽略和复制的参数。

**3. 单独验证算子的前向和反向。** rank 0 就算读对了 V0 的值 30，也可能漏掉它对梯度的贡献。固定两端的输入、权重和后面传来的梯度（上游梯度），分别比较输出、输入梯度和权重梯度。

为看清两条路径各贡献多少，把 Q0 的输出加上两倍 V0 的输出作为测试目标。输入每增加 1，目标就增加这两行权重的加权和。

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

**5. 找到第一次偏差。** 假设第 15 行的分数超出容差。上游一处错误能影响许多层。沿计算图找到第一个超差的层，换上同一份参考激活，对齐掩码、位置和传入状态，再算一次。

- 偏差消失，沿原输入往上游查。
- 仍有偏差，在本层逐项比。投影已经是 `[10,11,12,13]`，先查 V0 的位置为何放了 Q3。投影相同，旋转后才不同，就查位置索引和旋转位置编码（RoPE）。
- 只有梯度不同，用该层实际输入、权重和同一上游梯度重放第三步。单独算对了，再查梯度累积和归约。

修正后先复验算子，再验整网。

**6. 扩到多卡，比较两次更新。** 固定全局样本和训练目标，从最小设备布局（拓扑）出发，每次增加一种并行方式。按全局坐标还原或归并激活、梯度和参数。模型很大时，先用小配置覆盖各层型和边界，再用能容纳正式权重的最小拓扑复验。

第一次更新后，保存[完整训练存档](pretraining.md#172-检查点保存与训练恢复)（Checkpoint），包括模型、优化器、学习率调度器、随机状态、下一批数据的位置和用到的精度状态。

图中上路连续运行，下路从存档重启。第二步给两路送入同一批样本，比较前向结果、梯度、参数增量和优化器状态。θ₁、θ₂ 是两次更新后的权重。图中每步一个微批，若累积多个微批就比完一次完整更新。 [第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准) · [连续运行与断点恢复](24-training-onboarding.md#连续运行与断点恢复)

**只恢复权重会漏掉动量。** 沿用 Q0 和 V0，用带动量的随机梯度下降（SGD）更新。把上步动量的一部分加到本步梯度上，再按学习率从权重里减去相应的量。

$$
m_t=\mu m_{t-1}+g_t,\qquad w_t=w_{t-1}-\eta m_t.
$$

- $t$ 在这里数更新次数，从 1 开始。$w_t$ 是第 $t$ 步更新后的权重对，按 Q0、V0 排列，初值 $w_0=(10,30)$。
- $g_t$ 是本步对两行权重的梯度。输入 $x$ 依次取 1、2，梯度分别为 $(1,2)$、$(2,4)$。
- $m_t$ 是本步动量，初值 $m_0=(0,0)$。动量系数 $\mu=0.5$，每步保留上次的一半。
- $\eta=0.1$ 是学习率，决定从权重里减去多少倍动量。

第一步动量等于梯度 (1, 2)，从初值减去 (0.1, 0.2)，得到 (9.9, 29.8)。只恢复这对权重，第二步前向仍是 $2(9.9+2\times29.8)=139$，梯度也相同。差异出在更新时。

- 连续运行或完整恢复，第二步动量为 $0.5(1,2)+(2,4)=(2.5,5)$，权重到 (9.65, 29.3)。
- 漏掉动量，第二步只减去本步梯度的 0.1 倍，权重到 (9.7, 29.4)。

两路都算出 139，更新后的权重却不同。遇到梯度一致、更新不同，优先对照步数、学习率和优化器里保存的历史。

**CPU 小模型实测。** 用发布分词器、原词表和随机初始化的一层 Qwen3（隐藏宽度 32，4 个 Q 头、2 组 KV 头）做同样的对照。用带动量的 SGD 在「1+1? → 2」上更新一次，把模型和优化器存入内存。连续与恢复两路都用「2+2? → 4。」做第二步。

两路的第二步 loss、Q 投影梯度及增量、更新后的全部参数逐元素一致。实验限于 CPU 单进程内存恢复，未覆盖发布权重、退出进程后从磁盘重启或多卡训练。

**7. 建立性能基线（Baseline）。** 少算一个目标也可能更快。用数值通过的版本作对照，固定代码、模型、样本长度分布、全局批量、精度和拓扑。预热后取相同的稳态窗口，每次只改一项。

提问 `1+1?` 不计入损失，模型仍要读它。算吞吐时每个非填充词元只数一次，监督目标数另报。记录整步耗时、吞吐、各卡峰值显存、实际内核和时间线，检查通信等待或布局转换是否抵消了提速。优化后按影响范围复验。 [第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径) · [第 22 章的交付方法](optimization.md#224-组合优化稳态交付与回退)

## 23.3 三种训练栈的职责划分与接入案例

第 15 行拿错了 V0，要查谁装载了权重。两行分数都对，损失的平均值却变了，要查谁给出了标签，又是谁数了分母。换一套训练栈，同一个问题可能要去不同的组件里查。

### 三套训练栈的职责对照

| 职责 | A · Qwen3-Next · Swift + Bridge + Megatron Core | B · Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | C · Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据与监督 | ms-swift 套用模板、编码并启动 SFT | ms-swift 编码，自建适配器交给 TorchTitan 并提供监督计数 | Hugging Face（HF）分词器与模板编码，TRL `SFTTrainer` 构造监督标签 |
| 模型与权重 | mcore-bridge 翻译 HF 配置和权重，构建 Megatron Core 模型 | TorchTitan 定义模型与切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 直接装载 HF 模型，PEFT 注入 LoRA |
| 并行与训练状态 | Megatron Core 执行 TP、PP、EP 和训练状态保存，Bridge 可另导出 HF 权重 | TorchTitan 编排第二代全分片数据并行（FSDP2）并保存训练状态，自建加载器负责数据进度 | 训练器经分布式运行库 Accelerate 接入 DeepSpeed 并保存续训状态，PEFT 导出适配器 |

按最早出错的环节选行，按训练栈选列。下面用 A 查投影权重，用 B 查分母，再用 C 找到开头多算的换行。每个模型都用自己的模板和词表建立参考。

三套配置依据公开源码核对，未做 GPU 端到端验证。前面的 CPU 实验只覆盖独立小模型。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

Swift 为 Instruct 和 Thinking 版选用不同模板。这里用 Instruct 的 `qwen3_nothinking` 编码对话，对齐标签后再查权重。

在 48 层的 Qwen3-Next Instruct 里，每四层才有一层全注意力。核对 V0 时，先看 Bridge 怎样把 `full_attention_interval` 映射为 `linear_attention_freq`，找到对应的层。再从 `num_key_value_heads` 对照 `num_query_groups`，查每组查询头拿到了哪一份 K/V。

缩小模型时也要保留三种计算。全注意力层查 Q/K/V 和控制输出比例的门，[门控增量网络（GDN）](qwen.md#qwen3-nextgated-deltanet-的状态与两-chunk-手算)查递推状态，MoE 查每个词元从 512 个路由专家中选出的 10 个专家及其结果归并。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L672-L691) · [Bridge 配置](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge 模型与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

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

这里仍由 Swift 编码对话。TorchTitan 合并多个微批的损失时，还要知道每批有多少次预测计分。数据适配器交给 `TrainingMicrobatch` 的两个计数中，`loss_token_counts` 用于主任务的损失，`routing_token_counts` 用于路由。

沿用 CPU 实验的两条对话。回答「4。」多了一个句号，正好能检验计数。表中用 `P` 代替前缀末位，`E` 表示结束符。尾换行与补齐位 `pad` 都忽略。实际接入时用 Qwen3.5 的模板和分词器重新编码。

TorchTitan 的交叉熵按同行取数，所以数据适配器先把标签左移一格，训练器直接按同行比较。看 `P` 对应的标签，它正好是下一格的答案。数移位后有几个标签不等于 `-100`，就有几个目标。 [微批接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36) · [交叉熵实现](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)

| 对话 | 输入位置末段 | 与 logits 对齐的标签末段 | 本地 `loss_token_counts` |
|---|---|---|---|
| A `1+1?` → `2` | `P, 2, E, 换行, pad, pad` | `2, E, -100, -100, -100, -100` | 2 |
| B `2+2?` → `4。` | `P, 4, 。, E, 换行, pad` | `4, 。, E, -100, -100, -100` | 3 |

对话 A 有 2 个目标，B 有 3 个。单卡累积两批或两张 DP 卡各算一批，分母都是 $2+3=5$。若每卡各累积两批，按[第 7 章的全局归一化方法](data-parallel.md#微批累积与有效-token-归一化)分别累加整步的损失和目标数。

- rank 0 送 A、A，本地计数 $2+2=4$。rank 1 送 A、B，计数 $2+3=5$。训练器在 DP 组内求和，整步分母为 $4+5=9$。
- 假设 A、B 的损失和分别是 4、9。三条 A 加一条 B 的全局平均为 $(4+4+4+9)/9=7/3$。
- 若把每批均值等权平均，结果是 $(2+2+2+3)/4=9/4$，较短的回答每个目标反而占更大权重。

若平均损失偏小，先查提问有没有混进分母。两卡各用全局分母 9 归一化本地损失后，梯度贡献应当求和。若框架默认求平均，检查是否有补偿，避免再除一次卡数。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)

:::fold 组合 B 的模型规格、数据接入与多卡复验
纯文本选 `9B`，只建文本解码器，从 `model.language_model.*` 取权重。按 `text_config` 核对 32 层中三层 GDN、一层全注意力的循环，登记跳过的视觉参数和未训练的附加模块。图文任务选 `9B_mm`，按 `vision_config` 核对图像占位符、特征和位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

自行编写训练配置和数据接入代码（recipe）。设数据并行分片数为 `N`，用 `ParallelismConfig(data_parallel_shard_degree=N)` 和 `build_model_config("9B", parallelism=parallelism)` 定义切分和模型，通过 `Trainer.Config` 接入加载器、loss、训练步数与 Checkpoint。

首次装载 HF 权重时设置 `hf_assets_path` 和 `checkpointer.initial_load_in_hf`。单机启动时用 `MODULE` 和 `CONFIG` 指定自建 recipe，让 `NGPU` 与各并行度的乘积一致，再用 `./run_train.sh --print-config` 核对解析出的配置。

拼接样本时分别检查全注意力的可见范围和 GDN 的状态边界。扩大 FSDP2 分片后比对全局 loss、梯度和恢复后的下一批。再加 TP 或 CP 时，按模型规格分别核对 GDN 的头分片或跨段历史。所引版本的 Python、PyTorch 每日构建版和模型依赖见项目安装说明。 [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py) · [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)
:::

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

上一例检查了训练器怎样数标签。回到开头的 Qwen3-0.6B，训练器数出了三个目标。先看它收到的标签里有没有尾换行。

把开头的对话作为 `messages` 交给 TRL，设 `assistant_only_loss=True`。所引版本识别出 Qwen3 模板后，换用带监督标记的[训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/trl/chat_templates/qwen3_training.jinja#L53-L81)。用这条对话实际渲染，即使设 `enable_thinking=False`，模板标出的助手回答仍包括 `2`、结束符和尾换行。

按这份标记保留词元 ID，最后四个标签就是 `[-100, 17, 151645, 198]`。要和参考端一样只给答案和结束符计分，在数据整理时把未移位的 `labels[18]` 设为 `-100`，其余非目标位置也忽略。再核对第 15、16 行的预测，分母就回到了 2。

:::fold 组合 C 的装载、可训练参数和保存方式
Transformers 已支持 `qwen3`，可直接构造 `Qwen3ForCausalLM`。装载后查词嵌入与输出层是否共享权重。新架构若尚未支持，先补配置类、模型实现和 `AutoModelForCausalLM` 注册。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

用 PEFT 的 `all-linear` 给匹配的线性层加 LoRA，对 `PreTrainedModel` 会排除输出层。记录 `requires_grad=True` 的参数，分别核对冻结权重和适配器的梯度与增量。

两卡 ZeRO-2 仍各存一份参数。批量、累积和 BF16 可在 DeepSpeed 侧设为 `"auto"`，启动后核对解析值。续训保存原生 Checkpoint，重启后对照下一批更新。发布适配器时用同一版本基座重载，比对启用与合并后的输出。

所引 TRL 提交依赖 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`，PEFT 扩展依赖 `peft>=0.18.0`，DeepSpeed 扩展依赖 `deepspeed>=0.18.6` 并排除 Transformers 5.1.0。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md#qwen3_trainingjinja) · [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed) · [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)
:::

这条对话的第一个差异出现在标签上，查到这里就能修正。要确认修正后两边的训练结果一致，还得接着比这两行的分数、梯度和下一次更新。

[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)把这套检查用到预训练（PT）和监督微调实战。强化学习（RL）还要核对生成端。[第 25 章](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob)固定前缀和动作，比较逐词元的对数概率（Logprob），再检查[更新后的生成副本](rl-onboarding.md#252-两轮训练与权重发布闭环)是否用上新权重和对应的缓存。
