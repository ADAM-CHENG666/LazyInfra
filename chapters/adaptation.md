# 第 23 章 · 新模型接入方法论与验收标准

假设你想让公开模型 Qwen3-0.6B 只给出算术题的答案。用带标准答案的样本继续训练，叫作监督微调（SFT）。先用 Hugging Face（HF）的模型库 Transformers 跑通一条参考样本。用户问「1+1?」，助手答「2」。

训练除了保存模型学到的数值（参数，也叫权重），还要为更新参数保留中间数据。若一张显卡（GPU）的显存装不下，就要让多张卡分担。负责准备数据、运行模型和更新参数的一组工具合称**训练栈**。换了训练栈，即使模型仍答「2」，它也可能在学习不同的内容。本章从这条对话追到第一次参数更新，再按[第 22 章的交付方法](optimization.md#224-组合优化稳态交付与回退)检查恢复和性能。

## 23.1 计算图差异分析与并行选型

### 从发布目录到第一个监督位置

先固定 Qwen3-0.6B 的发布版本（revision），让两端读到同一组文件。Transformers 根据 `config.json` 建立模型 `Qwen3ForCausalLM`，再从 `model.safetensors` 读取参数初值。此版本只有一份权重文件。遇到多文件发布版，先用随附索引找到每个参数所在的文件，再决定它在目标训练栈中的位置。

[![Qwen3-0.6B 的模型配置、单文件权重、分词文件和内嵌对话模板](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

目录图依据 [Hugging Face 固定 revision 文件列表](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 绘制，省略发布说明与许可文件。注意 `tokenizer_config.json` 和 `generation_config.json` 的区别。前者决定对话怎样排入输入，后者提供生成时的默认设置。只复制权重可能连题目都排得不一样。

对话模板（`chat_template`）先把角色、消息内容和结束标记排成一条序列。分词器（Tokenizer）按词表和片段合并规则（图中的 BPE）将文本切成 token，为每个单位查出词表编号（ID）。

本例只监督两个 token，即答案 `2` 和紧随其后的结束符 `<|im_end|>`。提问、角色标记、模板补入的空思考段和尾换行都置为忽略标签 `-100`。这份监督掩码只决定哪些位置要打分，模型仍能读到提问。[发布模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) · [第 18 章的监督目标](finetuning.md#181-监督目标)

因果语言模型在每一行只能读到当前位置为止，输出一组对词表里各个 token 的原始分数（logits），用来预测下一格。要防止模型在输入里看到待预测的答案，预测行和目标必须错开一格。

- $t$ 是预测行的下标，从 0 开始。`logits[t]` 预测输入的第 $t+1$ 行。
- $i$ 是答案 `2` 的输入下标。未移位的 `labels[i]` 存答案 ID，配给 `logits[i-1]`。若数据侧已把标签左移一格，训练器直接按同行计算，不能再移一次。

用上述发布模板渲染完整对话（`add_generation_prompt=False`），再用原分词器编码。末段下标 15 至 18 依次是空思考段后的换行 `\n\n`、`2`、`<|im_end|>`、尾换行 `\n`。未移位标签依次为 `[-100, 17, 151645, -100]`。配到预测行上，只有下面两行计分。

| 预测行 $t$ | 目标在输入中的下标 $t+1$ | 监督目标及 ID |
|---:|---:|---|
| 15 | 16 | 答案 `2`，ID 17 |
| 16 | 17 | 结束符，ID 151645 |

第一行里，16 是答案所在的位置，17 才是答案的 ID。到第 16 行，模型读到 `2`，要预测的已是结束符。对照两套框架时，先打印输入和有效标签，核实这两对关系。

每行用交叉熵衡量预测误差。模型给正确目标的概率越低，误差越大。两行误差之和除以 2，就是这条样本的平均损失（loss）。提问虽长，却不会增大分母。[第 2 章的移位与交叉熵手算](architectures.md#23-损失函数与反向梯度的起点标签移位与单卡交叉熵手算)

### 计算图与六份接入契约

同一对标签也可能算出不同的 loss。要找出差异，就得沿**计算图**追踪每个运算从哪些张量（多维数表）取值，结果又流向哪里。

- **前向**从输入算到损失。token ID 查表得到一行特征（词嵌入）。注意力用查询 Q 匹配可见位置的键 K，按权重汇总值 V。每路独立计算的查询叫一个头。键和值合称 KV。前馈网络（MLP）再逐行变换特征。经过多层，输出层产生 logits。
- **反向**从 loss 沿图往回求导。梯度表示参数或中间值的微小变化会怎样影响损失。
- **更新**由优化器根据梯度调整可训练参数。若冻结原模型（基座），用两个小矩阵的乘积表示权重的改变量，就可以只训练这对小矩阵。这种方法叫低秩适配（LoRA）。若前面的层装有这样的适配器（adapter），梯度仍要穿过中间的冻结层。

这条路径也划分了适配职责。主例中，Transformers 建模并读权重，TRL 管对话和训练循环，PEFT 加入 LoRA，DeepSpeed 在多卡间分配训练状态、汇总梯度。

下图改用第 23.3 节的组合 A 说明同一分工。从上到下看三条路径。Swift 处理样本，Bridge 按配置与模块规格（spec）建层，再把发布存档（Checkpoint）里的权重写到对应参数位置。三路在 Megatron Core 前向时汇合。能建出层，只证明有地方放参数，还要检查实际装入了哪些值。

接入前先约定哪些结果必须一致，留下可复查的证据，下面称为六份契约。多卡时还要记下训练进程的编号（rank）和设备的连接与分组方式（拓扑）。

| 契约 | 这次接入应留下的证据 |
|---|---|
| 输入 | 固定对话的 token、位置、可见范围及有效标签，打包时再记录文档边界 |
| 结构 | `model_type=qwen3` 实际建出的 28 层、每层 16 个 Q 头和 8 组 KV 头，以及词嵌入与输出层是否按配置共用同一份权重 |
| 数值 | 参数在源文件中的名字、全局行列和在目标模块中的存放位置，以及同输入下的前向和梯度 |
| 分布式 | 每个 rank 持有的参数、token 和状态，通信后布局及梯度归属 |
| 训练 | 两次连续参数更新，及保存重启后从同一批样本继续的结果 |
| 性能 | 数值通过后，用相同样本和拓扑取得的整步耗时、每秒处理的有效 token 数与峰值显存 |

按表从上往下查。标签错位先查模板，层型或权重不符先查建模和映射。两者都对，再查单个运算（算子）和跨卡通信。若某层把历史压入一份反复更新的状态，或根据输入选择不同子网络（专家），还要按全局层号记录状态或专家的读写范围。

### 从显存瓶颈选择并行方案

分布式契约取决于怎样切分模型。先留一份单卡或最少设备的参考，再按目标批量和序列长度估算显存。除了权重和梯度，还有优化器留给下一步的数据（优化器状态）、前向留下的中间结果（激活）和临时缓冲。同时遇到两类压力，先处理让程序无法启动的限制，或峰值时占用最大的一项。

1. **按主导开销选候选。**

   - 训练状态副本太多 → 普通数据并行（DP）让各卡处理不同样本，每卡仍存完整训练状态。ZeRO 按阶段依次切分优化器状态、梯度和参数。全分片数据并行（FSDP）也能把三者分摊到各卡。
   - 单层投影（用权重矩阵变换特征）放不下 → 张量并行（TP）把一次矩阵运算分给多张卡。
   - 单层放得下但模型太深 → 流水线并行（PP）把前后几段层分给不同设备接力计算。
   - 长序列的激活太大 → 少存一些、反向时重算，或用上下文并行（CP）把一条序列切段，跨卡传递必要的历史。
   - 专家权重占主导 → 专家并行（EP）把不同专家放到不同卡。单个专家仍过大，再用专家内部的张量并行（ETP）。

   切分细节见[第 7 章的状态切分](data-parallel.md#72-zero-与-fsdp-的状态切分)、[第 8 章的模型切分](model-parallel.md)和[第 9 章的专家并行](expert-parallel.md#91-ep-与-etp-的切分逻辑)。
2. **先过合法性检查。** 设备数必须能组成所需的并行组，总批量要能分给各副本。每个副本一次送入的小批数据叫微批。TP 要核对头组、矩阵维度能否整分、是否允许复制 KV 头，以及执行计算的程序（内核）支持哪些布局。PP 检查阶段内全局层号，CP 检查回读所有可见位置的全注意力能否取到远端 K/V，递推层能否接上前段状态，EP 检查专家分组及发给专家的 token 能否对应收回。任何一项不满足，就减小并行度或返回上一步换候选。
3. **验正确性，再测整步。** 对齐同批输入的局部布局、输出和梯度，再测目标长度与批量下的整步峰值显存和耗时。任一不达标就重选。通过后若还有瓶颈，每次只增加一种并行方式再测。

例如，计划用两张卡训练 Qwen3-0.6B，单层和用 16 位浮点格式（BF16）保存的基座都放得下，估算显示全参 SFT 的梯度与优化器状态先超预算。先试两卡 DP 加 ZeRO-2。每卡保留完整参数，只需常驻约一半梯度和优化器状态。每卡一次读 1 条，累积 4 次梯度再更新，每步共 8 条样本。TP=4 需要四张卡，在这里无法成组。

若 ZeRO-2 仍达不到峰值预算，先查重测时最占显存的张量。参数占主导就试能分片参数的 ZeRO-3，长序列激活占主导就先试重计算。若目标允许只训练 LoRA，先按新的可训练参数量重新做这份账。这是选型示例，是否满足预算要靠整步实测。

## 23.2 权重转换、算子对齐与数值验收 SOP

SOP 指可重复执行的标准操作流程。先在参考端留存「1+1? → 2」的输入和结果。复用 Transformers 的模型定义时，可直接核对装载值和可训练参数。若目标实现要把 Q/K/V 的三次线性变换（投影）合并后再切给不同进程，就得先证明每个进程读到了正确的行。

### 权重分片实例：先确定坐标，再确定存储顺序

Qwen3-0.6B 每两个 Q 头共用一组 K/V。将一层的头数缩成 4 个 Q 头和 2 组 K/V，模拟 TP=2 的两份分片，便于沿这条样本核对每个 rank 上的投影。HF 线性层权重常按 `[out, in]` 存储，每行产生一个输出分量，每列对应一个输入分量。沿输出侧的头维分组切分时，rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 应拿 `Q2,Q3,K1,V1`。图中括号只圈出 rank 0 的四段。先按头号确认归属，再核对合并计算的内核要求它们在本地按什么顺序排放。

把每个头和进入这层的激活都缩成一维。省略偏置（额外加的常数），Q 的四行取 10、11、12、13，K 的两行取 20、21，V 的两行取 30、31。把答案前一行的输入换成标量 1 来验算，rank 0 的投影应为 `[10,11,20,30]`，rank 1 应为 `[12,13,21,31]`。

如果把 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两卡仍各有四行，但 rank 0 会读到 `[10,11,12,13]`，rank 1 会读到 `[20,21,30,31]`。导出时若只按 rank 把两份错误分片接回去，源张量照样能逐值复原。所以参考投影要绕过转换器，直接从源权重按头号取行。

实际映射表应把全局层号、源参数名、切分维度和范围、目标模块、本地存放位置（槽位）及持有它的 rank 对起来。还要核对头内分量、旋转位置编码（RoPE）按位置旋转的分量对、偏置、词表补齐行（padding）、共享参数和低精度数值的换算比例（量化尺度）。逐 rank 查切片有没有漏、重或错序，对刻意复制的区段检查副本及梯度同步规则。PP 的层号、EP 的专家号、TP 的矩阵轴是不同坐标。FSDP 或 ZeRO 若只切存储，可将各片聚合回逻辑参数再对照。[第 24 章的权重分片算例](24-training-onboarding.md#权重分片与本地行号)

### 所有组合都按同一顺序验收

**1. 固定一份可以重放的参考。** 记录发布权重、分词器或多模态输入处理器的版本、两端代码和算子版本、实际执行计算的后端、训练目标及初始状态。保存「1+1? → 2」的原始样本、编码结果和微批顺序，并固定前向、反向、本地累加和跨卡汇总（归约）的精度。用高精度小实现检验语义，用同精度参考衡量误差。初查时可关闭随机丢弃部分激活的 dropout 等机制，验收目标配置时再覆盖它们。

**2. 检查输入、结构和装载值。** 从固定样本比到算子入口，逐项核对 token、位置、可见范围、标签偏移、忽略位置和多篇样本拼在同一序列时的边界（packing）。再核对层型、参数形状、数据类型（dtype）、共享关系和实际装载值，登记新增、忽略或复制的权重。把两端参数对应到同一逻辑坐标，后续才能区分装载错误和计算错误。

**3. 用小输入检查单个算子的前向和反向。** 前向值可以相同，求导路径却可能断开。要排除后续层的干扰，两端固定输入、权重和从后面传来的梯度（上游梯度），比较输出、输入梯度和参数梯度。

沿用 rank 0 的四行投影。为单独测两条求导路径，把 Q0 的输出加上两倍 V0 的输出作为标量目标。输入梯度是这两行权重按各自系数加权的和。

$$
L=x(w_Q+2w_V),\qquad \frac{\partial L}{\partial x}=w_Q+2w_V.
$$

- $x$ 是本地输入，取 1。
- $w_Q$、$w_V$ 是 Q0、V0 的标量权重，分别取 10、30。
- $L$ 是测试目标，两个输出的系数为 1、2。按图中四行的顺序，上游梯度是 `[1,0,0,2]`。
- $\partial L/\partial x$ 表示输入变化对目标的影响，即本地输入梯度。

代入得到 $1\times10+2\times30=70$。目标里两行权重的系数分别为 $x$ 和 $2x$，其余两行不参与。代入 $x=1$，四行权重的梯度就是 `[1,0,0,2]`。若只保留 V0 的前向值 30，却切断它的求导路径，目标仍是 70，输入梯度却只剩 10，V0 的权重梯度变成 0。实际算子还应分别触发它支持的因果边界、状态清零、跨段历史或专家结果归并。

前向用 8 位浮点数（FP8）、反向用 BF16 时，先对齐 FP8 格式、共用同一尺度的范围、舍入与饱和规则（越界时取边界值）及累加方式，再比较前向。再用同一上游梯度，按反向实际取用的操作数构造参考，检查输入和权重梯度。反向读到的可能是高精度原值，也可能是从低精度数值还原的近似值。记录累加和归约精度，并以实际内核或数据类型确认走到了指定路径。[Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

**4. 拼回模型，按同一口径对比。** 单算子通过后，再把完整对话送进模型。先比第 15、16 行的词表 logits，再分别比较两行交叉熵的和、分母 2 和梯度。只比平均值，分子和分母的错误可能相互抵消。若目标模型还有递推或路由分支，就额外记录状态和专家选择。微批和数据副本的有效监督数不相同时，用第 23.3 节的两条对话核对归约。

比较前声明检查位置、指标和过线条件。本应有限的张量先排查无效数值（NaN）和无穷大（Inf），token ID、监督掩码、参数来源坐标等离散量逐项比较。浮点量可同时报告最大绝对误差和相对误差，近零值用绝对误差判定。相同设置重复运行可测出非确定性波动，不同归约顺序也可能改变末位。结合这些波动和训练对梯度、更新的敏感性，预先确定允许的误差（容差），再评估候选结果。选择专家的过程叫路由。可先固定分数核对选择规则，再检查实际低精度下接近平局的选择变化及其影响。[PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**5. 沿计算顺序找到首次偏差。** 早期一处错误会传给后续各层。若第四步超差，就沿计算图补记各层输出，找到第一个超差的边界。先把两端这一层的输入换成同一份参考激活，并对齐掩码、位置及进入本层的状态。若偏差消失，向上游追原输入。若仍有偏差，就在同一层逐个对照中间量。QKV 投影已偏时先查源行和槽位。若投影吻合、位置处理后才偏，再查位置索引和 RoPE。比如本地投影已是 `[10,11,12,13]`，先用同一个标量 1 重放，确认 V0 槽位是否读成了 Q3。

定位到单个算子后，用采集到的输入和权重重放第三步。前向和 loss 吻合而梯度偏离时，固定上游梯度再测反向。若独立重放通过而整网梯度仍偏，沿梯度的归约和累积路径查。修正后先复验算子和整网，再扩大拓扑。

**6. 从最小拓扑扩到多卡和多步。** 以通过的整网结果作为参考，保持全局样本和训练目标，每次只增加一种并行方式。按逻辑坐标还原或归并局部激活、梯度和参数，再验目标组合。首步的梯度或优化器状态有偏差，会改变第二步读到的权重，所以至少比较两次连续更新中的梯度、参数增量和优化器状态。模型太大时，先用小配置覆盖各层型和关键边界，再用能容纳完整模型的最小拓扑验正式权重。小配置的结论只覆盖实际运行的部分。

**恢复后要用同一批数据完成下一次更新。** 第一步后保存完整训练存档（Checkpoint），包括模型、优化器、控制更新步幅的学习率调度器、随机状态、指向下一批数据的游标及实际用到的精度状态。发布权重只给出参数值，缺少的历史会改变下一次更新。

图中上路连续运行，下路从存档重启。先确认两路取到同一批，再比较前向、梯度、参数增量和优化器状态。图中每步一个微批，参数 θ₁ 和 θ₂ 分别是两步更新后的完整权重。若累积多个微批，就要比完一次完整更新。梯度相同、更新不同，先查步数、学习率和优化器保存的历史统计量。 [第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准) · [连续运行与断点恢复](24-training-onboarding.md#连续运行与断点恢复)

**动量恢复算例。** 沿用上面的测试目标和两行权重，用带动量的随机梯度下降（SGD）更新。动量把上一步的部分历史加到本步梯度上。权重沿合成方向的反方向移动。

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

检查加载后的动量就能发现遗漏。若只观察模型计算结果，需比较第二步参数增量才能看出来。

**已运行的 CPU 实验。** 前面的算例只测缩小投影。再用发布分词器和随机初始化的一层 Qwen3 检查完整前反向。它保留发布词表，隐藏宽度为 32，有 4 个 Q 头和 2 组 KV 头。用带动量的 SGD 学完「1+1? → 2」，把模型和优化器保存到内存中的存档。连续和恢复两路都用「2+2? → 4。」做第二步。

两路的第二步 loss、Q 投影梯度和增量、更新后的全部参数逐元素一致。这只验证了 CPU 单进程内的小模型恢复，未覆盖发布权重、退出进程后的磁盘重启或真实多卡。

**7. 从数值通过的版本建立性能基线（Baseline）。** 用它做速度对照，避免把少算目标当成提速。固定代码、模型、样本长度分布、全局批量、精度和拓扑，跳过启动预热，在运行稳定后用相同的测量窗口比较。一次只改一个条件，记录实际命中的内核、整步耗时、有效吞吐（每秒处理的非填充 token 数）、各 rank 的峰值显存和时间线。提问也消耗计算量，计入吞吐时每个位置只算一次，监督目标数另报。一个内核提速，若新增的布局转换或通信等待抵消了收益，整步吞吐就不会随之提高。优化后按影响范围重跑前反向、多步或恢复检查，再更新性能记录。[第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径)

## 23.3 三种训练栈的职责划分与接入案例

前两节确定了要比较的证据。下表把责任分到具体组件，FSDP2 指第二代全分片数据并行。换成另一套训练栈，同一条「1+1? → 2」仍可用于核对监督范围，但各模型要用自己的模板和权重建立参考，不能跨模型比较具体的 ID 和分数。

### 三套训练栈的职责对照

| 职责 | A · Qwen3-Next · Swift + Bridge + Megatron Core | B · Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | C · Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据与监督 | ms-swift 套用模板、编码并启动 SFT | ms-swift 编码，自建适配器交给 TorchTitan 并提供监督计数 | HF tokenizer 与模板编码，TRL `SFTTrainer` 构造监督标签 |
| 模型与权重 | mcore-bridge 翻译 HF 配置和权重，构建 Megatron Core 模型 | TorchTitan 定义模型与切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 直接装载 HF 模型，PEFT 注入 LoRA |
| 并行与训练状态 | Megatron Core 执行 TP、PP、EP 和训练状态保存，Bridge 可另导出 HF 权重 | TorchTitan 编排 FSDP2 并保存训练状态，自建加载器负责数据进度 | 训练器经分布式运行库 Accelerate 接入 DeepSpeed 并保存续训状态，PEFT 接管 adapter 导出 |

按**最先出错的环节**选行，再按训练栈选列。例如标签正确、平均 loss 却不对，组合 B 要沿数据适配器追到监督计数。若本地投影已错，组合 A 先查 Bridge 映射，组合 C 则从 Transformers 装载值查起。

下文依据公开配置和所引版本源码核对职责，启动片段只保留关键参数。第 23.2 节的 CPU 实验不包含三套训练栈，三者都未做 GPU 端到端验证。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

Swift 给 Qwen3-Next 的 Instruct 和 Thinking 版本注册了不同的模板。先用 Instruct 的 `qwen3_nothinking` 重新编码短对话，查看回答和结束符的标签。Bridge 将 HF 的 `num_key_value_heads` 映射为 `num_query_groups`，把 `full_attention_interval` 对应到 `linear_attention_freq`。Instruct 版共 48 层，每四层有一层全注意力。在混合专家（MoE）层，每个 token 从 512 个路由专家中选 10 个。

缩小模型时仍要保留三种计算。门控增量网络（GDN）逐步修正历史汇总，检查递推状态。全注意力回查各位置，检查 Q/K/V 及控制输出保留比例的门。MoE 把 token 发给选中的专家，检查专家编号及结果归并。按全局层号追溯 PP 或虚拟流水线（VPP，每个设备承担多个不连续的层段）的本地切片。启用多 token 预测（MTP，额外预测更远的词）时，两端须使用相同训练目标。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L672-L691) · [Bridge 配置](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge 模型与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

序列并行（SP）在 TP 组内按序列位置分摊部分激活。所引 Swift 版本默认关闭 SP。Core `core_v0.18.0` 的 MoE 前向在训练模式下检查注意力 TP 组，组大小大于 1 且 SP 关闭会抛出 `ValueError`。因此用 TP > 1 建这套 MoE 训练拓扑时，需显式传 `--sequence_parallel true`。TP = 1 时可以省略，Swift 会把打开的 SP 关掉。

以下片段中 `HF_MODEL` 和 `SFT_DATA` 分别指定模型和数据，`TP` 是张量并行组的设备数。这里更新全部参数，实际启动还要补上设备数、PP、EP、批量、学习率与输出路径。官方 LoRA 示例另注明 packing 需要 `mcore-bridge>=1.4.0`。 [Swift 参数默认值](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L637-L643) · [TP = 1 时的处理](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L963-L966) · [Core MoE 检查](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/transformer/moe/moe_layer.py#L620-L624) · [Swift 官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh)

```bash
megatron sft --model "$HF_MODEL" --dataset "$SFT_DATA" \
  --bridge_backend mcore-bridge --template qwen3_nothinking \
  --tuner_type full --bf16 true --save_safetensors false \
  --tensor_model_parallel_size "$TP" --sequence_parallel true
```

首次用固定 HF 快照装载。恢复时保持拓扑和非流式数据不变，给 `--mcore_model` 指定 Core 原生 Checkpoint，并设置 `--finetune false`。比较已消费样本数、下一批标签与参数增量。Swift 对此模型要求 `transformers>=4.57`，Quick Start 推荐范围含 `megatron-core>=0.18,<0.21`、`mcore-bridge>=1.6.5`、`transformer-engine>=2.3`。具体三仓调用见[第 24 章的训练栈职责与入口](24-training-onboarding.md#训练栈职责与调用入口)。 [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py) · [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md#L80-L95)

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

从同时支持图像和文本的发布权重做纯文本 SFT 时，TorchTitan 的 `9B` 规格只构建负责逐词预测的文本解码器，从 `model.language_model.*` 读取对应权重。按 `text_config` 检查 32 层里三层 GDN、一层全注意力的循环，登记跳过的视觉参数和未训练的附加模块。用 `9B_mm` 接图文任务时，再按 `vision_config` 检查图像占位符、特征及位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

模型装好后，数据适配器还要把 Swift 的编码结果转成 TorchTitan 的微批对象 `TrainingMicrobatch`。其接口需要本地监督计数 `loss_token_counts` 和供路由使用的计数 `routing_token_counts`。下表只核对主任务的监督计数。

这里沿用 `1+1?` → `2`，增加 `2+2?` → `4。`，把长前缀和 token ID 换成便于手算的符号。实际接入 Qwen3.5 时，用目标模板和 tokenizer 重新编码，再逐位检查标签。

- `P` 是前缀末位，它负责预测答案首字，之前所有预测行忽略。
- `E` 表示受监督的 `<|im_end|>`。末尾换行和补齐位 `pad` 都不计入监督。

使用 TorchTitan 的交叉熵时，将与输入同位置的标签向左移一次，令 `labels[t]` 对应 `logits[t]`，再数已对齐标签内不等于 `-100` 的位置。 [微批接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36) · [交叉熵实现](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)

| 对话 | 输入位置末段 | 与 logits 对齐的标签末段 | 本地 `loss_token_counts` |
|---|---|---|---|
| A `1+1?` → `2` | `P, 2, E, 换行, pad, pad` | `2, E, -100, -100, -100, -100` | 2 |
| B `2+2?` → `4。` | `P, 4, 。, E, 换行, pad` | `4, 。, E, -100, -100, -100` | 3 |

对话 B 多了一个受监督的句号，故 A、B 各一条时，无论单卡累积两批，还是两张 DP 卡各送一批，分母都是 $2+3=5$。若各卡都累积两批，分别累加损失和有效监督数，再用前者除以后者，才能让每个受监督的 token 权重相同。

- rank 0 送 A、A，本地计数 $2+2=4$。rank 1 送 A、B，计数 $2+3=5$。训练器在 DP 组内求和，整步分母为 $4+5=9$。
- 假设 A、B 的损失和分别是 4、9。三条 A 加一条 B 的全局平均为 $(4+4+4+9)/9=7/3$。
- 若把每批均值等权平均，结果是 $(2+2+2+3)/4=9/4$，较短的回答每个目标反而占更大权重。

即使标签都正确，误把提问也计入分母仍会缩小 loss 和梯度。若各卡已用全局分母 9 归一化本地损失，梯度贡献应当求和。若框架默认取平均，先核对有无补偿，避免再除一次卡数。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)

训练配置和数据接入代码（recipe）需自行实现。设 `N` 为数据并行分片数。用 `ParallelismConfig(data_parallel_shard_degree=N)`、`build_model_config("9B", parallelism=parallelism)` 和 `Trainer.Config` 接上自建加载器、loss、训练步数与 Checkpoint。首次装载 HF 权重时设置 `hf_assets_path` 和 `checkpointer.initial_load_in_hf`，单机启动时用 `MODULE` 和 `CONFIG` 指定自建 recipe，令 `NGPU` 与其并行度乘积一致，再用 `./run_train.sh --print-config` 核对解析出的配置。

拼接样本时分别检查全注意力的可见范围和 GDN 的状态边界。扩大 FSDP2 分片后比对全局 loss、梯度和恢复后的下一批。再加 TP 或 CP 时，按模型规格分别核对 GDN 的头分片或跨段历史。所引版本的 Python、PyTorch 每日构建版和模型依赖见项目安装说明。 [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py) · [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

本章主线的 `qwen3` 已能由 Transformers 直接构造 `Qwen3ForCausalLM`。装载后检查词嵌入与输出层是否仍共享权重。换成尚未支持的架构时，先补配置类、模型实现和 `AutoModelForCausalLM` 注册。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

1. 把 `1+1?` → `2` 作为 `messages` 样本交给 TRL。设 `assistant_only_loss=True`，固定版本会为识别到的 Qwen3 模板换用带监督标记的训练模板。助手掩码的范围可能大于本章的两个目标。[该训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/trl/chat_templates/qwen3_training.jinja#L53-L81)即使设 `enable_thinking=False` 也把尾换行纳入标记。按第 23.1 节的目标，在数据整理阶段检查未移位标签，只保留答案 `2` 和 `<|im_end|>`，把空思考段、尾换行、提问及填充等其余位置置为 `-100`，再核对最终有效数为 2。
2. 用 PEFT 的 `all-linear` 将 LoRA 挂在匹配的线性层上。对于 `PreTrainedModel`，它排除输出层。记录实际允许求导（`requires_grad=True`）的参数名单，做一步对照，检查冻结参数和 LoRA 参数的梯度、增量是否符合预期。
3. 如果扩到两卡并选 ZeRO-2，梯度和优化器状态按 DP 分片，各卡仍持有模型参数。Trainer 与 DeepSpeed 共享的批量、累积和 BF16 设置可以在 DeepSpeed 侧写成 `"auto"`，启动后从实际配置核对。检验恢复时保存原生训练 Checkpoint，重启后取与连续运行相同的下一批对照更新。发布 adapter 时，再用同一 revision 的基座重载，比较启用与合并后的输出。

所引 TRL 提交依赖 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`，PEFT 扩展依赖 `peft>=0.18.0`，DeepSpeed 扩展依赖 `deepspeed>=0.18.6` 并排除 Transformers 5.1.0。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md#qwen3_trainingjinja) · [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed) · [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)

拿到输入、分片和恢复的对照记录后，可跟随[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)走完预训练（PT）和监督微调的接入流程。强化学习（RL）还要核对生成端。[第 25 章](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob)固定前缀和动作，比较逐 token 的对数概率（Logprob），再检查[更新后的生成副本](rl-onboarding.md#252-两轮训练与权重发布闭环)是否用上新权重和对应的缓存。
