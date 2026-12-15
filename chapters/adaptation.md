# 第 23 章 · 新模型接入方法论与验收标准

假设你想通过[监督微调（SFT）](finetuning.md#181-监督目标)让 Qwen3-0.6B 做算术题时只给答案。拿一条训练样本「1+1? → 2」试试。换了一套训练工具，模型照样回答「2」。仔细看两边的训练记录，一边只给答案和结束符打分，另一边连最后的换行也算了一次。同一个回答，训练目标却变了。

从准备样本到更新权重，负责这些工作的一组工具合称**训练栈**。本章以 Hugging Face（HF）的 Transformers 模型库为参考，把 Qwen3-0.6B 接到新的训练栈上。用这道题找出参与打分的两行，追踪它们怎样影响权重。扩到多卡或中途停机再恢复，也沿这条路径核对。最后按[第 22 章的交付方法](optimization.md#224-组合优化稳态交付与回退)比较性能。

## 23.1 计算图差异分析与并行选型

### 从发布目录到第一个监督位置

排查这个换行，先让两端读到同一个发布版本（revision）的文件。Transformers 按 `config.json` 建立模型 `Qwen3ForCausalLM`，从 `model.safetensors` 读入模型参数，也就是权重。这个版本的权重都在一个文件里。若分成多个文件，先查随附的索引，找到各个参数。

[![Qwen3-0.6B 的模型配置、单文件权重、分词文件和内嵌对话模板](../figures/ch23-qwen3-release.svg)](../figures/ch23-qwen3-release.svg)

图中还有两份容易混淆的配置。`generation_config.json` 提供生成回答时的默认设置。要查一轮对话怎样排成训练输入，得看 `tokenizer_config.json` 里的对话模板（`chat_template`）。图中省略了说明和许可文件。 [Hugging Face 固定 revision 文件列表](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

模板把用户和助手的角色、消息、结束标记及换行排成一段文本。分词器（Tokenizer）按词表和片段合并规则（图中的 BPE）把它切成 [token](foundations.md#从预测下一个-token-到一次参数更新)，为每个 token 查出词表编号（ID）。

用[发布模板](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)渲染完整对话（`add_generation_prompt=False`），从 0 开始编号。末尾四个位置的下标是 15 到 18，依次是空思考段后的换行 `\n\n`、答案 `2`、结束符 `<|im_end|>` 和尾换行 `\n`。

两端都读到了尾换行，接下来才是分歧所在。按[第 18 章的监督目标](finetuning.md#181-监督目标)来设标签，本例只给答案和结束符打分，把提问、角色标记、空思考段和尾换行的标签都设成 `-100`，表示忽略。这样得到的**监督掩码**只决定哪些位置计分，模型预测答案时照样读得到提问。

有了目标，还要找对给它打分的那一行。因果语言模型读到当前位置，输出一组对词表中各个 token 的原始分数（logits），用来预测下一格。给 `2` 打分时，模型应当刚好读到它前面的换行。[预测行与目标位置](architectures.md#预测行与标签对齐)就这样错开了一格。

- $t$ 是预测行的下标，从 0 开始。`logits[t]` 预测输入的第 $t+1$ 行。
- $i$ 是答案 `2` 在输入中的下标。未移位的 `labels[i]` 存答案 ID，配给 `logits[i-1]`。若数据侧已把标签左移一格，训练器就直接按同行计算。

末尾四个位置的未移位标签是 `[-100, 17, 151645, -100]`。逐个把有效标签配给前一行，就得到这条样本的两次预测。

| 预测行 $t$ | 目标在输入中的下标 $t+1$ | 监督目标及 ID |
|---:|---:|---|
| 15 | 16 | 答案 `2`，ID 17 |
| 16 | 17 | 结束符，ID 151645 |

看表中第一行，16 是答案 `2` 在输入中的下标，17 是它在词表里的编号。到第 16 行，模型已经读到 `2`，要预测的是结束符。对照两套训练栈时，打印输入和标签，先核实这两对关系。

每一行用交叉熵衡量预测误差，给正确目标的概率越低，误差就越大。把两行误差相加再除以 2，就是平均损失（loss）。如果误把尾换行也算进去，第 17 行就得学着预测换行，分母也从 2 变成了 3。第 23.3 节会在实际训练模板里找到这个换行。 [第 2 章的移位与交叉熵手算](architectures.md#23-损失函数与反向梯度的起点标签移位与单卡交叉熵手算)

### 计算图与六份接入契约

如果两边都只给这两行打分，loss 却仍有差异，就要追问第 15、16 行的分数从哪里来。把每个运算的输入和输出连起来，就得到**计算图**。沿着[第 1 章的一次参数更新](foundations.md#11-数据流全景前向反向与优化器更新)，看这两行分数怎样算出来，又怎样影响权重。

- **前向算出分数和损失。** 用 token ID 查表得到特征（词嵌入）。每层的[注意力](architectures.md#同一行查询如何访问-kv)用查询 Q 匹配可见位置的键 K，按权重汇总值 V。每路查询叫一个头，键和值合称 KV。前馈网络（MLP）再逐行变换特征。经过多层，输出层给出 logits，取出那两行计算 loss。
- **反向找出哪些参数影响了损失。** 从 loss 沿图往回求导，得到梯度，表示参数或中间值的微小变化会怎样影响 loss。
- **优化器用梯度更新可训练参数。** 可以更新全部参数，也可以冻结原模型（基座），只训练一对小矩阵，用它们的乘积表示权重改变量。这就是[低秩适配（LoRA）](finetuning.md#186-lora-与-qlora)。若这对小矩阵组成的适配器（adapter）装在前面的层，梯度仍要穿过后面的冻结层才能到达它。

这三步往往由几个工具合作完成。以本章的 Qwen3-0.6B 为例，TRL 处理对话和训练循环，Transformers 建模并装载权重，PEFT 给模型加上 LoRA。扩到多卡时，DeepSpeed 负责分配训练状态、汇总梯度。多出一个监督目标时，先查 TRL 送进模型的样本。若可训练的参数不对，就去看 PEFT 实际装上了哪些适配器。

换一套训练栈，分工也会变。下图以第 23.3 节的组合 A 为例。上路是 Swift 准备的输入。中路由 Bridge 按配置和模块规格（spec）建层，下路把发布存档（Checkpoint）里的权重填进这些层。三路在 Megatron Core 前向时汇合。中路决定层数和形状，下路决定每个位置实际装入了哪些值。分开查这两路，才能发现形状正确、内容错位的权重。

把每个环节需要留下的证据列出来，就有了下表的六份接入契约。多卡训练时，一份权重可能分散在几个进程里，还要记下[进程编号（rank）和通信组](communication.md#61-集群中的-gpu进程与通信组)，以及设备的连接与分组方式（拓扑）。

| 契约 | 这次接入应留下的证据 |
|---|---|
| 输入 | 固定对话的 token、位置、可见范围及有效标签，打包时再记录文档边界 |
| 结构 | `model_type=qwen3` 实际建出的 28 层、每层 16 个 Q 头和 8 组 KV 头，以及词嵌入与输出层是否按配置共用同一份权重 |
| 数值 | 参数在源文件中的名字、全局行列和在目标模块中的存放位置，以及同输入下的前向和梯度 |
| 分布式 | 每个 rank 持有的参数、token 和状态，通信后布局及梯度归属 |
| 训练 | 两次连续参数更新，及保存重启后从同一批样本继续的结果 |
| 性能 | 数值通过后，用相同样本和拓扑取得的整步耗时、每秒处理的非填充 token 数与峰值显存 |

按表中的「输入」查有效标签，能找到多算的换行。按「结构」核对层数和头数后，还要按「数值」检查每段权重的来源。遇到把历史压入一份状态的递推层，或按输入选择不同子网络（专家）的[混合专家层（MoE）](moe.md#31-从-dense-到-moe共享专家top-k-与活跃参数)，还要按全局层号记录状态或专家的读写范围。

### 从显存瓶颈选择并行方案

要写清「分布式」这一行，先得决定每张卡分担什么。假设用两张显卡（GPU）给 Qwen3-0.6B 做全参数 SFT。用 [16 位浮点格式 BF16](precision.md#141-bf16fp8fp4-的数据表示量化尺度与累加精度) 保存基座时，每张卡都放得下完整参数，也能算完单层。加上梯度和优化器留给下一步的数据（优化器状态），显存却超了预算。

普通数据并行（DP）把不同样本分给两张卡，每张卡仍存完整的训练状态。这个例子里，可以先试 ZeRO 的第二阶段（ZeRO-2），让两张卡分摊梯度和优化器状态，每卡常驻约一半，参数仍各存一份。每卡一次送入的小批数据叫微批。每个微批 1 条样本，累积 4 次梯度再更新，两卡每步共处理 8 条。

换个模型或把对话拉长，最占显存的部分也会变。可以先保留单卡或最少设备的参考结果，按目标批量和序列长度，估算权重、梯度、优化器状态、前向保存的中间结果（激活）和临时缓冲的[显存峰值](foundations.md#13-显存账本按张量存活时间计算峰值)。优先解决让程序无法启动的限制，或峰值时占用最大的一项。

1. **针对最占显存的部分选择方案。**

   - 训练状态副本太多 → ZeRO 第一阶段切分优化器状态，第二阶段再切梯度，第三阶段连参数也切分。全分片数据并行（FSDP）也能把三者分摊到各卡。
   - 单层投影（用权重矩阵变换特征）放不下 → 张量并行（TP）把一次矩阵运算分给多张卡。
   - 单层放得下但模型太深 → 流水线并行（PP）把前后几段层分给不同设备接力计算。
   - 长序列的激活太大 → 少存一些、反向时重算，或用上下文并行（CP）把一条序列切段，跨卡传递必要的历史。
   - 专家权重占主导 → 专家并行（EP）把不同专家放到不同卡。单个专家仍过大，再用专家内部的张量并行（ETP）。

   切分细节见[第 7 章的状态切分](data-parallel.md#72-zero-与-fsdp-的状态切分)、[第 8 章的模型切分](model-parallel.md)和[第 9 章的专家并行](expert-parallel.md#91-ep-与-etp-的切分逻辑)。
2. **检查切分能否成立。** 先算设备数能否组成并行组、总批量能否分给各副本。比如两张卡就组不出 TP=4。再看各组的切分边界。TP 要检查头组和矩阵维度能否整分，执行计算的程序（内核）支持哪些布局，是否允许复制 KV 头。PP 要查各阶段对应的全局层号。CP 要让全注意力取到远端 K/V，递推层接上前段状态。EP 要确认专家分组和送出的 token 能一一对应收回。条件不满足，就降低并行度或换方案。
3. **在目标负载下试跑。** 先对齐同批输入的局部布局、输出和梯度，再测目标长度与批量下的整步峰值显存和耗时。若仍有瓶颈，每次只增加一种并行方式，便于判断收益来自哪里。

回到两卡算例，若 ZeRO-2 实测仍超预算，先查显存达到峰值时哪些张量还在。参数占主导就试能切分参数的 ZeRO-3，长序列激活占主导就先试重计算。若训练目标允许只训练 LoRA，可训练参数量变了，要重新估算梯度和优化器状态。

## 23.2 权重转换、算子对齐与数值验收 SOP

并行方案决定了每个进程应该拿到什么。刚才的 ZeRO-2 让两张卡各存完整参数，复用 Transformers 建模时，可以直接核对装载值和可训练参数。换成 TP，同一层的权重可能要拆开分给两张卡。若目标实现还把 Q、K、V 的三次投影合成一次计算，就要把源文件里的行号对应到每张卡上的头号。

### 权重分片实例：先确定坐标，再确定存储顺序

取预测 `2` 的第 15 行，看看它经过一层注意力时用到了哪些权重。Qwen3-0.6B 每两个 Q 头共用一组 K/V。沿用[第 8 章的按头切分](model-parallel.md#分组查询注意力的按头切分)，把这一层缩成 4 个 Q 头和 2 组 K/V，模拟 TP=2。分给 rank 0 的 Q0、Q1 都要用 K0、V0，所以 rank 0 应拿 `Q0,Q1,K0,V0`，rank 1 则拿 `Q2,Q3,K1,V1`。图中括号圈出了 rank 0 所需的四段，核对时先看它们来自哪些头，再看本地内核要求怎样排列。

HF 线性层权重常按 `[out, in]` 存储，每行产生一个输出分量，每列对应一个输入分量。把每个头和输入都缩成一维，省略偏置（额外加的常数）。将第 15 行的输入换成 1，投影输出就等于取到的权重。给 Q 的四行权重取 10、11、12、13，K 取 20、21，V 取 30、31。按图中顺序，rank 0 应输出 `[10,11,20,30]`，rank 1 应输出 `[12,13,21,31]`。

若把 `[全部 Q | 全部 K | 全部 V]` 直接对半切，两个 rank 仍各有四行，输出却成了 `[10,11,12,13]` 和 `[20,21,30,31]`。rank 0 的最后一格本该是 V0，却拿到了 Q3。更隐蔽的是，按 rank 顺序把两份分片拼回去，恰好能复原源权重。要查出这个错，得绕过转换器，直接从源权重按头号取行，独立算一次参考投影。

实际模型中，一个头往往占很多行。给每段权重登记全局层号、源参数名、切分维度和范围、目标模块、本地存放位置（槽位）及所属 rank。TP 切的是矩阵轴，PP 分的是层，EP 分的是专家。FSDP 或 ZeRO 若只切存储，可先聚合回逻辑参数再对照。

沿这份映射逐 rank 查有没有漏行、重复或错序，刻意复制的区段还要检查副本和梯度同步规则。头内分量也有顺序，例如[旋转位置编码（RoPE）](architectures.md#rope)要按位置旋转指定的分量对。偏置、词表补齐行（padding）、共享参数和低精度数值的换算比例（量化尺度）也要一起核对。 [第 24 章的权重分片算例](24-training-onboarding.md#权重分片与本地行号)

### 所有组合都按同一顺序验收

分错行能靠一次投影发现，训练时还有些错误要等到反向求导，甚至恢复后的第一次更新才会显现。把这些检查按依赖关系排成七步，就是可以反复执行的标准操作流程（SOP）。

**1. 固定一份可以重放的参考。** 先让两端拿到同一条「1+1? → 2」，保存原始样本、编码结果和微批顺序。记录发布权重、分词器或多模态输入处理器、两端代码和算子（单个运算）的版本，以及实际执行计算的后端、训练目标和初始状态。

用高精度小实现检查计算含义，用同精度参考衡量数值误差。分别固定前向、反向、本地累加和跨卡汇总（归约）时的精度。初查时可关闭随机丢弃部分激活的 dropout 等机制，验收目标配置时再覆盖它们。

**2. 检查输入、结构和装载值。** 从样本追到算子入口，核对 token、位置、可见范围、标签偏移和忽略位置。确认第 15、16 行分别预测答案和结束符。把多篇样本[拼进一条序列（packing）](finetuning.md#184-序列打包packing)时，还要检查文档边界。再按上面的映射核对层型、参数形状、数据类型（dtype）、共享关系和实际装载值，登记新增、忽略或复制的权重。这样算子一旦给出不同结果，就知道两端拿到的输入和权重是否相同。

**3. 用小输入检查单个算子的前向和反向。** 就算 rank 0 正确读出了 V0 的值 30，它对梯度的贡献也可能丢失。先把这个投影单独拿出来，固定两端的输入、权重和从后面传来的梯度（上游梯度），比较输出、输入梯度和参数梯度。

要看清 Q0 和 V0 各自的贡献，把 Q0 的输出加上两倍 V0 的输出作为测试目标。输入每增加一个单位，目标的变化量就是这两行权重按相同系数加权的和。

$$
L=x(w_Q+2w_V),\qquad \frac{\partial L}{\partial x}=w_Q+2w_V.
$$

- $x$ 是本地输入，取 1。
- $w_Q$、$w_V$ 是 Q0、V0 的标量权重，分别取 10、30。
- $L$ 是测试目标，两个输出的系数为 1、2。按图中四行的顺序，上游梯度是 `[1,0,0,2]`。
- $\partial L/\partial x$ 表示输入变化对目标的影响，即本地输入梯度。

代入得到目标值 $1\times10+2\times30=70$，输入梯度也是 70。目标里两行权重的系数分别为 $x$ 和 $2x$，其余两行不参与。代入 $x=1$，四行权重的梯度就是 `[1,0,0,2]`。

现在只保留 V0 的前向值 30，切断它的求导路径。目标还是 70，输入梯度却只剩下 Q0 贡献的 10，V0 的权重梯度也从 2 变成了 0。若这个投影前面有 LoRA，传给它的梯度就变了。测试其他算子时，也要分别触发它支持的因果边界、状态清零、跨段历史或专家结果归并。

低精度训练中，梯度偏差也可能来自反向用到的数值。例如前向用 [8 位浮点数 FP8](precision.md#从一个点积理解-fp8-的缩放与误差)、反向用 BF16 时，反向可能读到高精度原值，也可能读到从 FP8 还原的近似值。先对齐 FP8 格式、共用同一尺度的范围、舍入与饱和规则（越界时取边界值）和累加方式，比较前向。再用实际参与反向的数值和同一份上游梯度构造参考，检查输入和权重梯度。记录累加、归约精度，用实际执行的内核或数据类型确认走到了指定路径。 [Transformer Engine 的缩放和反向精度选项](https://docs.nvidia.com/deeplearning/transformer-engine/api/common.html)

**4. 拼回模型，按同一口径对比。** 投影单独通过后，把完整对话送回模型。先比第 15、16 行的词表 logits，再分开比两行交叉熵的和、分母 2 和梯度。多算一个尾换行会同时改变分子和分母，只看平均值，两处变化可能相互抵消。若微批和数据副本的监督数不同，用第 23.3 节的两条对话核对归约。

比较前就要约定检查位置、指标和允许的误差（容差）。token ID、监督掩码、参数来源坐标等离散量逐项核对。本应有限的张量先排查无效数值（NaN）和无穷大（Inf）。浮点量可同时报告最大绝对误差和相对误差，近零值用绝对误差判定。重复运行参考版本能估计非确定性波动，归约顺序也可能影响末位。结合这些波动和梯度、更新对误差的敏感性确定容差。 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

有些数值差异还会改变后续走哪条计算路径。模型选择专家的过程叫路由。两个专家分数接近平局时，微小误差就可能改变选择。可先固定分数核对路由规则，再记录实际低精度下选中了谁、对结果有何影响。若模型有递推层，还要记录传给下一步的状态。

**5. 沿计算顺序找到首次偏差。** 假设第 15 行的 logits 超出容差。前面一层拿错权重，后面许多层都会跟着偏。逐层对照输出，找到第一个超差的边界，把这一层两端的输入换成同一份参考激活，同时对齐掩码、位置及进入本层的状态。

若偏差消失，回到上游找原输入的差异。若偏差仍在，就在这一层内逐个比较中间结果。例如用标量 1 重放投影时，若 rank 0 输出 `[10,11,12,13]`，应先查 V0 槽位为何读到了 Q3。若投影一致，经过位置处理才出现偏差，就先查位置索引和 RoPE。

定位到算子后，用采集到的输入和权重重放第三步。若前向和 loss 都吻合，只有梯度不同，就像刚才切断 V0 的例子那样，固定上游梯度再测反向。算子单独通过而整网梯度仍偏，再沿梯度的归约和累积路径查。修正后先复验算子和整网。

**6. 从最小拓扑扩到多卡和多步。** 以刚通过的整网结果为参考，保持全局样本和训练目标不变，每次只增加一种并行方式。按逻辑坐标还原或归并局部激活、梯度和参数，再验目标组合。大模型可以先用小配置覆盖各层型和关键边界，再用放得下完整模型的最小拓扑验正式权重。小配置的结论只覆盖实际运行的部分。

首步的梯度或优化器状态有误，可能要到第二次更新才显现。至少连续跑两步，逐步比较梯度、参数增量和优化器状态。再从第一步结束的地方分出一条恢复路径。此时要保存[完整训练存档](pretraining.md#172-检查点保存与训练恢复)，包括模型、优化器、控制更新步幅的学习率调度器、随机状态、指向下一批数据的游标及实际用到的精度状态。

图中上路连续运行，下路从存档重启。先确认两路取到同一批，再比较前向、梯度、参数增量和优化器状态。图中每步一个微批，θ₁ 和 θ₂ 分别是两次更新后的完整权重。若累积多个微批，就要比较一次完整更新。两路梯度相同、更新却不同时，优先查步数、学习率和优化器保存的历史统计量。 [第 24 章的逐级验收](24-training-onboarding.md#逐级验收与容差校准) · [连续运行与断点恢复](24-training-onboarding.md#连续运行与断点恢复)

**动量恢复算例。** 只恢复权重会漏掉哪段历史？沿用刚才的 Q0、V0 和测试目标，用带动量的随机梯度下降（SGD）更新。每一步把上一步留下的部分动量加到当前梯度上，权重沿合成方向的反方向移动。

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

两路都能算出 139，更新后的权重却不同。加载时直接对照动量，就能在第二步开始前发现遗漏。若只能观察计算结果，就要一直比到第二步的参数增量。

**已运行的 CPU 实验。** 把两行权重换成一个完整的小模型，也可以按图中的两条路径做对照。这里用发布分词器和随机初始化的一层 Qwen3 检查完整前反向。它保留发布词表，隐藏宽度为 32，有 4 个 Q 头和 2 组 KV 头。用带动量的 SGD 学完「1+1? → 2」，把模型和优化器保存到内存中的存档。连续和恢复两路都用「2+2? → 4。」做第二步。

两路的第二步 loss、Q 投影梯度和增量、更新后的全部参数逐元素一致。这只验证了 CPU 单进程内的小模型恢复，未覆盖发布权重、退出进程后的磁盘重启或真实多卡。

**7. 从数值通过的版本建立性能基线（Baseline）。** 如果新版本少算了一个目标，即使跑得快，也已经换了训练任务。用前六步通过的版本做速度对照，固定代码、模型、样本长度分布、全局批量、精度和拓扑。跳过启动预热，在运行稳定后用相同的测量窗口比较。

计算吞吐时，提问「1+1?」也要算进去。虽然它没有参与 loss 的平均，模型仍要读它。报告有效吞吐时，每秒处理的非填充 token 都计入，每个位置只算一次，受监督的目标数另报。一次只改一个条件，记录实际命中的内核、整步耗时、有效吞吐、各 rank 的峰值显存和时间线。若内核省下的时间花在了布局转换或等待通信上，整步吞吐就不会提高。优化后按影响范围重跑前反向、多步或恢复检查，再更新性能记录。 [第 21 章的训练 Baseline 与关键路径](performance.md#211-训练-baselinetrace-与关键路径)

## 23.3 三种训练栈的职责划分与接入案例

七步验收能找出偏差最早出现的位置。要动手修，还得知道哪段代码产生了这个结果。比如第 15 行的投影拿错了 V0，要找装载权重的组件。若投影和 logits 都对，平均 loss 却偏小，就要查谁生成了监督标签、谁数了分母。这两件事有时分属两个工具。

### 三套训练栈的职责对照

| 职责 | A · Qwen3-Next · Swift + Bridge + Megatron Core | B · Qwen3.5-9B · Swift 数据 + TorchTitan/FSDP2 | C · Qwen3-0.6B · Transformers + TRL + PEFT + DeepSpeed |
|---|---|---|---|
| 数据与监督 | ms-swift 套用模板、编码并启动 SFT | ms-swift 编码，自建适配器交给 TorchTitan 并提供监督计数 | HF tokenizer 与模板编码，TRL `SFTTrainer` 构造监督标签 |
| 模型与权重 | mcore-bridge 翻译 HF 配置和权重，构建 Megatron Core 模型 | TorchTitan 定义模型与切分，`state_dict_adapter.py` 映射 HF 权重 | Transformers 直接装载 HF 模型，PEFT 注入 LoRA |
| 并行与训练状态 | Megatron Core 执行 TP、PP、EP 和训练状态保存，Bridge 可另导出 HF 权重 | TorchTitan 编排第二代全分片数据并行（FSDP2） 并保存训练状态，自建加载器负责数据进度 | 训练器经分布式运行库 Accelerate 接入 DeepSpeed 并保存续训状态，PEFT 接管 adapter 导出 |

按最先出现偏差的环节选行，再按训练栈选列。下面沿 A 列查 Bridge 映射的投影权重，沿 B 列查数据适配器交给 TorchTitan 的计数，最后沿 C 列回到开头，查 TRL 给尾换行打了什么标签。

三套组合都可以用「1+1? → 2」检查监督范围。每个模型的模板和词表不同，具体 ID 和分数要和它自己的参考结果比。以下按公开配置和所引版本源码核对职责，启动片段只列关键参数。第 23.2 节的 CPU 实验用的是独立小模型，三套组合都未做 GPU 端到端验证。

### 组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core

先用 Qwen3-Next 复查投影。Swift 给 Instruct 和 Thinking 版本注册了不同模板。这里选 Instruct，用 `qwen3_nothinking` 重新编码短对话，查看答案和结束符的标签。

拿到同一份输入后，沿第 23.1 节图中的建模和装载路径查 Bridge。要核对 V0 所在的位置，先得找对全注意力层。Bridge 把 HF 的 `full_attention_interval` 映射到 `linear_attention_freq`。Instruct 版共 48 层，每四层有一层全注意力。找到这一层，再看从 `num_key_value_heads` 映射来的 `num_query_groups`，按组核对 Q 头与 K/V 的对应关系。

只测这一层，会漏掉其他层的状态和专家。即使缩小模型，也要保留三种计算。全注意力层查 Q/K/V 和控制输出保留比例的门。[门控增量网络（GDN）](qwen.md#qwen3-nextgated-deltanet-的状态与两-chunk-手算)逐步修正历史汇总，要查递推状态。MoE 层为每个 token 从 512 个路由专家中选 10 个，要查专家编号及结果归并。

使用 PP 或虚拟流水线（VPP，每个设备承担多个不连续的层段）时，都按全局层号找本地切片。启用多 token 预测（MTP，额外预测更远的词）时，两端还要对齐训练目标。 [发布配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json) · [Swift 注册](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/model/models/qwen.py#L672-L691) · [Bridge 配置](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/config/parser.py) · [Bridge 模型与权重映射](https://github.com/modelscope/mcore-bridge/blob/d1831f60c480a557a341dc80f25f5b94c7140a7b/src/mcore_bridge/model/gpts/qwen3_next_gdn.py)

若也想把这套 MoE 模型按 TP=2 切分，启动前还要核对一个条件。[序列并行（SP）](model-parallel.md#序列并行的激活布局与通信量)在 TP 组内按序列位置分摊部分激活。所引 Swift 版本默认关闭 SP，而 Core `core_v0.18.0` 的 MoE 前向在训练模式下检查注意力 TP 组。组大小大于 1 且 SP 关闭时会抛出 `ValueError`。因此 TP > 1 时要显式传 `--sequence_parallel true`。TP = 1 时可以省略，Swift 会把打开的 SP 关掉。

以下片段中 `HF_MODEL` 和 `SFT_DATA` 分别指定模型和数据，`TP` 是张量并行组的设备数。这里更新全部参数，实际启动还要补上设备数、PP、EP、批量、学习率与输出路径。官方 LoRA 示例另注明 packing 需要 `mcore-bridge>=1.4.0`。 [Swift 参数默认值](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L637-L643) · [TP = 1 时的处理](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/arguments/megatron_args.py#L963-L966) · [Core MoE 检查](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.18.0/megatron/core/transformer/moe/moe_layer.py#L620-L624) · [Swift 官方 LoRA 示例](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/examples/models/qwen3_next/mcore.sh)

```bash
megatron sft --model "$HF_MODEL" --dataset "$SFT_DATA" \
  --bridge_backend mcore-bridge --template qwen3_nothinking \
  --tuner_type full --bf16 true --save_safetensors false \
  --tensor_model_parallel_size "$TP" --sequence_parallel true
```

首次装载用固定 HF 快照。恢复时保持拓扑和非流式数据不变，给 `--mcore_model` 指定 Core 原生 Checkpoint，并设置 `--finetune false`。比较已消费样本数、下一批标签与参数增量。

Swift 对此模型要求 `transformers>=4.57`，Quick Start 推荐范围含 `megatron-core>=0.18,<0.21`、`mcore-bridge>=1.6.5`、`transformer-engine>=2.3`。具体三仓调用见[第 24 章的训练栈职责与入口](24-training-onboarding.md#训练栈职责与调用入口)。 [训练器装载与保存](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/trainers/base.py) · [Swift 恢复实现](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/swift/megatron/utils/megatron_lm_utils.py) · [Megatron-SWIFT Quick Start](https://github.com/modelscope/ms-swift/blob/93e0f54f4866bc09569d69e2901989f675ffce25/docs/source_en/Megatron-SWIFT/Quick-start.md#L80-L95)

### 组合 B：Swift 数据与 TorchTitan/FSDP2 接入 Qwen3.5-9B

在组合 B 中，Swift 仍负责处理这条对话，接收数据的换成了 TorchTitan。Qwen3.5-9B 的发布权重同时支持图像和文本。「1+1?」这条纯文本样本只需 `9B` 规格的文本解码器，从 `model.language_model.*` 读取对应权重。按 `text_config` 核对 32 层里三层 GDN、一层全注意力的循环，登记跳过的视觉参数和未训练的附加模块。用 `9B_mm` 接图文任务时，再按 `vision_config` 核对图像占位符、特征和位置。 [发布配置](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json) · [模型说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/README.md) · [模型规格](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/flavors.py) · [权重适配器](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/models/qwen3_5/state_dict_adapter.py)

模型装好后，训练器要把多个微批的损失合起来。除了 Swift 生成的标签，它还得知道每批有几个目标。自建的数据适配器把编码结果放进 TorchTitan 的微批对象 `TrainingMicrobatch`，同时提供本地监督计数 `loss_token_counts` 和路由计数 `routing_token_counts`。算主任务的平均损失，用的是前者。

沿用 CPU 实验里的两条对话。第二个答案「4。」比第一个答案「2」多了一个句号，正好可以检查这个计数。为便于手算，下表把长前缀和 token ID 换成符号。实际接入时用 Qwen3.5 的模板和分词器重新编码，逐位核对。

- `P` 是前缀末位，它负责预测答案首字，之前所有预测行忽略。
- `E` 表示受监督的 `<|im_end|>`。末尾换行和补齐位 `pad` 都不计入监督。

第 23.1 节把答案交给前一行预测。这里也一样，只是 TorchTitan 的交叉熵按同行取数，数据适配器要先把与输入同位置的标签向左移一次，让 `labels[t]` 对应 `logits[t]`，再数不等于 `-100` 的标签。 [微批接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/types.py#L20-L36) · [交叉熵实现](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L54-L89)

| 对话 | 输入位置末段 | 与 logits 对齐的标签末段 | 本地 `loss_token_counts` |
|---|---|---|---|
| A `1+1?` → `2` | `P, 2, E, 换行, pad, pad` | `2, E, -100, -100, -100, -100` | 2 |
| B `2+2?` → `4。` | `P, 4, 。, E, 换行, pad` | `4, 。, E, -100, -100, -100` | 3 |

对照每行的输入和标签，从 `P` 对应的预测开始数。对话 A 需要预测答案和结束符，对话 B 还要预测句号。各送一条时，无论单卡累积两批，还是两张 DP 卡各送一批，分母都是 $2+3=5$。若两张卡各累积两批，就要按[第 7 章的全局归一化方法](data-parallel.md#微批累积与有效-token-归一化)，把整步的损失和监督数分别加起来，再相除。

- rank 0 送 A、A，本地计数 $2+2=4$。rank 1 送 A、B，计数 $2+3=5$。训练器在 DP 组内求和，整步分母为 $4+5=9$。
- 假设 A、B 的损失和分别是 4、9。三条 A 加一条 B 的全局平均为 $(4+4+4+9)/9=7/3$。
- 若把每批均值等权平均，结果是 $(2+2+2+3)/4=9/4$，较短的回答每个目标反而占更大权重。

如果标签和逐项损失都对，平均 loss 仍偏小，就沿分母查两处。把提问也数进来会把分母放大，loss 和梯度一起缩小。各卡若已用全局分母 9 归一化本地损失，梯度贡献就应求和。框架若默认取平均，要核对是否有补偿，避免再除一次卡数。 [Trainer 的计数归约](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/trainer.py#L359-L407) · [交叉熵使用全局分母](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/loss.py#L377-L411)

要让训练器用上这份计数，需要自行编写训练配置和数据接入代码（recipe）。设 `N` 为数据并行分片数，用 `ParallelismConfig(data_parallel_shard_degree=N)` 和 `build_model_config("9B", parallelism=parallelism)` 确定切分和模型，再通过 `Trainer.Config` 接上自建加载器、loss、训练步数与 Checkpoint。

首次装载 HF 权重时设置 `hf_assets_path` 和 `checkpointer.initial_load_in_hf`。单机启动时用 `MODULE` 和 `CONFIG` 指定自建 recipe，让 `NGPU` 与各并行度的乘积一致，再用 `./run_train.sh --print-config` 核对解析出的配置。

拼接样本时分别检查全注意力的可见范围和 GDN 的状态边界。扩大 FSDP2 分片后比对全局 loss、梯度和恢复后的下一批。再加 TP 或 CP 时，按模型规格分别核对 GDN 的头分片或跨段历史。所引版本的 Python、PyTorch 每日构建版和模型依赖见项目安装说明。 [Data loader 接口](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/data/loader.py) · [配置指南](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/config/README.md) · [Checkpointer](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/torchtitan/components/checkpointer/dcp.py) · [安装说明](https://github.com/pytorch/torchtitan/blob/109ca3d51057961d6cf78da9d86460a6fb95ea2c/README.md#quick-start)

### 组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B

组合 B 的分母取决于收到多少有效标签。回到开头的 Qwen3-0.6B，尾换行在计数之前就可能被标成一个目标。

Transformers 已支持 `qwen3`，可以直接构造 `Qwen3ForCausalLM`。遇到尚未支持的架构，需要先补配置类、模型实现和 `AutoModelForCausalLM` 注册。本例装载后先确认词嵌入与输出层仍共享权重，再用这条对话检查训练过程。 [发布配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/1fe05da6d47fbdaf044c2eb33a1c86f3980eea9e/src/transformers/models/qwen3/modeling_qwen3.py) · [自定义模型](https://huggingface.co/docs/transformers/en/custom_models)

1. **在 TRL 里找出第三个目标。** 把 `1+1?` → `2` 作为 `messages` 样本交给 TRL，设 `assistant_only_loss=True`。所引版本识别到 Qwen3 模板后会换用带监督标记的[训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/trl/chat_templates/qwen3_training.jinja#L53-L81)。用这条对话直接渲染该模板，即使设 `enable_thinking=False`，助手掩码仍会标出下标 16、17、18，分别对应答案、结束符和尾换行。按本章约定，数据整理时把未移位的 `labels[18]` 设为 `-100`，空思考段、提问、填充等非目标位置也都忽略。末尾四个标签回到 `[-100, 17, 151645, -100]`，分母就从 3 回到了 2。
2. **在 PEFT 里核对参与更新的参数。** 用 `all-linear` 把 LoRA 挂到匹配的线性层上。对于 `PreTrainedModel`，它会排除输出层。记录实际允许求导（`requires_grad=True`）的参数名单，做一步对照，检查冻结参数和 LoRA 参数的梯度与增量。
3. **在 DeepSpeed 里检查续训。** 若扩到两卡并选 ZeRO-2，梯度和优化器状态按 DP 分片，每卡仍持有模型参数。Trainer 与 DeepSpeed 共享的批量、累积和 BF16 设置可以在 DeepSpeed 侧写成 `"auto"`，启动后核对实际配置。保存原生训练 Checkpoint，重启后取与连续运行相同的下一批，对照下一次更新。若要发布 adapter，再用同一 revision 的基座重载，比较启用与合并后的输出。

所引 TRL 提交依赖 `accelerate>=1.12.0`、`transformers>=4.56.2,!=5.25.0`，PEFT 扩展依赖 `peft>=0.18.0`，DeepSpeed 扩展依赖 `deepspeed>=0.18.6` 并排除 Transformers 5.1.0。 [TRL 训练模板](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/chat_templates.md#qwen3_trainingjinja) · [TRL CLI](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/docs/source/clis.md) · [PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora) · [Trainer 的 DeepSpeed 配置](https://huggingface.co/docs/transformers/deepspeed) · [DeepSpeed Checkpoint](https://deepspeed.readthedocs.io/en/stable/model-checkpointing.html) · [TRL 依赖](https://github.com/huggingface/trl/blob/9336d81bf7da2977543340536184cbf52b29f7dc/pyproject.toml)

从「1+1? → 2」到恢复后的下一次更新，我们已经知道要用哪些证据核对样本、分片和训练状态。接下来可以跟随[第 24 章](24-training-onboarding.md#241-训练入口与样本契约)走完预训练（PT）和监督微调的接入流程。强化学习（RL）还多了一个生成端。[第 25 章](rl-onboarding.md#251-训练端与生成端对齐权重转换与-logprob)固定前缀和动作，比较逐 token 的对数概率（Logprob），再检查[更新后的生成副本](rl-onboarding.md#252-两轮训练与权重发布闭环)是否用上新权重和对应的缓存。
