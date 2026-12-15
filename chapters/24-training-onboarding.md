# 第 24 章 · 预训练与微调的新模型接入实战

> 把模型从一张卡拆到两张卡，加载成功。再拼回原来的文件，每个数都和原来一样。现在给它同一个输入，原模型输出 963.4582，新模型却输出 4116.2451。哪一次检查漏掉了问题？

[第 23 章](adaptation.md)介绍了接入新模型时要核对的接口。本章把接入当作一次可以重做的实验。我们保留一份能独立计算的参考模型，再把它迁到并行训练框架。每改一处，都拿同一批数据来问，预测的是同一个词吗？用的是同一行权重吗？这一步之后，下一步还会从同一个状态出发吗？

主线沿用[训练栈 A](adaptation.md#233-三种训练栈的职责划分与接入案例)。先看前端如何准备预训练（PT）、持续预训练（CPT）和监督微调（SFT）的样本，再看桥接层怎样把发布权重交给 Megatron Core。最后，我们重启一次训练，排查一次挂起，并在相同工作量下比较速度。

只要有 CPU 和 PyTorch，就能做本章的分片和恢复实验。前者会复现开头的两个数，后者会得到一次**损失相同、更新不同**的训练步。它们把真实工程里的两类错误缩小到能逐个张量检查的规模。涉及发布模型、GPU 和多机的部分另列验收方法。

## 24.1 训练入口与样本契约

拿到一个 Hugging Face（HF）发布目录，先让参考实现读入一条固定样本。保存分词后的整数、第一层输入和几个指定位置的词表分数。这份记录让我们能从中间开始查错。若两端送入第一层的 token 已经不同，先去看模板，继续调整张量并行毫无帮助。

读图 24.1 时，沿着一次训练的执行顺序看三处交接。`ms-swift` 决定怎样把这条数据交给模型，`mcore-bridge` 负责构建对应的层和搬运权重，Megatron Core 让各张卡合作完成计算。

<span id="fig-24-1"></span>

[![图 24.1　前端 ms-swift、桥接层 mcore-bridge 与并行底座 Megatron Core 的职责边界与首次偏差回溯（GLM-5.3-Flash / 训练栈 A）。出现偏差时，按首次出错的边界反向定位责任仓库。](../figures/onb-three-repo-chain.svg)](../figures/onb-three-repo-chain.svg)

本书绘制 · SVG · [查看大图](../figures/onb-three-repo-chain.svg)

### 训练栈职责与调用入口

以 **GLM-5.3-Flash**（HF `model_type: glm5_next`，混合了 KDA（Kimi Delta Attention）线性注意力、稀疏/全注意力、MoE 与 MTP）接入 [训练栈 A](adaptation.md#233-三种训练栈的职责划分与接入案例) 为例，一次完整接入的代码变更分布在 `ms-swift`、`mcore-bridge` 与 `Megatron Core` 三个代码仓库中：[Swift 接入 PR #10131](https://github.com/modelscope/ms-swift/pull/10131) · [Bridge 接入 PR #194](https://github.com/modelscope/mcore-bridge/pull/194/files)。

| 仓库与角色 | 典型接入点（GLM-5.3-Flash） | 负责什么 | 首次偏差先查这里 |
| --- | --- | --- | --- |
| **`ms-swift`**（训练前端） | `ModelMeta` 注册、GLM 模板与 processor、`megatron pt / sft` 入口（[PR #10131](https://github.com/modelscope/ms-swift/pull/10131)、[模板位置处理](https://github.com/modelscope/ms-swift/blob/826c877/swift/template/templates/glm.py#L440-L459)） | 识别模型、渲染角色边界与 `EOS`、生成 `input_ids` / `position_ids` / `labels` / `loss_mask` 与 packing 边界，拉起训练器 | token ID 错位、提问未屏蔽、有效分母 $N$ 不符、图像占位顺序错 |
| **`mcore-bridge`**（桥接与分片） | 配置解析、[`glm5_next.py`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L596) 的 Loader 与 Bridge（[PR #194](https://github.com/modelscope/mcore-bridge/pull/194/files)） | 把 HF `config.json` 转成 Core 配置；按**全局层号**构建 KDA / 注意力 / MoE / MTP 层；完成 HF ↔ Core 双向分片与导出 | 层型表错位、PP 本地层号误当全局层号、原始参数键缺失、QKV 或 gate/up 行序写反、专家编号错 |
| **`Megatron Core`**（执行底座） | `GPTModel`、`Column/RowParallelLinear`、MoE dispatch/combine、DDP 梯度归约与 `torch_dist` checkpoint | 执行并行计算、TP/SP/PP/CP/EP 通信、主梯度归约与训练状态保存恢复 | 固定输入和权重后中间激活仍超差、梯度漏归约、通信死锁或优化器步数异常 |

#### 一条可连续追踪的接入记录

做接入时，先建立一份包含**代码版本、启动命令、固定样本与首组可观察结果**的短记录，后续所有对齐和排障都回查这份同一基线。以 GLM-5.3-Flash 在公开仓库快照上的接入为例：

1. **锁定代码版本与装载路径**：固定 `ms-swift`（如提交 [`826c877`](https://github.com/modelscope/ms-swift/blob/826c877/swift/megatron/trainers/base.py#L204-L208) / [PR #10131](https://github.com/modelscope/ms-swift/pull/10131)）与 `mcore-bridge`（[PR #194](https://github.com/modelscope/mcore-bridge/pull/194/files)，提交 [`89633e2`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L596)）的 revision，在训练进程内打印 Python 解释器与三个代码仓库模块的 `__file__`，防止改了本地源码却跑到环境里的旧包。在 `ms-swift` 的 `swift/megatron/trainers/base.py` 中，训练器先经由 Bridge 构建本地 Megatron 模型，再调用 `self.bridge.load_weights(...)` 载入 HF 权重（若指定从原生 Megatron checkpoint 恢复，则走原生恢复分支）。
2. **区分 PT/CPT 与 SFT 的启动入口**：预训练/持续预训练走 `megatron pt`（直接拼接语料文本，除文档边界与填充外全序列计入监督），指令微调走 `megatron sft`（经 `ModelMeta` 绑定的 chat template 渲染对话，仅对助手回答和结束符计入监督）。两条命令共用同一套模型构建与权重映射代码，这里固定优化器和训练策略，先只比较数据编码和损失掩码。
3. **核对“建层成功”与“权重已导入”**：Loader 打印出完整模型结构只证明参数张量按目标形状建出来了，不证明 HF 权重已写入。核对原始 checkpoint 参数键的覆盖率（逐项解释缺失参数键，不靠宽松加载跳过），再抽一块真实权重检查首层输出。若冻结了视觉塔或索引器，跑一步更新做前后比对：冻结参数逐元素不变，同时挑一个确定参与更新、且当前学习率非零的参数作对照（避免在学习率为 0 的 warmup 步误把未更新当成已冻结）。
4. **读懂已有测试的范围**。打开 [Bridge 的 GLM 对照测试](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/tests/test_glm5_next.py#L699-L742)。其中的单进程 CUDA 测试先比较两边的 logits，再把各自分数转为 FP32，取平方均值反传，比较若干投影的梯度。这个人工损失能单独检查模型的导数，却没有用到助手回答掩码。即使这项测试通过，仍要拿真实训练损失再走一遍。读到测试代码时，还要检查运行记录是否跳过了这项测试。

#### 从注册入口追到一行权重

假设新模型沿用了已有的分词器，只把一部分注意力层换成了线性注意力。最省事的起点是列出它和已支持模型的差别。保留未改动的模板，集中检查新增层的选择和参数。下面按 [Bridge 固定版本的注册入口](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L718) 走一遍。

| 读到的位置 | 要回答的问题 | 最小检查 |
| --- | --- | --- |
| `register_model` | 这个模型类型选中了谁？ | 在实际进程里核对 `Glm5NextLoader` 和 `Glm5NextBridge` 的类名及来源文件 |
| [`get_transformer_layer_spec`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L619-L715) | 新层建在了哪里？ | 用全局层号列出期望层型，在每个流水线阶段核对实际模块 |
| [`_set_layer_attn`](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L495-L503) | 这一层走哪条转换分支？ | 选一层 KDA 和一层 DSA，记录映射符号及调用到的转换函数 |
| `_set_kda_state` | 原始 Q 投影的第 0 行去了哪里？ | 在分片之前和本地拼接之后各记录一次行号与数值，用单位输入读回 |

第一次修改可以只接通一个含新层的最小子图。为每个源键写清目标键、切分轴、全局区间和逆变换。遇到缺键时，先判断它是共享参数的别名、有意新建的参数，还是漏掉了一条映射。对后两种情况，要能分别看到初始化记录和失败断言。一个全局矩阵被拆成几片后，键的数量可以变化，逻辑元素的归属仍应逐个说得清。

换一个模型练习时，可对照 [Megatron-SWIFT 4.6 的 MiniMax 接入教程](https://swift.readthedocs.io/zh-cn/v4.6/Megatron-SWIFT/Custom-Model.html)，先做转换精度对照，再做训练后导出。两次检查之间至少安排一次非零更新，否则导出路径误读了初始权重也可能蒙混过关。

---



### PT/CPT 与 SFT 样本契约

在数据送进第一层网络前，PT/CPT 和 SFT 的训练语义已经在模板和 collator 中确定。沿用 [§18.1 的监督定义](finetuning.md#181-监督目标)，因果语言模型在第 $t$ 行输出 `logits[t]` 预测下一格 `input_ids[t+1]`；无论数据侧还是模型侧处理移位，整条路径必须**恰好移位一次**。[图 24.2](#fig-24-2)对照了 PT/CPT 和 SFT 的已移位标签与掩码。

<span id="fig-24-2"></span>

[![图 24.2　PT/CPT 与 SFT 在 8-token 物理槽位中的 Packing 样本契约对照（两篇完整文档，cu_seqlens=[0, 4, 8]）。图示为数据侧已左移对齐后的目标行与 loss_mask：PT/CPT 有效分母 N=6，SFT 有效分母 N=4。](../figures/onb-pt-sft-packing-mask.svg)](../figures/onb-pt-sft-packing-mask.svg)

本书绘制 · SVG · [查看大图](../figures/onb-pt-sft-packing-mask.svg)

核对样本契约时，要把 **Packing 的结构前提** 与 **标签下标的框架约定** 分开检查：

1. **Packing 的两个结构前提（注意力隔离 + 位置重置）**：
   - **跨文档注意力隔离**：拼接多篇文档后，必须把段边界（如 `cu_seqlens = [0, 4, 8]` 或块对角注意力掩码）完整传给注意力内核，防止文档 B 的查询读到文档 A 的键值。检查时固定文档 B 的 token、位置和掩码不动，只替换文档 A 中的普通 token（尤其单独扰动已跳过 loss 的文档 A 末位），对比文档 B 首个监督位置的 logits——关闭 dropout 后，结果必须与扰动前、以及文档 B 单独前向一致。多模态样本同理：对调两张输入图片，检查图像占位符和视觉特征网格是否同步对调。
   - **位置编码按文档重置**：文档 B 在物理位置 4 处把 `position_ids` 重置为 `0`，保证 RoPE 编码与单文档独立前向一致。不同模型模板对 `position_ids` 的构造各有细节（例如 [GLM 模板位置处理](https://github.com/modelscope/ms-swift/blob/826c877/swift/template/templates/glm.py#L440-L459)），核对时应直接打印 collator 实际送入模型的 `position_ids`，而不是靠猜。
2. **区分两套标签下标约定（未移位 vs 已移位）**：
   - **HF 标准接口（未移位）**：`labels` 与 `input_ids` 同下标对齐，忽略位置填 `-100`，模型内部在算交叉熵前将 `logits[:-1]` 与 `labels[1:]` 配对。
   - **Megatron / Megatron-SWIFT 训练循环（数据侧已移位）**：数据整理阶段直接把标签左移一格并与 `loss_mask` 对齐（[图 24.2](#fig-24-2)即按数据侧已移位后的预测行绘制），使第 $t$ 行直接对应要预测的目标词和掩码。
   - 两种约定都要屏蔽跨文档的预测 `logits[3] → input_ids[4]`。未移位的 HF 标签应设 `labels[4] = -100`，数据侧已移位时应设 `loss_mask[3] = 0`。文档 A 的 `EOS_A` 仍由 `logits[2]` 预测，可正常计入监督。若实现用了循环左移（`torch.roll`），还要设 `loss_mask[7] = 0`，防止第 0 个标签回卷。在[图 24.2](#fig-24-2)的两篇完整样本下，PT/CPT 的有效分母 $N = 6$，SFT 进一步屏蔽提问前缀后有效分母 $N = 4$；若文档 B 因超长截断丢掉 `EOS`，SFT 分母降为 3，比较两套框架的 loss 前须先确认截断策略和 $N$ 一致。
3. **跨微批与跨 DP 副本的 Loss 分母**：不同样本的回答长度不同，各 DP 副本的有效监督数 $N$ 往往不等。全局 token-mean 必须按“总损失和除以总有效目标数”计算，而不能把各副本局部均值直接平均。例如两个 DP 副本分别有 1 个和 3 个有效目标，局部损失和分别是 $2.0$ 和 $3.0$：
   - 正确的全局 token-mean：$\mathcal{L}_{\text{global}} = (2.0 + 3.0) / (1 + 3) = \mathbf{1.25}$；
   - 错误的副本均值再平均：$(2.0/1 + 3.0/3) / 2 = \mathbf{1.50}$。
   梯度归约同理：跨 $D$ 个 DP 副本执行 AllReduce MEAN 且无额外微批缩放时，每个副本的局部损失和乘以 $D / N_{\text{global}}$。代入 $D = 2, N_{\text{global}} = 4$：各副本先乘 $2/4 = 1/2$，经 AllReduce MEAN 再除以 $2$，每个有效目标对梯度的最终权重恰好都是 $1/4$（完整推导见 [§1.2 全局 token mean](foundations.md#两-rank两-microbatch-的全局-token-mean)）。

---

### 动手写出训练器实际消费的四对下标

图 24.2 的 SFT 行把每个问题简写成一个 token。为了单独观察监督范围，在同一条整数序列上先做文档式预测，再只保留回答和结束符。下面的 `11、12、13` 是演示用编号。真实 PT 和 SFT 往往还会采用不同模板。

```python
ids = [11, 12, 42, 2, 13, 12, 88, 2]
labels = [-100, -100, 42, 2, -100, -100, 88, 2]
pairs = [(i, y) for i, y in enumerate(labels[1:]) if y != -100]
print(pairs)
# [(1, 42), (2, 2), (5, 88), (6, 2)]
```

第一对的意思是，读完格 1 的助手标记，预测格 2 的「五」。后一对说明读完「五」还要预测结束。若错把 `labels` 原样拿去枚举，目标仍有四个，第一对却变成了 `(2, 42)`，答案已经出现在输入里。

运行 [`python labs/onboarding_tp.py`](../labs/onboarding_tp.py)。脚本还从两段的起止位置独立产生了一份配对表，逐项比较两种写法。做真实接入时，在损失函数入口打印同样的两列。若样本编号、预测行和目标都对得上，就暂时把数据固定下来，开始核对模型。

## 24.2 模型构建与权重分片

样本张量核对无误后，下一步是把全局模型拆到多张 GPU 上：**给定全局层号和参数坐标，哪张卡持有它的哪几行、前向怎么拼回单卡结果、反向梯度归还给谁？**

### 权重分片与本地行号

#### 从一个全局下标找到本地位置

设一层有四个中间通道，两张卡各拿两个。第 3 个通道（从 0 编号）属于哪张卡？算 `divmod(3, 2)` 得到商 1、余数 1。商是张量并行组内的编号，余数是本地行号。这一步还没有得到进程的全局 rank。若该层位于后半段流水线，还要先找到负责这层的进程组。

#### 8 卡 Dense 与 MoE 坐标系

以 8 层模型（其中 2 层为 4 专家 MoE 层）、8 张 GPU（R0–R7）为例，采用 **PP-last** 编号规则（流水线阶段坐标 $p$ 变化最慢）：
- **Dense 层**：`TP=2, DP=2, PP=2, CP=1`，物理 rank 映射为 $r = t + 2d + 4p$（$t \in \{0,1\}$ 为 TP 坐标，$d \in \{0,1\}$ 为 Dense DP 坐标，$p \in \{0,1\}$ 为 PP 阶段）。
- **MoE 专家层**：`ETP=2, EP=2, PP=2`（专家 DP 为 $8/(2\times 2\times 2)=1$），物理 rank 映射为 $r = u + 2e + 4p$（$u \in \{0,1\}$ 为单专家内 ETP 切分坐标，$e \in \{0,1\}$ 为 EP 专家组坐标）。

<span id="fig-24-3"></span>

[![图 24.3　8 卡三维并行坐标系（PP-last）：同一物理进程在 Dense 视图（TP=2, DP=2, PP=2）与 MoE 专家视图（ETP=2, EP=2, PP=2）中属于不同通信组，两套视图保持相同的 PP 接力组。](../figures/onb-parallel-coords-8gpu.svg)](../figures/onb-parallel-coords-8gpu.svg)

本书绘制 · SVG · [查看大图](../figures/onb-parallel-coords-8gpu.svg)

从[图 24.3](#fig-24-3)可以看到，同一个物理 rank 在两套视图里的坐标含义不同。**rank 的整数编号本身不代表并行角色。** 如果另一份日志采用 `DP-last`（$r = t + 2p + 4d$），R2 的坐标就会从 `(t=0, d=1, p=0)` 变成 `(t=0, p=1, d=0)`。比较两次运行或排查缺失参数键前，先从运行时 `parallel_state` 打印各通信组的真实成员，再按坐标还原每张卡的位置。若每个 DP 副本在一个优化步内累积 3 个 microbatch、每个 microbatch 含 2 条样本，8 卡全局批大小是 $2 \times 3 \times 2 = 12$ 条样本——PP 阶段接力处理同一批样本的不同层，不能把 `PP=2` 再乘进样本数。

例如每个流水线阶段各放四层，现在要找全局第 6 层、通道 3、数据副本 0。第 6 层在阶段 $p=1$，本地层号为 2。通道 3 在 $t=1$，本地行号为 1。因此找 $r=1+2\times0+4\times1=5$，即 R5 的第 2 层、第 1 行。切换到另一个数据副本，应在 R7 的相同本地位置找到它。若查的是专家参数，则必须重新按专家视图找归属。

按全局层号建层时，还要防止**把本地层号误当成全局层号**。例如混合注意力模型规定“全局层号 `global_idx % 4 == 0` 时建全注意力，其余建线性注意力”。若 PP Stage 1 从全局第 10 层开始，它的本地第 0 层对应全局余数 2，应建线性注意力；一旦 Loader 用本地层号 `0` 取模，就会把这一层错建成全注意力，而隐藏宽度与参数量看似完全正常。

#### SwiGLU 门控行配对与分支连续布局

核对分片权重时，先在全局逻辑矩阵上标明行号，再核对目标算子要求的本地存储布局（与 [§23.2 的分片实例](adaptation.md#权重分片实例先确定坐标再确定存储顺序) 对应）。SwiGLU 门控与 QKV 头组的两种切法见[图 24.4](#fig-24-4)。

<span id="fig-24-4"></span>

[![图 24.4　SwiGLU 门控行配对（分支连续布局）与 GQA 头组切分（按头组配对布局）的正反例对照。导入与导出若共用同一错置换，往返文件会假通过，必须保留独立前向检验。](../figures/onb-weight-sharding-contract.svg)](../figures/onb-weight-sharding-contract.svg)

本书绘制 · SVG · [查看大图](../figures/onb-weight-sharding-contract.svg)

设隐藏维为 3、中间维为 4，无偏置，`gate` 与 `up` 源权重各为 $4 \times 3$。计算门控乘积 $\operatorname{SiLU}(x W_{\text{gate}}^\top) \odot (x W_{\text{up}}^\top)$ 时，同号中间通道必须在同一张卡上：
- **分支连续布局与误切反例**：`TP=2` 下，`R0` 拿两路的第 0、1 行（常见分支连续布局为 `[g0, g1, u0, u1]`），`R1` 拿第 2、3 行（`[g2, g3, u2, u3]`）。如果把拼接后的 8 行 `[gate; up]` 直接对半切，R0 会拿到全部 4 行 `gate`，R1 拿到全部 4 行 `up`；每卡形状仍是合法的 `[4, 3]`，前向代码也能拆成两半相乘，却在毫无报错的情况下把 `gate` 和 `gate` 配在了一起。
- **两卡前向与梯度归属**：按[图 24.4A](#fig-24-4)取单位输入 $x = [1, 0, 0]$，得到门控向量 $h$ 后，再做行并行的 `down` 投影。`down` 的首行是 $[1, 2, 3, 4]$，其余行全零，因此 `R0` 算出首个输出分量的部分和 $h_0 + 2h_1 \approx 77.7744$，`R1` 算出 $3h_2 + 4h_3 \approx 885.6838$。TP 组内 AllReduce SUM 得 $963.4582$，与单卡吻合。清空梯度后仅取第 0 通道门控输出 $h_0$ 作标量损失反传：`R0` 上 `gate` 和 `up` 应**只有第 0 行第 0 列**出现非零梯度，`R1` 全零。把同一全局层挪到不同 PP 阶段重跑一次，即可分开“本地行序错”和“全局层号错”。
- **为何只做“导入 → 导出”往返或正输入检查不够**：如果导入和导出共用同一个错误置换（比如互换 `gate` 和 `up`），加载后不经更新直接导出（零步导出）的文件会和源文件逐位相等。仅测正输入也可能漏网：取 $W_{\text{gate}}=\operatorname{diag}(10, 20)$、$W_{\text{up}}=\operatorname{diag}(31, 47)$，输入 $e_1=[1,0]$ 时，正确值 $31\operatorname{SiLU}(10) \approx 309.9859$ 与交换后的 $10\operatorname{SiLU}(31) \approx 310.0000$ 在 BF16 舍入后**都是 `310`**；换用负单位向量 $-e_1$（正确值约 `0.0141`，交换后约 $1.1\times 10^{-11}$），或直接比对激活前的独立投影输出，分支互换才会立刻暴露。

#### 用两个进程复现错误切分

为什么导出的文件完全一样，结果还能错？假设导入时只是对半切，导出时只要把两半原样拼回去，就能通过文件检查。真正暴露差别的是中间那次乘法。对第一张卡，正确的第一项为 $\operatorname{SiLU}(1)\times10$，错误切法却算成了 $\operatorname{SiLU}(1)\times3$。第二张卡甚至会把 10 和 20 当成门控输入。

在仓库根目录执行下面的命令。第一条在一个进程内分别计算两块，第二条需要 PyTorch 带有 Gloo 后端，会在本机启动两个 CPU 进程。

```bash
python labs/onboarding_tp.py
python -m torch.distributed.run --standalone --nproc-per-node=2 labs/onboarding_tp.py
```

两种运行方式应得到相同的最后两行。`roundtrip` 表示未经训练的导入、导出逐元素相同。这里把图中没有指定的输入权重其余列置零。

```text
broken=False roundtrip=True y[0]=963.4582 dx[0]=2027.4911
broken=True roundtrip=True y[0]=4116.2451 dx[0]=8236.8485
```

为了让两个进程都有梯度，这一次取最终输出的首分量作为损失，区别于上面只看 $h_0$ 的检查。每个进程算一个局部向量 $y_r$。总损失为 $L=y_0[0]+y_1[0]$，所以两边反传的起点都为 $[1,0,0]$。为什么输入梯度要相加，而本地权重梯度保留原样？因为同一份输入参与了两项计算，每块权重却只参与其中一项。

只看首个输入 $x_0=z$，第 $i$ 个通道的 gate、up 首列和 down 系数分别记为 $a_i,b_i,c_i$。第一个输出就是 $\sum_i c_i\,\operatorname{SiLU}(a_i z)b_i z$。乘积求导，在 $z=1$ 处有

$$
\frac{\partial L}{\partial z}
=\sum_i c_i b_i\big[\operatorname{SiLU}(a_i)+a_i\operatorname{SiLU}'(a_i)\big].
$$

把 $a_i=c_i=1,2,3,4$ 逐项代入，$b_i=10a_i$，得到上面的 2027.4911。脚本通过 [Gloo 的 `all_reduce`](https://docs.pytorch.org/docs/stable/distributed.html) 分别求和输出与输入梯度。参考端直接读取原始两个矩阵，独立计算前向和梯度，避免把同一条错误规则复制两次。这里显式给定了局部反传起点，没有把普通通信调用当成自动求导算子。

#### GQA/KDA 头组与哨兵值校验

图 24.4B 画的是分组查询注意力（GQA）。本例让每张卡拿到一个完整的 KV 头组和使用它的两个查询头。先看头的逻辑归属，再看矩阵中的排列次序。对于 KV 头数少于 TP 数的配置，还要查清是否复制了 KV 头，不能套用本例的整除切法。

验收时给源权重首列写入**互异整数哨兵值**——如[图 24.4B](#fig-24-4)，4 个 Q 头写 `10..13`，2 个 K 头写 `20..21`，2 个 V 头写 `30..31`（每个头含多通道时编码成 `投影类×1000 + 头号×10 + 通道号`），送入单位向量 $e_1 = [1, 0, \dots]$：
- `TP=2` 按头组切分后，`R0` 在 `[Q, K, V]` 观测顺序下应读到 `[10, 11, 20, 30]`，`R1` 应读到 `[12, 13, 21, 31]`；若算子采用按组交错槽位，先按算子文档列出槽位表再逐槽核对。
- 除首列哨兵值外，须在非对角位置写入不对称标记防止误转置，并保留一条绕过转换器的独立参考前向。

再读 [GLM 的 KDA 转换代码](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L437-L469)。这条路径分别沿第 0 维切 Q、K、V，再把本地分片放入 `in_proj`，导出时沿第 0 维拆成三份。这里能复用的是「先确认每路归属，再按算子要求拼接」的检查方法。图中的 4∶2∶2 头数来自 GQA，不能据此把 KDA 的三个分支也切成 4∶2∶2。

#### 专家映射、共享词表与补齐槽

- **MoE 固定路由用例**：在 `ETP=1, EP=2` 下固定路由，让 2 个不同 token 都只选全局专家 E3，确认只有 E3 的拥有者收到 2 行有效输入、其余专家收到 0 行；再让 1 个 token 按权重 `(0.25, 0.75)` 同时选 E0（输出 2）与 E3（输出 6），核对 combine 输出为 `5.0`，反传单位上游梯度时 E0、E3 分别收到 `0.25` 与 `0.75`。
- **共享词嵌入与输出头（Tied Embeddings）**：加载时两份权重值相同，不代表更新时绑定同步。让输入查表和输出投影产生不同梯度贡献，做一步更新后检查：① 同进程内参数只在优化器中登记一次且累加两路梯度；② 跨 PP 首尾阶段的两份物理副本在步末同步梯度，更新后与恢复后依然相等。
- **TP 词表并行交叉熵的两套口径**：核对 Megatron Core 的 [`vocab_parallel_cross_entropy`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/ops/loss/cross_entropy.py) 时，要分清**目标归属掩码（`target_mask`）**和**物理词表补齐槽处理**这两件事：
  1. `target_mask` 只负责判定目标词表 ID 是否属于本 rank 的 `[vocab_start, vocab_end)`，让本地查表使用安全下标。以 6 个全零 logit、`target=-100` 为例，在无 label smoothing 的默认设置下，目标查表贡献在各 rank 上为零，但未应用 `loss_mask` 的逐 token 损失仍是 $\ln 6$，每个 logit 的梯度仍是 $1/6$。训练侧必须通过 `loss_mask` 将该位置从损失和有效 token 计数中同时排除，辅助头也要用各自的掩码；
  2. 为满足 TP 整除而额外补齐的词表行，若未在 softmax 归一化前显式屏蔽（例如 5 个真实类别补齐到 6 行，且 6 个 logit 全为 0），补齐槽会进入指数和分母，使目标概率从 $1/5$ 降为 $1/6$、loss 从 $\ln 5$ 升为 $\ln 6$，并给补齐槽回传 $1/6$ 的梯度。比较 HF 与 Core 的交叉熵损失前，须核对两端对补齐槽的处理是否一致（推导见 [附录 R 分片词表损失](reference.md#手算分片词表的损失梯度与标签归属)）。

---

### Qwen Flash-Next 并行约束

上面解的是 **TP 和 EP（沿通道或专家维切参数）**；进入长序列训练后，还要过 **CP（沿序列维切 token）** 这一关。当同一主干混用多种不同历史依赖的子层——例如 [§5.2.2 的 Qwen Flash-Next 混合架构](qwen.md#522-从-qwen-到-qwen38) 同时包含稀疏注意力（QSA）、门控线性递推（GDN）和 n-gram 短卷积（PLE）——每类子层跨卡需要的历史信息不同，必须按子层分别核对 CP 契约与回退路径：

| 混合子层 | 跨 Token 依赖什么 | CP > 1 时的通信与回退规则 | 最小跨分片测试输入（CP=2、长 8 连续切片：R0 持 0..3，R1 持 4..7） |
| --- | --- | --- | --- |
| **QSA（稀疏注意力）** | 从全局历史中检索候选 KV 块 | 保留本地 Q，前向 AllGather 完整 KV（留意临时显存峰值），反向对 KV 梯度归约后取回本地分片 | Q/K/V 全置 0，仅位置 3 的 V 某通道加 1。因 Q、K 全 0，位置 4 对 `0..4` 五个位置注意力等权（各占 $1/5$），输出应从 0 变为 $1/5$；若文档边界在 3 与 4 之间则保持 0 |
| **GDN（门控 DeltaNet）** | 后段严格依赖前段的递推状态 | 走**头交换路径**时，用 All-to-All 把序列分片换成头分片，各卡算完完整序列再逆交换；若头数不能被 CP 整除，回退为全序列汇集、重复计算再切片 | 给不同头设不同衰减率，核对交换后的逻辑头号和序列顺序，以及逆交换是否送回原拥有者（漏逆交换会把头维当成序列维） |
| **PLE（n-gram 查表 + 短卷积）** | 短卷积只看紧邻的 `(核宽−1)×扩张率` 步边界历史 | 满足条件（CP>1、关 SP、halo 不超本地分片长）时走 **halo 边界交换**，只拉前一分片尾部并回传边界梯度；否则回退全量汇集 | 核宽 3、扩张 1，把读上一位置的核权置 1，位置 3 输入加 1：同文档下位置 4 输出加 1；若位置 4 是新文档开头则输出不变 |

启用 `CP > 1` 前，核对整除条件与流水线透传：连续切片要求物理序列长度能被 CP 整除；GDN 头交换要求头数（或 joined QKV 各段通道宽）能被 CP 整除；PP 流水线中须确认序列只做一次 CP 切分，且文档边界 `cu_seqlens` / `masks` 完整透传到每一层（CP 布局推导见 [§8.2 CP 跨卡历史与负载](model-parallel.md#82-上下文并行与长序列注意力)）。

---

### MTP 目标、权重与阶段归属

多 token 预测（Multi-Token Prediction，MTP）在主头（预测下一词 `+1`）之外，增加向前多看一步（`+2`）的辅助预测头。接入和验收 MTP 时，必须独立核对三件事：

<span id="fig-24-5"></span>

[![图 24.5　MTP 双维度验收：左侧对照两篇打包文档下主头（分母 3）与 MTP 辅助头（分母 1）的合法位置；右侧展示源 45 层主干与本地减层 5 层及 MTP-only 尾段的源主干深度映射。](../figures/onb-mtp-mask-and-stage.svg)](../figures/onb-mtp-mask-and-stage.svg)

本书绘制 · SVG · [查看大图](../figures/onb-mtp-mask-and-stage.svg)

1. **逐头核对有效位置和分母**：如[图 24.5](#fig-24-5)左侧，两篇打包文档 `甲1, 甲2, 甲3 | 乙1, 乙2` 下，主头合法行 3 处（掩码 `[1, 1, 0, 1, 0]`），MTP 辅助头仅 `甲1→甲3` 合法（掩码 `[1, 0, 0, 0, 0]`，分母为 1）。只改动 `甲3` 的 token ID 时，应看到 `甲2` 的主目标与 `甲1` 的辅助目标同步变化、乙文档所有目标不变。绝不能把主头掩码照搬给辅助头。
2. **区分源层号和缩小后的层号**。假设源主干有 45 个 HF 块，首个辅助头在 `layers.45`。实验只留 5 个主干块，原文件里的 `layers.5` 仍是普通主干块。[这一版转换器](https://github.com/modelscope/mcore-bridge/blob/89633e213fdc9e03175f2c67a5b681bb880c1096/src/mcore_bridge/model/mm_gpts/glm5_next.py#L537-L590)按 `self.config.num_layers // 2 + layer_idx` 找键，因为这里一个 HF 块对应两个混合子层。若把配置直接缩到 10 个子层，首个辅助头就会去读第 5 块。制作小模型时可以先从源文件抽取第 45 块的辅助头并显式改名到第 5 块，或在转换时保留源深度并单独算源键。验证时对照原始 `eh_proj.weight` 的值。若整个前缀不存在，这一版的非适配器加载路径还可能转入随机初始化，训练能启动也不能证明读到了发布权重。

3. **单独覆盖 MTP-only 流水线阶段**：PP 切分中，最后一个 stage 可能不含任何主干层（本地主干层表为空）、只承载 MTP 模块。须单独确认：① 正确建出共享 embedding 与 MTP 模块（如 `GPTModel` 在 `pre_process` 或 `mtp_process` 为真时建 embedding）；② 接住上一 stage 传来的隐藏状态并与同一微批输入对齐；③ 辅助损失的梯度能回流到共享权重和上游主干；④ 关闭 MTP 时跳过辅助权重创建，不留悬空参数。

单独归一化时，主头和辅助头分别用各自的掩码求损失和，再除以各自的有效目标数。[图 24.5](#fig-24-5)的例子中，这两个分母分别为 3 和 1。只有一个 MTP 深度时，总目标是 $\mathcal{L}_{\text{main}} + \lambda\mathcal{L}_{\text{MTP}}$，其中 $\lambda$ 由 [`mtp_loss_scaling_factor`](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/multi_token_prediction.md#related-arguments) 控制。关闭 MTP 后，目标只剩主损失。验收时要核对训练配置采用的归一化方式，尤其别拿日志值代替实际参与反向的损失。

完成 §24.1–§24.2 后，把下面四行核对结果保存下来，作为进入 §24.3 数值对齐的固定起点：

| 清单板块 | 固定与记录项 | 留存的可复查记录 |
| --- | --- | --- |
| **模型与代码环境** | HF revision、safetensors 索引、HF `model_type`、Swift/Bridge 注册名、`ms-swift` / `mcore-bridge` / `Megatron Core` commit 与进程内 `__file__` | 任一缺失参数键或接口报错都能回到同一份代码与发布件 |
| **样本与监督契约** | PT/SFT 入口、训练与冻结参数、模板、tokenizer/processor、`position_ids` 与 `cu_seqlens` | 同一固定样本走 HF 与 trainer collator，保存 `input_ids`、`position_ids`、`labels`、有效分母 $N$ 及防泄漏扰动结果 |
| **层图与权重分片** | 全局层号→层型表、本地 PP/VPP 层号、SwiGLU/QKV/KDA 槽位、专家编号、tied 参数、MTP 深度映射 | 逐层映射表、哨兵值分片检查、独立参考前向与不更新直接导出结果 |
| **并行范围说明** | 明确列出已验证与待验证的 TP/SP/PP/VPP/CP/EP/FSDP 组合、精度与序列长度 | 每新增一个并行轴补一份单轴验证记录 |

---

## 24.3 数值对齐、回归与断点恢复

前两节锁定了输入、层结构与权重分片；本节承接 [§23.2 的通用验收顺序](adaptation.md#232-权重转换算子对齐与数值验收-sop)，解决三个核心问题：**逐级数值怎么对齐、真实回归怎么查到根因、以及多步更新与断点重启能不能接上**。

### 逐级验收与容差校准

不要一上来就在目标多机大拓扑上同时打开 TP、PP、CP、EP、FP8 和激活重算——一旦 loss 偏离，十几个变量缠在一起无从定位。按[图 24.6](#fig-24-6)把验收拆成五级，**每一级只多引入一个变量，失败就退回最近一个已通过的参考点**。

<span id="fig-24-6"></span>

[![图 24.6　五级渐进验收阶梯（Stage 0 CPU → Stage 4 目标多机）。每一级标明必查证据与未覆盖范围；Stage 4 在测稳态吞吐前必须先过目标多机短步数值门槛。](../figures/onb-progressive-ladder.svg)](../figures/onb-progressive-ladder.svg)

本书绘制 · SVG · [查看大图](../figures/onb-progressive-ladder.svg)

| 验收层级 | 固定输入与拓扑 | 重点保存并比对什么 | 通过后还没覆盖什么 |
| --- | --- | --- | --- |
| **Stage 0 · CPU** | 手算线性层算例 + 真实发布件静态清单 | 原始参数键覆盖率、dtype、样本 `input_ids`/mask/$N$、FP64 前反向与一步 SGD、哨兵值映射与不更新直接导出 | GPU 算子内核、低精度舍入与跨卡通信 |
| **Stage 1 · 单卡 / 最小子图** | 保留全部层型与 MTP 的**全宽真实层**或最小可运行子图 | HF 参考 vs Core 的逐层激活、logits、loss、输入梯度、参数梯度与连续 2 步更新；双侧复跑测自然波动 | 跨 rank 切分、集合通信与归约顺序 |
| **Stage 2 · 少卡单轴** | 与 Stage 1 相同的逻辑权重和全局 batch，**分别单开** `TP2`、`TP2+SP`、`CP2`、`PP2`、`EP2` | 拼回全局逻辑坐标后的中间输出与全参数梯度；检查跨文档边界、空专家与复制参数同步 | 多轴组合交互、真实层深显存与长程恢复 |
| **Stage 3 · 完整模型** | 恢复真实层数与完整发布权重，放到能放下的最小拓扑 | 连续多步更新增量对照；**保存后重启处理同一下一批**对照；完整 HF 权重导回 | 跨机网络抖动、满载序列长度与稳态吞吐 |
| **Stage 4 · 目标多机** | 正式序列长度、混合数据与目标并行组合（含目标精度与重算开关） | **先过短步数值门槛**（固定前几步无 NaN/Inf、跨 rank 复制参数一致、loss 与梯度范数符合容差），再关闭检查测稳态窗口吞吐、显存峰值、A/B/A 对照与 trace | 更换融合算子或低精度开关后，须重新过短步数值门槛 |

**模型太大放不进单卡时怎么建参考？** 不要把每层权重截成前 $N$ 行凑一个“窄模型”去校全尺寸精度——截宽会直接改变点积尺度、归一化统计和注意力分布。应从真实发布权重中抽出**全宽度的完整层或生产-消费最小子图**（例如包含全部混合层型，或把 [CSA2 的 Full 生产层与 Reuse 消费层](deepseek.md#csa2-的生产层消费层与搜索范围) 放在同一子图里），喂入该层实际读取的真实输入和跨层状态，在单卡（放不下就用能跑该子图的最小拓扑）上对齐前向、输入梯度和权重梯度；完整模型的层间引用和整步更新留到 Stage 3 验收。

**比较容差怎么定？** 先把分片拼回全局逻辑坐标，再按三条规则判断：
1. **先查非有限值**：本应有限的张量只要出现 `NaN` 或 `Inf`，直接判失败，不让后续平均或分位数把它掩盖掉。
2. **离散量精确一致**：token ID、位置编码、loss mask、权重行号，以及“给两侧喂完全相同的路由分数时”的 MoE top-k 索引，在约定了相同的并列处理规则后应逐元素一致。（两端各自算路由分数时，浮点舍入可能在近似平局处翻动 top-k，需同时记录分数差、路由索引差和最终输出影响。）
3. **连续量用双指标并提前校准容差**：设参考为 $R$、候选为 $C$，同时记录最大绝对误差 $\max_i |C_i - R_i|$ 与相对 $L_2$ 误差 $\|C - R\|_2 / \|R\|_2$（参考全零时相对项记 `N/A`，改看绝对误差）。不要拿一个统一阈值硬套 FP64、BF16 和 FP8：CPU FP64 按舍入级核对；GPU 低精度先在同精度下各复跑两次，把重复波动和归约顺序差异量出来，再定本次验收门槛。

#### 单卡到两卡列并行手算

先在 CPU 上用纯 SGD 跑通一个手算线性层 $Y = XW$（数学权重按列存输出特征），输入 $X = \begin{bmatrix}1 & 2 \\ 3 & 4\end{bmatrix}$，刻意取**非对称权重** $W = \begin{bmatrix}2 & 0 \\ 1 & 3\end{bmatrix}$（误转置时形状仍是 $2\times 2$，但输出立刻变化）：
- 前向：$Y = XW = \begin{bmatrix}4 & 6 \\ 10 & 12\end{bmatrix}$；只对第二条 token 求和作损失 $L = y_{1,0} + y_{1,1} = 22$（检验梯度是否只流向第二行）；
- 反向：$dY = \begin{bmatrix}0 & 0 \\ 1 & 1\end{bmatrix}$，得 $dX = dY\,W^\top = \begin{bmatrix}0 & 0 \\ 2 & 4\end{bmatrix}$，$dW = X^\top dY = \begin{bmatrix}3 & 3 \\ 4 & 4\end{bmatrix}$；
- 学习率 $\eta = 0.1$ 走一步纯 SGD，PyTorch `Linear.weight`（存 $W^\top$）的变化量是 $\begin{bmatrix}-0.3 & -0.4 \\ -0.3 & -0.4\end{bmatrix}$。

在仓库根目录运行 `python labs/onboarding_linear_sgd.py`，可用 [PyTorch 算例文件](../labs/onboarding_linear_sgd.py)在 CPU 上复核前向、梯度和一步更新。全部断言通过时，脚本正常退出。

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

把同一线性层按输出特征做 `TP=2` 列并行拆给两张卡：两卡都读完整 $X$，`R0` 用权重列 `[2, 1]` 算出 `[[4], [10]]`，`R1` 用权重列 `[0, 3]` 算出 `[[6], [12]]`，沿最后一维拼接恢复 `[[4, 6], [10, 12]]`。反向传入 `dY = [[0, 0], [1, 1]]` 时，两卡对第二条 token 的输入梯度贡献分别是 `(2, 1)` 和 `(0, 3)`，经 TP 组 AllReduce SUM 恰好合成 `(2, 4)`；权重梯度留在各自持有的列上无需归约。按“本地切片 → 全局重组 → 梯度与更新”三步核对，就能把权重错切、输出错拼和漏归约逐一拆开。

---

### 真实失败案例

实际接入中最棘手的 Bug 往往**不会报任何错误**，甚至在单卡前向或前几步日志里看似正常。下面剖析两起公开的真实训练回归，[图 24.7](#fig-24-7)列出了从故障现象到修复验证的证据。

<span id="fig-24-7"></span>

[![图 24.7　两起公开真实回归的取证链：ms-swift #10686/#10687（GLM-5.3-Flash MTP 掩码缺失与日志重复归一）与 mcore-bridge #173（Qwen3.5 TP=4 + SP 下 lora_B 分叉为 0/0/0/0.007745，导致 rank 0 导出恒零）。](../figures/onb-bug-forensics-cases.svg)](../figures/onb-bug-forensics-cases.svg)

本书绘制 · SVG · [查看大图](../figures/onb-bug-forensics-cases.svg)

#### GLM-5.3-Flash MTP 掩码缺失

- **背景与来源**：GLM-5.3-Flash 在 Megatron-SWIFT 下开启 MTP 做 SFT 训练（[问题报告 #10686](https://github.com/modelscope/ms-swift/issues/10686) · [修复与实验记录 #10687](https://github.com/modelscope/ms-swift/pull/10687#experiment-results)）。
- **故障现象与根因**：故障运行日志暴露出 MTP 反向梯度异常，且打印的 MTP loss 数值明显偏小。顺着调用链排查出**两个独立缺陷**：
  1. **漏传 `loss_mask`**：调用 Megatron 侧 `process_mtp_loss` 时没有传入 SFT 的有效 `loss_mask`，内核回退成全 1 掩码。交叉熵对 logits 的梯度是 $p - y$；当 `-100` 忽略位置没有被清零且不存在目标项（$y = 0$）时，反向留下的就是 $+p = +\operatorname{softmax}(\text{logits})$——模型被强迫在提问和 padding 位置上压低所有词的概率，异常梯度直接污染主干参数；
  2. **日志重复归一**：另一处独立统计 bug 把已是 per-token 口径的 MTP loss 又额外除以了 `num_microbatches * n_steps`（微批数量 × 步数），掩盖了真实损失量级。
- **修复与当前复测范围**：PR #10687 补传 `loss_mask` 并去掉日志里的多余除法。公开记录包含故障运行日志与修复后的单元测试验证；若要进一步确认真实 GPU 整程训练恢复正常，还需固定同一批 SFT 样本补做“关闭 vs 开启 MTP”的逐位置梯度与多步收敛配对复测。

#### Qwen3.5 TP/SP LoRA 跨卡分叉

- **背景与来源**：Qwen3.5 开启 `TP=4` + Sequence Parallelism（SP）做 LoRA 微调（[mcore-bridge PR #173](https://github.com/modelscope/mcore-bridge/pull/173#observed)）。
- **观测现象**：连续训练 3 步后，同一 TP 组 4 张卡上本应完全一致的复制参数 `lora_B`，实测数值分叉为 **`0 / 0 / 0 / 0.007745`**。由于权重导出默认只取 **rank 0**，结果训练日志里明明还在跑，最终导出的 LoRA 权重却表现为**恒零**。
- **根因**：开启 SP 后，残差与归一化区段的激活沿序列维切分给各 TP rank，每个 rank 上复制的 LoRA 因子（`lora_A` / `lora_B`）只见到了序列的一段。由于这些复制参数缺少 SP 同步标记，反向结束时没有在 TP 组内对其梯度求和，各 rank 拿着各自的局部序列梯度直接更新，造成跨卡分叉。
- **修复与当前复测范围**：为 TP 组内复制的 LoRA 因子补上 SP 标记并执行组内梯度求和，重跑 3 步后同组 4 张卡的 `lora_B` 恢复一致。该 PR 的公开观测点在第 3 步参数快照；若需确认第 1 步反向梯度本身已逐元素消除偏差，在首步梯度归约后另采一次梯度记录即可。

---

### 沿优化器状态追到第二步

前面的列并行手算用的是纯 SGD，单步误差和权重增量成线性比例；可一换成真实训练里的 **AdamW**，很多分布式适配问题就会表现为“**第 1 步前向和 loss 看似对齐，第 2 步突然超差**”。

原因有两层：第一，第 1 步两条路径从同一份初始权重出发，而第 2 步前向读入的已经是各自更新后的新权重；第二，**AdamW 的自适应归一化会把第 1 步绝对值极小、但符号相反的梯度差直接放大成反向的整步更新**。

用标量权重手算就能看清：设两条路径初始权重相同、忽略权重衰减且首步初始一二阶矩 $m_0 = 0, v_0 = 0$。经偏差校正后，AdamW 第 1 步的更新量退化为：

$$
\Delta \theta_1 = -\eta \cdot \frac{g}{|g| + \epsilon}.
$$

令稳定项 $\epsilon = 10^{-8}$。某归一化参数在参考路径和并行路径上因浮点累加顺序略有不同，算出的近零梯度分别是 $g_A = +10^{-8}$ 和 $g_B = -10^{-8}$：两者的**绝对误差**只有 $2\times 10^{-8}$（很容易被常规绝对容差如 `atol=1e-4` 放行），但按上文定义的**相对 $L_2$ 误差**却是 $2\times 10^{-8} / 10^{-8} = \mathbf{200\%}$。代进上式后：

$$
\Delta \theta_{1,A} = -0.5\,\eta, \qquad \Delta \theta_{1,B} = +0.5\,\eta.
$$

两个绝对值微小的舍入差经 AdamW 归一化后，直接变成**幅值半个学习率、方向完全相反**的参数跳变，随后在第 2 步前向里迅速放大。

:::flow 第二步超差的受控回放步骤
留存首步快照｜两条路径各导出首步梯度（裁剪前后）、Adam m/v/step 与更新后权重 > 受控第二次前向｜让两条路径加载“同一份首步逻辑权重”并读入同一第二批输入 > 区分根因｜共享权重后偏差消失，说明问题出在首步更新增量；若仍超差，沿第二步前向追首个异常算子 > 完整第二步｜再恢复同一份优化器状态与数据游标核对整步更新
:::

MoE 模型在第 2 步还常遇到**“空专家首次收到 token 时超差”**：如果某个专家在第 1 步没有分到任何 token，检查它在跨 rank 归约后拿到的是 `grad = None` 还是全零张量 `zeros_like(w)`。在 PyTorch `AdamW` 里，`grad is None` 会跳过这个参数，而显式全零梯度仍会触发这一步的权重衰减（weight decay）和动量衰减，导致该专家在第 2 步首次被路由到时起点权重已经不同（参见 [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)）。

---

### 连续运行与断点恢复

只确认“checkpoint 能保存、重启加载不报错”远远不够。长训任务随时可能被抢占重启，只要模型权重、优化器矩、步数计数、学习率调度器、RNG 状态或数据游标中漏掉任意一项，续训后的优化轨迹就会悄无声息地跑偏。

沿用 [§23.2 的“同一下一批”验收方法](adaptation.md#所有组合都按同一顺序验收)，标准恢复对照分两条轨迹：
- **连续运行**：从固定初值连续跑完 Step 1 → Step 2 → Step 3 → Step 4；
- **断点续训**：Step 3 结束后保存完整训练状态并退出进程，重启加载后读入完全相同的第 4 批数据跑 Step 4；
- **核对顺序（先静态状态，再数据进度，最后下一步更新）**：① 先核对重启加载后的模型权重、分布式优化器格式下的一/二阶矩与 `step` 计数、学习率调度器状态和 RNG 状态与保存前一致；② 再核对数据游标与第 4 批 `input_ids`、有效分母 $N$ 逐位一致；③ 最后比对第 4 步的前向 loss、反向梯度与参数增量 $\Delta W$。

<span id="fig-24-8"></span>

[![图 24.8　断点恢复的“同一下一批”双轨对照与正反实测：先验加载后的权重/矩/step/LR/RNG，再验数据游标与第 4 批输入，最后比对第 4 步更新。下方对照 Plumbline §4.2.2（3.7% vs 0.02%）与 NVIDIA 逐位确定性续训。](../figures/onb-checkpoint-resume-diff.svg)](../figures/onb-checkpoint-resume-diff.svg)

本书绘制 · SVG · [查看大图](../figures/onb-checkpoint-resume-diff.svg)

[图 24.8](#fig-24-8)下半部分并排展示了同一套检查在公开实践里的失败拦截与通过案例：

- **失败案例 · GLM-5.3-Flash + CPU Offload**：Amazon 团队在 [Plumbline 论文](https://arxiv.org/abs/2611.13393)的 [§4.2.2 恢复状态案例](https://arxiv.org/html/2611.13393v1#S4.SS2.SSS2.Px5)记录了一处极隐蔽的恢复缺陷——当 GLM-5.3-Flash 把优化器状态 offload 到 CPU 时，重启加载漏掉了恢复优化器的 **step count**，步数归零直接重置了 Adam 的偏差校正因子 $1-\beta_1^t$ 与 $1-\beta_2^t$。结果**恢复后的 loss 相对连续运行偏离高达 3.7%**，而相同条件下无中断重复运行的最大波动只有 **0.02%**。这类缺陷在前向对照和权重加载检查里完全看不出来，只有同批次保存恢复对照能第一时间拦住。
- **通过案例 · NVIDIA Megatron Core 逐位确定性续训**：[NVIDIA 技术博客](https://developer.nvidia.com/blog/scale-bitwise-deterministic-pretraining-with-nvidia-megatron-core/) 展示了在万亿级规模下让无中断运行与断点重启**逐位一致（bitwise identical）**所需的条件：完整保存权重、优化器矩、步数、RNG 与数据游标，并保持并行拓扑（TP/PP/DP/EP/VPP）、样本顺序以及容器、CUDA、cuDNN、NCCL、PyTorch 和 Transformer Engine 的版本一致。

如果重启时因扩缩容改变了 TP/PP/EP/DP 度数，需要按 [Megatron Core 分布式优化器 checkpoint 格式文档](https://docs.nvidia.com/megatron/api-guide/core/dist-checkpointing#distributed-optimizer-checkpoint-formats) 另做一次跨拓扑恢复测试，核对参数和优化器分片重映射回全局坐标后是否一致。

#### 在新进程里读回第四批

运行 [`python labs/onboarding_resume.py`](../labs/onboarding_resume.py)。模型只有两个权重，每批只有一个向量。为模拟随机数据增强，我们给固定向量加少量高斯噪声，把得到的 $x$ 送进损失 $(w^\top x-1)^2/2$。这样，读错批次和读对批次却用错随机数会留下不同的痕迹。

先连续走三步，在第三次优化器和学习率调度器都更新后、取第四批之前写盘。连续运行的进程继续走第四步，另一个 Python 进程从文件重建模型和优化器。每种故障都重新读盘，只改一处。下面是 CPU、FP64 下的一次结果，随机数和末位小数可能随环境变化。

| 恢复时的改动 | 读到的批次 | 更新前损失 | 本步计算最早出现差异的位置 | 参数增量的最大绝对差 |
| --- | ---: | ---: | --- | ---: |
| 完整恢复 | 4 | 1.88136739 | 无 | 0 |
| 只把 AdamW 步数清零 | 4 | 1.88136739 | 参数增量 | 0.01247308 |
| 换随机种子 | 4 | 1.91683589 | 加噪后的输入 | 0.00062373 |
| 游标退一格 | 3 | 0.01626053 | 样本编号 | 0.01243860 |

第二行尤其容易漏掉。第四批输入和更新前的权重完全一样，前向与反向自然相同。直到优化器更新，才会用到步数。取 $\beta_1=0.9$，正确的一阶矩校正分母是 $1-0.9^4=0.3439$。误把步数清零后，本次分母变成 $1-0.9=0.1$。旧的一阶矩还在，校正却按第一次更新来算，二阶矩也有同样的问题。若先查恢复后的静态状态，甚至可以在读第四批之前就发现错误。

最后一行的损失最低，但它读错了题。真正的加载器会打乱、分片、预取，还可能把一条长文档拆给多个批次。记录游标时要分清「工作进程已经读到哪里」和「上一次成功更新实际消费到哪里」。例如预取队列里还有两批，直接从文件读取位置恢复就可能跳过两批。把恢复后首批的样本 ID、文档内偏移和打包边界与连续运行逐项比较，比只看 epoch 编号可靠。

这个实验只有一个 CPU 随机源和一份优化器状态。迁到多卡时还要按进程恢复用到的随机源，核对分布式参数与矩的分片，并验证保存完成标记只在所有必要文件都可读后才发布。另做一次在保存中途退出的演练，确认重启能回退到上一份完整快照。

> **交接给第 25 章 RL 训练**：通过多步对齐和恢复验收后，把 checkpoint 交给 [第 25 章的 RL 训练与外部 Agent 联调](rl-onboarding.md#252-两轮训练与权重发布闭环) 时，连同权重版本、chat template 和固定样本一并交付，便于 rollout 侧核对[带工具训练行的动作 logits 位置](agent-rollout.md#交互过程怎样变成一条训练样本)。

---

## 24.4 启动与训练故障排查

通过小规模精度与恢复验收后，新模型进入多机大批量训练。现场最常碰到三类故障：**作业启动失败或中途挂起**、**训练中途爆 NaN / Loss 尖峰**，以及**开启异步梯度归约或 CPU 暂存后偶发静默数值错乱**。本节把这三类排查落到具体的 rank、张量与内存事件上。

### 启动失败与运行挂起

进程可能在等数据、点对点消息、集合通信或设备事件。“Rank 0 还在打日志”或“Rank 0 报 NCCL 超时”**通常只是症状**：Rank 0 已走到同步点，还要查哪个同伴没有到达。

<span id="fig-24-9"></span>

[![图 24.9　启动失败与挂起排查：上半部分用 4-Rank 矩阵定位 R2 数据读取早退；下半部分还原 BLOOM-176B 从 2022-04-30 首现评估挂起到 05-18 复现抓栈定因的两轮排查过程。](../figures/onb-rank-stage-hang.svg)](../figures/onb-rank-stage-hang.svg)

本书绘制 · SVG · [查看大图](../figures/onb-rank-stage-hang.svg)

1. **Rank 0 报超时、其余卡在通信：按「Rank × 阶段」对齐日志。** 不要拿未同步的跨机时钟猜先后。如[图 24.9A](#fig-24-9)，2 节点 × 2 卡作业中 R0、R1、R3 都卡在反向 AllReduce 等待超时；把四个进程按 `1.导入路径 → 2.建层与建组 → 3.数据读取 → 4.前向 → 5.反向归约` 拉齐，才能一眼看到 R2 在阶段 3 因缺挂载文件早已退出。用 R2 的解释器和环境变量单独读该样本，修好挂载后再重放。
2. **全员已进通信仍卡死：按进程组核对调用序。** 如果日志表明全员已进入反向，按进程组逐 rank 对照：**集合通信序号、操作类型、组成员、张量形状和 dtype**。多个 NCCL 进程组交替通信时，若前一组还有未等待的异步 `Work`，切换前先调 `wait()` 建立 CUDA stream 依赖。收窄边界时先加不改变控制流的轻量日志，别一上来就到处插 `dist.barrier()`，否则容易把竞态时序冲掉。
3. **无报错、GPU 100% 满载自旋：分轮保留调用栈定位主机锁。** 以 BigScience 公开的 BLOOM-176B 事故纪事为例，这类挂起往往经历多轮才水落石出：首次发生在 [2022-04-30（第 45,000 步评估）](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md#2022-04-30-hanging-at-eval)，作业在评估阶段卡死且 GPU 保持 100% 空转、不触发 NCCL 超时；直到 [2022-05-18（Hanging at eval redux）](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md#2022-05-18-hanging-at-eval-redux) 再次复现，工程师抓取各 rank 调用栈才最终追到 PyTorch `DataLoader` 的已知多进程锁死锁缺陷（`pytorch/pytorch#25158`），通过把验证集设为 `num_workers=0` 绕过并复测通过。

上大作业前，先用覆盖全部层型的减少层数配置和固定短样本跑 1～3 步真实更新（最小冒烟测试，例如 `DP=2`、单微批样本数 `micro_batch_size=1`、全局批大小 `global_batch_size=4` 且关掉 batch ramp-up，每副本恰好累积 $4/(2\times 1)=2$ 个 microbatch），确认前向、反向、优化器更新和进程退出全部走通。下表汇总了启动期常见的四类故障入口：

| 启动故障现象 | 最先抓取的证据 | 排查动作 |
| --- | --- | --- |
| 参数缺失 / 函数签名报错 | 各节点 Python 解释器与 `ms-swift` / `mcore-bridge` / `Megatron Core` 的 `__file__` 路径 | 核对三个代码仓库的 commit 与安装包版本，先过静态建层检查 |
| 单机正常、换多机立刻挂 | 各节点模型目录、数据挂载、缓存与 NCCL 网卡环境变量 | 在报错节点用同一环境单独读样本与测试建组 |
| 仅 Rank 0 打日志，训练停滞 | 全体 rank 的阶段矩阵、组成员、最后完成的 collective 与进程栈 | 区分早退缺席（图 24.9A）、数据锁死锁（图 24.9B）与通信错序 |
| 首步通过、第二步 OOM 或数值异常 | 首步末活跃显存块、优化器新建状态占用、权重增量 | 至少跑满 2 步且覆盖真实微批累积数（优化器常在首步更新时才建 FP32 矩：每 1 亿参数仅两份矩就占约 0.745 GiB） |

---

#### 两个进程都到了，调用仍然对不上

再看一种容易漏掉的挂起。在同一个 TP 组中，给每次集合通信按调用顺序编号。在发起前记一行，在等待完成后再记一行。下面只列发起记录。

| 组内序号 | R0 | R1 |
| --- | --- | --- |
| 16 | AllReduce，FP32，8 个元素 | AllReduce，FP32，8 个元素 |
| 17 | AllReduce，FP32，1 个元素 | AllGather，BF16，每卡 8 个元素 |
| 18 | AllGather，BF16，每卡 8 个元素 | 未见记录 |

即使 R0 已经把第 18 次操作排入异步队列，也要从第 17 次查起。假如只有 R0 计算日志指标，并在条件分支内调用归约，R1 就会直接走到下一次收集。修复时把归约放到所有组员都会走到的位置，只让 R0 负责写日志。重放同一批，核对第 17、18 次的组成员、操作、形状和数据类型，再确认所有句柄完成。同一编号只有在同一通信组内才有可比性。

### NaN 与 Loss 爆炸定位

遇到 `NaN` 或恶性 loss 爆炸时，直接盯着总 loss 曲线调小学习率往往治标不治本。标准定位分两轮：**第一轮必须完整保留原训练条件**（原精度、原融合算子、原并行拓扑、原 dropout/随机状态以及触发异常的那个 batch），从故障前最近一个稳定 checkpoint 重放，先确认故障能够复现并截获首个非有限张量——如果一上来就切 FP32 或关随机项，往往会把依赖特定边界条件才触发的溢出直接“改没了”。

<span id="fig-24-10"></span>

[![图 24.10　固定输入重放定位首个异常张量的六道关卡，以及 K2-V2 §3.5（70B 预训练约 464,000 步恶性 loss spike）中线上自动回滚与离线重放归因的分工。](../figures/onb-nan-replay-waterfall.svg)](../figures/onb-nan-replay-waterfall.svg)

本书绘制 · SVG · [查看大图](../figures/onb-nan-replay-waterfall.svg)

在第一轮原条件重放中，沿[图 24.10](#fig-24-10)的六道关卡由左向右截获第一个非有限或数量级跳变的张量：

1. **关 1（输入与分母）**：先打印各副本有效监督数 $N$ 和全局分母。整批全为 `-100` 时直接求均值会除零出 `NaN`；多模态样本还要查图像像素或网格是否含非有限值。
2. **关 2（前向逐层）**：记录各层 Norm 输出、QK 点积最大值、线性注意力（GDN/KDA）递推状态范数和 MoE 路由分数，定位首个激活尖峰出现的层号与子模块。
3. **关 3（Logits 与交叉熵）**：检查 `max(logits)` 溢出、词表补齐槽是否混入 softmax、MTP 掩码是否退化为全 1（§24.3 案例），以及交叉熵是否在 FP32 下累加。
4. **关 4（反向梯度）**：在混合精度去掉 loss scale（`unscale`）前后分别核对 `dW`/`dX` 与跨 DP 分母。例如两副本分别有 2 和 6 个有效目标，若只有 6 目标副本梯度爆大，用单卡等精度参考复算这 6 项就能看清是否多除或少除了分母。
5. **关 5 & 关 6（裁剪、更新与下步读回）**：如果前向、反向都有限而下一步骤然爆炸，导出同一参数的更新前后权重和 Adam `m/v/step`（§24.3），并排查下面要讲的异步缓冲区覆写。

确认故障能在原条件下稳定复现并锁定大致关卡后，**第二轮再一次只改一个隔离条件**——轮流尝试切回 FP32、替换单个可疑融合算子或缩回两卡拓扑，定位修复后再回原配置复测。自动化的数值故障二分和算子拦截思路可延伸参考 [MindSpore 精度调优案例](https://www.mindspore.cn/mindformers/docs/zh-CN/r1.3.2/acc_optimize/acc_optimize.html)、[TTrace](https://arxiv.org/html/2506.09280) 与 [OpGuard](https://www.usenix.org/system/files/osdi26-zhou-ziming.pdf)。

在生产长训中，线上止血和离线归因是两步工作。以 LLM360 公开的 [K2-V2 技术报告 §3.5](https://www.llm360.ai/reports/K2_V2_report.pdf#page=22) 为例：70B 预训练在约 464,000 步附近遇到越阈值的恶性 loss spike，监控系统自动告警、中止作业并回滚到上一个稳定 checkpoint 重启，使损失曲线恢复正常。线上回滚保证了集群不空耗算力，但单看回滚恢复曲线本身还不能断言是哪个算子或脏样本触发了尖峰——要坐实算子级根因，事后仍需用该稳定 checkpoint 和对应数据游标走一遍上面的两轮重放。

---

### 异步 ReduceScatter 与 CPU 暂存生命周期

有时候前向、单步反向和优化器全都没问题，可一旦打开**异步梯度归约（ReduceScatter，简称 RS）**或 **CPU 激活/参数暂存（CPU offload / reuse）**，跑进第二步或微批尾部就偶发静默数值错乱甚至 `NaN`。这类故障大多不在算子公式，而在**显存缓冲在通信或拷贝读完之前就被提前清零或覆写**（通信与重叠原理见 [§6.1 集合通信手算](communication.md#63-张量布局与三种基本集体通信) 与 [§22.1 通信计算重叠](optimization.md#221-算子融合与通信计算重叠)）。

<span id="fig-24-11"></span>

[![图 24.11　Megatron Core DDP 的 Bucket 异步 ReduceScatter 真实时序（反向累加进桶内 main_grad → 末微批满桶异步 RS → 步末等待后优化器消费本地分片），以及 CPU 暂存回载防覆写与两步整数回归用例。](../figures/onb-async-buffer-lifecycle.svg)](../figures/onb-async-buffer-lifecycle.svg)

本书绘制 · SVG · [查看大图](../figures/onb-async-buffer-lifecycle.svg)

理解排障切入点，要先对照 [Megatron Core DDP 实现（`distributed_data_parallel.py`）](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/distributed/distributed_data_parallel.py) 看清真实时序，再区分自定义内存池与 CPU 暂存路径：

1. **标准 Megatron Core DDP（Bucket 级异步 RS）**：如[图 24.11A](#fig-24-11)，框架在初始化时为所有参数按 **bucket** 预分配连续的梯度缓冲区（`grad_data` / `main_grad`）。反向阶段，各层算出的 `dW` 直接累加进对应 bucket 的 `main_grad` 中；当最后一个 microbatch 跑完该 bucket 内的全部参数，DDP 在通信流上对整个 bucket 异步发起 `reduce_scatter(SUM)`（`async_op=True`），与更浅层的反向计算重叠。步末优化器更新前，调用 `finish_grad_sync()` 等待全部 bucket 的 RS 完成，再由分布式优化器读取本卡对应的梯度分片执行 `step()`，最后清零缓冲。**排障盯紧两点**：一是最后一个 microbatch 是否触发了所有 bucket（含空专家或冻结边缘层）的通信与排空（drain），避免漏同步拖到下一步；二是在 `finish_grad_sync()` 完成前，绝不能清零、重分配或跨 stream 覆写正在被通信流读取的 bucket 缓冲。
2. **自定义延迟 RS / 独立缓冲池与 `record_stream`**：如果为了进一步压峰值在自定义模块中用临时缓冲提交异步 RS（提交后提前释放输入块），必须牢记“CPU 异步提交返回 ≠ GPU 读完”。PyTorch 的 [`Tensor.record_stream()`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.record_stream.html) 会让缓存分配器推迟底层块复用，但它拦不住手工管理的内存池在未显式等待 CUDA Event 前主动覆写同一缓冲区。
3. **两项最小回归检查**：
   - **连续两次小整数 RS 回归用例**：两个 rank 第 1 步分别喂 `[1, 2, 3, 4]` 和 `[10, 20, 30, 40]`，按块 `ReduceScatter(SUM)` 应得 `[11, 22]` 与 `[33, 44]`。紧接着第 2 步换成量级悬殊的一组整数放进异步流水线——如果单独跑两步都对，放进流水线后第 1 步却混进了第 2 步的数字，就能立刻定位缓冲被提前覆写。
   - **CPU 暂存槽位（D2H / H2D）防护**：反向重放从主机固定内存（pinned memory）往 GPU 拷数据时，在 H2D 拷贝流后记一个 CUDA Event，确认拷完再把槽位还给生产者，并用**槽位代际号**核对读到的是哪一份数据；同时，D2H 释放 GPU 源显存时必须同步清掉按 GPU 地址建的去重表项，防止后一层复用同一显存地址时错读到旧层的 CPU 副本。

---

## 24.5 稳态性能取证

性能优化必须在**数值已经对齐的基线**上做。本节沿用 [§21.1 的可复现基准与稳态计时口径](performance.md#怎样建立能复现的训练基准)，把“同一分母复算”和“trace 关键路径分析”放到一起，给出可复核的性能取证流程。

### 同一分母复算有效吞吐

跨配置比吞吐前，先统一四个计数条件：**分子、分母、稳态窗口和同步边界**，并与 [§21.1 的 A/B/A 协议](performance.md#怎样建立能复现的训练基准) 保持一致：

- **分子（全局有效内容 token 数）**：只计非 padding 的真实内容 token（SFT 中未计入 loss 的提问 token 同样走了完整前反向，计入计算吞吐，同时另报有效监督占比）；**同一逻辑 token 在 TP/PP/CP 各卡上只计一次**。
- **分母（卡数 × 稳态完整步时之和）**：用编译日志、显存池稳定与步时序列确认预热结束，把含首次图编译、权重物化与新建优化器状态的冷启动步踢出去（例如第 1 步 10 s、第 2～10 步各 1 s，10 步均值是 1.9 s，稳态步时是 1.0 s，两者分列）。正式测速关闭 profiler，在所有 rank 对齐起点后连续跑完稳态窗口，等设备工作及最慢 rank 全部完成再读墙钟终点。
- **A/B/A 交替复测**：在同一组独占节点上依次跑基线 A、候选 B、同版基线 A，每轮恢复同一 checkpoint、优化器、学习率调度器、RNG 状态与数据游标；先重放短窗口确认数值容差通过，再用 $t_A = (t_{A_1} + t_{A_2})/2$ 计算步时下降 $1 - t_B/t_A$ 与吞吐增幅 $t_A/t_B - 1$。

看一个 4 卡复算小例：`DP=2, TP=2`，单个窗口内两个 DP 副本各处理一条 4 token 的样本。每个 TP 组里的两张卡合算同一条样本，所以全局内容 token 数是 $4 + 4 = \mathbf{8}$（不能把四张卡各见到的 4 token 错加成 16）。若该稳态窗口完整耗时 $2.0\text{ s}$，全局吞吐就是 $8 / 2.0 = 4\text{ tok/s}$，每卡每秒有效 token 数（Tokens per GPU per Second，TGS）为 $4 / 4 = \mathbf{1\text{ tok/s/GPU}}$。若候选日志把数据加载等待剔出了计时边界，必须拉回同一端到端边界重算。

#### 把样本检查接到性能实验

仍用图 24.2 的两条样本。每轮重复这对样本 100 次，四卡共处理 800 个非填充 token。SFT 只计 400 个目标，文档式训练则计 600 个。设三个窗口用时分别为 20、16、22 秒。以下是手算练习，暂不考虑窗口间的统计波动。

| 窗口 | 秒数 | 内容 token/秒/卡 | SFT 目标/秒/卡 |
| --- | ---: | ---: | ---: |
| 原实现 A₁ | 20 | 10.00 | 5.00 |
| 候选 B | 16 | 12.50 | 6.25 |
| 回到原实现 A₂ | 22 | 9.09 | 4.55 |

同样的 100 次重复，基线平均用时 21 秒。节省的时间占 $5/21=23.81\%$，吞吐提升却是 $21/16-1=31.25\%$。两个百分比的分母不同。两次基线自己也差了 2 秒，应再跑几轮检查漂移。

若 B 的日志声称每卡每秒训练了 9.375 个目标，倒推 $9.375\times16\times4=600$。这正好是文档式训练的计数。先检查候选是否把用户前缀也计入了损失，或者日志误用了另一张掩码。只有分母和目标位置都核对过，才值得打开性能分析器寻找加速来源。

### 关键路径 Trace 与到达偏斜

<span id="fig-24-12"></span>

[![图 24.12　性能取证双案例：A 为 Domyn 1T MoE（TorchTitan 图 3，Rank 0 单步 trace 机制示意），将 Muon Newton-Schulz 从 Grace CPU 迁回 GPU，优化器步 41.7 s → 2.2 s，同阶段吞吐 441 → 597 tok/s/GPU（+35%）；B 为 MegaScale §6.3 跨 Rank 到达偏斜导致伪通信等待。](../figures/onb-perf-trace-evidence.svg)](../figures/onb-perf-trace-evidence.svg)

本书绘制 · SVG · [查看大图](../figures/onb-perf-trace-evidence.svg)

- **Domyn 1T MoE（JUPITER / TorchTitan 图 3）——从 Trace 挖出隐形瓶颈**：EUROPA 联盟在 JUPITER 集群（NVIDIA GH200）上用 PyTorch 与 TorchTitan 预训练约 1T 参数 MoE 模型时，[官方工程博客图 3](https://pytorch.org/blog/training-a-1t-parameter-moe-on-eu-public-infrastructure-with-pytorch-and-torchtitan/) 对比了 Rank 0 单步 trace（80 s 之后的优化器阶段）：
  - **优化前**：受 FSDP CPU offload 影响，Muon 优化器的 Newton-Schulz 正交化落在了 72 核 Grace CPU 上执行，光优化器一步耗时 **41.7 s**，反向结束后 Hopper GPU 整整空等 **~34 s**，该阶段吞吐只有 **441 tok/s/GPU**；
  - **单开关改动与整步收益**：保持参数 offload 不变，只把 Newton-Schulz 迁回 GPU 计算，优化器步从 **41.7 s 压到 2.2 s**，GPU 空等消失，同阶段稳态吞吐升至 **597 tok/s/GPU（+35%）**；后续叠加激活重算/offload、通信流与 FlexShard 等全套优化后，在 384–1,536 张 GH200 上将端到端吞吐从最初基线的 ~90 tok/s/GPU 推进到 **~1,300 tok/s/GPU**。用 trace 锁定谁占了关键路径，再用同窗口整步吞吐量变化幅度，两头都能对上账。
- **MegaScale §6.3——把“伪通信慢”追回单个慢节点**：在超万卡规模训练中，[MegaScale（arXiv:2402.15627 §6.3）](https://arxiv.org/html/2402.15627#S6.SS3) 指出，日志里常见 `AllReduce` / `AllGather` 耗时暴涨，但调优网络参数毫无起色。如[图 24.12B](#fig-24-12)，把同一通信组内所有 rank 的时间线对齐后，真正的根因往往是**跨 rank 到达偏斜（arrival skew）**——某一张卡因温度降频、局部显存降级、异常 GC 停顿或个别慢算子晚到同步点，迫使其他正常 rank 在集合通信入口干等。排查通信耗时前，先看各 rank 到达同步点的时刻分布，再判断是真网络拥塞还是单个慢节点拖累。

### 同条件性能取证单

交付性能结论时，在 A/B/A 交替测量下填齐以下六栏，确保任何人都能按同一口径复算：

| 取证栏目 | 记录内容 | 常见失真点 |
| --- | --- | --- |
| **配置与拓扑** | 模型 revision、`ms-swift` / `mcore-bridge` / `Megatron Core` commit、TP/SP/PP/VPP/CP/EP/DP、精度（BF16/FP8）、重算与 offload 开关 | 混报不同并行度或不同序列长度下的吞吐 |
| **稳态窗口与步数** | 剔除的预热步数、稳态起止步号、A/B/A 重复次数与波动区间（$t_{A_1}, t_B, t_{A_2}$） | 把含首次编译的冷启动步混进均值，或拿单次短跑波动当稳定收益 |
| **吞吐分子与分母** | 全局非 padding 内容 token 数（单次计数）、有效监督占比、统一屏障下的最大完整步时 | 把 TP/CP 副本见到的 token 重复相加，或把数据加载等待排除在计时外 |
| **显存峰值账本** | 同时记录 `max_allocated`、`max_reserved` 与设备侧总占用，注明峰值出现阶段（前向/反向/更新/保存） | 只看前向结束显存，漏掉首步优化器新建矩或保存 checkpoint 时的尖峰 |
| **Trace 关键路径** | 实际命中的内核（是否回退慢路径）、计算/通信/主机等待占比与各 rank 到达偏斜 | 看到通信耗时高就盲调 NCCL，没先核对慢节点到达时间 |
| **数值复核结果** | 引入新 kernel、低精度或重叠开关后，附回 Stage 1/2 及目标多机短步误差对照记录 | 只看变快了，没复核数值和掩码是否被顺手改坏 |

### 本章小结

接入新模型时，先确认同一份样本在各端预测的是同一批 token，再确认各 rank 拿到的是预期的权重分片。数值对齐要从手算参考逐级走到目标拓扑，并用同一下一批验证断点恢复。故障发生时，沿最近一次通过的配置重放，找到最先偏离的 rank、阶段或张量。前面这些检查都通过后，再用同条件的稳态窗口衡量性能收益，把样本、状态、日志和 trace 留在同一份验收记录里。

### 练习

1. 保持图 24.2 的八个输入不变，把 B 的结束标记从监督中去掉。分别列出未移位标签和已移位掩码要改的下标。改变 A 的末词还会影响 B 吗？

:::fold 核对思路
改 `labels[7]` 或 `loss_mask[6]`，按接口二选一。有效目标剩三个。只改 A 的末词时，段间隔离正确的 B 不应变化。若预测有变，检查注意力边界及跨段持久状态。
:::

2. 让第 6 层、通道 3 从 R5 迁到另一个流水线阶段，TP 和 DP 坐标保持不变。在本章 8 卡编号下，它应落到哪里？哪些检查应依然相同？

:::fold 核对思路
阶段从 1 变为 0，得到 R1。本地行仍是 1，本地层号要按新的层表查。保持全局层号、逻辑输入和权重不变时，该层的参考输出与全局参数梯度应在容差内相同。
:::

3. 在恢复脚本里只把优化器参数组的学习率减半，调度器状态保持不动。日志里的损失、梯度、学习率与参数增量中，哪一项最早暴露问题？

:::fold 核对思路
更新前读取参数组就能看到学习率不符。相同输入的损失和梯度仍一样。固定其他状态，AdamW 当次的梯度更新和解耦权重衰减都随学习率减半。只打印调度器缓存的上一次学习率可能漏掉这个差异。
:::
