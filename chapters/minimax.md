# MiniMax 案例 · Lightning Attention 与 MSA

## 5.2.4 MiniMax 的 Lightning Attention 与 MSA

用同一条历史分别计算递推状态和可读的 KV，观察混合层型分别保存什么。

### MiniMax：Lightning Attention 与 MSA

**Lightning Attention 怎样积累历史。** MiniMax-01/M1 的混合架构使用 Lightning Attention，对因果历史做带衰减的累加。沿用 [GDN](qwen.md#qwen3-nextgated-deltanet-的状态与两-chunk-手算) 的记法，令状态为 $S_t\in\mathbb R^{d_v\times d_k}$，理想化的单头更新为 $S_t=\lambda S_{t-1}+v_tk_t^\top$、$o_t=S_tq_t$。从零状态读入两个 token，得到 $S_2=\lambda v_1 k_1^\top+v_2k_2^\top$。Qwen GDN 和 Kimi KDA 的 delta rule 还会计算旧状态在当前键上的预测误差，并据此改写状态。[MiniMax-01](https://arxiv.org/abs/2501.08313) · [MiniMax-M1](https://huggingface.co/MiniMaxAI/MiniMax-M1-80k)

这里的 $o_t$ 是递推核心的读取结果。MiniMax-Text-01 的公开实现按层号和头号预设衰减率，对读取结果还要做归一化、输入相关的输出门控和输出投影。对齐完整层时，先比较 $S_t$ 与核心读取结果，再比较这些后处理；下面的 $\lambda=1/2$ 只用于手算。[MiniMax-Text-01 的衰减与输出路径](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/372fb1d2051619593bfc3b7ef553745615bbbd5d/modeling_minimax_text_01.py)

取衰减系数为二分之一。第一次写入的键只激活第一维，对应值为四。第二次写入前，第一列衰减为二。第二个键只激活第二维，把值六写到第二列。此时用查询向量 [1,1] 读取，两列相加得到八。

:::flow Lightning Attention 手算两次写入
初始状态 [0,0] > 写键 [1,0] 与值 4｜状态 [4,0] > 衰减后写键 [0,1] 与值 6｜状态 [2,6] > 查询 [1,1]｜点积输出 8
:::

解码下一位置时，用当前键和值更新矩阵，再用当前查询读取。每个头保留的矩阵有 $d_vd_k$ 个元素。同一键方向反复写入时，对应列会叠加，多次写入的原始键值无法逐条取回。混合架构中的 softmax 层仍保有独立的 KV，可按位置读取历史。预算显存时应分别数两类层，合计递推缓存、短期工作区与全注意力的历史缓存。

训练时整条序列的输入已知，可以在块内一次算多个位置，并把累积到块末的状态交给下一块。用五个位置、块长为二的序列检查块化实现，把它切成二、二、一，与逐位置递推对齐。若最后一块补到两行，传出的状态仍应等于第五个有效位置更新后的状态。即使填充行的键值外积为零，多执行一次衰减也会改变状态。

同一行打包两个独立文档时，第二篇的首个位置必须从文档初态开始。只在全注意力层加文档掩码，第一篇的内容仍可能经由线性层的状态传给第二篇。替换第一篇内容，检查第二篇输出是否保持一致。

**M2 的缓存与专家配置。** M2 的公开配置有 48 个 Q 头、8 个 KV 头，头宽为 128，其中 64 维参与旋转。每 6 个 Q 头共享一组历史 KV。按 BF16 缓存计算，一条序列中，每个 token 在每个这样的注意力层增加 4096 B，K 和 V 各含 $8\times128$ 个 BF16 元素。专家路由另有 256 个专家，每个 token 选择 8 个。[MiniMax-M2 原始配置](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/2a6104622dd83ee7e424e7d218736021a56745bd/config.json) [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2)

**MSA 怎样选块。** M3 的 MiniMax Sparse Attention 按 GQA 组选择历史块。组内查询头共享一个 KV 头，也共享入选块。索引分支给因果可见的键逐 token 打分，并用每块内的最高分给块排序。主分支只在各组入选块的因果可见位置上计算精确 softmax。

先按 MSA 报告 §3.2 的强制当前块设置做手算。设序列有 0 到 3 号块，当前查询位于块 2，未来的块 3 被屏蔽。每组选两块，其中一席固定给块 2。另一席由各组分别选择，例如组 0 选块 0，组 1 选块 1。报告附录 C.2 的最终方案将强制项收窄到未满的当前块，复现具体检查点时还要核对完整块的选择规则。[MSA 报告 v2](https://arxiv.org/html/2606.13392v2)

沿用块 2 中的查询，设块 0、1、2 各有一个可见键，值为零、二、四。未来块 3 的值为八，仍保持屏蔽。设对每组查询，块 0、1、2 的三个可见位置在主分支中的分数都相等。按各组原有的选块计算，组 0 的输出为二，组 1 为三。如果让两组都在这三个位置上做 softmax，两个输出都会变成二。实现上可以合并搬运各组选中的块，但每组计算和归一化时仍要使用自己的掩码。

:::flow MSA 的层内数据路径
KV 按块组织｜查询在块 2，屏蔽未来块 3 > Index Branch 按 GQA 组打分｜本地块 2 固定占一席 > 组 0 取 {0,2} / 组 1 取 {1,2} > Main Branch 各组仅对入选块中的因果可见 token 做精确 softmax
:::

**检查块内可见性。** 入选块中还可能有填充位置或晚于查询的位置。固定候选集合，使本地块至少有两个有效 token。在查询、键和分数相同的条件下，只扰动块内最后一个 token 的值向量。块首查询输出应保持不变。若块尾查询对此位置的注意力权重非零，它的输出应沿扰动方向改变。

比较速度时，记录候选块数、实际读取字节、各组候选的重叠程度和索引分支耗时。固定 top-k 约束的是主分支每个查询读取的块数。短序列上，主分支可能只省少量计算，索引器仍要扫描完整的因果可见历史。缓存预算也要按历史长度计入供后续检索的 KV 和索引键。

M3.1-Flash 的发布说明将前三层从 full attention 换为 sparse，并给出 QAT 和 DSpark。做对齐或性能测量时，分别记录各类层、量化和 drafter 的配置。[MiniMax MSA 报告](https://arxiv.org/abs/2606.13392) · [M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
