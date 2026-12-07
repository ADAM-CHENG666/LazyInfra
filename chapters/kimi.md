# Kimi 案例 · MLA、KDA 与全局稀疏层

## 5.2.5 Kimi 的 MLA、KDA 与全局稀疏层

以 K2 和 Kimi Linear 为例，逐层标出投影、递推状态和全局注意力的依赖。

### Kimi：K2 与 Kimi Linear

K2 的公开骨干采用 MLA+MoE。适配时要核对 MLA 的潜在表示、单独的位置分量和 MoE 的专家组。Kimi Linear 的论文实测配置则是每 3 层 Kimi Delta Attention（KDA）接 1 层全局 MLA。总层数相同时，KDA 占比越高，为整个历史保存 KV 的层就越少。在 16 层、16 头、训练 FLOPs 预算相同的消融实验中，3:1、7:1、15:1 的验证困惑度分别为 5.65、5.70、5.82。 [Kimi Linear §4、§5.2](https://arxiv.org/html/2510.26692v1)

**KDA 怎样改写矩阵。** 沿用 GDN 的状态形状 $S\in\mathbb R^{d_v\times d_k}$。矩阵的每一列记录键空间一个方向能读出的值。KDA 用向量 $\boldsymbol\alpha$ 沿键通道分别衰减各列，使同一个头的不同列能以不同速度保留历史。再用衰减后的矩阵预测当前键能读出的值，把预测误差的一部分沿当前键写回，最后用查询读取更新后的矩阵。

$$
\bar S=S\operatorname{diag}(\boldsymbol\alpha),\qquad
S'=\bar S+\beta(v-\bar S k)k^\top,\qquad o=S'q.
$$

取 S=[2,4]、α=[1/2,1/4]、k=[1,0]、v=3、β=1/2。衰减后 S̄=[1,1]，用原键读出一，目标是三，写回一半误差后得到 S′=[2,1]。再用原键只读第一列，结果是二。若改用 q=[1,1]，两列都参与读取，结果是三。

:::flow KDA 的一次读改写
旧状态两列 [2,4] > 按列衰减为 [1,1] > 用键 [1,0] 预测值 1｜目标 3，误差 2 > 写入一半误差｜第一列变 2，第二列仍为 1 > 查询 [1,1] 得到 3
:::

**K3 与 K3.1 Pro 的层表。** K3 的公开配置列出 93 层。从 1 开始编号，第 4、8、…、92、93 层是全局层。末尾连续两层都承担全局检索，简单按 4 取模会把末层送进 KDA。K3.1 Pro 开放了权重，保留 69 个 KDA 槽，把 K3 的 24 个全局 Gated MLA 槽换成 Gated DSA。索引器有 32 个头，每头 128 维，主分支对每个查询最多选 2048 个位置。 [K3 层号配置](https://huggingface.co/moonshotai/Kimi-K3/blob/c7945ea0e737dcaddd22c68ddb7639b1407c081c/config.json) [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct) · [Kimi Linear](https://arxiv.org/abs/2510.26692) · [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) · [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [K3.1 Pro 层表配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json)

:::schedule 逐层读取 K3 与 K3.1 Pro 的解码状态（层号从 1 开始）
层号|89 90 91 92 93
K3|KDA KDA KDA Gated-MLA Gated-MLA
K3.1-Pro|KDA KDA KDA Gated-DSA Gated-DSA
:::

沿层表最后一列追踪一次解码。K3 的主注意力读取因果前缀，K3.1 Pro 先选位置，再读取入选历史。第 92 层和第 93 层各自持有权重与运行时状态。缓存预算需要为 69 层跟踪递推状态，为另外 24 层保留可供检索的历史。测量长上下文的单步开销时，分别记录索引器扫描量和入选历史读取量。

**缓存预算。** 先按层型确认实际保存的张量。作为普通 GQA 的对照，相同的 32 个 Q 头，若 KV 头数分别为 4 和 32，且缓存长度、头宽和 dtype 相同，前者的单层逻辑 KV 只有后者的 1/8。这里用的是每层 $2Tn_{\rm KV}d_h$ 个缓存元素：$T$ 为已缓存 token 数，$n_{\rm KV}$ 为 KV 头数。MLA 若保存压缩表示，要按潜在 KV 宽度以及实现额外保留的位置分量记账；KDA 则数递推矩阵与短卷积状态。混合模型逐层加总这些实际张量，再计分页与 TP 副本。[MLA 的缓存形状](deepseek.md#v2mla-低秩状态与投影吸收)

**检查写入与跨块梯度。** 将查询设为原键，使用单位键，写入强度分别取零和一。输出应分别等于衰减后的旧预测和目标值。换成非单位键后，修正的投影大小也会变化，参考计算应纳入键归一化和门函数。再用非方阵检查是否交换了键维和值维。

推理时，同一请求逐位置更新其状态。训练时，后续损失的梯度要沿着递推关系传回早期写入。用同一序列比较整段递推与两块递推，把第一块的末状态交给第二块。两条路径都仅用第二块相同的输出行算损失，再比较损失对第一块某次值投影输出的梯度。

在仅通过矩阵状态传递跨块信息的测试里，选一个参考梯度非零的输入。交接时若截断梯度，前向仍可一致，但该梯度会归零或缺失。若在两块之间设独立文档边界，则应切断跨文档梯度。推理也要分别重置 KDA 状态和全局注意力的 KV。训练时，在序列边界、变长打包、上下文并行（CP）重组和多块反向中检查两类状态。
