# 常见算子计算量

1 次浮点乘加（FMA）计 2 FLOPs。一次前反向只合计同口径的 FLOPs，额外重算和优化器更新按实际执行另加。矩阵项列主项；比较、特殊函数、访存和通信单独标出。M、G、T FLOPs 分别为 10⁶、10⁹、10¹² 次浮点运算。反向列用 g 或 G 表示对应输出的上游梯度，dX 表示损失对 X 的梯度。广播输入的梯度须沿广播轴求和。公式中的 += 表示从零开始累加贡献。

## [矩阵与卷积](#matrix)

B 为批大小。GEMM 的输入为 [M,K] 和 [K,N]。卷积中 O 为每张输出特征图的空间位置数，J 为核的空间体积，Cᵢ、Cₒ 为输入、输出通道数，g 为组数。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [点积 · Dot](#op-dot "向量内积,inner product") | 长度 K 约 2K。逐项精确为 K 乘、K−1 加。 | **y=a·b，da=g b，db=g a（g 为标量）。** 对两个向量各求梯度，各 K 乘。 | 结果为标量。没有跨样本累加时，两条反向支路都是缩放。 |
| [矩阵向量乘 · GEMV](#op-gemv "matrix vector,矩阵乘向量") | [M,K] × [K] 约 2MK。 | **y=Ax，dx=Aᵀg，dA=g xᵀ。** d向量约 2MK，d矩阵外积 MK 乘。 | 单 token 解码时，权重读取可主导耗时；外积若累加进已有梯度，还要加法。 |
| [矩阵乘与线性层 · GEMM / Linear](#op-gemm "matmul,mm,全连接,矩阵乘法,dense,General Matrix Multiplication") | 2MNK。带偏置再加 MN。 | **Y=XW，dX=G Wᵀ，dW=XᵀG。含偏置时 dbⱼ=ΣᵢGᵢⱼ。** dX 和 dW 各 2MNK，共 4MNK。db 另需 N(M−1) 加。 | 冻结 W 可省 dW；传播到更早的可训练层仍需 dX。 |
| [LoRA 低秩适配](#op-lora "Low-Rank Adaptation,低秩适配器,LoRA") | 输入 [T,D]、输出宽 O、秩 r：低秩支路新增 2Tr(D+O)，另有缩放和加回主路。 | **Y=XW+sHB，H=XA。dB=sHᵀG，dH=sG Bᵀ，dA=XᵀdH，dX=G Wᵀ+dH Aᵀ。** A、B 和支路输入都求导时，低秩矩阵主项约 4Tr(D+O)。冻结基础权重且需要 dX 时，基础支路另有 2TDO。 | 基础支路前向仍需 2TDO。推理时若已合并权重，按单次普通线性层计。 |
| [批量矩阵乘 · BMM](#op-bmm "batched matmul,batch matrix multiply") | B 组同形状，2BMNK。 | **逐批 C=AB，dA=G Bᵀ，dB=AᵀG。对一般双输入收缩，每个前向乘积 AᵤBᵥ→C𝓌 向 dAᵤ 累加 G𝓌Bᵥ、向 dBᵥ 累加 G𝓌Aᵤ，按原下标汇总。** 两个输入的梯度合计 4BMNK。 | 批维广播共享的输入还需跨批归约；可能融入梯度 GEMM。 |
| [张量收缩 · Einsum](#op-einsum "爱因斯坦求和,tensordot,张量积") | 两张量单次求积求和：输出元素数 U × 收缩长度 K × 2。 | **逐批 C=AB，dA=G Bᵀ，dB=AᵀG。对一般双输入收缩，每个前向乘积 AᵤBᵥ→C𝓌 向 dAᵤ 累加 G𝓌Bᵥ、向 dBᵥ 累加 G𝓌Aᵤ，按原下标汇总。** 无广播时两个梯度收缩各约 2UK。 | 如 bij,bjk→bik。多输入先确定收缩顺序，再逐步相加；纯置换见访存类。 |
| [普通与分组卷积 · Conv1d/2d/3d](#op-conv "convolution,卷积,grouped convolution,Conv2d") | 直接卷积 F = 2BOCₒ(Cᵢ/g)J。 | **沿前向合法连接累加。每个 yₒ += xᵢwⱼ 对应 dxᵢ += gₒwⱼ、dwⱼ += gₒxᵢ。偏置按输出通道累加 gₒ。组内枚举输入通道，空间坐标由步幅、膨胀与填充确定。** dX、dW 合计约 2F，db 另算。 | O 用实际输出尺寸，1D、2D、3D 的 J 分别为核长、面积、体积。按完整核槽计，边界跳零和变换算法会改变执行量。 |
| [深度卷积与逐点卷积](#op-depthwise "Depthwise Conv,Pointwise Conv,depthwise separable convolution,深度可分离卷积") | 深度卷积 g=Cᵢ：2BOCₒJ。1×1 无分组：2BOCᵢCₒ。 | **沿前向合法连接累加。每个 yₒ += xᵢwⱼ 对应 dxᵢ += gₒwⱼ、dwⱼ += gₒxᵢ。偏置按输出通道累加 gₒ。深度卷积仅遍历所属通道。两级串联先回传逐点卷积，再把中间梯度送入深度卷积。** 分别约为各自前向的两倍。 | 深度可分离卷积把两级成本相加，逐点卷积的输入通道取上一级实际输出通道。 |
| [转置卷积 · ConvTranspose](#op-convtranspose "transposed convolution,反卷积,ConvTranspose2d") | 用输入位置数 U 计：直接分发的主项约 2BUCᵢ(Cₒ/g)J。J 为核体积。 | **沿前向合法连接累加。每个 yₒ += xᵢwⱼ 对应 dxᵢ += gₒwⱼ、dwⱼ += gₒxᵢ。偏置按输出通道累加 gₒ。从输入位置枚举核偏移，目标为 stride·位置−padding+dilation·偏移，越界跳过。** 完整 dX、dW 合计约两倍前向；边界裁剪、跳零与算法选择会改变实际执行量。 | 每个输入位置向多个输出位置贡献。若用输出面积套普通卷积公式，步幅大时容易高估。 |
| [均值池化 / 最大池化](#op-pool "AvgPool,MaxPool,pooling") | 共 U 个输出、每窗 J 项。均值池化每窗 J−1 加及 1 缩放；最大池化每窗 J−1 比较。 | **每个输出窗口 o，平均池化对每个有效 i 累加 dxᵢ += gₒ / divisorₒ；最大池化只向保存的 argmax[o] 累加 gₒ。** 均值梯度均分到窗口；最大池化按保存的赢家索引写回。重叠窗需累加。 | 均值除数随边界及 count_include_pad 配置而变。比较和索引另计。 |

**算例** Linear 将 2,048 个 4,096 维 token 投影到 11,008 维。前向 2 × 2,048 × 4,096 × 11,008 ≈ 184.68 GFLOPs，计算输入和权重梯度再用约 369.37 GFLOPs。

[NVIDIA 矩阵乘计数](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html) · [PyTorch 卷积形状](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)

## [注意力与位置](#attention)

B 为批大小，T 为全批 token 数，D 为隐藏宽度，h 为查询头数，v 为 KV 头数，d 为每头宽度（默认 Q/K/V 相等）。P 为全批有效查询–键位置对数，不含头。注意力主矩阵乘记为 A(P) = 4hdP。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [Q / K / V 投影与输出投影](#op-qkv "QKV projection,output projection,QKV投影,Q投影,K投影,V投影,O投影") | 自注意力 QKV 共 2TDd(h+2v)，输出投影另 2T(hd)D。 | **每个投影 Y=XW：dW=XᵀG，dX=G Wᵀ。自注意力的 Q/K/V 三个投影共享 X，将三份 dX 相加。** 每个线性投影的 dX、dW 合计约为其前向的 2 倍。 | MHA 取 v=h，GQA 取 1<v<h，MQA 取 v=1。交叉注意力的 Q 和 K/V 应代入各自 token 数。 |
| [注意力打分 · QKᵀ](#op-qk "QK,QK transpose,attention scores") | 每个位置对每头做一次长度 d 的点积，共 2hdP。 | **Z=QKᵀ，dQ=G K，dK=GᵀQ。如前向乘 α，两份梯度均乘 α。** dQ 和 dK 各 2hdP，共 4hdP。 | 温度缩放、掩码、Softmax 单列。共享 KV 头需汇总对应查询头的梯度。 |
| [注意力加权求和 · PV](#op-pv "AV,attention value,概率乘V") | 每头将各位置权重乘到值向量，约 2hdP。 | **O=WV，W 为概率，dW=G Vᵀ，dV=WᵀG。** d概率与 dV 各 2hdP，共 4hdP。 | 若值头宽 dᵥ 与键头宽 dₖ 不同，QKᵀ 用 dₖ，PV 用 dᵥ。 |
| [全注意力 / 交叉注意力](#op-sdpa "SDPA,Scaled Dot Product Attention,MHA,GQA,MQA,multi-head attention") | A(P)；无掩码时 P = B $S_q$ $S_k$。 | **W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。** 已存概率时主矩阵乘 2A(P)，另加 Softmax、缩放等逐对运算。 | MHA/GQA/MQA 在相同查询头数下，主矩阵乘都按 h 个头计。KV 缓存和投影按 v 计。 |
| [因果 / 滑窗 / 变长注意力](#op-causal "causal attention,sliding window attention,packed attention,因果掩码,滑动窗口") | A(P)。长度 S 的因果序列 P=S(S+1)/2；窗宽 W 时 P=Σₜ min(t,W)，t 从 1 起。 | **W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。** 主矩阵乘约 2A(P)；重算另计。 | 多条样本分别求 P 再相加。先算完整方阵再加掩码的实现会执行更多 FLOPs。 |
| [KV 缓存单步解码](#op-decode "KV cache,decode attention,自回归解码") | 每批样本各生成 1 个 token，键长 L 含当前 token，A(BL)=4BhdL。 | 纯推理不运行反向。 | 这是单层、单步的注意力核心。新 token 的投影另计，缓存读写看字节量。 |
| [FlashAttention / 在线 Softmax](#op-flash "Flash Attention,FlashAttention2,FA2,Online Softmax") | 主矩阵乘 A(P)，在线维护行最大值、指数和与分块输出。 | **用完整行的 LSE 重建 Wᵢⱼ=exp(scoreᵢⱼ−LSEᵢ)。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。** 典型保存行统计量的实现为 2A(P) + 2hdP，额外一项是重算 QKᵀ；另有指数和规约。 | 通过分块减少显存流量。因果边界 tile 的实际执行量可能高于理想有效位置对数。 |
| [旋转位置编码 · RoPE](#op-rope "Rotary Position Embedding,旋转位置嵌入") | 每对通道 4 乘 + 2 加减。若 Q、K 共旋转 Eᵣ 个标量，合计 3Eᵣ。 | **令 c=cos θ、s=sin θ。每对通道写 dx₀=cg₀+sg₁，dx₁=−sg₀+cg₁。** 固定角度时逆旋转，上游梯度同为 3Eᵣ。 | cos/sin 已预计算。部分 RoPE 只计旋转通道；V 不参与。 |

**算例** 因果自注意力取 B = 1、S = 2,048、h = 32、d = 128。P = 2,098,176，前向 QKᵀ 与 PV 共约 34.38 GFLOPs；完整方阵为 68.72 GFLOPs。两者都不含投影和 Softmax。

[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)

## [稀疏与新架构](#sparse)

P 为主注意力实际读取的查询–键对数；I 为索引器评分的查询–候选对数，均跨全批求和、不含头。A(P)=4hdP；索引点积 J(I)=2hᵢdᵢI。h、d 和 hᵢ、dᵢ 分别为主头与索引头的数目及宽度。以下分开计主核和辅助工作。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [多头潜在注意力 · MLA](#op-mla "Multi-head Latent Attention,潜变量") | 按实际实现用 2hP(dₖ+dᵥ)。解码吸收投影后，键点积宽为 c+r，值累加宽为 c，核心为 2hP(2c+r)。 | **展开头后使用注意力梯度。共享潜变量 C 投影为 K=CWₖ、V=CWᵥ 时，dC=dK Wₖᵀ+dV Wᵥᵀ，dWₖ=CᵀdK、dWᵥ=CᵀdV。多头贡献累加；位置分支单独逆旋转。** 对固定实现，主点积与加权求和的两侧梯度约为前向主项两倍。 | c 为 KV 潜变量宽，r 为解耦位置宽。降维、升维、输出变换和 RoPE 另计。训练常用展开的头宽。 |
| [逐 token 稀疏注意力 · DSA](#op-dsa "DeepSeek Sparse Attention,Lightning Indexer,闪电索引器") | J(I)+A(P)。每行可见 L 个位置时贡献 I=L、P=min(k,L)。 | **固定该行选中的键。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。按原 token 索引累加 dK、dV。** 固定所选位置，主矩阵乘约 2A(P)。若训练索引打分，还需索引梯度和蒸馏损失。 | 索引头加权、ReLU、top-k 另计。离散索引本身没有常规梯度。 |
| [压缩稀疏注意力 · CSA](#op-csa "Compressed Sparse Attention,压缩注意力") | 每行 I=⌊L/r⌋，P=min(k,I)+min(W,L)，跨行求和后代入 J(I)+A(P)。 | **固定该行选中的键。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。窗口梯度回原 token，摘要梯度回选中摘要，再反传压缩器。** 固定索引，主矩阵乘约 2A(P)；压缩器与索引器按实际训练图计。 | r 为压缩步长，W 为本地窗宽。压缩投影与池化另计。选中项直接读摘要。 |
| [重压缩注意力 · HCA](#op-hca "Heavily Compressed Attention,高压缩注意力") | 每行 P=⌊L/r⌋+min(W,L)。全取摘要与滑窗，主计算 A(P)。 | **固定该行选中的键。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。索引覆盖可见摘要与局部窗口，两路分别写回。** 主矩阵乘约 2A(P)，另有压缩器反向。 | 无 top-k 索引扫描。L 增长时摘要数随之增长。 |
| [微块稀疏注意力 · QSA](#op-qsa "Qwen Sparse Attention,千问稀疏注意力") | 每行 I=⌊L/r⌋，P=r min(I,kᵦ)+(L mod r)。合计 J(I)+A(P)。 | **固定该行选中的键。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。把选中微块展开成 token 索引，重复读取同一键的贡献相加。** 主矩阵乘约 2A(P)，训练索引器另计索引点积反向与块级蒸馏。 | r 为块长，kᵦ 为完整块预算。主核展开读原始 token；未满尾块也参加。 |
| [跨层索引复用 · CSA2](#op-csa2 "Compressed Sparse Attention 2,分层稀疏索引") | 每个参与层分别算 A(P)。Full 层建池，Reindex 只评候选池，Reuse 的新索引打分为 0。 | **固定该行选中的键。W 为注意力概率，G=dO，无 dropout。有效位置上 Uᵢⱼ=Wᵢⱼ(Gᵢ·Vⱼ−Gᵢ·Oᵢ)，其余取零。dQ=αUK，dK=αUᵀQ，dV=WᵀG，α 为打分缩放。每层使用自己的概率与上游梯度，共享 KV 的使用层对同一存储求和。** 各层都计算自己的主注意力梯度；共享 KV 的梯度跨使用层累加。 | J 只按实际打分的层和候选数相加。索引复用不省主注意力。 |
| [门控 DeltaNet / 线性注意力](#op-gdn "Gated DeltaNet,GDN,Linear Attention,线性注意力") | 固定 dₖ×dᵥ 状态，逐 token 递推主项 Θ(Thdₖdᵥ)。外积写入与矩阵读出各需遍历状态。 | **按时序倒推。令 A=αS前，r=v−Aᵀk，S=A+βkrᵀ，o=Sᵀq。G=dS后续+q·doᵀ，dq=S·do，dr=βGᵀk。dv=dr，dk=βGr−A dr，dβ=kᵀGr，dA=G−k drᵀ，dα=Σ(dA⊙S前)，dS前=α dA。** 逐步递推求导仍为 Θ(Thdₖdᵥ)。保存状态与分块重算影响执行量。 | T 为全批 token 数。门控、状态校正、块内乘法依具体变体另计，不套用序列平方项。 |
| [多流残差 · mHC](#op-mhc "Manifold-Constrained Hyper-Connections,流形约束超连接") | n 条宽 D 的流：每 token 稠密残差混合约 2n²D，读出与写回另为 Θ(nD)。 | **仅就本行混合与读写部分，u=aᵀX，f=F(u)，Y=RX+b f。G=dY，dR=GXᵀ，db=G fᵀ，df=bᵀG。子层回传 du 后，da=X duᵀ，dX=RᵀG+a du；另加门生成器由 da、db、dR 回传的梯度。** 对混合矩阵和输入流均求导，矩阵项约 4n²D/token。 | 另计门生成投影及 Sinkhorn 归一化，后者 Iₛ 轮为 Θ(Iₛn²)/token；子层 F 只执行一次。 |

**算例** 一次 QSA 查询可见 8,195 个 token，块长 4、块预算 512。索引器评 2,048 个块，主注意力实际读 4 × 512 + 3 = 2,051 个原始位置。把这两个数分别代入 J 和 A。

[DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [Qwen3.8-Next](https://arxiv.org/abs/2608.30320) · [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

## [前馈与专家](#ffn)

T 为全批有效 token 数，D 为隐藏宽度，F 为前馈中间宽度，E 为路由专家数，k 为每 token 选中的专家数，Tₑ 为专家 e 实际处理的 token 数。下列矩阵主项不含偏置与激活。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [两层前馈 · MLP / FFN](#op-mlp "Multilayer Perceptron,Feed Forward Network,前馈网络") | D→F→D 两次投影共 4TDF。 | **A=XW₁，H=φ(A)，Y=HW₂。dW₂=HᵀG，dA=(G W₂ᵀ)⊙φ′(A)，dW₁=XᵀdA，dX=dA W₁ᵀ。** 两个权重和两个投影输入均需梯度时共 8TDF。 | 隐藏激活按 TF 个元素另计。 |
| [门控前馈 · SwiGLU / GeGLU](#op-swiglu "SwiGLU MLP,Gated MLP,门控前馈网络") | gate、up、down 三次投影，共 6TDF；门激活和逐元素乘另计。 | **A=XWₐ，B=XWᵦ，H=f(A)⊙B，Y=HWₒ。dWₒ=HᵀG，U=G Wₒᵀ，dA=U⊙B⊙f′(A)，dB=U⊙f(A)，dX=dA Wₐᵀ+dB Wᵦᵀ，各输入投影 dW=Xᵀd分支。SiLU 与 GELU 导数见逐元素类。** 三次投影反向合计 12TDF；另有门函数反向。 | 比较不同模型时使用各自真实的 F。只有门控子算子的计数见激活类。 |
| [Decoder 层合计](#op-decoder "Transformer block,Transformer层,解码器层") | 标准 MHA、D=hd，四次注意力投影合计 8TD²。加 SwiGLU 的 6TDF 和注意力核心 A(P)=4hdP。 | **按前向的逆序组合 FFN、归一化、输出投影、注意力和 QKV 投影。在每次残差相加 y=x+F(x) 处，dx=g+支路 F 的输入梯度。** 三项的主矩阵乘在双侧求导时约为前向两倍；FlashAttention 重算和其他逐元素算子另计。 | 按层汇总时用这一行，或分别累加 QKV/O、门控前馈、注意力三项。P 是全批有效位置对数，h 为查询头数，d 为每头宽度。 |
| [MoE 路由投影](#op-router "router logits,expert router,路由器") | D→E 的路由线性层为 2TDE。 | **Y=XW，dX=G Wᵀ，dW=XᵀG。** 全量可训练且传播输入梯度时约 4TDE。 | Softmax 或 Sigmoid、专家选择、负载均衡损失另计。 |
| [专家前馈 / Grouped GEMM](#op-expert "Mixture of Experts,MoE,分组矩阵乘,专家计算") | 一般分组矩阵乘 Σₑ 2MₑNₑKₑ。等宽 SwiGLU 专家为 6DF Σₑ Tₑ。 | **每个专家 e 的一层 Yₑ=XₑWₑ 独立计算 dXₑ=GₑWₑᵀ、dWₑ=XₑᵀGₑ。按源 token 汇总分支输入梯度。** 两侧求导的主项约两倍前向。 | 无丢弃、填充时 ΣₑTₑ=Tk。共享专家按实际 token 数另加；执行 FLOPs 按填充后的行数。 |
| [专家合并加权](#op-combine "MoE combine,unpermute,专家加权求和") | 每个输出通道 k 乘、k−1 加，共 TD(2k−1)。 | **固定 token，y=Σₑaₑhₑ，每个已选专家 dhₑ=aₑg，daₑ=Σ通道(g⊙hₑ)。** 专家输出梯度 kTD 乘；门权重梯度 Tk 次长度 D 的点积，约 2TkD。 | 只计合并本身，dispatch、网络传输及路由 softmax 另计。 |
| [词表投影 · LM Head](#op-head "output logits,unembedding,语言模型头") | 词表大小 V，投影 [T,D]×[D,V] 为 2TDV。 | **Y=XW，dX=G Wᵀ，dW=XᵀG。** d隐状态、d词表权重合计 4TDV。 | 权重与 Embedding 绑定仍要做这次投影。只输出末位置 logits 时，T 用实际投影行数。 |

**算例** T=1,024、D=2,048、F=4,096 的 SwiGLU 有三次投影。每次约 17.18 GFLOPs，合计约 51.54 GFLOPs，再加门激活和逐元素乘。

## [逐元素与激活](#element)

N 为输出元素数。下面逐元素计数默认形状相同、两侧均求导，保存了常用前向中间值。比较、指数、tanh、除法和随机数单独列出，便于判断执行单元与访存瓶颈。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [残差加 / 减 / BiasAdd](#op-add "residual add,vector add,bias add,加法,减法,偏置") | N 次加或减。 | **y=a±b，da=g，db=±g。BiasAdd 的 db 跨所有共享位置求和。** 相加时上游梯度直接分发；相减的一支还需取负。广播或多分支汇合时另有归约、累加。 | 如偏置形状为 [D]，T 行的 db 需要 (T−1)D 加。 |
| [逐元素乘 / 缩放](#op-mul "multiply,elementwise mul,scale,Hadamard") | N 乘。 | **y=a⊙b，da=g⊙b，db=g⊙a。** 两个可训练输入各 N 乘；常数缩放只需一支。 | 广播梯度要收回到原形状。 |
| [逐元素除](#op-div "divide,division,倒数") | N 除。 | 若保存 y=a/b，可先算 da=g/b，再算 db=−da·y。每元素 1 除、1 乘并取负。 | 另一种实现可重算倒数。不同硬件上的除法吞吐差别很大。 |
| [Exp / Log / Sqrt](#op-explog "exponential,logarithm,square root,指数,对数,平方根") | 每个元素做一次 exp、log 或 sqrt，共 N 次对应函数。 | exp 用 g·y；log 用 g/x；sqrt 用 g/(2y)。 | y 是对应前向输出。特殊函数次数单列。 |
| [ReLU / Leaky ReLU](#op-relu "Rectified Linear Unit,线性整流") | ReLU 每元素 1 比较或 max；Leaky ReLU 还需负支斜率缩放。 | **ReLU 取 dx=(x>0 ? g : 0)。Leaky ReLU 的负支为 dx=αg，零点按前向算子约定选支。** 用保存的符号选择 g 或 0；负斜率分支再缩放。 | 若框架用 select 或谓词实现，指令数与逻辑比较数并不相同。 |
| [Sigmoid / Tanh](#op-sigmoid "logistic,双曲正切") | Sigmoid 每元素约 1 exp、1 加、1 倒数及取负；tanh 每元素 1 次 tanh。 | 已存 y：Sigmoid 用 g·y·(1−y)，tanh 用 g·(1−y²)，均约 3N 个普通运算。 | 直接函数与近似实现可能采用不同指令。 |
| [GELU](#op-gelu "Gaussian Error Linear Unit,高斯误差线性单元") | 精确式 x·[1+erf(x/√2)]/2：每元素 1 erf 加常数次算术。 | **精确 GELU：dx=g[Φ(x)+xφ(x)]。tanh 近似令 c=√(2/π)，k=0.044715，t=tanh(c(x+kx³))，dx=g[(1+t)+x(1−t²)c(1+3kx²)]/2。** 导数为 Φ(x)+xφ(x)，每元素常数次算术，是否重算 erf、exp 取决于保存量。 | tanh 近似涉及 x³ 和 tanh，计算路径不同。Φ、φ 为标准正态分布函数与密度。 |
| [SiLU / Swish 与门控乘](#op-silu "SiLU,SwiGLU Gate,Swish,GLU,Sigmoid Linear Unit") | SiLU(x)=xσ(x)，在 Sigmoid 上再加 N 乘。SiLU(x)·z 再加 N 乘。 | **令 s=σ(x)，u=xs。若 y=u，dx=g·s[1+x(1−s)]；若 y=u z，dx=g z·s[1+x(1−s)]，dz=g u。** 保存 s=σ(x) 时，SiLU 对 x 的局部导数为 s+x·s·(1−s)。门控乘还要向两支传播。 | 此行只计逐元素激活；完整 SwiGLU 的三次投影在前馈类。 |
| [Dropout](#op-dropout "随机失活,dropout mask") | 训练每元素一次随机判定，保留值按 1/(1−p) 缩放，最多 N 乘。 | **保留位 m∈{0,1}，丢弃概率 p<1。训练 dx=g·m/(1−p)，推理 dx=g。** 复用或重建掩码后做同样的选择与缩放。 | 标准推理模式为恒等映射；生成随机数及掩码读写另计。 |

**算例** BF16 残差相加有 1,048,576 个输出，前向只有 1.05 MFLOPs。若独立执行且每个输入都读一次并写一次输出，逻辑流量为 6 MiB，算术强度约 1/6 FLOP/字节。

## [归一化与规约](#reduce)

张量有 R 行、每行 C 个元素，N=RC。均值按求和后乘以预计算的 1/C 计。归一化反向默认保存归一化值与逆标准差，固定分母范围，使用总体方差。

| 算子 | 前向 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [求和 / 均值](#op-sum "sum,mean,reduce,归约") | 沿行求和 R(C−1) 加；求均值再加 R 次缩放。 | **一行 C 项共享上游 g。Sum：dxⱼ=g；Mean：dxⱼ=g/C。** Sum 广播梯度；Mean 还要乘 1/C，可逐行先缩放再广播。 | 广播可返回视图，物化输出需写 N 个元素。 |
| [最大 / 最小值与索引](#op-max "amax,amin,max,min,argmax,argmin") | R(C−1) 次比较。 | **单赢家：dxⱼ=g·1[j=arg]。若前向约定均分并列极值，则给每个并列项 g/并列数。** 返回值的梯度按选中项分发；仅返回整数索引时无值梯度。 | 并列最大值可能选首个或均分梯度，依算子语义。 |
| [前缀和 · Scan](#op-scan "cumsum,prefix sum,前缀扫描") | 串行每行 C−1 加；工作量高效的并行扫描 Θ(N) 加、深度 Θ(log C)。 | **包含当前位置的加法扫描：dxᵢ=Σⱼ≥ᵢ gⱼ。排除当前位置时改为 j>i。** 反向为反序前缀和，同阶。 | 并行深度与总加法次数是两种量。 |
| [稳定 Softmax](#op-softmax "softmax,归一化指数") | 每行 C−1 比较，C 减、C exp、C−1 加，再做 C 除，或 1 倒数+C 乘。 | 已存概率 y、上游梯度为 dy 时，dx = y ⊙ (dy − sum(dy ⊙ y))。按行求和，每行 4C−1 个普通运算。 | 行长很短和超长时可能选不同内核；公式按有效元素计。 |
| [LogSoftmax / LogSumExp](#op-logsoftmax "log softmax,logsumexp,LSE") | 稳定 LSE 每行 C−1 比较、C 减、C exp、C−1 加、1 log、1 加。LogSoftmax 再作 C 减。 | LSE 用 g·softmax(x)；LogSoftmax 用 g−exp(y)·sum(g)，每行 Θ(C)。 | 已保存概率可免重算 exp。输出一个行统计量和输出整行的流量不同。 |
| [LayerNorm](#op-ln "Layer Normalization,LN,层归一化") | 显式两遍中心化：约 7N+R 次普通算术，另 R 次 rsqrt，含 γ、β 仿射。 | **每行 x̂ 为前向归一化值、r 为逆分母，mean 沿特征。参数梯度 dγⱼ=Σᵢgᵢⱼx̂ᵢⱼ，有 β 时 dβⱼ=Σᵢgᵢⱼ。** 令 u=gγ。dx=r·[u−mean(u)−x̂ mean(ux̂)]，约 8N；再求 dγ、dβ 约 3N。 | r 为逆标准差，x̂ 为归一化值。Welford、融合或重算会改变常数。 |
| [RMSNorm](#op-rms "Root Mean Square Layer Normalization,RMS Normalization,均方根归一化") | 统计平方均值、乘逆均方根和 γ，约 4N+R 次普通算术，另 R 次 rsqrt。 | **每行 x̂ 为前向归一化值、r 为逆分母，mean 沿特征。参数梯度 dγⱼ=Σᵢgᵢⱼx̂ᵢⱼ，有 β 时 dβⱼ=Σᵢgᵢⱼ。** dx=r·[u−x̂ mean(ux̂)]，u=gγ，约 6N；dγ 另约 2N。 | 标准 RMSNorm 不减均值。若定义含偏置，另加前向加法和 db 归约。 |
| [BatchNorm / GroupNorm](#op-batchnorm "batch normalization,group normalization,BN,GN,批归一化,组归一化") | 训练为 Θ(N)；每个通道或样本内分组分别求均值、方差并执行仿射。 | **z 为归一化值、r 为逆标准差、u=g⊙γ。使用当前批/组统计量时 dx=r[u−mean(u)−z·mean(uz)]，mean 沿前向统计域；dγ=Σ(gz)、dβ=Σg 按参数的广播轴累加。固定推理统计量时 dx=r·u。** 每个统计组做两类归约再逐元素修正，共 Θ(N)，另计仿射参数梯度。 | BatchNorm 推理用已存统计量，可化为 ax+b；训练还有运行统计量更新。GroupNorm 推理仍需样本内统计。 |
| [Top-k / 排序](#op-topk "topk,top-k,sort,radix sort,选择,排序") | CPU 堆式选择示例为每行 O(C log(k+1)) 次比较；完整比较排序 O(C log C)。 | **输出数值 yₖ=x[idxₖ]。先清零 dx，再按行执行 dx[idxₖ] += gₖ。** 若返回选中数值，按位置 scatter 梯度；整数索引无梯度。 | GPU 的 radix、分桶、选择网络有不同的位操作与读写趟数，不能固定换算为 FP FLOPs。 |

**算例** 一行 4,096 项的稳定 Softmax 需要 4,095 次最大值比较、4,096 次减、4,096 次 exp、4,095 次加，再做归一化。若已保存概率，反向约 16,383 次普通浮点运算。

## [损失与更新](#training)

T 为样本或 token 数，V 为类别数，N 为参与更新的标量参数或损失元素数。优化器在梯度产生后执行一次更新，按实际更新的参数数量计。

| 算子 | 前向 / 更新 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [交叉熵 / 词表并行交叉熵](#op-ce "Cross Entropy,CE,vocabulary parallel loss,交叉熵损失") | 整数标签时每行 1 次稳定 LogSumExp，取目标 logit 并相减。合计 Θ(TV)。 | 未加平滑的单行梯度 (p−onehot(y)) 乘上游标量，共 Θ(TV)；未存 p 时要重建。 | 已输入对数概率的 NLLLoss 只需按标签读取。词表并行各卡只处理本地词表，行最大、和与目标值需通信。 |
| [均方误差 · MSE](#op-mse "Mean Squared Error,L2 loss,均方差") | N 减、N 乘、N−1 加和 1 次除以 N。 | 预测梯度为 (2/N)(ŷ−y) 乘上游梯度，Θ(N)。 | 如求和不求均值，可去掉最终除法。 |
| [二元交叉熵 · BCEWithLogits](#op-bce "binary cross entropy,BCE,二分类损失") | 每元素稳定式 max(x,0)−xy+log1p(exp(−abs(x)))，含 1 exp、1 log1p 及常数次算术。 | 对 logit 的梯度为 σ(x)−y，再乘上游系数，Θ(N)。 | 默认无类别权重。正类权重和 mean 归约会改变缩放。 |
| [KL 散度 / 蒸馏](#op-kl "Kullback Leibler divergence,KLDiv,知识蒸馏") | 已给概率 p 和 log q，Σ p(log p−log q) 的工作量 Θ(TV)；log p 是否预存另计。 | **固定归一化教师分布 p，q=softmax(z)，行损失的上游标量为 g。对 log q 输入写 −gp；对学生 logits 写 dz=g(q−p)。若用 q=softmax(z/T)，再除以 T；外乘的损失系数另计。** 固定教师 p 时对 log q 的梯度为 −p；以学生 logits 为输入还要过 LogSoftmax。 | 以类别为归约维，零概率项按约定处理；稀疏蒸馏按实际候选数计。 |
| [SGD / Momentum](#op-sgd "Stochastic Gradient Descent,动量,随机梯度下降") | 更新 w←w−ηg，每参数 1 乘 1 减，即 2N。经典动量 v←μv+g 再多 2N。 | 使用已求出的 g，更新自身没有常规训练反向。 | 口径不含权重衰减、Nesterov、混合精度主权重转换。 |
| [Adam / AdamW](#op-adam "AdamW optimizer,Adaptive Moment Estimation") | 一个常见重排：每参数一阶矩 3 次普通算术，二阶矩 4 次；衰减和更新再 5 次，另 1 sqrt。约 12N 普通运算 + N 次 sqrt。 | 常规训练只执行更新一次。 | 假设步级偏差校正已折入标量，更新形如 c₀w−c₁m/(√v+ε′)，除法已计入。不同融合写法、AMSGrad 会改变常数。 |
| [梯度范数 / 裁剪](#op-clip "gradient clipping,grad norm,clip_grad_norm") | L2 总范数：N 次平方、N−1 加、1 sqrt。实际缩放所有梯度再 N 乘。 | 作用在已求梯度上，常规优化步骤没有二次反传。 | 分片时只规约一次全局平方和。复制的数据不要多算。 |

**算例** T=512、V=32,000 时，稠密交叉熵需处理 16,384,000 个 logits。即使每行只存一个整数标签，分母仍归约全词表；融合实现可节约中间读写。

## [索引、搬运与通信](#data)

E 为张量元素数，b 为每元素字节数；S 为完整逻辑张量字节数，p 为通信组大小，a=(p−1)/p。字节量是实现无额外拷贝时的逻辑量，网络例子按每卡发送计，接收单列。

| 算子 | 前向 / 传输 | 反向 | 计数边界 |
| --- | --- | --- | --- |
| [Embedding 查表](#op-embed "embedding lookup,词嵌入,word embedding,嵌入查表") | T 个索引、宽 D，读取并输出 TD 个标量。纯查表约 0 FLOPs。 | **dW[idₜ,c] += Gₜ꜀，按重复索引累加。** scatter-add 到命中的权重行，至多约 TD 次加法，另有索引处理。 | 同一 token 多次命中同一行会累加。优化器若稠密更新词表，更新成本另计。 |
| [Gather / ScatterAdd](#op-gather "index_select,index_add,gather,scatter,重排") | Gather 主要为索引读取与 E 元素搬运；ScatterAdd 对 E 次更新约 E 加。 | **yⱼ=x[idxⱼ] 回传 dx[idxⱼ] += gⱼ。若 y=base.scatter_add(idx,src)，则 dbase=g、dsrcⱼ=g[idxⱼ]。** Gather 的反向为 scatter-add。纯加法 scatter 对源值的反向为 gather。 | 碰撞、原子竞争和合并访存决定耗时；带覆盖的 scatter 另有语义。 |
| [View / Reshape / Transpose](#op-view "permute,contiguous,clone,转置,维度变换") | 改元数据的视图约 0 FLOPs、无张量复制；物化连续副本仍约 0 FLOPs，但读 Eb、写 Eb。 | **reshape 回传 dx=reshape(g,shape(x))；置换维度回传 dx=permute(g,逆置换)。** 逆变换或视图回传；是否需要复制由布局和后继内核决定。 | 非连续张量的 reshape 可能拷贝。 |
| [Concat / Split / Slice](#op-concat "cat,split,slice,拼接,切分") | 常规拼接共读、写各 Eb；切分和步幅切片常可返回视图，约 0 FLOPs。 | **拼接第 k 段偏移 oₖ，dxₖ=G[oₖ:oₖ+lenₖ]（沿拼接轴）。split 回传拼接各段梯度；slice 向对应输入索引回填梯度，其他位置为零。** 拼接反向切片；切片反向可能要分配完整梯度、补零或累加。 | 高级索引可能触发物化；跨卡重排需另计网络。 |
| [Cast / FP8 量化](#op-cast "dtype cast,quantization,amax,反量化,类型转换") | 普通 cast 为 E 次类型转换。带 scale 的量化还需逐元素缩放、舍入/饱和；动态尺度还需 abs-max 归约。 | **实浮点类型转换回传 dx=cast(g,input_dtype)。离散量化须指定代理梯度，例如饱和区外梯度为零的 STE：可表示范围内 dx=g，范围外 dx=0。** 浮点 cast 在反向转回梯度类型；量化感知训练按选用的梯度估计器计。 | 读 E·bᵢₙ，写 E·bₒᵤₜ。块尺度需另存元数据。转换、比较不作为 FMA。 |
| [AllReduce · 求和](#op-allreduce "ring allreduce,全规约,数据并行梯度通信") | Ring 每卡发送 2aS、接收 2aS，规约阶段本地约 aE 次加法。 | **各 rank 的输出梯度为 gᵣ，则每卡 dxᵣ=Σₛgₛ。** 若作为可微求和算子，其伴随也是求和 AllReduce。 | DDP 在反向同步梯度时只记实际执行的一次 collective。这里不计归一化缩放。 |
| [AllGather / ReduceScatter](#op-agrs "all-gather,reduce-scatter,全收集,规约散发") | Ring 均每卡发 aS、收 aS。AllGather 主要搬运；求和 ReduceScatter 另有约 aE 次加法。 | **AllGather 回传 dxᵣ=Σₛgₛ[分片 r]；SUM ReduceScatter 回传 dxᵣ=concatₛ(gₛ)。** 对等分片、求和语义，两者互为伴随。 | S 对 AllGather 为完整输出，对 ReduceScatter 为完整输入。 |
| [AllToAll / P2P](#op-alltoall "all-to-all,send recv,点对点,专家通信") | 等量均匀 AllToAll、每卡总输入 S 时，排除本地块，每卡发 aS、收 aS。纯传输约 0 FLOPs。 | **前向从源 (r,i) 发到目标 (s,j)，反向将 gₛⱼ 发回 dxᵣᵢ。若同一源被复制到多个目标，回传后求和。** 按相反的路由交换梯度。P2P 的发送端和接收端各记真实 payload。 | 不等长专家路由逐 peer 求和；本地打包、解包以及加权合并单列。 |

**算例** 8 卡 Ring AllReduce，张量 128 MiB。每卡发 2 × 7/8 × 128 = 224 MiB，同时收 224 MiB。这描述的是网络流量；浮点加法只发生在规约阶段。

[NCCL 集合通信语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)
