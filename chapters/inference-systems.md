# 第 16 章 · 推理通信、路由与容量规划

## 16.1 MoE 推理通信：DeepEP 的高吞吐与低延迟路径

推理中的专家仍然需要收到 token 并送回结果。一次传几行，决定该优先降低启动等待还是提高带宽利用率。

### DeepEP 用带宽还是用启动延迟换时间

假设模型的一层是 MoE：这里的**专家路由器**是模型内部按 token 选择计算专家，和开头按请求选择 P/D 服务实例的**请求路由器**处在不同层级。一个 token 的专家路由器选 top-2 专家，专家可能位于别的卡。**dispatch** 把隐藏向量及路由信息送到目标专家，专家 GEMM 计算后，**combine** 把两路结果送回原 token 并按路由权重合并。请量整段“dispatch→专家计算→combine”，只量其中一次网络拷贝会漏掉等待和布局处理。

用一条 token 的隐藏行 $x:[H]$ 想象通信。路由器把它送给同一远端 rank 的两位专家：逻辑上形成两条专家记录，目标端的输入为 $[2,H]$，两位专家各算出一条输出，combine 按路由权重把它们还原成原 token 的 $[H]$ 行。若传输层识别两位专家在同一目标 rank，隐藏向量可以跨卡只传一份，仍须传两条路由记录，并在目标端展开为两次专家计算。跨卡少传一份输入不等于少做一次专家 GEMM。

粗略看，一次通信耗时可写作“固定启动和同步等待 $\alpha$ + 载荷字节数除以有效带宽 $\beta$”。一个 decode 请求这次只送一个新输入位置，固定项容易显眼；许多 prefill token 合在一起时，减少重复字节和提高带宽利用更有价值。这个式子只解释方向，真实 A/B 还含两次通信、布局、缓冲和等待。

#### 进阶：DeepEP V1 的两条路径

下面的 Normal/Low-Latency 是 [DeepEP 固定提交 29d31c0](https://github.com/deepseek-ai/DeepEP/blob/29d31c0/README.md) 的 **V1 历史实现**；第一次阅读可先跳过版本细节：

| V1 路径 | 着力点 | 代价与适用例 |
|---|---|---|
| Normal | 先统计路由布局；同一 token 去同一目标 rank 的隐藏向量只跨卡传一次，再在目标 rank 为各专家展开；跨节点用 RDMA/NVLink 分级转发 | 降重复载荷，适合本节的多 token prefill；训练中的大 token 批也有类似带宽压力，但调度目标另算 |
| Low-Latency | 为小批量预留通信容量，用接收 hook 让网络流量与计算重叠，V1 早期跨机路径采用直接 RDMA | 降固定等待，预留缓冲更大；必须按批量和拓扑实测 |

“跨卡传一次”不等于两个专家只算一次：目标 rank 仍要为两个专家分别展开、计算并合回。hook 的“不占 SM”只指 V1 资料所述网络重叠阶段，不能推广到 dispatch/combine 全程；也不能由此断言所有设备内存拷贝消失。[V1 元数据实现](https://github.com/deepseek-ai/DeepEP/blob/29d31c0/csrc/kernels/internode.cu)

截至 **2026-12-01** 所查 [DeepEP 官方 README](https://github.com/deepseek-ai/DeepEP) 列出 V2.6，并记载 V2.5 已移除 V1 API、NVSHMEM 后端和旧文档；现行 EPBuffer 的高吞吐/低延迟接口已统一，EP dispatch/combine 仍需要 GPU SM。上述 V1 对照只作“带宽与固定延迟如何权衡”的历史教学例，复现或面试说明必须写出所用版本。

## 16.2 缓存感知路由：前缀命中、排队与搬运成本

### Cache-Aware 路由怎样避免热点实例越忙越热

现在**换一条更长的请求**：它与另一条请求共享一段系统提示，之后两条请求分别问天气和代码。待处理前缀可切成从开头连续的 $N_{blk}=10$ 个同宽 KV 块；这里的 $N_{blk}$ 是块数，不是 prefill 实例 P。前面三 token 例只用于解释 KV 何时生成；十块例专门用于比较两个服务实例的缓存与排队。若实例 A 从头连续命中 8 块，B 命中 2 块，则还需分别重算 2 块和 8 块。记 $H_r$ 为实例 $r$ 从开头连续命中的块数，$0\le H_r\le N_{blk}$；中间零散命中不能直接当作同样的可复用前缀。实际复用还要检查同一模型与附加权重（adapter）、相同 token 前缀和位置、KV 精度/布局及隔离策略，不能只看词面相同。

只按缓存命中把请求送 A，会让 A 越热越排队；只按空闲程度送 B，又可能重复做 prefill。一个便于手算的 **TTFT 部分成本式** 是

$$
C_r=L_r+\lambda(N_{blk}-H_r).
$$

$L_r$ 是已有工作带来的预计等待（ms），$\lambda$ 是每个未命中块的预计 prefill 时间（ms/块），所以 $C_r$ 也是 ms。这个教学式尚未计入后续 decode、跨机搬运或业务 SLO（服务水平目标），不是完整系统调度器。

:::flow 同一请求的两个路由选择
请求有 10 块｜A 命中 8、等待 20 ms；B 命中 2、等待 2 ms > 算未命中｜A 为 2 块，B 为 8 块 > 算成本｜A 为 $20+2\lambda$，B 为 $2+8\lambda$ > 选较小者｜随负载与命中变化重算
:::

A 胜出须满足 $20+2\lambda<2+8\lambda$，即 $\lambda>3$ ms/块。$\lambda=3$ 时同为 26 ms；$\lambda=2$ 选 B，$\lambda=4$ 选 A。若 A 要跨机调 KV，还须把查找、传输、布局转换和等待加入 A 的成本，门槛会变化。P95 TTFT 指约 95% 请求不超过的首输出延迟；SLO 是业务要求的延迟与吞吐目标。调参要用同一到达轨迹扫描权重，记录命中率、P95 TTFT、ITL、排队和 SLO 内吞吐；长输出负载尤其要防止 prefill 命中换来 decode 拥塞。路由器还须随每次请求更新预计等待，避免把后续请求不断送往当前命中率高但已排队的实例；下一小节再用到达率检查 P/D 的容量。

#### 进阶：真实系统的成本与版本

上述 $\lambda$ 是本节自建的“ms/块”教学量，不是可直接填进 Dynamo 的参数。[Dynamo v1.0.1 旧版](https://docs.nvidia.com/dynamo/v1.0.1/components/router/router-guide)已有加权 prefill/decode 思路；截至 2026-12-01，[官方 latest 路由概念页](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/routing-concepts) 显示 v1.6.2，成本含 prefill、decode 与可选 active-request 项，缓存 credit 还区分层级。[v1.5.1 调参页](https://docs.nvidia.com/dynamo/v1.5.1/knowledge-base/modular-components/router/configuration-and-tuning)讨论过热点 credit 衰减。自建策略须在同负载 A/B 中证明额外信号的收益，不能假设现有路由只看缓存。

支持全局块索引与跨实例 KV 传输的系统，可以定位共享前缀后经 NIXL 等通信层搬运，或从主机/共享存储恢复；没有这些组件则本地重算。块身份要与模型、adapter、token 前缀、位置、KV 精度/布局、TP 分片和生命周期匹配。只有“检索+搬运+转换+等待”比本地重算更便宜时，迁移才有用。[Dynamo KV Cache Controller 设计提案](https://github.com/ai-dynamo/enhancements/blob/main/deps/0016-kv-cache-controller.md) · [NIXL 官方](https://github.com/ai-dynamo/nixl)

### 问：面经里的 TILE Cache 指什么？

单凭“TILE Cache”无法唯一识别某个 LLM 缓存或仿真系统。先问清缓存对象是 KV、算子 tile 还是别的数据，所在层级、块大小、命中/驱逐规则、与 P/D 配比的关系。Intel [Gen11 图形架构文档](https://cdrdv2-public.intel.com/686065/the-architecture-of-intel-processor-graphics-gen11-r1new.pdf)也使用 Tile Cache 一词，但其图形渲染含义不能直接推导本节的 KV 路由或 P/D 方案。

## 16.3 Prefill/Decode 同部署、分离部署与容量仿真

### 从请求负载估算 P/D 配比

P/D 比是 prefill 实例数与 decode 实例数之比。先按请求长度拆开每秒工作量，用各阶段服务率筛掉明显不够的配置；这一步只检查平均容量。随后再把缓存、传输与队列放回同一请求时间线。

#### 用服务率筛选 P/D 配置

回到开头那条三 token prompt、三 token 输出的请求，假定三个输出都会生成，不会提前遇到结束 token（EOS）。prefill 给输出 1，decode 两次追加给输出 2、3。因此每秒 10 请求意味着 prefill 每秒 10 次请求，decode 每秒 $10\times(3-1)=20$ 次追加。先忽略缓存命中和 KV 传输瓶颈；微基准在给定批量下测得每个 prefill 实例 6 请求/s、每个 decode 实例 12 追加/s。

| P 实例 / D 实例 | P 容量（请求/s） | D 容量（追加/s） | 平均容量判断 |
|---|---:|---:|---|
| 1 / 2 | 6 | 24 | P 每秒欠 4 请求 |
| 2 / 1 | 12 | 12 | D 每秒欠 8 追加 |
| 2 / 2 | 12 | 24 | 两端均通过平均容量筛选 |

若持续每秒到达 10 个请求而只有一个 P 实例每秒能处理 6 个，请求队列就每秒净增 4 个，TTFT 会随等待增长；这不是稳定稳态。只有一个 D 实例时，每秒又欠 8 次追加，后续输出排队会拉长 ITL。2/2 只通过平均容量筛选，突发到达还须用完整请求时间线检查 P95 与队列。

2/2 的 P、D 利用率分别是 $10/12$、$20/24$，都约为 83.3%；平均可行不保证突发到达时的 P95 TTFT/ITL。若到达升到 13 请求/s 且仍输出三个 token，P 每秒欠 1 请求，D 需要 26 追加/s、每秒欠 2 追加，两端都须重配。

再用同一到达轨迹加入批处理、缓存保留、显存、KV 转移和队列。若每个请求都跨 P→D，平均每条搬运 $B_{KV}$ 字节，则 10 请求/s 要求共享链路平均承受 $10B_{KV}$ 字节/s；$B_{KV}$ 可先由上文的逻辑 KV 字节式估算，再计入实际分片、页块与传输格式。只有部分跨实例或已在 D 端命中时，按实际搬运比例重算，突发还会抬高瞬时需求。对照合并 P/D 与同机部署时保持同一请求流、长度和输出交付口径。[P/D 分离的官方工作流](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/kubernetes/disaggregated-serving/overview.md)

工程上先录入到达时间、输入/输出长度和可复用前缀；再以目标硬件微基准校准 GEMM、KV 读写、通信和各阶段服务率；随后扫描 TP/PP/EP、批量与 P/D 数量。**每换一种并行拓扑都重新量 P/D 服务率与 KV 单位字节数**，不能沿用本表的 6 与 12。剔除显存或 SLO 不满足的配置，实机复测其 P95 TTFT、ITL、吞吐与整条请求时间线。排队主导时补瓶颈阶段，传输主导时比较同机放置、网络或合并 P/D；最终配置由负载与 SLO 决定。

自检：在路由算例中，$\lambda=2$ 和 $4$ ms/块各选哪个实例？在 P/D 算例中，13 请求/s 时 2/2 哪一端欠量？答案分别为 B、A；两端都欠，P 为 1 请求/s、D 为 2 追加/s。

这条请求的总账可回收为三件事：KV 只随已经输入模型的 token 增长；MoE 通信要量 dispatch、专家计算和 combine 的整段完成时间；路由与 P/D 规模要同时看缓存命中、队列和输出交付间隔。单个 kernel 的提速只有进入请求关键路径，才会缩短 TTFT 或 ITL。
