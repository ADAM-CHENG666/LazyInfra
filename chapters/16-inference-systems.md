# 第 16 章 · 推理通信、路由与容量规划

> 两条请求相隔 20 毫秒到达，TTFT 却分别是 40 毫秒和 120 毫秒。为什么会差这么多？

[第 15 章](generation.md)介绍了请求从预填充（Prefill）到解码（Decode）的生成过程。多条请求到达同一个**服务实例**时，调度器需要决定每轮计算处理哪些请求。我们先比较串行处理和批处理，分析调度方式如何影响首个 token 的等待时间和后续 token 的输出间隔。这里的服务实例指部署在一张或一组 GPU 上、能够独立处理请求的模型服务。

当多个实例都能处理同一条请求时，**请求路由**需要权衡排队时间与前缀缓存的复用收益。例如，一个实例当前空闲，另一个实例已有请求排队，却缓存了新请求的文档前缀。选择哪个实例能更早返回首个 token？

本章的内容如下：在 16 张 GPU 下，我们进一步比较两种部署方式。一种由每个实例同时承担 Prefill 和 Decode，另一种为两个阶段分别配置独立的实例池。最后，我们分析混合专家模型（MoE）的跨卡通信如何影响两个阶段的处理能力，以及如何据此调整实例配比。

## 16.1 实例内调度

为便于分析，我们先考虑单实例串行处理请求的情形，暂时忽略网络时延。

### 朴素串行基线

一个服务实例可以使用单张 GPU，也可以通过张量并行（`TP=4`）使用 4 张 GPU。如果队首请求耗时较长，后续请求即使只需很短的处理时间，也必须等待。这种现象称为**队头阻塞**（Head-of-Line Blocking，HoL）。

在**单实例串行服务**中，实例按先来先服务（First-Come, First-Served，FCFS）的顺序处理请求。每条请求完成 Prefill 和后续 Decode 后，实例才开始处理下一条请求。对按到达顺序编号的请求 $i$，其串行排队等待时长由上一条请求的完成时刻 $t_{i-1,\text{end}}$ 与自身到达时刻 $t_{i,\text{arr}}$ 决定：

$$W_{i,\text{queue}} = \max\!\big(0,\; t_{i-1,\text{end}} - t_{i,\text{arr}}\big).$$

假设两条请求的输入长度均为 1024 个 token，输出长度均为 5 个 token。Prefill 耗时 40 ms，结束时生成首个 token。随后执行 4 步 Decode，每步耗时 15 ms，最后一步生成结束符。每条请求的处理时间为 $40+4\times15=100$ ms。

对第二条请求而言，$140-100=40$ ms 是 Prefill 耗时，$140-20=120$ ms 是 TTFT。两者相差的 80 ms 是排队时间。

若各阶段的计算耗时均减半，第一条请求将在 50 ms 时完成。第二条请求仍在 20 ms 时到达，因此只需排队 30 ms，再经过 20 ms 的 Prefill 即可收到首个 token。两条请求的 TTFT 分别降至 20 ms 和 50 ms。第二条请求的 TTFT 降幅超过一半，原因是排队时间从 80 ms 缩短到了 30 ms。

[![图 16.1　朴素串行推理下 R1 与 R2 的时间线与四项核心延迟指标边界。R2 虽然仅比 R1 晚到 20 ms，却因串行队头阻塞在队列中等待 80 ms，TTFT 放大至 120 ms。](../figures/inf-naive-metrics.svg)](../figures/inf-naive-metrics.svg)

---

### 推理服务的指标

在16.1 中的例子中，两条请求的 Prefill 和 Decode 耗时完全相同，TTFT 却相差了 80 ms。这部分差异完全来自串行调度产生的排队等待。如果允许第二条请求在第一条请求尚未完成时就参与计算，便有可能缩短它的等待时间。然而，两条请求共享 GPU 的计算资源，也可能使第一条请求的输出间隔变长。

因此，在比较不同的调度策略之前，我们需要明确如何衡量推理服务的性能，包括单条请求的响应延迟、生成速度，以及整个服务的吞吐量。

流式生成的延迟可以从两个方面衡量。首个 token 的到达时间反映初始等待时长，后续 token 的到达间隔反映输出是否连贯。

#### 四项核心延迟指标

流式生成场景下，经常用四项延迟指标刻画一条请求 $i$（到达时刻 $t_{i,\text{arr}}$，第 $k$ 个输出 token 到达客户端的时刻 $t_{i,k}$，共生成 $L_{\text{out},i}$ 个输出 token）的体验：[vLLM 压测指标](https://docs.vllm.ai/en/latest/cli/bench/serve/#-percentile-metrics)

| 指标 | 全称与直观含义 | 精确定义 | 上例 $R_1$ / $R_2$ |
| --- | --- | --- | --- |
| **TTFT** | Time to First Token（首字延迟） | $\text{TTFT}_i = t_{i,1} - t_{i,\text{arr}}$ | $40\text{ ms}$ / $120\text{ ms}$ |
| **ITL** | Inter-Token Latency（相邻输出间隔） | $\text{ITL}_{i,k} = t_{i,k+1} - t_{i,k},\; k = 1, \dots, L_{\text{out},i}-1$ | 每次均为 $15\text{ ms}$（各 4 个间隔） |
| **TPOT** | Time Per Output Token（首 token 后平均生成间隔） | $\text{TPOT}_i = \dfrac{t_{i,L_{\text{out},i}} - t_{i,1}}{L_{\text{out},i} - 1} = \dfrac{\text{E2EL}_i - \text{TTFT}_i}{L_{\text{out},i} - 1}$ | $15\text{ ms}$ / $15\text{ ms}$ |
| **E2EL** | End-to-End Latency（端到端总延迟） | $\text{E2EL}_i = t_{i,L_{\text{out},i}} - t_{i,\text{arr}} = \text{TTFT}_i + (L_{\text{out},i}-1)\,\text{TPOT}_i$ | $100\text{ ms}$ / $180\text{ ms}$ |

计算这些指标时，需要明确以下两点。

1. **分母为何是 $L_{\text{out},i} - 1$**：生成 $L_{\text{out},i}$ 个输出 token 需要 1 次 Prefill（产出首 token $y_1$，耗时归入 TTFT）以及后续 $L_{\text{out},i} - 1$ 步 Decode。因此 TPOT 恰好等于该请求全部 $L_{\text{out},i} - 1$ 个相邻输出间隔（ITL）的算术平均值；若某条请求只输出了 1 个 token（$L_{\text{out},i} = 1$），则不存在后续解码间隔，压测脚本中需排除该条的 TPOT/ITL 以防除以零。
2. **TTFT 涵盖的系统环节**：客户端视角下，TTFT 包含网络往返、路由与排队等待、Prefill 计算、首 token 采样与回传。

#### 吞吐量、有效吞吐、达标率

在长度为 $T_{\text{win}}$ 秒的窗口内提交 $N_{\text{sub}}$ 条请求，跟踪**这批请求**直到完成或超时。其中 $N_{\text{comp}}$ 条成功完成。约定服务水平目标（SLO）同时限制首字等待和后续平均间隔。只有一个输出时只检查首字，失败、取消和超时一律不达标。对其余成功请求，记

$$\mathbb{I}_i^{\text{SLO}} = \mathbb{I}\!\big[\text{TTFT}_i \le \tau_{\text{TTFT}} \;\wedge\; \text{TPOT}_i \le \tau_{\text{TPOT}}\big], \qquad N_{\text{good}} = \sum_{i=1}^{N_{\text{comp}}} \mathbb{I}_i^{\text{SLO}}.$$

由此得到四项标准吞吐量与达标定义：

$$X_{\text{req}} = \frac{N_{\text{comp}}}{T_{\text{win}}},\qquad X_{\text{tok}} = \frac{\sum_{i=1}^{N_{\text{comp}}} L_{\text{out},i}}{T_{\text{win}}},\qquad G_{\text{SLO}} = \frac{N_{\text{good}}}{T_{\text{win}}},\qquad \text{Attainment} = \frac{N_{\text{good}}}{N_{\text{sub}}}.$$

前两项分别表示每秒完成的请求数和生成的输出 token 数。第三项表示每秒满足 SLO 的请求数，第四项表示满足 SLO 的请求占全部提交请求的比例。例如，提交 100 条请求，其中 80 条成功完成且均满足 SLO，其余 20 条超时，达标率为 80%。若只统计成功完成的请求，达标率就会被高估为 100%。

以上指标按提交批次统计，吞吐量的分母为提交窗口的时长。如果窗口结束时仍有大量请求未完成，还应报告处理完剩余请求所需的时间。若按窗口内的完成事件统计实际吞吐量，其中可能包含较早提交的请求，因此不能直接用这些完成事件计算本批请求的达标率。下文把 $G_{\text{SLO}}$ 称为达标吞吐，另用**满足目标达标率的最大可持续到达率**描述容量，参见 [DistServe 的评估目标](https://arxiv.org/abs/2401.09670)。

#### P50 / P95

所有请求的平均 TTFT 可能掩盖少数请求因排队而经历的长时间等待。同样，单条请求的平均输出间隔（TPOT）也可能掩盖生成过程中个别过长的输出间隔（ITL）。因此，线上监控和压测报告通常同时给出 **P50（中位数，反映常态体验）** 与 **P95（第 95 百分位，反映繁忙/突发时的尾部体验；严格线上服务还常加报 P99）**。对任意升序排列的样本序列 $x_{(1)} \le x_{(2)} \le \dots \le x_{(M)}$，第 $p$ 百分位 $P_p$ 表示至少有 $p\%$ 的样本不超过该阈值（按最近秩口径可写为 $P_p = x_{(\lceil pM/100 \rceil)}$；不同统计库如 NumPy 默认采用线性插值，在大样本下差异极小，但跨工具对拍时须保持同一插值口径）。

需要注意的是，两类指标对应的**统计样本池**不同：

- **TTFT、TPOT、E2EL 按「请求」统计**：样本池分别为 $\mathcal{S}_{\text{TTFT}} = \{\text{TTFT}_i\}_{i=1}^{N_{\text{comp}}}$、$\mathcal{S}_{\text{E2EL}} = \{\text{E2EL}_i\}_{i=1}^{N_{\text{comp}}}$ 与 $\mathcal{S}_{\text{TPOT}} = \{\text{TPOT}_i \mid L_{\text{out},i} > 1\}$。若窗口内完成 $1{,}000$ 条请求，P95 TTFT 就是这 $1{,}000$ 个请求级数值的第 95 百分位。
- **ITL 按「相邻输出间隔」统计**：所有完成请求的间隔汇入同一个间隔级样本池再求分位：
  $$\mathcal{S}_{\text{ITL}} = \big\{\text{ITL}_{i,k} \;\big|\; 1 \le i \le N_{\text{comp}},\; 1 \le k \le L_{\text{out},i}-1\big\}, \qquad |\mathcal{S}_{\text{ITL}}| = \sum_{i=1}^{N_{\text{comp}}} (L_{\text{out},i} - 1).$$
  这意味着一条长回答在全局 ITL 样本池中贡献的条目数远多于短回答。

为什么在已有 TPOT 的情况下仍须单独监控 **P95 ITL**？以下算例可以直观说明二者的差异：某条请求生成 $51$ 个 token（贡献 $M = 50$ 个 ITL 间隔），其中 $47$ 次间隔为平稳的 $20\text{ ms}$，但中间被其他长请求打断 $3$ 次，每次停顿 $180\text{ ms}$。分别按两种口径计算：

- 该请求的 **TPOT** $= (47 \times 20 + 3 \times 180) / 50 = \mathbf{29.6\text{ ms}}$——若业务门槛为 $\text{TPOT} \le 35\text{ ms}$，该请求在 TPOT 口径下会被判为达标；
- 但在升序排列的 $50$ 个间隔中，最高的 $3$ 个（第 $48, 49, 50$ 位，占 $6\%$）均为 $180\text{ ms}$，$\lceil 0.95 \times 50 \rceil = 48$，导致 **P95 ITL** 达到 **$\mathbf{180\text{ ms}}$**——用户在流式输出过程中会明显感知到三次停顿。

[![图 16.2　单条请求 50 个输出间隔的时间顺序与升序排序对照。47 次 20 ms 流畅输出将请求级算术平均 TPOT 摊薄至 29.6 ms（低于 35 ms 门槛），而间隔级样本池的第 48 位（P95 ITL）为 180 ms，直接暴露流式停顿。](../figures/inf-tpot-vs-p95-itl.svg)](../figures/inf-tpot-vs-p95-itl.svg)

在 vLLM 基准工具中，可以通过以下命令一次性输出上述全部四类延迟的 P50 / P95 / P99 与吞吐量口径：

```bash
vllm bench serve \
  --backend vllm \
  --model <model_path> \
  --dataset-name <trace_or_random> \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99
```

---

### 均匀流量与突发流量下的推理延迟

沿用上述串行服务模型，在两个 1 秒的窗口内分别提交 10 条请求。第一组每隔 100 ms 提交一条，第二组每隔 20 ms 提交一条。两组的平均到达率和总计算量相同，区别在于第二组的请求集中在窗口开始后的 180 ms 内。这样的到达时间分布会如何影响 TTFT 和 ITL？

```python
free = 0
for arrival in range(0, 200, 20):
    start = max(free, arrival)
    print(start + 40 - arrival)  # TTFT
    free = start + 100
```

第二组首条请求的 TTFT 为 40 ms。每条请求需要 100 ms 的处理时间，而相邻请求仅间隔 20 ms，因此每新增一条请求，排队时间就增加 80 ms。第十条请求的 TTFT 达到 $40+9\times80=760$ ms。由于实例串行处理请求，排队只影响开始计算的时刻，进入 Decode 后的 ITL 仍为 15 ms。

:::fold Lab · 请求到达间隔与实例数对推理延迟的影响
在仓库根目录运行 `python labs/serving_capacity.py`。[完整代码](../labs/serving_capacity.py)保留了每个 token 的到达时刻，TTFT 上限为 100 ms，TPOT 上限为 20 ms。十条样本的最近秩 P95 恰好是最大值。

| 发送间隔 | 实例数 | 完成数 | P95 TTFT | 达标数 | 达标吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 1 | 10 | 40 ms | 10 | 10 条/秒 |
| 20 ms | 1 | 10 | 760 ms | 1 | 1 条/秒 |
| 20 ms | 2 | 10 | 280 ms | 4 | 4 条/秒 |

第三组使用两个实例，每条请求分配给最早可用的实例。每个实例收到 5 条请求，到达间隔为 40 ms，TTFT 依次为 40、100、160、220 和 280 ms。每个实例只有前两条请求满足 SLO。即使实例数翻倍，仍有 6 条请求超过时限。接下来考察单个实例能否通过组批缩短等待时间。
:::

### Continuous Batching

串行处理使 $R_2$ 等待了 80 ms，也限制了 GPU 对模型权重的复用。[第 15 章](generation.md#151-一条请求的生成路径prefilldecode延迟与吞吐)已说明，自回归 Decode 每步只向模型输入 **1 个新 token**，但对于稠密模型，每步通常仍需将大部分权重（例如 70B BF16 约 $130.4\text{ GiB}$）从**高带宽显存**（High Bandwidth Memory，HBM）读入计算单元。

可以用**屋顶线模型**（Roofline Model）估算组批对线性层吞吐量的影响。定义**算术强度**（Arithmetic Intensity，AI）为算子执行的总浮点运算量与总显存访存字节数之比（单位：FLOPs/B），定义硬件的**算力/带宽平衡拐点**（Ridge Point）为峰值算力与显存带宽之比 $I_{\text{ridge}} = F_{\text{peak}} / \text{BW}_{\text{HBM}}$。

对单个形状为 $d_{\text{in}} \times d_{\text{out}}$、单元素占 $b_w$ 字节的线性层权重矩阵，当一次前向步合并处理 $B$ 个 token（且 $B \ll d_{\text{in}}, d_{\text{out}}$ 时激活读写远小于权重读取）时，矩阵乘计算量约为 $2 B d_{\text{in}} d_{\text{out}}$ FLOPs、权重访存量约为 $b_w d_{\text{in}} d_{\text{out}}$ Bytes，因此算术强度与算力饱和临界批大小分别为：

$$\text{AI}(B) \approx \frac{2 B d_{\text{in}} d_{\text{out}}}{b_w d_{\text{in}} d_{\text{out}}} = \frac{2B}{b_w}\;\text{(FLOPs/B)}, \qquad B_{\text{crit}} \approx \frac{b_w}{2} \cdot I_{\text{ridge}} = \frac{b_w F_{\text{peak}}}{2\,\text{BW}_{\text{HBM}}}.$$

代入 H100 SXM 的 BF16 稠密规格（$b_w = 2\text{ B}$，$F_{\text{peak}} = 989\text{ TFLOPS}$，$\text{BW}_{\text{HBM}} = 3.35\text{ TB/s}$）：$I_{\text{ridge}} \approx 295\text{ FLOPs/B}$，此时 $\text{AI}(B) \approx B$，临界批大小 $B_{\text{crit}} \approx 295$ tokens。在 $B = 1$ 的串行 Decode 下，$\text{AI}(1) = 1\text{ FLOP/B}$，该线性层受 HBM 带宽约束，理论吞吐上限为 $3.35\text{ TFLOPS}$，约为峰值的 $\mathbf{0.34\%}$。[NVIDIA H100 架构白皮书](https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c)

[![图 16.3　H100 SXM 的 BF16 屋顶线。横轴为算术强度，纵轴为线性层理论吞吐上限，两轴均为对数刻度。组批让多个 token 分摊权重读取，沿带宽上限抬高理论吞吐，直到约 295 FLOPs/B 时触及计算上限。](../figures/inf-h100-roofline.svg)](../figures/inf-h100-roofline.svg)

多条请求在同一计算步中使用相同的权重，可以减少每个 token 分摊的权重读取量。最简单的实现是**固定组批**（Static / Request-Level Batching）：调度器一次从队列中取出 $B$ 条请求打包成静态批次，先统一执行 Prefill，再同步执行 Decode；**直到批内最长的那条请求生成 `EOS`（或达到最大长度），整批才宣告结束**，释放槽位接纳下一批请求。

固定组批可以复用权重，但较短的请求结束后，其槽位仍需等到整个批次完成后才能复用。设批内 $B$ 条请求的生成长度（含 Prefill 产出首字与后续 Decode 步数）分别为 $L_{\text{out},1}, \dots, L_{\text{out},B}$，该批次的**槽位有效利用率**为：

$$\eta_{\text{static}} = \frac{\sum_{i=1}^{B} L_{\text{out},i}}{B \cdot \max_{1 \le i \le B} L_{\text{out},i}}.$$

:::fold Lab · 固定组批下的槽位有效利用率
看一个 4 槽位小算例：4 条请求同时在 $t = 0$ 进入批次，生成长度分别为 $L_{\text{out}} = [2, 3, 2, 8]$：

- **固定组批下**：第 2 步结束时 $R_1$ 与 $R_3$ 已输出 `EOS`，第 3 步结束时 $R_2$ 也已完成，但它们占用的 3 个槽位只能保持填充空转，跟随最长的 $R_4$ 执行到第 8 步。代入上式，整个批次共消耗 $4 \times 8 = 32$ 个请求-步槽位，实际有效产出仅 $2 + 3 + 2 + 8 = 15$ 步，**槽位有效利用率仅 $\eta_{\text{static}} = 15 / 32 = 46.9\%$**（$17$ 个槽位处于空转状态）。此外，即便新请求 $R_5$ 在第 3 步就已到达，也必须等到第 8 步结束后才能开始处理，TTFT 随之拉长。
:::

#### 以一次迭代为单位调度请求

固定组批中，短请求结束后，为什么还要等待最长的请求完成？自回归生成要求同一条请求按顺序生成 token。例如，$R_4$ 必须先生成第 2 个 token，才能用它预测第 3 个 token。但这一步并不依赖 $R_1$ 的输出。只要保留 $R_4$ 的历史 KV 和刚生成的 token，下一次前向计算就可以继续处理 $R_4$，同时让新请求使用 $R_1$ 释放的槽位。

**连续批处理**（Continuous Batching）利用了请求之间的这种独立性。每次前向计算结束后，调度器移出已完成的请求，保留未完成请求的生成状态，再根据可用槽位、token 预算和 KV 显存，从等待队列中选择新请求加入下一轮计算。[Orca](https://www.usenix.org/conference/osdi22/presentation/yu) 将这种调度方式称为**迭代级调度**（Iteration-Level Scheduling）。

假设实例有 4 个槽位，首批请求 $R_1$ 到 $R_4$ 分别生成 2、3、2、8 个 token。$R_5$ 和 $R_6$ 在第 3 轮调度前到达，$R_7$ 在第 4 轮调度前到达。为便于比较，假设每条新请求都能在加入批次的当轮完成 Prefill 并生成首个 token，且至少生成 2 个 token。

| 迭代 | 槽位 1 | 槽位 2 | 槽位 3 | 槽位 4 |
| --- | --- | --- | --- | --- |
| 第 1 轮 | $R_1$ 预填充 | $R_2$ 预填充 | $R_3$ 预填充 | $R_4$ 预填充 |
| 第 2 轮 | $R_1$ 解码后结束 | $R_2$ 解码 | $R_3$ 解码后结束 | $R_4$ 解码 |
| 第 3 轮 | $R_5$ 预填充 | $R_2$ 解码后结束 | $R_6$ 预填充 | $R_4$ 解码 |
| 第 4 轮 | $R_5$ 解码 | $R_7$ 预填充 | $R_6$ 解码 | $R_4$ 解码 |

比较 $R_5$ 的等待时间。固定组批时，$R_5$ 要等到 $R_4$ 在第 8 轮结束后，才能在第 9 轮开始预填充。连续批处理时，$R_1$ 在第 2 轮结束后释放槽位，$R_5$ 在第 3 轮就能开始预填充。连续批处理使 $R_5$ 少等待了 6 轮。要计算实际缩短了多少毫秒，还需要知道每轮的耗时。

#### 同一轮中的预填充与解码

再看第 3 轮。$R_2$ 和 $R_4$ 各需处理 1 个新 token，而 $R_5$ 和 $R_6$ 需要处理各自的完整输入。假设两条新请求的输入长度分别为 4 和 2，那么这一轮虽然只有 4 条请求，却要计算 $4+1+2+1=8$ 个 token。

这些 token 可以共同执行哪些运算？以线性投影为例，设隐藏维度为 $H$，投影权重为 $W$。每个 token 的输入向量都右乘同一个 $W$，各行之间互不依赖。因此，按槽位顺序将 8 个向量组成矩阵 $X\in\mathbb{R}^{8\times H}$，就可以通过一次矩阵乘法 $XW$ 完成投影。

注意力计算还需要知道每一行属于哪条请求。以从 0 开始的行号为例，$R_5$ 占第 0 至 3 行，$R_2$ 占第 4 行。如果直接对这 8 行使用一个普通的下三角因果掩码，第 4 行就能访问 $R_5$ 的 4 个输入位置，却无法仅凭这 8 行获得 $R_2$ 在前两轮积累的历史 KV。

因此，执行 Attention 时，引擎需要保留每条请求的边界和历史状态。以[第 15 章](generation.md#152-kv-cache-的生成复用与交接)介绍的 PagedAttention 为例，$R_2$ 通过自己的页表访问历史 KV，$R_5$ 的每个位置只能访问本请求中截至该位置的输入。根据算子的特点选择组批方式，称为**选择性组批**（Selective Batching）。

这一轮处理了 8 个 token，但只生成 4 个新 token。$R_5$ 和 $R_6$ 分别用各自输入的最后一行预测首个输出，$R_2$ 和 $R_4$ 则各生成一个后续 token。若 $R_5$ 的输入从 4 个 token 增至 4096 个，整轮计算的耗时就可能显著增加，$R_4$ 也要等待更久才能收到下一个 token。

---

### Chunked Prefill

连续批处理缩短了新请求等待空闲槽位的时间，但新请求的 Prefill 也会影响正在执行 Decode 的请求。

假设实例上已有 $B_D = 32$ 条活跃请求正在平稳执行 Decode，每步耗时 $15\text{ ms}$（ITL 稳定在 $15\text{ ms}$）。此时新到达一条 $L_{\text{in}} = 4096$ token 的长文档请求，整段 Prefill 在该实例上需耗时 $160\text{ ms}$。在没有分块机制的连续批处理引擎里，调度器面临两难：

- **Prefill 优先**。若暂停 Decode，先执行 160 ms 的 Prefill，再执行 15 ms 的 Decode，在途请求的这次输出间隔将达到约 175 ms。若同一次混合迭代能在 160 ms 内完成两类计算，则这次间隔为 160 ms。
- **Decode 优先**。在途请求可以维持原有的 ITL，但新请求的排队时间会增加，TTFT 可能超过目标值。

[![图 16.4　三种实例内调度的时间线演进：固定组批产生严重槽位气泡与跨批排队；连续批处理减少槽位空闲时间但整段长 Prefill 可能使 ITL 增至数百毫秒；分块预填充将部分输入与 Decode token 合批，限制每步处理的输入长度。](../figures/inf-scheduling-evolution.svg)](../figures/inf-scheduling-evolution.svg)

分块预填充（Chunked Prefill）将长输入分配到多次迭代中处理。理解这一方法需要考虑两个问题。分块后计算结果是否相同？每次迭代还能处理多少个输入 token？

1. **数学可切分性（因果掩码性质）**：由于因果注意力只允许位置 $t$ 访问 $\le t$ 的历史 KV，一条 $L_{\text{in}} = 4096$ token 的长 Prompt 完全可以沿序列维切成若干连续块分步送入模型。第 $m$ 块只需读取前 $m-1$ 块已写入 KV Cache 的历史键值以及本块自身，全部块算完后生成的 KV Cache 与末位置 logits，在数学上与整段一次性 Prefill **完全等价**。
2. **混合批处理（Hybrid Batching）**。前文估算的线性层临界批大小为 $B_{\text{crit}}\approx295$。当一次 Decode 仅处理 32 个 token 时，线性层的吞吐量主要受显存带宽限制。[Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) 将 Prefill 分块与 Decode token 纳入同一批次，使两者在线性投影中复用权重。设每步总 token 预算为 $N_{\text{budget}}$（对应引擎参数 `max_num_batched_tokens`），在扣除活跃 Decode 所占的 $B_D$ 个 token 后，单步可用于 Prefill 的最大分块宽度为 $C \le N_{\text{budget}} - B_D$。

记每步分配给该请求的 Prefill 分块大小为 $C$，则完成整条 Prompt 所需的分块步数 $k$ 与零排队 TTFT 分别为：

$$k = \left\lceil \frac{L_{\text{in}}}{C} \right\rceil, \qquad \text{TTFT}_{\text{chunk}} = \sum_{m=1}^{k} t_{\text{step}}^{(m)} \approx k \cdot \bar{t}_{\text{step}},$$

其中 $t_{\text{step}}^{(m)}$ 为包含第 $m$ 个分块的第 $m$ 次混合迭代步耗时。沿用上例（$B_D = 32$ 条活跃 Decode 纯解码步长 $15\text{ ms}$；新增 1 条 $L_{\text{in}} = 4096$ token 请求整段 Prefill 需 $160\text{ ms}$），下表假设了四种分块大小对应的混合迭代耗时，据此比较新请求的 TTFT、在途请求的 ITL 和前缀 KV 的逻辑访问量。

| 策略（每步 Prefill 分块 $C$） | 分块步数 $k$ | 混合单步耗时（活跃请求 ITL） | 新请求零排队 TTFT | 前缀 KV 跨步重复读倍数 $(k+1)/2$ | 对延迟的影响 |
| --- | ---: | ---: | ---: | ---: | --- |
| 整段 Prefill（$C = 4096$） | $1$ | **$160\text{ ms}$**（尖峰卡顿） | **$160\text{ ms}$** | $1.0\times$ | TTFT 最短，但在途请求的 ITL 从 15 ms 增至 160 ms |
| 大分块（$C = 1024$） | $4$ | $48\text{ ms}$ | $192\text{ ms}$ | $2.5\times$ | 单步耗时降至 48 ms |
| 中等分块（$C = 512$） | $8$ | **$30\text{ ms}$** | $240\text{ ms}$ | $4.5\times$ | ITL 降至 30 ms，TTFT 增至 240 ms |
| 小分块（$C = 256$） | $16$ | $22\text{ ms}$ | **$352\text{ ms}$** | **$8.5\times$** | TTFT 超过整段 Prefill 的两倍 |

分块大小也会影响前缀 KV 的逻辑访问量。当一条长为 $L_{\text{in}}$ 的 Prompt 被均分为 $k$ 个长为 $C = L_{\text{in}}/k$ 的分块时，第 $m$ 步的 Attention 计算需要访问前 $m-1$ 块的全部历史 KV 以及本块自身（共 $m C = \frac{m}{k} L_{\text{in}}$ 个位置）。累加 $m = 1 \dots k$，跨步累计逻辑 KV 读取总长与总字节量为：

$$L_{\text{KV,read}} = \sum_{m=1}^{k} \frac{m}{k} L_{\text{in}} = \frac{k(k+1)}{2k} L_{\text{in}} = \frac{k + 1}{2} L_{\text{in}}, \qquad B_{\text{KV,read}} = \frac{k + 1}{2} L_{\text{in}} \cdot b_{\text{tok}},$$

其中 $b_{\text{tok}}$ 为单个 token 在全部层上的 KV 字节数（见 §16.2 精确展开式）。在这一模型中，分为 16 块时的累计逻辑访问量是整段 Prefill 的 8.5 倍。实际 HBM 读取量还取决于 Attention 内核的分块方式和缓存命中情况。对于长上下文，过小的分块可能增加访存开销，降低吞吐量。

[![图 16.5　Chunked Prefill 的前缀 KV 跨步重读示意（4096 token 均分为 4 块）。4 步逐步访问历史 KV 累计 1+2+3+4 = 10 块，对照整段一次算完的 4 块得到 2.5× 逻辑访问量。](../figures/inf-chunked-kv-reread.svg)](../figures/inf-chunked-kv-reread.svg)

分块预填充可以缩短单次停顿，但持续的混合计算仍会影响平均输出间隔。例如，若每步都处理一个 512-token 的 Prefill 分块，按表中假设，Decode 的单步耗时将从 15 ms 增至 30 ms，TPOT 也随之翻倍。§16.3 将讨论如何通过 P/D 分离部署减少这种干扰。

---

### 计算与显存约束下的请求调度

连续批处理允许调度器在每轮迭代中引入新的请求，分块预填充则允许调度器调整每轮处理的输入长度。那么，每轮可以接纳多少条新请求，又可以处理多少个 token？

这取决于两类资源约束。一方面，单轮处理的 token 数过多会延长迭代时间，影响正在解码的请求。另一方面，每个新处理的 token 都可能增加 KV Cache 的显存占用，而 GPU 的显存容量有限。

因此，在 vLLM V1、SGLang 等推理引擎中，调度器需要在每轮迭代开始前检查**计算步预算**与 **KV 显存池容量**，据此决定哪些请求可以继续执行，哪些新请求可以加入批次，以及何时需要暂停部分正在执行的请求。

1. **计算步预算（$N_{\text{budget}}$ 与 $N_{\text{seqs}}$）**：每步送入 GPU 的总 token 数（全部活跃 Decode token $B_D$ 加上本步切出的 Prefill 分块 token 之和）不得超过 `max_num_batched_tokens`（即 $B_D + \sum C_j \le N_{\text{budget}}$），以限制单步计算量和前向激活的显存占用；并发活跃请求数不超过 `max_num_seqs`（普通解码每条走一步时，解码序列和本步预填充序列合计不得超限）。
2. **KV 显存池容量（$M_{\text{KV}}$ 与物理页块上限 $N_{\text{blocks}}$）**：单卡总显存 $M_{\text{GPU}}$ 乘以显存利用率上限 $u_{\text{mem}}$（`gpu_memory_utilization`），扣除单卡模型权重 $M_{\text{weight}}$、前向激活工作区与 **CUDA Graph**（预捕获静态算子图以降低小批量 CPU 发射开销的显存占位）合计 $M_{\text{act+graph}}$，剩余显存即预切为定长物理 KV 页块（每块存 $S_{\text{blk}}$ 个 token，如 $16$ tokens）：

$$M_{\text{KV,gpu}} = u_{\text{mem}} \cdot M_{\text{GPU}} - M_{\text{weight,gpu}} - M_{\text{act+graph}}, \qquad N_{\text{blocks}} = \left\lfloor \frac{M_{\text{KV,gpu}}}{S_{\text{blk}} \cdot b_{\text{tok,gpu}}} \right\rfloor,$$

其中 $b_{\text{tok,gpu}}$ 为单张卡上每个 token 占用的 KV 字节数；在常规张量并行度不超过模型 KV 头数（$\text{TP} \le h_{kv}$）时，等于全实例单 token 字节数除以 $\text{TP}$。

这里体现了推理调度与传统批处理的核心差异：**一条请求通过准入检查进入 Running 队列时，系统只知道它的 Prompt 长度，并不知道它最终会生成多少输出 token。** 对当前已累计长度（含已生成部分）为 $L_i$ 的活跃请求 $i$，其占用页块数为 $\lceil L_i / S_{\text{blk}} \rceil$；每当 $L_i$ 恰好写满末尾页块（即 $L_i \bmod S_{\text{blk}} = 0$）且下一步继续追加 1 个 token 时，就需要向空闲页块池申请 1 个新页块。记当前空闲页块数为 $N_{\text{free}}$，本步 Running 队列总计新增块需求为：

$$\Delta N_{\text{need}} = \sum_{i \in \mathcal{R}} \mathbb{I}\!\big[L_i \bmod S_{\text{blk}} = 0\big].$$

当 $\Delta N_{\text{need}}>N_{\text{free}}$ 时，空闲页块不足以满足本轮所有请求的需求。假设实例 KV 池共有 $N_{\text{blocks}} = 1{,}000$ 个物理页块（$S_{\text{blk}} = 16$ tokens，总容积 $16{,}000$ tokens）。当前 $10$ 条活跃 Decode 请求合计占用了 $995$ 块（$N_{\text{free}} = 5$）。进入下一步前，其中恰好有 $7$ 条跨入新页块，即 $\Delta N_{\text{need}} = 7 > N_{\text{free}} = 5$。

[![图 16.6　单步调度的计算与显存约束与 KV 页块不足时的抢占流程。计算 token 预算仍有富余时，10 条 Decode 中 7 条同步跨块超过仅剩的 5 个空闲页块，触发 LIFO 驱逐末尾请求退回等待重算，并约束 Waiting 队列的显存准入。](../figures/inf-kv-admission-preemption.svg)](../figures/inf-kv-admission-preemption.svg)

在本例中，调度器按顺序为活跃请求逐条分配新块：前 $5$ 条跨块请求耗尽空闲池后，第 $6$ 条遇到 `free_blocks == 0` 时即触发**抢占（Preemption）**：

```python
# 伪代码：带 Token 预算、Chunked Prefill 与抢占的单步调度循环
def schedule_step(running, waiting, kv_pool,
                  token_budget, max_seqs):
    batch_tokens = 0
    scheduled = []

    # 1. 优先保障 Running 中的活跃 Decode（维持 ITL 稳定）
    for req in list(running):
        if batch_tokens + 1 > token_budget:
            break
        # 需新 KV 页块但空闲池不足时，按 LIFO 驱逐末尾请求
        while req.needs_new_block() and kv_pool.free_blocks == 0:
            victim = running.pop()
            kv_pool.free(victim.kv_blocks)
            # 将已生成 token 拼回 prompt，退回 waiting 队首
            victim.reset_to_recompute()
            waiting.appendleft(victim)
            if victim is req:
                break
        if req in running:
            kv_pool.allocate_if_needed(req)
            scheduled.append((req, 1))
            batch_tokens += 1

    # 2. 用剩余预算接纳 Waiting 中的新请求或被抢占请求分块
    while (waiting and len(running) < max_seqs
           and batch_tokens < token_budget):
        req = waiting[0]
        chunk = min(req.remaining_prefill_tokens(),
                    token_budget - batch_tokens)
        need_blocks = req.blocks_needed_for(chunk)
        if kv_pool.free_blocks < need_blocks:
            break  # 显存不足，暂缓准入，留待后续步
        kv_pool.allocate(req, need_blocks)
        scheduled.append((req, chunk))
        batch_tokens += chunk
        if req.prefill_done_after(chunk):
            running.append(waiting.popleft())
    return scheduled
```

上述伪代码采用**后进先出**（Last-In, First-Out，LIFO）策略，优先抢占最晚入队的请求。设被抢占请求的原始输入长度为 $L_{\text{in}}$、已生成 $L_{\text{gen}}$ 个 token（总计 $L_{\text{cur}} = L_{\text{in}} + L_{\text{gen}}$）。释放 GPU 上的 KV 页块后，恢复请求有两种方式。

- **KV 重算（Recomputation）开销**：将已生成的 token 追加到原始输入，重新执行 Prefill；若前缀缓存保留了其中 $L_{\text{hit}}$ 个 token，则仅重算剩余部分：$T_{\text{recomp}} \approx T_{\text{prefill}}(L_{\text{cur}} - L_{\text{hit}})$。
- **KV 换出（Swapping）开销**：经 PCIe 将被抢占的请求的全部 KV 页块写至主机内存，显存充裕后再读回 GPU，往返传输耗时约为：
  $$T_{\text{swap}} \approx \frac{2 \cdot L_{\text{cur}} \cdot b_{\text{tok,gpu}}}{\text{BW}_{\text{PCIe,eff}}} + \alpha_{\text{swap}}.$$
  例如单卡上某被抢占的请求占 $200\text{ MiB} \approx 209.7\text{ MB}$ 的 KV，在 $\text{BW}_{\text{PCIe,eff}} = 25\text{ GB/s}$ 下仅纯往返数据搬运就需 $2 \times 209.7 / 25{,}000 \approx \mathbf{16.8\text{ ms}}$（尚未计入同步与主机内存管理开销）。

| 恢复机制 | 原理与动作 | 代价与适用边界 | 框架实现演进 |
| --- | --- | --- | --- |
| **KV 重算（Recomputation）** | 释放 KV 页块。恢复时，将已生成的 token 追加到原始输入，重新执行 Prefill | 重算需要额外的计算时间，可能增加 ITL 和 E2EL。若前缀缓存仍然有效，可减少重算量 | vLLM V1 默认采用重算，可将重算任务拆成多个 Prefill 分块。参见[vLLM 调优](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption) |
| **KV 换出（Swapping）** | 通过 PCIe 将被抢占请求的 KV 页块经**直接内存访问**（DMA）拷贝至主机内存（CPU DRAM），待显存可用后再复制回 GPU 显存 | 避免重复计算，但受限于 PCIe 有效带宽（例如 $200\text{ MiB}$ 在 $25\text{ GB/s}$ 下纯往返约 $16.8\text{ ms}$），还需占用主机内存并管理异步传输 | 早期 vLLM V0 支持作为可选模式；**vLLM V1 标准调度已弃用常规抢占换页** |

:::flow 抢占次数持续增加时的排查步骤
检查抢占频率｜观察 `num_preemptions` 在统计窗口内的增量，并对照同一时段的 P95 ITL 和达标吞吐，判断抢占是否影响服务质量 > 增加可用 KV 容量｜在显存仍有余量时，可适当提高 `gpu_memory_utilization`（如 0.90 → 0.93），或评估 FP8 KV Cache 的显存收益和精度影响 > 限制并发数｜调低 `max_num_seqs` 或 `max_num_batched_tokens` 后，比较抢占次数与 TTFT 的变化。减少抢占可能延长新请求的排队时间 > 调整部署方式｜共享前缀较多时可启用前缀缓存。若单实例容量仍不足，可评估提高 TP 或增加副本数的效果
:::

---

## 16.2 多实例路由

当单个服务实例无法在目标负载下满足延迟要求时，可以部署同一模型的 $R$ 个独立副本（Data Parallel Replicas）。**请求路由器**（Request Router）负责为每条新请求选择副本。

### 负载感知路由

轮询（Round-Robin）将请求依次分配给各个副本。另一种常见策略是选择当前未完成请求数最少的副本（Least-In-Flight）。当不同请求的计算量相近时，请求数可以反映负载。不过，大模型推理请求的输入和输出长度往往相差很大。

1. **轮询可均分请求数，但未必能均衡工作量**。一条长文档摘要请求包含 16,384 个输入 token，一条简短对话请求只有 64 个，输入长度相差 256 倍。类似地，生成 2,000 个 token 的推理请求与生成 20 个 token 的分类请求，输出长度相差 100 倍。由于注意力计算还要访问已有上下文，长度之比不能直接换算成处理时间之比。若多条长请求恰好分配到同一副本，该副本可能出现队列积压，其他副本却仍有空闲容量。
2. **未完成请求较少的副本，剩余工作量可能更大**。假设副本 A 有 4 条请求等待 Prefill，每条输入长度为 8,192 个 token，合计 32,768 个 token。副本 B 正在为 12 条请求执行 Decode，每条上下文仅有 300 个 token。若只比较请求数，路由器会选择 A。但 A 仍需处理大量输入，分配给 A 的新请求可能比在 B 上等待更久。

因此，**负载感知路由**（Load-Aware Routing）通常还会考虑两类信息。

- **待处理的 Prefill token 数**包括等待队列中的输入和已开始预填充但尚未处理的分块。它可以帮助估算新请求的排队时间及 TTFT。
- **活跃的 Decode 请求数与 KV 显存占用**有助于估算单步解码耗时和抢占风险，进而评估 TPOT 与 ITL。

---

### 缓存感知路由

真实生产流量（多轮对话、带长 System Prompt 与工具定义的 Agent、公共知识库**检索增强生成 / RAG**）往往具有极高的**前缀重合度**。[第 15 章](generation.md#152-kv-cache-的生成复用与交接)已经说明：只要从序列开头连续匹配相同的 token 前缀（且模型权重、低秩微调适配器 LoRA adapter、位置编码、KV 精度/布局及租户隔离策略全部一致），副本就可以直接复用显存中已算好的 KV 块，跳过对应的 Prefill 计算。

假设 8 个副本中只有一个缓存了某段 8K 的系统提示。若路由器等概率随机选择副本，前缀命中概率为 $1/8$。若所有副本都保留了这段前缀，每个副本都可以命中，但这段前缀占用的总显存也增至原来的 8 倍。缓存副本的数量会同时影响命中概率、显存占用和可分担请求的实例数。

对于一条给定的请求，本节将本地有可复用前缀 KV 的副本称为**热副本**，将本地没有可复用前缀 KV 的副本称为**冷副本**。同一个副本对某条请求可能是热副本，对另一条前缀不同的请求则可能是冷副本。

回到只有一个副本缓存了这段系统提示的情形。如果路由器把所有使用这段提示的请求都发给这个热副本，后续请求就可能需要排队。此时，冷副本即使要重新计算整段前缀，也可能更早返回首个 token。**缓存感知路由**（KV Cache-Aware Routing）需要权衡前缀复用节省的计算时间和额外的排队时间。若目标是尽早返回首个 token，可以将排队、未命中部分的计算和 KV 传输耗时统一折算为预计 TTFT。

设一条新请求的 Prompt 切分为 $N_{\text{blk}}$ 个定长 KV 块，副本 $r$ 上从开头连续命中的块数为 $H_r \in [0, N_{\text{blk}}]$。为便于比较，先假设排队、KV 传输和 Prefill 依次执行，并按未命中块数近似估算 Prefill 耗时。下面分别估算三种路由方式的 TTFT。

- **路径 ①（送往热副本 $r$ 就地复用）**：
  $$\widehat{\text{TTFT}}_r^{\text{local}} = W_{\text{queue}, r} + T_{\text{prefill}}\big(N_{\text{blk}} - H_r\big).$$
- **路径 ②（送往冷副本 $r'$ 全量重算）**：
  $$\widehat{\text{TTFT}}_{r'}^{\text{recompute}} = W_{\text{queue}, r'} + T_{\text{prefill}}\big(N_{\text{blk}}\big).$$
- **路径 ③（送往冷副本 $r'$，并跨副本/分层存储拉取远端已缓存的 $H_{\text{remote}}$ 块 KV，再本地补算剩余未命中块）**：
  $$\widehat{\text{TTFT}}_{r'}^{\text{fetch}} = W_{\text{queue}, r'} + T_{\text{lookup+xfer+load}}\big(H_{\text{remote}}\big) + T_{\text{prefill}}\big(N_{\text{blk}} - H_{\text{remote}}\big).$$

记命中 $H$ 块可省下的 Prefill 计算时间为 $\Delta T_{\text{saved}}(H) = T_{\text{prefill}}(N_{\text{blk}}) - T_{\text{prefill}}(N_{\text{blk}} - H)$。

下面从排队、传输和计算这三项耗时入手，两两比较三条路径的预估 TTFT。

1. **热副本就地复用 ① 优于冷副本全量重算 ②** 当且仅当热副本多出的排队时间小于缓存省下的重算时间：
   $$W_{\text{queue}, r} - W_{\text{queue}, r'} < \Delta T_{\text{saved}}(H_r).$$
2. **冷副本跨网拉取 KV ③ 优于冷副本全量重算 ②** 当且仅当端到端搬运总耗时低于省下的重算时间：
   $$T_{\text{lookup+xfer+load}}(H_{\text{remote}}) < \Delta T_{\text{saved}}(H_{\text{remote}}).$$
3. **当远端可拉取块数与热副本命中数相同（$H_{\text{remote}} = H_r$）时，③ 优于 ①** 当且仅当：
   $$W_{\text{queue}, r'} + T_{\text{lookup+xfer+load}}(H_{\text{remote}}) < W_{\text{queue}, r}.$$

#### 三种路由方式的 TTFT 对比

固定一台贯穿本节与 §16.3 的参照机器：**Llama-3 70B 规格（BF16，$N_{\text{layer}} = 80$ 层，分组查询注意力 GQA $h_{kv} = 8$ 个 KV 头，单头 K/V 维度 $d_k = d_v = 128$，单元素字节数 $b_{\text{kv}} = 2\text{ B}$）部署在 4×H100 SXM（`TP=4`）** 上作为单个副本。承接[第 15 章逻辑 KV 公式](generation.md#一条请求如何生成并使用-kv)，全层单 token 的逻辑 KV 体积通用表达式与本机数值分别为：

$$b_{\text{tok}} = N_{\text{layer}} \cdot h_{kv} \cdot (d_k + d_v) \cdot b_{\text{kv}} = 80 \times 8 \times (128 + 128) \times 2\text{ B} = 327{,}680\text{ B} = \mathbf{320\text{ KiB/token}}.$$

> **容量与带宽单位约定**：本章沿用系统工程通用口径——显存与张量容量用**二进制单位**（$1\text{ KiB} = 1024\text{ B}$，$1\text{ MiB} = 1024^2\text{ B}$，$1\text{ GiB} = 1024^3\text{ B}$），网络与显存带宽速率用**十进制单位**（$1\text{ GB/s} = 10^9\text{ B/s}$，$1\text{ TB/s} = 10^{12}\text{ B/s}$）；计算传输耗时时先将二进制体积换算为十进制字节（例如 $960\text{ MiB} = 960 \times 1024^2\text{ B} \approx 1.007\text{ GB}$）。

现有一条 $L_{\text{in}} = 4096$ token 的请求到达（按每块 $S_{\text{blk}} = 64$ token 切分为 $N_{\text{blk}} = 64$ 块），其中前 $3072$ token（$48$ 块，KV 体积 $3072 \times 320\text{ KiB} = 960\text{ MiB} \approx 1.007\text{ GB}$）是共享文档前缀，已驻留在副本 A 显存中；副本 B 命中 $0$ 块。该 `TP=4` 副本全量计算 $4096$ token 的 Prefill 需 $250\text{ ms}$，仅补算未命中的 $16$ 块（$1024$ token）约需 $62.5\text{ ms}$（故 $\Delta T_{\text{saved}}(48) = 250 - 62.5 = 187.5\text{ ms}$）。此时副本 A 因热点堆积排队 $W_A = 140\text{ ms}$，副本 B 较为清闲、排队 $W_B = 10\text{ ms}$；若从副本 A 跨网拉取这 $1.007\text{ GB}$ 前缀，在 4 路 RDMA $120\text{ GB/s}$ 下纯传输耗时约 $8.4\text{ ms}$，叠加索引检索、握手与目标端装载约 $4.6\text{ ms}$ 后合计 $13.0\text{ ms}$（单链路有效 $32\text{ GB/s}$ 下纯传输约 $31.5\text{ ms}$，叠加同类控制面与装载开销约 $5.5\text{ ms}$ 后合计 $37.0\text{ ms}$）：

[![图 16.7　缓存感知路由架构与三种路由方式的 TTFT 对比。路由器结合全局前缀索引树与本地乐观负载表，实时比较热点就地命中、冷副本全量重算与冷副本跨网拉取 KV 的端到端耗时。](../figures/inf-kv-routing.svg)](../figures/inf-kv-routing.svg)

将排队、传输和计算耗时相加，即可比较各条路径的预计 TTFT。

| 候选路径 | 排队 | KV 搬运 | 未命中重算 | 预计 TTFT | 适用条件 |
| --- | ---: | ---: | ---: | ---: | --- |
| **① 热副本 A 就地复用** | $140.0\text{ ms}$ | $0\text{ ms}$ | $62.5\text{ ms}$ | $202.5\text{ ms}$ | 临界值 $W_A = \mathbf{197.5\text{ ms}}$，超过该值时路径 ② 更快 |
| **② 冷副本 B 全量重算** | $10.0\text{ ms}$ | $0\text{ ms}$ | $250.0\text{ ms}$ | $260.0\text{ ms}$ | 无需跨机传输，适合热副本排队时间较长的情况 |
| **③ B 拉取 A 的 KV**（4 路 RDMA $120\text{ GB/s}$） | $10.0\text{ ms}$ | $13.0\text{ ms}$ | $62.5\text{ ms}$ | **$85.5\text{ ms}$** | $13.0 < 187.5$ 且 $10+13 < 140$，三路最优 |
| **③' 同上，单链路**（有效 $32\text{ GB/s}$） | $10.0\text{ ms}$ | $37.0\text{ ms}$ | $62.5\text{ ms}$ | $109.5\text{ ms}$ | 若拥塞使总搬运 $> 187.5\text{ ms}$ 则不如本地重算 |

在本例中，前缀复用可节省 187.5 ms 的 Prefill 时间。若 A 比 B 多出的排队时间超过这一数值，在 B 上重新计算更快。若选择在 B 上复用 A 的缓存，还需计入索引查询、传输排队、数据传输和目标端装载的总耗时。只有当总耗时低于节省的计算时间时，跨副本传输才比在 B 上重算更快。

#### Dynamo 路由代价函数

前面的估算只考虑了 TTFT。即使某个副本能最快返回首个 token，若其 KV 显存已使用 95%，继续接收长输出请求也可能触发抢占，延长其他请求的输出间隔。**NVIDIA Dynamo KV-Aware Router** 在选择副本时还会考虑 Decode 阶段的负载。下面给出简化的代价函数，具体定义见[Dynamo 路由概念](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts)。

$$\text{cost}_r = w_{\text{prefill}} \cdot \underbrace{\big(Q_{\text{prefill}, r} + N_{\text{blk}} - c_{\text{hit}} H_r\big)}_{\text{adjusted\_prefill\_blocks}_r} + \underbrace{\big(Q_{\text{decode}, r} + \hat{N}_{\text{req}}\big)}_{\text{potential\_decode\_blocks}_r} + \text{active\_request\_blocks}_r.$$

- **`adjusted_prefill_blocks`**（Prefill 项）：由副本 $r$ 当前在途/待算的 Prefill 块数 $Q_{\text{prefill}, r}$ 加上本请求未命中的 Prefill 块数构成——其中已命中部分 $H_r$ 按对应存储层级的抵扣系数 $c_{\text{hit}} \in [0, 1]$ 扣减（overlap credit；显存直命中时 $c_{\text{hit}}$ 接近 $1$，分层存储恢复时按搬运折扣下调）。权重 $w_{\text{prefill}}$ 用来调节「保 TTFT（看重 Prefill 命中与排队）」与「保 TPOT（看重 Decode 显存平衡）」之间的优先级。
- **`potential_decode_blocks`**（Decode 显存项）：由副本 $r$ 当前活跃 Decode 已占及预计占用的 KV 块数 $Q_{\text{decode}, r}$ 加上本请求预估带来的 KV 块增量 $\hat{N}_{\text{req}}$ 构成，防止高命中副本因 KV 显存超载而触发抢占。
- **`active_request_blocks`**（可选活跃请求惩罚项）：按当前活跃请求数附加的等效块开销，用来平衡与 batch size 相关的步级调度和内核启动成本。

路由器之所以能知道集群里哪台副本有哪些前缀块，依靠的是**事件驱动的全局 KV 索引（Global KV Indexer）**：各副本在分配新前缀块或驱逐旧前缀块时，异步发布轻量 KV 生命周期事件（如经轻量级分布式消息中间件 NATS 同步），路由器在本地维护一棵**前缀树（Radix Tree，按公共 token 前缀压缩分叉的树形索引）**，即可在微秒级完成各副本的连续命中块数查询。

---

#### 同时到达的两条请求

计算路由代价时，路由器既要查询全局 KV 索引，确定各副本能复用多少前缀块，也要估算各副本当前的负载。两条请求接连到达时，路由器可能已经分配了第一条请求，却还没收到副本更新后的队列状态。

这段时间差会影响第二条请求的去向吗？我们沿用前面 A、B 两个副本的算例。假设不支持跨副本 KV 传输，只按预计 TTFT 选择副本。两条请求同时到达，路由器依次为它们选择副本。它们共享同一段前缀，后缀长度相同、内容不同，A 需要串行处理这两个后缀。

对于第一条请求，A 的预计 TTFT 为 $140 + 62.5 = 202.5$ ms，低于 B 的 260 ms，路由器因此选择 A。如果只依据副本最近一次上报的队列状态，路由器为第二条请求算出的结果完全相同，仍会选择 A。

路由器也可以在分配第一条请求时，直接把这条请求的 62.5 ms 预填充时间计入 A 的预计负载。如果第二条请求也发往 A，它就要等第一条请求的后缀计算完成，才能开始自己的预填充。因此，它在 A 上的预计排队时间增至 $140 + 62.5 = 202.5$ ms，加上自身的 62.5 ms 预填充时间，预计 TTFT 为 265 ms。此时选择 B 反而能早 5 ms 返回首个 token。

这种在副本上报队列状态前就计入预计负载的方法称为**乐观记账**。收到队列更新后，路由器按请求标识扣除已入队请求的估计值，避免重复计数。若引擎支持后缀合批，应按合批带来的增量耗时估算负载。

### 线上多实例常见问题

缓存感知路由依赖各副本的负载和缓存状态。请求集中访问同一前缀，或副本上报的状态滞后，都可能导致分配不均。

1. **热点前缀**。假设 80% 的请求共享一段长度为 10K token 的系统提示，而只有副本 A 缓存了这段前缀。若路由器过于重视缓存命中，后续请求可能集中到 A。可以提高排队时间和 Decode 负载在评分中的权重，或随负载增加逐步降低命中抵扣（Hotspot Credit Decay）。另一种方法是将高频前缀复制到多个副本（Prefix Replication），以额外的显存占用换取更高的并发处理能力。
2. **周期性遥测滞后引发的「惊群效应」（Thundering Herd）**：如果路由器只依赖各副本每 $50\text{–}100\text{ ms}$ 上报一次的队列长度快照，当 $20$ 条共享同一前缀的突发请求在 $5\text{ ms}$ 内连续抵达网关时，路由器读到的始终是「副本 A 排队为 0」的同一份陈旧快照，于是将 $20$ 条请求全部派发至 A，迅速造成单点过载。
   - **本地乐观记账（Optimistic In-Flight Accounting）与异步校正**。路由器将请求 $i$ 分配给副本 $r$ 时，先更新本地负载估计，随后根据副本的实际反馈进行校正。
     $$\hat{Q}_{\text{prefill}, r} \leftarrow \hat{Q}_{\text{prefill}, r} + (N_{\text{blk}, i} - H_{r, i}), \qquad \hat{Q}_{\text{decode}, r} \leftarrow \hat{Q}_{\text{decode}, r} + \hat{N}_{\text{req}, i}.$$
     收到首个 token 的回执后，路由器扣除该请求的预计 Prefill 负载。收到 `EOS` 或定期上报的状态后，再校正剩余负载。即使 20 条请求在 5 ms 内连续到达，路由器在分配第二条请求时也能考虑第一条请求给 A 增加的负载。

   [![图 16.8　突发流量下的状态同步对照：仅靠周期性遥测快照会把 5 ms 内抵达的 20 条同前缀请求全部派往热点副本 A；启用本地乐观记账后，路由器派发即更新本地估计负荷并按首 token 与 EOS 回执校准，将流量平滑分摊。](../figures/inf-optimistic-accounting.svg)](../figures/inf-optimistic-accounting.svg)
3. **驱逐事件滞后导致的假命中（Stale Cache Hit）**。副本按最近最少使用策略（Least Recently Used，LRU）淘汰前缀块后，路由器可能尚未收到驱逐通知。此时路由器会高估缓存命中率，低估该副本处理新请求所需的时间。可以缩短事件上报延迟，并在滑动窗口内比较预计命中率与实际命中率。若偏差持续存在，可降低该副本的命中抵扣或刷新索引。

---

## 16.3 P/D 分离部署

§16.1 和 §16.2 都假设每个实例同时承担 Prefill 和 Decode，这种部署方式称为**同部署**（Colocation）。Prefill 通常需要较高的计算吞吐量，而小批量 Decode 往往受显存带宽限制。分块预填充可以缩短每次 Prefill 占用 GPU 的时间，但若长输入请求持续到达，频繁的混合计算仍可能使 TPOT 超过目标值。

**DistServe** 由此提出了**P/D 分离部署**（Prefill/Decode Disaggregation）：把集群划分为物理隔离的 **Prefill 实例池**（P 池）与 **Decode 实例池**（D 池），各自分配独立的 GPU 与并行策略，在两阶段之间经高速网络交接 KV Cache。[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

### 比较同部署与 P/D 分离

在进入容量核算之前，从调度干扰、并行拓扑、KV 交接开销与队列形态四个维度，对照分块同部署与 P/D 分离部署的差异：

| 对比维度 | 分块同部署（含 Chunked Prefill） | P/D 分离部署（Disaggregated） |
| --- | --- | --- |
| **阶段间的调度干扰** | 分块可以缩短单次 Prefill 对 Decode 的影响，持续混批仍可能增加平均输出间隔 | 两个阶段使用独立的 GPU，Prefill 不再直接占用 Decode 的计算时间，但 KV 交接仍可能影响延迟 |
| **并行方式自由度** | 耦合：P/D 通常共用同一套 TP/PP/EP | **解耦**：P 端可按 TTFT 选最优并行度，D 端可按大 Batch 与 KV 容量独立选并行度（MoE 架构下收益尤大） |
| **KV 交接开销** | 零跨实例传输（KV 原地驻留） | **新增核心成本**：每条请求须将未命中 KV 从 P 池搬运至 D 池，消耗网络带宽与交接延迟 |
| **队列与资源分配** | 两个阶段共享资源，调度器可随负载变化调整每步的计算量 | 两个实例池分别排队。若实例配比与实际负载不匹配，一个池可能出现积压，另一个池仍有空闲容量 |

[![图 16.9　相同 16-GPU 预算下的分块同部署与 P/D 分离部署对比。同部署零跨机 KV 传输且无资源池碎片，但步长与并行拓扑受耦合制约；P/D 分离消除两个阶段对同一组 GPU 的调度竞争，同时引入 KV 交接通道与双端独立队列。](../figures/inf-pd-disagg.svg)](../figures/inf-pd-disagg.svg)

---

### KV 交接的传输量

P/D 分离能否带来净收益，首先取决于 KV 交接本身是否会成为新的性能瓶颈。估算单条请求的 KV 交接耗时，不能仅按「理论字节数 ÷ 网卡标称速率」粗算，需要依次核对以下四项：

#### 实际传输字节

沿用 §16.2 的单 token 逻辑 KV 字节公式 $b_{\text{tok}} = N_{\text{layer}} \cdot h_{kv} \cdot (d_k + d_v) \cdot b_{\text{kv}}$，每条请求需从 P 传往 D 的逻辑字节数为 $B_{\text{KV,logic}} = L_{\text{xfer}} \cdot b_{\text{tok}}$。但实际走线的物理载荷 $B_{\text{KV,actual}}$ 还须叠加页块对齐、缩放元数据与跨网复制修正：

$$B_{\text{KV,actual}} = \kappa_{\text{rep}} \cdot \left(\left\lceil \frac{L_{\text{xfer}}}{S_{\text{blk}}} \right\rceil S_{\text{blk}}\right) \cdot b_{\text{tok}} + B_{\text{meta}}, \qquad \kappa_{\text{rep}} = \left\lceil \frac{\text{TP}_D}{h_{kv}} \right\rceil\;\text{（未做目标节点内二级广播时）}.$$

逐项核对四个修正项的工程含义：

- **前缀命中扣减**：$L_{\text{xfer}}$ 只计入**未被 D 端前缀缓存命中**的新增 token 数，而非整条 Prompt 长度。
- **页块取整与量化元数据**：按页块（如 $S_{\text{blk}} = 16$ 或 $64$ tokens）对齐搬运时，发送长度向上取整至整块；若采用 FP8 KV Cache，$b_{\text{kv}}$ 从 $2\text{ B}$ 降至 $1\text{ B}$，总载荷减半，并附加量化缩放因子（scale）元数据 $B_{\text{meta}}$。
- **模型架构压缩（MLA）**：采用 **MLA**（Multi-Head Latent Attention，多头潜在注意力，如 DeepSeek 系列）的模型只需交接低秩压缩后的联合潜向量（维度 $d_c$）及解耦位置键向量（维度 $d_R$），其单 token 逻辑 KV 字节改写为：
  $$b_{\text{tok}}^{\text{MLA}} = N_{\text{layer}} \cdot (d_c + d_R) \cdot b_{\text{kv}}.$$
  以 61 层、$d_c = 512$、$d_R = 64$、BF16（$b_{\text{kv}} = 2\text{ B}$）为例，$b_{\text{tok}}^{\text{MLA}} = 61 \times 576 \times 2\text{ B} \approx \mathbf{68.6\text{ KiB/token}}$（FP8 下仅 $\mathbf{34.3\text{ KiB/token}}$），较同体量标准 GQA 压缩数倍至一个数量级（见[第 4 章 MLA 架构](attention-variants.md)）。
- **GQA 复制放大（$\kappa_{\text{rep}}$）**：当目标 D 实例的张量并行度大于 KV 头数（$\text{TP}_D > h_{kv}$）时，同一份 KV 头必须在多个 D rank 上保存副本；若传输层未先单播到目标节点再经机内 NVLink 广播，跨网发送的物理字节会按 $\kappa_{\text{rep}} = \lceil \text{TP}_D / h_{kv} \rceil$ 成倍放大。

#### 有效带宽与拓扑约束

继续沿用 §16.2 的 **Llama-3 70B BF16**（`TP=4`，$320\text{ KiB/token}$）参照实例，核对一条 $L_{\text{xfer}} = 4096$ token 请求的 KV 交接（总逻辑体积 $4096 \times 320\text{ KiB} = 1{,}280\text{ MiB} = 1.25\text{ GiB} \approx \mathbf{1.342\text{ GB}}$；`TP=4` 对齐映射下每张卡只需负责 $1/4$，即 **$320\text{ MiB} \approx 335.5\text{ MB}$**）：

| 物理互联路径 | 单卡单向有效带宽（实例 4 卡聚合） | 单请求空载纯传输耗时 | 叠加握手/排队后估计 | 相对 800 ms TTFT 占比 |
| --- | ---: | ---: | ---: | ---: |
| **同机 NVLink / NVSwitch**（如 8×H100 内 4P+4D） | $300\text{ GB/s}$（$1{,}200\text{ GB/s}$） | **$1.12\text{ ms}$** | $\sim 2.1\text{ ms}$ | $< 0.3\%$（占比较低） |
| **跨机每卡 400 Gbps RDMA**（4 条 Rail 并行直传） | $40\text{ GB/s}$（$160\text{ GB/s}$） | **$8.39\text{ ms}$** | $\sim 10.4\text{ ms}$ | $\sim 1.3\%$（占比较低） |
| **跨机单条共享 100 Gbps NIC**（无多轨并行） | 共享共 $10\text{ GB/s}$ | **$134.2\text{ ms}$** | $> 150\text{ ms}$ | $> 18\%$（占比较高） |

不同物理拓扑的传输延迟相差可达 **两个数量级**。在大规模多机架集群中，如果路由器把机架 1 的 P 实例配给跨**脊交换机（Spine Switch，叶脊数据中心网络的上层汇聚交换机）**甚至跨可用区的 D 实例，拥塞与多跳延迟会显著抵消分离部署的收益。为此，**[NVIDIA Dynamo 拓扑感知 KV 传输](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/topology-aware-kv-transfer)** 提供了显式的拓扑约束机制：

- 各推理工作节点通过运行时配置上报自身所属的物理拓扑域标签（如 NVSwitch 域、机架块、Kubernetes 集群拓扑编排分组 Grove 或可用区）；
- 当路由器为请求选定一个 P 实例后，自动提取该 P 实例的拓扑域元数据并生成路由约束，在下发至 D 池选实例时执行**硬过滤（`required`：严格禁止跨域交接）**或**软偏置（`preferred`：通过可调权重优先选择同域 D 实例）**；同时将 KV 拉取提示（KV fetch hints）也限定在目标工作节点的低延迟本地拓扑域内。

#### 传输排队与逐层流水

上表给出的 $8.39\text{ ms}$ 是**空载直达**时间。一旦多条长请求同时完成 Prefill 并通过同一对网卡传输 KV，真实交接耗时还要叠加启动注册开销 $\alpha_{\text{xfer}}$ 与链路排队等待 $W_{\text{link}}$：

$$T_{\text{xfer}} = \alpha_{\text{xfer}} + W_{\text{link}} + \frac{B_{\text{KV,actual}}}{\text{BW}_{\text{eff}}}.$$

工程上普遍采用**逐层异步流水交接**（Layer-wise Pipelined KV Transfer）来隐藏单条请求的传输延迟：P 实例每算完第 $\ell$ 层注意力，就立刻借助 **NIXL**（NVIDIA Inference Xfer Library，面向推理 KV 搬运的高性能点对点传输库）与 **GPUDirect RDMA**（绕过 CPU 主机内存、由网卡直接读写 GPU HBM 的远程直接内存访问技术），异步将该层 KV 推送至目标 D 实例预分配的页块中，与第 $\ell+1$ 层的 GPU 计算重叠。

[![图 16.10　整段算完再传与逐层异步流水交接的时间线对照。当链路快于计算时，前 N-1 层的传输与后续计算重叠，只有最后一层的传输增加总耗时；当链路慢于计算时，后层 KV 在网卡持续积压并退化为带宽暴露。](../figures/inf-layerwise-kv-pipeline.svg)](../figures/inf-layerwise-kv-pipeline.svg)

记单层 Prefill 计算时间为 $t_{P,\ell}$，单层 KV 传输时间为 $t_{\text{xfer},\ell} = B_{\text{KV,actual}} / (N_{\text{layer}} \cdot \text{BW}_{\text{eff}})$，则逐层流水后未被计算覆盖的交接耗时为：

$$T_{\text{xfer,exposed}} \approx \alpha_{\text{xfer}} + W_{\text{link}} + \begin{cases} t_{\text{xfer},\ell}, & t_{\text{xfer},\ell} \le t_{P,\ell}\;\text{（前 } N_{\text{layer}}-1 \text{ 层完全隐藏）}, \\[4pt] N_{\text{layer}}\,t_{\text{xfer},\ell} - (N_{\text{layer}}-1)\,t_{P,\ell}, & t_{\text{xfer},\ell} > t_{P,\ell}\;\text{（网络传输慢于计算，退化为带宽暴露）}. \end{cases}$$

代入上例（80 层、$250\text{ ms}$ Prefill、$160\text{ GB/s}$ 跨机 4 路 RDMA）：单层计算 $t_{P,\ell} = 250 / 80 = 3.125\text{ ms}$，远大于单层传输 $t_{\text{xfer},\ell} = 8.39 / 80 = 0.105\text{ ms}$，因此前 79 层的传输可与后续计算重叠，仅暴露最后一层的 $0.105\text{ ms}$ 尾传输。需要注意，逐层流水只能隐藏单条请求的传输延迟，并不会减少集群总带宽需求——每秒总交接流量 $\lambda \cdot \bar{B}_{\text{KV,actual}}$ 仍须低于网卡有效带宽，否则链路排队 $W_{\text{link}}$ 会迅速累积并反压上游。

#### 异构分片重排

当 P 实例与 D 实例采用相同 TP 与内存布局时，各 rank 之间是一对一连续显存块直传（`P_rank_i → D_rank_i`）。P/D 分离的另一项优势是**允许 P 与 D 采用异构并行**（例如 P 用 `TP=4`，D 用 `TP=8` 或 `TP=2`，或 P 用 `PP=2, TP=2` 而 D 用 `TP=4`）：

- **P(`TP=4`) → D(`TP=8`)（$h_{kv} = 8$）**：每张 P 卡持有 $2$ 个 KV 头，需分别拆发给 $2$ 张不同的 D 卡（各接收 $1$ 个 KV 头），连接数翻倍、单次 RDMA 报文长度减半；若在发送前张量按 `[token, head, dim]` 交错存放，还需在发送端做一次 GPU 内存重排（repack）或发起大量分散写（scatter-gather），拉高拷贝与控制面开销。
- **P(`TP=4`) → D(`TP=16`)（$\text{TP}_D > h_{kv} = 8$）**：D 端每两张卡需共享同一份 KV 头副本，物理跨网字节直接从 $1.342\text{ GB}$ 翻倍至 $2.684\text{ GB}$（除非先单播进目标节点再经机内 NVLink 广播）。
- **PP 异构（层切分不同）**：P 的不同流水级持有不同层子集，传输控制器需建立「层号 × KV 头区间 × 页块索引」的映射表，确保 D 端收齐全部层与全部块后才允许进入 Decode 队列。

[![图 16.11　8 个 KV 头在异构 TP 下的分片重排对照：TP4→TP8 按头拆发、跨网字节不变但连接翻倍；TP4→TP16 因目标 TP 大于 KV 头数须复制副本，跨网字节是否翻倍取决于副本是否分别跨网直发。](../figures/inf-hetero-tp-sharding.svg)](../figures/inf-hetero-tp-sharding.svg)

---

### P:D 容量规划

部署 P/D 分离时，不能仅凭经验设定「1P:2D」或「2P:1D」等固定比例，而应按以下四个步骤完成容量规划与核验：

#### 实测 P/D 服务率

选择 P 实例和 D 实例的 GPU 数量（分别记为 $g_P$ 和 $g_D$）时，先确认模型权重能放入显存，再检查延迟预算。空载 Prefill 耗时应低于 $\tau_{\text{TTFT}}$，为排队和传输预留时间。目标批大小下的 Decode 单步耗时也应低于 $\tau_{\text{TPOT}}$。然后在目标硬件上，按线上请求的长度分布测量以下两项服务率。

- **单 P 实例稳态服务率 $\mu_P$**（单位：req/s，对应目标平均未命中输入长度 $\bar{L}_{\text{in}}$）；
- **单 D 实例稳态服务率 $\mu_D$**（每秒生成的 Decode token 数，单位为 token/s；除以每请求平均解码步数 $\bar{L}_{\text{out}} - 1$ 即可折算为请求级服务率 $\mu_{D,\text{req}} = \mu_D / (\bar{L}_{\text{out}} - 1)$）。

> **测量约束**：每更换一次卡数、TP/PP/EP 拓扑、量化精度或上下文分布，都应重新实测 $\mu_P$、$\mu_D$ 与单位 KV 字节数 $b_{\text{tok}}$，不宜沿用旧拓扑的数值做线性外推。

#### 计算 P:D 配比

设集群目标到达率为 $\lambda$（req/s）。定义 P 池与 D 池的**稳态平均利用率**分别为：

$$\rho_P = \frac{\lambda}{N_P \cdot \mu_P}, \qquad \rho_D = \frac{\lambda \cdot (\bar{L}_{\text{out}} - 1)}{N_D \cdot \mu_D} = \frac{\lambda}{N_D \cdot \mu_{D,\text{req}}}.$$

当到达率刚好等于处理能力时，突发请求留下的积压很难消退。先为两池各选一个利用率上限 $\rho_{P,\max},\rho_{D,\max}$，把上式移项，实例数向上取整。最后一项是忽略取整、两池同时达到各自上限时的比例。利用率上限要靠负载回放校准。

$$N_P \ge \left\lceil \frac{\lambda}{\rho_{P,\max} \cdot \mu_P} \right\rceil, \qquad N_D \ge \left\lceil \frac{\lambda \cdot (\bar{L}_{\text{out}} - 1)}{\rho_{D,\max} \cdot \mu_D} \right\rceil, \qquad \frac{N_P}{N_D} \approx \frac{\mu_{D,\text{req}} / \rho_{P,\max}}{\mu_P / \rho_{D,\max}}.$$

若总 GPU 预算固定为 $G_{\text{total}}$，还受限于总卡数约束 $N_P \cdot g_P + N_D \cdot g_D \le G_{\text{total}}$，集群稳态上限由两池较小者决定：$\lambda_{\max} = \min(N_P \rho_{P,\max} \mu_P,\; N_D \rho_{D,\max} \mu_{D,\text{req}})$。

#### 核对 KV 显存容量

一条请求在 D 池停留多久，就要为它保留多久的 KV。设请求 $i$ 占用页块的时间为 $T_i$，从分配到释放计时。稳态下由利特尔法则，单台 D 的平均在途数为 $\bar B_D=(\lambda/N_D)\mathbb E[T_i]$。在忽略交接和回收延迟的简化模型中，$T_i=(L_{\text{out},i}-1)\,\text{TPOT}_i$。先逐条相乘再平均，才会保留长输出往往也更慢的影响。

估算每条在途请求的平均显存占用时，需要考虑不同请求的停留时间。假设短请求占 1 页、停留 1 秒，长请求占 9 页、停留 3 秒，两类请求各有一条。按请求平均得到 5 页。按占用时间平均却是 $(1\times1+9\times3)/(1+3)=7$ 页。长请求占用页块的时间更长，因此在随机采样时更容易被观测到。

一般地，若 $m_i(t)$ 是请求在时刻 $t$ 占用的字节数，每条请求先累计字节秒，再乘每秒到达数，就得到平均占用。离散采样时把每次占用乘采样间隔再相加。共享前缀页只算一次，还要单列空闲时保留的缓存。真实准入需要检查峰值和空闲页的时间序列。

下例长度固定，解码间隔近似恒定。我们用 $\bar L_{\text{active}}\approx L_{\text{in}}+L_{\text{out}}/2$ 近似平均上下文长度，用 $\gamma$ 留出余量，先做一次粗筛。

$$\gamma \cdot \bar{B}_D \cdot \bar{L}_{\text{active}} \cdot b_{\text{tok}} \le M_{\text{KV,avail}}^{(D)}.$$

若该不等式不成立，说明 D 池处于**显存容量受限（KV-Capacity-Bound）**，必须增加 $N_D$、增大 $g_D$（用更大 TP 摊薄权重并扩容 KV 池）或开启 FP8 KV 量化。

#### 核对链路带宽容量

设集群稳态总交接流量为 $\Phi_{\text{KV}} = \lambda \cdot \bar{B}_{\text{KV,actual}}$（GB/s）。为避免跨机网络排队拖长交接，每台 P 实例的出口有效带宽 $\text{BW}_{\text{out}}^{(P)}$ 与每台 D 实例的入口有效带宽 $\text{BW}_{\text{in}}^{(D)}$ 均应控制在安全利用率（如 $\le 70\%$）以内：

$$\frac{\lambda}{N_P} \cdot \bar{B}_{\text{KV,actual}} \le 0.70 \cdot \text{BW}_{\text{out}}^{(P)}, \qquad \frac{\lambda}{N_D} \cdot \bar{B}_{\text{KV,actual}} \le 0.70 \cdot \text{BW}_{\text{in}}^{(D)}.$$

[![图 16.12　P/D 分离四步容量规划流程与三项容量约束。从实测服务率出发，依次完成安全利用率配比、利特尔法则 KV 显存核验与出入链路带宽核验；下方标出 M/G/c 队列的利用率拐点及各项约束未满足时的调整手段。](../figures/inf-pd-capacity-pipeline.svg)](../figures/inf-pd-capacity-pipeline.svg)

---

### 两组负载对照

在 16 张 GPU 的固定预算下，分别估算两组负载的 Prefill 和 Decode 处理能力。两个阶段中服务率较低的一方决定了系统的吞吐上限。以下耗时均为教学假设，估算结果用于确定压测的初始到达率。

- **统一硬件预算与模型**：**16 张 80 GiB H100 SXM**（2 节点 × 8 卡，单卡有效 HBM 带宽 $\text{BW}_{\text{HBM,eff}} \approx 2.4\text{ TB/s}$，机内 NVLink，跨机每卡 400 Gbps RDMA）；部署 Llama-3 70B BF16，单实例固定 `TP=4`（每卡权重 $M_{\text{weight,gpu}} = 32.6\text{ GiB} \approx 35.0\text{ GB}$，单卡可用 KV 池 $34.0\text{ GiB}$——代入 §16.1 页块式在 $S_{\text{blk}}=16$、$b_{\text{tok,gpu}} = 80\text{ KiB}$ 下可存 $27{,}852$ 块，单实例总 KV 池 $M_{\text{KV,avail}} = \mathbf{136\text{ GiB}}$；整集群共 **4 个 4-卡实例**；单实例 4 路并行 RDMA 聚合有效带宽 $160\text{ GB/s}$）。
- **单实例性能假设**。对于同一硬件上的 `TP=4` 实例，纯 Prefill(4096) $= 250\text{ ms}$（$\mu_P = 4.00\text{ req/s}$）；纯 Prefill(512) $= 32\text{ ms}$（$\mu_P = 31.25\text{ req/s}$）。纯 Decode 单步耗时由「权重读取 + 全批 KV 读取 + TP4 AllReduce 与内核开销」构成：
  $$t_{\text{decode}}(B_D, \bar{L}_{\text{active}}) \approx \frac{M_{\text{weight,gpu}} + B_D \cdot \bar{L}_{\text{active}} \cdot b_{\text{tok,gpu}}}{\text{BW}_{\text{HBM,eff}}} + t_{\text{comm+overhead}}.$$
  这里的 $B_D$ 表示每次迭代实际参与解码的序列数。假设每条序列每步生成一个 token，已完成的请求由新请求及时替补，使批大小保持不变。

#### 长输入短输出

- **负载规格（组 A）**：输入 $L_{\text{in}} = 4096$ tokens，输出 $L_{\text{out}} = 128$ tokens（解码步数 $L_{\text{out}} - 1 = 127$，平均在途长度 $\bar{L}_{\text{active}} = 4096 + 64 = 4160$ tokens）。
- **统一 SLO 目标**：$\text{TTFT} \le 800\text{ ms}$ 且 $\text{TPOT} \le 35\text{ ms}$，要求**达标率 $\ge 90\%$**。
- **P/D 容量核算**：
  - 单 P 服务率：$\mu_P^{(A)} = 4.00\text{ req/s}$；
  - 单 D 服务率：纯 Decode 在 $B_D = 48$、$\bar{L}_{\text{active}} = 4160$ 下，代入步长模型得权重读 $35.0 / 2400 = 14.6\text{ ms}$、KV 读 $48 \times 4160 \times 80\text{ KiB} / 2400\text{ GB/s} \approx 6.8\text{ ms}$、加通信与内核开销 $\sim 6.6\text{ ms}$，合计步长 **$28.0\text{ ms}$**（低于 35 ms 的 TPOT 上限），故 $\mu_D^{(A)} = 48 / 0.028 = 1{,}714\text{ out-tok/s}$，折合请求率 $\mu_{D,\text{req}}^{(A)} = 1{,}714 / 127 = \mathbf{13.50\text{ req/s}}$；
  - **最优 P:D 比**：$13.50 / 4.00 = 3.38 : 1$ → 在 4 个实例预算下配为 **3P : 1D**（P 池上限 $12.00\text{ req/s}$，D 池上限 $13.50\text{ req/s}$，两池容量较为均衡；按 $\rho_{\max} = 0.80$ 利用率试压约 $9.6\text{ req/s}$）；
  - **KV 显存核验**：由利特尔法则，单台 D 满载时平均在途数 $\bar{B}_D = 13.50 \times 127 \times 0.028 = 48$ 条，单条平均占 $4160 \times 320\text{ KiB} = 1.27\text{ GiB/req}$，合计 $60.9\text{ GiB}$（叠加 $\gamma = 1.3$ 安全系数为 $79.2\text{ GiB} \le 136\text{ GiB}$，显存充足）；
  - **链路容量核验**：1 台 D 满载接收 $13.50 \times 1.342 = 18.1\text{ GB/s}$，占 4 路并行 RDMA 入口带宽 $160\text{ GB/s}$ 的 **$11.3\%$**（带宽余量充足）。
  - **分块同部署的容量估算**。假设每步处理一个大小为 $C=256$ 的 Prefill 分块，混合迭代耗时为 $t_{\text{step}}=30\text{ ms}$，低于 35 ms 的 TPOT 上限。处理 4096 个输入 token 需要 $k=16$ 步，即使无需排队，TTFT 也达到 480 ms。单实例的 Prefill 吞吐上限为
    $$\mu_{P,\text{coloc}}^{\max} = \frac{1}{t_{\text{step}}} \cdot \frac{C}{L_{\text{in}}} = \frac{1}{0.030\text{ s}} \cdot \frac{256}{4096} = \mathbf{2.08\text{ req/s}},$$
    四个实例的 Prefill 总服务率为 $4/(16\times0.030)\approx8.33$ 条/秒。每完成一次 Prefill，还需执行 127 步 Decode。因此，每个实例在一次混合迭代中平均需要为 $127/16\approx7.94$ 条序列各生成一个 token。若处理一个输入分块和约 8 条解码序列的总耗时仍为 30 ms，则可将初始压测到达率设为 $8.33\times0.8\approx6.67$ 条/秒。

#### 短输入长输出

- **负载规格（组 B）**：输入 $L_{\text{in}} = 512$ tokens，输出 $L_{\text{out}} = 1024$ tokens（解码步数 $L_{\text{out}} - 1 = 1023$，平均在途长度 $\bar{L}_{\text{active}} = 512 + 512 = 1024$ tokens）。
- **统一 SLO 目标**：$\text{TTFT} \le 300\text{ ms}$ 且 $\text{TPOT} \le 25\text{ ms}$，要求**达标率 $\ge 90\%$**。
- **P/D 容量核算**：
  - 单 P 服务率：$\mu_P^{(B)} = 31.25\text{ req/s}$；
  - 单 D 服务率：上下文较短（$\bar{L}_{\text{active}} = 1024$ token），纯 Decode 在 $B_D = 64$ 并发下权重读 $14.6\text{ ms}$、KV 读仅 $2.2\text{ ms}$、加通信与内核开销 $\sim 4.2\text{ ms}$，步长仅 **$21.0\text{ ms}$**（低于 25 ms 的 TPOT 上限），故 $\mu_D^{(B)} = 64 / 0.021 = 3{,}048\text{ out-tok/s}$，折合请求率 $\mu_{D,\text{req}}^{(B)} = 3{,}048 / 1023 = \mathbf{2.98\text{ req/s}}$；
  - **最优 P:D 比**：$2.98 / 31.25 = \mathbf{0.095 : 1}$（理论约 **1P : 10.5D**）；
  - **KV 显存与链路核验**：64 条并发仅占 $20.0\text{ GiB} \ll 136\text{ GiB}$；单条 512-token KV 仅 $160\text{ MiB} \approx 0.168\text{ GB}$，传输约 $1\text{–}2\text{ ms}$，显存与带宽均留有充足余量。

采用 1P:3D 时，单个 P 实例每秒可完成 31.25 条请求的预填充，三个 D 实例合计每秒只能完成 $3\times64/(0.021\times1023)\approx8.94$ 条请求的解码。系统吞吐量受 D 池限制。当 D 池满载时，P 池利用率仅为 $8.94/31.25\approx28.6\%$。若再将一个 D 实例改为 P 实例，解码能力将进一步下降。

下表列出四个实例的三种分配方案。运行本章实验脚本，输出的最后六行分别给出各方案的吞吐上限和按上限的 80% 选取的初始压测到达率。单位均为请求/秒。

| 实例配比 | A 吞吐上限 | A 初始到达率 | B 吞吐上限 | B 初始到达率 |
| --- | ---: | ---: | ---: | ---: |
| 1P:3D | 4.00 | 3.20 | 8.94 | 7.15 |
| 2P:2D | 8.00 | 6.40 | 5.96 | 4.77 |
| 3P:1D | 12.00 | 9.60 | 2.98 | 2.38 |

再考虑四个实例均采用分块同部署的情况。假设一次混合迭代耗时 22.5 ms，可同时为 64 条序列各生成一个 token，并处理一个 128-token 的输入分块。每条请求需要 4 个输入分块和 1023 步解码。由此可得单个实例在两个阶段的处理能力。

- Prefill 每秒最多处理 $1/(4\times0.0225)\approx11.11$ 条请求。
- Decode 每秒最多处理 $64/(1023\times0.0225)\approx2.78$ 条请求。

在这一负载下，平均每四步处理一个输入分块即可满足解码所需的输入速率。若保守地按每步 22.5 ms 估算，四个实例合计每秒可处理约 11.12 条请求，初始压测到达率取 8.90 条/秒。

[![图 16.13　固定 16 卡（4 实例）下两类负载的 P/D 池服务率匹配对照。长输入短输出下 3P:1D 两池接近平衡；短输入长输出下 1P:3D 受限于 3D 较慢池（8.94 req/s），此时 P 实例的利用率约为 28.6%。](../figures/inf-pd-two-workloads.svg)](../figures/inf-pd-two-workloads.svg)

#### 从估算到上线容量

根据上述估算，A 组可优先测试 P/D 分离，B 组可优先测试分块同部署。两种方案能否达到 90% 的达标率，还需要通过请求回放验证。§16.1 的实验表明，即使服务率和平均到达率相同，仅改变请求的到达间隔，10 条请求中的达标数就可能从 10 降至 1。

1. **保留请求的到达规律**。在两个方案中按相同顺序回放请求，保持到达间隔、输入输出长度和共享前缀一致。分别测试冷缓存和缓存预热后的表现。每条请求都应按计划时刻发出。如果等待上一条完成后再发送，响应较慢的系统实际承受的负载会更低。
2. **逐条判断是否达标**。在初始到达率的基础上，分别提高和降低请求到达率，记录每条请求的提交时间、各 token 的到达时间和最终状态。分别统计 TTFT 和 TPOT 的 P95，无法判断同一条请求是否同时满足两个目标。例如，100 条已完成的请求中，若 TTFT 和 TPOT 各有 6 条超标，且两组超标请求完全重合，则有 94 条达标。若两组没有重合，则只有 88 条达标。
3. **检查能否持续。** 假如 100 秒提交 960 条，有 870 条按时完成，达标率为 90.625%，达标吞吐为 8.7 条/秒。若每次延长窗口，队列和排空时间都在增长，9.6 条/秒仍不可持续。重复回放，报告稳定通过的最高测试点和相邻失败点，同时记录 KV 峰值、抢占次数和链路流量。

---



## 16.4 MoE 推理通信

前面三节讨论了稠密模型的请求调度、路由、KV 交接与容量规划。混合专家模型（Mixture of Experts，MoE）还需要在每个 MoE 层为 token 选择专家。当选中的专家分布在不同 GPU 上时，系统需要跨卡传输输入向量和专家计算结果。这部分通信会影响 Prefill 和 Decode 的服务率，进而影响实例配比。

### KV 交接与 MoE 激活通信

先明确推理系统中两类跨卡通信的边界：

| 对比维度 | 阶段间 KV 交接（§16.3） | MoE 层内专家通信（§16.4） |
| --- | --- | --- |
| **发生位置与频次** | 每条请求在 P → D 阶段交界处发生 **1 次**（单向） | **每一个跨卡 MoE 层、每一个前向步**发生 **2 次**（`dispatch` 去程 + `combine` 回程）；60 个这样的层每步有 **120 个逻辑通信阶段**，同批 token 共享 |
| **传输对象与量级** | 整条 Prompt 的历史 K/V 状态（单请求数百 MiB 至数 GiB） | 当前步活跃 token 的隐藏激活向量（Prefill 步每卡数十至数百 MB；Decode 步每卡仅数十 KiB 至数 MB） |
| **路由主体** | 集群入口的**请求路由器**（按请求选 P/D 服务实例） | 模型每层内部的**专家路由器**（按 token 选 Top-$k$ 专家） |
| **受影响的核心指标** | 主要影响 **TTFT**（或首步解码启动）及 P/D 池间链路总容量 | 直接落在每层关键路径上，同时决定 Prefill 步长（**TTFT**）与每一步 Decode 耗时（**ITL / TPOT**） |

---

### Dispatch、专家计算与 Combine

承接[第 3 章的专家派发与合并](moe.md#把输入按专家排好再合回原位)与[第 9 章专家并行（EP）](expert-parallel.md#91-ep-与-etp-的切分逻辑)，假设模型在推理集群中开启专家并行（例如 $256$ 个路由专家均分到 $\text{EP} = 32$ 张 GPU 上，每卡托管 $8$ 个专家）。在单个 MoE 层的一次前向步中，某张卡本地持有 $N_{\text{tok}}$ 个待算 token 的隐藏向量 $X \in \mathbb{R}^{N_{\text{tok}} \times H}$，专家路由器为每个 token $t$ 选出 Top-$k$ 个目标专家集合 $\mathcal{E}(t)$ 及其归一化门控权重 $\{g_{t,j}\}_{j \in \mathcal{E}(t)}$，数据按以下三个步骤流转：

1. **Dispatch（派发）**：将每个 token 的隐藏向量 $x_t \in \mathbb{R}^{H}$ 连同目标专家编号与源位置索引，经全互连/点对点通信发往对应专家所在的 EP rank。为减少传输量，部分 MoE 推理系统在 Dispatch 前将激活量化为 **FP8**（$b_{\text{disp}} = 1\text{ B/元素}$）并随包携带分块缩放因子。
   - **按目标 rank 去重**。若一个 token 选中的两个专家位于同一远端 rank，发送端只需传输一份隐藏向量 $x_t$ 和两条路由索引。接收端将向量展开为形状 $[2,H]$ 的输入，分别交给两个专家。去重减少了传输量，两个专家仍需各自执行计算。
2. **专家计算（Grouped GEMM）**。每张 GPU 按本地专家 ID 对收到的 token 重排（permute）。不同专家收到的 token 数可能不同。分组矩阵乘（Grouped GEMM）可以在一次内核调用中处理多个不同批大小的矩阵乘法，减少逐个启动内核的开销。若某个专家收到的 token 远多于其他专家，其所在的 GPU 可能最晚完成计算（Straggler），其他 GPU 便需等待它返回结果。
3. **Combine（回传与加权合并）**：各专家算出的输出向量 $E_j(x_t)$ 沿反向路径传回原 token 所属的源卡，源卡按路由器门控权重加权求和还原出输出行 $y_t \in \mathbb{R}^H$：
   $$y_t = \sum_{j \in \mathcal{E}(t)} g_{t,j} \cdot E_j(x_t).$$
   为避免低精度累加引入数值漂移，Combine 阶段通常以 **BF16**（$b_{\text{comb}} = 2\text{ B/元素}$）回传并在寄存器/累加器中以 FP32 累加。

考虑同一张源 GPU 上的 4 个 token，每个 token 选择两个远端专家。专家 A、B 部署在 R1 上，专家 C、D 部署在 R2 上。假设发送端按目标 GPU 去重，暂不计路由索引和量化尺度的传输开销。

| 四次选择 | 发给 R1、R2 的向量数 | R1、R2 各处理多少个专家输入 | 单卡最大专家输入数 |
| --- | --- | --- | ---: |
| 每次都选 A、C | 4，4 | 4，4 | 4 |
| 每次都选 A、B | 4，0 | 8，0 | 8 |
| 前两次选 A、B，后两次选 C、D | 2，2 | 4，4 | 4 |

与第一种情况相比，第二种情况的派发字节数减半，但负载最高的 GPU 需要处理的专家输入数翻倍。第三种情况的派发量与第二种相同，两张 GPU 的计算负载却更均衡。

这三种情况对应模型产生的不同路由结果。若要改善负载均衡，可以根据各专家收到的 token 数调整专家在 GPU 上的分布，同时保留模型为每个 token 选定的专家。若每个向量包含 4096 个 FP8 元素，第一种情况的派发净载荷为 32 KiB，后两种各为 16 KiB。回传量还取决于目标 GPU 是否先进行局部加权合并。

若派发、专家计算与回传依次执行，专家计算阶段的耗时取决于最晚完成的 GPU。若三个阶段部分重叠，估算整层耗时时还需扣除重叠时间。测量各阶段应采用一致的起止边界，避免重复计入同步等待。

$$T_{\text{MoE,layer}} = T_{\text{dispatch}} + \max_{r \in \text{EP}} T_{\text{GEMM}, r} + T_{\text{combine}} - T_{\text{overlap}}.$$

> **测量边界**：评估 MoE 专家通信优化时，应测量上式对应的整段 **`dispatch → 专家计算 → combine`**（含路由布局统计、permute/unpermute 与最慢 rank 等待）；仅测量单次裸 RDMA 拷贝会遗漏布局重排、同步等待与 SM 资源竞争开销。

---

### DeepEP V1 双路径

一次跨卡通信耗时可以用经典的 $\alpha$–$\beta$ 模型建立直觉（该式仅刻画优化方向，真实耗时还受两端同步、路由偏斜与 SM 竞争影响）：

$$T_{\text{comm}} \approx \alpha_{\text{launch+sync}} + \frac{B_{\text{payload}}}{\beta_{\text{eff}}}.$$

其中 $\alpha_{\text{launch+sync}}$ 代表内核发射、元数据握手、多跳转发与全局屏障带来的**固定启动/同步延迟**，$B_{\text{payload}} / \beta_{\text{eff}}$ 代表有效载荷除以链路有效带宽得到的**带宽传输时间**。

先写出跨 $M_{\text{node}}$ 个节点（共 $\text{EP}$ 张卡）下，每张卡单步 Dispatch 通信载荷的一般表达式（均匀独立路由近似，忽略少量路由索引元数据）：

- **不做节点去重时，单卡出节点 RDMA 期望载荷**：每条 token 选 $k$ 个专家，平均有 $\frac{M_{\text{node}}-1}{M_{\text{node}}}$ 落在远端节点，故
  $$B_{\text{disp}}^{\text{raw}} = N_{\text{tok}} \cdot k \cdot \frac{M_{\text{node}} - 1}{M_{\text{node}}} \cdot H \cdot b_{\text{disp}}.$$
- **按目标节点去重时，单卡出节点 RDMA 期望载荷**：在 $M_{\text{node}}-1$ 个远端节点中，每个远端节点至少被 $k$ 选 $1$ 命中的概率为 $1 - (1 - 1/M_{\text{node}})^k$，因此每条 token 平均命中的不同远端节点数与净载荷为：
  $$E[M_{\text{remote}}] = (M_{\text{node}} - 1)\!\left[1 - \left(1 - \frac{1}{M_{\text{node}}}\right)^{k}\right], \qquad B_{\text{disp}}^{\text{dedup}} = N_{\text{tok}} \cdot E[M_{\text{remote}}] \cdot H \cdot b_{\text{disp}}.$$
  若 Combine 阶段先在远端节点内经机内 NVLink 局部归约再单份回传，将 $b_{\text{disp}}$ 换为 $b_{\text{comb}}$ 即得回程 RDMA 载荷 $B_{\text{comb}}^{\text{dedup}}$。
- **小批量点对点发往单张远端卡的平均消息大小**：$\text{EP}$ 张卡中有 $\text{EP}-1$ 张远端卡，每卡跨卡发出总载荷为 $N_{\text{tok}} k \frac{\text{EP}-1}{\text{EP}} H b_{\text{disp}}$，均摊到每张远端卡为：
  $$\bar{B}_{\text{peer}} = \frac{N_{\text{tok}} \cdot k \cdot H \cdot b_{\text{disp}}}{\text{EP}}.$$

将同一个大 MoE 模型代入上述公式，可以看出 **Prefill 步**与 **Decode 步**的通信瓶颈截然不同。以一个接近 DeepSeek-V3 尺度的 MoE 层为例：**隐藏维 $H = 7168$，Top-$k = 8$，跨 $M_{\text{node}} = 4$ 个节点部署 $\text{EP} = 32$（每节点 8 卡），机内 NVLink 单向有效带宽 $\sim 160\text{ GB/s}$，跨节点 RDMA 单向有效带宽 $\sim 45\text{ GB/s}$，FP8 派发（$b_{\text{disp}} = 1\text{ B}$）、BF16 回传（$b_{\text{comb}} = 2\text{ B}$）**：

- **场景一：Prefill 步（大批量，$N_{\text{tok}} = 4096$ tokens/卡）**
  - 不去重时，每条 token 平均有 $8 \times \frac{3}{4} = 6.0$ 份跨节点发往远端，出节点 RDMA 载荷达到 $B_{\text{disp}}^{\text{raw}} = 4096 \times 6.0 \times 7168 \times 1\text{ B} = \mathbf{176.16\text{ MB}}$（在 $45\text{ GB/s}$ 下需 **$3.91\text{ ms}$**），BF16 Combine 载荷达到 **$352.32\text{ MB}$**（需 **$7.83\text{ ms}$**）。
  - 启用按目标节点去重（跨机 RDMA 每远端节点只传 1 份，落地后由 $3.5\times$ 更宽的机内 NVLink 扇出分发）：代入上式得 $E[M_{\text{remote}}] = 3 \times (1 - 0.75^8) \approx \mathbf{2.70}$ 个远端节点，出节点 RDMA 净载荷降至 $B_{\text{disp}}^{\text{dedup}} = \mathbf{79.26\text{ MB}}$（$1.76\text{ ms}$），节点内局部归约后的回程 BF16 Combine 同步降至 **$158.52\text{ MB}$**（$3.52\text{ ms}$），**跨节点 RDMA 流量削减 $55.0\%$（$2.22\times$ 降幅）**。此时带宽项处于毫秒级，数十微秒的启动项 $\alpha$ 占比很小，属于典型的**带宽受限（Bandwidth-bound）**。
- **场景二：Decode 步（小批量，$N_{\text{tok}} = 64$ tokens/卡）**
  - 即便完全不去重，每卡全部逻辑 Dispatch 载荷（含 $1/32$ 本地自留）也只有 $64 \times 8 \times 7168 \times 1\text{ B} = \mathbf{3.67\text{ MB}}$，其中实际跨卡发往 31 张远端卡的载荷为 $3.67 \times \frac{31}{32} = \mathbf{3.56\text{ MB}}$（理想带宽耗时仅 $79.0\;\mu\text{s}$）；代入 $\bar{B}_{\text{peer}}$ 公式，发往每张远端对端卡的平均消息只有 **$114.7\text{ KB}$**（若并发更小如 $N_{\text{tok}} = 16$，每对端仅 **$28.7\text{ KB}$**）。
  - 此时如果沿用「先同步元数据通知布局 → 跨机 RDMA 落地 → 机内 NVLink 二跳转发」的多阶段流程，每层固定启动、CPU 代理唤醒与多跳屏障延迟 $\alpha$ 通常达到 $200\text{–}400\;\mu\text{s}$，远超载荷传输本身，属于典型的**启动与同步延迟受限（Latency-bound）**。

正是这两类截然不同的通信特征，对应了 **DeepEP V1** 中的两条通信路径——**Normal**（高吞吐路径）与 **Low-Latency**（低延迟路径）：[DeepEP V1](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md)

[![图 16.14　MoE 层内 dispatch → 专家 GEMM → combine 数据流与 DeepEP V1 双路径对照。Normal 路径靠跨机去重与 RDMA→NVLink 分级转发提高大批量带宽利用率；Low-Latency 路径靠 IBGDA 网卡直发、预分配槽位与 Hook 重叠降低小批量通信延迟。](../figures/inf-moe-deepep.svg)](../figures/inf-moe-deepep.svg)

| 对比维度 | DeepEP V1 · Normal（高吞吐路径） | DeepEP V1 · Low-Latency（低延迟路径） |
| --- | --- | --- |
| **典型适用阶段** | 大批量 **Prefill** 推理（及大规模 MoE 训练） | 小批量 **Decode** 推理 |
| **主要优化目标** | 降低跨机重复字节、提高 RDMA/NVLink 聚合带宽利用率 | 压低固定启动、元数据握手与多跳转发延迟 $\alpha$ |
| **跨节点传输拓扑** | **非对称域分级转发（RDMA → NVLink）**：跨机按目标节点去重只发 1 份，落地后由机内高带宽 NVLink 扇出（Combine 反向先机内归约再跨机回传） | **纯 RDMA 单跳直达 + IBGDA（InfiniBand GPUDirect Async）**：GPU 线程束（warp）直接写远端网卡门铃（doorbell）发起单边 RDMA，绕过 CPU 代理与机内二跳转发 |
| **缓冲与元数据机制** | 两步式动态布局：先经 `notify` 交换路由计数，按实际接收量紧凑分配与搬运，显存开销小 | **静态预分配固定接收槽位**：按最大可能接收量预先留足缓冲区，用显存空间彻底换掉每层发射前的元数据握手同步 |
| **通信-计算重叠** | 依赖通信**流式多处理器**（SM）与计算 SM 的配额切分及异步流流水 | 返回接收 **Hook**，在**网络在途等待阶段**不占用计算 SM，便于配合双微批（Two-Batch Overlap）让一个微批的专家通信与另一微批的 Attention 或共享专家计算重叠 |
| **主要代价与边界** | 两段同步与多跳转发导致固定延迟高，小批量下效率骤降 | 静态预留缓冲显存显著更大；大批量下放弃跨机节点去重，跨节点带宽消耗反而高于 Normal，**必须按实际批量与拓扑实测切换点** |

> **边界提示与版本演进（V1 → V2.x）**
> 1. **对「不占 SM」的精确界定**：DeepEP V1 文档中关于 Low-Latency 接收 hook“不占 SM”的表述，严格指**网络包在途传输与后台等待阶段**不阻塞计算 SM，不能泛化理解为整个 dispatch/combine 的数据打包、门铃发射与加权合并全流程都零 SM 开销。
> 2. **开源版本演进**：上述 Normal / Low-Latency 两条分离 API 明确对应 [DeepEP V1 固定提交 `29d31c09`](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md) 的经典实现。在后续版本演进（V2.5 / V2.6）中，DeepEP 官方仓库移除了旧 V1 接口与 **NVSHMEM**（NVIDIA 基于 OpenSHMEM 的 GPU 间单边共享内存通信库）后端，将高吞吐与低延迟能力统一收敛至模块化 `EPBuffer`（并扩展了冗余专家负载均衡与 CUDA Graph 捕获支持），EP dispatch/combine 全流程仍需占用部分 GPU SM。V1 双路径作为剖析「带宽利用 vs 固定延迟」权衡的机理模型依然成立，但工程落地与技术评审时应显式注明所用版本。

---

### 专家通信对服务率与指标的影响

在 §16.3 的容量估算中，还需考虑专家通信占用的时间。设模型共有 $N_{\text{MoE}}$ 个 MoE 层，每层暴露在关键路径上的专家通信与同步耗时在 P 端和 D 端分别为 $\Delta t_{P,\text{ep}}$ 和 $\Delta t_{D,\text{ep}}$，若每次 Prefill 完成一条请求，且 Decode 批大小固定，两端的执行时间与服务率可估算为：

$$T_{P}^{\text{MoE}} = T_{P}^{\text{base}} + N_{\text{MoE}} \cdot \Delta t_{P,\text{ep}}, \qquad \mu_P^{\text{MoE}} = \frac{1}{T_{P}^{\text{MoE}}} = \frac{\mu_P^{\text{base}}}{1 + N_{\text{MoE}}\,\Delta t_{P,\text{ep}} / T_{P}^{\text{base}}},$$

$$t_{\text{decode}}^{\text{MoE}} = t_{\text{decode}}^{\text{base}} + N_{\text{MoE}} \cdot \Delta t_{D,\text{ep}}, \qquad \mu_D^{\text{MoE}} = \frac{B_D}{t_{\text{decode}}^{\text{MoE}}}.$$

以一个 **$N_{\text{MoE}} = 60$ 层 MoE 模型**（`EP=32`）为例代入核算：

1. **对 Prefill 实例（$\mu_P$ 与 TTFT）的影响**：
   - 假设 32 卡上单次每卡 4096-token 块的计算基线 $T_{P}^{\text{base}} = 160\text{ ms}$。启用 DeepEP Normal 路径并叠加部分流水重叠后，每层仍有 $\Delta t_{P,\text{ep}} = 0.6\text{ ms}$ 的通信与负载不均引起的等待未被计算覆盖，60 层累计增加 **$+36\text{ ms}$**。
   - 单次 Prefill 耗时由 160 ms 增至 196 ms，增幅为 22.5%。在每批处理相同数量请求的条件下，服务率降至原来的 $160/196\approx81.6\%$，即下降约 18.4%。若目标到达率 $\lambda$ 不变，应按 §16.3 的配比公式重新计算所需的 P 实例数。
2. **对 Decode 实例（$\mu_D$、TPOT 与 ITL）的影响**：
   - 假设 60 层 MoE 单步 Decode 的非 EP 通信基线 $t_{\text{decode}}^{\text{base}} = 16\text{ ms}$，业务目标 **$\text{TPOT} \le 25\text{ ms}$**。
   - **使用 Normal 路径**：每层暴露 $\Delta t_{D,\text{ep}} = 0.35\text{ ms}$（$350\;\mu\text{s}$），60 层累计 **$21.0\text{ ms/step}$**，通信开销已超过算力基线本身。单步总耗时升至 $16 + 21 = \mathbf{37.0\text{ ms}}$，超出 $25\text{ ms}$ TPOT 目标（若所有间隔都如此则多输出请求均超标），热点变化还可能拉长部分间隔。
   - **使用 Low-Latency 路径并启用双微批重叠**：假设每层未被计算覆盖的通信时间为 $\Delta t_{D,\text{ep}} = 0.10\text{ ms}$（$100\;\mu\text{s}$），60 层累计耗时为 **$6.0\text{ ms/step}$**，单步总耗时回落至 $16 + 6 = \mathbf{22.0\text{ ms}}$（单步提速 **$1.68\times$**）。若每步耗时相同，则 TPOT 满足目标。扩大批量后须重测单步时间和 P95 ITL。

   [![图 16.15　60 层 MoE 单步 Decode 耗时拆解与 25 ms TPOT 目标对照。在相同的 16 ms 非 EP 基线之上，Normal 路径每层 0.35 ms 的暴露通信经 60 层放大至 21 ms、总步长 37 ms 超出目标；Low-Latency 路径将累计通信压至 6 ms、总步长 22 ms 回到目标线内。](../figures/inf-moe-decode-breakdown.svg)](../figures/inf-moe-decode-breakdown.svg)
3. **为什么超大 MoE 架构通常采用「P/D 分离 + 异构 EP」**：
   - 在 §16.3 的 70B 稠密模型里，P 和 D 至少还能共用同一套 `TP=4` 与同一种通信原语。但在 256 专家的大规模 MoE 集群中，两端的并行与通信诉求存在显著差异：
     - **Prefill 阶段**每步通常处理数千个 token，单个专家可以获得较大的计算批量。若跨节点通信已成为主要瓶颈，可以采用较小的 EP 域（如机内 `EP=8` 或少量节点组成的 EP 组），结合 Normal 路径，尽量通过机内 NVLink 传输专家输入和输出。
     - **Decode 阶段**每条活跃序列每步通常只产生一个新 token。若单个专家收到的 token 过少，每次读取权重后只能完成少量计算。扩大 EP 域（如 `EP=32 / 64 / 128`）可以分散专家权重的显存占用，并汇集更多 GPU 上的请求。采用 DP Attention 时，各卡独立计算本地请求的注意力并维护 KV，进入 MoE 层后再跨卡派发 token。对于小批量通信，可评估 Low-Latency 路径。若少数专家持续过载，还可通过专家并行负载均衡器（Expert Parallelism Load Balancer，EPLB）为这些专家增加副本。
   - 把两套异构拓扑下各自**实测**得到的 $\mu_P^{\text{MoE}}$、$\mu_D^{\text{MoE}}$，连同 MLA/GQA 下的真实 KV 字节数 $b_{\text{tok}}$ 重新代回 §16.3 的四步容量规划流程（配比计算 → D 端 KV 显存核验 → P→D 链路核验），即可完成大规模推理集群的端到端容量核算。

[![图 16.16　超大规模 MoE 推理的 P/D 分离与异构 EP 部署架构。P 端采用较小 EP 域与 Normal 高吞吐路径控制跨机拥塞，D 端采用跨机大 EP 域、节点内 DP Attention、Low-Latency IBGDA 与 EPLB 减少专家负载不均造成的等待，两端实测服务率统一回代 §16.3 四步容量规划。](../figures/inf-moe-hetero-pd-ep.svg)](../figures/inf-moe-hetero-pd-ep.svg)

---

### 全章小结与诊断对照

在固定 GPU 预算下，容量规划的目标是提高满足 TTFT 与 TPOT 要求的达标吞吐量。实例内调度决定每轮处理哪些请求，多实例路由决定请求分配给哪个副本，P/D 配比决定两个阶段各自的处理能力。对于 MoE 模型，还需计入专家通信与负载不均带来的等待时间。评估优化效果时，应在相同请求轨迹下比较端到端延迟和达标吞吐量。

当压测或线上监控发现延迟和吞吐量异常时，可根据下表确定优先检查的指标。

| 线上观测症状 | 首要核查指标与信号 | 最常见根因 | 相关章节与排查建议 |
| --- | --- | --- | --- |
| **TPOT 达标，但输出频繁停顿** | **P95 / P99 ITL** 出现百毫秒尖峰 | 长 Prefill 整段插入打断在途 Decode，或触发了 KV 显存抢占重算 | [§16.1](16-inference-systems.md#161-实例内调度)：开启/收紧 Chunked Prefill 预算 `max_num_batched_tokens`；排查 `num_preemptions` |
| **集群整体 GPU 利用率不高，但 P95 TTFT 显著增加** | 单实例队列深度极度不均、部分副本前缀命中率高但排队时间长 | 轮询分配长短请求失衡，或缓存路由缺少负载惩罚/乐观记账导致热点惊群 | [§16.2](16-inference-systems.md#162-多实例路由)：按待处理 Prefill token + 活跃 Decode KV 联合打分；引入本地乐观记账与热点前缀复制 |
| **开启 P/D 分离后，长输入场景 TTFT 或首 ITL 反常偏高** | KV 交接耗时占比、网卡利用率与跨机架流量 | P→D 跨机架/弱网卡拥塞，或异构 TP 分片导致小包重排与 KV 头复制放大 | [§16.3](16-inference-systems.md#163-pd-分离部署)：核对 KV 传输量和交接耗时；启用拓扑感知路由约束（同 NVLink/同机架域）；开启逐层异步流水与 FP8 KV |
| **小规模集群切 P/D 分离后，达标吞吐反不如分块同部署** | P 池或 D 池一端利用率长期 $< 35\%$、另一端满载 | 短输入长输出等极端比例下的**离散实例配比碎片** | [§16.3](16-inference-systems.md#163-pd-分离部署)：按实测 $\mu_P, \mu_D$ 重算最优比；缩小富裕端单实例卡数或退回分块同部署 |
| **MoE 模型部署后，Decode 步长远高于理论访存估算** | Profiler 中单层 `dispatch/combine` 暴露耗时与各卡等待差 | Decode 小批量使用高吞吐多跳路径时固定开销较大，或路由偏斜引发部分专家负载过高 | [§16.4](16-inference-systems.md#164-moe-推理通信)：Decode 切至低延迟直发路径（IBGDA + 双微批重叠）；分离 P/D 的 EP 规模并配置冗余热专家 |

#### 自检练习

1. 某条请求的 TTFT 为 $100\text{ ms}$，共输出 $21$ 个 token（含 $20$ 个相邻间隔），其中 $18$ 个间隔为 $20\text{ ms}$、$2$ 个间隔因长 Prefill 卡顿为 $220\text{ ms}$。它的 TPOT、P95 ITL 与 E2EL 各是多少？若业务 SLO 为 $\text{TPOT} \le 45\text{ ms}$，为何仅靠 TPOT 会漏报这次卡顿？

:::fold 查看参考答案
$\text{TPOT} = (18 \times 20 + 2 \times 220) / 20 = 40.0\text{ ms}$，P95 ITL（第 $\lceil 0.95 \times 20 \rceil = 19$ 个排序间隔）为 $220\text{ ms}$，$\text{E2EL} = 100 + 20 \times 40 = 900\text{ ms}$；因 TPOT 按整条请求做算术平均，18 个较短的间隔降低了平均值。
:::

2. 在 §16.2 的 70B 路由算例中，若热点副本 A 的排队等待 $W_A$ 从 $140\text{ ms}$ 涨到 $210\text{ ms}$，且系统不支持跨副本拉取 KV，路由器应选 A 还是 B？

:::fold 查看参考答案
选 B（$W_A - W_B = 200 > \Delta T_{\text{saved}} = 187.5\text{ ms}$，即 A 需 $210 + 62.5 = 272.5\text{ ms} >$ B 的 $10 + 250 = 260\text{ ms}$）。
:::

3. 在 §16.3 的 16 卡对照组 B（512→1024）中，为何 1P:3D 的初始压测到达率低于 4 实例分块同部署？将集群总卡数扩大到 64 卡后结论会怎样变化？

:::fold 查看参考答案
16 张 GPU 只能组成 4 个实例，P 池至少占总资源的 25%，高于连续配比下的需求比例 $1/(1+10.5)\approx8.7\%$。64 张 GPU 可以组成 16 个实例。采用 1P:15D 时，吞吐量受 P 池限制，上限为 31.25 条/秒。采用 2P:14D 时，吞吐量受 D 池限制，上限约为 $14\times2.98=41.72$ 条/秒。继续增加 P 实例会降低解码能力，因此优先回放验证 2P:14D。与同部署的性能差异仍需实测。

:::

---

### 参考资料

- [vLLM 压测指标与分位数口径（`vllm bench serve`）](https://docs.vllm.ai/en/latest/cli/bench/serve/#-percentile-metrics)
- [vLLM 性能调优与抢占机制（Preemption）](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Sarathi-Serve: Taming Throughput-Latency Tradeoff in LLM Inference（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) · [arXiv 论文第 1 节 Goodput 口径](https://arxiv.org/html/2401.09670#S1)
- [NVIDIA Dynamo 路由概念（Routing Concepts）](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/routing-concepts)
- [NVIDIA Dynamo v1.7.1 拓扑感知 KV 传输（Topology-Aware KV Transfer）](https://docs.nvidia.com/dynamo/v1.7.1/knowledge-base/modular-components/router/topology-aware-kv-transfer)
- [DeepEP V1 高吞吐与低延迟路径说明（固定提交 `29d31c09`）](https://github.com/deepseek-ai/DeepEP/blob/29d31c095796f3c8ece47ee9cdcc167051bbeed9/README.md) · [DeepEP 官方仓库](https://github.com/deepseek-ai/DeepEP)
