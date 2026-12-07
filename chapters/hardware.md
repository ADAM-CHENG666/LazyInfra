# 第 11 章 · 训练硬件架构与物理底座

> 从一次计算需要的容量、流量和算力出发，沿数据传输路径读懂设备规格，再用实测验证并行组的放置。

## 11.1 GPU 计算单元与存储层级

先用[单卡显存账本](foundations.md#13-显存账本按张量存活时间计算峰值)确认模型状态和激活能否同时放进设备。能运行之后，再用算子的显存流量和对应精度的计算峰值估计耗时。若任务跨机，还要确认各训练进程（rank）从哪个网络接口卡（NIC）出机，以及哪些进程共用上行。

### 数据从显存怎样走到计算单元

一块 GPU 有多个流式多处理器（SM），每个 SM 可以同时安排多组线程。线程各有寄存器，可暂存索引、数值和部分结果。同一个线程块还可用共享内存交换或复用输入。多个 SM 读同一片显存时，可能由 GPU 共享的 L2 缓存提供最近取过的数据。HBM 是容量更大的设备显存，用来容纳权重、激活与缓存等长期数据。在矩阵乘内核中，线程会把小块输入送到 SM 内的 Tensor Core 做块状乘加，再逐步累加和写回。算子怎样分块、访存是否合并，决定实际经过每一层的字节数。[NVIDIA CUDA 编程指南](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

### 一块加速器上，容量、带宽和计算峰值各管什么

一次线性层计算从显存分块读入输入和权重，完成矩阵乘加，再写回输出。HBM（高带宽内存）或 LPDDR5 都可以承担这里的显存角色。容量管同一时刻能保存多少字节，带宽管每秒能搬多少字节，计算峰值管特定精度、指令下每秒能完成多少浮点运算。矩阵乘与逐元素操作都用计算单元，耗时却可能由不同的资源支配。

:::flow 核算一次线性层执行的三本账
显存容量｜按每个 rank 同时驻留的权重、梯度、优化器状态、激活、工作区和预取缓冲核算峰值 > 显存流量｜统计实际从显存读写的字节 > 计算工作｜按参与乘加的形状计算 FLOP，并注明乘法和累加精度
:::

假设层开始时已有 60 GiB 常驻状态，还保留 8 GiB 激活，又预取 16 GiB 权重，单卡当时就需要 84 GiB。稍后释放前一层的 10 GiB 也得先越过这个峰值。八张卡各保留完整副本时仍是每卡 84 GiB。分片改变数据归属，缩小预取窗口改变驻留时间，两种调整都要重算峰值，并用同一单位与扣除系统预留、计入运行时分配器影响后的可用容量比较。

算术强度是每从显存读写一字节所做的浮点运算量。BF16 是一种 16 位浮点格式。两个各含十亿个 BF16 元素的向量相加，每个元素占 2 字节。忽略缓存复用，连续读两份输入、写一份输出，共搬运 60 亿字节，只做十亿次加法。在可用带宽 3 TB/s 时，搬运至少需 2 ms。矩阵乘可把一块权重留在更快的存储中，供更多输入行复用。每字节对应的运算量增加后，瓶颈可能由显存带宽转向算力。比较实测时固定形状、数据类型、布局和内核。[算子计时与精度验收](operators.md#124-算子正确性与计时参考梯度尾块与整步测量)

对算术强度为 2 FLOP/B 的算子，显存侧每秒能支撑的浮点工作约为 2 FLOP/B 乘以持续带宽。估计性能上界时，取这个值与计算峰值中的较小者。两块卡计算峰值相同，只有在两者均受 HBM 限制、实际搬运字节数相同且带宽利用率相近时，带宽翻倍才有望接近两倍速度。张量已在缓存或内核很短时，HBM 带宽的影响可能很小。

下表的容量沿用厂商标签，不把型号中的“80GB”直接当作程序可分配的精确字节数；运行时报告的容量还受系统预留、纠错和设备划分影响。本章算例中的 GB、TB 按十进制计量，GiB 和 MiB 分别是 $2^{30}$ 和 $2^{20}$ 字节；比较容量前先统一单位。读计算峰值时核对精度、稀疏条件和时钟，读带宽时核对它属于单芯片、整卡还是整机。

形态也会影响可走的路径。SXM 是 NVIDIA 的加速器模组形态，OAM 是开放加速器模组形态，两者通常安装在配套底板上；PCIe 板卡则插入扩展槽。PCIe 同时也是总线协议的名称，采用 SXM 或 OAM 的设备也可以通过 PCIe 与主机连接。因此不能仅凭“使用 PCIe”判断它是插槽板卡，也不能仅凭芯片名推断 NVLink 或其他卡间互联的接线。同名 SKU 要继续对照服务器物料清单。

| 芯片 / 平台 | 单卡或单芯片内存 | 厂商 HBM 带宽 | 系统设计与生态 |
|---|---:|---:|---|
| NVIDIA A100 SXM4 80GB | 80 GB | 2.039 TB/s | BF16 dense 312 TFLOP/s，2:4 稀疏规格 624 TFLOP/s |
| NVIDIA A100 PCIe 80GB | 80 GB | 1.935 TB/s | NVLink bridge 域与 HGX 不同 |
| NVIDIA H100 SXM 80GB | 80 GB | 3.35 TB/s | BF16 Tensor Core 约 989 TFLOP/s 稠密、1979 TFLOP/s 结构化稀疏；NVLink 第四代 |
| NVIDIA H800 PCIe 80GB（ThinkSystem 板型） | 80 GB HBM2e | 2 TB/s | PCIe Gen5 x16；NVLink 桥接与系统兼容性按机型确认 |
| NVIDIA H200 SXM | 141 GB | 4.8 TB/s | Hopper、HGX NVSwitch |
| NVIDIA HGX B200 | 每 GPU 180 GB | 每 GPU 最高 8 TB/s | Blackwell，核对具体板型 |
| NVIDIA HGX B300 | 每 GPU 288 GB | 每 GPU 最高 8 TB/s | Blackwell Ultra，核对实际可用规格 |
| AMD MI300X | 192 GB | 5.3 TB/s | OAM 平台、Infinity Fabric、ROCm/RCCL |
| AMD MI325X | 256 GB | 6 TB/s | ROCm、核对目标算子兼容 |
| AMD MI355X | 288 GB | 8 TB/s | CDNA 4，另行核对 MI350X 的实际 SKU；低精度 kernel 和通信应联测 |
| Google TPU v6e | 32 GiB 物理，约 31.25 GiB 可用 | 1638 GB/s | ICI 2D torus，JAX / XLA |
| AWS Trainium2 | 每芯片 96 GiB | 每芯片 2.9 TB/s | Neuron SDK，互联按实例规格确认 |

[A100 数据表](https://resources.nvidia.com/en-us-gpu/nvidia-a100-datashee-1) · [ThinkSystem H800 板型规格](https://lenovopress.lenovo.com/lp1814.pdf) · [NVIDIA HGX](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html) · [AMD 加速器规格](https://www.amd.com/en/products/specifications/accelerators.html) · [Google TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e) · [AWS Trn2](https://aws.amazon.com/ec2/instance-types/trn2/)

模型浮点运算利用率（MFU）用每卡每秒完成的模型浮点运算量除以对应精度和计算路径的峰值。H100 SXM 80GB 持续做到 495 TFLOP/s 的稠密 BF16 模型运算时，以一次乘加计两次运算，得到 $495/989.4\approx 50.0\%$。将产品表带星号的 1979 TFLOP/s 代入会得到 25.0%，这个分母属于硬件结构化稀疏路径。混合专家模型（MoE）选中少数专家后，入选专家的矩阵通常仍是稠密的，分母要按实际权重格式与内核取值。 [NVIDIA H100 白皮书](https://resources.nvidia.com/en-us-hopper-architecture) · [H100 产品规格及脚注](https://www.nvidia.com/en-us/data-center/h100/)

带宽还要核对统计范围。AWS Neuron 列出的 185.6 TB/s 是 64 芯片 UltraServer 的 HBM 总带宽，读取张量仍取决于分片所在芯片的局部带宽。该 UltraServer 由四个 `trn2u.48xlarge` 实例组成，域内跨实例可以走 NeuronLink-v3；扩展到其他 UltraServer 时再核算 EFA 网络。因此，“跨实例”并不自动等于“走 EFA”，HBM、NeuronLink 与 EFA 三类带宽也不能相互替代。 [AWS Neuron 芯片、实例与 UltraServer 对照](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/about-neuron/arch/neuron-hardware/trn2-arch.html)

### 从设备接口追到实际运行的算子

模型给出矩阵乘的形状、类型和设备，框架从已注册实现中选择内核。实现可来自供应商数学库、编译扩展或即时编译器，运行时把内核与缓冲区地址提交到设备队列，跨卡操作再交给集合通信库和设备互联。设备可见、算子可调度和命中目标内核分别取证。

例如在目标设备上用 FP32 计算 `x=[[1,2,3]]` 与 `W=[[1,0],[0,1],[1,1]]` 的矩阵乘，输出应为 `y=[[4,5]]`。令标量损失为 `L=y.sum()`，输入梯度应为 `[[1,1,2]]`，权重梯度应为 `[[1,1],[2,2],[3,3]]`。设备枚举只证明框架能找到设备；这组前向和梯度对照通过，才证明该输入的计算路径正确。再查看设备运行轨迹中的内核及复制事件，才能知道调用是否落到目标设备、是否使用预期实现。通用实现也可能算得完全正确，但耗时比专用内核长。最后换成训练实际使用的 shape、dtype 和布局重测；这个小矩阵的通过与速度，都不能代表大矩阵、低精度或变长输入。

模型接入从答案已知的前向与梯度开始，逐步扩到目标拓扑和完整更新。实机适配流程见 [第 8 章从 CPU、单卡到目标拓扑](training-onboarding.md#242-从-cpu单卡到多机对齐失败案例与恢复)，设备后端的变长输入与跨卡检查见 [5.4 的固定输入实操](hardware.md#适配实操用固定输入核对设备后端)。

## 11.2 计算密集与访存密集：算力和带宽的平衡

测量计算量和实际读写字节，可以先判断一段代码更可能在等哪一种资源。

### 容量与带宽变化怎样折算到整步

从 H100 SXM 换到 H200，Hopper 软件栈沿用，HBM 从 80 GB HBM3、3.35 TB/s 换为 141 GB HBM3e、4.8 TB/s。多出的容量可放激活或注意力的键值（KV）缓存。带宽收益则取决于同一算子落在带宽受限区间还是算力受限区间。

:::flow 从 H100 到 H200 的访存收益如何折算到整步
同一训练步｜原耗时 100 ms > 明确受 HBM 限制的区间｜假设占 40 ms > 峰值带宽比｜4.8 / 3.35 约 1.43 > 新的理想步时｜60 + 40 / 1.43 约 88 ms
:::

在同一批数据的 100 ms 步时中，假设关键路径上 40 ms 用来搬显存数据，另外 60 ms 与这段串行。若更换后有效带宽与标称带宽同比提高，步时为 $60+40/(4.8/3.35)\approx88$ ms。用实测字节数和内核时间检查两卡利用率是否相近。若 40 ms 中有 20 ms 与通信重叠，要把缩短后的访存区间放回时间线，按新的重叠关系计算。

要分离容量收益，先保持激活重算策略，再用新增容量多留一些前向激活，测能省多少反向重算和权重重收集。反向重算用边界输入重新执行前向来取回中间激活，机制见 [§22.2 保存激活以减少重算](optimization.md#222-激活保存重算与-cpu-offload)。微批变大还会改变矩阵形状与流水线空闲时间，应单独测量。对照时保持有效 token 口径和优化器更新语义一致，记录内核、精度和通信组。

H800 与 H20 要按具体 SKU 查主机配置、互联形态和实用内核。本节的数据中心 B200、B300 采用两个芯粒组成一个逻辑 GPU 的设计；这一封装描述不泛指所有 Blackwell 产品。它们更新低精度计算路径，并扩展 NVLink 系统规模。B300 所属的 Blackwell Ultra 进一步提高容量及部分计算路径的性能，收益随精度、算子库和通信组而变。训练验收测 GEMM、长序列、集合通信、端到端 MFU 和训练 token 吞吐（TGS），推理则分别测提示词处理（prefill）与逐 token 生成（decode）的延迟和并发。 [NVIDIA 芯片规格对照](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/) · [HGX 机型规格](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html)

## 11.3 GPU 代际和设备形态：从 Ampere 到 Blackwell

### 从 Ampere 到 Blackwell，谁负责搬运、计算与保存结果

CUDA 线程块（CTA）是一组能共享片上缓冲的线程。warp 是一组共同执行指令的线程，warpgroup 由多个 warp 组成。MMA 指矩阵乘加。表中 prefill 指处理提示词，decode 指逐 token 生成，此时往往还需读历史键值（KV）缓存。GEMM 指通用矩阵乘。

TMA 是搬运引擎，负责按描述符将数据块送到目标存储。TMEM 是 Blackwell SM100 新增的片上 Tensor Memory，承载 MMA 累加结果及相应指令使用的数据。线程寄存器保存各线程的局部变量，共享内存供 CTA 协作暂存输入块，TMEM 则有专门的分配、访问和同步协议。以下 Blackwell 对比限定 B200/SM100 路径，其他 SM 版本需查具体指令支持。

| 路径 | Ampere（A100） | Hopper（H100） | Blackwell（B200/SM100） |
|---|---|---|---|
| 搬入计算片段 | `cp.async` 异步 global→shared，减掉寄存器中转 | TMA 用 tensor descriptor 搬规则多维块，少量发起线程即可工作 | 延续 TMA，与异步 MMA 和 TMEM 生命周期配合 |
| Tensor Core 提交 | warp 级 `mma.sync` | warpgroup 级 `wgmma.mma_async` | 单线程发起 `tcgen05.mma`，结果放 TMEM |
| 低精度 | BF16/TF32、整数低位宽和受约束结构稀疏 | 原生 FP8 | 原生 FP4/FP6/FP8 及相应 block scaling，需匹配指令格式 |
| 推理收益 | 在 GEMM 中重叠搬运，降低寄存器压力 | 大批 Prefill 更容易连续供给 Tensor Core | 更低位宽减少权重流量，TMEM 减少大 accumulator 占寄存器；Decode仍需检查KV带宽与任务规模 |

这些能力为内核提供优化机会，端到端收益取决于瓶颈。把 BF16 权重压到4 bit，原始载荷为四分之一，额外还要存 scales、metadata 和对齐填充。TMA/TMEM 本身不会把整份模型或 KV Cache 压缩。[Ampere](https://docs.nvidia.com/cuda/ampere-tuning-guide/) · [Hopper](https://docs.nvidia.com/cuda/hopper-tuning-guide/) · [Blackwell](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)

从硬件能力落实到内核时，继续读[§12.3 WGMMA／UMMA 的发起与完成](operators.md#wgmma-与-umma-怎样发起和完成计算)，再看[输入与结果缓冲的流水线](operators.md#一条流水线的三个就绪条件)。低位宽格式和缩放布局见[§14.1](precision.md#141-bf16fp8fp4-的数据表示量化尺度与累加精度)。

### 按逻辑设备和输出坐标判断归约

先确定进程看到的逻辑设备。多个芯粒属于一个逻辑 GPU 时，内核可以经设备内互联移动数据并完成归并，无需按芯粒数创建并行 rank。访问成本仍取决于内部带宽和数据局部性。CPU 与 GPU 共用地址时，也要确认数据实际落在哪份 HBM、由谁访问。若权重分片分属不同逻辑 GPU，即使可经 NVLink 高速互联或 NVSwitch 交换路径互访，输出坐标重叠的部分和仍要相加。

在[张量并行（TP）和序列并行（SP）](model-parallel.md#81-tpsp列行切分词表交叉熵与通信重叠)中，TP 把张量计算分到不同 rank，SP 沿序列分配 token。需要把各分片拼全时用全收集（AllGather，AG）。需要对同坐标求和时，可用 ReduceScatter（RS）把和分给各 rank，或用 AllReduce（AR）让每个 rank 都得到完整的和。

:::flow 两个矩阵分片怎样确定归约边界
按逻辑设备边界分两种情况｜**一个逻辑 GPU：** 内核和设备内部处理芯粒间的数据流。 **多个逻辑 GPU 分片：** 切 K（输入特征）得到同坐标部分和，按下游布局归约。切 N（输出特征）得到各自独立的输出特征，下游需要完整特征时再收集。
:::

用单个 token 的行向量 `x=[1,2,3,4]` 乘 `4×2` 权重 `W=[[1,2],[3,1],[1,0],[2,3]]`。沿输入特征轴 K 切开，前两项乘前两行得 `[7,4]`，后两项乘后两行得 `[11,12]`，同坐标相加得 `[18,16]`。一个逻辑 GPU 可在设备内归并。分属两个 rank 时，若下游各需一列，用 RS 分出 `[18]` 和 `[16]`；若两边都需完整结果，用 AR。这里 RS 沿特征轴分发结果，换成 SP 时仍先相加，再按序列轴把不同 token 分给各 rank。

沿输出特征轴 N 切同一矩阵时，各 rank 拿完整的 `x` 乘各自的一列，直接得到 `[18]` 和 `[16]`。下游若需要全量输出，再用 AG 按列拼接。

实测前用主机名、全局和本地进程号、可见设备列表、设备标识确定每片权重的归属。本地编号在另一台主机可从零重来。核对设备枚举、直访能力、互联域和内核支持，再列出局部输入维度与输出坐标。两个 rank 若各自把同坐标的部分和送进非线性激活，开放显存互访也无法使结果正确。先用小矩阵核对归约前后的值，再用目标形状测量同一路径的计算、传输和归约。

### 问：从 NVIDIA H 系列开始，各型号和代际侧重有何不同？

H100 SXM 与 H200 同属 Hopper。换卡时分别估计 [容量与带宽对整步的影响](hardware.md#容量与带宽变化怎样折算到整步)，具体板型见本节规格表。

### 问：一块板上多计算芯粒、同一个显存地址空间，能省 TP/SP 通信吗？

先查框架看见几个逻辑设备，再看各设备计算的输出坐标是否重叠。两种切法的区别见 [按逻辑设备和输出坐标判断归约](hardware.md#按逻辑设备和输出坐标判断归约) 的矩阵算例。

## 11.4 国产加速器的软件栈与移植验收

国产平台首先影响模型能调用哪些算子、通信库与推理后端，再影响这些操作在目标机型上的速度。下面列公开产品和开发入口，实际部署按具体板卡、服务器和软件版本核对。

| 厂商 | 代表产品或系列 | 软件栈与接入关注点 |
|---|---|---|
| 寒武纪 | 思元系列 MLU，公开产品包括思元 370、MLU370-X8 | NeuWare；算子开发用 BANG C/C++，CNNL 提供计算库，CNCL 提供通信库。检查模型所需算子、精度和分布式路径。 MLU370-X8 为双芯板卡，48 GB LPDDR5，板级内存带宽 614.4 GB/s，BF16 标称峰值 96 TFLOP/s。厂商标注每卡 MLU-Link 200 GB/s 双向聚合。 [产品](https://cambricon.com/index.php?a=lists&c=index&catid=360&m=content) · [软件栈](https://www.cambricon.com/index.php?a=lists&c=index&catid=71&m=content&trk=public_profile_project-button) |
| 华为 | 昇腾 910、Atlas A2/A3 系列平台，以及 310P/310B 推理产品 | CANN 承接框架与芯片，Ascend C 开发算子，HCCL 执行集合通信。先按设备型号匹配驱动、固件、CANN 和框架插件。 另核对设备逻辑可见单元与 HCCS/机柜域。按 A3 的 HCCL rank table 约定，每个 NPU 包含两个 Device（两个 Die），每个 Device 对应一个 rank。清点板卡另查板型。 [产品与配套](https://www.hiascend.com/hardware/firmware-drivers/commerc) · [CANN](https://www.hiascend.com/cann/document) |
| 海光 | DCU 深度计算处理器系列 | DTK 提供异构开发基础，DAS 提供 AI 软件能力。移植 HIP 代码时，按目标 DCU、DTK 和框架版本核对编译器、计算库与多卡通信；采用相近的编程接口不表示任意 ROCm 二进制或 PyTorch 扩展都可直接运行。 [公司披露的软件架构](https://static.cninfo.com.cn/finalpage/2026-08-14/1225472509.PDF) · [HIP 等基础组件](https://static.cninfo.com.cn/finalpage/2024-08-15/1220872109.PDF) |
| 沐曦 MetaX | 曦云 C500/C600 系列通用计算 GPU | MXMACA 软件栈，MetaXLink 卡间互联。确认目标推理框架、算子编译与机内互联布局；已有 CUDA 代码仍需编译和正确性验证。 C500 为 64 GB PCIe 板卡，厂商列出 2 卡或 4 卡 MetaXLink；按机器验证域和通信带宽。 [产品架构](https://developer.metax-tech.com/api/client/document/preview/690/split_files/%E4%BA%A7%E5%93%81%E7%AE%80%E4%BB%8B.html) · [开发文档](https://developer.metax-tech.com/doc) |
| 壁仞 Biren | 壁砺系列通用 GPU，公开适配实例包括 BR166 | BIRENSUPA 软件栈，已有 vLLM 平台插件适配实例。按实际模型验证 attention、MoE、量化与多卡组合。 [官方 BR166 与 vLLM 适配](https://www.birentech.com/news/v4g0g610bvnl1pqei4pfd5c0/) |
| 百度昆仑芯 | XPU；所引飞桨文档列出昆仑芯 2 代 R200/R300 等 | 飞桨 XPU 版提供训练和推理入口，运行环境包含 XRE，分布式编译选项包含 BKCL。按目标型号匹配驱动、XRE、飞桨版本与算子支持，不能由安装成功推断目标模型已通过。 [飞桨 XPU 安装与基础检查](https://paddlepaddle-static.cdn.bcebos.com/documentation/guides/hardware_support/xpu/install_cn.html) |
| 摩尔线程 | MTT S5000 | 使用 MUSA。2025 年度报告摘要披露 80 GB、1.6 TB/s；卡间约 800 GB/s 的方向及并发口径仍需与交付拓扑确认。 [官方年报摘要，第 6 页](https://mt-website-prod.mthreads.com/uploaded/investor/%E6%91%A9%E5%B0%94%E7%BA%BF%E7%A8%8B2025%E5%B9%B4%E5%B9%B4%E5%BA%A6%E6%8A%A5%E5%91%8A%E6%91%98%E8%A6%81.pdf) |

训练选型沿同一份模型和输入走完三步：先按权重、梯度、优化器状态、保存的激活和工作区计算单设备峰值；再核对目标精度的 GEMM/Attention 前反向及跨卡通信；最后运行完整更新，比较多步数值、有效 token 吞吐与稳态步时。只有前向可运行，不能证明训练所需的梯度、优化器和通信路径已支持。

若还要部署推理，再另算权重、KV 缓存与工作区，在固定输入长度、生成长度和并发数下比较首 token 延迟、逐 token 延迟与总吞吐。两类任务的单卡算子和多卡扩展结果分别决定合适的 TP/EP 规模；低比特支持还需把量化格式、缩放布局和实际框架内核连成完整路径。

以 MLU370-X8 为例，48 GB 是双芯板卡总容量，每个进程应查询其逻辑设备的可分配容量，并只计实际放在该设备上的参数分片。614.4 GB/s 是板级内存带宽，200 GB/s 是每卡 MLU-Link 的双向聚合值。测试两个 rank，先固定位置测单向，再测同时收发，最后增加并发 rank 对以发现共享瓶颈。 [寒武纪 MLU370-X8 官方规格](https://www.cambricon.com/index.php?a=lists&c=index&catid=406&m=content)

交付验收以实机型号、内存、设备枚举及拓扑为准。选定计算与通信后端后，跑目标精度的矩阵乘（GEMM）、目标注意力和路由、连续与非连续传输、实际进程组的集合通信，以及短训练与恢复。 [昇腾 HCCL 的 A3 rank table 与 Device 定义](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/hcclug/hcclug_000066.html) · [沐曦 C500](https://www.metax-tech.com/prod.html?cid=107&id=21) · [摩尔线程 2025 年度报告摘要](https://mt-website-prod.mthreads.com/uploaded/investor/%E6%91%A9%E5%B0%94%E7%BA%BF%E7%A8%8B2025%E5%B9%B4%E5%B9%B4%E5%BA%A6%E6%8A%A5%E5%91%8A%E6%91%98%E8%A6%81.pdf)

### 适配实操：用固定输入核对设备后端

按 [§24.2 的验收顺序](training-onboarding.md#242-从-cpu单卡到多机对齐失败案例与恢复)逐步增加设备和并行轴。这里沿用两个可独立重放的例子，分别检查后端是否保留文档边界和跨卡分片顺序。

:::flow 一次模型移植如何缩小首个失败点
设备枚举｜确认可见逻辑设备、驱动与运行时版本 > 单卡矩阵乘｜固定形状及数据类型，核对前向和梯度 > 目标层｜加入注意力掩码、旋转、稀疏路由与真实布局 > 跨卡｜按训练实际组验证归约与变长派发 > 完整更新｜比较多步权重、峰值显存与耗时
:::

变长打包把多段序列拼在同一缓冲区里，因果注意力仍须把每个 token 的访问限制在本篇文档的当前位置及之前。把长度 3 和 1 的两篇文档拼起来，给查询（Q）和键（K）都传入 `cu_seqlens=[0,3,4]` 和 `max_seqlen=3`，打开因果掩码、关闭 dropout。对照组用同一批查询、键和值（Q/K/V）逐篇计算后拼接，给两条路径同样的上游梯度，比较输出及 Q/K/V 梯度。第二篇只有一个 token，输出应等于自身的 V，修改第一篇 K/V 后也应保持不变。

要把跨篇读取变成可见的数值差异，可在同一个输入上将 Q、K 全部置零，前三个 token 的 V 置零，第四个的 V 各分量置为 1。正确打包时末位输出各分量为 1；把四个 token 当作一条因果序列时，末位平均读取四个值，输出各分量为 1/4。逐篇通过而打包出错时，优先查边界、位置索引和实际内核。若结果一致但打包变慢，查运行轨迹里的内核来源、非连续张量复制、主机大掩码、主机与设备间传输和重复分配的工作区，再单独计时。

跨卡验收用实际组成员、消息大小和载荷方向。两卡定长求和通过后，还要确认后端及版本支持专家派发的不等长和零长度分片。按组内 rank 编号核对 `send[i][j] == recv[j][i]`。例如 0 向 1 发两行，1 向 0 发零行，那么 1 从 0 收两行，0 从 1 收零行。卡住或结果错误时先查发送表、接收表和缓冲区首维总长，再查路径。后端仅支持定长时可用填充验证，并计入额外字节。用发送者编号和本地序号编码元素，回收后核对顺序，比较每步最慢 rank，保留测试条件供驱动、固件或框架升级后重放。
