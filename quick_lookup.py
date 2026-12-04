"""Build lookup data from the book's already rendered, illustrated sections."""
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
import re
from urllib.parse import unquote


DOMAIN_TOPICS = {
    "model": ["训练基础", "显存与优化器", "算子与反向", "注意力", "数值精度", "模型结构",
              "DeepSeek 谱系", "Qwen 谱系", "多模态与其他模型", "强化学习"],
    "distributed": ["并行策略", "长上下文", "MoE", "集合通信", "互联拓扑", "集群布局"],
    "gpu": ["CUDA 算子", "算子验证", "GPU 架构", "国产加速器", "性能分析"],
    "engineering": ["推理系统", "模型适配", "Agent 与运行时", "训练接入", "RL 联调",
                    "实验与案例", "故障诊断"],
}
TOPICS = {
    "0.1": "训练基础", "0.2": "显存与优化器",
    **dict.fromkeys(["1.1", "1.2", "1.4", "1.6", "1.7", "R.1"], "并行策略"),
    "1.3": "长上下文", "1.5": "MoE", "4.2": "MoE",
    "2.1": "算子与反向", "2.2": "注意力", "2.3": "CUDA 算子", "2.4": "数值精度",
    "2.5": "算子验证", "2.6": "推理系统",
    **dict.fromkeys(["3.1", "3.2", "3.3", "3.4", "R.2"], "集合通信"),
    "4.1": "模型结构", "4.3": "DeepSeek 谱系", "4.4": "Qwen 谱系",
    "4.5": "多模态与其他模型", "4.6": "模型适配",
    "5.1": "GPU 架构", "5.2": "互联拓扑", "5.3": "集群布局", "5.4": "国产加速器",
    **dict.fromkeys([f"6.{i}" for i in range(1, 7)], "性能分析"),
    "7.1": "强化学习", "7.3": "强化学习",
    **dict.fromkeys(["7.2", "7.4", "7.5"], "Agent 与运行时"),
    **dict.fromkeys([f"8.{i}" for i in range(1, 7)], "训练接入"),
    **dict.fromkeys([f"9.{i}" for i in range(1, 5)], "RL 联调"),
    **dict.fromkeys([f"A.{i}" for i in range(1, 5)], "实验与案例"),
    "R.3": "算子与反向", "R.4": "互联拓扑", "R.5": "故障诊断", "R.6": "模型适配",
}

# Names, aliases and destinations describe existing book content; no parallel copy of it.
TERMS = [
    ("Token / Batch", "词元 | MBS | GBS | microbatch | batch size", "0.1", "用批量单位"),
    ("Packing", "样本打包 | packed sequence", "0.1", "packed 输入"),
    ("FLOPs / MFU / HFU", "计算量 | 模型算力利用率 | 硬件算力利用率", "0.2", "从模型计算量"),
    ("TGS / 吞吐", "tokens per second | token throughput", "0.2", "用有效 token"),
    ("显存账本", "OOM | 显存不足 | optimizer state", "0.2", "计算每张卡"),
    ("DP / DDP", "数据并行 | data parallel | distributed data parallel", "1.1", "一个梯度为何"),
    ("ZeRO / FSDP", "状态分片 | fully sharded data parallel", "1.1", "ZeRO-3 与 FSDP"),
    ("TP", "张量并行 | tensor parallel", "1.2", "两张卡手算"),
    ("SP", "序列并行 | sequence parallel", "1.2", "SP 的前后向"),
    ("CP", "上下文并行 | context parallel | 长上下文", "1.3", "四条路径如何"),
    ("PP / VPP", "流水线并行 | pipeline parallel | 气泡 | bubble", "1.4", "从时间线读出"),
    ("EP / ETP", "专家并行 | expert parallel | expert tensor parallel", "1.5", "用 ETP 切分"),
    ("GTP / MoT", "XLM GTP | 分片权重聚合 | mixture of transformers", "1.6", "两张卡如何"),
    ("GEMM", "矩阵乘 | matmul | linear | 线性层", "2.1", "从形状推出"),
    ("RMSNorm / LayerNorm", "层归一化 | 均方根归一化 | normalization", "2.1", "归一化的两种"),
    ("SwiGLU", "SiLU | 门控前馈 | gated MLP", "2.1", "SwiGLU"),
    ("RoPE", "旋转位置编码 | rotary position embedding", "2.1", "RoPE"),
    ("Softmax", "归一化指数 | normalized exponential", "2.1", "Softmax", True),
    ("词表并行交叉熵", "cross entropy | vocab parallel | chunked CE", "2.1", "词表交叉熵"),
    ("AdamW", "优化器 | optimizer | weight decay | 权重衰减", "2.1", "AdamW 的状态"),
    ("FlashAttention", "FA2 | FA3 | FA4 | flash attention", "2.2", "FlashAttention 四代"),
    ("Online Softmax / LSE", "在线 softmax | logsumexp", "2.2", "Online softmax 与"),
    ("CUDA / Triton", "CTA | thread block | program | 线程块", "2.3", "线程块与 Triton"),
    ("Swizzle / Bank 冲突", "共享内存 | shared memory | bank conflict", "2.3", "Padding 与 XOR"),
    ("Roofline", "算术强度 | arithmetic intensity | memory bound | compute bound", "2.3", "资源上限与 Roofline"),
    ("BF16 / FP8 / FP4", "混合精度 | mixed precision | 量化 | quantization", "2.4", "量化尺度"),
    ("AllReduce", "AR | 全归约 | 全规约 | all-reduce", "3.1", "AllReduce 如何"),
    ("AllGather", "AG | 全收集 | all-gather", "3.1", "AllGather："),
    ("ReduceScatter", "RS | 归约散发 | reduce-scatter", "3.1", "ReduceScatter："),
    ("AllToAll", "A2A | 全交换 | all-to-all", "3.1", "AllToAll："),
    ("Ring / Tree", "环算法 | 树算法 | collective", "3.2", "何时 Ring 更好"),
    ("MoE", "混合专家 | mixture of experts | 路由 | router", "4.2", "同一 token 如何"),
    ("MLA", "多头潜在注意力 | multi-head latent attention", "4.3", "V2：MLA"),
    ("DSA", "DeepSeek sparse attention | 稀疏索引", "4.3", "V3.2：DSA"),
    ("CSA / HCA / SWA", "compressed sparse attention | 滑动窗口 | sliding window attention", "4.3", "V4：CSA"),
    ("CSA2 / CED", "压缩状态 | 压缩解码 | 状态所有权", "4.3", "V4.1：CED"),
    ("Gated DeltaNet", "GDN | 门控 DeltaNet | 线性注意力", "4.4", "Gated DeltaNet 的状态"),
    ("QSA", "Qwen sparse attention | 索引压缩", "4.4", "QSA 压缩"),
    ("NVLink / PCIe / IB / RoCE", "InfiniBand | RDMA | 网络拓扑 | 带宽", "5.2", "每一段带宽"),
    ("Timeline / 关键路径", "trace | profiler | 时间线 | profiling", "6.1", "从 trace 还原"),
    ("通信重叠", "overlap | 通信暴露 | exposed communication", "6.3", "从第一位消费者"),
    ("重算 / Offload", "recompute | activation checkpointing | 激活检查点 | 卸载", "6.4", "同一份门控层"),
    ("Rollout / Agent", "轨迹 | 工具调用 | 智能体 | trajectory", "7.2", ""),
    ("PPO", "近端策略优化 | proximal policy optimization", "7.3", "PPO：从策略梯度"),
    ("DPO", "直接偏好优化 | direct preference optimization", "7.3", "DPO："),
    ("GRPO", "组相对策略优化 | group relative policy optimization", "7.3", "GRPO 怎样"),
    ("Checkpoint 转换", "权重转换 | loader | converter | HF MCore", "4.6", ""),
    ("训练适配 / Smoke", "新模型接入 | 冒烟测试 | 精度验收", "8.3", ""),
    ("Agent 沙箱 / 代理", "sandbox | NO_PROXY | 网络诊断", "9.2", ""),
]

MODEL_GROUPS = [
    ("DeepSeek", "深度求索", ["DeepSeek-V1", "DeepSeekMoE"], "4.3", ["V1 与"]),
    ("DeepSeek", "深度求索", ["DeepSeek-V2"], "4.3", ["V2："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V3"], "4.3", ["V3："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V3.2"], "4.3", ["V3.2："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V4"], "4.3", ["V4："]),
    ("DeepSeek", "深度求索", ["DeepSeek-V4.1"], "4.3", ["V4.1："]),
    ("DeepSeek", "深度求索", ["DeepSeek-R1"], "4.3", ["问：DeepSeek-R1"]),
    ("Qwen", "千问 通义千问", ["Qwen1.5", "Qwen2", "Qwen2.5"], "4.4", ["Qwen1.5、"]),
    ("Qwen", "千问 通义千问", ["Qwen3"], "4.4", ["Qwen3 的"]),
    ("Qwen", "千问 通义千问", ["Qwen3-Next"], "4.4", ["Qwen3-Next"]),
    ("Qwen", "千问 通义千问", ["Qwen2-VL", "Qwen2.5-VL"], "4.4", ["Qwen2-VL"]),
    ("Qwen", "千问 通义千问", ["Qwen3-VL-32B"], "4.4", ["问：Qwen3-VL-32B"]),
    ("Qwen", "千问 通义千问", ["Qwen3.8-Flash-Next"], "4.4", ["Flash-Next：", "XLM 的三种 CP", "问：适配的 Qwen3.8", "问：三仓的 Qwen3.8"]),
    ("Llama", "Meta", ["Llama Dense"], "4.1", [""]),
    ("GLM", "智谱 Z.ai", ["GLM 初代"], "4.5", ["初代 GLM"]),
    ("GLM", "智谱 Z.ai", ["GLM-5.3", "GLM-5.3-Flash"], "4.5", ["GLM-5.3"]),
    ("MiniMax", "稀宇", ["Lightning Attention", "MSA"], "4.5", ["MiniMax："]),
    ("Kimi", "月之暗面 Moonshot", ["Kimi-K2", "Kimi Linear"], "4.5", ["Kimi："]),
    ("SenseNova", "商汤 日日新 SenseTime", ["SenseNova-U1-8B-MoT"], "4.5", ["U1：", "问：U1-8B", "问：GEN", "问：duplicate"]),
]

TERM_SUMMARIES = {
    "Token / Batch": "Token 是分词后的词元。MBS 数每个数据副本的一次微批槽位，GBS 数一次更新的全局槽位；还须核对微批数和有效 token 数。",
    "Packing": "把多篇文本放进同一个序列槽以减少填充；独立文档仍须保留各自的注意力边界、位置和损失掩码。",
    "FLOPs / MFU / HFU": "FLOPs 计浮点运算量，一次乘加计两次。MFU 计模型有效计算相对峰值的利用率，HFU 的执行量口径还包括重算等额外计算。",
    "TGS / 吞吐": "用同一计时窗口内的有效 token 数除以耗时；集群总吞吐再除以实际卡数，得到每卡吞吐。",
    "显存账本": "分别统计参数、梯度、优化器状态、激活和临时缓冲；训练能否放下取决于同一时刻的峰值。",
    "DP / DDP": "数据并行让模型副本处理不同样本，再合并参数梯度。全局 token 平均还需对齐有效标签数与归约缩放。",
    "ZeRO / FSDP": "按阶段分片优化器状态、梯度和参数。全参数分片在计算前恢复所需权重，计算后按策略重新分片。",
    "TP": "张量并行拆分层内矩阵：按输出特征分工后拼接，按输入特征分工后归约同一输出坐标的部分和。",
    "SP": "Megatron 序列并行借用 TP 组，在逐 token 算子之间按序列保存激活，在线性投影边界配合 AllGather 与 ReduceScatter。",
    "CP": "上下文并行把一条序列的激活分给多个 rank。注意力须交换或汇总远端历史，并在反向把梯度归还原位置。",
    "PP / VPP": "流水线并行沿模型深度分层，级间传激活与梯度。虚拟流水让同一设备持有多段层，调度同时影响气泡和激活峰值。",
    "EP / ETP": "EP 将不同专家放到不同设备；ETP 再切分单个专家的矩阵。派发、回程和负载偏斜都影响整步时间。",
    "GTP / MoT": "XLM GTP 持有权重分片，执行时按需聚合，梯度再归约回分片。MoT 的理解与生成分支须核对空输入、多步更新和缓冲寿命。",
    "GEMM": "矩阵乘 Y=XW。前向按输入通道求和，反向分别计算输入梯度 GWᵀ 与权重梯度 XᵀG。",
    "RMSNorm / LayerNorm": "RMSNorm 用本行均方根缩放；LayerNorm 还先减均值。两者共享行内统计量，但反向公式不同。",
    "SwiGLU": "同一输入产生 gate 与 up 投影，输出为 SiLU(gate) 与 up 的逐元素乘积；反向沿乘积法则回到两支。",
    "RoPE": "旋转位置编码在头内的通道对上按位置旋转向量；反向用转置旋转将梯度送回原坐标。",
    "Softmax": "将分数变成和为一的权重。稳定实现先减最大值；反向需用本行的概率与上游梯度做一次加权归约。",
    "词表并行交叉熵": "词表分片时先合并全局最大值与指数和，再取目标词分数；反向在目标所属分片减去标签贡献。",
    "AdamW": "保存梯度的一阶矩、二阶矩及步号，做偏差校正和自适应更新，并单独施加解耦权重衰减。",
    "FlashAttention": "分块计算注意力并用在线 softmax 合并结果，减少大概率矩阵的显存读写；反向可利用保存的统计量复算。",
    "Online Softmax / LSE": "分块维护最大值、指数和与加权输出，以统一尺度合并各块；LSE 是反向恢复概率所用的归一化统计量。",
    "CUDA / Triton": "把张量工作分给线程块或 Triton program，再检查线程、warp、寄存器、共享内存和访存布局。",
    "Swizzle / Bank 冲突": "共享内存按 bank 服务访问；Padding 或 XOR Swizzle 改变物理地址分布，减少同轮访问的冲突。",
    "Roofline": "用 FLOPs/字节表示算术强度，以计算峰值和内存带宽估计性能上限，再用实测时间线定位瓶颈。",
    "BF16 / FP8 / FP4": "低精度改变表示范围、舍入误差与传输量。核对量化尺度、累积精度、矩阵布局和多步参数更新。",
    "AllReduce": "把各 rank 对相同坐标的贡献归约，并把结果交给每个 rank；求和语义的可微反向同样归约输出梯度。",
    "AllGather": "按来源顺序拼接分片，让每个 rank 获得完整结果；其一般可微反向将对应梯度相加并散回源分片。",
    "ReduceScatter": "先对相同坐标求和，再让各 rank 只保留结果的一段；等分片 SUM 语义的反向为 AllGather。",
    "AllToAll": "每个源按目的 rank 发送不同数据块。反向沿原路由送回梯度；变长时还须交换分割长度与排列。",
    "Ring / Tree": "环与树用不同的步骤和依赖组织集合通信；消息大小、启动成本、带宽及共享网卡影响实际选择。",
    "MoE": "路由器为每个 token 选少量专家，派发后各专家执行，再按槽位归还并加权合并。总参数量与活跃计算量分别记账。",
    "MLA": "多头潜在注意力通过低秩状态表示历史 KV；查阅状态维度、投影吸收，以及位置分支如何参与打分。",
    "DSA": "用索引器选出当前 query 要访问的历史位置；核对稀疏分数、因果和文档可见性，以及训练迁移的边界。",
    "CSA / HCA / SWA": "对照压缩历史与滑动窗口的可见范围，检查两路输出如何归一化，以及 mHC 怎样混合残差流。",
    "CSA2 / CED": "沿分组压缩、缓存保存和查询使用追踪状态所有权，核对压缩状态与原始 token 之间的映射。",
    "Gated DeltaNet": "用门控递推状态保存历史，通过写入规则更新状态；两 chunk 算例检查跨边界状态和反向依赖。",
    "QSA": "用索引器选择历史位置，区分索引压缩与主注意力所读取的 K/V；再核对 CP 下的通信路径。",
    "NVLink / PCIe / IB / RoCE": "区分 GPU 互联、GPU 到网卡和跨机网络；统一单向字节率，沿共享链路核算实际带宽。",
    "Timeline / 关键路径": "从参数更新完成时刻回溯最晚前驱，结合计算、通信、排队与事件等待，定位真正限制整步的依赖。",
    "通信重叠": "通信发起早不等于被隐藏。找到通信结果的第一位消费者，量出无法被独立工作覆盖的等待。",
    "重算 / Offload": "重算用额外计算换激活存储；卸载把存储移到其他设备。选择时同时核对存活期、回取时间与整步峰值。",
    "Rollout / Agent": "采样模型动作，执行工具并收集环境观察。训练记录须保留真实前缀、动作 token、行为概率、奖励和权重版本。",
    "PPO": "用奖励与价值预测计算优势，再以当前策略相对冻结旧策略的概率比构造裁剪目标；动作、掩码和归约分母须一致。",
    "DPO": "从同题的偏好回答对构造训练目标，比较策略与参考模型对优选、劣选回答的相对概率。",
    "GRPO": "比较同题多次回答的奖励，形成组相对优势。轨迹拆成多行时仍需明确原尝试归属和损失权重。",
    "Checkpoint 转换": "按全局参数坐标检查键名、形状、分片、轴顺序和分支映射，再用固定输入验证装载后的实际计算。",
    "训练适配 / Smoke": "从静态与 CPU 检查、单卡或最小拓扑参考，逐步到并行轴验证、整网多步精度和稳态性能验收。",
    "Agent 沙箱 / 代理": "按环境创建、生成请求、工具执行、评分与入队逐段计数，区分代理隧道、TLS、应用响应与轨迹接收问题。",
}


class PlainText(HTMLParser):
    """Search visible text, excluding the duplicate TeX in MathML annotations."""
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"annotation", "script", "style"}:
            self.skip += 1
        if tag in {"p", "li", "th", "td", "figcaption", "h3", "h4", "br"}:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"annotation", "script", "style"}:
            self.skip -= 1
        if tag in {"p", "li", "th", "td", "figcaption"}:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def plain(html):
    parser = PlainText()
    parser.feed(html)
    return re.sub(r"\s+", " ", "".join(parser.parts)).strip()


def purpose(title, section):
    for pattern, label in [
        ("排障|失败|诊断|错误|偏差|定位|OOM", "故障定位"),
        ("核验|验收|验证|检查|对照|smoke", "正确性验证"),
        ("反向|梯度|损失|loss|PPO|DPO|GRPO", "梯度推导"),
        ("显存|保存|释放|重算|卸载|寿命", "内存优化"),
        ("字节|容量|预算|估算|计算量|账本|外推", "资源估算"),
        ("吞吐|MFU|HFU|计时|测量|基准|trace|时间线", "性能度量"),
        ("重叠|融合|热点|优化|并发|流水|吞吐", "性能调优"),
        ("调度|负载|路由|气泡", "调度策略"),
        ("拓扑|通信|AllGather|ReduceScatter|AllReduce|AllToAll|Ring", "通信分析"),
        ("恢复|重试|故障", "故障恢复"),
        ("适配|接入|轨迹|运行|发布|权重|配置", "系统设计"),
    ]:
        if re.search(pattern, title, re.I):
            return label
    return "系统设计" if section.startswith(("8.", "9.", "A.")) else "计算原理"


def build_quick(root, dist, index, bodies, diagrams, diagram):
    points = []
    for url, title, chapter, raw, _keywords in index:
        fragment = unquote(url.split("#", 1)[1])
        match = re.match(r"topic-([0-9ar]+)-(\d+)(.*)", fragment)
        section = match[1].upper() + "." + match[2]
        body = bodies[section, title if match[3] else ""]
        # These widgets are initialized by the full reader; expose their working source.
        for widget in diagrams.finditer(raw):
            if widget[1] in {"pipeline", "ring", "scale", "curve"}:
                body = body.replace(diagram(*widget.groups()),
                    f'<p><a data-reader-link href="{escape(url)}">打开交互图：{escape(widget[2])}</a></p>')
        text = plain(body)
        first_p = re.search(r"<p>(.*?)</p>", body, re.S)
        summary = plain(first_p[1]) if first_p else text
        summary = summary[:200] + ("…" if len(summary) > 200 else "")
        # Local figure references stay in the detail. Links outside it go to the chapter.
        local_ids = set(re.findall(r'\bid="([^"]+)"', body))
        def local_link(m):
            target = unquote(m[1])
            return m[0] if target in local_ids else f'href="{url.split("#")[0]}#{m[1]}"'
        body = re.sub(r'href="#([^"]+)"', local_link, body)
        points.append({
            "id": "k" + sha256(url.encode()).hexdigest()[:12], "url": url,
            "name": re.sub(r"^问[：:]\s*", "", title), "title": title,
            "topic": TOPICS[section], "task": purpose(title, section),
            "aliases": "", "summary": summary, "html": body, "searchText": text,
            "section": section, "fragment": fragment, "chapter": chapter,
        })
    # Add immediate children without duplicating their full prose under every parent.
    children = {p["id"]: [] for p in points}
    for child in points:
        parents = [p for p in points if p["section"] == child["section"]
                   and child["fragment"].startswith(p["fragment"] + "-")]
        if parents:
            parent = max(parents, key=lambda p: len(p["fragment"]))
            children[parent["id"]].append(child)
    for point in points:
        descendants = children[point["id"]]
        if descendants:
            links = "".join(f'<li><a data-related="{p["id"]}" href="#quick/all/{p["id"]}">{escape(p["name"])}</a></li>' for p in descendants)
            point["html"] += f'<div class="term-secondary"><strong>继续查阅</strong><ul>{links}</ul></div>'
            if not point["summary"]:
                point["summary"] = "包含：" + "、".join(p["name"] for p in descendants)
        if not point["summary"] or not point["html"].strip():
            raise ValueError(f'Empty quick detail: {point["url"]}')
    terms = []
    for name, aliases, section, title_match, *exact in TERMS:
        candidates = [p for p in points if p["section"] == section and
                      (p["title"] == title_match if exact else title_match in p["title"])]
        if not candidates:
            raise ValueError(f"Unknown term destination: {name}")
        target = candidates[0]
        terms.append({"id": "g" + sha256(name.encode()).hexdigest()[:12], "name": name,
                      "aliases": aliases, "target": target["id"], "summary": TERM_SUMMARIES[name]})
        target["aliases"] = " | ".join(filter(None, [target["aliases"], name, aliases]))
    models = []
    for series, aliases, names, section, prefixes in MODEL_GROUPS:
        roots = [p for p in points if p["section"] == section
                 and any(p["title"].startswith(prefix) for prefix in prefixes)]
        included = [p for p in points if p["section"] == section and any(
            p is ancestor or p["fragment"].startswith(ancestor["fragment"] + "-") for ancestor in roots)]
        if not included:
            raise ValueError(f"Empty model group: {names}")
        models.append({"series": series, "aliases": aliases, "models": names,
                       "ids": [p["id"] for p in included]})
    payload = {"points": points, "terms": terms, "models": models, "domains": DOMAIN_TOPICS}
    (dist / "quick-data.js").write_text("const quickData = " + json.dumps(payload, ensure_ascii=False) + ";\n")
    for asset in ["quick.css", "quick.js"]:
        (dist / asset).write_text((root / asset).read_text())
    page = (root / "quick-template.html").read_text()
    for asset in ["quick.css", "quick.js", "quick-data.js"]:
        version = sha256((dist / asset).read_bytes()).hexdigest()[:12]
        page = page.replace(f'"{asset}"', f'"{asset}?v={version}"')
    (dist / "quick.html").write_text(page)
