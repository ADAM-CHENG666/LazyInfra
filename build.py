"""Build the static tutorial from local Markdown chapters. Requires Mistune 3."""
from html import escape
from hashlib import sha256
from mistune import BlockState
import json
from pathlib import Path
import re
from urllib.parse import quote

from book_plates import PlateLibrary
from math_render import create_renderer

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
PLATES = PlateLibrary(ROOT)
PAGES = {
    "foundations": ("训练基础", "MFU HFU TGS FLOPs 显存"),
    "parallel": ("并行与切分", "DP TP SP CP PP EP ETP GTP MoT FSDP ZeRO"),
    "operators": ("算子与 CUDA", "RMSNorm SwiGLU RoPE FP8 FlashAttention GEMM"),
    "communication": ("通信与拓扑", "AllReduce AllGather ReduceScatter AllToAll NCCL Ring RDMA"),
    "architectures": ("Dense 与 MoE", "Llama MoE GLM MiniMax Kimi U1"),
    "deepseek": ("DeepSeek 谱系", "DeepSeek DSA CSA HCA CSA2 mHC Engram"),
    "qwen": ("Qwen 谱系与 CP", "Qwen GDN QSA DeltaNet"),
    "adaptation": ("新模型适配", "checkpoint converter loader mcore-bridge"),
    "training-onboarding": ("训练适配实战", "模型适配 新模型 单卡 多卡 smoke GTP DSV4 Qwen GLM checkpoint"),
    "hardware": ("硬件速查", "GPU H100 B300 NVLink PCIe IB RoCE"),
    "performance": ("速度优化", "16 卡 384 512 overlap MFU Timeline"),
    "rl": ("RL 与 Agent", "PPO DPO GRPO Rollout Verl Mimo"),
    "rl-onboarding": ("RL 联调实战", "RL 新模型 沙箱 代理 NO_PROXY 0 turns logprob 环境"),
    "labs": ("实验与案例", "实验 历史 案例 练习"),
    "reference": ("知识点速查", "速查手册 术语 公式 并行 Collective 故障 诊断"),
}
MARKDOWN = create_renderer()
TEMPLATE = (ROOT / "template.html").read_text()
SOURCES = {slug: (ROOT / "chapters" / f"{slug}.md").read_text() for slug in PAGES}
SECTIONS = re.compile(r"^## ([\w]+\.[\d]+) (.+)$", re.M)
SUBSECTIONS = re.compile(r"^(#{3,4}) (.+)$", re.M)
DETAILS = {
    "communication": {
        "3.1": ("collectives", "张量所有权与集体通信", "跟踪不同 rank 上的张量，理解集体通信的输入、输出与反向算子。"),
    },
    "parallel": {
        "1.2": ("tensor-parallel", "TP 与 SP", "用可手算的矩阵跟踪特征切分与序列切分的前向、反向和通信。"),
        "1.3": ("context-parallel", "长上下文与 CP", "对照 AG、Ring 和 A2A 的布局、可见范围、代价和梯度归位。"),
        "1.4": ("pipeline-parallel", "流水线并行与调度", "把层分给多个 stage，计算激活存活期、流水线气泡和跨 stage 消息。"),
        "1.5": ("expert-parallel", "EP、ETP 与专家负载", "跟踪 token 派发、专家执行、回传以及不均衡的影响。"),
        "1.6": ("parallel-layout", "GTP 与多维并行布局", "先跟踪 MoT 权重分片在一次前向和反向中何时聚合、何时释放，再把每个 rank 放回完整的并行布局，核对哪些组共享设备和链路。"),
        "1.7": ("parallel-layout", "GTP 与多维并行布局", "先跟踪 MoT 权重分片在一次前向和反向中何时聚合、何时释放，再把每个 rank 放回完整的并行布局，核对哪些组共享设备和链路。"),
    },
    "operators": {
        "2.2": ("attention", "Attention 与 FlashAttention", "从 QKV 到反向，逐步推导在线 softmax、FlashAttention 和常见稀疏路径。"),
        "2.3": ("cuda-precision", "CUDA、低精度与算子验证", "从线程如何计算一行Softmax，到GEMM的数据复用与流水线；再理解低精度误差，用RMSNorm完成数值对照和计时。"),
        "2.4": ("cuda-precision", "CUDA、低精度与算子验证", "从线程如何计算一行Softmax，到GEMM的数据复用与流水线；再理解低精度误差，用RMSNorm完成数值对照和计时。"),
        "2.5": ("cuda-precision", "CUDA、低精度与算子验证", "从线程如何计算一行Softmax，到GEMM的数据复用与流水线；再理解低精度误差，用RMSNorm完成数值对照和计时。"),
        "2.6": ("inference-systems", "推理通信与缓存调度", "从专家通信的固定成本出发，比较缓存亲和与排队，再用负载仿真选择部署配置。"),
    },
    "architectures": {
        "4.5": ("model-variants", "其他模型与多模态结构", "用统一账本对比 GLM、MiniMax、Kimi 和多模态实例。"),
    },
    "performance": {
        "6.5": ("scale-out", "16 卡到 384–512 卡", "在两机上测出算子时间和跨机通信量，再按目标拓扑估算步时范围。把各项优化组合起来后，用同一批输入复核精度和整步收益。"),
        "6.6": ("scale-out", "16 卡到 384–512 卡", "在两机上测出算子时间和跨机通信量，再按目标拓扑估算步时范围。把各项优化组合起来后，用同一批输入复核精度和整步收益。"),
    },
    "rl": {
        "7.2": ("agent-rollout", "外部 Agent 与轨迹采集", "沿同一个任务的轨迹，跟踪工具调用、环境反馈和训练样本的形成。"),
        "7.3": ("rl-objectives", "PPO、DPO 与 GRPO", "从奖励和行为概率开始，手算三类目标及其归约。"),
        "7.4": ("rl-runtime", "异步运行与模型接入", "跟踪权重发布、异步采样与故障恢复，再逐项验证新模型的训练和生成接口。"),
        "7.5": ("rl-runtime", "异步运行与模型接入", "跟踪权重发布、异步采样与故障恢复，再逐项验证新模型的训练和生成接口。"),
    },
}
DETAIL_PARENTS = {}
MOVED = {}
BOOK_PARTS = (
    ("basics", "导论 · 训练基础", ("foundations",)),
    ("parallelism", "第 1 章 · 并行与切分", ("parallel", "tensor-parallel", "context-parallel", "pipeline-parallel", "expert-parallel", "parallel-layout")),
    ("systems", "第 2 章 · 算子与 CUDA", ("operators", "attention", "cuda-precision", "inference-systems")),
    ("communication", "第 3 章 · 通信与拓扑", ("collectives", "communication")),
    ("models", "第 4 章 · 模型架构与适配", ("architectures", "deepseek", "qwen", "model-variants", "adaptation")),
    ("hardware", "第 5 章 · 训练硬件", ("hardware",)),
    ("performance", "第 6 章 · 性能优化", ("performance", "scale-out")),
    ("agent-rl", "第 7 章 · 强化学习与 Agent", ("rl", "agent-rollout", "rl-objectives", "rl-runtime")),
    ("training-onboarding", "第 8 章 · 训练适配实战", ("training-onboarding",)),
    ("rl-onboarding", "第 9 章 · RL 联调实战", ("rl-onboarding",)),
    ("appendix", "附录 A · 实验与案例", ("labs",)),
    ("reference", "附录 R · 知识点速查", ("reference",)),
)
READING_ORDER = tuple(slug for _, _, pages in BOOK_PARTS for slug in pages)
DIAGRAMS = re.compile(r"^:::(flow|bars|schedule|pipeline|ring|scale|curve) ([^\n]+)\n(.*?)^:::$", re.M | re.S)
INDEX = []
TARGETS = {}
QUICK_BODIES = {}


def diagram_label(text):
    # Diagram captions and cells contain inline math but never block Markdown.
    state = BlockState()
    return MARKDOWN.renderer(MARKDOWN.inline(text, state.env), state)


def diagram(kind, title, raw):
    caption = f"<figcaption>{diagram_label(title)}</figcaption>"
    raw_title = title
    title = escape(title)
    if kind == "flow":
        cells = []
        for step in raw.strip().split(" > "):
            name, _, description = step.partition("｜")
            detail = f"<small>{diagram_label(description)}</small>" if description else ""
            cells.append(f"<li><strong>{diagram_label(name)}</strong>{detail}</li>")
        return (f'<details class="step-notes"><summary>{diagram_label(raw_title)}</summary>'
                f'<ol>{"".join(cells)}</ol></details>')
    elif kind == "bars":
        rows = [line.rsplit("|", 1) for line in raw.strip().splitlines()]
        values = "".join(f'<tr><th scope="row">{diagram_label(label)}</th><td>{escape(value)}</td></tr>' for label, value in rows)
        return (f'<div class="table-wrap"><table><caption>{diagram_label(raw_title)}</caption>'
                f'<tbody>{values}</tbody></table></div>')
    elif kind == "schedule":
        rows = [line.split("|", 1) for line in raw.strip().splitlines()]
        count = len(rows[0][1].split())
        if any(len(values.split()) != count for _, values in rows):
            raise ValueError(f"Unequal row lengths in {title}")
        if rows[0][0] in {"阶段", "逻辑时段", "设备时钟", "位置", "观测点", "层号"}:
            axis, labels = rows.pop(0)
            ticks = labels.split()
        else:
            axis, ticks = "时段", [str(i + 1) for i in range(count)]
        header = '<tr>' + ''.join(f'<th scope="col">{escape(label)}</th>'
                                  for label in [axis, *ticks]) + '</tr>'
        matrix = []
        for name, sequence in rows:
            blocks = "".join(
                f'<td class="stage-{escape(block[0])}">{diagram_label(block)}</td>' for block in sequence.split()
            )
            matrix.append(f'<tr><th scope="row">{diagram_label(name)}</th>{blocks}</tr>')
        body = (f'<div class="table-wrap" tabindex="0"><table class="schedule"><thead>{header}</thead>'
                f'<tbody>{"".join(matrix)}</tbody></table></div>')
    elif kind == "pipeline":
        body = """<div class="pipeline-demo">
<div class="pipeline-controls">
<label>调度 <select name="policy"><option value="fill">Fill/drain</option><option value="interleave">1F1B</option></select></label>
<label>Stage 数 <select name="stages"><option>2</option><option>3</option><option>4</option><option>8</option></select></label>
<label>Microbatch 数 <select name="batches"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select></label>
</div><p>每次前向 F 和反向 B 各占一格，通信耗时设为零。空格表示该 stage 在等待依赖。</p>
<div class="table-wrap" tabindex="0"><table class="schedule"></table></div>
<output aria-live="polite"></output></div>"""
    elif kind == "curve":
        data = []
        rows = []
        for line in raw.strip().splitlines():
            label, points = line.split("|", 1)
            coordinates = [tuple(map(float, point.split(","))) for point in points.split()]
            data.append([label, coordinates])
            rows.extend(f'<tr><th scope="row">{escape(label)}</th><td>{x:g}</td><td>{y:g}</td></tr>'
                        for x, y in coordinates)
        encoded = escape(json.dumps(data, ensure_ascii=False), quote=True)
        legend = "".join(f'<li>{escape(label)}</li>' for label, _ in data)
        body = (f'<canvas class="curve" role="img" aria-label="{title}" data-series="{encoded}" '
                'width="800" height="340"></canvas>'
                f'<ul class="chart-legend">{legend}</ul>'
                '<details><summary>查看取点数据</summary><table class="curve-data">'
                '<thead><tr><th>系列</th><th>x</th><th>y</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></details>')
    elif kind == "ring":
        body = '''<div class="ring-demo">
<div class="ring-bar"><label for="ring-step">轮次</label>
<input id="ring-step" type="range" min="0" max="6" value="0">
<output id="ring-phase" for="ring-step">初始分块</output></div>
<div class="ring-grid" id="ring-grid" aria-label="各 rank 上的数据块"></div>
<div id="ring-transfers" aria-live="polite"></div><small>块 B0–B3。绿色是有效的完整归约结果，其余为 local 或 partial；发送读取该轮开始时的值。</small></div>'''
    elif kind == "scale":
        body = '''<div class="scale"><label for="nodes">目标节点数</label>
<input id="nodes" type="range" min="48" max="64" step="4" value="48">
<output id="scale-value" for="nodes">48 节点 · 384 卡</output>
<small>每节点 8 卡</small></div>
<div class="scale"><label for="estimate-layout">出口流量来源</label>
<select id="estimate-layout"><option value="manual">手动输入</option>
<option value="1" selected>四环共享出口 · 每环一条出节点边</option>
<option value="2">四环共享出口 · 每环两条出节点边</option></select></div>
<p id="estimate-layout-detail">按实际进程组、算法和环次序计算切面消息量。</p>
<div class="estimate-fields">
<label>切面消息 (MB)<input id="estimate-bytes" type="number" min="0" step="any" value="192.937984" required></label>
<label>带宽下界 (GB/s)<input id="estimate-low" type="number" min="0.1" step="any" value="20" required></label>
<label>带宽上界 (GB/s)<input id="estimate-high" type="number" min="0.1" step="any" value="40" required></label>
<label>慢路径流量系数<input id="estimate-skew" type="number" min="1" step="any" value="1" required></label>
<label>计算窗口 (ms)<input id="estimate-work" type="number" min="0" step="any" value="8" required></label>
</div>
<output id="estimate-result" aria-live="polite">带宽项 4.82–9.65 ms；理想暴露 0.00–1.65 ms</output>
<p><small>带宽以十进制 GB/s 计，计算窗口只计独立工作。估算不含启动、排队与并发争用。</small></p>'''
    return f'<figure class="flow diagram-{kind}">{caption}{body}</figure>'


INLINE_DIAGRAM = re.compile(
    r'<p>(<a href="([\w-]+)\.svg"><img src="\2\.svg" alt="([^"]*)"\s*/?></a>)</p>'
)


def inline_diagram(match):
    image, name, caption = match.groups()
    return (f'<figure class="inline-diagram" id="diagram-{name}">{image}'
            f'<figcaption>{caption}</figcaption></figure>')


def render_prose(markdown):
    html = INLINE_DIAGRAM.sub(inline_diagram, MARKDOWN(markdown))
    # Allow only empty, named bookmark spans; other raw HTML remains escaped.
    html = re.sub(
        r'<p>&lt;span id=&quot;([a-z][\w-]*)&quot;&gt;&lt;/span&gt;</p>',
        r'<span id="\1"></span>', html,
    )
    return html.replace("<table>", '<div class="table-wrap" tabindex="0"><table>').replace(
        "</table>\n", "</table></div>\n"
    )


def render(markdown):
    output = []
    cursor = 0
    for match in DIAGRAMS.finditer(markdown):
        output.append(render_prose(markdown[cursor:match.start()]))
        output.append(diagram(*match.groups()))
        cursor = match.end()
    output.append(render_prose(markdown[cursor:]))
    return "".join(output)


# Keep bookmarks and previously published links valid when a heading is edited.
HEADING_PERMALINKS = {
    ("topic-4-6", "权重分片实例：先确定坐标，再确定存储顺序"): "权重分片实例",
    ("topic-0-1", "从预测下一个 token 到一次参数更新"): "从一个词表分数算到一次参数更新",
    ("topic-2-1", "激活、旋转与索引"): "激活、旋转、索引与优化器",
    ("topic-2-1", "从形状推出线性层"): "从形状推出线性层与专家 GEMM",
    ("topic-2-1", "进阶：投影合并与片上 Softmax 的边界"): "投影合并与片上 Softmax 的边界",
    ("topic-2-3", "地址布局：全局 sector 与共享 bank"): "地址布局、管线与实际症状",
    ("topic-2-4", "量化尺度怎样决定码值"): "量化尺度和矩阵乘路径",
    ("topic-2-4", "进阶组合例：INT4 W4A4 与软件块稀疏"): "W4A4 稀疏必须同时满足数值、布局和指令约束",
    ("topic-2-5", "练习：检查 35 列 Softmax 的尾部"): "手写 Softmax：一行留在寄存器里",
    ("topic-2-6", "从请求负载估算 P/D 配比"): "从缓存仿真推到并行与 P/D 配比",
    ("topic-2-6-从缓存仿真推到并行与-p-d-配比", "用服务率筛选 P/D 配置"): "用负载仿真选择 P/D 配置",
    ("topic-2-6", "问：面经里的 TILE Cache 指什么？"): "从缓存仿真推到并行与 P/D 配比-问：面经里的 TILE Cache 指什么？",
    ("topic-2-2", "从窗口、索引和递推状态看历史信息"): "Online softmax 与反向复算-从窗口、索引和递推状态看历史信息",
    ("topic-0-2", '计算每张卡的常驻显存'): '先数一份参数有多少副本',
    ("topic-0-2", '从张量的存活时间算显存峰值'): '峰值由谁同时占用显存决定',
    ("topic-0-2", '用有效 token 和墙钟时间算吞吐'): '复算一次多卡吞吐',
    ("topic-0-2", '从模型计算量推到 MFU 和 HFU'): '用逐层账本核对 6PT',
    ("topic-1-1", '问：单机 8 卡、MBS1/32K 时，FSDP 切什么？为什么仍可能 OOM？'): '问：单机 8 卡、MBS1/32K 时，FSDP 切什么？为什么同样八卡 GTP 可能 OOM？',
}


def subanchor(parent, title):
    title = HEADING_PERMALINKS.get((parent, title), title)
    return parent + "-" + re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")


def subsections(body, anchor):
    headings = list(SUBSECTIONS.finditer(body))
    parent = anchor
    in_question = False
    for i, heading in enumerate(headings):
        marks, label = heading.groups()
        level = len(marks)
        if level == 3:
            parent = subanchor(anchor, label)
            target = parent
            in_question = is_question(label)
        else:
            target = subanchor(parent, label)
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        yield level, label, target, body[heading.end():end], in_question


def split_chapters():
    for parent, details in DETAILS.items():
        raw = SOURCES[parent]
        headings = list(SECTIONS.finditer(raw))
        pieces = [raw[:headings[0].start()]]
        for i, heading in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(raw)
            number = heading[1]
            if number not in details:
                pieces.append(raw[heading.start():end])
                continue
            slug, title, description = details[number]
            topic = "topic-" + number.replace(".", "-").lower()
            if slug not in SOURCES:
                SOURCES[slug] = f"# {title}\n\n> {description}\n\n"
            SOURCES[slug] += raw[heading.start():end].rstrip() + "\n\n"
            destination = f"{slug}.html#{topic}"
            pieces.append(heading[0] + f"\n\n{description} [阅读完整专题]({destination})\n\n")
            DETAIL_PARENTS[slug] = parent
            MOVED[f"{parent}.html#{topic}"] = destination
            for _, _, anchor, _, _ in subsections(raw[heading.end():end], topic):
                fragment = quote(anchor)
                MOVED[f"{parent}.html#{fragment}"] = f"{slug}.html#{fragment}"
        SOURCES[parent] = "".join(pieces)


def is_question(label):
    return label.startswith(("问：", "问:"))


def chapter_title(slug):
    return SOURCES[slug].splitlines()[0][2:]


def section_index(slug, anchor, title, body, fallback_keywords=""):
    url = f"{slug}.html#{quote(anchor)}"
    INDEX.append([url, title, PAGES[DETAIL_PARENTS.get(slug, slug)][0], body[:subhead_start(body)], fallback_keywords])
    TARGETS[quote(anchor)] = url


def subhead_start(body):
    match = SUBSECTIONS.search(body)
    return match.start() if match else len(body)


split_chapters()


TOPIC_HEADINGS = {}
PAGE_TOPICS = {slug: [] for slug in READING_ORDER}
for slug in READING_ORDER:
    raw = SOURCES[slug]
    headings = list(SECTIONS.finditer(raw))
    for index, match in enumerate(headings):
        number, title = match.groups()
        anchor = "topic-" + number.replace(".", "-").lower()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw)
        body = raw[match.end():end]
        if f"{slug}.html#{anchor}" in MOVED:
            continue
        PAGE_TOPICS[slug].append((number, title, anchor))
        section_index(slug, anchor, title, body, PAGES[DETAIL_PARENTS.get(slug, slug)][1])
        headings_by_kind = {"main": [], "faq": [], "appendix": []}
        for level, label, target, subsection, question in subsections(body, anchor):
            kind = "faq" if question else "main"
            if (number, label) == ("0.2", "术语速查"):
                kind = "appendix"
            headings_by_kind[kind].append((level, label, target))
            section_index(slug, target, label, subsection)
        TOPIC_HEADINGS[anchor] = headings_by_kind


# Fail the build if a page or a numbered section disappears from the book.
if set(READING_ORDER) != set(SOURCES) or len(READING_ORDER) != len(SOURCES):
    raise ValueError("Every article page must appear exactly once in the book contents")
for prefix, (_, title, pages) in zip((*map(str, range(10)), "A", "R"), BOOK_PARTS, strict=True):
    numbers = [number for slug in pages for number, _, _ in PAGE_TOPICS[slug]]
    if not numbers or numbers != [f"{prefix}.{i}" for i in range(1, len(numbers) + 1)]:
        raise ValueError(f"Missing or out-of-order section in {title}: {numbers}")


# Existing bookmarks and the old single-page index use titles in their fragments.
for section, old_title, new_title in (
    ("topic-7-1", "问：预训练、SFT 和 rollout 的 loss 分别算哪些 token？推理也要 padding 吗？", "问：预训练、SFT 和在线 RL 更新分别对哪些 token 算损失？rollout 推理也要 padding 吗？"),
    ("topic-9-4", "问：四个答案都正确，GRPO 的组内优势还可能非零吗？", "四个答案都正确，怎么算组内优势？"),
    ("topic-9-2", "重试后如何保证一个任务只贡献一份有效样本", "重试后如何保证每个逻辑槽位只贡献一份有效样本"),
    ("topic-r-5", "从第二次更新的偏差回溯第一个错误张量", "从第二次前向的偏差回溯第一个错误张量"),
    ("topic-5-3", "问：歧义中的“每卡 200 GB/s”能乘以卡数当作机外带宽吗？",
                 "问：机内环边的 200 GB/s 能乘以卡数当作机外带宽吗？"),
    ("topic-a-2", "四次任务为何能写出七条轨迹", "同一题的四次尝试为何能写出七条轨迹"),
    ("topic-4-5", "问：42 层之前会切图吗，二维或三轴 RoPE 是否操作像素？",
                 "问：U1-8B-MoT 的 42 层之前会切图吗，三轴 RoPE 是否操作像素？"),
):
    old = quote(subanchor(section, old_title))
    new = quote(subanchor(section, new_title))
    destination = TARGETS[new]
    TARGETS[old] = destination
    canonical_page = destination.split("#", 1)[0]
    MOVED[f"{canonical_page}#{old}"] = destination
    for parent_url, child_url in list(MOVED.items()):
        if child_url == destination and parent_url.endswith("#" + new):
            MOVED[parent_url.split("#", 1)[0] + "#" + old] = destination

# The former model-adaptation chapter used site-specific headings. Keep old
# bookmarks useful after replacing it with a framework-neutral workflow.
for old_title, new_title in (
    ("把适配变成可定位的契约", "先判断“新”在哪里"),
    ("GLM-5.3-Flash 的 XLM 纵切", "组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core"),
    ("具体验收顺序与失败处理", "所有组合都按同一顺序验收"),
    ("问：build_model 从哪一步进入，各种并行又在哪一步生效？", "组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core"),
    ("问：GLM Loader 和 Bridge 各复用了什么，自定义层或自定义权重应该改哪里？", "组合 A：Qwen3-Next 接入 Swift、Bridge 与 Megatron Core"),
    ("问：模型 Spec、模型特化和 LoRA 是同一类改动吗？", "组合 C：Transformers、TRL、PEFT 与 DeepSpeed 接入 Qwen3-0.6B"),
    ("问：适配是谁做的、是搬官方代码吗，为什么不直接升到最新版本？", "先判断“新”在哪里"),
    ("问：对比 ms-swift 与 LazyLLM，如何看自己的实现和对后端的依赖？", "三种组合怎样分工"),
):
    old = quote(subanchor("topic-4-6", old_title))
    new = quote(subanchor("topic-4-6", new_title))
    destination = TARGETS[new]
    TARGETS[old] = destination
    MOVED["adaptation.html#" + old] = destination

old_dsv4_layout = quote(subanchor("topic-4-6", "问：dsv4_single 为什么用 3113，3122 和 3221 会怎样？"))
MOVED["adaptation.html#" + old_dsv4_layout] = "pipeline-parallel.html#topic-1-4"
TARGETS[old_dsv4_layout] = "pipeline-parallel.html#topic-1-4"


# Preserve entry points for teaching material promoted or moved across sections.
old_async = quote(subanchor(subanchor("topic-2-3", "地址布局、管线与实际症状"), "异步流水与缓冲复用"))
new_async = quote(subanchor("topic-2-3", "异步流水与缓冲复用"))
async_destination = TARGETS[new_async]
TARGETS[old_async] = async_destination
MOVED["cuda-precision.html#" + old_async] = async_destination
MOVED["operators.html#" + old_async] = async_destination

for title in ("复盘例题：历史 MoT 生命周期变化", "证据入口与范围", "历史提问与可复查边界"):
    old = quote(subanchor("topic-a-3", title))
    new = quote(subanchor("topic-a-2", title))
    MOVED["labs.html#" + old] = "labs.html#" + new
    TARGETS[old] = "labs.html#" + new

# These two SP/CP explanations now start only after CP is introduced in §1.3.
for title in ("问：SP 是否另外占卡？为什么不能只扩大 CP？", "SP 与 CP 同时启用时拼哪些行"):
    old = quote(subanchor("topic-1-2", title))
    new = quote(subanchor("topic-1-3", title))
    destination = TARGETS[new]
    TARGETS[old] = destination
    MOVED["tensor-parallel.html#" + old] = destination
    MOVED["parallel.html#" + old] = destination

moved_figure_pages = {
    "fig-0-1-10": ("foundations.html", "parallel-layout.html"),
    "fig-7-1-3": ("rl.html", "rl-objectives.html"),
    "fig-7-1-5": ("rl.html", "rl-runtime.html"),
    "fig-7-4-7": ("rl-runtime.html", "rl-objectives.html"),
    "fig-7-4-8": ("rl-runtime.html", "rl-objectives.html"),
    "fig-9-4-1": ("rl-onboarding.html", "rl-objectives.html"),
}
for plates in PLATES.groups.values():
    for plate in plates:
        if plate["anchor_id"] in moved_figure_pages:
            old_page, new_page = moved_figure_pages[plate["anchor_id"]]
            fragment = quote(plate["anchor_id"])
            MOVED[old_page + "#" + fragment] = new_page + "#" + fragment
            if old_page == "rl-runtime.html":
                MOVED["agent-rollout.html#" + fragment] = new_page + "#" + fragment

# Consolidated figures retain their old fragment IDs beside the surviving image.
# Also keep entry points from the former chapter page and the original index.
for (number, _), plates in PLATES.groups.items():
    topic = quote("topic-" + number.replace(".", "-").lower())
    page = TARGETS[topic].split("#", 1)[0]
    slug = page.removesuffix(".html")
    parent = DETAIL_PARENTS.get(slug, slug) + ".html"
    for plate in plates:
        destination = page + "#" + quote(plate["anchor_id"])
        for alias in plate.get("anchor_aliases", []):
            fragment = quote(alias)
            TARGETS[fragment] = destination
            if parent != page:
                MOVED[parent + "#" + fragment] = destination

# Some redundant illustrations are replaced by an existing table or worked example.
active_figure_ids = {anchor for plates in PLATES.groups.values() for plate in plates
                     for anchor in [plate["anchor_id"], *plate.get("anchor_aliases", [])]}
retired_ids = set()
for redirect in json.loads((ROOT / "figure_redirects.json").read_text()):
    anchor = redirect["anchor_id"]
    if anchor in active_figure_ids or anchor in retired_ids:
        raise ValueError(f"Figure redirect shadows an existing bookmark: {anchor}")
    retired_ids.add(anchor)
    target = redirect["target_anchor"]
    fragment = quote(target)
    if fragment not in TARGETS:
        pages = [slug for slug, source in SOURCES.items() if f'id="{target}"' in source]
        if len(pages) != 1:
            raise ValueError(f"Figure replacement must have one precise target: {target}")
        TARGETS[fragment] = pages[0] + ".html#" + fragment
    destination = TARGETS[fragment]
    TARGETS[quote(anchor)] = destination
    MOVED[redirect["original_page"] + "#" + quote(anchor)] = destination
    original_slug = redirect["original_page"].removesuffix(".html")
    if original_slug in DETAIL_PARENTS:
        MOVED[DETAIL_PARENTS[original_slug] + ".html#" + quote(anchor)] = destination


# Keep the original architecture overview bookmarks after moving it to hardware.
old_architecture = quote(subanchor("topic-2-3", "从 Ampere 到 Blackwell，谁负责搬运、计算与保存结果"))
new_architecture = quote(subanchor("topic-5-1", "从 Ampere 到 Blackwell，谁负责搬运、计算与保存结果"))
architecture_url = "hardware.html#" + new_architecture
TARGETS[old_architecture] = architecture_url
for original_page in ("operators.html", "cuda-precision.html"):
    MOVED[original_page + "#" + old_architecture] = architecture_url


# Preserve bookmarks to sections and figures formerly bundled with rollout.
for old, dest in list(MOVED.items()):
    if old.startswith("rl.html#") and dest.startswith("rl-runtime.html#"):
        MOVED["agent-rollout.html#" + old.partition("#")[2]] = dest
for (number, _), plates in PLATES.groups.items():
    if number in ("7.4", "7.5"):
        for plate in plates:
            fragment = quote(plate["anchor_id"])
            MOVED["agent-rollout.html#" + fragment] = "rl-runtime.html#" + fragment


def contents_links(pages, active=None):
    rows = []
    for slug in pages:
        current = ' class="current-page"' if slug == active else ""
        for number, title, anchor in PAGE_TOPICS[slug]:
            groups = TOPIC_HEADINGS[anchor]
            trees = []
            for kind, headings in groups.items():
                if not headings:
                    continue
                entries = [(level, f'<a href="{slug}.html#{quote(target)}">{escape(label)}</a>')
                           for level, label, target in headings]
                tree = toc_subtree(entries)
                if kind == "faq":
                    tree = f'<details class="toc-faq"><summary>常见问题（{len(entries)}）</summary>{tree}</details>'
                trees.append(tree)
            expanded = " open" if active == slug else ""
            outline = (f'<details class="topic-outline"{expanded}><summary>知识点目录</summary>'
                       f'{"".join(trees)}</details>') if trees else ""
            rows.append(f'<li><a href="{slug}.html#{anchor}"{current}>'
                        f'<span>§{number}</span> {escape(title)}</a>{outline}</li>')
    return '<ul class="section-list">' + "".join(rows) + '</ul>'


def navigation(active):
    rows = ['<ul class="book-parts">']
    for _, part, pages in BOOK_PARTS:
        opened = " open" if active in pages else ""
        rows.append(f'<li><details{opened}><summary>{escape(part)}</summary>'
                    f'{contents_links(pages, active)}</details></li>')
    rows.append('</ul><ul class="book-tools"><li><a href="quick.html#quick">知识速查</a></li><li><a href="faq.html">关键知识问答</a></li></ul>')
    return "".join(rows)


def shell(title, content, active=None):
    page = TEMPLATE
    for key, value in {
        "@@TITLE@@": escape(title),
        "@@CONTENT@@": content,
        "@@NAV@@": navigation(active),
        "@@READER_VERSION@@": sha256((ROOT / "reader.js").read_bytes()).hexdigest()[:12],
        "@@BOOK_STYLE_VERSION@@": sha256((ROOT / "book.css").read_bytes()).hexdigest()[:12],
    }.items():
        page = page.replace(key, value)
    return page


def topic_contents(body, anchor, section):
    lead = PLATES.render(section, "", body[:subhead_start(body)], render)
    QUICK_BODIES[section, ""] = lead
    reading = [lead]
    questions = []
    question_toc = []
    appendix_toc = []
    appendices = []
    toc = []
    example_open = False
    for level, label, target, subsection, in_question in subsections(body, anchor):
        if level == 3 and example_open:
            reading.append("</details>")
            example_open = False
        content = PLATES.render(section, label, subsection, render)
        QUICK_BODIES[section, label] = content
        if level == 3 and in_question:
            question_toc.append((3, f'<a href="#{quote(target)}">{escape(label)}</a>'))
            questions.append([f'<summary><h3 id="{escape(target)}">{escape(label)}</h3></summary>',
                              content])
            continue
        heading = f'<h{level} id="{escape(target)}">{escape(label)}</h{level}>'
        if in_question:
            question_toc.append((level, f'<a href="#{quote(target)}">{escape(label)}</a>'))
            questions[-1].append(heading + content)
        else:
            entry = (level, f'<a href="#{quote(target)}">{escape(label)}</a>')
            if (section, label) == ("0.2", "术语速查"):
                appendix_toc.append(entry)
                appendices.append(f'<details class="reading-aside"><summary>{heading}</summary>{content}</details>')
            else:
                toc.append(entry)
                if section.startswith("R.") and level == 3:
                    reading.append(f'<details class="worked-example"><summary>{heading}</summary>{content}')
                    example_open = True
                else:
                    reading.append(heading + content)
    if example_open:
        reading.append("</details>")
    if questions:
        reading.append('<div class="topic-questions" aria-label="本节问答">')
        for summary, *answer in questions:
            reading.append(f'<details class="topic-question">{summary}'
                           f'<div class="topic-answer">{"".join(answer)}</div></details>')
        reading.append('</div>')
    reading.extend(appendices)
    rendered = "".join(reading)
    # The quick reader reuses the same prose, figures and published figure numbers.
    anchors = re.findall(r'<figure class="book-plate" id="([^"]+)">', rendered)
    labels = {key: f"图 {section}–{i}" for i, key in enumerate(anchors, 1)}
    for key in [key for key in QUICK_BODIES if key[0] == section]:
        QUICK_BODIES[key] = re.sub(r"@@PLATE:([^@]+)@@", lambda m: labels[m[1]], QUICK_BODIES[key])
    return PLATES.number(section, rendered), toc + question_toc + appendix_toc


def toc_subtree(entries):
    if not entries:
        return ""
    rows = ["<ul>"]
    current = False
    nested = False
    for level, link in entries:
        if level == 4 and current:
            if not nested:
                rows.append("<ul>")
                nested = True
            rows.append(f"<li>{link}</li>")
            continue
        if nested:
            rows.append("</ul>")
            nested = False
        if current:
            rows.append("</li>")
        rows.append(f"<li>{link}")
        current = True
    if nested:
        rows.append("</ul>")
    rows.append("</li></ul>")
    return "".join(rows)


def article(slug, raw):
    headings = list(SECTIONS.finditer(raw))
    page_title = chapter_title(slug)
    toc = []
    sections = []
    related = []
    for i, match in enumerate(headings):
        number, label = match.groups()
        anchor = "topic-" + number.replace(".", "-").lower()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(raw)
        body = raw[match.end():end]
        moved_to = MOVED.get(f"{slug}.html#{anchor}")
        if moved_to:
            related.append(f'<li id="{anchor}"><a href="{moved_to}">'
                           f'{escape(label)}</a></li>')
            continue
        rendered, children = topic_contents(body, anchor, number)
        toc.append(f'<li><a href="#{anchor}"><span>§{number}</span> {escape(label)}</a>'
                   f'{toc_subtree(children)}</li>')
        sections.append(
            f'<section class="topic" id="{anchor}"><h2><span>§{number}</span> {escape(label)}</h2>'
            f'{rendered}</section>'
        )
    intro = render(raw[raw.index("\n") + 1:headings[0].start()])
    adjacent = []
    breadcrumb = '<a href="contents.html">全书目录</a>'
    for part_id, part, chapters in BOOK_PARTS:
        if slug in chapters:
            breadcrumb += f' · <a href="contents.html#part-{part_id}">{escape(part)}</a>'
            break
    if slug in READING_ORDER:
        index = READING_ORDER.index(slug)
        for direction, position in [("上一篇", index - 1), ("下一篇", index + 1)]:
            if 0 <= position < len(READING_ORDER):
                dest = READING_ORDER[position]
                adjacent.append(f'<a href="{dest}.html"><small>{direction}</small>{escape(chapter_title(dest))}</a>')
    pager = f'<nav class="pager" aria-label="相邻章节">{"".join(adjacent)}</nav>' if adjacent else ""
    related_links = (
        '<details class="related-chapters"><summary>本主题的其他章节</summary>'
        f'<ul>{"".join(related)}</ul></details>'
    ) if related else ""
    body = (
        f'<article class="reader"><header class="article-head">{breadcrumb}'
        f'<h1>{escape(page_title)}</h1>{intro}</header>'
        '<details class="local-outline"><summary>本页目录</summary><nav aria-label="本页目录">'
        f'<ul>{"".join(toc)}</ul>'
        f'</nav></details>{"".join(sections)}{pager}{related_links}</article>'
    )
    return shell(page_title, body, slug)


def home():
    parts = []
    for part_id, part, chapters in BOOK_PARTS:
        parts.append(f'<section class="book-home-part" id="part-{part_id}"><h3>{escape(part)}</h3>'
                     f'{contents_links(chapters)}</section>')
    return shell("全书目录 · Infra宝典", f'''
<div class="book-home">
<header class="catalog-head"><p class="book-subject">Infra宝典 · 预训练与 Agent RL</p>
<h1>全书目录</h1><p>从一条训练样本出发，沿张量、梯度和通信追踪一次参数更新，再进入推理与 Agent 系统。</p>
<a class="begin" href="foundations.html">从导论读起</a></header>
<section class="contents-page" aria-labelledby="chapter-title"><h2 id="chapter-title">目录</h2>
{''.join(parts)}</section>
<section class="backmatter" aria-labelledby="practice-title"><h2 id="practice-title">实作与索引</h2>
<ul><li><a href="training-onboarding.html">训练侧新模型接入</a></li><li><a href="rl-onboarding.html">RL 新模型与 Agent 联调</a></li>
<li><a href="labs.html#topic-a-4">工具与工作流验收</a></li><li><a href="parallel-layout.html#topic-1-6">MoT 与 GTP 的权重生命周期</a></li>
<li><a href="qwen.html#topic-4-4">Qwen 混合 Attention</a></li><li><a href="agent-rollout.html#topic-7-2">Verl 与 Mimo 的轨迹采集</a></li>
<li><a href="quick.html#quick">知识速查</a></li><li><a href="faq.html">关键知识问答</a></li><li><a href="reference.html">知识点速查手册</a></li></ul></section></div>''')


def faq():
    groups = {label: [] for label, _ in PAGES.values()}
    for url, title, group, _, _ in INDEX:
        if title.startswith(("问：", "问:")):
            groups[group].append((url, title[2:].strip()))
    toc = []
    sections = []
    source_order = dict.fromkeys(DETAIL_PARENTS.get(slug, slug)
                                 for _, _, chapter_slugs in BOOK_PARTS for slug in chapter_slugs)
    for slug in source_order:
        group = PAGES[slug][0]
        entries = groups[group]
        if not entries:
            continue
        anchor = f"faq-{slug}"
        toc.append(f'<a href="#{anchor}">{escape(group)}</a>')
        links = "".join(f'<li><a href="{escape(url)}">{escape(title)}</a></li>'
                        for url, title in entries)
        sections.append(f'<section class="topic faq-section" id="{anchor}">'
                        f'<h2>{escape(group)}</h2><ul class="faq-list">{links}</ul></section>')
    body = (
        '<article class="reader"><header class="article-head"><a href="contents.html">全书目录</a>'
        '<h1>关键知识问答</h1>'
        '<blockquote>遇到训练现象时，按专题找到相应问题。打开问题可查看推导、适用条件和排查示例。</blockquote>'
        '</header><nav class="local-toc" aria-label="问答主题">'
        f'{"".join(toc)}</nav>{"".join(sections)}</article>'
    )
    return shell("关键知识问答 · AI Infra 知识全解", body, "faq")


DIST.mkdir(exist_ok=True)
PLATES.install(DIST)
# Keep the earlier illustration URL available to existing direct image links.
(DIST / "plates" / "core-gen-0-1-1.webp").write_bytes(
    (ROOT / "illustrations" / "assets" / "core-gen-0-1-1.webp").read_bytes())
(DIST / "frontispiece.webp").write_bytes((ROOT / "figures" / "frontispiece.webp").read_bytes())
for figure in (ROOT / "figures").glob("*.svg"):
    (DIST / figure.name).write_bytes(figure.read_bytes())
for artifact in ["cpu_examples.py", "parallel_example.py", "tiny_decoder.py", "route_example.py", "bucket_readiness.py", "ddp_unused_cpu.py", "mechanism_probes.py", "fused_shard_probe.py", "rollout_receipts.py", "rank_budget.csv", "magi-fa4-replay.csv", "rl-smoke-scores.csv"]:
    (DIST / artifact).write_bytes((ROOT / "labs" / artifact).read_bytes())
(DIST / "index.html").write_text((ROOT / "cover.html").read_text())
(DIST / "contents.html").write_text(home())
(DIST / "faq.html").write_text(faq())
for name, raw in SOURCES.items():
    (DIST / f"{name}.html").write_text(article(name, raw))
PLATES.verify()
for asset in ["style.css", "book.css", "cover.css", "reader.js"]:
    (DIST / asset).write_text((ROOT / asset).read_text())
legacy_slugs = ["foundations", "parallel", "operators", "communication", "architectures",
                "hardware", "performance", "rl", "labs", "labs", "labs"]
TARGETS.update({f"chapter-{i}": f"{slug}.html" for i, slug in enumerate(legacy_slugs)})
(DIST / "index-data.js").write_text(
    "const atlasIndex = " + json.dumps(INDEX, ensure_ascii=False) + ";\n"
    "const atlasRedirects = " + json.dumps(TARGETS, ensure_ascii=False) + ";\n"
    "const atlasMoved = " + json.dumps(MOVED) + ";\n"
)

from quick_lookup import build_quick
build_quick(ROOT, DIST, INDEX, QUICK_BODIES, DIAGRAMS, diagram)
