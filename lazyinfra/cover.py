"""Render the cover from the same Markdown catalog as the reader."""
from html import escape

from .markdown import plain


# The diagram groups parts by the questions they answer, not by prerequisites.
STAGES = (
    ("共同基础", "从一次训练出发", ("1",)),
    ("专业能力", "按需选择方向", ("2", "3", "4")),
    ("应用流程", "按任务组合方法", ("5", "6")),
    ("综合工程", "在真实任务中验证", ("7",)),
)
QUESTIONS = {
    "1": "模型怎样从一批数据中学到东西？",
    "2": "模型结构变了，计算量和显存怎么变？",
    "3": "一张卡放不下，怎样分给多张卡？",
    "4": "怎样让一张卡算得更快、更省显存？",
    "5": "怎样让请求更快收到回答？",
    "6": "不同训练阶段，用什么数据、优化什么目标？",
    "7": "怎样定位瓶颈、验证优化、接入新模型？",
}
CHAPTER_FOCUS = {
    "foundations": "手算一次参数更新，核对吞吐和显存峰值。",
    "architectures": "沿数据流拆开模型层，找到损失和梯度的起点。",
    "moe": "跟踪一个词元怎样选中专家，判断专家何时会过载。",
    "attention-variants": "比较共享、压缩和筛选历史信息的做法。",
    "model-variants": "看图像怎样接入语言模型，对照六个家族的结构。",
    "communication": "从数据在各卡上的位置推导通信方式和传输量。",
    "data-parallel": "比较复制与切分训练状态的显存和通信开销。",
    "model-parallel": "沿不同维度切分模型，找出流水线里的等待。",
    "expert-parallel": "把专家分到不同卡上，跟踪词元的派发与回传。",
    "parallel-layout": "组合多种并行方式，检查跨机流量和扩展效率。",
    "hardware": "沿存储层级追踪数据，区分计算瓶颈和访存瓶颈。",
    "operators": "把算式分给线程，验证梯度、显存占用和耗时。",
    "attention": "分块算出同一行注意力，减少显存读写。",
    "precision": "比较不同精度的存储成本，追踪量化误差。",
    "generation": "跟踪从首个词元到整段输出的耗时和缓存复用。",
    "16-inference-systems": "比较请求怎样排队、分发，以及服务需要多少卡。",
    "pretraining": "组织语料、打包样本，验证中断后能否接着训练。",
    "finetuning": "确定对话中哪些位置算损失，比较全量和部分参数更新。",
    "rl": "比较从已有偏好对学习和在线生成回答再评分的过程。",
    "agent-rollout": "把多轮交互交给训练端，处理版本差异与中断恢复。",
    "performance": "读懂一次训练的时间线，找到拖慢整步的操作。",
    "optimization": "验证计算和通信能否重叠，估算增加设备后的收益。",
    "adaptation": "对照计算图、转换权重，逐步验证结果是否一致。",
    "24-training-onboarding": "从第一批样本跑到断点恢复，排查启动和数值问题。",
    "rl-onboarding": "核对训练端和生成端的输出，联调权重更新与轨迹重建。",
}
# Section numbers resolve through the catalog, so a link cannot silently go missing.
CONNECTIONS = (
    ("专家并行", "3.1", "选择专家", "9.2", "跨卡派发", "路由决定用哪些专家，专家的位置决定数据要发到哪张卡。"),
    ("推理缓存", "4.1", "共享与压缩", "15.2", "缓存复用", "注意力结构决定要保存多少历史信息，生成时可以复用这些信息。"),
    ("在线采样", "15.1", "生成回答", "20.1", "采集轨迹", "每轮交互都要生成回答，多轮的动作和反馈组成训练轨迹。"),
)


def course_node(catalog, part):
    chapters = []
    for chapter in part.chapters:
        slug = chapter.slug
        number = catalog.chapter_numbers[slug]
        title = escape(catalog.titles[slug].partition(" · ")[2])
        cases = ""
        if chapter.cases:
            links = [f'<a href="{case}.html">{escape(catalog.titles[case].partition(" 案例")[0])}</a>'
                     for case in chapter.cases]
            cases = f'<span class="course-cases">{"".join(links)}</span>'
        chapters.append(
            f'<li><a class="map-chapter" href="{slug}.html"><span>{number:02d}</span>'
            f'<span>{title}<small>{escape(CHAPTER_FOCUS[slug])}</small></span></a>{cases}</li>'
        )
    return (
        f'<section class="course-node" data-part="{part.id}">'
        f'<div class="node-head"><h4><button type="button" aria-expanded="true" aria-controls="chapters-{part.id}">'
        f'<span>第 {part.id} 篇</span>{escape(part.course_title)}</button></h4>'
        f'<p>{escape(QUESTIONS[part.id])}</p>'
        f'<a href="contents.html#part-{part.id}">本篇目录 →</a></div>'
        f'<ol id="chapters-{part.id}">{"".join(chapters)}</ol></section>'
    )


def course_map(catalog, parts):
    if [key for _, _, ids in STAGES for key in ids] != list(parts):
        raise ValueError("Course map stages must cover all numbered parts in catalog order")
    stages = []
    for i, (title, note, ids) in enumerate(STAGES, 1):
        nodes = "".join(course_node(catalog, parts[key]) for key in ids)
        stages.append(
            f'<section class="course-stage stage-{i}">'
            f'<div class="stage-label"><h3><span>{i:02d}</span>{title}</h3><p>{note}</p></div>'
            f'<div class="stage-nodes">{nodes}</div></section>'
        )

    sections = {number: (slug, anchor) for slug, entries in catalog.sections.items()
                for number, _, anchor, _ in entries}
    buttons, routes = [], []
    for i, (label, start, source, end, target, note) in enumerate(CONNECTIONS, 1):
        buttons.append(f'<button type="button" aria-pressed="false" aria-controls="route-{i}">{label}</button>')
        links = []
        for key, name in ((start, source), (end, target)):
            slug, anchor = sections[key]
            links.append(f'<a href="{slug}.html#{anchor}">§{key} {name}</a>')
        routes.append(f'<p id="route-{i}" hidden><span>{links[0]} <i aria-hidden="true"></i> {links[1]}</span>'
                      f'{note}</p>')
    return dict(stages="\n".join(stages), topics="".join(buttons), routes="".join(routes))


def cover_page(catalog, markdown, output):
    intro = markdown.render(catalog.intro)
    parts = {part.id: part for part in catalog.parts if part.id.isdecimal()}
    appendices = [f'<li><a href="{chapter.slug}.html">{escape(catalog.titles[chapter.slug])}</a></li>'
                  for part in catalog.parts if not part.id.isdecimal() for chapter in part.chapters]
    case_count = sum(len(chapter.cases) for part in parts.values() for chapter in part.chapters)
    return output.render(
        "cover", description=escape(plain(intro)), intro=intro,
        first_chapter=catalog.reading_order[0] + ".html",
        course_count=str(len(parts)), chapter_count=str(len(catalog.chapter_numbers)), case_count=str(case_count),
        appendix_links="\n".join(appendices), **course_map(catalog, parts),
    )
