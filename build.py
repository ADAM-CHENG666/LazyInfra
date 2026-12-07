"""Build the static tutorial from local Markdown chapters. Requires Mistune 3."""
from collections import Counter
from functools import cache
from html import escape
from hashlib import sha256
from mistune import BlockState
import json
from pathlib import Path
import re
from urllib.parse import quote

from book_contents import legacy_links, markdown_anchor, read_contents, site_links
from book_plates import PlateLibrary
from math_render import create_renderer

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
PLATES = PlateLibrary(ROOT)
MARKDOWN = create_renderer()
TEMPLATE = (ROOT / "templates" / "reader.html").read_text(encoding="utf-8")
CATALOG_TITLE, CATALOG_INTRO, BOOK_PARTS = read_contents(ROOT)
CHAPTER_ORDER = tuple(chapter for part in BOOK_PARTS for chapter in part.chapters)
READING_ORDER = tuple(slug for chapter in CHAPTER_ORDER for slug in (chapter.slug, *chapter.cases))
SOURCES = {slug: (ROOT / "chapters" / f"{slug}.md").read_text(encoding="utf-8") for slug in READING_ORDER}
SECTIONS = re.compile(r"^## ([A-Z0-9]+\.\d+(?:\.\d+)?) (.+)$", re.M)
SUBSECTIONS = re.compile(r"^(#{3,4}) (.+)$", re.M)
SOURCE_LINKS = {}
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
    html = INLINE_DIAGRAM.sub(inline_diagram, site_links(MARKDOWN(markdown), SOURCE_LINKS))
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


def subanchor(parent, title):
    return parent + "-" + re.sub(r"[^\w]+", "-", title.lower()).strip("-")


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


def is_question(label):
    return label.startswith(("问：", "问:"))


def chapter_title(slug):
    return SOURCES[slug].splitlines()[0].removeprefix("# ")


def subhead_start(body):
    match = SUBSECTIONS.search(body)
    return match.start() if match else len(body)


def indexed_sections(raw):
    headings = list(SECTIONS.finditer(raw))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw)
        number, title = heading.groups()
        anchor = "topic-" + number.replace(".", "-").lower()
        yield number, title, anchor, raw[heading.end():end]


def register_topic(slug, number, anchor, title, body, source_title, github_counts):
    url = f"{slug}.html#{quote(anchor)}"
    if quote(anchor) in TARGETS:
        raise ValueError(f"Repeated topic anchor: {anchor}")
    TARGETS[quote(anchor)] = url
    INDEX.append([url, title, chapter_title(slug), body[:subhead_start(body)], number])
    source = markdown_anchor(source_title)
    repeat = github_counts[source]
    github_counts[source] += 1
    if repeat:
        source += f"-{repeat}"
    SOURCE_LINKS[f"{slug}.md#{source}"] = url


TOPIC_HEADINGS = {}
PAGE_TOPICS = {}
for slug, raw in SOURCES.items():
    SOURCE_LINKS[slug + ".md"] = slug + ".html"
    PAGE_TOPICS[slug] = list(indexed_sections(raw))
    github_counts = Counter()
    for number, title, anchor, body in PAGE_TOPICS[slug]:
        register_topic(slug, number, anchor, title, body, f"{number} {title}", github_counts)
        headings_by_kind = {"main": [], "faq": []}
        for level, label, target, subsection, question in subsections(body, anchor):
            headings_by_kind["faq" if question else "main"].append((level, label, target))
            register_topic(slug, number, target, label, subsection, label, github_counts)
        TOPIC_HEADINGS[anchor] = headings_by_kind
    for anchor in re.findall(r'<span id="([a-z][\w-]*)"></span>', raw):
        url = f"{slug}.html#{quote(anchor)}"
        TARGETS[quote(anchor)] = url
        SOURCE_LINKS[f"{slug}.md#{anchor}"] = url

# Validate the catalog, section numbering and family cases against the Markdown.
if len(READING_ORDER) != len(SOURCES) or set(SOURCES) != {p.stem for p in (ROOT / "chapters").glob("*.md")}:
    raise ValueError("Every chapter and family case must appear exactly once in contents.md")
chapter_numbers = 0
for chapter in CHAPTER_ORDER:
    title = chapter_title(chapter.slug)
    match = re.match(r"第 (\d+) 章 · |附录 ([AR]) · ", title)
    if not match:
        raise ValueError(f"Missing chapter number: {title}")
    prefix = match[1] or match[2]
    if match[1]:
        chapter_numbers += 1
        if int(prefix) != chapter_numbers:
            raise ValueError(f"Chapters out of order: {title}")
    numbers = [number for number, *_ in PAGE_TOPICS[chapter.slug]]
    if not numbers or numbers != [f"{prefix}.{i}" for i in range(1, len(numbers) + 1)]:
        raise ValueError(f"Missing or out-of-order sections in {title}: {numbers}")
    for index, slug in enumerate(chapter.cases, 1):
        codes = [number for number, *_ in PAGE_TOPICS[slug]]
        if len(codes) != 1 or codes[0].rpartition(".")[0] not in numbers or not codes[0].endswith(f".{index}"):
            raise ValueError(f"Expected a numbered family case in {slug}: {codes}")

for (number, _), plates in PLATES.groups.items():
    topic = "topic-" + number.replace(".", "-").lower()
    page = TARGETS[topic].split("#", 1)[0]
    for plate in plates:
        anchor = plate["anchor_id"]
        url = page + "#" + quote(anchor)
        TARGETS[quote(anchor)] = url
        SOURCE_LINKS[page.removesuffix(".html") + ".md#" + anchor] = url
        for alias in plate.get("anchor_aliases", []):
            TARGETS[quote(alias)] = url

LEGACY_PAGES, REDIRECTS, OLD_URLS = legacy_links(ROOT, TARGETS)
for old, part in {"basics": "1", "models": "2", "communication": "3", "parallelism": "3",
                  "hardware": "4", "systems": "4", "agent-rl": "6", "performance": "7",
                  "training-onboarding": "7", "rl-onboarding": "7", "appendix": "a", "reference": "r"}.items():
    REDIRECTS[f"part-{old}"] = f"contents.html#part-{part}"

INDEX_SCRIPT = (
    "const atlasIndex = " + json.dumps(INDEX, ensure_ascii=False) + ";\n"
    "const atlasRedirects = " + json.dumps(REDIRECTS) + ";\n"
)
INDEX_VERSION = sha256(INDEX_SCRIPT.encode("utf-8")).hexdigest()[:12]


def contents_links(chapters, active=None):
    rows = ['<ul class="chapter-list">']
    for chapter in chapters:
        slug = chapter.slug
        current = ' aria-current="page"' if slug == active else ""
        rows.append(f'<li><a class="chapter-link" href="{slug}.html"{current}>'
                    f'{escape(chapter_title(slug))}</a><ul class="section-list">')
        for number, title, anchor, _ in PAGE_TOPICS[slug]:
            trees = []
            for kind, headings in TOPIC_HEADINGS[anchor].items():
                if not headings:
                    continue
                entries = [(level, f'<a href="{slug}.html#{quote(target)}">{escape(label)}</a>')
                           for level, label, target in headings]
                tree = toc_subtree(entries)
                if kind == "faq":
                    tree = f'<details class="toc-faq"><summary>常见问题（{len(entries)}）</summary>{tree}</details>'
                trees.append(tree)
            outline = (f'<details class="topic-outline"><summary>知识点目录</summary>'
                       f'{"".join(trees)}</details>') if trees else ""
            cases = []
            for case in chapter.cases:
                case_number, _, case_anchor, _ = PAGE_TOPICS[case][0]
                if case_number.rpartition(".")[0] == number:
                    case_current = ' aria-current="page"' if case == active else ""
                    cases.append(f'<li><a href="{case}.html#{case_anchor}"{case_current}>'
                                 f'{escape(chapter_title(case))}</a></li>')
            family_links = f'<ul class="family-list">{"".join(cases)}</ul>' if cases else ""
            rows.append(f'<li><a href="{slug}.html#{anchor}">'
                        f'<span>§{number}</span> {escape(title)}</a>{outline}{family_links}</li>')
        rows.append('</ul></li>')
    rows.append('</ul>')
    return "".join(rows)


@cache
def navigation(active):
    rows = ['<ul class="book-parts">']
    for part in BOOK_PARTS:
        opened = " open" if any(active in (chapter.slug, *chapter.cases) for chapter in part.chapters) else ""
        short_title = part.title.partition("（")[0].strip()
        rows.append(f'<li><details{opened}><summary>{escape(short_title)}</summary>'
                    f'{contents_links(part.chapters, active)}</details></li>')
    rows.append('</ul><ul class="book-tools"><li><a href="quick.html#quick">知识速查</a></li><li><a href="faq.html">关键知识问答</a></li></ul>')
    return "".join(rows)


def shell(title, content, active=None):
    page = TEMPLATE
    for key, value in {
        "@@TITLE@@": escape(title),
        "@@CONTENT@@": content,
        "@@NAV@@": navigation(active),
        "@@INDEX_VERSION@@": INDEX_VERSION,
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
    rendered = "".join(reading)
    # The quick reader reuses the same prose, figures and published figure numbers.
    anchors = re.findall(r'<figure class="book-plate" id="([^"]+)">', rendered)
    labels = {key: f"图 {section}–{i}" for i, key in enumerate(anchors, 1)}
    for key in [key for key in QUICK_BODIES if key[0] == section]:
        QUICK_BODIES[key] = re.sub(r"@@PLATE:([^@]+)@@", lambda m: labels[m[1]], QUICK_BODIES[key])
    return PLATES.number(section, rendered), toc + question_toc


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
    page_title = chapter_title(slug)
    toc = []
    sections = []
    for number, label, anchor, body in PAGE_TOPICS[slug]:
        rendered, children = topic_contents(body, anchor, number)
        toc.append(f'<li><a href="#{anchor}"><span>§{number}</span> {escape(label)}</a>'
                   f'{toc_subtree(children)}</li>')
        sections.append(f'<section class="topic" id="{anchor}"><h2><span>§{number}</span> '
                        f'{escape(label)}</h2>{rendered}</section>')
    intro = render(raw[raw.index("\n") + 1:SECTIONS.search(raw).start()])
    adjacent = []
    breadcrumb = '<a href="contents.html">全书目录</a>'
    for part in BOOK_PARTS:
        for chapter in part.chapters:
            if slug in (chapter.slug, *chapter.cases):
                breadcrumb += f' · <a href="contents.html#part-{part.id}">{escape(part.title)}</a>'
                if slug != chapter.slug:
                    breadcrumb += f' · <a href="{chapter.slug}.html">{escape(chapter_title(chapter.slug))}</a>'
    index = READING_ORDER.index(slug)
    for direction, position in [("上一篇", index - 1), ("下一篇", index + 1)]:
        if 0 <= position < len(READING_ORDER):
            dest = READING_ORDER[position]
            adjacent.append(f'<a href="{dest}.html"><small>{direction}</small>{escape(chapter_title(dest))}</a>')
    pager = f'<nav class="pager" aria-label="相邻章节">{"".join(adjacent)}</nav>'
    body = (
        f'<article class="reader"><header class="article-head">{breadcrumb}'
        f'<h1>{escape(page_title)}</h1>{intro}</header>'
        '<details class="local-outline"><summary>本页目录</summary><nav aria-label="本页目录">'
        f'<ul>{"".join(toc)}</ul>'
        f'</nav></details>{"".join(sections)}{pager}</article>'
    )
    return shell(page_title, body, slug)


def home():
    parts = []
    for part in BOOK_PARTS:
        parts.append(f'<section class="book-home-part" id="part-{part.id}"><h2>{escape(part.title)}</h2>'
                     f'{render(part.intro)}{contents_links(part.chapters)}</section>')
    return shell("全书目录 · Infra宝典", f'''
<div class="book-home">
<header class="catalog-head"><h1>{escape(CATALOG_TITLE)}</h1>{render(CATALOG_INTRO)}
<a class="begin" href="{READING_ORDER[0]}.html">从第 1 章读起</a></header>
<section class="contents-page" aria-label="课程结构">{"".join(parts)}</section>
</div>''')


def faq():
    groups = {chapter_title(slug): [] for slug in READING_ORDER}
    for url, title, group, _, _ in INDEX:
        if title.startswith(("问：", "问:")):
            groups[group].append((url, title[2:].strip()))
    toc = []
    sections = []
    for slug in READING_ORDER:
        group = chapter_title(slug)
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


def build():
    DIST.mkdir(exist_ok=True)
    PLATES.install(DIST)
    # Keep the earlier illustration URL available to existing direct image links.
    (DIST / "plates" / "core-gen-0-1-1.webp").write_bytes(
        (ROOT / "illustrations" / "assets" / "core-gen-0-1-1.webp").read_bytes())
    for folder in ("figures", "labs"):
        for asset in (ROOT / folder).iterdir():
            if asset.suffix in {".svg", ".webp", ".py", ".csv"}:
                (DIST / asset.name).write_bytes(asset.read_bytes())
    for slug, raw in SOURCES.items():
        (DIST / f"{slug}.html").write_text(article(slug, raw), encoding="utf-8")
    PLATES.verify()
    for name, page in [("contents.html", home()), ("faq.html", faq())]:
        (DIST / name).write_text(page, encoding="utf-8")
    for asset in ["style.css", "book.css", "cover.css", "reader.js"]:
        (DIST / asset).write_bytes((ROOT / asset).read_bytes())
    cover = (ROOT / "templates" / "cover.html").read_text(encoding="utf-8")
    (DIST / "index.html").write_text(cover, encoding="utf-8")
    for slug, url in LEGACY_PAGES.items():
        body = f'<p><a data-reading-destination href="{url}">继续阅读对应章节</a></p>'
        (DIST / f"{slug}.html").write_text(shell("章节已迁移 · Infra宝典", body), encoding="utf-8")
    (DIST / "index-data.js").write_text(INDEX_SCRIPT, encoding="utf-8")
    (DIST / ".nojekyll").touch()
    from quick_lookup import build_quick

    build_quick(ROOT, DIST, INDEX, QUICK_BODIES, DIAGRAMS, diagram, render_prose, SOURCE_LINKS, OLD_URLS)


if __name__ == "__main__":
    build()
