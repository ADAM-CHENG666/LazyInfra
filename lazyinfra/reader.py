"""Render the catalog, chapter pages and question index."""
from html import escape
import re
from urllib.parse import quote

from .catalog import SECTIONS, is_question, subhead_start, subsections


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


class Reader:
    def __init__(self, catalog, illustrations, markdown, output):
        self.catalog = catalog
        self.illustrations = illustrations
        self.markdown = markdown
        self.output = output
        self.quick_bodies = {}

    def contents_links(self, chapters):
        """The full catalog page also lists numbered sections and their case studies."""
        rows = ['<ul class="chapter-list">']
        for chapter in chapters:
            slug = chapter.slug
            rows.append(f'<li><a class="chapter-link" href="{slug}.html">'
                        f'{escape(self.catalog.titles[slug])}</a><ul class="section-list">')
            for number, title, anchor, _ in self.catalog.sections[slug]:
                cases = []
                for case in chapter.cases:
                    case_number, _, case_anchor, _ = self.catalog.sections[case][0]
                    if case_number.rpartition(".")[0] == number:
                        cases.append(f'<li><a href="{case}.html#{case_anchor}">'
                                     f'{escape(self.catalog.titles[case])}</a></li>')
                family_links = f'<ul class="family-list">{"".join(cases)}</ul>' if cases else ""
                rows.append(f'<li><a href="{slug}.html#{anchor}">'
                            f'<span>§{number}</span> {escape(title)}</a>{family_links}</li>')
            rows.append('</ul></li>')
        rows.append('</ul>')
        return "".join(rows)

    def navigation(self, active):
        """Keep the book menu at document level, including standalone case pages."""
        def link(slug, label=None):
            current = ' aria-current="page"' if slug == active else ""
            title = escape(self.catalog.titles[slug])
            return f'<a href="{slug}.html"{current} aria-label="{title}">{label or title}</a>'

        rows = ['<ul class="book-parts">']
        for part in self.catalog.parts:
            if not part.id.isdecimal():
                rows.extend(f'<li>{link(chapter.slug)}</li>' for chapter in part.chapters)
                continue
            rows.append(f'<li><details open><summary>{escape(part.short_title)}</summary>'
                        '<ul class="chapter-list">')
            for chapter in part.chapters:
                slug = chapter.slug
                number = self.catalog.chapter_numbers[slug]
                name = escape(self.catalog.titles[slug].partition(" · ")[2])
                label = f'<span class="chapter-number">{number:02d}</span>{name}'
                rows.append(f'<li>{link(slug, label)}')
                if chapter.cases:
                    rows.append('<ul class="family-list">')
                    rows.extend(f'<li>{link(case)}</li>' for case in chapter.cases)
                    rows.append('</ul>')
                rows.append('</li>')
            rows.append('</ul></details></li>')
        faq_current = ' aria-current="page"' if active == "faq" else ""
        rows.append('</ul><ul class="book-tools"><li><a href="quick.html#quick">知识速查</a></li>'
                    f'<li><a href="faq.html"{faq_current}>关键知识问答</a></li></ul>')
        return "".join(rows)

    def shell(self, title, content, active=None, toc=()):
        return self.output.render("reader", title=escape(title), content=content,
                                  nav=self.navigation(active), outline="".join(toc))

    def topic_contents(self, body, anchor, section):
        lead = self.illustrations.render(section, "", body[:subhead_start(body)], self.markdown.render)
        quick_bodies = {"": lead}
        reading = [lead]
        if section == "22.5":
            reading.append(self.output.render("parallel-lab"))
        if section == "22.7":
            reading.append(self.output.render("validation-lab"))
        questions = []
        toc = []
        details_open = False
        for level, label, target, subsection, in_question in subsections(body, anchor):
            if level == 3 and details_open:
                reading.append("</details>")
                details_open = False
            fold_marker = "<!-- fold -->\n"
            folded = level == 3 and subsection.lstrip("\n").startswith(fold_marker)
            if folded:
                subsection = subsection.lstrip("\n").removeprefix(fold_marker)
            content = self.illustrations.render(section, label, subsection, self.markdown.render)
            quick_bodies[label] = content
            if section == "21.1" and label == "从 trace 还原一条关键路径":
                marker = '<span id="dual-gpu-trace"></span>'
                content = content.replace(marker, marker + self.output.render("step-trace"))
            if section == "21.3" and label == "一条长通信记录的三种成因":
                content = self.output.render("collective-trace") + content
            if section == "16.3" and label == "P:D 容量规划":
                content += self.output.render("pd-capacity")
            heading = f'<h{level} id="{escape(target)}">{escape(label)}</h{level}>'
            if in_question:
                if level == 3:
                    questions.append([f'<summary>{heading}</summary>', content])
                else:
                    questions[-1].append(heading + content)
                continue
            # A fourth-level question can also sit under an ordinary heading.
            if not is_question(label) and label not in {"小结", "参考资料", "练习"}:
                toc.append((level, f'<a href="#{quote(target)}">{escape(label)}</a>'))
            if level == 3 and (folded or section.startswith("R.")):
                details_class = "reading-aside" if folded else "worked-example"
                reading.append(f'<details class="{details_class}"><summary>{heading}</summary>{content}')
                details_open = True
            else:
                reading.append(heading + content)
        if details_open:
            reading.append("</details>")
        if questions:
            reading.append('<div class="topic-questions" aria-label="本节问答">')
            for summary, *answer in questions:
                reading.append(f'<details class="topic-question">{summary}'
                               f'<div class="topic-answer">{"".join(answer)}</div></details>')
            reading.append('</div>')
        rendered = "".join(reading)
        # The quick reader reuses the same prose, figures and published figure numbers.
        include_inline = section.startswith("2.") or section == "5.2.1"
        figure_classes = "book-plate|inline-diagram" if include_inline else "book-plate"
        anchors = re.findall(rf'<figure class="(?:{figure_classes})" id="([^"]+)">', rendered)
        labels = {key: f"图 {section}–{i}" for i, key in enumerate(anchors, 1)}

        def number_figures(html):
            if include_inline:
                html = re.sub(
                    r'(<figure class="inline-diagram" id="([^"]+)">.*?<figcaption>)',
                    lambda match: f'{match[1]}<b>{labels[match[2]]}</b>　',
                    html, flags=re.S,
                )
            return re.sub(r"@@PLATE:([^@]+)@@", lambda match: labels[match[1]], html)

        for label, content in quick_bodies.items():
            self.quick_bodies[section, label] = number_figures(content)
        return number_figures(rendered), toc

    def question_buttons(self, slug):
        # At chapter level, offer one question from each section before its second.
        rows = []
        for number, _, anchor, _ in self.catalog.sections[slug]:
            for index, text in enumerate(self.catalog.questions[slug].get(number, [])):
                button = (f'<button type="button" data-topic="{anchor}" aria-pressed="false">'
                          f'<small>§{number}</small><span>{escape(text)}</span></button>')
                rows.append((index, button))
        rows.sort(key=lambda row: row[0])
        return "\n".join(button for _, button in rows)

    def article(self, slug):
        raw = self.catalog.sources[slug]
        page_title = self.catalog.titles[slug]
        toc = []
        sections = []
        for number, label, anchor, body in self.catalog.sections[slug]:
            rendered, children = self.topic_contents(body, anchor, number)
            if not is_question(label):
                toc.append(f'<li><a href="#{anchor}"><span>§{number}</span> {escape(label)}</a>'
                           f'{toc_subtree(children)}</li>')
            sections.append(f'<section class="topic" id="{anchor}"><h2><span>§{number}</span> '
                            f'{escape(label)}</h2>{rendered}</section>')
        intro = self.markdown.render(raw[raw.index("\n") + 1:SECTIONS.search(raw).start()])
        adjacent = []
        breadcrumb = '<a href="contents.html">全书目录</a>'
        part, chapter = self.catalog.locations[slug]
        breadcrumb += f' · <a href="contents.html#part-{part.id}">{escape(part.title)}</a>'
        if slug != chapter.slug:
            breadcrumb += f' · <a href="{chapter.slug}.html">{escape(self.catalog.titles[chapter.slug])}</a>'
        index = self.catalog.reading_order.index(slug)
        for direction, position in [("上一篇", index - 1), ("下一篇", index + 1)]:
            if 0 <= position < len(self.catalog.reading_order):
                dest = self.catalog.reading_order[position]
                adjacent.append(f'<a href="{dest}.html"><small>{direction}</small>{escape(self.catalog.titles[dest])}</a>')
        pager = f'<nav class="pager" aria-label="相邻章节">{"".join(adjacent)}</nav>'
        body = (
            f'<article class="reader"><header class="article-head">{breadcrumb}'
            f'<h1>{escape(page_title)}</h1>{intro}</header>'
            f'{"".join(sections)}{pager}</article>'
        )
        if slug == "foundations":
            body += self.output.render("training-step")
        body += self.output.render("ask-ai", slug=slug, markdown=self.catalog.files[slug].name,
                                   questions=self.question_buttons(slug))
        return self.shell(page_title, body, slug, toc)

    def contents(self):
        parts = []
        toc = []
        for part in self.catalog.parts:
            toc.append(f'<li><a href="#part-{part.id}">{escape(part.short_title)}</a></li>')
            parts.append(f'<section class="book-home-part" id="part-{part.id}"><h2>{escape(part.title)}</h2>'
                         f'{self.markdown.render(part.intro)}{self.contents_links(part.chapters)}</section>')
        body = (
            '\n<div class="book-home">\n'
            f'<header class="catalog-head"><h1>{escape(self.catalog.title)}</h1>{self.markdown.render(self.catalog.intro)}\n'
            f'<a class="begin" href="{self.catalog.reading_order[0]}.html">从第 1 章读起</a></header>\n'
            f'<section class="contents-page" aria-label="课程结构">{"".join(parts)}</section>\n'
            '</div>'
        )
        return self.shell("全书目录 · Infra宝典", body, toc=toc)

    def faq(self):
        groups = {self.catalog.titles[slug]: [] for slug in self.catalog.reading_order}
        for url, title, group, _, _ in self.catalog.index:
            if is_question(title):
                groups[group].append((url, title[2:].strip()))

        def question_list(slug):
            entries = groups[self.catalog.titles[slug]]
            if not entries:
                return ""
            links = "".join(f'<li><a href="{escape(url)}">{escape(title)}</a></li>'
                            for url, title in entries)
            return f'<ul class="faq-list">{links}</ul>'

        toc = []
        sections = []
        chapters = (chapter for part in self.catalog.parts for chapter in part.chapters)
        for chapter in chapters:
            questions = question_list(chapter.slug)
            case_toc = []
            case_sections = []
            for case in chapter.cases:
                answers = question_list(case)
                if not answers:
                    continue
                title = escape(self.catalog.titles[case])
                case_toc.append((3, f'<a href="#faq-{case}">{title}</a>'))
                case_sections.append(f'<section class="faq-case"><h3 id="faq-{case}">{title}</h3>'
                                     f'{answers}</section>')
            if not questions and not case_sections:
                continue
            anchor = f"faq-{chapter.slug}"
            title = escape(self.catalog.titles[chapter.slug])
            toc.append(f'<li><a href="#{anchor}">{title}</a>{toc_subtree(case_toc)}</li>')
            sections.append(f'<section class="topic faq-section" id="{anchor}">'
                            f'<h2>{title}</h2>{questions}{"".join(case_sections)}</section>')
        body = (
            '<article class="reader"><header class="article-head"><a href="contents.html">全书目录</a>'
            '<h1>关键知识问答</h1>'
            '<blockquote>遇到训练现象时，按专题找到相应问题。打开问题可查看推导、适用条件和排查示例。</blockquote>'
            f'</header>{"".join(sections)}</article>'
        )
        return self.shell("关键知识问答 · Infra宝典", body, "faq", toc)
