"""Render the cover from the same Markdown catalog as the reader."""
from html import escape

from .markdown import plain


def cover_page(catalog, markdown, output):
    intro = markdown.render(catalog.intro)
    courses = []
    appendices = []
    case_count = 0
    for part in catalog.parts:
        if not part.id.isdecimal():
            appendices.extend(f'<li><a href="{chapter.slug}.html">{escape(catalog.titles[chapter.slug])}</a></li>'
                              for chapter in part.chapters)
            continue
        first = catalog.chapter_numbers[part.chapters[0].slug]
        last = catalog.chapter_numbers[part.chapters[-1].slug]
        chapters = f"第 {first} 章" if first == last else f"第 {first}–{last} 章"
        case_count += sum(len(chapter.cases) for chapter in part.chapters)
        description = escape(plain(markdown.render(part.intro)))
        courses.append(
            f'<li><a class="course-link" href="contents.html#part-{part.id}">'
            f'<span class="course-range">{chapters}</span>'
            f'<strong>{escape(part.course_title)}</strong><p>{description}</p>'
            '<span class="course-arrow" aria-hidden="true">→</span></a></li>'
        )
    return output.render(
        "cover", description=escape(plain(intro)), intro=intro,
        first_chapter=catalog.reading_order[0] + ".html",
        course_count=str(len(courses)), chapter_count=str(len(catalog.chapter_numbers)), case_count=str(case_count),
        course_links="\n".join(courses), appendix_links="\n".join(appendices),
    )
