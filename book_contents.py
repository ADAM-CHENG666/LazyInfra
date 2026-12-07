"""Read the Markdown table of contents and resolve links to chapter headings."""
from dataclasses import dataclass, field
from html import unescape
import json
import re
import unicodedata
from urllib.parse import quote, unquote


@dataclass
class Chapter:
    slug: str
    cases: list[str] = field(default_factory=list)


@dataclass
class Part:
    id: str
    title: str
    intro: str
    chapters: list[Chapter]


def read_contents(root):
    raw = (root / "contents.md").read_text(encoding="utf-8")
    intro, *blocks = re.split(r"^## (?=(?:Part \d+|附录 [AR]) · )", raw, flags=re.M)
    title, _, intro = intro.removeprefix("# ").partition("\n")
    parts = []
    for block in blocks:
        part_title, _, body = block.partition("\n")
        prefix = part_title.split(" · ", 1)[0]
        part_id = prefix.replace("Part ", "") if prefix.startswith("Part ") else prefix[-1].lower()
        links = list(re.finditer(r"^(  )?- \[[^\n]+\]\(chapters/([a-z0-9-]+)\.md\)$", body, re.M))
        chapters = []
        for link in links:
            if link[1]:
                chapters[-1].cases.append(link[2])
            else:
                chapters.append(Chapter(link[2]))
        parts.append(Part(part_id, part_title, body[:links[0].start()], chapters))
    return title, intro.strip(), parts


def markdown_anchor(title):
    # Match GitHub heading links for the plain-text headings used in the book.
    return "".join(char for char in title.lower().replace(" ", "-")
                   if char in "-_" or unicodedata.category(char)[0] in "LMN")


def site_links(html, source_links):
    def replace(match):
        attribute, path = match.groups()
        if path.startswith(("../labs/", "../figures/")):
            return f'{attribute}="{path.rsplit("/", 1)[1]}"'
        link = unquote(unescape(path)).removeprefix("../").removeprefix("chapters/")
        chapter, _, fragment = link.partition("#")
        if attribute == "href" and re.fullmatch(r"[a-z0-9-]+\.md", chapter):
            if link not in source_links:
                raise ValueError(f"Unknown Markdown chapter link: {path}")
            return f'href="{source_links[link]}"'
        return match[0]
    return re.sub(r'\b(href|src)="([^"\n]+)"', replace, html)


def legacy_links(root, targets):
    """Keep the old directory, article and figure bookmarks usable after renumbering."""
    data = json.loads((root / "legacy-links.json").read_text(encoding="utf-8"))
    redirects = dict(targets)
    old_urls = {}
    for old, (page, new) in data["sections"].items():
        for fragment, url in targets.items():
            if fragment == new or fragment.startswith(new + "-"):
                suffix = fragment[len(new):]
                redirects[old + suffix] = url
                old_urls[page + "#" + old + suffix] = url
    for old, new in data["anchors"].items():
        fragment = quote(old)
        url = new if new.endswith(".html") else targets[quote(new)]
        redirects[fragment] = url
        for section, (page, _) in data["sections"].items():
            if old.startswith(section + "-"):
                old_urls[page + "#" + fragment] = url
                break
    return data["pages"], redirects, old_urls
