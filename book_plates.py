"""Place sourced and commissioned illustrations alongside their chapter prose."""
from collections import defaultdict
from html import escape
import json
import re
from pathlib import Path
from shutil import copyfile
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

from PIL import Image


def markdown_blocks(text):
    """Find paragraph boundaries without splitting a code sample, display equation or diagram."""
    blocks = []
    start = offset = 0
    closer = None
    for line in text.splitlines(keepends=True):
        value = line.strip()
        end = offset + len(line)
        if closer:
            if value == closer:
                closer = None
        elif value.startswith(":::"):
            closer = ":::"
        elif value.startswith(("```", "~~~")):
            closer = re.match(r"^`+|^~+", value)[0]
        elif value == "$$":
            closer = "$$"
        elif not value:
            if text[start:offset].strip():
                blocks.append((start, offset))
            start = end
        offset = end
    if text[start:].strip():
        blocks.append((start, len(text)))
    return blocks


def image_size(path):
    if path.suffix.lower() == ".svg":
        svg = ElementTree.parse(path).getroot()
        box = svg.get("viewBox", "").replace(",", " ").split()
        if len(box) == 4:
            return round(float(box[2])), round(float(box[3]))
        return None
    with Image.open(path) as img:
        return img.size


def citation(label, url):
    if not url:
        return escape(label)
    if urlsplit(url).scheme != "https":
        raise ValueError(f"Expected an HTTPS citation: {url}")
    return f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'


class PlateLibrary:
    def __init__(self, root):
        self.groups = defaultdict(list)
        self.used = set()
        self.directory = root / "illustrations" / "assets"
        files = set()
        anchors = set()
        for path in sorted(self.directory.parent.glob("*.json")):
            for row in json.loads(path.read_text(encoding="utf-8")):
                name = row["file"]
                if Path(name).name != name or not (self.directory / name).is_file():
                    raise ValueError(f"Missing or invalid illustration {name!r} in {path}")
                if name in files:
                    raise ValueError(f"Repeated illustration in chapter manifests: {name}")
                files.add(name)
                for anchor in [row["anchor_id"], *row.get("anchor_aliases", [])]:
                    if anchor in anchors or not re.fullmatch(r"fig-[A-Za-z0-9]+-\d+-\d+", anchor):
                        raise ValueError(f"Repeated or invalid published figure link: {anchor}")
                    anchors.add(anchor)
                row["dimensions"] = image_size(self.directory / name)
                self.groups[row["section"], row["heading"]].append(row)

    def install(self, dest):
        target = dest / "plates"
        target.mkdir(exist_ok=True)
        expected = {r["file"] for group in self.groups.values() for r in group}
        for existing in target.iterdir():
            if existing.is_file() and existing.name not in expected:
                existing.unlink()
        notices = self.directory.parent / "notices"
        credits = ["AI Infra 知识全解 · 插图来源与许可", "", "引用图按原作者的许可使用，各图对应的作品页与许可列于下方。部分原图转码为 WebP 或采用局部裁切，图意与标注见正文。"]
        for group in self.groups.values():
            for row in group:
                if row.get("source"):
                    credits.append(f'{row["section"]} · {row["file"]} · {row["author"]} · {row.get("license","")}\n{row["source"]}\n{row.get("license_url","")}')
        license_texts = {}
        for folder in (notices, self.directory.parent / "licenses"):
            for path in sorted(folder.glob("*.txt")):
                content = path.read_text(encoding="utf-8").strip()
                license_texts.setdefault(content, path.name)
        credits.extend(f"{name}\n\n{content}" for content, name in license_texts.items())
        (dest / "illustration-notices.txt").write_text("\n\n".join(credits) + "\n", encoding="utf-8")
        for group in self.groups.values():
            for row in group:
                path = self.directory / row["file"]
                copyfile(path, target / path.name)

    def render(self, section, heading, markdown, render_prose):
        rows = self.groups.get((section, heading), ())
        if not rows:
            return render_prose(markdown)
        self.used.add((section, heading))
        blocks = markdown_blocks(markdown)
        positions = defaultdict(list)
        for row in rows:
            phrase = row["anchor_text"]
            matches = [end for start, end in blocks if phrase in markdown[start:end]]
            if len(matches) != 1:
                raise ValueError(f'{section} {row["file"]}: expected one paragraph containing {phrase!r}, got {len(matches)}')
            positions[matches[0]].append(row)
        output = []
        start = 0
        for end, group in sorted(positions.items()):
            passage = render_prose(markdown[start:end]).rstrip()
            links = []
            for row in group:
                anchor = row["anchor_id"]
                links.append(f'<a href="#{anchor}">@@PLATE:{anchor}@@</a>')
            refs = '<span class="figure-refs">' + "、".join(links) + "</span>"
            if passage.endswith("</p>"):
                passage = passage[:-4] + refs + "</p>"
            else:
                passage += refs
            output.append(passage)
            output.extend(self.plate(row) for row in group)
            start = end
        output.append(render_prose(markdown[start:]))
        return "\n".join(output)

    @staticmethod
    def plate(row):
        anchor = row["anchor_id"]
        name = quote(row["file"])
        label = f"@@PLATE:{anchor}@@"
        dimensions = row["dimensions"]
        size = f' width="{dimensions[0]}" height="{dimensions[1]}"' if dimensions else ""
        note = escape(row["caption"])
        aliases = "".join(f'<span class="figure-alias" id="{alias}" aria-hidden="true"></span>'
                          for alias in row.get("anchor_aliases", []))
        if row.get("method") in {"imagegen", "svg"} or not row.get("source"):
            credit = "本书绘制"
            if row.get("method") == "imagegen":
                credit += " · ImageGen"
            elif row.get("method") == "svg":
                credit += " · SVG"
            ref = row.get("reference", "")
            if (isinstance(ref, str) and ref.startswith("https://")
                    and urlsplit(ref).hostname != "ai-infra-atlas.scse1082.chatgpt.site"):
                credit += " · " + citation("技术依据", ref)
        else:
            credit = citation(row["author"], row["source"])
            if row.get("license"):
                credit += " · " + citation(row["license"], row.get("license_url"))
        return (
            f'<figure class="book-plate" id="{anchor}">{aliases}<a class="plate-image" href="plates/{name}" target="_blank" '
            f'aria-label="放大{label}，在新标签页打开"><img src="plates/{name}" '
            f'alt="{escape(row.get("alt") or row["caption"], quote=True)}"{size} loading="lazy" decoding="async"></a>'
            f'<figcaption><b>{label}</b>　{note}<small>{credit} · '
            f'<a class="plate-zoom" href="plates/{name}" target="_blank" '
            f'aria-label="查看{label}大图，在新标签页打开">查看大图</a></small></figcaption></figure>'
        )

    @staticmethod
    def number(section, html):
        # Keep published figure URLs stable while numbering captions in the new reading order.
        anchors = re.findall(r'<figure class="book-plate" id="([^"]+)">', html)
        labels = {anchor: f"图 {section}–{i}" for i, anchor in enumerate(anchors, 1)}
        return re.sub(r"@@PLATE:([^@]+)@@", lambda m: labels[m[1]], html)

    def verify(self):
        unknown = self.groups.keys() - self.used
        if unknown:
            raise ValueError(f"Illustrations refer to unknown chapter headings: {sorted(unknown)}")
