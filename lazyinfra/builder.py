"""Build one complete static site before replacing the previous output."""
from filecmp import cmp
from html import escape
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .catalog import Catalog
from .cover import cover_page
from .illustrations import PlateLibrary
from .markdown import MarkdownRenderer
from .math_render import create_renderer
from .output import SiteOutput
from .quick_reference import operator_reference, reference_data
from .reader import Reader


def build_site(root, destination):
    illustrations = PlateLibrary(root)
    catalog = Catalog(root, illustrations)
    output = SiteOutput(root / "web", destination)
    index_script = (
        "const atlasIndex = " + json.dumps(catalog.index, ensure_ascii=False) + ";\n"
        "const atlasRedirects = " + json.dumps(catalog.redirects) + ";\n"
    )
    output.write_asset("index-data.js", index_script.encode("utf-8"))
    illustrations.install(destination)
    # Keep the earlier illustration URL available to existing direct image links.
    copyfile(root / "illustrations" / "assets" / "core-gen-0-1-1.webp",
             destination / "plates" / "core-gen-0-1-1.webp")
    for folder in ("figures", "labs"):
        for asset in (root / folder).iterdir():
            if asset.suffix in {".svg", ".webp", ".py", ".csv"}:
                copyfile(asset, destination / asset.name)

    with create_renderer(root) as parser:
        markdown = MarkdownRenderer(parser, catalog.source_links)
        reader = Reader(catalog, illustrations, markdown, output)
        for slug in catalog.reading_order:
            output.write_page(f"{slug}.html", reader.article(slug))
        illustrations.verify()
        output.write_page("contents.html", reader.contents())
        output.write_page("faq.html", reader.faq())
        output.write_page("index.html", cover_page(catalog, markdown, output))
        for slug, url in catalog.legacy_pages.items():
            body = f'<p><a data-reading-destination href="{escape(url)}">继续阅读对应章节</a></p>'
            output.write_page(f"{slug}.html", reader.shell("章节已迁移 · Infra宝典", body))

        data = reference_data(root, catalog, reader.quick_bodies, markdown)
        reference_script = "const quickData = " + json.dumps(data, ensure_ascii=False) + ";\n"
        output.write_asset("quick-data.js", reference_script.encode("utf-8"))
        operators = operator_reference(root, markdown.prose)
        output.write_page("quick.html", output.render("quick", operator_reference=operators))
    (destination / ".nojekyll").touch()


def build(root):
    root = root.resolve()
    destination = root / "dist"
    if destination.is_symlink() or (destination.exists() and (destination.resolve() != destination or not destination.is_dir())):
        raise ValueError(f"Expected a local output directory: {destination}")
    with TemporaryDirectory(prefix=".lazyinfra-build-", dir=root) as temporary:
        staged = Path(temporary)
        build_site(root, staged)
        publish(staged, destination)


def publish(staged, destination):
    files = {file.relative_to(staged) for file in staged.rglob("*") if file.is_file()}
    destination.mkdir(exist_ok=True)
    for relative in files:
        target = destination / relative
        if not target.resolve().is_relative_to(destination):
            raise ValueError(f"Generated file points outside dist: {target}")
    # Write assets and chapter pages before the cover that links to them.
    for relative in sorted(files, key=lambda path: (path.suffix == ".html", path.name == "index.html", path)):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        source = staged / relative
        if not target.is_file() or not cmp(source, target, shallow=False):
            source.replace(target)
    for old in (destination / "plates").iterdir():
        if old.is_file() and old.relative_to(destination) not in files:
            old.unlink()
