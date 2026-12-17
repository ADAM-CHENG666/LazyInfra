"""Render the tutorial and write the static site directly to dist."""
import csv
from html import escape
import json

from .catalog import Catalog
from .cover import cover_page
from .illustrations import PlateLibrary
from .markdown import MarkdownRenderer
from .math_render import create_renderer
from .output import SiteOutput, copy_asset, output_path
from .quick_reference import operator_reference, reference_data
from .reader import Reader


def build_site(root, destination):
    illustrations = PlateLibrary(root)
    catalog = Catalog(root, illustrations)
    output = SiteOutput(root / "web")
    index_script = (
        "const atlasIndex = " + json.dumps(catalog.index, ensure_ascii=False) + ";\n"
        "const atlasRedirects = " + json.dumps(catalog.redirects) + ";\n"
    )
    output.add_asset("index-data.js", index_script.encode("utf-8"))

    # Embed the same measured series as the downloadable lab for offline file:// reading.
    with (root / "labs" / "qwen8b_lora_validation.csv").open(encoding="utf-8", newline="") as source:
        steps = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(source)]
    if [row["step"] for row in steps] != list(range(1, 101)) or any(row["grad_norm_a"] <= 0 for row in steps):
        raise ValueError("Expected 100 ordered LoRA steps with positive reference norms")
    validation = "const validationSteps = " + json.dumps(steps, allow_nan=False) + ";\n"
    output.add_asset("validation-steps.js", validation.encode("utf-8"))

    # The short overview plots work offline without loading the full traces.
    plots = {key: {} for key in "ABCDE"}
    with (root / "labs" / "h800_busy.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            lane = plots[row["case"]].setdefault(row["lane"], [])
            lane.append([float(row["start_ms"]), float(row["end_ms"]),
                         float(row["gpu_busy_pct"]), int(row["kernel_count_by_start"])])
    with (root / "labs" / "h800_host.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            step = int(row["step"])
            plots["C"].setdefault(row["rank"], []).append(
                [step - 1, step, float(row["wall_ms"]), float(row["forward_ms"])])
    series = "const h800Plots = " + json.dumps(plots, allow_nan=False) + ";\n"
    output.add_asset("h800-plots.js", series.encode("utf-8"))

    with create_renderer(root) as parser:
        markdown = MarkdownRenderer(parser, catalog.source_links)
        reader = Reader(catalog, illustrations, markdown, output)
        for slug in catalog.reading_order:
            output.add_page(f"{slug}.html", reader.article(slug))
        illustrations.verify()
        output.add_page("contents.html", reader.contents())
        output.add_page("faq.html", reader.faq())
        output.add_page("index.html", cover_page(catalog, markdown, output))
        for slug, url in catalog.legacy_pages.items():
            body = f'<p><a data-reading-destination href="{escape(url)}">继续阅读对应章节</a></p>'
            output.add_page(f"{slug}.html", reader.shell("章节已迁移 · Infra宝典", body))

        data = reference_data(root, catalog, reader.quick_bodies, markdown)
        reference_script = "const quickData = " + json.dumps(data, ensure_ascii=False) + ";\n"
        output.add_asset("quick-data.js", reference_script.encode("utf-8"))
        operators = operator_reference(root, markdown.prose)
        output.add_page("quick.html", output.render("quick", operator_reference=operators))

    # Finish rendering before changing the files used by the current preview.
    destination.mkdir(exist_ok=True)
    illustrations.install(destination, catalog.legacy_plates)
    for folder in ("figures", "labs"):
        for asset in (root / folder).iterdir():
            if asset.suffix in {".svg", ".webp", ".py", ".csv", ".cu"} or (
                folder == "labs" and asset.name.endswith(".trace.json.gz")
            ):
                copy_asset(asset, output_path(destination, asset.name))
    nojekyll = output_path(destination, ".nojekyll")
    if not nojekyll.is_file():
        nojekyll.touch()
    output.install(destination)


def build(root):
    root = root.resolve()
    destination = root / "dist"
    if destination.is_symlink() or (destination.exists() and (destination.resolve() != destination or not destination.is_dir())):
        raise ValueError(f"Expected a local output directory: {destination}")
    build_site(root, destination)
