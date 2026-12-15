"""Write flat, portable site files and keep cache keys tied to their content."""
from filecmp import cmp
from hashlib import sha256
from os import linesep
import re
from shutil import copyfile


ASSET_URL = re.compile(r'\b(href|src)="([a-z0-9-]+\.(?:css|js))"')
TEMPLATE_SLOT = re.compile(r"@@([A-Z_]+)@@")


def output_path(destination, name):
    target = destination / name
    if not target.resolve().is_relative_to(destination):
        raise ValueError(f"Generated file points outside dist: {target}")
    return target


def copy_asset(source, target):
    if not target.is_file() or not cmp(source, target, shallow=False):
        copyfile(source, target)


def encode_text(text):
    return text.replace("\n", linesep).encode("utf-8")


def write_if_changed(target, data):
    if not target.is_file() or target.read_bytes() != data:
        target.write_bytes(data)


class SiteOutput:
    def __init__(self, web):
        self.templates = {file.stem: file.read_text(encoding="utf-8") for file in (web / "templates").glob("*.html")}
        self.versions = {}
        self.files = {}
        for asset in sorted((web / "assets").iterdir()):
            if asset.suffix in {".css", ".js"}:
                self.add_asset(asset.name, asset.read_bytes())

    def add_asset(self, name, data):
        self.files[name] = data
        self.versions[name] = sha256(data).hexdigest()[:12]

    def add_page(self, name, html):
        self.files[name] = encode_text(html)

    def install(self, destination):
        # Write scripts, styles and chapter pages before the cover that links to them.
        names = sorted(self.files, key=lambda name: (name.endswith(".html"), name == "index.html", name))
        for name in names:
            write_if_changed(output_path(destination, name), self.files[name])

    def render(self, template, **slots):
        def version_asset(match):
            attribute, name = match.groups()
            return f'{attribute}="{name}?v={self.versions[name]}"'

        def fill_slot(match):
            key = match[1].lower()
            if key in slots:
                return slots[key]
            return self.templates[key.replace("_", "-")].strip()

        html = ASSET_URL.sub(version_asset, self.templates[template])
        return TEMPLATE_SLOT.sub(fill_slot, html)
