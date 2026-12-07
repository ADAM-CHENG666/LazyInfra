"""Write flat, portable site files and keep cache keys tied to their content."""
from hashlib import sha256
import re


ASSET_URL = re.compile(r'\b(href|src)="([a-z0-9-]+\.(?:css|js))"')
TEMPLATE_SLOT = re.compile(r"@@([A-Z_]+)@@")


class SiteOutput:
    def __init__(self, web, destination):
        self.destination = destination
        self.templates = {file.stem: file.read_text(encoding="utf-8") for file in (web / "templates").glob("*.html")}
        self.versions = {}
        for asset in sorted((web / "assets").iterdir()):
            if asset.suffix in {".css", ".js"}:
                self.write_asset(asset.name, asset.read_bytes())

    def write_asset(self, name, data):
        (self.destination / name).write_bytes(data)
        self.versions[name] = sha256(data).hexdigest()[:12]

    def write_page(self, name, html):
        (self.destination / name).write_text(html, encoding="utf-8")

    def render(self, template, **slots):
        def version_asset(match):
            attribute, name = match.groups()
            return f'{attribute}="{name}?v={self.versions[name]}"'

        html = ASSET_URL.sub(version_asset, self.templates[template])
        return TEMPLATE_SLOT.sub(lambda match: slots[match[1].lower()], html)
