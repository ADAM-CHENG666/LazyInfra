"""Place the preview under dev/ and link to it from the formal cover."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copytree


LINK_SLOT = b"<!-- dev-preview-link -->"
PREVIEW_LINK = '<a href="dev/index.html">新版预览</a>'.encode("utf-8")


def assemble_pages(formal, preview):
    formal = formal.resolve(strict=True)
    preview = preview.resolve(strict=True)
    if formal.is_relative_to(preview) or preview.is_relative_to(formal):
        raise ValueError("The formal and preview builds must come from separate directories")

    for directory in (formal, preview):
        for name in ("index.html", "contents.html", "quick.html"):
            page = directory / name
            if not page.is_file() or page.stat().st_size == 0:
                raise FileNotFoundError(f"Missing Pages output: {page}")

    home = formal / "index.html"
    cover = home.read_bytes()
    if cover.count(LINK_SLOT) != 1:
        raise ValueError("The formal cover must contain one dev preview link slot")

    copytree(preview, formal / "dev")
    home.write_bytes(cover.replace(LINK_SLOT, PREVIEW_LINK, 1))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("preview", type=Path)
    arguments = parser.parse_args()
    assemble_pages(arguments.formal, arguments.preview)
