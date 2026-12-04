"""Convert explicit TeX spans into native MathML while parsing Markdown."""

from atexit import register
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import mistune
from mistune.plugins.math import math


def create_renderer():
    process = None

    @register
    def close_renderer():
        if process is not None:
            process.stdin.close()
            process.wait()

    @lru_cache(maxsize=1024)
    def render_formula(formula, display):
        nonlocal process
        if process is None:
            script = Path(__file__).resolve().with_suffix(".mjs")
            if not (script.parent / "node_modules" / "katex").is_dir():
                raise RuntimeError("Missing KaTeX. Run npm ci before building the tutorial.")
            process = subprocess.Popen(
                ["node", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8",
            )
        request = json.dumps([formula, display], ensure_ascii=False)
        try:
            process.stdin.write(request + "\n")
            process.stdin.flush()
            response = process.stdout.readline()
        except BrokenPipeError as error:
            raise RuntimeError("The KaTeX renderer stopped during the build.") from error
        if not response:
            raise RuntimeError("The KaTeX renderer stopped during the build.")
        result = json.loads(response)
        if "error" in result:
            raise ValueError(f"Invalid TeX: {formula!r}. {result['error']}")
        return result["html"]

    def math_plugin(markdown):
        math(markdown)
        markdown.renderer.register(
            "block_math",
            lambda _, text: f'<div class="math-display">{render_formula(text, True)}</div>\n',
        )
        markdown.renderer.register(
            "inline_math",
            lambda _, text: render_formula(text, False),
        )

    return mistune.create_markdown(escape=True, plugins=["table", math_plugin])
