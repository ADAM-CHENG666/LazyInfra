"""Build the tutorial into dist/index.html."""
from pathlib import Path

from lazyinfra.builder import build as build_directory


def build():
    build_directory(Path(__file__).resolve().parent)


if __name__ == "__main__":
    build()
