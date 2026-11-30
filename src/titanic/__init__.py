"""Titanic package."""

from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    from titanic.dataset import main as _main

    return _main(argv)
