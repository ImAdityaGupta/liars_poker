from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Expected one dashboard match, found {text.count(old)}")
    return text.replace(old, new, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("monitor", type=Path)
    path = parser.parse_args().monitor
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text,
        '"S8X2_K24_EARLY")',
        '"S8X2_K24_EARLY", "S8X2_K24_CALL2")',
    )
    text = replace_once(
        text,
        'COLORS["S8X2_K24_EARLY"] = "#008577"',
        'COLORS["S8X2_K24_EARLY"] = "#008577"\nCOLORS["S8X2_K24_CALL2"] = "#e69f00"',
    )
    text = replace_once(
        text,
        "'S8X2_K24_EARLY']),hiddenPlateauArms",
        "'S8X2_K24_EARLY','S8X2_K24_CALL2']),hiddenPlateauArms",
    )
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
