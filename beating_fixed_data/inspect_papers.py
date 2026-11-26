"""Extract and render the research PDFs, with all outputs kept in this folder."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "_vendor"))
import pymupdf


def main():
    texts = ROOT / "_extracted"
    previews = ROOT / "_previews"
    texts.mkdir(exist_ok=True)
    previews.mkdir(exist_ok=True)
    report = []
    for path in sorted((ROOT / "papers").glob("*.pdf")):
        with pymupdf.open(path) as doc:
            pages = [page.get_text(sort=True) for page in doc]
            (texts / (path.stem + ".txt")).write_text(
                "\n\n".join(f"===== PDF PAGE {i + 1} =====\n{text}" for i, text in enumerate(pages)),
                encoding="utf-8",
            )
            doc[0].get_pixmap(matrix=pymupdf.Matrix(1, 1)).save(previews / (path.stem + ".png"))
            if path.name.startswith("04_"):
                for i in (2, 3, 4, 5):
                    doc[i].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(previews / f"ox_search_page_{i + 1}.png")
            row = {"file": path.name, "pages": len(doc), "text_characters": sum(map(len, pages)), "title": doc.metadata.get("title")}
            assert row["text_characters"] > 1000, row
            report.append(row)
    (ROOT / "papers" / "inspection_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
