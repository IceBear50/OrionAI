"""Chunk and embed seed/docs once, so the hosted demo needs neither Docling nor PyTorch.

Run after changing the documents:  uv run --no-sync --with fastembed==0.10.0 python scripts/build_demo_index.py
"""

import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from app.config import settings
from app.services.document_processor import DocumentProcessor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo" / "index"


def main() -> None:
    processor = DocumentProcessor()
    files = sorted(
        p for p in (ROOT / "seed" / "docs" / "true_data").iterdir()
        if p.suffix.lower() in {".pdf", ".docx", ".html", ".txt", ".md"}
    )
    chunks, failed = [], []
    for path in files:
        try:
            found = processor.process_document(str(path))
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{path.name}: {exc}")
            continue
        chunks.extend({"text": c["text"], "source": c["source"]} for c in found)

    model = TextEmbedding(settings.embedding_model)
    vectors = np.array(list(model.embed([c["text"] for c in chunks], batch_size=16)))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
    np.save(OUT / "vectors.npy", vectors.astype("float32"))

    print(f"{len(files) - len(failed)}/{len(files)} documents, {len(chunks)} chunks")
    for line in failed:
        print("FAILED", line)


if __name__ == "__main__":
    main()
