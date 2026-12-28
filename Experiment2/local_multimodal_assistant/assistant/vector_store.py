"""Tiny dependency-free vector store backed by NumPy arrays and JSON metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, embeddings: np.ndarray, metadata: list[dict]) -> None:
        np.save(self.root / f"{name}_emb.npy", np.asarray(embeddings, dtype=np.float32))
        (self.root / f"{name}_meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self, name: str) -> tuple[np.ndarray, list[dict]] | None:
        emb_path = self.root / f"{name}_emb.npy"
        meta_path = self.root / f"{name}_meta.json"
        if not emb_path.exists() or not meta_path.exists():
            return None
        embeddings = np.load(emb_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return embeddings, metadata

    def exists(self, name: str) -> bool:
        return (self.root / f"{name}_emb.npy").exists()
