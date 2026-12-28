"""Paper indexing, zero-shot classification, organization and semantic search."""

from __future__ import annotations

import filecmp
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from . import embedding, pdf
from . import llm

PAPER_INDEX = "papers"


def find_pdfs(dir_path: str | Path) -> list[Path]:
    root = Path(dir_path).resolve()
    return sorted(p for p in root.rglob("*") if p.suffix.lower() == ".pdf")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunks(text: str, max_words: int = 150, stride: int = 60) -> list[str]:
    words = text.split()
    if not words:
        return []
    out = []
    start = 0
    while start < len(words):
        out.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
        start += max_words - stride
    return out


def index_papers(dir_path: str | Path, store) -> int:
    encoder = embedding.get_text_encoder()
    chunks, metadata = [], []
    for file in find_pdfs(dir_path):
        text = _clean(pdf.extract_text(file))
        if not text:
            continue
        for index, chunk in enumerate(_chunks(text)):
            chunks.append(chunk)
            metadata.append(
                {"file": str(file), "name": file.name, "chunk": index, "snippet": chunk[:360]}
            )
    if not chunks:
        return 0
    vectors = encoder.encode(chunks).numpy()
    store.save(PAPER_INDEX, vectors, metadata)
    return len(chunks)


_FIELDS = {
    "computer vision": "image classification|image recognition|object detection|semantic segmentation|instance segmentation|visual features|visual representation|image segmentation|visual backbone|image encoder",
    "natural language processing": "language model|machine translation|text retrieval|passage retrieval|sentence embedding|question answering|language understanding|text generation|language representation|tokenizer",
    "reinforcement learning": "policy gradient|reinforcement learning|value function|policy optimization|actor critic|q learning|markov decision|reward function|optimal policy|policy network",
    "multimodal learning": "vision language|image text|visual question answering|multimodal|image caption|text image|cross modal|visual instruction|language image|visual language",
    "generative models": "diffusion|image generation|video generation|generative model|generative adversarial|variational inference|denoising|generative modeling|flow matching|latent variable",
    "embodied ai": "robot|manipulation|embodied|action prediction|action model|action chunk|motor control|world model|physical reasoning|action conditioned",
}
_ALIASES = {"cv": "computer vision", "nlp": "natural language processing",
            "rl": "reinforcement learning"}


def classify(text: str, topics: list[str]) -> tuple[str, float]:
    llm_classifier = llm.get_llm_classifier()
    if llm_classifier is not None:
        topic = llm_classifier.classify(text, topics)
        if topic is not None:
            return topic, 1.0

    encoder = embedding.get_text_encoder()
    fields = [_ALIASES.get(t.lower(), t.lower()) for t in topics]
    topic_vecs = encoder.encode_queries([f + ": " + _FIELDS[f].replace("|", ", ")
                                          if f in _FIELDS else t for f, t in zip(fields, topics)])
    body = re.split(r"(?im)^\s*(?:references|bibliography)\s*$", text, maxsplit=1)[0]
    chunks = _chunks(_clean(body)) or [""]
    # Emphasize the opening and sample the rest at bounded cost.
    ids = sorted(set(range(min(4, len(chunks)))) |
                 set(np.linspace(0, len(chunks)-1, min(12, len(chunks)), dtype=int)))
    vectors = encoder.encode([chunks[i] for i in ids])
    doc_vec = .5 * (vectors[:4].mean(0, keepdim=True) + vectors.mean(0, keepdim=True))
    doc_vec = torch.nn.functional.normalize(doc_vec, dim=-1)
    scores = (topic_vecs @ doc_vec.T).squeeze(1)
    if all(f in _FIELDS for f in fields):
        words = re.sub(r"[\W_]+", " ", body.lower())
        # Log scaling limits the influence of a single repeated term.
        for i, field in enumerate(fields):
            pattern = r"\b(?:" + _FIELDS[field] + r")(?:s|ic|ics)?\b"
            count = len(re.findall(pattern, words)) + 4 * len(re.findall(pattern, words[:2500]))
            scores[i] += .045 * np.log1p(count)
    best = int(torch.argmax(scores))
    return topics[best], float(scores[best])


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    counter = 2
    while True:
        candidate = path.with_name(f"{stem}_{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def organize_papers(
    dir_path: str | Path, topics: list[str], copy: bool = False, store=None, reclassify=False
) -> list[dict]:
    root = Path(dir_path).resolve()
    results = []
    changes = []
    for file in find_pdfs(root):
        parent = file.parent
        is_organized = parent.parent == root and parent.name in set(topics)
        if is_organized and not reclassify:
            changes.append((file, file))
            results.append({"file": str(file), "topic": parent.name, "action": "kept"})
            continue
        topic, score = classify(pdf.extract_text(file), topics)
        target = root / topic / file.name
        if file == target:
            changes.append((file, file))
            results.append({"file": str(file), "topic": topic, "action": "kept"})
            continue
        if copy and target.is_file() and filecmp.cmp(file, target, shallow=False):
            results.append({"file": str(target), "topic": topic, "action": "kept"})
            continue
        dest = _unique_path(target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if copy:
            shutil.copy2(file, dest)
            action = "copied"
        else:
            shutil.move(str(file), str(dest))
            action = "moved"
        changes.append((file, dest))
        results.append(
            {"file": str(dest), "topic": topic, "score": score, "action": action}
        )
    if store is not None and changes:
        sync_index(store, changes)
    return results


def sync_index(store, changes, refresh=False):
    """Update only this store. Keep copies, other papers and their embeddings."""
    from collections import defaultdict
    data = store.load(PAPER_INDEX)
    vectors, records = data if data is not None else (None, [])
    by_path = defaultdict(list)
    resolved = {}
    for i, row in enumerate(records):
        key = row["file"]
        if key not in resolved:
            resolved[key] = Path(key).resolve()
        by_path[resolved[key]].append(i)
    # Replace destinations and remove vanished sources, including pre-existing
    # stale entries. Reuse previously indexed chunks for unchanged documents.
    destinations = {dest.resolve() for _, dest in changes}
    keep = [i for path, ids in by_path.items() if path not in destinations and path.is_file() for i in ids]
    meta = [records[i] for i in keep]
    chunks, added = [], []
    for src, dest in changes:
        dest = dest.resolve()
        previous = by_path.get(src.resolve())
        if previous and not refresh:
            keep.extend(previous)
            meta.extend(dict(records[i], file=str(dest), name=dest.name) for i in previous)
        else:
            for index, chunk in enumerate(_chunks(_clean(pdf.extract_text(dest)))):
                chunks.append(chunk)
                added.append(dict(file=str(dest), name=dest.name, chunk=index, snippet=chunk[:360]))
    arrays = [vectors[keep]] if keep else []
    if chunks:
        arrays.append(embedding.get_text_encoder().encode(chunks).numpy())
    if arrays:
        store.save(PAPER_INDEX, np.concatenate(arrays), meta + added)
    elif data is not None:
        store.save(PAPER_INDEX, vectors[:0], [])


def _noisy(text: str) -> bool:
    # Old indexes store only a preview. Penalize likely non-prose, never drop a file.
    return (
        bool(re.search(r"\b(?:acknowledg[e]?ments?|references|bibliography|prompt)\b|imend", text, re.I))
        or len(re.findall(r"\b(?:19|20)\d\d[a-z]?\b", text)) >= 2
        or len(re.findall(r"\b[A-Z]\.", text)) >= 4
        or text.count(",") >= 10
        or sum(c.isdigit() for c in text) > len(text) * .12
        or sum(c.isalpha() for c in text) < len(text) * .55
    )


def search_papers(query: str, store, top_k: int = 5) -> list[dict]:
    data = store.load(PAPER_INDEX)
    if data is None:
        raise RuntimeError(
            "Paper index not found. Run `python main.py index_papers <dir>` first."
        )
    embeddings, metadata = data
    encoder = embedding.get_text_encoder()
    vectors = encoder.encode_queries([query, "学术论文研究方法", "科学技术研究成果"]).numpy()
    # Discount chunks matching generic research queries regardless of topic.
    scores = embeddings @ (vectors[0] - .65 * vectors[1:].mean(axis=0))
    groups = {}
    for idx, meta in enumerate(metadata):
        if _noisy(meta["snippet"]):
            scores[idx] -= .08
        groups.setdefault(meta["file"], []).append(idx)
    results = []
    for file, indices in groups.items():
        if not Path(file).is_file():
            continue
        best = sorted(indices, key=scores.__getitem__, reverse=True)[:3]
        score = .6 * scores[best[0]] + .4 * scores[best].mean()
        results.append({"file": file, "score": float(score), "snippet": metadata[best[0]]["snippet"]})
    return sorted(results, key=lambda row: -row["score"])[:top_k]
