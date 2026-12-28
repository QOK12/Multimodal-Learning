"""Central configuration and model resolution."""

from __future__ import annotations

import os
from pathlib import Path

# Text encoder used for paper indexing / search / classification. The default is
# multilingual-e5-small, which handles Chinese queries against English papers.
# Override with TEXT_MODEL (for example "sentence-transformers/all-MiniLM-L6-v2"
# for a smaller English-first model, or an empty string to reuse the CLIP text
# tower with no extra download).
TEXT_MODEL = os.environ.get(
    "TEXT_MODEL", "intfloat/multilingual-e5-small"
)

# Image encoder used for image indexing and text-to-image search. Override with
# the CLIP_MODEL env var. A local directory is preferred when it already exists.
_LOCAL_CLIP = "/data/qianlixin/models/clip-vit-base-patch16"

# Image backend: "cn_clip" (Chinese-English CLIP, default) or "transformers"
# (OpenAI English CLIP). cn_clip supports Chinese image queries.
IMAGE_BACKEND = os.environ.get("IMAGE_BACKEND", "cn_clip")
CN_CLIP_MODEL = os.environ.get("CN_CLIP_MODEL", "ViT-B-16")
CN_CLIP_HOME = os.environ.get("CN_CLIP_HOME", "")

# Local LLM used for the optional advanced paper classifier. Empty disables it
# and falls back to zero-shot embedding classification. Point it at an
# instruction-tuned model (e.g. Qwen2.5-1.5B-Instruct) for accurate results;
# the plain base model underperforms on this task.
LLM_MODEL = os.environ.get("LLM_MODEL", "")


def clip_model_name() -> str:
    env = os.environ.get("CLIP_MODEL")
    if env:
        return env
    if Path(_LOCAL_CLIP).is_dir():
        return _LOCAL_CLIP
    return "openai/clip-vit-base-patch16"


def default_store_dir() -> Path:
    base = os.environ.get("MULTIMODAL_ASSISTANT_HOME")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".cache" / "multimodal_assistant"


def cn_clip_home() -> str:
    if CN_CLIP_HOME:
        return CN_CLIP_HOME
    local = "/data/qianlixin/models/cn_clip"
    if Path(local).is_dir():
        return local
    return str(Path.home() / ".cache" / "cn_clip")


# Default batch sizes are intentionally small so everything runs comfortably on CPU.
TEXT_BATCH = 32
IMAGE_BATCH = 16
