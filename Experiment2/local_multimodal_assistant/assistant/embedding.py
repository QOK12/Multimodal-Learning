"""Lazy-loading text and image encoders with a common, small API."""

from __future__ import annotations

import threading
import os

import torch
from torch.nn.functional import normalize

from . import config

# Reentrant so that `get_text_encoder` (which may build a CLIP-text adapter) can
# safely call `get_clip_encoder` while still holding the lock.
_lock = threading.RLock()
_text_encoder = None
_clip_encoder = None


def _has_sentence_transformers() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load_kwargs(name: str) -> dict:
    """Avoid contacting the Hugging Face hub when `name` is a local directory."""
    from pathlib import Path

    if Path(name).is_dir():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        return {"local_files_only": True}
    return {}


class _TransformersTextEncoder:
    """Mean-pooling sentence encoder built directly on `transformers`."""

    def __init__(self, name: str):
        from transformers import AutoModel, AutoTokenizer

        kwargs = _load_kwargs(name)
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.model = AutoModel.from_pretrained(name, **kwargs).eval()
        low = name.lower()
        self.cls_pooling = "bge" in low
        if "e5" in low:
            self.query_prefix = "query: "
            self.passage_prefix = "passage: "
        elif "bge" in low:
            self.query_prefix = (
                "为这个句子生成表示以用于检索相关文章："
                if "zh" in low
                else "Represent this sentence for searching relevant passages: "
            )
            self.passage_prefix = ""
        else:
            self.query_prefix = ""
            self.passage_prefix = ""

    @torch.inference_mode()
    def _encode(
        self, texts, prefix: str, batch_size: int = config.TEXT_BATCH
    ) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[start : start + batch_size]]
            tokens = self.tokenizer(
                batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            outputs = self.model(**tokens)
            hidden = outputs.last_hidden_state
            if self.cls_pooling:
                vector = hidden[:, 0, :]
            else:
                mask = tokens["attention_mask"].unsqueeze(-1).float()
                summed = (hidden * mask).sum(dim=1)
                counts = mask.sum(dim=1).clamp(min=1e-9)
                vector = summed / counts
            parts.append(normalize(vector, dim=-1))
        return torch.cat(parts, dim=0)

    def encode(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return self._encode(texts, self.passage_prefix, batch_size)

    def encode_queries(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return self._encode(texts, self.query_prefix, batch_size)


class _SentenceTransformersEncoder:
    """Small adapter so the SentenceTransformer path exposes the same API."""

    def __init__(self, model):
        self.model = model

    def encode(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return torch.as_tensor(
            self.model.encode(texts, normalize_embeddings=True, batch_size=batch_size)
        )

    def encode_queries(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return self.encode(texts, batch_size)


def get_text_encoder():
    global _text_encoder
    with _lock:
        if _text_encoder is None:
            if not config.TEXT_MODEL:
                _text_encoder = _ClipTextEncoder()
            elif _has_sentence_transformers():
                from sentence_transformers import SentenceTransformer

                _text_encoder = _SentenceTransformersEncoder(
                    SentenceTransformer(
                        config.TEXT_MODEL, **_load_kwargs(config.TEXT_MODEL)
                    )
                )
            else:
                _text_encoder = _TransformersTextEncoder(config.TEXT_MODEL)
        return _text_encoder


class _ClipEncoder:
    def __init__(self, name: str):
        from transformers import CLIPModel, CLIPProcessor

        kwargs = _load_kwargs(name)
        self.model = CLIPModel.from_pretrained(name, **kwargs).eval()
        self.processor = CLIPProcessor.from_pretrained(name, **kwargs)

    @torch.inference_mode()
    def encode_text(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = self.processor.tokenizer(
                batch, padding=True, truncation=True, return_tensors="pt"
            )
            pooled = self.model.text_model(**tokens).pooler_output
            feats = self.model.text_projection(pooled)
            parts.append(normalize(feats, dim=-1))
        return torch.cat(parts, dim=0)

    @torch.inference_mode()
    def encode_images(self, images, batch_size: int = config.IMAGE_BATCH) -> torch.Tensor:
        parts = []
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            pixels = self.processor.image_processor(
                images=batch, return_tensors="pt"
            ).pixel_values
            pooled = self.model.vision_model(pixel_values=pixels).pooler_output
            feats = self.model.visual_projection(pooled)
            parts.append(normalize(feats, dim=-1))
        return torch.cat(parts, dim=0)


class _CnClipEncoder:
    """Chinese-English CLIP wrapper around the official `cn_clip` package."""

    def __init__(self, model_name: str):
        import cn_clip.clip as clip

        self.clip = clip
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            self.model, self.preprocess = clip.load_from_name(
                model_name, device="cpu", download_root=config.cn_clip_home()
            )
        self.model.eval()

    @torch.inference_mode()
    def encode_text(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        parts = []
        for start in range(0, len(texts), batch_size):
            tokens = self.clip.tokenize(texts[start : start + batch_size])
            parts.append(normalize(self.model.encode_text(tokens), dim=-1))
        return torch.cat(parts, dim=0)

    @torch.inference_mode()
    def encode_images(self, images, batch_size: int = config.IMAGE_BATCH) -> torch.Tensor:
        parts = []
        for image in images:
            pixels = self.preprocess(image).unsqueeze(0)
            parts.append(normalize(self.model.encode_image(pixels), dim=-1))
        return torch.cat(parts, dim=0)


class _ClipTextEncoder:
    """Text-encoder adapter that reuses the CLIP text tower."""

    def __init__(self):
        self.clip = get_clip_encoder()

    def encode(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return self.clip.encode_text(texts, batch_size)

    def encode_queries(self, texts, batch_size: int = config.TEXT_BATCH) -> torch.Tensor:
        return self.clip.encode_text(texts, batch_size)


def get_clip_encoder() -> _ClipEncoder:
    global _clip_encoder
    with _lock:
        if _clip_encoder is None:
            if config.IMAGE_BACKEND == "cn_clip":
                _clip_encoder = _CnClipEncoder(config.CN_CLIP_MODEL)
            else:
                _clip_encoder = _ClipEncoder(config.clip_model_name())
        return _clip_encoder
