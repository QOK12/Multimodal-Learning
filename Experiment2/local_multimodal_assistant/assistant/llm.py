"""Optional local-LLM paper classifier (advanced configuration).

Reuses an already downloaded Qwen2.5 model read-only; it never writes to the
model directory and runs in its own process, so it does not affect any other
project that shares the same weight files.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import torch

from . import config

_lock = threading.Lock()
_classifier = None


class _LLMClassifier:
    def __init__(self, name: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        local = Path(name).is_dir()
        if local:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        kwargs = {"local_files_only": True} if local else {}
        self.tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
        self.model = AutoModelForCausalLM.from_pretrained(name, **kwargs).eval()

    @torch.inference_mode()
    def classify(self, text: str, topics: list[str]) -> str | None:
        options = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(topics))
        prompt = (
            "你是论文分类助手。阅读下面的论文标题与摘要，"
            "从下面编号的主题中选择最合适的一个，只输出编号数字，不要输出其他内容。\n"
            f"{options}\n论文标题与摘要：\n{text[:1800]}\n编号："
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        generated = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        match = re.search(r"\d+", generated)
        if not match:
            return None
        index = int(match.group()) - 1
        if 0 <= index < len(topics):
            return topics[index]
        return None


def get_llm_classifier() -> _LLMClassifier | None:
    global _classifier
    if not config.LLM_MODEL:
        return None
    with _lock:
        if _classifier is None:
            try:
                _classifier = _LLMClassifier(config.LLM_MODEL)
            except Exception:
                _classifier = False
        return _classifier or None
