"""Image indexing and text-to-image search via CLIP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import embedding

IMAGE_INDEX = "images"


def show_results(rows, directory):
    import os
    import shutil
    import subprocess
    import sys
    from PIL import ImageDraw, ImageOps

    cols = min(3, len(rows))
    sheet = Image.new("RGB", (cols * 384, ((len(rows)+cols-1)//cols)*320), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % cols)*384, (i // cols)*320
        try:
            with Image.open(row["file"]) as source:
                thumb = ImageOps.contain(source.convert("RGB"), (368, 264))
            sheet.paste(thumb, (x+(384-thumb.width)//2, y+(280-thumb.height)//2))
        except OSError:
            draw.text((x+12, y+120), "Image unavailable", fill="gray")
        label = f"#{i+1}    score={row['score']:.4f}"
        strip = Image.new("RGB", (190, 18), "white")
        ImageDraw.Draw(strip).text((4, 1), label, fill="#163953")
        sheet.paste(strip.resize((380, 36)), (x, y+280))
    path = (Path(directory) / "image_preview.png").resolve()
    sheet.save(path)
    print(path)
    try:
        if os.getenv("VSCODE_IPC_HOOK_CLI") and shutil.which("code"):
            if subprocess.run(["code", "--reuse-window", str(path)], timeout=8).returncode == 0:
                return
        if sys.platform in ("win32", "darwin") or os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
            sheet.show()
    except (OSError, subprocess.TimeoutExpired):
        print("Open the preview file above.", file=sys.stderr)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(dir_path: str | Path) -> list[Path]:
    root = Path(dir_path).resolve()
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def index_images(dir_path: str | Path, store) -> int:
    clip = embedding.get_clip_encoder()
    images, metadata = [], []
    for file in find_images(dir_path):
        try:
            images.append(Image.open(file).convert("RGB"))
        except Exception:
            continue
        metadata.append({"file": str(file), "name": file.name})
    if not images:
        return 0
    vectors = clip.encode_images(images).numpy()
    store.save(IMAGE_INDEX, vectors, metadata)
    return len(images)


def search_images(query: str, store, top_k: int = 5) -> list[dict]:
    data = store.load(IMAGE_INDEX)
    if data is None:
        raise RuntimeError(
            "Image index not found. Run `python main.py index_images <dir>` first."
        )
    embeddings, metadata = data
    clip = embedding.get_clip_encoder()
    query_vec = clip.encode_text([query]).numpy()
    scores = embeddings @ query_vec.T
    scores = scores[:, 0]
    order = np.argsort(-scores)[:top_k]
    return [
        {"file": metadata[int(idx)]["file"], "score": float(scores[idx])}
        for idx in order
    ]
