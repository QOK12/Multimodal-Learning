#!/usr/bin/env python3
"""Download the reference dataset: 50 arxiv papers and the COCO128 images."""

from __future__ import annotations

import argparse
import urllib.request
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# (output filename, arxiv id). A few of the listed papers use future / placeholder
# IDs and will simply be skipped if arxiv returns 404.
PAPERS = [
    ("resnet.pdf", "1512.03385"),
    ("vit.pdf", "2010.11929"),
    ("yolov1.pdf", "1506.02640"),
    ("detr.pdf", "2005.12872"),
    ("mask_rcnn.pdf", "1703.06870"),
    ("mae.pdf", "2111.06377"),
    ("dinov2.pdf", "2304.07193"),
    ("dinov3.pdf", "2508.10104"),
    ("segment_anything.pdf", "2304.02643"),
    ("sam3.pdf", "2511.16719"),
    ("transformer.pdf", "1706.03762"),
    ("bert.pdf", "1810.04805"),
    ("gpt3.pdf", "2005.14165"),
    ("sentence_bert.pdf", "1908.10084"),
    ("dpr.pdf", "2004.04906"),
    ("rag.pdf", "2005.11401"),
    ("llama3.pdf", "2407.21783"),
    ("deepseek_r1.pdf", "2501.12948"),
    ("qwen3.pdf", "2505.09388"),
    ("deepseek_v4.pdf", "2606.19348"),
    ("clip.pdf", "2103.00020"),
    ("blip.pdf", "2201.12086"),
    ("blip2.pdf", "2301.12597"),
    ("flamingo.pdf", "2204.14198"),
    ("llava.pdf", "2304.08485"),
    ("siglip.pdf", "2303.15343"),
    ("florence2.pdf", "2311.06242"),
    ("gpt4.pdf", "2303.08774"),
    ("siglip2.pdf", "2502.14786"),
    ("qwen3_vl.pdf", "2511.21631"),
    ("vae.pdf", "1312.6114"),
    ("gan.pdf", "1406.2661"),
    ("ddpm.pdf", "2006.11239"),
    ("ddim.pdf", "2010.02502"),
    ("ldm.pdf", "2112.10752"),
    ("dit.pdf", "2212.09748"),
    ("flow_matching.pdf", "2210.02747"),
    ("rectified_flow.pdf", "2209.03003"),
    ("wan.pdf", "2503.20314"),
    ("mage_flow.pdf", "2607.19064"),
    ("dqn.pdf", "1312.5602"),
    ("ppo.pdf", "1707.06347"),
    ("sac.pdf", "1801.01290"),
    ("world_models.pdf", "1803.10122"),
    ("rt2.pdf", "2307.15818"),
    ("openvla.pdf", "2406.09246"),
    ("pi0.pdf", "2410.24164"),
    ("vjepa2.pdf", "2506.09985"),
    ("vjepa2_1.pdf", "2603.14482"),
    ("qwen_vla.pdf", "2605.30280"),
]

COCO_URL = (
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
)


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    req = urllib.request.Request(url, headers={"User-Agent": "local-multimodal-assistant/0.1"})
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                out.write(block)
        if not part.stat().st_size:
            return False
        part.replace(dest)
        return True
    except Exception as exc:
        print(f"  skip {dest.name}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(REPO_ROOT.parent / "test_data"))
    parser.add_argument("--papers-only", action="store_true")
    parser.add_argument("--images-only", action="store_true")
    args = parser.parse_args()

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not args.images_only:
        papers_dir = out / "papers"
        papers_dir.mkdir(parents=True, exist_ok=True)
        ok = 0
        for name, arxiv_id in PAPERS:
            print(f"[paper] {name} ({arxiv_id})")
            if fetch(f"https://arxiv.org/pdf/{arxiv_id}", papers_dir / name):
                ok += 1
        print(f"Downloaded {ok}/{len(PAPERS)} papers into {papers_dir}")

    if not args.papers_only:
        zip_path = out / "coco128.zip"
        print("[images] coco128.zip")
        if fetch(COCO_URL, zip_path):
            with zipfile.ZipFile(zip_path) as archive:
                target = out / "coco128_images"
                target.mkdir(exist_ok=True)
                images = [n for n in archive.namelist()
                          if n.startswith("coco128/images/train2017/") and n.lower().endswith(".jpg")]
                if len(set(Path(n).name for n in images)) != 128:
                    raise ValueError("Expected 128 distinct COCO128 images")
                for name in images:
                    with archive.open(name) as src, (target / Path(name).name).open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                print(f"Extracted {len(images)} images into {target}")


if __name__ == "__main__":
    main()
