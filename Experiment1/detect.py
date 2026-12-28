"""Zero-shot CLIP scoring. Filenames only locate images and identify output rows."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent
TEMPLATES = ("a photo of a {}.", "a close-up photo of the {}.", "a photo of the {}.")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/qianlixin/models/clip-vit-base-patch16")
    args = parser.parse_args()
    torch.set_num_threads(8)
    rows = json.loads((ROOT / "experiment_1_infos.json").read_text())
    folder = ROOT / "Experiment1_Image"
    names = {r["filename"] for r in rows}
    classes = sorted({r["annotation_cls"] for r in rows})
    assert len(names) == len(rows) == 441 and len(classes) == 97
    assert names == {p.name for p in folder.glob("*.JPEG")}
    model = CLIPModel.from_pretrained(args.model).eval()
    processor = CLIPProcessor.from_pretrained(args.model)
    prompts = [t.format(c) for c in classes for t in TEMPLATES]
    tokens = processor.tokenizer(prompts, padding=True, return_tensors="pt")
    text = model.text_projection(model.text_model(**tokens).pooler_output)
    text = normalize(normalize(text).reshape(len(classes), len(TEMPLATES), -1).mean(1))
    results = []
    for start in range(0, len(rows), 16):
        batch = rows[start:start + 16]
        images = []
        for row in batch:
            with Image.open(folder / row["filename"]) as im:
                images.append(im.convert("RGB"))
        pixels = processor.image_processor(images=images, return_tensors="pt").pixel_values
        vision = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        for row, scores in zip(batch, normalize(vision) @ text.T):
            idx = classes.index(row["annotation_cls"])
            other = scores.clone()
            other[idx] = -torch.inf
            best = int(other.argmax())
            results.append(dict(**row, predicted=classes[int(scores.argmax())],
                                alternative=classes[best], original_score=float(scores[idx]),
                                margin=float(scores[best] - scores[idx])))
        print(len(results), flush=True)
    results.sort(key=lambda x: -x["margin"])
    (ROOT / "clip_scores.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
