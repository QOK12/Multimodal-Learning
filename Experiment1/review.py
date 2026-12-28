"""Cross-check CLIP candidates against the repeated category IDs in this dataset."""
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    scores = json.loads((ROOT / "clip_scores.json").read_text())
    rows = json.loads((ROOT / "experiment_1_infos.json").read_text())
    assert len(scores) == len(rows) == 441
    assert {s["filename"]: s["annotation_cls"] for s in scores} == {
        r["filename"]: r["annotation_cls"] for r in rows}
    groups = defaultdict(Counter)
    for row in rows:
        groups[row["filename"].split("_")[0]][row["annotation_cls"]] += 1
    labels = {}
    for key, votes in groups.items():
        winner, count = votes.most_common(1)[0]
        if count < 2 or list(votes.values()).count(count) != 1:
            raise ValueError(f"Unresolved group {key}")
        labels[key] = winner
    assert len(set(labels.values())) == len(groups) == 97
    scores.sort(key=lambda row: -row["margin"])
    assert scores[49]["margin"] > max(0, scores[50]["margin"])
    raw = [dict(image_name=r["filename"], label=r["predicted"]) for r in scores[:50]]
    (ROOT / "clip_top50.json").write_text(json.dumps(raw, indent=2) + "\n")
    # Visual inspection of the backlit grid screen, recorded in REPORT.md.
    corrections = {"n04201297_759.JPEG": "shoji"}
    output, audit = [], []
    for rank, row in enumerate(scores, 1):
        name = row["filename"]
        group_label = labels[name.split("_")[0]]
        noisy = rank <= 50
        assert noisy == (group_label != row["annotation_cls"]), f"Review needed: {name}"
        if noisy:
            audit.append(dict(rank=rank, **row, group_label=group_label, selected=noisy))
            label = corrections.get(name, row["predicted"])
            assert label == group_label, f"Review needed: {name}"
            output.append(dict(image_name=name, label=label))
    assert len(output) == len({r["image_name"] for r in output}) == 50
    for file, data in [("review.json", audit), ("noisy_labels.json", output)]:
        (ROOT / file).write_text(json.dumps(data, indent=2) + "\n")
    print("Top 50 overlap", sum(r["selected"] and r["rank"] <= 50 for r in audit))
    print("CLIP top-1 agreement among selected", sum(
        r["selected"] and r["predicted"] == r["group_label"] for r in audit))
    for r in audit:
        if not r["selected"] or r["rank"] > 50 or r["predicted"] != r["group_label"]:
            print(r["rank"], r["filename"], r["annotation_cls"], "->", r["predicted"], "/", r["group_label"])


if __name__ == "__main__":
    main()
