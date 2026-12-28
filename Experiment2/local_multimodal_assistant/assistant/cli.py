"""Command-line interface for the local multimodal assistant."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from . import config
from . import images as image_mod
from . import papers as paper_mod
from .vector_store import VectorStore


def _split_topics(value: str) -> list[str]:
    topics = [t.strip() for t in value.split(",") if t.strip()]
    if not topics:
        raise argparse.ArgumentTypeError("--topics must contain at least one topic")
    if any(t in {".",".."} or "/" in t or chr(92) in t or ":" in t for t in topics):
        raise argparse.ArgumentTypeError("Use plain topic names, not paths")
    return topics


def _add_store(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--store",
        default=None,
        help="Index storage directory (default: ~/.cache/multimodal_assistant or "
        "$MULTIMODAL_ASSISTANT_HOME)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local multimodal AI assistant for papers and images.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index_papers", help="Index every PDF under a directory")
    p.add_argument("dir_path")
    _add_store(p)

    p = sub.add_parser("index_images", help="Index every image under a directory")
    p.add_argument("dir_path")
    _add_store(p)

    p = sub.add_parser("add_paper", help="Classify one PDF and move it into a topic folder")
    p.add_argument("path")
    p.add_argument("--topics", type=_split_topics, required=True, help='"CV,NLP,RL"')
    p.add_argument("--library", default=None, help="Destination library root (default: parent dir)")
    p.add_argument("--copy", action="store_true", help="Copy instead of move")
    _add_store(p)

    p = sub.add_parser("organize_papers", help="Batch-organize a folder of PDFs by topic")
    p.add_argument("--reclassify", action="store_true", help="Reevaluate PDFs already in topic folders")
    p.add_argument("dir_path")
    p.add_argument("--topics", type=_split_topics, required=True, help='"CV,NLP,RL"')
    p.add_argument("--copy", action="store_true", help="Copy instead of move")
    _add_store(p)

    p = sub.add_parser("search_paper", help="Semantic search over the paper index")
    p.add_argument("query")
    p.add_argument("--files-only", action="store_true", help="Print only matching paths")
    p.add_argument("--top-k", type=int, default=5)
    _add_store(p)

    p = sub.add_parser("search_image", help="Text-to-image search over the image index")
    p.add_argument("query")
    display = p.add_mutually_exclusive_group()
    display.add_argument("--files-only", action="store_true", help="Print only matching paths")
    display.add_argument("--show", action="store_true", help="Open a ranked image preview")
    p.add_argument("--top-k", type=int, default=5)
    _add_store(p)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store_dir = Path(args.store) if args.store else config.default_store_dir()
    store = VectorStore(store_dir)

    if args.command == "index_papers":
        count = paper_mod.index_papers(args.dir_path, store)
        if not count:
            print("No indexable files found. Check the input directory.", file=sys.stderr)
            return 1
        print(f"Indexed {count} text chunks into {store_dir / 'papers_emb.npy'}")
        return 0

    if args.command == "index_images":
        count = image_mod.index_images(args.dir_path, store)
        if not count:
            print("No indexable files found. Check the input directory.", file=sys.stderr)
            return 1
        print(f"Indexed {count} images into {store_dir / 'images_emb.npy'}")
        return 0

    if args.command == "add_paper":
        from . import pdf

        source = Path(args.path).resolve()
        library = Path(args.library) if args.library else source.parent
        topic, score = paper_mod.classify(pdf.extract_text(source), args.topics)
        dest_dir = library / topic
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / source.name
        if dest.resolve() == source and not args.copy:
            verb = "Kept"
        else:
            dest = paper_mod._unique_path(dest)
            if args.copy:
                shutil.copy2(source, dest)
                verb = "Copied"
            else:
                shutil.move(str(source), str(dest))
                verb = "Moved"
        paper_mod.sync_index(store, [(source, dest)], refresh=True)
        print(f"{verb} {source.name} -> {dest}  (topic={topic}, score={score:.4f})")
        return 0

    if args.command == "organize_papers":
        results = paper_mod.organize_papers(args.dir_path, args.topics, copy=args.copy, store=store,
                                            reclassify=args.reclassify)
        for row in results:
            print(f"{row['action']:<7} {row['file']}  [topic={row['topic']}]")
        print(f"Processed {len(results)} PDFs.")
        return 0

    if args.command == "search_paper":
        for rank, row in enumerate(paper_mod.search_papers(args.query, store, args.top_k), 1):
            if args.files_only:
                print(row["file"])
                continue
            print(f"{rank}. {row['file']}  (score={row['score']:.4f})")
            print(f"   {row['snippet']}")
        return 0

    if args.command == "search_image":
        rows = image_mod.search_images(args.query, store, args.top_k)
        for rank, row in enumerate(rows, 1):
            if args.files_only:
                print(row["file"])
                continue
            print(f"{rank}. {row['file']}  (score={row['score']:.4f})")
        if args.show and rows:
            image_mod.show_results(rows, store_dir)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
