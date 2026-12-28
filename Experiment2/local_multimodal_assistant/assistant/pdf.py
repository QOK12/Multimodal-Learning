"""Extract plain text from PDF files with a small fallback chain."""

from __future__ import annotations

from pathlib import Path


def extract_text(path: str | Path) -> str:
    path = Path(path)
    try:
        import pymupdf

        with pymupdf.open(str(path)) as doc:
            return "\n\n".join(page.get_text() for page in doc)
    except ImportError:
        pass

    try:
        import fitz

        with fitz.open(str(path)) as doc:
            return "\n\n".join(page.get_text() for page in doc)
    except ImportError:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise RuntimeError(
            "No PDF text extractor available. Install PyMuPDF: pip install pymupdf"
        )
