"""Extract me/linkedin.pdf (LinkedIn "Save to PDF") into a sanitized me/linkedin.txt.

Usage:
    python scripts/extract_linkedin_pdf.py [path_to_pdf]
"""

import sys
from pathlib import Path

from pypdf import PdfReader

from linkedin_common import sanitize

ME_DIR = Path(__file__).resolve().parent.parent / "me"


def extract_linkedin_text(pdf_path: Path) -> None:
    if not pdf_path.exists():
        print(f"Error: {pdf_path} not found. Save your LinkedIn profile as PDF there first.")
        sys.exit(1)

    reader = PdfReader(pdf_path)
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    text = sanitize(raw)

    output = ME_DIR / "linkedin.txt"
    output.write_text(text, encoding="utf-8")
    print(f"Wrote {output} ({len(text):,} chars from {len(reader.pages)} pages, contact details removed)")
    print("  Review it before committing: everything in it is public and the agent will repeat it.")


if __name__ == "__main__":
    extract_linkedin_text(Path(sys.argv[1]) if len(sys.argv) > 1 else ME_DIR / "linkedin.pdf")
